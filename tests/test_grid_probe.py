"""GridProbe: shared input-norm caching across ProbeHeads, GridProbeEvaluator best-probe selection
(select_metric "mIoU" or "macro_f1") and resume robustness, history CSV, seed-ensemble per-class stats, the
always-eval frozen backbone, and the per-scene pooling of PooledFeatureExtractor.

Run with: PYTHONPATH=. pytest tests/test_grid_probe.py
"""

import unittest

import numpy as np
import torch
import torch.nn as nn
from timm.layers import DropPath

from pointcept.engines.hooks.grid_probe import (
    GridProbeCheckpointSaver,
    GridProbeEvaluator,
    _discover_class_metric_keys,
    _flatten_class_stats,
    _metric_stats,
)
from pointcept.models.builder import MODELS
from pointcept.models.kpconvx.utils.generic_blocks import DropPathPack
from pointcept.models.grid_probe import (
    GridProbeSegmentorV2,
    PooledFeatureExtractor,
    ProbeHead,
    _input_norm_cache,
    _prepare_shared_feat,
    _unitsphere,
)


def _clone_head(src):
    dst = ProbeHead(
        in_channels=src.linear.in_features,
        num_classes=src.linear.out_features,
        input_norm=src.input_norm,
        eps=src.eps,
    )
    dst.load_state_dict(src.state_dict())
    return dst


class TestUnitsphere(unittest.TestCase):
    def test_none_returns_same_tensor(self):
        feat = torch.randn(4, 8)
        self.assertIs(_unitsphere(feat, None), feat)

    def test_l2_rows_are_unit_norm(self):
        feat = torch.randn(5, 7)
        out = _unitsphere(feat, "l2")
        norms = out.norm(p=2, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))


class TestInputNormCache(unittest.TestCase):
    def test_one_unitsphere_per_kind(self):
        feat = torch.randn(8, 16)
        heads = torch.nn.ModuleDict(
            {
                "a": ProbeHead(16, 3, input_norm="l2"),
                "b": ProbeHead(16, 3, input_norm="l2"),
                "c": ProbeHead(16, 3, input_norm="l2"),
                "d": ProbeHead(16, 3, input_norm=None),
            }
        )
        cache = _input_norm_cache(feat, heads, heads.keys())
        self.assertEqual(len(cache), 2)
        self.assertIs(cache[(None, heads["d"].eps)], feat)
        self.assertIs(cache[("l2", heads["a"].eps)], cache[("l2", heads["b"].eps)])
        self.assertIsNot(cache[("l2", heads["a"].eps)], feat)

    def test_prepare_shared_feat_contiguous(self):
        feat = torch.randn(4, 16)[:, ::2]  # [4, 8], not contiguous
        self.assertFalse(feat.is_contiguous())
        prepared = _prepare_shared_feat(feat)
        self.assertTrue(prepared.is_contiguous())
        self.assertEqual(prepared.shape, feat.shape)


class TestProbeHeadCacheEquivalence(unittest.TestCase):
    def test_cached_l2_matches_naive_heads(self):
        torch.manual_seed(0)
        feat = torch.randn(6, 12)
        naive_a = ProbeHead(12, 5, input_norm="l2")
        naive_b = _clone_head(naive_a)
        cached_a = _clone_head(naive_a)
        cached_b = _clone_head(naive_a)

        naive_out_a = naive_a(feat)
        naive_out_b = naive_b(feat)

        prepared = _prepare_shared_feat(feat)
        cache = _input_norm_cache(
            prepared,
            {"a": cached_a, "b": cached_b},
            ("a", "b"),
        )
        cached_out_a = cached_a(cache[("l2", cached_a.eps)], apply_input_norm=False)
        cached_out_b = cached_b(cache[("l2", cached_b.eps)], apply_input_norm=False)

        self.assertTrue(torch.allclose(cached_out_a, naive_out_a, atol=1e-6))
        self.assertTrue(torch.allclose(cached_out_b, naive_out_b, atol=1e-6))

    def test_l2_differs_from_none(self):
        torch.manual_seed(1)
        feat = torch.randn(6, 12)
        head_l2 = ProbeHead(12, 5, input_norm="l2")
        head_none = _clone_head(head_l2)
        head_none.input_norm = None
        out_l2 = head_l2(feat)
        out_none = head_none(feat)
        self.assertFalse(torch.allclose(out_l2, out_none, atol=1e-5))


def _cls_hist(iou_pair):
    """(intersection, union, target) arrays whose intersection/union == iou_pair."""
    union = np.array([10.0, 10.0])
    inter = np.array(iou_pair) * union
    return inter, union, union.copy()


class TestGridProbeSelectMetric(unittest.TestCase):
    """GridProbeEvaluator._update_bests + the selection helpers that
    GridProbeCheckpointSaver / GridProbeWinnerSelector read."""

    # Synthetic per-probe metrics per epoch: probe A peaks in mIoU at epoch 1 but in
    # macro-F1 at epoch 2; probe B peaks in mIoU at epoch 2 but in macro-F1 at epoch 1,
    # and ties that macro-F1 best at epoch 3.
    EPOCHS = [
        # (m_iou, macro_f1, cls_iou_snapshot)
        {"A": (0.60, 0.50, [0.1, 0.1]), "B": (0.30, 0.90, [0.2, 0.2])},
        {"A": (0.40, 0.55, [0.9, 0.9]), "B": (0.50, 0.60, [0.3, 0.3])},
        {"A": (0.35, 0.52, [0.7, 0.7]), "B": (0.45, 0.90, [0.4, 0.4])},
    ]

    def _run(self, select_metric):
        hook = GridProbeEvaluator(select_metric=select_metric)
        for ep in self.EPOCHS:
            m_iou = {k: v[0] for k, v in ep.items()}
            f1 = {k: v[1] for k, v in ep.items()}
            f1_cls = {k: np.array([v[1], v[1]]) for k, v in ep.items()}
            cls_hist = {k: _cls_hist(v[2]) for k, v in ep.items()}
            hook._last_miou_by_probe = dict(m_iou)
            hook._last_f1_by_probe = dict(f1)
            hook._update_bests(m_iou, f1, f1_cls, cls_hist)
        return hook

    def test_running_bests_are_metric_maxes_regardless_of_select_metric(self):
        for sm in ("mIoU", "macro_f1"):
            hook = self._run(sm)
            self.assertAlmostEqual(hook._best_miou_by_probe["A"], 0.60)
            self.assertAlmostEqual(hook._best_miou_by_probe["B"], 0.50)
            self.assertAlmostEqual(hook._best_f1_by_probe["A"], 0.55)
            self.assertAlmostEqual(hook._best_f1_by_probe["B"], 0.90)

    def test_winner_depends_on_select_metric(self):
        iou_hook = self._run("mIoU")
        sel = iou_hook._selected_best_by_probe()
        self.assertEqual(max(sel, key=sel.get), "A")  # 0.60 > 0.50

        f1_hook = self._run("macro_f1")
        sel = f1_hook._selected_best_by_probe()
        self.assertEqual(max(sel, key=sel.get), "B")  # 0.90 > 0.55

    def test_per_class_snapshot_taken_at_selected_metric_best_epoch(self):
        # mIoU selection: A's best mIoU is epoch 1 -> snapshot [0.1, 0.1]
        iou_hook = self._run("mIoU")
        np.testing.assert_allclose(iou_hook._best_cls_iou_by_probe["A"], [0.1, 0.1])
        # macro-F1 selection: A's best F1 is epoch 2 -> snapshot [0.9, 0.9]
        f1_hook = self._run("macro_f1")
        np.testing.assert_allclose(f1_hook._best_cls_iou_by_probe["A"], [0.9, 0.9])

    def test_ge_tie_break_latest_epoch_wins(self):
        # B's macro-F1 is 0.90 at epoch 1 and again (tie) at epoch 3; the
        # >= rule must move the snapshot to epoch 3's hist ([0.4, 0.4]).
        f1_hook = self._run("macro_f1")
        np.testing.assert_allclose(f1_hook._best_cls_iou_by_probe["B"], [0.4, 0.4])

    def test_checkpointsaver_save_set_matches_snapshot_set(self):
        # The probes GridProbeCheckpointSaver would save this epoch (value
        # >= running best of the selected metric) must be exactly the probes
        # whose per-class snapshot _update_bests just (re)took.
        for sm in ("mIoU", "macro_f1"):
            hook = GridProbeEvaluator(select_metric=sm)
            # epoch 1
            ep = self.EPOCHS[0]
            m_iou = {k: v[0] for k, v in ep.items()}
            f1 = {k: v[1] for k, v in ep.items()}
            hook._last_miou_by_probe, hook._last_f1_by_probe = dict(m_iou), dict(f1)
            hook._update_bests(
                m_iou,
                f1,
                {k: np.array([v[1], v[1]]) for k, v in ep.items()},
                {k: _cls_hist(v[2]) for k, v in ep.items()},
            )
            cls_snapshot_keys = set(hook._best_cls_iou_by_probe)

            last = hook._selected_last_by_probe()
            best = hook._selected_best_by_probe()
            saver_keys = {
                name
                for name, val in last.items()
                if best.get(name) is not None and not (val < best[name])
            }
            self.assertEqual(saver_keys, cls_snapshot_keys)
        # The saver itself is only smoke-checked here.
        self.assertTrue(hasattr(GridProbeCheckpointSaver, "after_epoch"))


class TestGridProbeHistoryCsvFieldnames(unittest.TestCase):
    def test_fieldnames_order_is_append_only(self):
        from pointcept.engines.hooks.grid_probe import _HISTORY_CSV_FIELDNAMES

        self.assertEqual(
            _HISTORY_CSV_FIELDNAMES,
            ("epoch", "probe_name", "mIoU", "mIoU_best", "f1_macro", "f1_macro_best"),
        )

    def test_writes_header(self):
        import tempfile

        from pointcept.engines.hooks.grid_probe import _atomic_write_history_csv

        with tempfile.NamedTemporaryFile(suffix=".csv") as f:
            _atomic_write_history_csv(
                f.name,
                [
                    {
                        "epoch": 2,
                        "probe_name": "p0",
                        "mIoU": 0.6,
                        "mIoU_best": 0.6,
                        "f1_macro": 0.55,
                        "f1_macro_best": 0.55,
                    },
                ],
            )
            with open(f.name) as fh:
                header = fh.readline().strip()
        self.assertEqual(
            header, "epoch,probe_name,mIoU,mIoU_best,f1_macro,f1_macro_best"
        )


class TestSeedEnsembleClassIoUStats(unittest.TestCase):
    """Per-class test IoU mean±std for GridProbeSeedEnsembleTester."""

    def test_discovers_names_order(self):
        metrics = {
            "s1": {"test/iou_Non-ground": 0.7, "test/iou_Ground": 0.9},
            "s0": {"test/iou_Ground": 0.8, "test/iou_Non-ground": 0.6},
        }
        keys = _discover_class_metric_keys(
            metrics, "test/iou_", names=["Ground", "Non-ground"]
        )
        self.assertEqual(keys, ["test/iou_Ground", "test/iou_Non-ground"])

    def test_fallback_first_seen_when_no_names(self):
        metrics = {
            "s0": {"test/iou_Non-ground": 0.7, "test/iou_Ground": 0.9},
        }
        keys = _discover_class_metric_keys(metrics, "test/iou_")
        self.assertEqual(keys, ["test/iou_Non-ground", "test/iou_Ground"])

    def test_excludes_f1_macro(self):
        metrics = {
            "s0": {"test/f1_macro": 0.5, "test/f1_Ground": 0.6},
        }
        keys = _discover_class_metric_keys(
            metrics, "test/f1_", exclude=("test/f1_macro",)
        )
        self.assertEqual(keys, ["test/f1_Ground"])

    def test_ground_mean_std_ddof0(self):
        metrics = {
            "s0": {"test/iou_Ground": 0.90},
            "s1": {"test/iou_Ground": 0.80},
        }
        stats = _metric_stats(metrics, "test/iou_Ground")
        self.assertAlmostEqual(stats["mean"], 0.85)
        self.assertAlmostEqual(stats["std"], 0.05)
        self.assertAlmostEqual(stats["min"], 0.80)
        self.assertAlmostEqual(stats["max"], 0.90)

    def test_flatten_iou_with_spread(self):
        metrics = {
            "s0": {"test/iou_Ground": 0.90, "test/iou_Non-ground": 0.70},
            "s1": {"test/iou_Ground": 0.80, "test/iou_Non-ground": 0.60},
        }
        keys = ["test/iou_Ground", "test/iou_Non-ground"]
        stats_by_key = {k: _metric_stats(metrics, k) for k in keys}
        flat = _flatten_class_stats(keys, stats_by_key, "test/iou_", with_spread=True)
        self.assertAlmostEqual(flat["test_iou_Ground_mean"], 0.85)
        self.assertAlmostEqual(flat["test_iou_Ground_std"], 0.05)
        self.assertAlmostEqual(flat["test_iou_Non-ground_mean"], 0.65)
        self.assertAlmostEqual(flat["test_iou_Non-ground_std"], 0.05)
        self.assertIn("test_iou_Ground_min", flat)
        self.assertIn("test_iou_Ground_max", flat)

    def test_flatten_f1_mean_only_stays_backward_compatible(self):
        metrics = {"s0": {"test/f1_Ground": 0.4}, "s1": {"test/f1_Ground": 0.6}}
        keys = ["test/f1_Ground"]
        stats_by_key = {k: _metric_stats(metrics, k) for k in keys}
        flat = _flatten_class_stats(keys, stats_by_key, "test/f1_", with_spread=False)
        self.assertEqual(set(flat), {"test_f1_Ground_mean"})
        self.assertAlmostEqual(flat["test_f1_Ground_mean"], 0.5)


@MODELS.register_module("_TestStochasticBackbone")
class _StochasticBackbone(nn.Module):
    """Every train/eval-sensitive module family a real backbone may contain."""

    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(4)
        self.blocks = nn.ModuleList([DropPath(0.3), DropPathPack(0.3), nn.Dropout(0.5)])

    def forward(self, point):
        return point


class TestFrozenBackboneStaysEval(unittest.TestCase):
    """freeze_backbone=True keeps the *whole* backbone in eval(), always."""

    def _build(self, cls=GridProbeSegmentorV2, **kwargs):
        return cls(
            probes={"p": dict(criteria=[])},
            backbone_out_channels=4,
            num_classes=2,
            backbone=dict(type="_TestStochasticBackbone"),
            **kwargs,
        )

    def test_backbone_eval_after_train_call(self):
        model = self._build().train()
        self.assertTrue(model.training)
        self.assertTrue(model.heads.training)
        for name, m in model.backbone.named_modules():
            self.assertFalse(m.training, f"{name} in train mode")

    def test_pooled_feature_extractor_always_eval_and_frozen(self):
        model = PooledFeatureExtractor(
            backbone=dict(type="_TestStochasticBackbone")
        ).train()
        for name, m in model.named_modules():
            self.assertFalse(m.training, f"{name} in train mode")
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_batchnorm_running_stats_do_not_drift(self):
        model = self._build().train()
        bn = model.backbone.bn
        before = bn.running_mean.clone(), bn.running_var.clone()
        bn(torch.randn(32, 4) * 5 + 3)
        self.assertTrue(torch.equal(bn.running_mean, before[0]))
        self.assertTrue(torch.equal(bn.running_var, before[1]))

    def test_unfrozen_backbone_follows_train_mode(self):
        model = self._build(freeze_backbone=False).train()
        self.assertTrue(model.backbone.bn.training)
        self.assertTrue(model.backbone.blocks[1].training)

    def test_legacy_flags_removed(self):
        with self.assertRaises(TypeError):
            self._build(bn_eval_mode=False)


class TestPooledFeatureExtractor(unittest.TestCase):
    def test_mean_and_max_per_scene(self):
        model = PooledFeatureExtractor(backbone=dict(type="_TestStochasticBackbone"))
        feat = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        offset = torch.tensor([2, 5])
        mean_feat, max_feat = model(
            dict(coord=torch.zeros(5, 3), feat=feat, offset=offset)
        )
        self.assertTrue(
            torch.allclose(mean_feat, torch.stack([feat[:2].mean(0), feat[2:].mean(0)]))
        )
        self.assertTrue(torch.equal(max_feat, torch.stack([feat[1], feat[4]])))


class TestProbeChannelsAndStandardize(unittest.TestCase):
    """Per-probe channel slices and fixed per-channel standardization (folded into the linear)."""

    def _build(self, probes, **kwargs):
        return GridProbeSegmentorV2(
            probes=probes,
            backbone_out_channels=6,
            num_classes=3,
            backbone=dict(type="_TestStochasticBackbone"),
            **kwargs,
        )

    def test_standardize_equals_explicit(self):
        torch.manual_seed(0)
        mean, std = torch.randn(4), torch.rand(4) + 0.5
        head = ProbeHead(4, 3, feat_norm="standardize", channel_stats=(mean, std))
        x = torch.randn(10, 4) * 7
        torch.testing.assert_close(head(x), head.linear((x - mean) / std))
        self.assertIn("std_mean", head.state_dict())

    def test_channel_slice_and_stats_per_probe(self):
        torch.manual_seed(0)
        stats = {"mean": torch.arange(6.0), "std": torch.arange(1.0, 7.0)}
        model = self._build(
            {
                "a": dict(criteria=[], channels=(2, 6), feat_norm="standardize"),
                "b": dict(criteria=[], channels=(0, 2)),
            },
            channel_stats=stats,
        )
        self.assertEqual(model.heads["a"].linear.in_features, 4)
        self.assertEqual(model.heads["b"].linear.in_features, 2)
        x = torch.randn(5, 6)
        head = model.heads["a"]
        torch.testing.assert_close(head(x), head.linear((x[:, 2:] - stats["mean"][2:]) / stats["std"][2:]))
        torch.testing.assert_close(model.heads["b"](x), model.heads["b"].linear(x[:, :2]))

    def test_block_norm_needs_aligned_slice(self):
        with self.assertRaises(ValueError):
            self._build({"a": dict(criteria=[], channels=(1, 6), input_norm="l2_block")},
                        channel_blocks=(2, 4))
        with self.assertRaises(ValueError):
            self._build({"a": dict(criteria=[], channels=(2, 6), input_norm="l2")})
        model = self._build({"a": dict(criteria=[], channels=(2, 6), input_norm="l2_block")},
                            channel_blocks=(2, 4))
        x = torch.randn(5, 6)
        cache = _input_norm_cache(x, model.heads, ("a",), model.channel_blocks)
        out = model.probe_logits("a", cache)
        ref = model.heads["a"].linear(x[:, 2:] / x[:, 2:].norm(dim=-1, keepdim=True))
        torch.testing.assert_close(out, ref)

    def test_standardize_needs_stats(self):
        with self.assertRaises(ValueError):
            self._build({"a": dict(criteria=[], feat_norm="standardize")})


if __name__ == "__main__":
    unittest.main()


try:
    import spconv.pytorch as _spconv  # noqa: F401
    from spconv.pytorch.core import ConvAlgo as _ConvAlgo

    HAS_SPCONV = True
except ImportError:
    HAS_SPCONV = False


if HAS_SPCONV:

    @MODELS.register_module("_TestSpconvBackbone")
    class _SpconvBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = _spconv.SubMConv3d(4, 4, kernel_size=3, indice_key="s")
            self.down = _spconv.SparseConv3d(4, 4, kernel_size=2, stride=2)

        def forward(self, point):
            return point


@unittest.skipUnless(HAS_SPCONV, "spconv required")
class TestSpconvNativeAlgo(unittest.TestCase):
    """spconv_native_algo=True sets every backbone sparse conv to ConvAlgo.Native."""

    def _algos(self, **kwargs):
        model = GridProbeSegmentorV2(
            probes={"p": dict(criteria=[])},
            backbone_out_channels=4,
            num_classes=2,
            backbone=dict(type="_TestSpconvBackbone"),
            **kwargs,
        )
        return [model.backbone.conv.algo, model.backbone.down.algo]

    def test_native_when_requested(self):
        self.assertEqual(self._algos(spconv_native_algo=True), [_ConvAlgo.Native] * 2)

    def test_default_algo_untouched(self):
        self.assertNotIn(_ConvAlgo.Native, self._algos())
