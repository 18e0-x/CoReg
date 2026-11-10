import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from ts_benchmark.baselines.coreg_public import BACKBONE_ADAPTERS, DTAFCoReG
from ts_benchmark.baselines.dtaf import DTAF, MicrobatchDTAF
from ts_benchmark.baselines.dtaf.anchor import DTAFBackbone, native_objective
from ts_benchmark.baselines.dtaf.microbatch import microbatched_objective
from ts_benchmark.models.model_loader import get_model_info


SMALL = dict(seq_len=16, pred_len=8, d_model=8, heads=2, patch_len=8,
             stride=8, kan_div=2, expert_num=1, k=1, kl=.01, r_dropout=.0001,
             aggregated_norm=0, dropout=0., norm=True, num_epochs=1,
             batch_size=4, lr=1e-4, memory_seed=2027)


class DTAFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(2027)
        for module in ('coreg_public._engine.memory_adapter', 'deep_forecasting_model_base'):
            device = patch('ts_benchmark.baselines.' + module + '.get_device',
                           return_value=torch.device('cpu'))
            device.start()
            self.addCleanup(device.stop)

    def assert_batch_forecast(self, adapter, frame):
        history = frame.iloc[-16:]
        maker = SimpleNamespace(make_batch=lambda batch_size, win_size: {
            'input': np.stack([history.values, history.values]),
            'time_stamps': np.stack([history.index.values, history.index.values]),
            'covariates': None,
        })
        result = adapter.batch_forecast(8, maker)
        self.assertEqual(result.shape, (2, 8, 2))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result[0], adapter.forecast(8, frame), atol=1e-5, rtol=1e-5)

    def test_public_discovery_and_defaults(self):
        self.assertEqual(len(BACKBONE_ADAPTERS), 7)
        self.assertIs(get_model_info({'model_name': 'coreg_public.DTAFCoReG'}), DTAFCoReG)
        self.assertIs(get_model_info({'model_name': 'dtaf.DTAF'}), DTAF)
        self.assertIs(get_model_info({'model_name': 'dtaf.MicrobatchDTAF'}), MicrobatchDTAF)
        self.assertEqual(DTAFCoReG(**SMALL).config.loss, 'MAE')
        for cls in (DTAF, DTAFCoReG):
            with self.assertRaisesRegex(ValueError, 'MAE'):
                cls(**SMALL, loss='MSE')
        with self.assertRaisesRegex(ValueError, 'sample_num=0'):
            DTAFCoReG(**SMALL, dtaf_microbatch_size=2, sample_num=1)
        for cls in (MicrobatchDTAF, DTAFCoReG):
            with self.assertRaisesRegex(ValueError, 'positive integer'):
                cls(**SMALL, dtaf_microbatch_size=True)

    def test_published_example_and_raw_adapters_fit_forecast(self):
        root = Path(__file__).resolve().parents[1]
        example = json.loads((root / 'config/dtaf_etth1_pl96.json').read_text())
        self.assertEqual(example['patch_len'], 8)
        self.assertEqual(example['pred_len'], 96)
        for cls in (DTAF, DTAFCoReG):
            self.assertEqual(cls(**example).config.loss, 'MAE')
        frame = pd.DataFrame(np.random.RandomState(8).randn(80, 2),
            index=pd.date_range('2020-01-01', periods=80, freq='h'))
        frame.index.name = 'date'
        for cls in (DTAF, MicrobatchDTAF):
            with self.subTest(adapter=cls.__name__):
                adapter = cls(**SMALL)
                adapter.forecast_fit(frame, train_ratio_in_tv=.75)
                prediction = adapter.forecast(8, frame)
                self.assertEqual(prediction.shape, (8, 2))
                self.assertTrue(np.isfinite(prediction).all())
                self.assert_batch_forecast(adapter, frame)

    def test_factorized_kl_values_and_gradients(self):
        x = torch.randn(3, 7, 5, dtype=torch.float64, requires_grad=True)
        p = x.softmax(-1); log = (p + 1e-8).log()
        expected = (p.unsqueeze(2) * (log.unsqueeze(2) - log.unsqueeze(1))).sum(-1).mean()
        actual = DTAF.klLoss(None, x, 0)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(actual, x, retain_graph=True)[0],
                                   torch.autograd.grad(expected, x)[0], atol=1e-12, rtol=1e-12)

    def test_native_objective_and_cpu_tensor_interface(self):
        adapter = DTAF(**{**SMALL, 'dropout': .1})
        adapter.model = adapter._init_model().cpu()
        backbone = DTAFBackbone(adapter.config).cpu()
        backbone.load_state_dict(adapter.model.state_dict())
        x = torch.randn(4, 16, 2); y = torch.randn(4, 8, 2)
        torch.manual_seed(42)
        raw = adapter._process(x, y, None, None)
        expected = F.l1_loss(raw['output'], y) + raw['additional_loss']
        torch.manual_seed(42)
        output, actual = native_objective(backbone, x, y, adapter.config)
        torch.testing.assert_close(output, raw['output'])
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in backbone.parameters() if p.grad is not None))
        backbone.eval()
        with torch.no_grad():
            prediction = backbone(x, None, None, None)
        self.assertEqual(prediction.shape, y.shape)
        self.assertTrue(torch.isfinite(prediction).all())

    def test_microbatch_gradients_and_one_adam_update(self):
        config = DTAFCoReG(**SMALL).config
        full = DTAFBackbone(config); blocked = copy.deepcopy(full)
        x = torch.randn(5, 16, 2); y = torch.randn(5, 8, 2)
        first = torch.optim.Adam(full.parameters(), lr=1e-4)
        second = torch.optim.Adam(blocked.parameters(), lr=1e-4)
        first.zero_grad(); second.zero_grad()
        _, expected = native_objective(full, x, y, config)
        _, actual = microbatched_objective(blocked, x, y, config, 2)
        expected.backward(); actual.backward()
        torch.testing.assert_close(actual, expected)
        for a, b in zip(full.parameters(), blocked.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5)
        first.step(); second.step()
        for state in second.state.values():
            self.assertEqual(state['step'].item(), 1)

    def test_coreg_base_stage_uses_native_regularizers(self):
        adapter = DTAFCoReG(**SMALL)
        backbone = DTAFBackbone(adapter.config)
        adapter.model = SimpleNamespace(backbone=backbone)
        x = torch.randn(3, 16, 2); y = torch.randn(3, 8, 2)
        _, expected = native_objective(backbone, x, y, adapter.config)
        actual, parts = adapter._stage_output_and_loss(x, y, torch.arange(3),
                                                      adapter._criterion(), 'base', 'train')
        torch.testing.assert_close(actual, expected)
        self.assertGreater(parts['additional'], 0)

    def test_joint_uses_only_final_prediction_native_loss(self):
        from ts_benchmark.baselines.coreg_public import DLinearCoReG, xPatchCoReG
        for cls, options in ((DTAFCoReG, SMALL),
                             (DLinearCoReG, dict(seq_len=16, pred_len=8)),
                             (xPatchCoReG, dict(seq_len=16, pred_len=8))):
            adapter = cls(**options)
            self.assertFalse(hasattr(adapter.config, 'coreg_training_protocol_version'))
            target = torch.randn(2, 8, 2)
            time_view = torch.randn_like(target, requires_grad=True)
            role_view = torch.randn_like(target, requires_grad=True)
            fused = (time_view + role_view) / 2
            class Views(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self._last_multiscale_path_prediction = time_view
                    self._last_relational_path_prediction = role_view
                def forward(self, *args, **kwargs):
                    return fused, torch.zeros_like(target), torch.zeros_like(target)
            adapter.model = Views()
            expected = adapter._compute_loss(fused, target, adapter._criterion())
            auxiliary = sum(adapter._compute_loss(p, target, adapter._criterion())
                            for p in (fused, time_view, role_view)) / 3
            self.assertFalse(torch.isclose(expected, auxiliary))
            for mode in ('train', 'valid'):
                actual, _ = adapter._stage_output_and_loss(torch.randn(2, 16, 2),
                    target, torch.arange(2), adapter._criterion(), 'joint', mode)
                torch.testing.assert_close(actual, expected)
            actual.backward()
            self.assertTrue(torch.isfinite(time_view.grad).all())
            self.assertTrue(torch.isfinite(role_view.grad).all())

    def test_role_cache_identity_and_query_bias(self):
        from ts_benchmark.baselines.coreg_public._engine.role_geometry import RelationalPredictiveContrastGeometryBranch
        from ts_benchmark.baselines.coreg_public._engine.memory_branch_base import MultivariateMemoryBranch
        adapter = DTAFCoReG(**SMALL)
        adapter.config.enc_in = 2
        branch = RelationalPredictiveContrastGeometryBranch(adapter.config)
        expected = branch._cache_metadata('abc')
        self.assertTrue(branch._metadata_matches(expected, expected))
        historical = dict(expected, version=5, relational_predictive_contrast_version=5)
        self.assertTrue(branch._metadata_matches(historical, expected))
        for key, value in (('seed', 1), ('data_hash', 'wrong')):
            self.assertFalse(branch._metadata_matches(dict(expected, **{key:value}), expected))
        for key, value in (('relational_predictive_contrast_control', 'time_shuffled'),
                           ('relational_predictive_contrast_control_seed', 1),
                           ('relational_predictive_contrast_version', 4), ('version', 4)):
            self.assertTrue(branch._metadata_matches(dict(expected, **{key:value}), expected))
        self.assertTrue(MultivariateMemoryBranch._metadata_matches({'version':1}, {'version':2}))
        branch._prepared_relation_weights = torch.tensor([[0., .8], [-.5, 0.]])
        x = torch.randn(4, 16)
        raw = F.normalize(branch.encoder(x), dim=-1)
        signal = (branch._prepared_relation_weights * torch.arange(1, 3)[None]).sum(1)
        raw[:, 0] += (0.05 * signal / signal.abs().mean()).repeat(2)
        torch.testing.assert_close(branch._truth_keys(x), F.normalize(raw, dim=-1))

    def test_role_signal_uses_original_centered_rms(self):
        from ts_benchmark.baselines.coreg_public._engine.role_geometry import RelationalPredictiveContrastGeometryBranch
        from ts_benchmark.baselines.coreg_public._engine.geometry_branch import GeometryBranch
        adapter = DTAFCoReG(**SMALL, memory_require_existing_cache=True)
        adapter.config.enc_in = 2
        branch = RelationalPredictiveContrastGeometryBranch(adapter.config)
        t = torch.arange(64, dtype=torch.float32)
        values = torch.stack((t.square(), t.sin() + t * 2), dim=1)
        weights, _ = branch._stable_relation_weights(values)
        signal = values[1:] - values[:-1]
        centered = signal - signal.mean(dim=0, keepdim=True)
        normalized = centered / centered.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-6)
        relative = normalized - normalized @ weights.T
        expected = torch.cat((torch.zeros(1, 2), relative))
        with patch.object(GeometryBranch, 'prepare_memory'):
            branch.prepare_memory(values.numpy(), torch.device('cpu'))
        torch.testing.assert_close(branch._prepared_relative_values, expected, rtol=0, atol=0)

    def test_signed_anchor_identity_and_rejections(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'anchor.pt'
            adapter = DTAFCoReG(**SMALL, dtaf_dataset='ETTh1',
                dtaf_anchor_checkpoint=str(path), dtaf_anchor_signature='signed',
                dtaf_anchor_sha256='pending', dtaf_anchor_train_hash='pending')
            raw = pd.DataFrame(np.random.RandomState(9).randn(64, 2))
            adapter.scaler = StandardScaler().fit(raw.values)
            train = pd.DataFrame(adapter.scaler.transform(raw.values))
            adapter.config.dtaf_anchor_train_hash = hashlib.sha256(
                np.ascontiguousarray(train.values, dtype=np.float32).view(np.uint8)).hexdigest()
            backbone = DTAFBackbone(adapter.config)
            adapter.model = SimpleNamespace(backbone=backbone)
            payload = dict(signature='signed', metadata=dict(schema='dtaf_native_anchor_v1',
                dataset='ETTh1', PL=8, seed=2027,
                backbone_class='ts_benchmark.baselines.dtaf.anchor.DTAFBackbone',
                config={**SMALL, 'horizon': 8}), backbone_state=backbone.state_dict(),
                scaler=dict(mean=adapter.scaler.mean_, scale=adapter.scaler.scale_))
            torch.save(payload, path)
            adapter.config.dtaf_anchor_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertTrue(adapter._load_backbone_checkpoint(train))
            with self.assertRaisesRegex(ValueError, 'training data mismatch'):
                adapter._load_backbone_checkpoint(train + 1)
            adapter.config.memory_seed = 1
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                adapter._load_backbone_checkpoint(train)
            adapter.config.memory_seed = 2027
            adapter.config.patch_len = 4
            with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                adapter._load_backbone_checkpoint(train)
            adapter.config.patch_len = 8
            adapter.scaler.mean_ += 1
            with self.assertRaisesRegex(ValueError, 'scaler mismatch'):
                adapter._load_backbone_checkpoint(train)
            adapter.config.dtaf_anchor_sha256 = 'bad'
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                adapter._load_backbone_checkpoint(train)
            adapter.scaler.mean_ -= 1
            next(iter(payload['backbone_state'].values())).fill_(float('nan'))
            torch.save(payload, path)
            adapter.config.dtaf_anchor_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, 'nonfinite weights'):
                adapter._load_backbone_checkpoint(train)

    def test_coreg_fit_forecast_frozen_weights_and_cache_reuse(self):
        values = np.random.RandomState(7).randn(320, 2)
        frame = pd.DataFrame(values, index=pd.date_range('2020-01-01', periods=320, freq='h'))
        with tempfile.TemporaryDirectory() as temporary:
            options = dict(**SMALL, memory_embedding_dim=4, memory_encoder_hidden=8,
                memory_gate_hidden=8, memory_fusion_hidden=8, memory_topk=2,
                memory_gmb_size=200,
                memory_pcl_epochs=1, memory_pcl_batch_size=8,
                memory_cluster_iterations=2, memory_cache_root=temporary + '/memory',
                memory_backbone_checkpoint_root=temporary + '/anchor')
            adapter = DTAFCoReG(**options)
            adapter.forecast_fit(frame, train_ratio_in_tv=.75)
            model = adapter._unwrap_model()
            saved_anchor = torch.load(next((Path(temporary)/'anchor').glob('*.pt')),
                                      map_location='cpu', weights_only=True)
            for key, tensor in model.backbone.state_dict().items():
                torch.testing.assert_close(tensor.cpu(), saved_anchor['backbone_state'][key], rtol=0, atol=0)
            self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
            prediction = adapter.forecast(8, frame)
            self.assertEqual(prediction.shape, (8, 2))
            self.assertTrue(np.isfinite(prediction).all())
            self.assert_batch_forecast(adapter, frame)
            original_keys = model.memory_branch.relational_exact_branch.memory_keys.clone()
            reused = DTAFCoReG(**options, memory_require_existing_backbone_checkpoint=True,
                                memory_require_existing_cache=True)
            def no_pretrain(*args, **kwargs):
                raise AssertionError('An existing Anchor must not be trained again')
            native_stage = reused._train_stage
            def require_reuse(*args, **kwargs):
                if kwargs['loss_mode'] == 'base':
                    no_pretrain()
                return native_stage(*args, **kwargs)
            reused._train_stage = require_reuse
            reused.forecast_fit(frame, train_ratio_in_tv=.75)
            self.assertTrue(reused._backbone_checkpoint_used)
            torch.testing.assert_close(
                reused._unwrap_model().memory_branch.relational_exact_branch.memory_keys,
                original_keys, rtol=0, atol=0)
            self.assertTrue(np.isfinite(reused.forecast(8, frame)).all())


if __name__ == '__main__':
    unittest.main()
