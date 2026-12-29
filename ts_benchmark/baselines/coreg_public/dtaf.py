from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ts_benchmark.baselines.dtaf.anchor import DTAFBackbone, native_objective
from ts_benchmark.baselines.dtaf.dtaf import MODEL_HYPER_PARAMS
from ts_benchmark.baselines.dtaf.microbatch import microbatched_objective

from ._engine.memory_adapter import DLinearSameChannelMemoryFrozenBase
from ._engine.time_geometry import MultiscaleRetrievalGeometryModel


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class DTAFCoReG(DLinearSameChannelMemoryFrozenBase):
    MODEL_NAME = 'DTAFCoReG'
    BACKBONE_CLASS = DTAFBackbone
    MODEL_CLASS = MultiscaleRetrievalGeometryModel

    def __init__(self, **kwargs):
        super().__init__(**{**MODEL_HYPER_PARAMS, **kwargs})
        if self.config.loss != 'MAE':
            raise ValueError('DTAF uses its native MAE objective; loss must be MAE.')
        block = getattr(self.config, 'dtaf_microbatch_size', None)
        if block is not None:
            if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
                raise ValueError('dtaf_microbatch_size must be a positive integer.')
            if self.config.sample_num != 0:
                raise ValueError('DTAF microbatching requires sample_num=0.')
        if getattr(self.config, 'dtaf_anchor_checkpoint', None):
            required = ('dtaf_anchor_sha256', 'dtaf_anchor_signature',
                        'dtaf_anchor_train_hash', 'dtaf_dataset')
            missing = [name for name in required if not getattr(self.config, name, None)]
            if missing:
                raise ValueError(f'Signed DTAF Anchor requires: {missing}')

    def _stage_output_and_loss(self, batch_x, batch_y, index, criterion, loss_mode,
                               mode, batch_x_mark=None, batch_y_mark=None):
        if loss_mode != 'base':
            return super()._stage_output_and_loss(batch_x, batch_y, index, criterion,
                loss_mode, mode, batch_x_mark, batch_y_mark)
        backbone = self._unwrap_model().backbone
        block = getattr(self.config, 'dtaf_microbatch_size', None)
        if block is None:
            prediction, loss = native_objective(backbone, batch_x, batch_y, self.config)
        else:
            prediction, loss = microbatched_objective(backbone, batch_x, batch_y,
                                                     self.config, block)
        mae = F.l1_loss(prediction, batch_y)
        return loss, {'base': float(mae.detach()), 'additional': float((loss - mae).detach())}

    def _load_backbone_checkpoint(self, train_data):
        configured = getattr(self.config, 'dtaf_anchor_checkpoint', None)
        if not configured:
            return super()._load_backbone_checkpoint(train_data)
        path = Path(configured)
        if _sha256(path) != self.config.dtaf_anchor_sha256:
            raise ValueError(f'DTAF Anchor hash mismatch: {path}')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        meta = saved['metadata']
        if (saved['signature'] != self.config.dtaf_anchor_signature
                or meta['schema'] != 'dtaf_native_anchor_v1'
                or meta['dataset'] != self.config.dtaf_dataset
                or meta['PL'] != int(self.config.pred_len)
                or meta['seed'] != int(self.config.memory_seed)
                or meta['backbone_class'] !=
                   'ts_benchmark.baselines.dtaf.anchor.DTAFBackbone'):
            raise ValueError('DTAF Anchor identity mismatch.')
        mismatched = {key: (value, getattr(self.config, key, None))
                      for key, value in meta['config'].items()
                      if value != getattr(self.config, key, None)}
        if mismatched:
            raise ValueError(f'DTAF Anchor configuration mismatch: {mismatched}')
        values = np.ascontiguousarray(train_data.values, dtype=np.float32)
        if hashlib.sha256(values.view(np.uint8)).hexdigest() != self.config.dtaf_anchor_train_hash:
            raise ValueError('DTAF Anchor normalized training data mismatch.')
        if self.scaler is None:
            raise ValueError('DTAF Anchor requires its train-only scaler.')
        for key, actual in (('mean', self.scaler.mean_), ('scale', self.scaler.scale_)):
            if not np.array_equal(actual, saved['scaler'][key]):
                raise ValueError(f'DTAF Anchor scaler mismatch: {key}')
        state = saved['backbone_state']
        if any(not torch.isfinite(tensor).all() for tensor in state.values()):
            raise ValueError('DTAF Anchor contains nonfinite weights.')
        self._unwrap_model().backbone.load_state_dict(state, strict=True)
        return True


__all__ = ['DTAFCoReG']
