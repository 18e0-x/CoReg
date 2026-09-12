from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ts_benchmark.baselines.coreg_public._engine.memory_branch import _normalize_series
from ts_benchmark.baselines.coreg_public._engine.geometry_branch import GeometryBranch
from ts_benchmark.baselines.coreg_public._engine.geometry_model import GeometryLearnedFusion, GeometryModel


def block_mean_repeat(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Return a non-overlapping block average expanded to the input length."""
    factor = int(factor)
    if factor <= 0 or x.shape[-1] % factor:
        raise ValueError(
            f"factor={factor} must divide temporal length {x.shape[-1]}"
        )
    if factor == 1:
        return x
    shape = (*x.shape[:-1], x.shape[-1] // factor, factor)
    return x.reshape(shape).mean(dim=-1).repeat_interleave(factor, dim=-1)


def temporal_laplacian(x: torch.Tensor, factors: tuple[int, ...]) -> torch.Tensor:
    """Split a trajectory into additive coarse-to-fine temporal components."""
    factors = tuple(sorted({int(value) for value in factors}, reverse=True))
    if not factors or factors[-1] != 1:
        raise ValueError("multiscale factors must contain 1")
    lowpasses = [block_mean_repeat(x, factor) for factor in factors]
    components = [lowpasses[0]]
    components.extend(
        lowpasses[index] - lowpasses[index - 1]
        for index in range(1, len(lowpasses))
    )
    return torch.stack(components, dim=0)


def temporal_laplacian_component(
    x: torch.Tensor, factors: tuple[int, ...], index: int
) -> torch.Tensor:
    """Return one Laplacian component without materializing the other bands."""
    factors = tuple(sorted({int(value) for value in factors}, reverse=True))
    if not factors or factors[-1] != 1:
        raise ValueError("multiscale factors must contain 1")
    if not 0 <= int(index) < len(factors):
        raise IndexError("Laplacian component index is out of range")
    factor = factors[int(index)]
    lowpass = block_mean_repeat(x, factor)
    if index == 0:
        return lowpass
    return lowpass - block_mean_repeat(x, factors[int(index) - 1])


class DualPathFusion(nn.Module):
    """Independent Learned Fusion heads for multiscale and relational paths."""

    def __init__(self, topk: int, hidden_dim: int, pred_len: int):
        super().__init__()
        from ts_benchmark.baselines.coreg_public._engine.geometry_model import GeometryLearnedFusion

        self.multiscale = GeometryLearnedFusion(topk, hidden_dim)
        self.relational = GeometryLearnedFusion(topk, hidden_dim)
        self.horizon_logits = nn.Parameter(torch.zeros(int(pred_len)))

    @property
    def context_mode(self) -> str:
        return "none"


class MultiscaleRetrievalGeometryBranch(GeometryBranch):
    """Formal same-channel TimeGeo retrieval over additive temporal scales."""

    def __init__(self, configs):
        super().__init__(configs)
        self.scale_factors = (4, 2, 1)
        for factor in self.scale_factors:
            if self.seq_len % factor or self.pred_len % factor:
                raise ValueError(f"scale factor {factor} must divide seq_len and pred_len")
        self.multiscale_mode = "cross_variable_dual_path"
        self.multiscale_stream_rows = int(getattr(configs, "Geometry_multiscale_stream_rows", 2048))
        if self.multiscale_stream_rows <= 0:
            raise ValueError("Geometry_multiscale_stream_rows must be positive")
        self.register_buffer("multiscale_memory_keys", torch.empty(0, 0, self.embedding_dim), persistent=False)
        self._scale_key_build_seconds = 0.0
        self._scale_candidate_overlap_sum = 0.0
        self._scale_candidate_overlap_count = 0
        self.relational_exact_branch = None

    def _query_views(self, x_norm: torch.Tensor) -> torch.Tensor:
        return temporal_laplacian(x_norm, self.scale_factors)

    def _future_views(self, future: torch.Tensor) -> torch.Tensor:
        return temporal_laplacian(future, self.scale_factors)

    def _future_view_at(self, future: torch.Tensor, scale: int) -> torch.Tensor:
        return temporal_laplacian_component(future, self.scale_factors, scale)

    def _encode_multiscale_memory(self, values: np.ndarray, device: torch.device) -> torch.Tensor:
        values_tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        pair_ids = self.memory_starts.cpu() * self.channels + self.memory_channels.cpu()
        outputs = [[] for _ in self.scale_factors]
        self.encoder.to(device)
        self.encoder.eval()
        with torch.no_grad():
            for start in range(0, pair_ids.numel(), self.encode_batch_size):
                current = pair_ids[start:start + self.encode_batch_size]
                history = self._gather_pairs(values_tensor, current, self.seq_len, 0).to(device)
                _, _, history_norm = _normalize_series(history)
                for scale, view in enumerate(self._query_views(history_norm)):
                    _, _, view_norm = _normalize_series(view)
                    outputs[scale].append(self._truth_keys(view_norm).cpu())
        self.encoder.cpu()
        return torch.stack([torch.cat(part, dim=0) for part in outputs])

    def prepare_memory(self, values: np.ndarray, device: torch.device) -> None:
        import time
        super().prepare_memory(values, device)
        started = time.perf_counter()
        self.multiscale_memory_keys = self._encode_multiscale_memory(values, device)
        self._scale_key_build_seconds = time.perf_counter() - started

    def _mask_overlap(self, similarity, index, batch_size, mode, memory_indices):
        if mode != "train":
            return similarity
        if index is None:
            raise ValueError("Training Geometry retrieval requires window indices.")
        query_starts = index.to(similarity.device).reshape(batch_size, 1, 1)
        memory_starts = self.memory_starts[memory_indices].unsqueeze(0)
        overlap = torch.abs(query_starts - memory_starts) < self.total_window
        return similarity.masked_fill(overlap.reshape(batch_size * self.channels, -1), float("-inf"))

    def _similarity(self, query_keys, memory_keys, batch_size):
        similarity = torch.bmm(query_keys.reshape(batch_size, self.channels, -1).permute(1, 0, 2), memory_keys.transpose(1, 2))
        return similarity.permute(1, 0, 2).reshape(batch_size * self.channels, -1)
    def _retrieve_one_scale(
        self,
        query_view: torch.Tensor,
        memory_keys: torch.Tensor,
        future_scale: int,
        index: torch.Tensor | None,
        mode: str,
        batch_size: int,
        memory_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        factor = self.scale_factors[future_scale]
        _, _, query_for_key = _normalize_series(query_view)
        query_keys = self._truth_keys(query_for_key)
        similarity = self._similarity(query_keys, memory_keys, batch_size)
        similarity = self._mask_overlap(similarity, index, batch_size, mode, memory_indices)
        topk_similarity, local_indices = torch.topk(similarity, self.topk, dim=1)
        if not bool(torch.isfinite(topk_similarity).all()):
            raise RuntimeError("Multiscale Geometry has insufficient legal neighbors")
        query_channels = torch.arange(self.channels, device=query_view.device)
        query_channels = query_channels.unsqueeze(0).expand(batch_size, -1).reshape(-1)
        topk_indices = memory_indices[query_channels.unsqueeze(1), local_indices]
        first_layer = self.confidence_gate[0]
        query_count = query_for_key.shape[0]
        stream_rows = min(self.multiscale_stream_rows, query_count)
        retrieved_parts, score_parts = [], []
        for begin in range(0, query_count, stream_rows):
            end = min(begin + stream_rows, query_count)
            rows = slice(begin, end)
            topk_future = self._future_view_at(self.memory_future[topk_indices[rows]], future_scale)
            query_hidden = F.linear(query_for_key[rows], first_layer.weight[:, :self.seq_len], first_layer.bias).unsqueeze(1)
            future_hidden = F.linear(topk_future, first_layer.weight[:, self.seq_len:], None)
            confidence = self.confidence_gate[3](self.confidence_gate[2](self.confidence_gate[1](query_hidden + future_hidden))).squeeze(-1)
            adjusted = self._adjust_retrieval_scores(topk_similarity[rows], confidence)
            weights = self._compute_neighbor_weights(adjusted)
            retrieved_parts.append(torch.sum(weights.unsqueeze(-1) * topk_future, dim=1))
            score_parts.append(adjusted)
        return torch.cat(retrieved_parts, dim=0), torch.cat(score_parts, dim=0), topk_indices, None

    def forward(self, x, index, mode):
        if not self._prepared or self.multiscale_memory_keys.numel() == 0:
            raise RuntimeError("Multiscale Geometry memory is not prepared")
        batch_size, seq_len, channels = x.shape
        if seq_len != self.seq_len or channels != self.channels:
            raise ValueError("Multiscale Geometry input shape mismatch")
        x_ci = x.permute(0, 2, 1).reshape(batch_size * channels, seq_len)
        query_mean, query_std, x_norm = _normalize_series(x_ci)
        memory_indices = self._same_channel_memory_indices
        scale_keys = self.multiscale_memory_keys[:, memory_indices]
        query_views = self._query_views(x_norm)
        retrieved_total = None
        score_scales = []
        scale_indices = []
        for scale, query_view in enumerate(query_views):
            retrieved, scores, selected, _ = self._retrieve_one_scale(
                query_view,
                scale_keys[scale],
                scale,
                index,
                mode,
                batch_size,
                memory_indices,
            )
            retrieved_total = retrieved if retrieved_total is None else retrieved_total + retrieved
            score_scales.append(scores)
            scale_indices.append(selected)
        retrieved = retrieved_total
        fusion_scores = torch.stack(score_scales).mean(dim=0)
        output_scale, output_shift = self.output_gate(x_norm)
        retrieved = retrieved * output_scale + output_shift
        retrieved = retrieved * query_std + query_mean
        retrieval_pred = retrieved.reshape(batch_size, channels, self.pred_len).permute(0, 2, 1).contiguous()
        self._last_confidence_execution = "factorized"
        self._last_scale_indices = scale_indices
        self._last_scale_scores = score_scales
        diagnostics = {
            "confidence_mean": fusion_scores.detach().mean(),
            "same_channel_ratio": x_norm.new_ones(()),
        }
        return retrieval_pred, fusion_scores.reshape(batch_size, channels, -1), diagnostics

    def get_memory_summary(self) -> dict[str, Any]:
        summary = super().get_memory_summary()
        summary.update({
            "architecture": "MultiscaleRetrievalGeometry",
            "coreg_geometry_path": self.multiscale_mode,
            "Geometry_multiscale_factors": list(self.scale_factors),
            "Geometry_multiscale_key_build_seconds": self._scale_key_build_seconds,
            "Geometry_multiscale_target_owned_future": True,
        })
        return summary

class MultiscaleRetrievalGeometryModel(GeometryModel):
    def __init__(self, configs, backbone_class: type[nn.Module]):
        relational_reference = None
        from ts_benchmark.baselines.coreg_public._engine.role_geometry import RelationalPredictiveContrastGeometryModel
        reference_config = copy.deepcopy(configs)
        configured_relation_root = getattr(configs, "memory_relational_contrast_cache_root", None)
        reference_config.memory_cache_root = str(configured_relation_root or (Path(getattr(configs, "memory_cache_root", ".memory_cache")) / "dual_path_relational_aligned"))
        cpu_reference_rng = torch.random.get_rng_state()
        cuda_reference_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            torch.manual_seed(int(getattr(configs, "memory_seed", 2027)))
            relational_reference = RelationalPredictiveContrastGeometryModel(
                reference_config, backbone_class=backbone_class
            )
        finally:
            torch.random.set_rng_state(cpu_reference_rng)
            if cuda_reference_rng is not None:
                torch.cuda.set_rng_state_all(cuda_reference_rng)
        super().__init__(configs, backbone_class=backbone_class)
        original_branch = self.memory_branch
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            branch = MultiscaleRetrievalGeometryBranch(configs)
            branch.load_state_dict(original_branch.state_dict(), strict=False)
            self.memory_branch = branch
        finally:
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
        self.fusion = DualPathFusion(self.memory_branch.topk, int(getattr(configs, "memory_fusion_hidden", 128)), self.pred_len)
        self.fusion.multiscale = GeometryLearnedFusion(self.memory_branch.topk, int(getattr(configs, "memory_fusion_hidden", 128)))
        self.memory_branch.relational_exact_branch = relational_reference.memory_branch
        self.fusion.relational = relational_reference.fusion

    def prepare_memory(self, values: np.ndarray, device: torch.device) -> None:
        self.memory_branch.prepare_memory(values, device)
        self.memory_branch.relational_exact_branch.prepare_memory(values, device)

    def forward(self, x_enc, index=None, mode="train", return_branches=False, x_mark_enc=None, x_mark_dec=None):
        x_dec = None
        if x_mark_dec is not None:
            label_len = max(0, x_mark_dec.shape[1] - self.pred_len)
            history = x_enc[:, -label_len:, :] if label_len else x_enc[:, :0, :]
            x_dec = torch.cat([history, x_enc.new_zeros(x_enc.shape[0], self.pred_len, x_enc.shape[2])], dim=1)
        base_pred = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
        multiscale_pred, multiscale_scores, _ = self.memory_branch(x_enc, index, mode)
        relational_pred, relational_scores, _ = self.memory_branch.relational_exact_branch(x_enc, index, mode)
        multiscale_fused, multiscale_weights = self.fusion.multiscale(multiscale_pred, base_pred, multiscale_scores)
        relational_fused, relational_weights = self.fusion.relational(relational_pred, base_pred, relational_scores)
        prediction = 0.5 * (multiscale_fused + relational_fused)
        prediction = prediction[:, -self.pred_len:, :]
        if return_branches:
            return prediction, base_pred, 0.5 * (multiscale_pred + relational_pred)
        return prediction
