from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ts_benchmark.baselines.coreg_public._engine.memory_branch import MultivariateMemoryBranch
from ts_benchmark.baselines.time_series_library.models.DLinear import DLinear


class MemoryFusion(nn.Module):
    def __init__(self, topk: int, hidden_dim: int, context_mode: str = "none"):
        super().__init__()
        if context_mode not in {"none", "mean_other_scores"}:
            raise ValueError(
                "memory_fusion_context must be 'none' or 'mean_other_scores'."
            )
        self.topk = int(topk)
        self.context_mode = context_mode
        input_dim = self.topk * (2 if context_mode == "mean_other_scores" else 1)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1),
        )
        if context_mode == "mean_other_scores":
            # Preserve the original fusion function at initialization; training
            # can learn to use cross-channel evidence when it is useful.
            nn.init.zeros_(self.network[0].weight[:, self.topk :])

    def _features(self, retrieval_scores: torch.Tensor) -> torch.Tensor:
        if self.context_mode == "none":
            return retrieval_scores
        _, channels, _ = retrieval_scores.shape
        if channels <= 1:
            context = torch.zeros_like(retrieval_scores)
        else:
            context = (
                retrieval_scores.sum(dim=1, keepdim=True) - retrieval_scores
            ) / float(channels - 1)
        return torch.cat([retrieval_scores, context], dim=-1)

    def forward(
        self,
        retrieval_pred: torch.Tensor,
        base_pred: torch.Tensor,
        retrieval_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, pred_len, channels = base_pred.shape
        features = self._features(retrieval_scores)
        branch_weights = self.network(features.reshape(batch_size * channels, -1))
        branch_weights = branch_weights.reshape(batch_size, channels, 2)
        branches = torch.stack([retrieval_pred, base_pred], dim=-1)
        prediction = torch.sum(branches * branch_weights.unsqueeze(1), dim=-1)
        return prediction, branch_weights


class DLinearMemoryModel(nn.Module):
    """Forecasting backbone with a parallel multivariate Memory branch."""

    def __init__(self, configs, backbone_class: type[nn.Module] = DLinear):
        super().__init__()
        self.pred_len = int(configs.pred_len)
        self.fusion_mode = "learned"
        self.backbone = backbone_class(configs)
        self.backbone_name = backbone_class.__name__
        configs.memory_retrieval_scope = "same_channel"
        self.memory_branch = MultivariateMemoryBranch(configs)
        self.fusion = MemoryFusion(
            self.memory_branch.topk,
            int(getattr(configs, "memory_fusion_hidden", 128)),
            str(getattr(configs, "memory_fusion_context", "none")),
        )

    def prepare_memory(self, values: np.ndarray, device: torch.device) -> None:
        self.memory_branch.prepare_memory(values, device)


    def forward(
        self,
        x_enc: torch.Tensor,
        index: torch.Tensor | None = None,
        mode: str = "train",
        return_branches: bool = False,
        x_mark_enc: torch.Tensor | None = None,
        x_mark_dec: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_dec = None
        if x_mark_dec is not None:
            label_len = max(0, x_mark_dec.shape[1] - self.pred_len)
            history = x_enc[:, -label_len:, :] if label_len else x_enc[:, :0, :]
            x_dec = torch.cat(
                [history, x_enc.new_zeros(x_enc.shape[0], self.pred_len, x_enc.shape[2])],
                dim=1,
            )
        base_pred = self.backbone(x_enc, x_mark_enc, x_dec, x_mark_dec)
        retrieval_pred, retrieval_scores, diagnostics = self.memory_branch(
            x_enc, index, mode
        )
        prediction, branch_weights = self.fusion(
            retrieval_pred, base_pred, retrieval_scores
        )
        self._last_branch_weights = branch_weights

        prediction = prediction[:, -self.pred_len :, :]
        if return_branches:
            return prediction, base_pred, retrieval_pred
        return prediction


