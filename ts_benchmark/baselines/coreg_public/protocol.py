from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np
import torch
from torch import nn


@runtime_checkable
class BackboneForecastAdapter(Protocol):

    def fit(self, train_valid_data, train_ratio_in_tv: float = 1.0) -> None:
        ...

    def predict_tensor(self, history: torch.Tensor) -> torch.Tensor:
        ...

    def forecast(
        self,
        horizon: int,
        series,
        *,
        covariates: Optional[dict] = None,
    ) -> np.ndarray:
        ...


class CoReGModule(nn.Module):

    def __init__(self, backbone: BackboneForecastAdapter):
        super().__init__()
        if not isinstance(backbone, nn.Module):
            raise TypeError("backbone must be a torch.nn.Module adapter")
        self.backbone = backbone

    def predict_tensor(self, history: torch.Tensor) -> torch.Tensor:
        prediction = self.backbone.predict_tensor(history)
        if prediction.ndim != 3:
            raise ValueError(
                "Backbone predictions must have shape [batch, horizon, channels]"
            )
        return prediction
