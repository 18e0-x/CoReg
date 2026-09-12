"""Independent public CoReG module and TFB adapters."""

from .adapter import (
    AmplifierCoReG,
    BACKBONE_ADAPTERS,
    DLinearCoReG,
    MICNCoReG,
    PatchMLPCoReG,
    iTransformerCoReG,
    xPatchCoReG,
)
from .protocol import BackboneForecastAdapter, CoReGModule
from .model import COREG_MODE

__all__ = [
    "BackboneForecastAdapter",
    "CoReGModule",
    "BACKBONE_ADAPTERS",
    "DLinearCoReG",
    "PatchMLPCoReG",
    "iTransformerCoReG",
    "xPatchCoReG",
    "MICNCoReG",
    "AmplifierCoReG",
    "COREG_MODE",
]
