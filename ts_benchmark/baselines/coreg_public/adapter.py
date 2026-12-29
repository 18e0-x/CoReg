from __future__ import annotations

from ._engine.memory_adapter import (
    AmplifierSameChannelMemoryFrozenBase,
    DLinearSameChannelMemoryFrozenBase,
    MICNSameChannelMemoryFrozenBase,
    PatchMLPSameChannelMemoryFrozenBase,
    iTransformerSameChannelMemoryFrozenBase,
    xPatchSameChannelMemoryFrozenBase,
)
from ._engine.time_geometry import MultiscaleRetrievalGeometryModel
from .dtaf import DTAFCoReG


class _CoReGMixin:
    MODEL_CLASS = MultiscaleRetrievalGeometryModel

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class DLinearCoReG(_CoReGMixin, DLinearSameChannelMemoryFrozenBase):
    MODEL_NAME = "DLinearCoReG"


class PatchMLPCoReG(_CoReGMixin, PatchMLPSameChannelMemoryFrozenBase):
    MODEL_NAME = "PatchMLPCoReG"


class iTransformerCoReG(_CoReGMixin, iTransformerSameChannelMemoryFrozenBase):
    MODEL_NAME = "iTransformerCoReG"


class xPatchCoReG(_CoReGMixin, xPatchSameChannelMemoryFrozenBase):
    MODEL_NAME = "xPatchCoReG"


class MICNCoReG(_CoReGMixin, MICNSameChannelMemoryFrozenBase):
    MODEL_NAME = "MICNCoReG"


class AmplifierCoReG(_CoReGMixin, AmplifierSameChannelMemoryFrozenBase):
    MODEL_NAME = "AmplifierCoReG"


BACKBONE_ADAPTERS = {
    cls.MODEL_NAME: cls
    for cls in (
        DLinearCoReG,
        PatchMLPCoReG,
        iTransformerCoReG,
        xPatchCoReG,
        MICNCoReG,
        AmplifierCoReG,
        DTAFCoReG,
    )
}

__all__ = [*BACKBONE_ADAPTERS, "BACKBONE_ADAPTERS"]
