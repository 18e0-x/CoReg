"""Core CoReG model primitives exposed independently from TFB adapters."""
from __future__ import annotations

from ._engine.geometry_model import GeometryLearnedFusion, GeometryModel
from ._engine.time_geometry import MultiscaleRetrievalGeometryModel

COREG_MODE = "cross_variable_dual_path"

__all__ = [
    "COREG_MODE",
    "GeometryModel",
    "GeometryLearnedFusion",
    "MultiscaleRetrievalGeometryModel",
]
