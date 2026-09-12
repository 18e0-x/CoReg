# CoReG

CoReG is a complete retrieval module for the TFB time-series forecasting
runtime. It keeps the original implementations of the supported forecasting
backbones and provides a formal CoReG integration for each one.

## Supported models

The original backbones are available through the existing TFB baseline
implementations:

- DLinear
- PatchMLP
- iTransformer
- xPatch
- MICN
- Amplifier

The corresponding CoReG models are:

- `DLinearCoReG`
- `PatchMLPCoReG`
- `iTransformerCoReG`
- `xPatchCoReG`
- `MICNCoReG`
- `AmplifierCoReG`

Each CoReG model uses the same backbone implementation and TFB data contract
as its original counterpart. The CoReG module adds the complete formal memory
and retrieval path: predictive memory construction, fixed `(4, 2, 1)` temporal
geometry, relational geometry, same-channel retrieval, independent readout,
and dual-path fusion.

## Installation

Create the local environment with:

```bash
conda env create -f environment.yml
conda activate coreg-local
```

The package can then be imported with:

```bash
python -c "from ts_benchmark.baselines.coreg_public import BACKBONE_ADAPTERS; print(sorted(BACKBONE_ADAPTERS))"
```

## Running TFB

Use the TFB benchmark entry point with one of the forecast configuration files
under `config/`. Raw and CoReG models are selected through the normal TFB model
configuration. Datasets, caches, checkpoints, logs, and result directories
should be stored outside the source tree.

## Source layout

`ts_benchmark/baselines/` contains the original backbone implementations.
`ts_benchmark/baselines/coreg_public/` contains the standalone CoReG module and
the six TFB adapters. `config/` contains forecast configurations and
`scripts/run_benchmark.py` is the TFB execution entry point.
