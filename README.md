# CoReG

CoReG combines multiscale temporal retrieval (TimeGeo) with retrieval trained
on cross-variable role responses (RoleGeo). Both paths retrieve historical
futures for the target variable. Each path combines its prediction with
the same frozen backbone forecast. The final prediction averages the two views.

## Supported models

The TFB adapters in `coreg_public` are `DLinearCoReG`, `PatchMLPCoReG`,
`iTransformerCoReG`, `xPatchCoReG`, `MICNCoReG`, `AmplifierCoReG` and
`DTAFCoReG`.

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
