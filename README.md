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

### DTAF

The native `dtaf.DTAF` and `coreg_public.DTAFCoReG` adapters are available.
DTAFCoReG pretrains with the native dual-forward MAE, consistency and KL
objective, then freezes that Backbone for the public CoReG stage. It can reuse
a matching saved Anchor instead of pretraining again.

For example, from the repository root in Bash:

```bash
python scripts/run_benchmark.py \
  --config-path rolling_forecast_config.json \
  --data-name-list ETTh1.csv \
  --strategy-args '{"horizon":96}' --seed 2027 \
  --model-name coreg_public.DTAFCoReG \
  --model-hyper-params "$(cat config/dtaf_etth1_pl96.json)" \
  --num-workers 1 --timeout 60000 --save-path ETTh1/DTAFCoReG
```

Place `ETTh1.csv` in `dataset/forecasting/`. Use `--model-name dtaf.DTAF`
for the native backbone. The example uses a 720-step input and a 96-step
forecast. For other tasks, set both the strategy horizon and model
`pred_len` and supply the corresponding backbone settings.

## Reproducibility

RoleGeo uses L2-normalized encoder outputs for both queries and stored
keys. Cross-variable relations guide contrastive training. This corrects
the variable-specific key offset in the earlier public implementation.
Use a fresh `memory_cache_root` and retrain fusion when upgrading.
RoleGeo cache version 7 rejects older cache metadata. Matching frozen
backbone checkpoints can still be reused via `memory_backbone_checkpoint_root`.

The repository includes an example configuration. Datasets, trained
checkpoints and experiment outputs are external. The full benchmark has
not been rerun with this public revision.

## Source layout

`ts_benchmark/baselines/` contains the original backbone implementations.
`ts_benchmark/baselines/coreg_public/` contains the standalone CoReG module and
the seven TFB adapters. `config/` contains forecast configurations and
`scripts/run_benchmark.py` is the TFB execution entry point.
