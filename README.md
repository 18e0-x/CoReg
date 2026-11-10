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
- DTAF

The corresponding CoReG models are:

- `DLinearCoReG`
- `PatchMLPCoReG`
- `iTransformerCoReG`
- `xPatchCoReG`
- `MICNCoReG`
- `AmplifierCoReG`
- `DTAFCoReG`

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

Use `--model-name dtaf.DTAF` for the native Backbone. The example JSON contains
model hyperparameters, not an evaluation config. Place ETTh1 in the existing
TFB `dataset/forecasting/` layout (or link that directory to external data).
For Windows, Python usage, cache reuse, microbatching and the scope of
reproduction, see [DTAF integration](docs/dtaf.md).

Run the synthetic integration tests without benchmark data:

```bash
python -m unittest discover -s tests -v
```

## Source layout

`ts_benchmark/baselines/` contains the original backbone implementations.
`ts_benchmark/baselines/coreg_public/` contains the standalone CoReG module and
the seven TFB adapters. `config/` contains forecast configurations and
`scripts/run_benchmark.py` is the TFB execution entry point.
