# CoReG: Complementary Retrieval Geometries for Forecasting

CoReG is a retrieval-enhancement module for the TFB evaluation and
rolling-forecast architecture. It supports six forecasting backbones and their
CoReG-enhanced versions.

## Models

Original implementations: `DLinear`, `PatchMLP`, `iTransformer`, `xPatch`,
`MICN`, and `Amplifier`.

Public adapters: `DLinearCoReG`, `PatchMLPCoReG`, `iTransformerCoReG`,
`xPatchCoReG`, `MICNCoReG`, and `AmplifierCoReG`.

The released configuration is `full_aligned`, using the aligned RoleGeo path
(`cross_variable_dual_path_reproduced`).

## Quick start

```bash
conda env create -f environment.yml
conda activate coreg-local
python -c "from ts_benchmark.baselines.coreg_public import BACKBONE_ADAPTERS; print(sorted(BACKBONE_ADAPTERS))"
```

The environment is defined in `environment.yml` with Python 3.10.20 and
PyTorch 2.4.1.

```python
from ts_benchmark.baselines.coreg_public import DLinearCoReG
model = DLinearCoReG(seq_len=96, pred_len=96, enc_in=7, c_out=7,
                     batch_size=32, num_epochs=10)
```

Run original and enhanced models through the TFB rolling-forecast runner with
the same data, split, loss, and metric settings.

## Layout

- `ts_benchmark/evaluation/`: TFB evaluation runtime.
- `ts_benchmark/baselines/`: six original backbones.
- `ts_benchmark/baselines/coreg_public/`: independent CoReG module.
- `config/`: forecast configuration files.
- `scripts/audit_release.py`: public dependency audit.
- `tests/test_public_coreg.py`: adapter smoke checks.

Datasets, checkpoints, caches, logs, and results are kept outside the source
tree.

## Citation

Please cite the CoReG paper and the underlying TFB benchmark.

