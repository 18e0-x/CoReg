# DTAF integration

## Entry points

| TFB model name | Behavior |
| --- | --- |
| `dtaf.DTAF` | Native DTAF training and forecasting |
| `dtaf.MicrobatchDTAF` | Native training with activation checkpointing over sample blocks |
| `coreg_public.DTAFCoReG` | Native Anchor pretraining or reuse, then frozen Backbone plus public CoReG |

No additional dependencies are required beyond the repository environment.
The model and layers live in `ts_benchmark/baselines/dtaf/`; the public adapter
is `ts_benchmark/baselines/coreg_public/dtaf.py`.

## Training behavior

For two stochastic DTAF predictions `p` and `p_r`, native pretraining minimizes:

```text
0.5 * (MAE(p, y) + MAE(p_r, y))
  + r_dropout * MSE(p, p_r)
  + kl * (KL(stables) + KL(stables_r))
```

The patch-pair KL mean uses an algebraically factorized reduction, avoiding
materializing every pair. `loss` must be `MAE`; replacing it with `MSE` would
change this objective and is rejected.

DTAFCoReG uses this objective for both Anchor training and Anchor validation.
After selecting the Anchor it freezes the Backbone parameters and trains the
public TimeGeo/RoleGeo retrieval and fusion model with MAE on the final prediction. The
native consistency and KL terms belong to Anchor pretraining, not the frozen
CoReG stage. For both training and validation, the CoReG objective is strictly
the Backbone's native loss of the final prediction against the target. There
are no auxiliary losses on the TimeGeo or RoleGeo fused predictions. All
seven adapters retain their native loss, including xPatch horizon weighting.

The reproduction alignment also preserves the original TimeGeo fusion
initialization and applies the aligned relation bias to both query keys and
historical cache keys. RoleGeo uses the original public normalization:
subtract the first-difference mean and divide by its root mean square.
Cache matching retains the original public behavior: compare the expected
fields except version and relational_predictive_contrast_* fields, and allow
extra fields. No additional exact metadata or historical-schema gate is used.
Historical v5 keys receive the relation bias after loading. Newly built v6
keys already contain it and reload unchanged, avoiding a second application.
Training checkpoint identity retains the original public signature behavior,
without an added protocol version or an extra nonfinite-loss guard.

The earlier local reproduction pilot used three-view supervision and a
different RoleGeo normalization. Its scores do not validate this final-only
loss configuration; full benchmark experiments have not been rerun for it.

## Example configuration

`config/dtaf_etth1_pl96.json` is an ETTh1 / PL96 **hyperparameter** file.
Architecture settings come from the ETTh1 DTAF shell configuration used in
the development workspace: patch length 8, k=3, KL coefficient 0.01, two
experts, KAN divisor 8. Its execution settings use the paired-study protocol:
sequence length 720, effective batch 64, learning rate 1e-4, at most 10 epochs,
patience 3 and seed 2027. These replace the source shell's sequence length,
batch, learning rate and patience; this is not its unmodified default run.
Do not reuse these architecture settings for other datasets or horizons;
use their respective DTAF source configurations.

The README gives the Bash TFB command. In PowerShell, load the JSON as one
argument using `$params = Get-Content config/dtaf_etth1_pl96.json -Raw`, then
pass `--model-hyper-params $params` with the same benchmark options.
Set both strategy horizon and model `pred_len` when changing PL. TFB's
`--seed 2027` sets the evaluation seed; `memory_seed` sets the public memory
and loader seed and is included explicitly in the example.

Direct Python use with an already loaded multivariate DataFrame:

```python
import json
from ts_benchmark.baselines.coreg_public import DTAFCoReG
from ts_benchmark.utils.random_utils import fix_random_seed

params = json.load(open("config/dtaf_etth1_pl96.json"))
fix_random_seed(2027)
params.update(
    memory_cache_root="/external/coreg/memory",
    memory_backbone_checkpoint_root="/external/coreg/anchors",
)
model = DTAFCoReG(**params)
model.forecast_fit(frame, train_ratio_in_tv=0.75)
prediction = model.forecast(96, frame)
```

`frame` contains numeric channels with a regular DatetimeIndex named `date`,
and excludes test rows. Predictions have shape `[96, channels]` in the
original data scale.

Use a validation split strictly between zero and one for staged CoReG training.
Scaling and memory construction use only the training partition. With raw
DTAF, use the same DataFrame contract and `dtaf.DTAF` class. The public geometry
engine requires sequence and prediction lengths divisible by 4, GMB size at
least 200, and sufficient non-overlapping same-channel neighbors.

## Anchor and cache reuse

Set `memory_backbone_checkpoint_root` to retain a public Anchor. A later run
with matching Backbone configuration and normalized training data loads it
instead of pretraining. `memory_cache_root` controls the public memory cache.
Use `memory_require_existing_backbone_checkpoint=true` and
`memory_require_existing_cache=true` in JSON when cache misses must fail
rather than compute. These checks do not skip training the CoReG fusion stage.
Keep cache directories isolated between implementations and use trusted cache
files, as the existing public engine loads PyTorch payloads.

An optional native signed Anchor can be supplied with **all** of:

| Parameter | Expected value |
| --- | --- |
| `dtaf_anchor_checkpoint` | Path to a trusted native Anchor payload |
| `dtaf_anchor_sha256` | SHA256 of that exact file |
| `dtaf_anchor_signature` | Expected payload signature string |
| `dtaf_anchor_train_hash` | SHA256 of contiguous float32 normalized training values |
| `dtaf_dataset` | Exact dataset identifier in its metadata |

The payload must contain `signature`, `metadata`, `backbone_state` and
`scaler` (`mean`, `scale`). Metadata must use schema `dtaf_native_anchor_v1`,
Backbone class `ts_benchmark.baselines.dtaf.anchor.DTAFBackbone`, and matching
`dataset`, `PL`, `seed` and every recorded `config` field. The adapter checks
the file hash, identity, configuration, normalized training hash, scaler,
finite weights and strict state-dict compatibility. This checks supplied
identity values; it is not a cryptographic authenticity signature.
Native payloads contain NumPy scaler arrays and require trusted
`torch.load(..., weights_only=False)` input. A raw state dict alone is not
this format. No native checkpoint is distributed with this implementation.

Public `memory_*` settings and caches are distinct from research
`pfrp_*`/`prism_*` settings. Cache files cannot be renamed or copied to make
them compatible. Importing a native Anchor does not imply that a research
retrieval cache or its scores are reproducible by this public engine.

## Microbatching and numerical limits

For `dtaf.MicrobatchDTAF`, set `dtaf_microbatch_size` explicitly to a positive
integer validated on your hardware. For DTAFCoReG the same optional setting
blocks **only the native Anchor objective**; the memory encoder, retrieval,
fusion and inference keep the public engine's own batch settings. It is not
a memory bound on the entire CoReG pipeline. `sample_num` must be zero when
using microbatching.

Sample-block losses are weighted by block size, including a final partial
block. There is one outer backward and one Adam update per effective batch.
Checkpoint recomputation preserves each block's dropout RNG. Different block
groupings can change dropout assignments and floating-point reductions; no
bitwise equality with an unchunked run is promised. The research fast runtime,
hardware capacity probes and disk prediction-cache runner are not included.

## Validation and provenance

`python -m unittest discover -s tests -v` runs CPU tests on synthetic series.
They check model discovery, native objective equivalence, KL values and
gradients, uneven microbatch gradients and one Adam step, training/validation/
forecasting through all three adapters, exact frozen Anchor weights, cache
reuse, and rejection of mismatched or nonfinite native Anchors. Benchmark
datasets and the completed study results are not touched. These checks do
not establish full-dataset metric parity or a maximum safe GPU batch size.

The model/layer sources were brought over from the workspace's existing TFB
DTAF baseline, retaining its architecture and state-dict names. Public changes
add the adapter and objective interface, validate native MAE and microbatch
settings, and allocate frequency tensors on the input's device and dtype.
The source tree excludes datasets, checkpoints, research results and local
experiment launchers. See `ts_benchmark/baselines/dtaf/NOTICE` for the inherited
license notice found alongside matching vendored baseline sources.
