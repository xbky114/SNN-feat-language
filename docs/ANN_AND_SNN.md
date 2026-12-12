# Core implementation

The text encoder stays in the original CLIP model. The interface between
conversion and evaluation is a visual-only `SNNArtifact`. See the
[data flow](DATA_FLOW.md) for tensor shapes and the [user guide](USER.md)
for commands and output files.

## Where to make a change

The tree covers the main experiments and their shared modules.

```text
SNN-feat-language/
├── dataloader.py                 # Dataset registry, class hierarchy, image transforms
├── prompt.py                     # Class descriptions and text ensembles
├── eval_ann.py                   # ANN classification and metrics
├── eval_snn.py                   # Per-step classification and metrics
├── clip_with_snn_visual.py       # Batch reset, temporal coding, pooling and scoring
├── eval_ann_flops.py             # Dense visual operation count
├── eval_snn_sop.py               # Per-step visual counts on sampled images
├── op_count.py                   # Counting rules shared by the two counters
├── CLIPs/                        # CLIPAdapter and get_clip factory
│   ├── openai_rn50/              # CNN backbone and external attention pool
│   ├── openai_vit_L_14/          # ViT model and explicit attention operations
│   └── openai_vit_B_16/          # ViT-B/16 weights with the shared ViT adapter
├── get_snn.py                    # Conversion entry point and output writer
└── to_snn/
    ├── __init__.py               # Parameter loading and method dispatch
    ├── conversion_param_templates/ # Example YAML for each method
    ├── prototype.py              # ConversionTarget, ConversionPlan and SNNArtifact
    ├── DCGS/                     # Activation statistics and threshold estimation
    ├── MMSE/                     # Layerwise threshold search
    ├── ECMT/                     # ViT conversion and stateful compensation
    ├── neurons/                  # IF, MTH, TwoSide and optional fused kernels
    ├── coding.py                 # Full-history and incremental encoders
    └── spikeclip_visual.py        # Single-step Spikingformer
```

Both [ANN](../eval_ann.py) and [SNN](../eval_snn.py) implement `evaluate`.
Change both when changing a metric. Keep the order of `class_names` aligned
with the three label keys in [the loader](../dataloader.py). The SNN wrapper
reuses one image feature sequence across levels. It casts text features to
the image feature dtype for scoring. The enriched path does that cast in
`eval_snn.py` instead.

For operation counts, edit [`op_count.py`](../op_count.py). The counters see
the visual module alone. Changing the adapter's pooling boundary also changes
[which operations count](FLOPS_AND_SOP.md).

## CLIP backends

[`get_clip(name, **kwargs)`](../CLIPs/__init__.py) imports `CLIPs.<name>`,
calls `load` and checks for a `CLIPAdapter`. The adapter exposes the full
`model`, a `visual` module, an optional `pool` and a `conversion_plan()`.
It also provides the tokenizer, text and image encoders, logit scale and
input resolution. The root scripts use `dataloader.clip_preprocess` directly.
Changing the adapter's `preprocessing` alone will not change those inputs.

- [RN50](../CLIPs/openai_rn50/conversion.py) shares backbone weights with the
  ANN and leaves `attnpool` outside `CNNBackbone`. Its plan lists ReLU paths.
  The caller pools the coded feature map at each step using `pool_dtype`.
- [ViT-L/14](../CLIPs/openai_vit_L_14/conversion.py) returns a projected
  class-token vector and sets `pool` to `None`. [ViT-B/16](../CLIPs/openai_vit_B_16/__init__.py)
  inherits that interface. When renaming transformer operations, update
  `model.py`, `make_conversion_plan` and the checks in `ECMT/converter.py`
  together. The plan declares both `required_kinds` and `expected_paths`.

## Conversion methods

[`convert_clip`](../to_snn/__init__.py) loads the adapter, obtains its plan
and passes only the module named by `to_be_converted` to the chosen method.
A new `to_snn/<method>/` package exports a `ConversionParams` dataclass
(or defines it in `config.py`) and `convert(visual, plan, params, calibration_loader=...)`.
For a separate calibration split, supply your own `calibration_loader` here.

```python
from to_snn import convert_clip
from to_snn.DCGS import DCGSConversionParams

params = DCGSConversionParams(neuron="IF", time_steps=32)
artifact = convert_clip("openai_rn50", "DCGS", params, dataloader=calibration_loader)
```

[DCGS](../to_snn/DCGS/converter.py) and [MMSE](../to_snn/MMSE/converter.py)
require unique ReLU targets. [Validation](../to_snn/validation.py) rejects
registered max pooling (including adaptive and fractional variants), LayerNorm,
GELU, Softmax and attention modules, including CLIP's QuickGELU and attention
pool. Both methods share the single-step `IF` and `MTH` implementations.

- DCGS can reuse raw statistics. Call
  `collect_statistics(clip.visual, calibration_loader, clip.conversion_plan().targets)`,
  then use `save_statistics` and
  `load_statistics`. Pass the result to `to_snn.DCGS.convert` via `statistics=`
  with matching mode and level. Use `thresholds=` for fixed values instead.
- MMSE requires every ReLU and a re-iterable loader. Both passes must see the
  same samples and preprocessing. The converter checks sample and activation
  counts, then replaces the modules after all thresholds have been selected.
- [ECMT](../to_snn/ECMT/converter.py) wraps LayerNorm, QuickGELU and Softmax
  with `ExpectationCompensation`, and QK and AV with `MatrixProductCompensation`.
  The converted visual model runs in FP32. New stateful operators must clear
  their history in `reset_state()`.

## Artifact lifecycle

Return an `SNNArtifact` or `(artifact, info)`. [`save_conversion_result`](../get_snn.py)
checks that non-null `info` can be encoded as JSON without NaN or infinity
before writing either file. The checkpoint holds the visual model, including
threshold buffers, and the conversion parameters and plan when available.
Loading it requires the Python classes but no calibration loader or threshold cache.

```python
from to_snn.prototype import SNNArtifact

artifact.save(path)
visual = SNNArtifact.load(path, map_location="cpu")
visual.reset_state()
features = [visual(image) for _ in range(T)]
```

Each call advances one timestep on the same preprocessed batch.
[`CLIPWithSNNVisual.encode_image`](../clip_with_snn_visual.py) resets the
visual module at the batch boundary. The artifact walks its submodules and
calls their `reset_state()` methods.

## Temporal coding

Export a stateless [`CODING`](../to_snn/coding.py) instance for `eval_snn._coding`
to resolve by name. MMSE also checks `__all__` and the `_coding` suffix.
When adding a coding rule, review the IF and MTH branches of MMSE search.

- `update(previous, spike, t)` starts with `None` at step 1 and returns the
  first spike unchanged. Feed each result into the next call. Preserve shape,
  device and dtype, including FP16 and BF16. Do not mutate the inputs.
- `accumulate(spikes, time_dimention=0)` takes a tensor with a selectable time
  axis or a sequence with time on axis zero. Calling `rate_coding` or
  `differential_coding` directly uses this full-history interface.

The [recurrences](DATA_FLOW.md#时间维在哪里产生) and full-history reductions
can differ in rounding because the operation order and precision can differ.

## SpikeCLIP finetuned Spikingformer visual

[`SpikeCLIPVisual`](../to_snn/spikeclip_visual.py) uses width 384, eight
heads, four blocks, MLP ratio four and a 512-dimensional projection. It
resizes CLIP-normalized images to 32×32 by bilinear interpolation with
`align_corners=False`. Each call returns continuous projected features.
State persists beyond the eight training steps until reset.

The [local conversion helper](USER.md#spikeclip) requires an exact match of
visual keys and tensor shapes. It records the training length and neuron
settings. Evaluation needs SpikingJelly and the original ViT-B/16 text tower.
It does not import the training project.

### Independent real-data acceptance

The local, untracked `tests/verify_spikeclip.py` still passes `n_sop=0` to
`eval_snn.evaluate`. The current signature rejects it before the report is
written. This affects the verifier's smoke test, independently of classification.

The verifier is designed to compare the training `Vision_Encoder` at T=8
against the loaded visual on evenly spaced CUB samples, using identical
prompts, FP32, TF32 disabled and cosine tolerances `atol=1e-4`, `rtol=1e-4`.
Its intended report includes indices, prompts, hashes, cosine and scaled-logit
errors, finite values, shapes, T=1/8/16 prefixes and batch isolation checks.
It requires the training dependencies and paths for `--reference-root`,
`--checkpoint`, `--artifact`, CUB `--data` and `--output`. Defaults are
`--samples 16` and `--device cpu`. `--metadata-dir` overrides the hierarchy
metadata directory.
