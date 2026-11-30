# ImageNet / CUB SNN visual and ANN text implementation

Original spec: [SPEC_snn_visual_ann_text_imagenet.md](SPEC_snn_visual_ann_text_imagenet.md).
The user's subsequent CUB and article-configuration requests supersede the
original CUB exclusion and instruction to retain the old training schedules.
No external issue tracker is configured; completed tickets are resolved here.

- [x] T1: Eight-step visual SNN, arithmetic temporal mean, trainable projection;
  output, gradient and spiking-state reset tests passed.
- [x] T2: Frozen ANN image/text teacher and official ImageNet split/class
  contract; determinism, gradient isolation, split and label tests passed.
- [x] T3 (T1, T2): Working alignment, fine-tuning and evaluation entrypoints,
  checkpoint handoff, launch scripts and offline integration tests.
- [x] T4 (T3): Standards/spec review complete; initialization-seed regression
  fixed and verified through full local training runs.
- [x] T5: Offline CUB official, split-folder and Parquet adapters, common names,
  split validation, missing-training-data errors and class-order tests.
- [x] T6: Active training presets match the article's batch sizes, durations and
  learning rates: alignment 200 epochs, cosine 5e-3 to 5e-4 over the first 50
  epochs then fixed; fine-tuning 400 epochs at 5e-4. Scheduler tests verify the
  floor never rebounds. Prior experimental T=8 and original neuron equations
  remain intentional differences, documented in README.md.
- [x] T7 (T5, T6): imnet/cub CLI selection, ImageNet-only pretraining,
  CUB-train/cub separate roots, default 200-species common-name text labels,
  evaluation without training data, documentation and final review completed.

## Verification (2026-11-13, spikeclip environment)

- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q`:
  **42 passed**. Tests include ImageNet alignment → CUB fine-tuning → standalone
  evaluation, frozen teacher behavior, checkpoint selection, seed preservation,
  common-name joins, split integrity and article learning-rate schedules.
- Two-GPU CUDA AMP/SyncBatchNorm/DDP smoke: alignment, dual-loss fine-tuning,
  positive-angle gating, and uneven validation shards passed with tiny local
  models. Exact validation sample count verified.
- Actual ImageNet validation: 50,000 images / 1,000 classes; image decode verified.
  Generated meta.bin resides in the ignored local writable wrapper, leaving the
  external read-only source unchanged.
- Actual CUB test Parquet: 5,794 images; 200 species / 38 families / 13 orders;
  common-name ordering and sample decoding verified. Real CUB training download
  is user-managed; no dataset or model download was performed for this extension.
- Shell syntax, git whitespace checks and `python -m pip check` passed.
- Extension review found no blocking code issues; one stale launcher directory
  description was corrected. Full benchmark training was not run.

The original spec's Testing Decisions authorize the encoder, model construction,
dataset selection, and training/evaluation seams used above.
