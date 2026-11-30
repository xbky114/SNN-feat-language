# SNN Visual Tower with ANN Text Tower on ImageNet-1k

## Problem Statement

The repository currently supports a CLIP-style setup in which the visual and text towers follow the existing spiking implementation and the visual readout uses learned per-time-step weights. The next experiment requires an SNN visual tower paired with an ANN text tower, trained and evaluated on ImageNet-1k, while preserving the existing training behavior wherever it is not explicitly changed.

## Solution

Use a frozen, pretrained ANN CLIP as the teacher. Its ANN visual tower supplies the visual distillation targets and its ANN text tower supplies class-text features. Train an SNN visual student on ImageNet-1k, using eight repeated time steps for static images. Replace the learned time-step-weight visual readout with rate coding: average the eight time-step features and pass the result through a trainable linear projection. Run both pretraining and fine-tuning on the ImageNet-1k training split, and evaluate on the ImageNet-1k validation split.

## User Stories

1. As a researcher, I want the student visual tower to remain an SNN, so that I can measure spiking visual representations.
2. As a researcher, I want the text tower to be an ANN, so that text encoding is not confounded by temporal spiking behavior.
3. As a researcher, I want a frozen ANN CLIP visual tower to act as the distillation teacher, so that the student learns from a stable semantic representation.
4. As a researcher, I want the frozen ANN CLIP text tower to produce class-text features, so that image classification uses a consistent ANN text reference.
5. As a researcher, I want pretraining to use ImageNet-1k train images, so that the student learns on the target dataset.
6. As a researcher, I want fine-tuning to use the same ImageNet-1k training split, so that no additional training split is introduced.
7. As a researcher, I want final evaluation on ImageNet-1k validation images, so that results use the standard ImageNet-1k benchmark split.
8. As a researcher, I want static images replicated over eight time steps, so that the experiment uses `T=8` without introducing an event-camera input pipeline.
9. As a researcher, I want temporal outputs averaged into a firing-rate representation, so that the readout is rate-coded.
10. As a researcher, I want the rate representation passed through a trainable linear readout, so that projection to the CLIP feature dimension remains learnable.
11. As a researcher, I want the learned per-time-step weight layer removed from the visual readout, so that temporal aggregation is no longer a weighted sum.
12. As a researcher, I want the existing optimizer, scheduler, losses, image resizing, and other training settings preserved, so that comparisons isolate the requested architectural and dataset changes.
13. As a researcher, I want the existing pretraining-to-fine-tuning workflow preserved, so that new results remain comparable with prior experiments.
14. As a researcher, I want validation metrics available during both stages, so that checkpoints can be selected without updating parameters from validation data.
15. As a researcher, I want the design to allow a future CUB dataset adapter, so that adding CUB does not require changing the tower contract or readout.

## Implementation Decisions

- The teacher is the pretrained ANN CLIP model and is frozen throughout student training.
- The teacher ANN visual encoder provides pretraining distillation targets.
- The teacher ANN text encoder provides frozen class-text embeddings for classification in both stages.
- Only the visual SNN student is optimized; the ANN text tower and both teacher components remain frozen.
- Static inputs are replicated across `T=8` time steps.
- The visual SNN aggregates its per-time-step representation by arithmetic mean (rate coding).
- The aggregated representation is passed through a trainable linear projection to the CLIP embedding dimension.
- The existing learned time-step weight readout is removed from the visual path.
- Pretraining and fine-tuning both consume the official ImageNet-1k training split.
- Evaluation uses the official ImageNet-1k validation split; validation does not update parameters.
- Existing optimizer, scheduler, batch-size, epoch, image resize, loss, checkpoint, and other settings remain unchanged unless required to make the above contracts work.
- The dataset interface should keep the class and text-template contract generic enough to add CUB later.
- No implementation changes are made as part of this specification.

## Testing Decisions

- Test the visual encoder’s external output shape and finite values for `T=8` inputs.
- Test that temporal aggregation is the arithmetic mean and is independent of learned time-step parameters.
- Test that the visual readout exposes a trainable linear projection and produces the expected CLIP embedding dimension.
- Test that the ANN text encoder produces deterministic frozen class-text features and receives no gradients.
- Test that the teacher visual encoder receives no gradients during distillation.
- Test dataset split wiring: ImageNet train is used by both training stages and ImageNet validation is used for evaluation.
- Test a small end-to-end smoke path covering image preprocessing, student forward pass, text feature creation, logits, loss, backward pass, and spiking-state reset.
- Prefer existing repository training and evaluation utilities as test seams; add the smallest new seam around model construction or dataset selection only if needed.

## Out of Scope

- Implementing the code changes.
- Changing optimizer, scheduler, loss definitions, augmentation policy, image resolution, or training duration beyond the explicit requirements.
- Introducing Poisson encoding, event-camera data, or another input coding scheme.
- Training or fine-tuning the ANN text tower.
- Adding CUB support in this change; only preserving a clean extension point is required.
- Combining ImageNet train and validation data for optimization.

## Further Notes

ImageNet-1k’s official validation split is the final evaluation split for this experiment. The repository currently contains dataset-specific scripts and an existing visual/text model construction path; implementation should adapt those seams rather than create a second training architecture.
