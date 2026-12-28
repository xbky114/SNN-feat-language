"""Score all points against the same CLIP text embeddings and temperature."""

import torch
from torch.nn.functional import normalize

from prompt import build_vanilla_prompt, encode_enriched_prompts


class SemanticMetrics:
    @torch.no_grad()
    def __init__(self, clip, dataset, device, enriched_prompt=False):
        self.device = device
        self.scale = clip.logit_scale.exp()
        self.weights = torch.tensor([0., .5, 1.], device=device)
        self.index = {level: {name: i for i, name in enumerate(names)}
                      for level, names in dataset.class_names.items()}
        if enriched_prompt:
            self.text = encode_enriched_prompts(clip, dataset, device)
        else:
            self.text = {}
            for level, names in dataset.class_names.items():
                prompts = [build_vanilla_prompt(name) for name in names]
                # Bound the text encoder's working set for iNat's many classes.
                tokens = clip.tokenize(prompts)
                text = torch.cat([clip.encode_text(chunk.to(device)) for chunk in tokens.split(256)])
                self.text[level] = normalize(text, dim=-1)
        self.score_dtype = next(iter(self.text.values())).dtype
        self.samples = {}
        self.totals = {}

    @torch.no_grad()
    def update(self, predictions, batch):
        targets = {level: torch.tensor([ids[name] for name in batch[level]], device=self.device)
                   for level, ids in self.index.items()}
        for point, features in predictions.items():
            scaled = self.scale * normalize(features.to(dtype=self.score_dtype), dim=-1)
            correct, scores = [], []
            for level, target in targets.items():
                logits = scaled @ self.text[level].T
                correct.append((logits.argmax(dim=1) == target).sum())
                scores.append(logits.gather(1, target[:, None]))
            path = torch.cat(scores, dim=1)
            winners = path.argmax(dim=1)
            selected = [(winners == i).sum() for i in range(len(scores))]
            depth = (path.softmax(dim=1) * self.weights).sum(dtype=torch.float64)
            # Keep counters on device until the end of the entire curve.
            values = torch.stack([*correct, *selected, depth])
            self.totals[point] = self.totals.get(point, 0) + values
            self.samples[point] = self.samples.get(point, 0) + len(features)

    def summary(self, point):
        means = (self.totals[point] / self.samples[point]).tolist()
        return {
            "accuracy": dict(zip(self.index, means[:3])),
            "selectivity": dict(zip(self.index, means[3:6])),
            "semantic_depth": means[6],
        }
