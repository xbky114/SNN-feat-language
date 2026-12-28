"""Seeded, class-balanced Ridge fits and reusable evaluation image lists."""

import json
import random
from collections import defaultdict
from os.path import basename, normpath
from pathlib import Path

from torch.utils.data import DataLoader, Subset

from dataloader import CUB_Adapter, build_dataloader


def _image_id(dataset, sample):
    # CUB Parquet, test/ and images/ all address the same files by unique filename.
    return basename(sample[0]) if isinstance(dataset, CUB_Adapter) else normpath(sample[0])


def _loader(args, image_size, split, *, shuffle=False):
    if args.dataset == "cub" and split == "train":
        raise ValueError("CUB val and test are identical. Set --holdout-fraction to reserve images.")
    return build_dataloader(args.dataset, args.data, batch_size=args.batch_size,
                            image_size=image_size, num_workers=args.workers, split=split,
                            shuffle=shuffle)


def _stratified(dataset, candidates, count, rng):
    """Draw without replacement, taking one per remaining class in each round."""
    groups = defaultdict(list)
    for index in candidates:
        groups[dataset.samples[index][-1]].append(index)
    active = list(groups.values())
    for group in active:
        rng.shuffle(group)
    chosen = []
    while active and len(chosen) < count:
        rng.shuffle(active)
        for group in active:
            chosen.append(group.pop())
            if len(chosen) == count:
                break
        active = [group for group in active if group]
    return sorted(chosen)


def _subset(loader, indices):
    # Keep the original dataset intact: CUB's Parquet index is parallel to samples.
    subset = Subset(loader.dataset, indices)
    subset.class_names = loader.dataset.class_names
    subset.parent = loader.dataset.parent
    return DataLoader(subset, batch_size=loader.batch_size, num_workers=loader.num_workers)


def _make_split(args, image_size, val):
    rng = random.Random(args.seed)
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    fraction = args.holdout_fraction
    n = len(val.dataset)
    if fraction is None:
        try:
            train = _loader(args, image_size, "train")
        except FileNotFoundError as exc:
            raise ValueError("Missing training data. Set --holdout-fraction to split val.") from exc
        reserved = range(n)
        candidates = range(len(train.dataset))
    else:
        if not 0 < fraction < 1 or n < 2:
            raise ValueError("--holdout-fraction requires a value in (0, 1) and at least two images")
        train = val
        count = max(1, min(n - 1, round(n * fraction)))
        reserved = _stratified(val.dataset, range(n), count, rng)
        candidates = sorted(set(range(n)).difference(reserved))
    chosen = _stratified(train.dataset, candidates, args.samples, rng)
    manifest = {
        "dataset": args.dataset, "fit_split": "val" if train is val else "train",
        "seed": args.seed, "samples": args.samples, "holdout_fraction": fraction,
        "fit_ids": [_image_id(train.dataset, train.dataset.samples[i]) for i in chosen],
        "eval_ids": [_image_id(val.dataset, val.dataset.samples[i]) for i in reserved],
    }
    return _subset(train, chosen), manifest


def validate_manifest(manifest, dataset):
    if (not isinstance(manifest, dict) or manifest.get("dataset") != dataset
            or manifest.get("fit_split") not in ("train", "val")):
        raise ValueError(f"Invalid split manifest for {dataset}")
    for key in ("fit_ids", "eval_ids"):
        ids = manifest.get(key)
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(i, str) or i != normpath(i) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"Expected distinct image IDs in manifest {key}")
    if not set(manifest["fit_ids"]).isdisjoint(manifest["eval_ids"]):
        raise ValueError("Fit and evaluation images overlap in manifest")


def _read_manifest(args, manifest=None):
    if args.manifest is not None:
        saved = json.loads(Path(args.manifest).read_text())
        if manifest is not None and manifest != saved:
            raise ValueError("Provided manifest differs from the Ridge checkpoint")
        manifest = saved
    if args.manifest is not None or manifest is not None:
        validate_manifest(manifest, args.dataset)
    return manifest


def _indices(loader, ids):
    requested = set(ids)
    by_id = {name: i for i, sample in enumerate(loader.dataset.samples)
             if (name := _image_id(loader.dataset, sample)) in requested}
    try:
        return [by_id[name] for name in ids]
    except KeyError as exc:
        raise ValueError(f"Unknown image in manifest: {exc}") from exc


def fit_loader(args, image_size):
    """Reuse the exact saved sampling order, or create and save a split."""
    val = _loader(args, image_size, "val")
    manifest = _read_manifest(args)
    if manifest is None:
        loader, manifest = _make_split(args, image_size, val)
        validate_manifest(manifest, args.dataset)
    else:
        _indices(val, manifest["eval_ids"])
        train = val if manifest["fit_split"] == "val" else _loader(args, image_size, "train")
        loader = _subset(train, _indices(train, manifest["fit_ids"]))
    destination = Path(args.output).with_suffix(".split.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    return loader, manifest


def evaluation_loader(args, image_size, manifest=None, *, shuffle=False):
    """Use the full validation set unless a checkpoint or CLI specifies a split."""
    manifest = _read_manifest(args, manifest)
    val = _loader(args, image_size, "val", shuffle=shuffle and manifest is None)
    if manifest is not None:
        if manifest["fit_split"] == "val":
            _indices(val, manifest["fit_ids"])
        val = _subset(val, _indices(val, manifest["eval_ids"]))
    return val, manifest
