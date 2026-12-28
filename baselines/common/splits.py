"""Seeded, class-balanced Ridge fits and reusable evaluation image lists."""

import json
import random
from collections import defaultdict
from os.path import normpath
from pathlib import Path

from torch.utils.data import DataLoader, Subset

from dataloader import DATASETS, build_dataloader


def _loader(args, image_size, split, *, shuffle=False):
    return build_dataloader(args.dataset, args.data, batch_size=args.batch_size,
                            image_size=image_size, num_workers=args.workers, split=split,
                            shuffle=shuffle)


def _require_training_split(adapter):
    if not getattr(adapter, "has_train_split", True):
        raise ValueError("No independent training split. Set --holdout-fraction to reserve images.")


def _stratified(dataset, candidates, count, rng):
    """Draw without replacement, taking one per remaining class in each round."""
    groups = defaultdict(list)
    for index in candidates:
        groups[dataset.fine_class(index)].append(index)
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
        _require_training_split(val.dataset)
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
        "fit_ids": [train.dataset.image_id(i) for i in chosen],
        "eval_ids": [val.dataset.image_id(i) for i in reserved],
    }
    return _subset(train, chosen), manifest


def validate_manifest(manifest, dataset=None):
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("dataset"), str)
            or manifest["dataset"] not in DATASETS
            or (dataset is not None and manifest["dataset"] != dataset)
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
    if (type(manifest.get("seed")) is not int or type(manifest.get("samples")) is not int
            or manifest["samples"] < len(manifest["fit_ids"])):
        raise ValueError("Invalid Ridge manifest seed or sample limit")
    if "holdout_fraction" not in manifest:
        raise ValueError("Missing holdout_fraction in Ridge manifest")
    fraction = manifest["holdout_fraction"]
    if manifest["fit_split"] == "val":
        if not isinstance(fraction, float) or not 0 < fraction < 1:
            raise ValueError("Invalid Ridge manifest holdout fraction")
    elif fraction is not None:
        raise ValueError("Independent training manifest cannot have a holdout fraction")
    else:
        _require_training_split(DATASETS[manifest["dataset"]])


def _check_images(dataset, manifest):
    if manifest["fit_split"] == "train":
        _require_training_split(dataset)
    seen = set()
    for key in ("fit_ids", "eval_ids"):
        for image in dataset.resolve_image_ids(manifest[key]):
            if image in seen:
                raise ValueError(f"Image paths overlap in manifest: {image}")
            seen.add(image)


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
    by_id = {name: i for i in range(len(loader.dataset))
             if (name := loader.dataset.image_id(i)) in requested}
    try:
        return [by_id[name] for name in ids]
    except KeyError as exc:
        raise ValueError(f"Unknown image in manifest: {exc}") from exc


def fit_loader(args, image_size, *, manifest_path=None):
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
    _check_images(val.dataset, manifest)
    destination = manifest_path or Path(args.output).with_suffix(".split.json")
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
        indices = _indices(val, manifest["eval_ids"])
        _check_images(val.dataset, manifest)
        val = _subset(val, indices)
    return val, manifest
