"""Sample only training images for Ridge and verify the full evaluation set."""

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


def _stratified(dataset, count, rng):
    """Draw without replacement, taking one per remaining class in each round."""
    groups = defaultdict(list)
    for index in range(len(dataset)):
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


def validate_manifest(manifest, dataset=None):
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("dataset"), str)
            or manifest["dataset"] not in DATASETS
            or (dataset is not None and manifest["dataset"] != dataset)
            or manifest.get("fit_split") != "train"):
        raise ValueError("Invalid manifest: Ridge requires a matching dataset and fit_split=train")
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


def _verify_evaluation(dataset, manifest):
    ids = {dataset.image_id(i) for i in range(len(dataset))}
    if len(ids) != len(dataset) or ids != set(manifest["eval_ids"]):
        raise ValueError("Ridge manifest must cover the full validation or test set")


def _check_images(train, val, manifest):
    # Also catch distinct paths that resolve to the same image on disk.
    seen = set()
    for dataset, key in ((train, "fit_ids"), (val, "eval_ids")):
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
    """Sample train without replacement, or replay the training IDs of a saved fit."""
    manifest = _read_manifest(args)
    val = _loader(args, image_size, "val").dataset
    try:
        train = _loader(args, image_size, "train")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Ridge requires training data for {args.dataset}: {exc}") from exc

    if manifest is None:
        if args.samples < 1:
            raise ValueError("--samples must be positive")
        indices = _stratified(train.dataset, args.samples, random.Random(args.seed))
        manifest = {
            "dataset": args.dataset, "fit_split": "train",
            "seed": args.seed, "samples": args.samples,
            "fit_ids": [train.dataset.image_id(i) for i in indices],
            "eval_ids": [val.image_id(i) for i in range(len(val))],
        }
        validate_manifest(manifest, args.dataset)
    else:
        _verify_evaluation(val, manifest)
        indices = _indices(train, manifest["fit_ids"])
    _check_images(train.dataset, val, manifest)

    destination = manifest_path or Path(args.output).with_suffix(".split.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    loader = DataLoader(Subset(train.dataset, indices), batch_size=args.batch_size,
                        num_workers=args.workers)
    return loader, manifest


def evaluation_loader(args, image_size, manifest=None, *, shuffle=False):
    """A manifest verifies the evaluation set and never selects a subset."""
    manifest = _read_manifest(args, manifest)
    val = _loader(args, image_size, "val", shuffle=shuffle and manifest is None)
    if manifest is not None:
        _verify_evaluation(val.dataset, manifest)
    return val, manifest
