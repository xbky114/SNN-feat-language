"""Load SHiNe's COCO detection splits and released category hierarchies."""
from collections import defaultdict
from itertools import islice
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


# Image root and annotation path are relative to the unpacked dataset.
DATASETS = {
    "fsod": ("fsod", "images", "fsod_test_fixed_l3.json"),
    "inatloc": ("inat", ".", "inat_val_test_l6.json"),
}
_SHINE = Path(__file__).resolve().parent / "shine" / "shine"


class DetectionDataset(Dataset):
    def __init__(self, dataset, data, preprocess, hierarchy_file=None):
        source, images, annotations = DATASETS[dataset]
        root = Path(data).expanduser()
        self.image_root = root / images
        self.preprocess = preprocess
        if hierarchy_file is None:
            hierarchy_file = _SHINE / f"{source}_annotations" / f"{source}_hierarchy_tree.json"
        with open(hierarchy_file) as stream:
            hierarchy = json.load(stream)
        levels = sorted(hierarchy, key=lambda level: int(level[1:]))
        self.categories = {}
        self.parent = {}
        for level in levels:
            records = hierarchy[level]["categories"]
            self.categories[level] = dict(sorted((item["id"], item["name"]) for item in records))
            self.parent[level] = {
                int(child): ancestors[0] for child, ancestors in hierarchy[level]["parents"].items()
            }
        self.leaf_level = levels[-1]
        self.paths = {
            child: (*reversed(hierarchy[self.leaf_level]["parents"][str(child)]), child)
            for child in self.categories[self.leaf_level]
        }

        annotation_file = root / "annotations" / annotations
        if dataset == "fsod" and not annotation_file.exists():
            annotation_file = Path(hierarchy_file).with_name("fsod_anno_fixed_l3.json")
        with annotation_file.open() as stream:
            coco = json.load(stream)
        self.images = coco["images"]
        self.annotations = defaultdict(list)
        for annotation in coco["annotations"]:
            annotation["path"] = self.paths[annotation["category_id"]]
            width, height = annotation["bbox"][2:]
            annotation.setdefault("area", width * height)
            annotation.setdefault("iscrowd", 0)
            self.annotations[annotation["image_id"]].append(annotation)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        record = self.images[index]
        with Image.open(self.image_root / record["file_name"]) as image:
            expected_size = (record["width"], record["height"])
            if image.size != expected_size:
                image = ImageOps.exif_transpose(image)
            if image.size != expected_size:
                raise ValueError(f"COCO dimensions disagree with image {record['file_name']!r}")
            width, height = image.size
            pixels = self.preprocess(image.convert("RGB"))
        target = {
            "image_id": record["id"], "width": width, "height": height,
            "annotations": self.annotations[record["id"]],
        }
        positive = set(record.get("pos_category_ids", ()))
        positive.update(ann["category_id"] for ann in target["annotations"])
        verified = {
            level: {self.paths[leaf][depth] for leaf in positive}
            for depth, level in enumerate(self.categories)
        }
        # A negative leaf label only verifies absence at the annotated level.
        verified[self.leaf_level].update(record.get("neg_category_ids", ()))
        target["verified_category_ids"] = verified
        if hasattr(self.preprocess, "resized_size"):
            target["resized_size"] = self.preprocess.resized_size(width, height)
            target["input_size"] = self.preprocess.size
        return pixels, target


def _collate_detections(samples):
    images, targets = zip(*samples)
    return {"image": torch.stack(images), "targets": list(targets)}


class _BatchShard(BatchSampler):
    """Limit the global batch sequence before distributing it round-robin."""

    def __init__(self, sampler, batch_size, rank, world_size, max_samples=None):
        super().__init__(sampler, batch_size, drop_last=False)
        self.rank = rank
        self.world_size = world_size
        self.total_batches = super().__len__()
        if max_samples is not None:
            requested = (max_samples + batch_size - 1) // batch_size
            self.total_batches = min(self.total_batches, requested)

    def __iter__(self):
        return islice(super().__iter__(), self.rank, self.total_batches, self.world_size)

    def __len__(self):
        return len(range(self.rank, self.total_batches, self.world_size))


def build_dataloader(dataset, data, preprocess, batch_size=1, num_workers=4, *,
                     hierarchy_file=None, shuffle=True, seed=0, rank=0, world_size=1, max_samples=None):
    """Read a detection dataset using its SHiNe annotation file and image root."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown detection dataset {dataset!r}. Choose among {tuple(DATASETS)}.")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    instance = DetectionDataset(dataset, data, preprocess, hierarchy_file)
    generator = torch.Generator().manual_seed(seed)
    if world_size > 1 or max_samples is not None:
        sampler = RandomSampler(instance, generator=generator) if shuffle else SequentialSampler(instance)
        batches = _BatchShard(sampler, batch_size, rank, world_size, max_samples)
        return DataLoader(instance, batch_sampler=batches, num_workers=num_workers,
                          generator=generator, collate_fn=_collate_detections)
    return DataLoader(instance, batch_size=batch_size, num_workers=num_workers,
                      shuffle=shuffle, generator=generator,
                      collate_fn=_collate_detections)


class CalibrationImages(Dataset):
    """Unlabeled images, including images nested in class folders."""

    def __init__(self, directory, preprocess):
        self.preprocess = preprocess
        root = Path(directory).expanduser()
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm"}
        self.paths = sorted(path for path in root.rglob("*")
                            if path.suffix.lower() in extensions and path.is_file())
        if not self.paths:
            raise FileNotFoundError(f"No calibration images in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return {"image": self.preprocess(image.convert("RGB"))}


def build_calibration_loader(directory, preprocess, batch_size=1, num_workers=4, *,
                             shuffle=True, seed=0):
    images = CalibrationImages(directory, preprocess)
    return DataLoader(images, batch_size=batch_size, num_workers=num_workers,
                      shuffle=shuffle, generator=torch.Generator().manual_seed(seed))
