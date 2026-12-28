"""Three-level dataset adapters used by evaluation and calibration."""
from __future__ import annotations
import json
from io import BytesIO
from os.path import basename, isabs, normpath, realpath, relpath
from pathlib import Path
from PIL import Image
from torch import Generator
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_METADATA = Path(__file__).resolve().parent / "FreeGrainLearning" / "data"
_INAT_NAMES = Path(__file__).resolve().parent / "data" / "metadata" / "inat21_names.json"
_CUB_NAMES = Path(__file__).resolve().parent / "data" / "metadata" / "cub_names.json"


def clip_preprocess(image_size=224):
    """The preprocessing shipped with OpenAI CLIP (kept local by design)."""
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size), transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130211, 0.27577711)),
    ])


class HierarchyDataLoader(Dataset):
    """Shared three-level labels, parent relationships and image preprocessing."""
    levels = ("basic", "subordinate", "fine_grained")

    def __init__(self, root, *, image_size, annotations, names, hierarchy=None):
        self.root = Path(root).expanduser()
        self.transform = clip_preprocess(image_size)
        self.class_names = {
            level: [mapping[i] for i in range(len(mapping))]
            for level, mapping in zip(self.levels, names)
        }
        self.parent = {"subordinate": {}, "fine_grained": {}}
        self.samples = [
            (path, *(self.class_names[level][i] for level, i in zip(self.levels, ids)))
            for path, ids in annotations
        ]
        if hierarchy is None:
            hierarchy = (ids for _, ids in annotations)
        for ids in hierarchy:
            basic, subordinate, fine = (
                self.class_names[level][i] for level, i in zip(self.levels, ids)
            )
            for level, child, parent in (("subordinate", subordinate, basic),
                                         ("fine_grained", fine, subordinate)):
                previous = self.parent[level].setdefault(child, parent)
                if previous != parent:
                    raise ValueError(f"inconsistent parent for {child}")

    def __len__(self):
        return len(self.samples)

    def image_id(self, index):
        path = self.samples[index][0]
        return relpath(path, self.root) if isabs(path) else normpath(path)

    def resolve_image_ids(self, ids):
        """Resolve only selected IDs, keeping the serialized paths portable."""
        return (realpath(self.root / name) for name in ids)

    def fine_class(self, index):
        return self.samples[index][-1]

    def _load_image(self, index):
        with Image.open(self.root / self.samples[index][0]) as image:
            return image.convert("RGB")

    def __getitem__(self, index):
        _, basic, subordinate, fine = self.samples[index]
        return {"image": self.transform(self._load_image(index)), "basic": basic,
                "subordinate": subordinate, "fine_grained": fine}


class IMNET_3L_Adapter(HierarchyDataLoader):
    """ImageNet-3L train and validation samples with fixed semantic string labels."""

    def __init__(self, root, *, split="val", image_size=224, metadata_dir=_METADATA):
        metadata = Path(metadata_dir)
        names = []
        for suffix in ("basic", "subord", "finegrained"):
            values = json.loads((metadata / f"imagenet-3L-id_{suffix}_dic.json").read_text())
            names.append({int(i): name for i, name in values.items()})
        tree = json.loads((metadata / "imagenet-3L-tree.json").read_text())
        hierarchy = [(int(row[2]), int(row[1]), fine_id)
                     for fine_id, row in enumerate(tree)]
        annotations = _read_annotations(metadata / f"imagenet-F-{split}.txt")
        super().__init__(root, image_size=image_size, annotations=annotations,
                         names=names, hierarchy=hierarchy)


def _read_annotations(path):
    return [(fields[0], tuple(map(int, fields[1:4])))
            for line in Path(path).read_text().splitlines()
            if (fields := line.split())]


class INAT21_Adapter(HierarchyDataLoader):
    """iNat21-F annotation IDs with offline iNaturalist/ITIS English labels."""

    def __init__(self, root, *, split="val", image_size=224, metadata_dir=_METADATA,
                 names_file=_INAT_NAMES):
        if split not in ("val", "train"):
            raise ValueError("iNat21 supports split='val' or 'train'")
        annotations = _read_annotations(Path(metadata_dir) / f"inat21-F-{split}.txt")
        names = ({}, {}, {})
        for path, ids in annotations:
            # ID_kingdom_phylum_class_order_family_genus_species
            taxonomy = Path(path).parent.name.split("_")
            values = (taxonomy[4], taxonomy[5], " ".join(taxonomy[6:]))
            for mapping, i, name in zip(names, ids, values):
                previous = mapping.setdefault(i, name)
                if previous != name:
                    raise ValueError(f"inconsistent taxonomy for {path}")
        # Validate the join against scientific names, rather than assuming two
        # independently produced metadata files use the same class numbering.
        english = json.loads(Path(names_file).read_text())
        if english.get("schema_version") != 1:
            raise ValueError(f"Unsupported iNat naming schema in {names_file}")
        translated = []
        for level, scientific in zip(self.levels, names):
            records = english["levels"][level]
            mapping = {}
            for record in records:
                class_id = record["id"]
                if class_id in mapping:
                    raise ValueError(f"Duplicate {level} class ID: {class_id}")
                annotation_name = record.get("annotation_name", record["scientific_name"])
                if scientific.get(class_id) != annotation_name:
                    raise ValueError(f"iNat English metadata mismatch: {level} {class_id}")
                if not isinstance(record["name"], str) or not record["name"].strip():
                    raise ValueError(f"Empty English name: {level} {class_id}")
                mapping[class_id] = record["name"]
            if mapping.keys() != scientific.keys():
                raise ValueError(f"Incomplete iNat English metadata for {level}")
            if len(set(name.casefold() for name in mapping.values())) != len(mapping):
                raise ValueError(f"Duplicate English class names for {level}")
            translated.append(mapping)
        if set(translated[0].values()) & set(translated[1].values()):
            raise ValueError("iNat order and family names must differ")
        super().__init__(root, image_size=image_size, annotations=annotations, names=translated)


class CUB_Adapter(HierarchyDataLoader):
    """CUB-F train/test images from split folders, the original archive or Parquet."""

    def image_id(self, index):
        # CUB filenames are unique across splits and independent of the storage layout.
        return basename(self.samples[index][0])

    def resolve_image_ids(self, ids):
        if self._parquet_locations is not None:
            return iter(ids)
        paths = {basename(path): path for path, *_ in self.samples}
        return super().resolve_image_ids(paths[name] for name in ids)

    def __init__(self, root, *, split="val", image_size=224, metadata_dir=_METADATA,
                 names_file=_CUB_NAMES):
        if split not in ("train", "val", "test"):
            raise ValueError("CUB-F supports train, val or test")
        # FreeGrainLearning calls the official CUB test split 'val'.
        folder = "train" if split == "train" else "test"
        annotation_split = "train" if split == "train" else "val"
        annotations = _read_annotations(Path(metadata_dir) / f"cub-Real-{annotation_split}.txt")
        fine_names = {ids[2]: Path(path).parent.name.split(".", 1)[1].replace("_", " ")
                      for path, ids in annotations}
        metadata = json.loads(Path(names_file).read_text())
        if metadata.get("schema_version") != 1:
            raise ValueError(f"Unsupported CUB naming schema in {names_file}")
        names = []
        for column, level in enumerate(self.levels[:2]):
            records = metadata["levels"][level]
            mapping = {record["id"]: record["name"] for record in records}
            expected = {ids[column] for _, ids in annotations}
            if len(mapping) != len(records) or mapping.keys() != expected:
                raise ValueError(f"Invalid CUB class IDs for {level}")
            if any(not isinstance(name, str) or not name.strip() for name in mapping.values()):
                raise ValueError(f"Empty CUB class name for {level}")
            if len({name.casefold() for name in mapping.values()}) != len(mapping):
                raise ValueError(f"Duplicate CUB class names for {level}")
            names.append(mapping)
        if set(names[0].values()) & set(names[1].values()):
            raise ValueError("CUB order and family names must differ")
        super().__init__(root, image_size=image_size, annotations=annotations,
                         names=(*names, fine_names))
        self._parquet_locations = None
        self._cached_group = None
        if (self.root / folder).is_dir():
            return
        for image_root in (self.root / "images", self.root / "CUB_200_2011" / "images"):
            if image_root.is_dir():
                self.samples = [(str(image_root.relative_to(self.root) / Path(path).relative_to(folder)), *labels)
                                for path, *labels in self.samples]
                return
        shards = sorted((self.root / "data").glob(f"{folder}-*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No CUB {folder} images or data/{folder}-*.parquet found in {self.root}")
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("Reading CUB Parquet requires pyarrow: pip install pyarrow") from exc
        locations = {}
        for shard in shards:
            parquet = pq.ParquetFile(shard)
            for group in range(parquet.num_row_groups):
                rows = parquet.read_row_group(group, columns=["image.path"]).to_pylist()
                for row, value in enumerate(rows):
                    filename = Path(value["image"]["path"]).name
                    if filename in locations:
                        raise ValueError(f"duplicate CUB image: {filename}")
                    locations[filename] = (shard, group, row)
        self._parquet_locations = [locations[Path(path).name] for path, *_ in self.samples]

    def _load_image(self, index):
        if self._parquet_locations is None:
            return super()._load_image(index)
        import pyarrow.parquet as pq
        shard, group, row = self._parquet_locations[index]
        key = (shard, group)
        if self._cached_group is None or self._cached_group[0] != key:
            table = pq.ParquetFile(shard).read_row_group(group, columns=["image"])
            self._cached_group = (key, table)
        record = self._cached_group[1]["image"][row].as_py()
        with Image.open(BytesIO(record["bytes"])) as image:
            return image.convert("RGB")


DATASETS = {
    "imnet": IMNET_3L_Adapter,
    "inat": INAT21_Adapter,
    "cub": CUB_Adapter,
}


def build_dataloader(dataset, root, *, batch_size=32, image_size=224,
                     num_workers=4, split="val", metadata_dir=_METADATA,
                     shuffle=True, seed=0):
    """Build a loader that shuffles reproducibly by default.

    Example: build_dataloader("inat", "./data/inat21").
    """
    try:
        adapter = DATASETS[dataset]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {', '.join(DATASETS)}") from exc
    instance = adapter(root, split=split, image_size=image_size,
                       metadata_dir=metadata_dir)
    return DataLoader(instance, batch_size=batch_size, shuffle=shuffle,
                      generator=Generator().manual_seed(seed),
                      drop_last=False, num_workers=num_workers)
