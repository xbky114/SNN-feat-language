"""Offline CUB images with deterministic common-name text/target ordering."""
import json
from io import BytesIO
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


def _common_name(directory):
    return directory.split('.', 1)[1].replace('_', ' ')


def _records(path):
    records = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        key, value = line.split(maxsplit=1)
        key = int(key)
        if key in records:
            raise ValueError(f'Duplicate ID in {path}: {key}')
        records[key] = value
    return records


class CUBDataset(Dataset):
    """Read official CUB, hierarchy split folders, or HF train/test Parquet.

    ``class_ids`` preserves original zero-based IDs in target-index order;
    ``label_metadata`` binds each output target to its ID, level and common name.
    No data or model downloads are performed.
    """
    templates = ['a photo of a {}, a type of bird.']

    def __init__(self, root, split, transform=None, names_file=None,
                 annotations_dir=None, level='fine_grained'):
        if split not in ('train', 'test', 'val'):
            raise ValueError('CUB split must be train, test, or val')
        if level not in ('fine_grained', 'subordinate', 'basic'):
            raise ValueError(f'Unsupported CUB level: {level}')
        self.root = Path(root).expanduser()
        self.split = 'test' if split == 'val' else split
        self.level = level
        self.transform = transform
        self._cached_group = None
        base = self.root / 'CUB_200_2011' if (self.root / 'CUB_200_2011').is_dir() else self.root
        annotations, fine_names, parents = self._hierarchy(annotations_dir)
        if (base / 'classes.txt').exists():
            names, samples = self._official(base)
            if fine_names and names != fine_names:
                raise ValueError('CUB official and hierarchy metadata mismatch')
        else:
            names = fine_names
            if not names:
                raise FileNotFoundError('CUB requires official metadata or annotations_dir')
            samples = [(self.root / path, species) for path, _, _, species in annotations[self.split]]
        self._locations = self._locate(samples)
        if level != 'fine_grained':
            if not names_file or not parents:
                raise ValueError('CUB hierarchy levels require names_file and annotations_dir')
            metadata = json.loads(Path(names_file).read_text())
            if metadata.get('schema_version') != 1:
                raise ValueError('Unsupported CUB naming schema')
            column = 0 if level == 'basic' else 1
            names = {}
            for record in metadata['levels'][level]:
                key, name = record['id'], record['name']
                if key in names:
                    raise ValueError(f'Duplicate CUB {level} class ID: {key}')
                names[key] = name
            if set(names) != {ids[column] for ids in parents.values()}:
                raise ValueError(f'CUB {level} metadata IDs mismatch')
            samples = [(path, parents[species][column]) for path, species in samples]
        if any(not isinstance(name, str) or not name.strip() for name in names.values()):
            raise ValueError('Empty CUB common name')
        if len({name.casefold() for name in names.values()}) != len(names):
            raise ValueError('Duplicate CUB common names')
        self.samples = samples
        self.class_ids = sorted(names)
        self.classes = [names[key] for key in self.class_ids]
        self.label_metadata = [{'target': i, 'id': key, 'level': level, 'name': names[key]}
                               for i, key in enumerate(self.class_ids)]
        target = {key: i for i, key in enumerate(self.class_ids)}
        self.samples = [(path, target[label]) for path, label in self.samples]
        if not self.samples:
            raise FileNotFoundError(f'No CUB {self.split} images in {self.root}')

    def _hierarchy(self, directory):
        annotations = {'train': [], 'test': []}
        names, parents, seen = {}, {}, set()
        if directory is None:
            return annotations, names, parents
        for split, suffix in [('train', 'train'), ('test', 'val')]:
            source = Path(directory) / f'cub-Real-{suffix}.txt'
            for line in source.read_text().splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                path = Path(fields[0])
                basic, family, species = map(int, fields[1:4])
                if path.is_absolute() or '..' in path.parts or path.parts[0] != split:
                    raise ValueError(f'Invalid CUB {split} annotation path: {path}')
                if path.name in seen:
                    raise ValueError(f'Duplicate CUB image or train/test overlap: {path.name}')
                seen.add(path.name)
                name = _common_name(path.parent.name)
                if int(path.parent.name.split('.')[0]) - 1 != species or min(basic, family, species) < 0:
                    raise ValueError('CUB hierarchy species ID mismatch')
                if names.setdefault(species, name) != name or parents.setdefault(species, (basic, family)) != (basic, family):
                    raise ValueError('Inconsistent CUB hierarchy metadata')
                annotations[split].append((str(path), basic, family, species))
        family_parents = {}
        for basic, family in parents.values():
            if family_parents.setdefault(family, basic) != basic:
                raise ValueError('Inconsistent CUB family parent')
        return annotations, names, parents

    def _official(self, base):
        names = {key - 1: _common_name(value) for key, value in _records(base / 'classes.txt').items()}
        paths = _records(base / 'images.txt')
        labels = _records(base / 'image_class_labels.txt')
        splits = _records(base / 'train_test_split.txt')
        if paths.keys() != labels.keys() or paths.keys() != splits.keys():
            raise ValueError('CUB official image metadata IDs do not match')
        samples, seen = [], set()
        for key, path in paths.items():
            if path in seen or Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError("Duplicate or invalid CUB official image path")
            seen.add(path)
            species = int(labels[key]) - 1
            if species not in names or splits[key] not in ('0', '1'):
                raise ValueError('Invalid CUB official label or split')
            if names[species] != _common_name(Path(path).parent.name):
                raise ValueError('CUB image class metadata mismatch')
            if (splits[key] == '1') == (self.split == 'train'):
                samples.append((base / 'images' / path, species))
        return names, samples

    def _locate(self, samples):
        if samples and all(path.is_file() for path, _ in samples):
            return None
        shards = sorted(set(self.root.glob(f'{self.split}-*.parquet')) |
                        set((self.root / 'data').glob(f'{self.split}-*.parquet')))
        if not shards:
            raise FileNotFoundError(f'Missing CUB {self.split} images or {self.split}-*.parquet in {self.root}; supply this split locally')
        import pyarrow.parquet as pq
        expected = {path.name: label for path, label in samples}
        locations = {}
        for shard in shards:
            with pq.ParquetFile(shard) as parquet:
                for group in range(parquet.num_row_groups):
                    # Never deserialize image bytes while indexing the dataset.
                    rows = parquet.read_row_group(group, columns=['image.path', 'label']).to_pylist()
                    for row, record in enumerate(rows):
                        name = Path(record['image']['path']).name
                        if name in locations:
                            raise ValueError(f'Duplicate CUB parquet image: {name}')
                        if name not in expected:
                            raise ValueError(f'CUB {self.split} parquet image is outside split annotations: {name}')
                        if record['label'] != expected[name]:
                            raise ValueError(f'CUB parquet label mismatch: {name}')
                        locations[name] = (shard, group, row)
        if locations.keys() != expected.keys():
            raise ValueError(f'CUB {self.split} parquet is missing annotated images')
        return [locations[path.name] for path, _ in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        if self._locations is not None:
            import pyarrow.parquet as pq
            shard, group, row = self._locations[index]
            key = (shard, group)
            if self._cached_group is None or self._cached_group[0] != key:
                with pq.ParquetFile(shard) as parquet:
                    self._cached_group = (key, parquet.read_row_group(group, columns=['image']))
            record = self._cached_group[1]['image'][row].as_py()
            path = BytesIO(record['bytes']) if record.get('bytes') is not None else self.root / record['path']
        with Image.open(path) as source:
            image = source.convert('RGB')
        return (self.transform(image) if self.transform else image), target
