"""Resumable offline FP32 student-input and frozen-teacher feature caches.

The ready manifest is published only after both official splits are durable.
Training reads memory-mapped arrays and never decodes the original images.
"""
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

VERSION = 1


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _config(value):
    if isinstance(value, torch.dtype):
        return str(value).removeprefix('torch.')
    if isinstance(value, dict):
        return {key: _config(item) for key, item in value.items()
                if key not in ('_name_or_path', '_commit_hash', 'transformers_version')}
    if isinstance(value, (tuple, list)):
        return [_config(item) for item in value]
    return value


def teacher_contract(args, teacher, processor, device):
    """Hash actual weights, not just a mutable model name or directory."""
    weights = hashlib.sha256()
    for name, tensor in teacher.model.state_dict().items():
        tensor = tensor.detach().cpu().contiguous()
        weights.update(name.encode())
        weights.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        weights.update(tensor.numpy().tobytes())
    tokenizer = processor.tokenizer
    return {
        'version': VERSION,
        'dataset': 'imnet' if args.dataset == 'ImageNet_1k' else args.dataset,
        'cub_level': args.cub_level if args.dataset == 'cub' else None,
        'clip_dim': args.clip_dim,
        'teacher_weights_sha256': weights.hexdigest(),
        'teacher_config_sha256': _digest(_config(teacher.model.config.to_dict())),
        'processor_sha256': _digest(_config(processor.image_processor.to_dict())),
        'tokenizer_sha256': _digest({
            'vocab': tokenizer.get_vocab(),
            'implementation': (json.loads(tokenizer.backend_tokenizer.to_str()) if tokenizer.is_fast
                               else sorted((list(key), value) for key, value in tokenizer.bpe_ranks.items())),
            'special_tokens': tokenizer.special_tokens_map,
        }),
        'teacher_precision': 'amp_fp16' if args.use_mix_precision and torch.device(device).type == 'cuda' else 'fp32',
        'student_input': {'shape': [3, 32, 32], 'dtype': 'float32',
                          'resize': 'bilinear', 'align_corners': False},
        'teacher_storage_dtype': 'float32',
        'teacher_output_dtype': 'float16' if args.use_mix_precision and torch.device(device).type == 'cuda' else 'float32',
    }


def source_contract(dataset):
    """Bind resume to ordered paths/targets and source file sizes/mtimes."""
    digest = hashlib.sha256()
    root = Path(getattr(dataset, 'root', '.')).absolute()
    locations = getattr(dataset, '_locations', None)
    seen_shards = set()
    for index, (source, target) in enumerate(dataset.samples):
        source = Path(source).absolute()
        try:
            name = str(source.relative_to(root))
        except ValueError:
            name = str(source)
        digest.update(_json([index, name, int(target)]).encode())
        if locations is None:
            stat = source.stat()
            digest.update(_json([stat.st_size, stat.st_mtime_ns]).encode())
        else:
            shard, group, row = locations[index]
            digest.update(_json([Path(shard).name, group, row]).encode())
            if shard not in seen_shards:
                stat = Path(shard).stat()
                digest.update(_json([stat.st_size, stat.st_mtime_ns]).encode())
                seen_shards.add(shard)
    return {'count': len(dataset), 'source_sha256': digest.hexdigest()}


def _arrays(directory, count, dimension, mode):
    result = {}
    specifications = {'inputs': ((count, 3, 32, 32), np.float32),
                      'features': ((count, dimension), np.float32),
                      'targets': ((count,), np.int64)}
    for name, (shape, dtype) in specifications.items():
        path = directory / f'{name}.npy'
        if mode == 'w+':
            value = np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)
        else:
            value = np.load(path, mmap_mode=mode, allow_pickle=False)
            if value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError(f'Invalid cached {name} shape/dtype: {path}')
            if path.stat().st_size != value.offset + value.nbytes:
                raise ValueError(f'Invalid cached {name} file size: {path}')
        result[name] = value
    return result


def _flush(arrays, directory):
    for name, array in arrays.items():
        array.flush()
        with (directory / f'{name}.npy').open('rb') as stream:
            os.fsync(stream.fileno())


class CachedDataset(Dataset):
    def __init__(self, directory, split, manifest):
        self.directory = Path(directory) / split
        self.count = manifest['splits'][split]['count']
        self.dimension = manifest['contract']['clip_dim']
        self.classes = manifest['classes']
        self.templates = manifest['templates']
        self._mapped = None
        # Fail before launching training even if a file was truncated/corrupted.
        _arrays(self.directory, self.count, self.dimension, 'r')

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self._mapped is None:
            self._mapped = _arrays(self.directory, self.count, self.dimension, 'r')
        # Copy one row to writable memory; never permit mutation of the cache.
        return {'student_inputs': torch.from_numpy(self._mapped['inputs'][index].copy()),
                'teacher_features': torch.from_numpy(self._mapped['features'][index].copy())}, int(self._mapped['targets'][index])

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_mapped'] = None
        return state


def load_cache(directory, contract, stage):
    directory = Path(directory).expanduser()
    path = directory / 'manifest.json'
    if not path.is_file():
        raise ValueError(f'Cache is incomplete or missing: {directory}; finish the cache command first')
    manifest = json.loads(path.read_text())
    if manifest.get('contract') != contract:
        keys = sorted(key for key in set(contract) | set(manifest.get('contract', {}))
                      if contract.get(key) != manifest.get('contract', {}).get(key))
        raise ValueError(f'Cache does not match current training configuration: {", ".join(keys)}')
    build = json.loads((directory / 'build.json').read_text())
    if {key: value for key, value in manifest.items() if key != 'labels_sha256'} != build:
        raise ValueError('Cache manifest class/split metadata does not match its build')
    classes, templates = manifest['classes'], manifest['templates']
    if not classes or not templates:
        raise ValueError('Cache has empty class/text metadata')
    label_path = directory / 'labels.npy'
    if hashlib.sha256(label_path.read_bytes()).hexdigest() != manifest['labels_sha256']:
        raise ValueError('Cached text labels checksum mismatch')
    labels = np.load(label_path, allow_pickle=False)
    if labels.dtype != np.float32 or labels.shape != (contract['clip_dim'], len(classes)):
        raise ValueError('Cached text labels do not match class order/dimension')
    train = None if stage == 'evaluate' else CachedDataset(directory, 'train', manifest)
    val = CachedDataset(directory, 'val', manifest)
    return train, val, torch.from_numpy(labels.copy())


@torch.no_grad()
def write_cache_split(directory, dataset, teacher, device, amp, batchsize, workers,
                      dimension, log_interval=50):
    from vision.alignment_ft.runner import student_images
    directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / 'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {'committed': 0}
    committed = progress['committed']
    if not isinstance(committed, int) or not 0 <= committed <= len(dataset):
        raise ValueError(f'Invalid cache resume position in {progress_path}')
    arrays = _arrays(directory, len(dataset), dimension, 'r+' if committed else 'w+')
    if committed == len(dataset):
        return
    loader = DataLoader(Subset(dataset, range(committed, len(dataset))), batch_size=batchsize,
                        num_workers=workers, pin_memory=torch.device(device).type == 'cuda')
    start = time.monotonic()
    for batch_index, (images, target) in enumerate(loader, 1):
        pixels, resized = student_images(images, device)
        with torch.autocast(device_type=torch.device(device).type, enabled=amp):
            reference = teacher.get_image_features(pixels)
        expected_dtype = torch.float16 if amp else torch.float32
        if reference.dtype != expected_dtype or resized.dtype != torch.float32:
            raise ValueError('Unexpected teacher/input dtype; cache would change training precision')
        count = len(target)
        arrays['inputs'][committed:committed + count] = resized.float().cpu().numpy()
        arrays['features'][committed:committed + count] = reference.float().cpu().numpy()
        arrays['targets'][committed:committed + count] = target.numpy()
        committed += count
        if batch_index % log_interval == 0 or committed == len(dataset):
            _flush(arrays, directory)
            _atomic_json(progress_path, {'committed': committed})
            logging.info('%s batch=%d/%d progress=%.1f%% elapsed=%.1fs', directory.name,
                         batch_index, len(loader), 100 * committed / len(dataset), time.monotonic() - start)


def build_cache(args):
    """Create/resume a dataset cache; one writer holds an advisory file lock."""
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from transformers import CLIPModel, CLIPProcessor
    from vision.alignment_ft.contracts import FrozenCLIPTeacher, dataset_text_contract
    from vision.alignment_ft.runner import load_stage_data
    if args.log_interval <= 0 or args.batchsize <= 0:
        raise ValueError('batchsize and log_interval must be positive')
    directory = Path(args.cache_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.writer.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another cache writer is active: {directory}') from error
        device = torch.device(args.device)
        teacher = FrozenCLIPTeacher(CLIPModel.from_pretrained(args.clip_name, local_files_only=True))
        processor = CLIPProcessor.from_pretrained(args.clip_name, local_files_only=True)
        if teacher.model.config.projection_dim != args.clip_dim:
            raise ValueError('--clip_dim must match the teacher projection dimension')
        contract = teacher_contract(args, teacher, processor, device)
        train, val = load_stage_data(args, processor.image_processor)
        classes, templates = dataset_text_contract(args.dataset, train, val)
        metadata = {'contract': contract, 'classes': list(classes), 'templates': list(templates),
                    'splits': {'train': source_contract(train), 'val': source_contract(val)}}
        state_path = directory / 'build.json'
        if state_path.exists():
            if json.loads(state_path.read_text()) != metadata:
                raise ValueError('Cache resume source/configuration changed; use a new cache directory')
        else:
            if (directory / 'manifest.json').exists():
                raise ValueError('Existing cache is missing its build metadata; use a new cache directory')
            _atomic_json(state_path, metadata)
        if (directory / 'manifest.json').exists():
            load_cache(directory, contract, 'finetune')
            logging.info('Cache already complete: %s', directory)
            return directory
        teacher.to(device)
        labels_path = directory / 'labels.npy'
        labels = teacher.class_text_features(classes, templates, processor.tokenizer).float().cpu().numpy()
        with labels_path.open('wb') as stream:
            np.save(stream, labels, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        for split, dataset in [('train', train), ('val', val)]:
            write_cache_split(directory / split, dataset, teacher, device,
                              contract['teacher_precision'] == 'amp_fp16', args.batchsize,
                              args.num_workers, args.clip_dim, args.log_interval)
        metadata['labels_sha256'] = hashlib.sha256(labels_path.read_bytes()).hexdigest()
        _atomic_json(directory / 'manifest.json', metadata)
        logging.info('Cache ready: %s', directory)
        return directory


def main():
    from vision.alignment_ft.runner import parser
    arguments = parser('cache')
    arguments.description = 'Cache both official splits: FP32 student inputs and teacher features (offline, resumable)'
    args = arguments.parse_args()
    if not args.cache_dir:
        arguments.error('--cache_dir is required')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S', force=True)
    build_cache(args)


if __name__ == '__main__':
    main()
