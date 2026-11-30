"""Shared ImageNet visual-student training and validation utilities."""
import argparse
import os
import logging
import sys
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from spikingjelly.clock_driven import functional
from timm.utils import get_outdir
from transformers import CLIPModel, CLIPProcessor

from model import vision_encoder
from vision.alignment_ft.checkpoints import LatestBestCheckpointSaver
from vision.alignment_ft.contracts import FrozenCLIPTeacher, dataset_text_contract, extract_pixel_values
from vision.alignment_ft.schedule import build_scheduler
from utils import cosine_similarity_loss, calculate_angle, set_seed


def parser(stage):
    p = argparse.ArgumentParser(description=f'SNN visual / ANN text: {stage}')
    for name, default, kind in [('device', 'cuda:0', str), ('seed', 42, int),
        ('clip_name', 'openai/clip-vit-base-patch16', str), ('clip_dim', 512, int),
        ('embed_dims', 384, int), ('in_channels', 3, int), ('num_heads', 8, int),
        ('mlp_ratios', 4, int), ('depths', 4, int), ('batchsize', 196, int),
        ('num_workers', 4, int), ('lr', .005 if stage == 'alignment' else .0005, float),
        ('weight_decay', 0., float), ('T_max', 50, int), ('eta_min', .0005, float),
        ('epoches', 200 if stage == 'alignment' else 400, int), ('boundary_angle', -90, int)]:
        p.add_argument('--' + name, default=default, type=kind)
    p.add_argument('--dataset', choices=['imnet', 'cub', 'ImageNet_1k'], default='imnet')
    p.add_argument('--cub_level', choices=['fine_grained', 'basic', 'subordinate'], default='fine_grained')
    p.add_argument('--cub_names')
    p.add_argument('--cub_annotations_dir')
    p.add_argument('--cub_train_dir')
    p.add_argument('--cub_test_dir')
    p.add_argument('--cache_dir', help='Completed offline dataset cache; skips image decoding and teacher image forwards')
    p.add_argument('--neuron_backend', choices=['auto', 'torch', 'triton'], default='auto')
    p.add_argument('--log_interval', type=int, default=50, help='Print training progress every N batches')
    p.add_argument('--checkpoint_interval', type=int, default=100 if stage == 'finetune' else 0,
                   help='Keep the best finetuning checkpoint in each N-epoch window; 0 disables it')
    p.add_argument('--T', default=8, type=int, choices=[8])
    p.add_argument('--data_dir', default='/newdata/SpikeCLIP/data')
    p.add_argument('--vision_path', required=stage in ('finetune', 'evaluate'))
    p.add_argument('--output_dir', default=None)
    p.add_argument('--betas', type=float, nargs=2, default=(0.9, 0.999))
    p.add_argument('--amsgrad', type=lambda s: s.lower() == 'true', default=True)
    p.add_argument('--eval_metric', choices=['top1', 'top5', 'loss'], default='top1')
    p.add_argument('-g', '--gpuid', type=int, default=0, help='Legacy compatibility option; use --device for single-process placement')
    p.add_argument('--local-rank', '--local_rank', type=int, default=0)
    p.add_argument('--use_mix_precision', action=argparse.BooleanOptionalAction, default=True)
    return p


class ExactDistributedSampler(Sampler):
    """Shard validation indices without padding or dropping the tail."""
    def __init__(self, dataset, rank=0, world_size=1):
        self.indices = range(rank, len(dataset), world_size)
    def __iter__(self):
        return iter(self.indices)
    def __len__(self):
        return len(self.indices)


def load_stage_data(args, processor, stage='finetune'):
    """Load only the official split(s) needed by this stage, never downloading."""
    root = Path(args.data_dir).expanduser()
    if args.dataset in ('imnet', 'ImageNet_1k'):
        from torchvision.datasets import ImageNet
        if (root / 'imagenet').is_dir():
            root = root / 'imagenet'
        train = None if stage == 'evaluate' else ImageNet(str(root), split='train', transform=processor)
        return train, ImageNet(str(root), split='val', transform=processor)
    if args.dataset == 'cub':
        from dataset.cub import CUBDataset
        shared = (root / 'cub').is_dir() or (root / 'CUB-train').is_dir()
        metadata_root = root if shared else root.parent
        names = getattr(args, 'cub_names', None) or str(metadata_root / 'metadata' / 'cub_names.json')
        annotations = getattr(args, 'cub_annotations_dir', None)
        if annotations is None:
            annotations = metadata_root / 'cub_annotations'
            if not annotations.is_dir():
                annotations = metadata_root.resolve().parent / 'FreeGrainLearning' / 'data'
            if not annotations.is_dir():
                annotations = None
        train_root = getattr(args, 'cub_train_dir', None) or (root / 'CUB-train' if shared else root)
        test_root = getattr(args, 'cub_test_dir', None) or (root / 'cub' if shared else root)
        kwargs = dict(transform=processor, names_file=names, annotations_dir=annotations,
                      level=getattr(args, 'cub_level', 'fine_grained'))
        train = None if stage == 'evaluate' else CUBDataset(train_root, 'train', **kwargs)
        return train, CUBDataset(test_root, 'test', **kwargs)
    raise ValueError(f'Unsupported dataset: {args.dataset}')


def load_student_checkpoint(model, path):
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'], strict=True)


def student_images(images, device):
    if isinstance(images, Mapping) and 'student_inputs' in images:
        return None, images['student_inputs'].to(device, non_blocking=True)
    images = extract_pixel_values(images).to(device, non_blocking=True)
    return images, F.interpolate(images, size=(32, 32), mode='bilinear', align_corners=False)


def train_batch(model, teacher, labels, images, target, optimizer, stage,
                device='cpu', boundary_angle=90, scaler=None):
    """Update only the visual student; preserve cosine and CE/KL loss branches."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    cached_reference = images.get('teacher_features') if isinstance(images, Mapping) else None
    images, resized = student_images(images, device)
    target = target.to(device, non_blocking=True)
    # Gradient-angle gating needs explicit gradients. Use the underlying module
    # and synchronize those gradients ourselves, so every rank makes one decision.
    gated = stage == 'finetune' and boundary_angle > 0
    forward_model = model.module if gated and hasattr(model, 'module') else model
    amp = scaler is not None and scaler.is_enabled()
    try:
        with torch.autocast(device_type=torch.device(device).type, enabled=amp):
            features = forward_model(resized)
            # Stored FP32 values preserve the teacher result; restore its compute
            # dtype so AMP normalization/loss matches the uncached path.
            reference = (cached_reference.to(device=device, dtype=torch.float16 if amp else torch.float32,
                                             non_blocking=True) if cached_reference is not None
                         else teacher.get_image_features(images))
            if stage == 'alignment':
                loss = cosine_similarity_loss(features, reference)
                losses = {'loss': float(loss.detach())}
            else:
                logits = F.normalize(features, dim=-1) @ labels
                teacher_logits = F.normalize(reference, dim=-1) @ labels
                ce = F.cross_entropy(logits, target)
                kl = F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(teacher_logits, dim=-1), reduction='sum')
                loss = ce + kl
                losses = {'ce_loss': float(ce.detach()), 'kl_loss': float(kl.detach())}
        if gated:
            params = [p for p in model.parameters() if p.requires_grad]
            ce_grads = torch.autograd.grad(scaler.scale(ce) if amp else ce, params, retain_graph=True)
            kl_grads = torch.autograd.grad(scaler.scale(kl) if amp else kl, params)
            if dist.is_initialized():
                for gradient in (*ce_grads, *kl_grads):
                    dist.all_reduce(gradient)
                    gradient.div_(dist.get_world_size())
            ce_vector = torch.cat([g.float().flatten() for g in ce_grads])
            kl_vector = torch.cat([g.float().flatten() for g in kl_grads])
            finite = bool(torch.isfinite(ce_vector).all() and torch.isfinite(kl_vector).all())
            scale = scaler.get_scale() if amp else 1.
            angle = calculate_angle(ce_vector / scale, kl_vector / scale) if finite else float('nan')
            updated = angle <= boundary_angle
            if amp and not finite:
                scaler.update(new_scale=scale / 2)
            if updated:
                for parameter, gradient in zip(params, ce_grads):
                    parameter.grad = gradient
        else:
            (scaler.scale(loss) if amp else loss).backward()
            updated = True
        if updated:
            if amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        losses['updated'] = updated
        return losses
    finally:
        functional.reset_net(model)


@torch.no_grad()
def evaluate(model, loader, labels, device='cpu'):
    model = model.module if hasattr(model, 'module') else model
    model.eval()
    if dist.is_initialized():
        # DDP normally broadcasts buffers before forward. Evaluation has unequal
        # rank lengths, so synchronize once and then use the unwrapped module.
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    for images, target in loader:
        try:
            _, resized = student_images(images, device)
            target = target.to(device)
            logits = F.normalize(model(resized), dim=-1) @ labels
            predictions = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
            totals[0] += (predictions[:, 0] == target).sum()
            totals[1] += (predictions == target[:, None]).any(dim=-1).sum()
            totals[2] += F.cross_entropy(logits, target, reduction='sum')
            totals[3] += len(target)
        finally:
            functional.reset_net(model)
    if dist.is_initialized():
        dist.all_reduce(totals)
    if totals[3] == 0:
        raise ValueError('Validation dataset is empty')
    return {'top1': float(totals[0] / totals[3] * 100),
            'top5': float(totals[1] / totals[3] * 100),
            'loss': float(totals[2] / totals[3]), 'count': int(totals[3])}


def run(args, stage):
    if args.log_interval <= 0:
        raise ValueError('--log_interval must be positive')
    if getattr(args, 'checkpoint_interval', 100) < 0:
        raise ValueError('--checkpoint_interval must be nonnegative')
    if stage == 'alignment' and args.dataset not in ('imnet', 'ImageNet_1k'):
        raise ValueError('ImageNet-1k is required for alignment; use --dataset imnet')
    distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
    device = torch.device(args.device)
    if distributed:
        if device.type == 'cuda':
            device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', args.local_rank)))
            torch.cuda.set_device(device)
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    logger = None
    try:
        set_seed(args.seed)
        teacher = FrozenCLIPTeacher(CLIPModel.from_pretrained(args.clip_name))
        processor = CLIPProcessor.from_pretrained(args.clip_name)
        if teacher.model.config.projection_dim != args.clip_dim:
            raise ValueError('--clip_dim must match the pretrained CLIP projection dimension')
        # Dataset loading resets the RNG for split reproducibility. Construct
        # the student first so --seed still controls its initial parameters.
        model = vision_encoder(in_channels=args.in_channels, target_dim=args.clip_dim,
            embed_dims=args.embed_dims, num_heads=args.num_heads, mlp_ratios=args.mlp_ratios,
            depths=args.depths, T=args.T, neuron_backend=getattr(args, 'neuron_backend', 'auto')).to(device)
        if getattr(args, 'cache_dir', None):
            from vision.alignment_ft.cache import load_cache, teacher_contract
            contract = teacher_contract(args, teacher, processor, device)
            trainset, valset, labels = load_cache(args.cache_dir, contract, stage)
            labels = labels.to(device)
            # Release both frozen towers: cached training needs neither tower.
            del teacher
            teacher = None
        else:
            teacher.to(device)
            trainset, valset = load_stage_data(args, processor.image_processor, stage=stage)
            classes, templates = dataset_text_contract(args.dataset, valset if trainset is None else trainset, valset)
            labels = teacher.class_text_features(classes, templates, processor.tokenizer).to(device)
        if labels.shape[0] != args.clip_dim:
            raise ValueError('--clip_dim must match the pretrained CLIP projection dimension')
        if args.vision_path:
            load_student_checkpoint(model, args.vision_path)
        val_loader = DataLoader(valset, batch_size=args.batchsize, num_workers=args.num_workers,
            sampler=ExactDistributedSampler(valset, rank, world), pin_memory=device.type == 'cuda')
        if stage == 'evaluate':
            metrics = evaluate(model, val_loader, labels, device)
            if rank == 0:
                print(metrics)
            return metrics
        if distributed:
            if device.type == 'cuda':
                model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = torch.nn.parallel.DistributedDataParallel(model,
                device_ids=[device.index] if device.type == 'cuda' else None)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=args.betas,
            eps=1e-8, weight_decay=args.weight_decay, amsgrad=args.amsgrad)
        scheduler = build_scheduler(optimizer, stage, T_max=args.T_max, eta_min=args.eta_min)
        scaler = torch.cuda.amp.GradScaler(enabled=args.use_mix_precision and device.type == 'cuda')
        if rank == 0:
            output_dir = get_outdir(args.output_dir or f'output/{args.dataset}/{stage}', datetime.now().strftime('%Y%m%d-%H%M%S'))
            logger = logging.Logger('spikeclip.training', level=logging.INFO)
            formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
            for handler in (logging.StreamHandler(sys.stdout),
                            logging.FileHandler(Path(output_dir) / 'train.log', encoding='utf-8')):
                handler.setFormatter(formatter)
                logger.addHandler(handler)
            logger.info('Checkpoints: %s', output_dir)
            saver = LatestBestCheckpointSaver(model=model, optimizer=optimizer, checkpoint_dir=output_dir,
                recovery_dir=output_dir, decreasing=args.eval_metric == 'loss',
                interval=getattr(args, 'checkpoint_interval', 100) if stage == 'finetune' else 0)
        sampler = DistributedSampler(trainset) if distributed else None
        train_loader = DataLoader(trainset, batch_size=args.batchsize, num_workers=args.num_workers,
            sampler=sampler, shuffle=sampler is None, pin_memory=device.type == 'cuda')
        for epoch in range(args.epoches):
            if sampler is not None:
                sampler.set_epoch(epoch)
            train_totals = {}
            epoch_start = time.monotonic()
            for batch_index, (images, target) in enumerate(train_loader, start=1):
                losses = train_batch(model, teacher, labels, images, target, optimizer, stage,
                    device, args.boundary_angle, scaler)
                for key, value in losses.items():
                    train_totals[key] = train_totals.get(key, 0.) + value
                if rank == 0 and (batch_index % args.log_interval == 0 or batch_index == len(train_loader)):
                    total_loss = train_totals.get('loss', train_totals.get('ce_loss', 0.))
                    if stage == 'finetune' and args.boundary_angle <= 0:
                        total_loss += train_totals.get('kl_loss', 0.)
                    logger.info('batch=%d/%d progress=%.1f%% loss=%.6f lr=%.8g elapsed=%.1fs',
                                batch_index, len(train_loader),
                                100 * batch_index / len(train_loader), total_loss / batch_index,
                                optimizer.param_groups[0]['lr'], time.monotonic() - epoch_start)
            scheduler.step()
            metrics = evaluate(model, val_loader, labels, device)
            if rank == 0:
                best, best_epoch = saver.save_checkpoint(epoch, metric=metrics[args.eval_metric])
                logger.info('epoch=%d/%d validation=%s best=%s best_epoch=%s',
                            epoch + 1, args.epoches, metrics, best, best_epoch)
    except Exception:
        if logger is not None:
            logger.error('Training failed: %s', sys.exc_info()[1])
        raise
    finally:
        if logger is not None:
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)
        if distributed:
            dist.destroy_process_group()
