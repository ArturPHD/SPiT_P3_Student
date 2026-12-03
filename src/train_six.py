"""Six independent P3 students, one frozen teacher, full held-out validation."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from spit_student import Images, Student, sha256


class LocalHeadMixAttention(nn.Module):
    """Windowed multi-head attention with learned mixing of attention heads.

    This is a local head-mixing variant, not a reproduction of DeepViT.
    """
    def __init__(self, channels=128, heads=4, window=8):
        super().__init__()
        if channels % heads:
            raise ValueError('channels must be divisible by heads')
        self.channels, self.heads, self.window = channels, heads, window
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.mix = nn.Conv2d(heads, heads, 1, bias=False)
        nn.init.eye_(self.mix.weight.view(heads, heads))
        self.proj = nn.Linear(channels, channels)
        self.gamma = nn.Parameter(torch.tensor(0.01))

    def forward(self, feature):
        b, c, h, w = feature.shape
        win = self.window
        if h % win or w % win:
            raise ValueError('P3 dimensions must be divisible by attention window')
        x = feature.permute(0, 2, 3, 1).reshape(b, h // win, win, w // win, win, c)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, win * win, c)
        qkv = self.qkv(self.norm(x)).reshape(-1, win * win, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)) * ((c // self.heads) ** -0.5)
        attn = self.mix(scores).softmax(dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(-1, win * win, c)
        y = self.proj(y).reshape(b, h // win, w // win, win, win, c)
        y = y.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c).permute(0, 3, 1, 2)
        return feature + self.gamma * y


class StudentVariant(nn.Module):
    def __init__(self, width, attention=False):
        super().__init__()
        self.encoder = Student(width)
        self.attention = LocalHeadMixAttention() if attention else nn.Identity()

    def forward(self, image):
        return self.attention(self.encoder(image))


def atomic_save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--teacher', required=True)
    p.add_argument('--train-manifest', required=True)
    p.add_argument('--val-manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=600)
    p.add_argument('--patience', type=int, default=100)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--size', type=int, default=640)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--max-train-batches', type=int, default=0)
    p.add_argument('--max-val-batches', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.size % 64 or args.epochs < 1 or args.patience < 1 or args.batch < 1:
        raise ValueError('size must be divisible by 64; epochs, patience and batch must be positive')
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for SPiT teacher')
    device = torch.device('cuda')
    train_data, val_data = Images(args.train_manifest, args.size), Images(args.val_manifest, args.size)
    train_paths, val_paths = set(train_data.paths), set(val_data.paths)
    if len(train_paths) != len(train_data) or len(val_paths) != len(val_data) or train_paths & val_paths:
        raise ValueError('Duplicate paths or train/validation overlap')
    # COCO filenames are globally unique; also catch different-path aliases of the same image.
    if {Path(p).name for p in train_paths} & {Path(p).name for p in val_paths}:
        raise ValueError('Train/validation image filename overlap')
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    from ultralytics import YOLO
    teacher = YOLO(args.teacher).model.float().to(device).eval()
    wrapper = teacher.model[4]
    if type(wrapper).__name__ != 'RegionP3ReplacementWrapper':
        raise ValueError('Expected trained region-P3 replacement teacher')
    teacher.requires_grad_(False)
    keys = [f'{variant}_{width}' for variant in ('cnn', 'local_headmix') for width in (16, 32, 48)]
    models = {key: StudentVariant(int(key.rsplit('_', 1)[1]), key.startswith('local')).to(device) for key in keys}
    optimizers = {key: torch.optim.AdamW(model.parameters(), lr=args.lr) for key, model in models.items()}
    best = {key: float('inf') for key in keys}
    best_epoch = {key: 0 for key in keys}
    active = set(keys)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    metadata = {'teacher_sha256': sha256(args.teacher), 'train_manifest_sha256': sha256(args.train_manifest),
                'val_manifest_sha256': sha256(args.val_manifest), 'train_images': len(train_data),
                'val_images': len(val_data), 'size': args.size, 'batch': args.batch, 'seed': args.seed,
                'lr': args.lr, 'patience': args.patience, 'epochs': args.epochs,
                'max_train_batches': args.max_train_batches, 'max_val_batches': args.max_val_batches,
                'loss': 'sum squared feature error / sum squared teacher features',
                'preprocess': 'letterbox RGB / 255, no augmentation',
                'attention': '8x8 local multi-head attention with learnable pre-softmax head mixing; not canonical DeepViT',
                'parameter_counts': {k: sum(x.numel() for x in m.parameters()) for k, m in models.items()},
                'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name()}
    state_path = out / 'training_state.pt'
    start_epoch = 0
    if args.resume:
        state = torch.load(state_path, map_location=device, weights_only=False)
        for key in ('teacher_sha256', 'train_manifest_sha256', 'val_manifest_sha256', 'size', 'batch', 'seed', 'lr', 'patience', 'max_train_batches', 'max_val_batches'):
            if metadata[key] != state['metadata'][key]:
                raise ValueError(f'Resume mismatch: {key}')
        for key in keys:
            models[key].load_state_dict(state['models'][key]); optimizers[key].load_state_dict(state['optimizers'][key])
        best, best_epoch, active = state['best'], state['best_epoch'], set(state['active'])
        start_epoch = state['epoch']
        metrics_path = out / 'metrics.jsonl'
        if not metrics_path.exists() or int(json.loads(metrics_path.read_text(encoding='utf-8').splitlines()[-1])['epoch']) != start_epoch:
            raise RuntimeError('Metrics and checkpoint epochs differ; inspect run before resuming')
        generator.set_state(state['generator_state'].cpu())
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state['cuda_rng']])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
    elif state_path.exists() or (out / 'metrics.jsonl').exists():
        raise FileExistsError('Output exists; use --resume or a new output directory')
    (out / 'manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    for epoch in range(start_epoch, args.epochs):
        if not active:
            break
        started = time.monotonic()
        totals = {phase: {key: [torch.zeros((), device=device), torch.zeros((), device=device)]
                          for key in keys} for phase in ('train', 'val')}
        examples = {'train': 0, 'val': 0}
        for phase, loader, limit in [('train', train_loader, args.max_train_batches), ('val', val_loader, args.max_val_batches)]:
            for key in active:
                models[key].train(phase == 'train')
            for index, image in enumerate(loader):
                if limit and index >= limit:
                    break
                image = image.to(device, non_blocking=True)
                with torch.no_grad():
                    target = wrapper.fusion.generate_dense(image, (args.size // 8, args.size // 8), output_dtype=torch.float32).detach()
                    denominator = target.square().sum().clamp_min(1e-8)
                for key in sorted(active):
                    with torch.set_grad_enabled(phase == 'train'):
                        pred = models[key](image)
                        numerator = (pred - target).square().sum()
                        loss = numerator / denominator
                        if not torch.isfinite(loss):
                            raise RuntimeError(f'Nonfinite {phase} loss in {key}')
                        if phase == 'train':
                            optimizers[key].zero_grad(set_to_none=True)
                            loss.backward(); optimizers[key].step()
                    totals[phase][key][0] += numerator.detach()
                    totals[phase][key][1] += denominator.detach()
                examples[phase] += image.shape[0]
        metrics = {'epoch': epoch + 1, 'examples': examples, 'seconds': time.monotonic() - started,
                   'train_loss': {}, 'val_loss': {}, 'active_before': sorted(active), 'stopped': []}
        for key in sorted(active):
            for phase in ('train', 'val'):
                numerator, denominator = totals[phase][key]
                metrics[phase + '_loss'][key] = float(numerator / denominator)
            value = metrics['val_loss'][key]
            if value < best[key]:
                best[key], best_epoch[key] = value, epoch + 1
                atomic_save({'epoch': epoch + 1, 'model': models[key].state_dict(), 'variant': key,
                             'metadata': metadata, 'val_loss': value}, out / f'{key}_best.pt')
            elif epoch + 1 - best_epoch[key] >= args.patience:
                active.remove(key); metrics['stopped'].append(key)
        metrics['best_epoch'] = copy.deepcopy(best_epoch)
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(metrics) + '\n')
        atomic_save({'epoch': epoch + 1, 'models': {k: v.state_dict() for k, v in models.items()},
                     'optimizers': {k: v.state_dict() for k, v in optimizers.items()}, 'best': best,
                     'best_epoch': best_epoch, 'active': sorted(active), 'metadata': metadata,
                     'generator_state': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all(), 'python_rng': random.getstate(),
                     'numpy_rng': np.random.get_state()}, state_path)
        print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
