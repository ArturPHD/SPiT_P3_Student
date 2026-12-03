"""Standalone SPiT-to-P3 feature distillation experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Student(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        def block(inp, out):
            return nn.Sequential(nn.Conv2d(inp, out, 3, stride=2, padding=1, bias=False),
                                 nn.BatchNorm2d(out), nn.SiLU())
        self.net = nn.Sequential(block(3, width), block(width, width * 2),
                                 block(width * 2, width * 4), nn.Conv2d(width * 4, 128, 1))

    def forward(self, image):
        return self.net(image)


class Images(Dataset):
    def __init__(self, manifest, size):
        self.paths = [line.strip() for line in Path(manifest).read_text(encoding='utf-8').splitlines() if line.strip()]
        if not self.paths:
            raise ValueError('Empty image manifest')
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from ultralytics.data.augment import LetterBox
        image = cv2.imread(self.paths[index])
        if image is None:
            raise FileNotFoundError(self.paths[index])
        image = LetterBox(new_shape=(self.size, self.size), auto=False)(image=image)
        image = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(image).float().div_(255)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--widths', nargs='+', type=int, default=[16, 32, 48])
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--max-batches', type=int, default=0)
    args = parser.parse_args()
    if args.size % 32 or args.epochs < 1 or len(set(args.widths)) != len(args.widths):
        raise ValueError('Invalid size, epochs or duplicate widths')
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('This experiment requires CUDA for the SPiT teacher')
    from ultralytics import YOLO
    teacher = YOLO(args.teacher).model.float().to(device).eval()
    wrapper = teacher.model[4]
    if type(wrapper).__name__ != 'RegionP3ReplacementWrapper' or not hasattr(wrapper, 'fusion'):
        raise ValueError('Expected a trained region-P3 replacement checkpoint at layer 4')
    teacher.requires_grad_(False)
    dataset = Images(args.manifest, args.size)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=True, generator=torch.Generator().manual_seed(args.seed))
    students = {width: Student(width).to(device) for width in args.widths}
    optimizers = {width: torch.optim.AdamW(student.parameters(), lr=args.lr) for width, student in students.items()}
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    provenance = {'args': vars(args), 'teacher_sha256': sha256(args.teacher),
                  'manifest_sha256': sha256(args.manifest), 'image_count': len(dataset),
                  'torch': torch.__version__, 'cuda': torch.version.cuda,
                  'gpu': torch.cuda.get_device_name(), 'target': 'trained teacher layer 4 generated P3',
                  'teacher_in_eval': True, 'loss': 'MSE divided by target mean square',
                  'preprocess': 'ultralytics LetterBox RGB / 255; no augmentation',
                  'student_parameters': {str(w): sum(p.numel() for p in s.parameters()) for w, s in students.items()}}
    (out / 'manifest.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    for epoch in range(args.epochs):
        started = time.monotonic(); totals = {w: 0.0 for w in students}; count = 0
        for image in loader:
            image = image.to(device, non_blocking=True)
            with torch.no_grad():
                target = wrapper.fusion.generate_dense(image, (args.size // 8, args.size // 8), output_dtype=torch.float32).detach()
                scale = target.square().mean().clamp_min(1e-8)
            for width, student in students.items():
                optimizers[width].zero_grad(set_to_none=True)
                prediction = student(image)
                if prediction.shape != target.shape:
                    raise RuntimeError(f'Unexpected shape: {prediction.shape} vs {target.shape}')
                loss = (prediction - target).square().mean() / scale
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss for student {width}')
                loss.backward(); optimizers[width].step(); totals[width] += float(loss.detach()) * image.shape[0]
            count += image.shape[0]
            if args.max_batches and (count + args.batch - 1) // args.batch >= args.max_batches:
                break
        metrics = {'epoch': epoch + 1, 'examples': count, 'seconds': time.monotonic() - started,
                   'mean_normalized_mse': {str(w): totals[w] / count for w in students}}
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(metrics) + '\n')
        for width, student in students.items():
            temp = out / f'student_{width}.tmp'
            torch.save({'epoch': epoch + 1, 'width': width, 'model': student.state_dict(),
                        'optimizer': optimizers[width].state_dict(), 'provenance': provenance}, temp)
            os.replace(temp, out / f'student_{width}_last.pt')
        print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
