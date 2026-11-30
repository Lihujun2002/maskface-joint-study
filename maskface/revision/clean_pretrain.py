"""Bounded clean-face refinement of the shared, standard ResNet18 identity model.

Only existing training identities are used. This is a common preparation for all
comparison arms, not a stronger initializer reserved for an improved method.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from maskface.common import json_dump, seed_everything, sha256

from .data import FOLDER, OUTPUT, read_rows
from .engine import atomic_checkpoint
from .evaluation import ValidationInputs
from .models import RecognitionModel, make_head, set_margin


def augment(images, rng):
    """Deterministic modest photometric variation and horizontal reflection."""
    values = images.astype(np.float32) / 255
    flip = rng.random(len(values)) < .5
    values[flip] = values[flip, :, :, ::-1]
    contrast = rng.uniform(.85, 1.15, (len(values), 1, 1, 1))
    brightness = rng.uniform(-.06, .06, (len(values), 1, 1, 1))
    mean = values.mean((2, 3), keepdims=True)
    return np.clip((values - mean) * contrast + mean + brightness, 0, 1).astype(np.float32)


def run(args):
    seed_everything(args.seed, threads=args.threads)
    rows = [r for r in read_rows() if r['split'] == 'train']
    people = sorted({r['person'] for r in rows})
    mapping = {p: i for i, p in enumerate(people)}
    labels = np.array([mapping[r['person']] for r in rows], dtype=np.int64)
    counts = Counter(labels.tolist())
    probabilities = np.array([1 / counts[int(label)] for label in labels])
    probabilities /= probabilities.sum()
    initial_spec = json.loads(Path(args.initial).with_name('specification.json').read_text('utf-8'))
    if initial_spec['classes'] != people:
        raise ValueError('Shared refinement must retain the same training identity table')
    folder = OUTPUT / 'development' / args.name
    folder.mkdir(parents=True, exist_ok=True)
    spec = {'stage': 'shared_clean_identity_refinement_validation_only', 'arguments': vars(args),
            'classes': people, 'training_images': len(rows), 'epochs': args.epochs,
            'initial_sha256': sha256(args.initial), 'manifest_sha256': sha256(FOLDER / 'manifest.json'),
            'code': {name: sha256(Path(__file__).with_name(name)) for name in ['clean_pretrain.py', 'models.py', 'evaluation.py']},
            'selection': 'same eight-level validation mean TAR, then lower EER; epoch zero eligible',
            'fairness': 'Any adopted refinement is shared by B/A/AT/AR/ART with unchanged comparison budgets',
            'batchnorm': 'running statistics fixed as in the existing experiment',
            'data': 'existing training LFW originals only; no new identities or test scoring'}
    spec_path = folder / 'specification.json'
    if spec_path.exists() and json.loads(spec_path.read_text('utf-8')) != spec:
        raise ValueError('Refinement configuration or source changed; use a new name')
    json_dump(spec_path, spec)
    if (folder / 'complete.json').exists():
        print('Already complete', args.name, flush=True)
        return
    pixels = []
    for row in rows:
        with Image.open(FOLDER / row['image_path']) as source:
            pixels.append(np.asarray(source.convert('RGB')).transpose(2, 0, 1))
    pixels = np.stack(pixels)
    model = RecognitionModel('B', args.seed)
    head = make_head(len(people), args.seed, margin=.3)
    initial = torch.load(args.initial, map_location='cpu', weights_only=True)
    model.load_state_dict(initial['model'])
    head.load_state_dict(initial['head'])
    optimizer = torch.optim.AdamW([
        {'params': list(model.encoder.backbone.layer3.parameters()) + list(model.encoder.backbone.layer4.parameters()), 'lr': args.backbone_lr},
        {'params': list(model.encoder.embedding.parameters()) + list(head.parameters()), 'lr': args.head_lr}
    ], weight_decay=.001)
    for group in optimizer.param_groups:
        group['initial_lr'] = group['lr']
    validation = ValidationInputs()
    history, start = [], 0
    if (folder / 'last.pt').exists():
        checkpoint = torch.load(folder / 'last.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        head.load_state_dict(checkpoint['head'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start, history, best = checkpoint['epoch'], checkpoint['history'], tuple(checkpoint['best_key'])
        torch.set_rng_state(checkpoint['torch_rng_state'])
    else:
        score = validation.evaluate(model)
        best = (score['mean_tar'], -score['mean_eer'])
        history.append({'epoch': 0, 'validation': score})
        atomic_checkpoint(folder / 'best.pt', {'model': model.state_dict(), 'head': head.state_dict(), 'epoch': 0, 'validation': score})
        json_dump(folder / 'history.json', history)
        print(f'{args.name} epoch 0 TAR={100 * score["mean_tar"]:.3f}%', flush=True)
    for epoch in range(start + 1, args.epochs + 1):
        before = time.perf_counter()
        rng = np.random.default_rng(args.seed + epoch)
        indices = rng.choice(len(rows), len(rows), p=probabilities)
        factor = .1 + .9 * (1 + math.cos(math.pi * (epoch - 1) / max(1, args.epochs - 1))) / 2
        for group in optimizer.param_groups:
            group['lr'] = group['initial_lr'] * factor
        model.train()
        set_margin(head, .3)
        total_loss, correct, seen = 0., 0, 0
        for begin in range(0, len(indices), args.batch_size):
            selected = indices[begin:begin + args.batch_size]
            values = augment(pixels[selected], rng)
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(selected), args.microbatch):
                local = selected[offset:offset + args.microbatch]
                image = torch.from_numpy(values[offset:offset + args.microbatch])
                truth = torch.from_numpy(labels[local])
                embedding = model(image)['embedding']
                loss = F.cross_entropy(head(embedding, truth), truth)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite clean refinement loss')
                (loss * len(local) / len(selected)).backward()
                total_loss += loss.item() * len(local)
                with torch.no_grad():
                    prediction = F.linear(embedding, F.normalize(head.weight, dim=1)).argmax(1)
                    correct += int((prediction == truth).sum())
                seen += len(local)
            norm = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], 1.)
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite clean refinement gradient')
            optimizer.step()
        record = {'epoch': epoch, 'examples': seen, 'train_identity_accuracy': correct / seen,
                  'arcface': total_loss / seen, 'training_seconds': time.perf_counter() - before}
        if epoch % args.validation_every == 0 or epoch == args.epochs:
            score = validation.evaluate(model)
            record['validation'] = score
            key = (score['mean_tar'], -score['mean_eer'])
            if key > best:
                best = key
                atomic_checkpoint(folder / 'best.pt', {'model': model.state_dict(), 'head': head.state_dict(), 'epoch': epoch, 'validation': score})
            print(f'{args.name} epoch {epoch}: train ID={100 * correct / seen:.2f}% TAR={100 * score["mean_tar"]:.3f}%', flush=True)
        else:
            print(f'{args.name} epoch {epoch}: train ID={100 * correct / seen:.2f}%', flush=True)
        history.append(record)
        json_dump(folder / 'history.json', history)
        atomic_checkpoint(folder / 'last.pt', {'model': model.state_dict(), 'head': head.state_dict(),
                          'optimizer': optimizer.state_dict(), 'epoch': epoch, 'history': history,
                          'best_key': best, 'torch_rng_state': torch.get_rng_state()})
    json_dump(folder / 'complete.json', {'epochs': args.epochs, 'best_key': best,
              'best_sha256': sha256(folder / 'best.pt'), 'status': 'shared_preparation_not_final_result'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='r18_clean_refinement_s42_v2')
    parser.add_argument('--initial', default='artifacts/a07_revision_v1/development/r18_synthetic_warmup_s42/best.pt')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--microbatch', type=int, default=8)
    parser.add_argument('--validation-every', type=int, default=3)
    parser.add_argument('--backbone-lr', type=float, default=.0001)
    parser.add_argument('--head-lr', type=float, default=.0005)
    run(parser.parse_args())
