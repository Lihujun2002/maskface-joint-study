"""Training-only clean counterparts; no extra inference inputs or identity loss."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from maskface.common import ROOT, sha256


def append_clean_views(batch):
    # Real masked photographs have no pixel-paired target and must never enter
    # this branch. Existing unmasked examples are not duplicated either.
    selected = batch['paired'].bool() & (batch['rate'] > 0)
    if not selected.any():
        return batch
    additional = {key: value[selected] for key, value in batch.items()}
    additional['image'] = additional['clean']
    additional['mask'] = torch.zeros_like(additional['mask'])
    additional['attribute'] = torch.zeros_like(additional['attribute'])
    additional['rate'] = torch.zeros_like(additional['rate'])
    return {key: torch.cat([value, additional[key]], dim=0) for key, value in batch.items()}


class TrainingCounterparts:
    """Same-identity real clean photographs add classification supervision only."""

    def __init__(self, dataset):
        self.groups, self.pixels = {}, {}
        for row in dataset.rows:
            if row['split'] != 'train':
                raise ValueError('Counterparts must come from the training partition')
            if row['dataset'] == 'rmfrd' and row['attribute'] == 0:
                self.groups.setdefault(dataset.classes[row['person']], []).append(row)
        for group in self.groups.values():
            group.sort(key=lambda r: r['original_id'])

    def append(self, batch, metadata):
        output = append_clean_views(batch)
        indices = [i for i, row in enumerate(metadata) if row['domain'] == 'real_masked']
        if not indices:
            return output
        images = []
        for i in indices:
            label = int(batch['identity'][i])
            group = self.groups.get(label)
            if not group:
                raise ValueError('A real training identity has no retained clean counterpart')
            seed = int(metadata[i]['augmentation_seed'])
            row = group[seed % len(group)]
            key = row['image_path']
            if key not in self.pixels:
                path = ROOT / key
                if sha256(path) != row['aligned_sha256']:
                    raise ValueError('Real clean training pixels changed')
                with Image.open(path) as source:
                    self.pixels[key] = np.asarray(source.convert('RGB')).transpose(2, 0, 1)
            pixels = self.pixels[key]
            images.append(pixels[:, :, ::-1] if seed % 2 else pixels)
        image = torch.from_numpy(np.stack(images).astype(np.float32) / 255).to(batch['image'].device)
        additional = {key: value[indices] for key, value in batch.items()}
        additional.update(image=image, clean=image, mask=torch.zeros_like(additional['mask']),
                          paired=torch.zeros_like(additional['paired']),
                          attribute=torch.zeros_like(additional['attribute']), rate=torch.zeros_like(additional['rate']))
        return {key: torch.cat([value, additional[key]], dim=0) for key, value in output.items()}
