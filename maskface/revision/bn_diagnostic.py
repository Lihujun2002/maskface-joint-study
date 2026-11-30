"""Validation-only check of fixed ImageNet BN statistics on face inputs.

No optimizer, test image, architecture change, or official run is involved.
Two training-only calibration scopes are fixed before observing their scores.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from maskface.common import ROOT, json_dump, seed_everything, sha256

from .data import OUTPUT
from .engine import batch_from_dataset
from .mixed import MixedTrainingDataset, MixedValidation
from .models import RecognitionModel
from .paired_views import TrainingCounterparts


def run():
    seed_everything(42, threads=1)
    source = OUTPUT / 'development/r18_clean_refinement_s42_v2/best.pt'
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    dataset = MixedTrainingDataset(42, 1)
    dataset.prepare_cache()
    counterparts = TrainingCounterparts(dataset)
    validation = MixedValidation()
    result = {'scope': 'validation_only_normalization_diagnostic', 'checkpoint_sha256': sha256(source),
              'calibration_sources': 'first 1024 training inputs of fixed seed 42 epoch 1 and their training-only clean counterparts',
              'fixed_scopes': ['high', 'all'], 'baseline': checkpoint['validation'], 'candidates': []}
    folder = OUTPUT / 'diagnostics/normalization_calibration'
    folder.mkdir(parents=True, exist_ok=True)
    for scope in result['fixed_scopes']:
        model = RecognitionModel('B', pretrained=False).eval()
        model.load_state_dict(checkpoint['model'])
        model.requires_grad_(False)
        changed = []
        for name, module in model.encoder.backbone.named_modules():
            if isinstance(module, nn.BatchNorm2d) and (scope == 'all' or name.startswith(('layer3.', 'layer4.'))):
                module.reset_running_stats()
                module.momentum = None
                module.train()
                changed.append(name)
        with torch.inference_mode():
            for start in range(0, 1024, 32):
                indices = np.arange(start, start + 32)
                batch = counterparts.append(batch_from_dataset(dataset, indices, torch.device('cpu')),
                                            [dataset.metadata[int(i)] for i in indices])
                model(batch['image'])
        model.eval()
        score = validation.evaluate(model, batch_size=16)
        item = {'scope': scope, 'changed_running_stat_layers': changed, 'validation': score,
                'mean_tar_gain_pp': 100 * (score['mean_tar'] - result['baseline']['mean_tar'])}
        result['candidates'].append(item)
        json_dump(folder / 'results.json', result)
        torch.save({'model': model.state_dict(), 'head': checkpoint['head'], 'validation': score,
                    'source_sha256': sha256(source), 'scope': scope}, folder / f'{scope}.pt')
        print(json.dumps({'scope': scope, 'mean_tar': score['mean_tar'], 'real_tar': score['real_validation']['tar_at_far_001'],
                          'gain_pp': item['mean_tar_gain_pp']}), flush=True)
    json_dump(folder / 'provenance.json', {'source': str(source.relative_to(ROOT)),
              'code_sha256': sha256(Path(__file__)), 'test_scores_accessed': False})


if __name__ == '__main__':
    run()
