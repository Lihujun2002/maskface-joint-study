from types import SimpleNamespace

import torch
from PIL import Image

from maskface.common import sha256
from maskface.revision import paired_views
from maskface.revision.paired_views import TrainingCounterparts, append_clean_views
from maskface.revision.tuned_models import RecognitionModel


def test_real_masks_never_receive_invented_clean_identity_or_pixel_targets():
    # Rows: synthetic mask, real mask, real clean, LFW clean.
    image = torch.arange(4 * 3 * 4 * 4).reshape(4, 3, 4, 4).float()
    batch = {'image': image, 'clean': image + 1000,
             'mask': torch.ones(4, 1, 4, 4), 'identity': torch.tensor([10, 20, 30, 40]),
             'attribute': torch.tensor([1, 1, 0, 0]), 'paired': torch.tensor([True, False, False, True]),
             'rate': torch.tensor([.5, -1., 0., 0.])}
    result = append_clean_views(batch)
    assert result['identity'].tolist() == [10, 20, 30, 40, 10]
    assert torch.equal(result['image'][:4], batch['image'])
    assert torch.equal(result['image'][4], batch['clean'][0])
    assert torch.equal(result['image'][4], result['clean'][4])
    assert result['mask'][4].count_nonzero() == 0
    assert result['attribute'].tolist() == [1, 1, 0, 0, 0]
    assert result['paired'].tolist() == [True, False, False, True, True]
    assert batch['mask'].count_nonzero() == 64


def test_real_counterpart_is_same_identity_classification_only(tmp_path, monkeypatch):
    monkeypatch.setattr(paired_views, 'ROOT', tmp_path)
    path = tmp_path / 'clean.png'
    Image.new('RGB', (4, 4), (100, 120, 140)).save(path)
    row = {'split': 'train', 'dataset': 'rmfrd', 'attribute': 0, 'person': 'rmfrd:p',
           'original_id': 'one', 'image_path': 'clean.png', 'aligned_sha256': sha256(path)}
    provider = TrainingCounterparts(SimpleNamespace(rows=[row], classes={'rmfrd:p': 20}))
    image = torch.zeros(1, 3, 4, 4)
    batch = {'image': image, 'clean': image.clone(), 'mask': torch.zeros(1, 1, 4, 4),
             'identity': torch.tensor([20]), 'attribute': torch.tensor([1]),
             'paired': torch.tensor([False]), 'rate': torch.tensor([-1.])}
    result = provider.append(batch, [{'domain': 'real_masked', 'augmentation_seed': 42}])
    assert result['identity'].tolist() == [20, 20]
    assert result['paired'].tolist() == [False, False]
    assert result['attribute'].tolist() == [1, 0]
    assert result['image'][1].mean() > 0
    assert torch.equal(result['image'][0], image[0])


def test_fixed_restorer_keeps_pixels_on_identity_path_and_shared_features_trainable():
    torch.set_num_threads(2)
    model = RecognitionModel('ART', pretrained=False).train()
    model.restorer.requires_grad_(False)
    output = model(torch.rand(2, 3, 112, 112))
    assert not output['restoration']['image'].requires_grad
    with torch.no_grad():
        expected = model.encoder(output['restoration']['image'])[0]
    assert torch.equal(output['embedding'].detach(), expected)
    (output['embedding'][:, 0].sum() + output['attribute'].sum()).backward()
    assert all(p.grad is None for p in model.restorer.parameters())
    assert model.encoder.backbone.layer4[0].conv1.weight.grad.abs().sum() > 0
    assert model.attribute[-1].weight.grad.abs().sum() > 0
