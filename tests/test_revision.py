import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from maskface.revision.data import make_pairs
from maskface.revision.evaluation import verification_metrics
from maskface.revision.geometry import BBoxMaskRenderer, pixel_box
from maskface.revision.models import RecognitionModel, make_head
from maskface.revision.small_engine import recovery_loss


@pytest.fixture(autouse=True)
def small_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_coverage_denominator_is_original_bbox(tmp_path):
    template = Image.new("RGBA", (100, 70))
    ImageDraw.Draw(template).ellipse((2, 2, 98, 68), fill=(20, 180, 200, 255))
    for style in ["cloth", "surgical", "N95", "KN95"]:
        template.save(tmp_path / f"{style}.png")
    renderer = BBoxMaskRenderer(tmp_path)
    image = Image.new("RGB", (200, 200), "white")
    landmarks = [[75, 80], [125, 80], [100, 105], [83, 125], [117, 125]]
    for rate in [.1, .4, .8]:
        _, alpha, meta = renderer.render(image, [50, 50, 150, 150], landmarks, rate, 42)
        measured = (np.asarray(alpha)[50:150, 50:150] >= 128).mean()
        assert measured == meta["measured_bbox_rate"]
        assert abs(measured - rate) <= .01
    assert pixel_box([-2.5, 3.2, 220.7, 199.4], (200, 200)) == [0, 3, 200, 200]


def test_fair_initialization_and_standard_cbam():
    baseline, attention = RecognitionModel("B", pretrained=False), RecognitionModel("A", pretrained=False)
    for key, value in baseline.encoder.backbone.state_dict().items():
        assert torch.equal(value, attention.encoder.backbone.state_dict()[key])
    image = torch.rand(2, 3, 112, 112)
    baseline.eval()
    attention.eval()
    with torch.no_grad():
        # Standard .5*.5 initial attention scales disappear under L2 normalization.
        assert torch.allclose(baseline(image)["embedding"], attention(image)["embedding"], atol=1e-5)


def test_high_layers_train_and_batchnorm_does_not_drift():
    model = RecognitionModel("A", pretrained=False).train()
    head = make_head(4)
    mean = model.encoder.backbone.layer4[0].bn1.running_mean.clone()
    image = torch.rand(2, 3, 112, 112)
    loss = torch.nn.functional.cross_entropy(head(model(image)["embedding"], torch.tensor([0, 1])), torch.tensor([0, 1]))
    loss.backward()
    assert model.encoder.backbone.conv1.weight.grad is None
    assert model.encoder.backbone.layer2[0].conv1.weight.grad is None
    assert model.encoder.backbone.layer3[0].conv1.weight.grad.abs().sum() > 0
    assert model.encoder.backbone.layer4[0].conv1.weight.grad.abs().sum() > 0
    assert model.encoder.attention[0].mlp[-1].weight.grad.abs().sum() > 0
    assert model.encoder.attention[1].conv.weight.grad.abs().sum() > 0
    assert torch.equal(mean, model.encoder.backbone.layer4[0].bn1.running_mean)


def test_restoration_is_on_identity_path_without_oracle():
    model = RecognitionModel("ART", pretrained=False)
    result = model(torch.rand(2, 3, 112, 112))
    direction = torch.randn_like(result["embedding"])
    (result["embedding"] * direction).sum().backward()
    assert model.restorer.output.weight.grad.abs().sum() > 0
    assert result["restoration"]["image"].shape == (2, 3, 112, 112)
    assert result["attribute"].shape == (2,)


def test_pairs_are_unique_and_labels_are_correct():
    rows = [{"person": p} for p in ["a", "a", "b", "b", "c", "c"]]
    pairs = make_pairs(rows, negative_count=50000)
    assert len(pairs) == 15
    assert len({(a, b) for a, b, _ in pairs}) == len(pairs)
    assert all(label == int(rows[a]["person"] == rows[b]["person"]) for a, b, label in pairs)


def test_tied_scores_do_not_fake_low_far_performance():
    result = verification_metrics([1, 1, 0, 0], [.5, .5, .5, .5])
    assert result["tar_at_far_001"] == 0
    assert result["far_at_threshold"] == 0
    assert result["eer"] == .5
    perfect = verification_metrics([1, 1, 0, 0], [.9, .8, .2, .1])
    assert perfect["tar_at_far_001"] == 1 and perfect["eer"] == 0


def test_real_samples_never_receive_false_pixel_supervision():
    class TinyEncoder(torch.nn.Module):
        def forward(self, image):
            vector = torch.nn.functional.normalize(image.mean((2, 3)), dim=1)
            return vector, vector

    image = torch.rand(4, 3, 12, 12, requires_grad=True)
    region = torch.zeros(4, 1, 12, 12, requires_grad=True)
    batch = {"paired": torch.tensor([True, False, True, False]), "clean": torch.rand_like(image),
             "mask": torch.ones(4, 1, 12, 12)}
    loss, count, _ = recovery_loss({"image": image, "region_logits": region}, batch, TinyEncoder(), .1)
    gradient = torch.autograd.grad(loss, image, retain_graph=True)[0]
    assert count == 2 and gradient[1].abs().sum() == 0 and gradient[3].abs().sum() == 0
    # Unequal valid counts across microbatches must preserve the full-batch gradient.
    parts = []
    for indices in [slice(0, 1), slice(1, 4)]:
        mini, eligible, _ = recovery_loss({"image": image[indices], "region_logits": region[indices]},
                                         {k: v[indices] for k, v in batch.items()}, TinyEncoder(), .1)
        parts.append(mini * eligible / count)
    accumulated = torch.autograd.grad(sum(parts), image)[0]
    assert torch.allclose(gradient, accumulated, atol=1e-7, rtol=1e-5)


def test_mixed_sampling_is_balanced_by_domain_and_reproducible():
    from maskface.revision.mixed import MixedTrainingDataset

    dataset = object.__new__(MixedTrainingDataset)
    dataset.cfg = {"epoch_samples": 1536, "domain_probabilities": {"synthetic": .7, "real_masked": .2, "clean": .1}}
    dataset.seed, dataset._epoch = 42, 1
    dataset.pools = {domain: [{"person": f"{domain}_{i}", "original_id": str(i)} for i in range(4)]
                     for domain in ["synthetic", "real_masked", "clean"]}
    first = dataset.schedule()
    assert first == dataset.schedule()
    assert len(first) == 1536
    assert [sum(d == domain for d, _ in first) for domain in ["synthetic", "real_masked", "clean"]] == [1075, 307, 154]
    dataset._epoch = 2
    assert first != dataset.schedule()


def test_detector_upscaling_does_not_make_an_eye_crop_a_valid_original_face():
    from maskface.revision.quality_v2 import geometry_failure

    # A real regression: 50x72 source upscaled for detection, but the box
    # covers only a 15x17-pixel eye patch in the original image.
    bad = {"source_size": [50, 72], "detector_size": [160, 230],
           "bbox_pixels": [0, 24, 15, 41], "landmarks": [[3, 28], [9, 28], [6, 32], [4, 36], [8, 36]]}
    assert geometry_failure(bad) is not None
    valid = {"source_size": [160, 160], "bbox_pixels": [20, 20, 140, 150],
             "landmarks": [[52, 60], [108, 60], [80, 88], [60, 115], [100, 115]]}
    assert geometry_failure(valid) is None
