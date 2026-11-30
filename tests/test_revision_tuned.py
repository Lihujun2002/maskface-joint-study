import torch
from torch.nn import functional as F

from maskface.revision.models import RecognitionModel as OriginalModel
from maskface.revision.tuned_models import RecognitionModel


def test_regional_attribute_shares_the_required_identity_backbone():
    torch.set_num_threads(2)
    image = torch.rand(2, 3, 112, 112)
    baseline = OriginalModel("A", seed=42, pretrained=False).eval()
    model = RecognitionModel("AT", seed=42, pretrained=False).eval()
    output = model(image)
    with torch.no_grad():
        assert torch.equal(output["embedding"], baseline(image)["embedding"])
    F.binary_cross_entropy_with_logits(output["attribute"], torch.tensor([0., 1.])).backward()
    assert model.encoder.backbone.layer3[0].conv1.weight.grad.abs().sum() > 0
    assert model.encoder.backbone.conv1.weight.grad is None
    assert model.attribute[-1].weight.grad.abs().sum() > 0
    assert model._attribute_features is None


def test_joint_attribute_uses_original_input_features_and_no_oracle():
    torch.set_num_threads(2)
    model = RecognitionModel("ART", seed=42, pretrained=False).eval()
    seen = []
    handle = model.encoder.attention.register_forward_hook(lambda module, inputs, output: seen.append(output.detach().clone()))
    with torch.no_grad():
        output = model(torch.rand(2, 3, 112, 112))
        assert len(seen) == 2
        assert not torch.equal(seen[0], seen[1])
        assert torch.equal(output["attribute"], model.attribute(seen[1]).flatten())
        assert model._attribute_features is None
    handle.remove()


def test_saved_rng_state_reproduces_attribute_dropout():
    torch.set_num_threads(2)
    model = RecognitionModel("AT", seed=42, pretrained=False).train()
    image = torch.rand(2, 3, 112, 112)
    saved = torch.get_rng_state()
    with torch.no_grad():
        expected = model(image)["attribute"]
        torch.rand(100)
        torch.set_rng_state(saved)
        actual = model(image)["attribute"]
    assert torch.equal(expected, actual)
