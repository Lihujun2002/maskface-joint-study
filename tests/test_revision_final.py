import numpy as np
import pytest
import torch

from maskface.common import json_dump, sha256
from maskface.revision import final_protocol
from maskface.revision.final_evaluation import attribute_metrics, fixed_threshold, identity_metrics, image_metrics
from maskface.revision.final_statistics import (
    exact_signed_rank,
    first_target_epoch,
    holm,
    paired_summary,
    significant_improvement,
)


def test_frozen_file_change_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(final_protocol, "ROOT", tmp_path)
    source = tmp_path / "model.pt"
    source.write_bytes(b"completed weights")
    frozen = {"model.pt": sha256(source)}
    final_protocol.assert_file_hashes(frozen)
    source.write_bytes(b"changed after looking at tests")
    with pytest.raises(ValueError, match="changed"):
        final_protocol.assert_file_hashes(frozen)


def test_incomplete_seal_cannot_open_test_partition(tmp_path, monkeypatch):
    final = tmp_path / "final"
    monkeypatch.setattr(final_protocol, "ROOT", tmp_path)
    monkeypatch.setattr(final_protocol, "OUTPUT", tmp_path)
    monkeypatch.setattr(final_protocol, "FINAL", final)
    with pytest.raises(ValueError, match="requires"):
        final_protocol.verify_seal(open_test=True)
    design = {"runs": [{"variant": "B", "seed": 42, "arguments": {"name": "required_baseline"}}], "files": {}}
    json_dump(final / "design.json", design)
    json_dump(final / "sealed.json", {"design_sha256": sha256(final / "design.json"), "models": [], "test_inputs": {}})
    with pytest.raises(ValueError, match="complete registered design"):
        final_protocol.verify_seal(open_test=True)
    assert not (tmp_path / "new_test_access.json").exists()


def test_exact_seed_statistics_preserve_small_sample_limits_and_ties():
    assert exact_signed_rank([1, 1, 1]) == .25
    assert exact_signed_rank([1] * 8) == 2 / 256
    assert exact_signed_rank([0, 0, 0]) == 1
    assert exact_signed_rank([1, -1]) == 1
    assert exact_signed_rank([0, 1, 1, 1]) == .25
    np.testing.assert_allclose(holm([.04, .01, .03]), [.06, .03, .06])
    np.testing.assert_allclose(holm([2 / 256] * 3), [6 / 256] * 3)


def test_reconstruction_metrics_have_known_scale_and_attribute_imbalance_is_visible():
    prediction, target = torch.zeros(2, 3, 12, 12), torch.ones(2, 3, 12, 12)
    scores = image_metrics(prediction, target, torch.ones(2, 1, 12, 12))
    np.testing.assert_allclose(scores["psnr"], 0, atol=1e-6)
    np.testing.assert_allclose(scores["masked_psnr"], 0, atol=1e-6)
    np.testing.assert_allclose(scores["ssim"], .0001 / 1.0001, atol=1e-7)
    attributes = attribute_metrics([0, 1, 1, 1], [1, 1, 1, 1])
    assert attributes["accuracy"] == .75
    assert attributes["balanced_accuracy"] == .5
    assert attributes["confusion_matrix"] == [[0, 1], [0, 3]]


def test_one_deployment_threshold_uses_validation_only_for_all_conditions():
    validation = {"levels": [{"threshold": .4}, {"threshold": .7}], "real_validation": {"threshold": .6}}
    assert fixed_threshold(validation) == .7
    scores = identity_metrics([0,0,1,1],[.2,.8,.4,.9],.5)
    assert scores["confusion_matrix_at_threshold"] == [[1,1],[1,1]]
    assert scores["macro_f1_at_threshold"] == .5


def test_paired_t_inference_keeps_seed_units_and_handles_degenerate_variance():
    records = []
    for seed, gain in zip([42, 3407, 2026], [.01, .02, .03]):
        records.extend([{"variant":"B","seed":seed,"synthetic":{"mean_tar":.1}},
                        {"variant":"ART","seed":seed,"synthetic":{"mean_tar":.1+gain}}])
    result = paired_summary(records,"ART","B","mean_tar",[42,3407,2026])
    assert result["gain_pp"] == pytest.approx(2)
    assert result["raw_paired_t_p"] == pytest.approx(.07417990022744853)
    assert result["raw_exact_signed_rank_p"] == .25
    for record in records:
        record["synthetic"]["mean_tar"] = .11 if record["variant"] == "ART" else .1
    result = paired_summary(records,"ART","B","mean_tar",[42,3407,2026])
    assert result["raw_paired_t_p"] is None
    assert result["t_interval_95_pp"] is None
    assert result["raw_exact_signed_rank_p"] == .25


def test_convergence_never_invents_reaching_times_between_validation_or_after_budget():
    history = [{'epoch': 0, 'validation': {'mean_tar': .1}}, {'epoch': 1},
               {'epoch': 2, 'validation': {'mean_tar': .115}}, {'epoch': 4, 'validation': {'mean_tar': .11}}]
    assert first_target_epoch(history, .11) == 2
    assert first_target_epoch(history, .12) is None
    assert first_target_epoch(history, .1) == 0


def test_statistically_significant_deterioration_is_not_a_success():
    assert not significant_improvement({'gain_pp': -6, 'holm_adjusted_p': .001})
    assert not significant_improvement({'gain_pp': 6, 'holm_adjusted_p': .2})
    assert significant_improvement({'gain_pp': 6, 'holm_adjusted_p': .001})
