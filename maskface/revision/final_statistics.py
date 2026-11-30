"""Seed-level statistics and independently verified low-FAR metrics."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

from maskface.common import ROOT, json_dump, sha256

from .data import read_rows
from .final_protocol import FINAL, read, verify_seal
from .mixed import FOLDER


def exact_signed_rank(differences):
    values = np.round(np.asarray(differences, dtype=float), 12)
    if not np.isfinite(values).all():
        raise ValueError("Signed-rank test requires finite seed differences")
    values = values[np.abs(values) > 1e-12]
    if len(values) == 0:
        return 1.
    if len(values) > 20:
        raise ValueError("Exact sign enumeration is bounded to 20 nonzero paired seeds")
    ranks = rankdata(np.abs(values))
    observed = abs(float((ranks * np.sign(values)).sum()))
    statistics = [abs(float(np.dot(ranks, signs))) for signs in itertools.product([-1, 1], repeat=len(values))]
    return float(np.mean(np.asarray(statistics) >= observed - 1e-12))


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.
    for position, index in enumerate(order):
        running = max(running, min(1., float(values[index]) * (len(values) - position)))
        adjusted[index] = running
    return adjusted.tolist()


def paired_summary(records, improved, control, metric, seeds):
    left = {r["seed"]: r["synthetic"][metric] for r in records if r["variant"] == improved}
    right = {r["seed"]: r["synthetic"][metric] for r in records if r["variant"] == control}
    differences = np.asarray([left[s] - right[s] for s in seeds]) * 100
    standard_deviation = float(differences.std(ddof=1))
    half = float(t.ppf(.975, len(seeds) - 1) * standard_deviation / np.sqrt(len(seeds)))
    # Constant discrete seed differences do not justify an infinite t statistic.
    # The registered conservative fallback is the exact paired sign enumeration.
    t_p = (float(2 * t.sf(abs(differences.mean()) / (standard_deviation / np.sqrt(len(seeds))), len(seeds)-1))
           if standard_deviation > 1e-10 else None)
    return {"comparison": f"{improved}-{control}", "metric": metric, "seeds": seeds,
            "improved_mean_pct": float(np.mean([left[s] for s in seeds]) * 100),
            "control_mean_pct": float(np.mean([right[s] for s in seeds]) * 100),
            "gain_pp": float(differences.mean()), "difference_sd_pp": standard_deviation,
            "differences_pp": differences.tolist(), "raw_exact_signed_rank_p": exact_signed_rank(differences),
            "raw_paired_t_p": t_p,
            "t_interval_95_pp": [float(differences.mean() - half), float(differences.mean() + half)] if t_p is not None else None}


def independently_check_low_far(record):
    sources = {"synthetic": [r for r in read_rows() if r["split"] == "test"],
               "real": read(FOLDER / "real_test_pairs.json")["rows"]}
    score_path = FINAL / "pair_scores" / f"{record['variant']}_s{record['seed']}.npz"
    if sha256(score_path) != record["pair_scores_sha256"]:
        raise ValueError("Pair evidence changed after evaluation")
    with np.load(score_path) as evidence:
        for domain, pairs, scores, metrics in [
            ("synthetic", evidence["synthetic_pairs"], evidence["synthetic_scores"], record["synthetic"]["levels"]),
            ("real", evidence["real_pairs"], evidence["real_scores"][None], [record["real"]]),
        ]:
            labels = pairs[:, 2]
            actual_labels = [int(sources[domain][a]["person"] == sources[domain][b]["person"]) for a, b, _ in pairs]
            if not np.array_equal(labels, actual_labels) or np.any(pairs[:, 0] == pairs[:, 1]):
                raise ValueError("Pair identities disagree with the frozen data manifests")
            if len({(int(a), int(b)) for a, b, _ in pairs}) != len(pairs):
                raise ValueError(f"Duplicate evaluation pairs: {domain}")
            for values, metric in zip(scores, metrics):
                negatives = np.sort(values[labels == 0])[::-1]
                first_disallowed = negatives[math.floor(.001 * len(negatives))]
                direct_tar = float((values[labels == 1] > first_disallowed).mean())
                if abs(direct_tar - metric["tar_at_far_001"]) > 1e-10:
                    raise ValueError("Independent order-statistic TAR disagrees with reported ROC TAR")
                actual_far = float((values[labels == 0] >= record["deployment_threshold"]).mean())
                if abs(actual_far - metric["far_at_threshold"]) > 1e-10:
                    raise ValueError("Fixed-threshold FAR does not match raw scores")


def first_target_epoch(history, target):
    reached = [r['epoch'] for r in history if 'validation' in r and r['validation']['mean_tar'] >= target]
    return min(reached) if reached else None


def significant_improvement(record):
    return record['gain_pp'] > 0 and record['holm_adjusted_p'] < .05


def convergence_analysis(seal, design):
    protocol = design['convergence']
    by = {(r['variant'], r['seed']): r for r in seal['models']}
    comparisons = []
    for improved, control in protocol['comparisons']:
        rows = []
        for seed in design['common_seeds']:
            left, right = by[improved, seed], by[control, seed]
            left_history = read((ROOT / left['checkpoint']).with_name('history.json'))
            right_history = read((ROOT / right['checkpoint']).with_name('history.json'))
            target = right_history[0]['validation']['mean_tar'] + protocol['gain_absolute']
            left_epoch = first_target_epoch(left_history, target)
            right_epoch = first_target_epoch(right_history, target)
            rows.append({'seed': seed, 'target_tar': target, 'improved_epoch': left_epoch, 'control_epoch': right_epoch,
                         'improved_censored': left_epoch is None, 'control_censored': right_epoch is None,
                         'budget_epochs': left['arguments']['epochs'],
                         'improved_reaches_earlier': left_epoch is not None and (right_epoch is None or left_epoch < right_epoch)})
        comparisons.append({'comparison': f'{improved}-{control}', 'seeds': rows,
                            'consistent_earlier_reaching': all(r['improved_reaches_earlier'] for r in rows)})
    return {'protocol': protocol, 'comparisons': comparisons,
            'scope': 'Validation optimization progress at discrete evaluation times, not independent test accuracy or elapsed-time superiority.'}


def summarize():
    seal = verify_seal()
    design = read(FINAL / "design.json")
    records = [read(FINAL / "evaluation" / f"{r['variant']}_s{r['seed']}.json") for r in seal["models"]]
    for record in records:
        independently_check_low_far(record)
    rows, recovery, attributes, performance = [], [], [], []
    for record in records:
        tags = {"variant": record["variant"], "seed": record["seed"]}
        rows.extend({**tags, "dataset": "synthetic", **r} for r in record["synthetic"]["levels"])
        rows.append({**tags, "dataset": "real", "rate": None, **{k: v for k, v in record["real"].items() if k != "attribute"}})
        recovery.extend({**tags, **r} for r in record["synthetic"]["recovery"])
        for domain in ["synthetic", "real"]:
            if "attribute" in record[domain]:
                attributes.append({**tags, "dataset": domain, **record[domain]["attribute"]})
        performance.append({**tags, **record["benchmark"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(FINAL / "results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(recovery).to_csv(FINAL / "restoration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(performance).to_csv(FINAL / "performance.csv", index=False, encoding="utf-8-sig")
    json_dump(FINAL / "attributes.json", attributes)
    common = frame[frame.seed.isin(design["common_seeds"])]
    metrics = ["tar_at_far_001", "eer", "auc", "tar_at_threshold", "far_at_threshold", "balanced_accuracy_at_threshold"]
    summary = common.groupby(["dataset", "rate", "variant"], dropna=False)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(FINAL / "common_seed_summary.csv", encoding="utf-8-sig")
    primary = [paired_summary(records, left, right, metric, design["confirmatory_seeds"])
               for left, right, metric in design["confirmatory_comparisons"]]
    if design["confirmatory_method"] != "paired_t_with_zero_variance_exact_fallback":
        raise ValueError("Unsupported registered confirmatory inference")
    for record in primary:
        use_t = record["raw_paired_t_p"] is not None
        record["primary_raw_p"] = record["raw_paired_t_p"] if use_t else record["raw_exact_signed_rank_p"]
        record["primary_test_used"] = "paired_t" if use_t else "exact_signed_rank_zero_variance_fallback"
    for record, adjusted in zip(primary, holm([r["primary_raw_p"] for r in primary])):
        record["holm_adjusted_p"] = adjusted
    modules = [paired_summary(records, left, right, "mean_tar", design["common_seeds"])
               for left, right in [("A", "B"), ("ART", "AR"), ("ART", "AT"), ("AT", "A")]]
    for record, adjusted in zip(modules, holm([r["raw_exact_signed_rank_p"] for r in modules])):
        record["holm_adjusted_p"] = adjusted
    complete = [r for r in records if r["variant"] == "ART"]
    b = {r["seed"]: r for r in records if r["variant"] == "B"}
    a = [r for r in records if r["variant"] == "A"]
    auxiliary = {domain: float(np.mean([r[domain]["attribute"]["accuracy"] for r in complete])) for domain in ["synthetic", "real"]}
    validation_by = {(r["variant"], r["seed"]): r["validation"]["mean_tar"] for r in seal["models"]}
    validation_gain = float(np.mean([validation_by["ART", s] - validation_by["B", s] for s in design["confirmatory_seeds"]]) * 100)
    convergence = convergence_analysis(seal, design)
    auxiliary_convergence_gain = next(r['consistent_earlier_reaching'] for r in convergence['comparisons'] if r['comparison'] == 'ART-AR')
    requirements = {
        "validation_mean_tar_gain_at_least_6pp": validation_gain >= 6,
        "test_mean_tar_gain_at_least_6pp": primary[0]["gain_pp"] >= 6,
        "attention_high_tar_gain": primary[1]["gain_pp"] > 0,
        "attention_high_eer_reduction": np.mean([r["synthetic"]["high_eer"] - b[r["seed"]]["synthetic"]["high_eer"] for r in a]) < 0,
        "complete_high_tar_gain": primary[2]["gain_pp"] > 0,
        "complete_high_eer_reduction": np.mean([r["synthetic"]["high_eer"] - b[r["seed"]]["synthetic"]["high_eer"] for r in complete]) < 0,
        "attribute_identity_or_convergence_gain": modules[1]["gain_pp"] > 0 or auxiliary_convergence_gain,
        "restoration_identity_gain": modules[2]["gain_pp"] > 0,
        "synthetic_attribute_at_least_95pct": auxiliary["synthetic"] >= .95,
        "real_attribute_at_least_95pct": auxiliary["real"] >= .95,
        "attention_high_tar_significant": significant_improvement(primary[1]),
        "complete_high_tar_significant": significant_improvement(primary[2]),
    }
    result = {"confirmatory_tests": primary, "exploratory_module_tests": modules,
              "requirements": {k: bool(v) for k, v in requirements.items()},
              "all_performance_targets_met": bool(all(requirements.values())), "attribute_accuracy": auxiliary,
              "validation_mean_tar_gain_pp": validation_gain,
              "attribute_identity_gain": modules[1]["gain_pp"] > 0,
              "attribute_convergence_gain": auxiliary_convergence_gain,
              "convergence_analysis": convergence,
              "statistical_significance": {r["comparison"] + ":" + r["metric"]: r["holm_adjusted_p"] < .05 for r in primary},
              "statistics_scope": "Training seeds are repeat units; image pairs and occlusion levels are not independent repeats. Paired t inference and intervals assume approximately normal seed-level differences, an assumption that cannot be reliably checked with three seeds; conditional on shared pretraining and this test partition. Exact sensitivity p values are also reported.",
              "three_seed_module_tests": "Exploratory; the smallest two-sided exact p is 0.25 with three nonzero pairs.",
              "independent_low_far_check_passed": True}
    json_dump(FINAL / "conclusions.json", result)
    print(result["requirements"], flush=True)


if __name__ == "__main__":
    summarize()
