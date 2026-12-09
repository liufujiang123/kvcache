"""Paired factorial contrasts on simulator metrics; not hardware confidence claims."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

FACTORS = ("elastic", "topology", "joint")
CUBE = tuple(product((False, True), repeat=3))
CONTRASTS = tuple(s for n in range(1, 4) for s in combinations(range(3), n))
METRICS = {
    "ttft_p50_ns": ("summary", "ttft_ns", "p50"),
    "ttft_p99_ns": ("summary", "ttft_ns", "p99"),
    "tpot_p50_ns": ("summary", "tpot_ns", "p50"),
    "tpot_p99_ns": ("summary", "tpot_ns", "p99"),
    "slo_goodput_rps": ("summary", "slo_goodput_rps"),
    "slo_attainment": ("summary", "slo_attainment"),
    "full_kv_hit_fraction": ("hits", "full_kv_hit_tokens", "request_mean_ratio"),
    "checkpoint_hit_fraction": ("hits", "checkpoint_hit_tokens", "request_mean_ratio"),
    "sparse_index_hit_fraction": ("hits", "sparse_index_hit_tokens", "request_mean_ratio"),
    "allocation_failure_fraction": ("allocation", "failure_rate"),
    "recomputed_tokens": ("summary", "recomputed_tokens"),
    "mean_cost_token_instance_seconds": ("summary", "mean_cost_token_instance_seconds"),
}


def _rat(value):
    if value is None:
        return None
    if type(value) is int:
        return Fraction(value)
    if isinstance(value, list) and len(value) == 2 and all(type(i) is int for i in value):
        return Fraction(*value)
    raise ValueError("expected a P4 exact rational JSON value")


def _value(row, path):
    for key in path:
        if not isinstance(row, dict) or key not in row:
            return None
        row = row[key]
    return _rat(row)


def _json(x):
    if x is None:
        return None
    return x.numerator if x.denominator == 1 else [x.numerator, x.denominator]


def _effect(values, mask):
    """Average of on-minus-off differences; interactions are differences of differences."""
    weighted = sum(((-1) ** sum(not cell[i] for i in mask) * values[cell] for cell in CUBE),
                   Fraction())
    return weighted / (2 ** (3 - len(mask)))


def _interval(values, rng, count):
    if len(values) < 2:
        return None
    estimates = sorted(sum(rng.choices(values, k=len(values)), Fraction()) / len(values)
                       for _ in range(count))
    return [_json(estimates[(count - 1) * 25 // 1000]),
            _json(estimates[(count - 1) * 975 // 1000])]


def paired_effects(cells, *, bootstrap_seed=90210, replicates=2000):
    """One statistical pair is a whole seed with the same frozen input digest."""
    if type(replicates) is not int or replicates < 100:
        raise ValueError("at least 100 bootstrap replicates")
    blocks = defaultdict(dict)
    for row in cells:
        if not row["label"].startswith("cell-"):
            continue  # scale-up and other raw baseline rows are not factorial cells
        k = (row["scenario"], row["model_proxy"], row["seed"])
        flags = row["flags"]
        settings = tuple(flags[key] for key in FACTORS)
        if any(type(x) is not bool for x in settings) or settings in blocks[k]:
            raise ValueError(f"nonboolean or duplicate factorial point: {k} {settings}")
        if row["label"] != "cell-" + "".join(str(int(f)) for f in settings):
            raise ValueError(f"factor label does not match its settings: {row['label']}")
        blocks[k][settings] = row
    if not blocks:
        raise ValueError("no factorial blocks supplied")
    grouped = defaultdict(dict)
    for (scenario, model, seed), levels in sorted(blocks.items()):
        if levels.keys() != set(CUBE):
            raise ValueError(f"incomplete paired factorial block: {scenario} {model} {seed}")
        inputs = {v["input_sha256"] for v in levels.values()}
        if len(inputs) != 1 or not next(iter(inputs)):
            raise ValueError(f"input changed within paired block: {scenario} {model} {seed}")
        grouped[scenario, model][seed] = levels
    results = []
    rng = Random(bootstrap_seed)
    for (scenario, model), matched in sorted(grouped.items()):
        for metric, path in METRICS.items():
            computed = defaultdict(dict)
            for seed, block in matched.items():
                y = {f: _value(row["metrics"], path) for f, row in block.items()}
                if any(v is None for v in y.values()):
                    continue  # null is unobserved, never zero
                for contrast in CONTRASTS:
                    computed[contrast][seed] = _effect(y, contrast)
            for contrast in CONTRASTS:
                by_seed = computed[contrast]
                xs = list(by_seed.values())
                results.append({
                    "scenario": scenario, "model_proxy": model, "metric": metric,
                    "contrast": "*".join(FACTORS[i] for i in contrast),
                    "eligible_pairs": len(xs), "planned_pairs": len(matched),
                    "per_seed": {str(k): _json(v) for k, v in by_seed.items()},
                    "mean": _json(sum(xs, Fraction()) / len(xs)) if xs else None,
                    "paired_bootstrap_ci95": _interval(xs, rng, replicates),
                })
    return {
        "basis": "exploratory paired synthetic trials; not a hardware effect interval",
        "definition": "average signed on-minus-off; interactions are differences of differences",
        "bootstrap_replicates": replicates,
        "bootstrap_seed": bootstrap_seed,
        "excludes_nonfactorial_baselines": True,
        "effects": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matrix = json.loads(args.matrix_json.read_text(encoding="utf-8"))
    args.output.write_text(json.dumps(paired_effects(matrix["cells"]), sort_keys=True,
                                      indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
