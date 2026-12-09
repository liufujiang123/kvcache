from itertools import product

import pytest

from superpod_sim.experiments.effects import FACTORS, paired_effects


def example():
    result = []
    for seed in (1, 2, 3, 4):
        for a, b, c in product((False, True), repeat=3):
            y = 20 + (7 + seed)*a + 4*b + 9*c + 12*a*b - 3*a*b*c
            flags = (a, b, c)
            result.append(dict(scenario="warm", model_proxy="family", seed=seed,
                               input_sha256=f"fixed-pair-{seed}", flags=dict(zip(FACTORS, flags)),
                               label="cell-"+"".join(str(int(x)) for x in flags),
                               metrics={"summary": {"ttft_ns":{"p50": y}}}))
    return result


def test_exact_factorial_contrasts_and_missing_measurements():
    report = paired_effects(example(), replicates=100)
    rows = {e["contrast"]: e for e in report["effects"] if e["metric"] == "ttft_p50_ns"}
    assert rows["elastic"]["mean"] == [59, 4]
    assert rows["elastic*topology"]["mean"] == [21, 2]
    assert rows["elastic*topology*joint"]["mean"] == -3
    assert rows["elastic"]["eligible_pairs"] == 4
    assert len(rows["elastic"]["paired_bootstrap_ci95"]) == 2
    absent = [e for e in report["effects"] if e["metric"] == "sparse_index_hit_fraction"]
    assert all(e["eligible_pairs"] == 0 and e["mean"] is None
               and e["paired_bootstrap_ci95"] is None for e in absent)
    assert paired_effects(list(reversed(example())), replicates=100) == report


def test_invalid_unpaired_cell_rejected_and_expanded_baseline_not_mixed():
    rows = example()
    rows.append(dict(label="baseline-scaleup"))
    paired_effects(rows)
    with pytest.raises(ValueError, match="input changed"):
        paired_effects([dict(rows[0], input_sha256="different"), *rows[1:]])
    with pytest.raises(ValueError, match="incomplete"):
        paired_effects(rows[1:])
