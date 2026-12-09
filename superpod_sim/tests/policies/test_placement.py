from dataclasses import fields, replace

import pytest

from superpod_sim.frozen import engine_api as api, views as v
from superpod_sim.policies.contracts import RouteInfo, TransferEntry, TransferPlan
from superpod_sim.policies.place_topo import BlindPlacement, PlacementConfig, TopologyPlacement
from superpod_sim.policies.static_queue import finish_estimate_ns, reuse_ppm


def sample(*, tier=2, traffic=(), hist=(), pages=1, now=200):
    def obs(x):
        return v.Observed(v.Window(0, now), 1, x)
    args = [obs(0), obs(pages), obs(0), obs(0), 1, obs(()), obs(()), obs(()), obs(hist)]
    return v.L1State(*args) if tier == 1 else v.L2Traffic(
        *args, obs(()), obs(traffic), obs(()), obs(()))


STATES = tuple(api.StateCandidate(s) for s in ("a", "b"))
SLOW = RouteInfo("says-fast", "A", "in", 500_000_000)
FAST = RouteInfo("says-slow", "B", "in", 1_000_000_000)
BASE = PlacementConfig(unit_bytes=100, recompute_ns=1_000)


def plan(cfg=BASE, *, states=STATES[:1], routes=(SLOW, FAST), due=(), **obs):
    return TopologyPlacement(cfg).place(states, due, routes, sample(**obs)).entries


def test_same_routes_choose_by_authorized_metadata_not_token_text():
    assert plan() == (TransferEntry("a", FAST.route_token),)
    b = v.TrafficBucket("B", "in", 200)
    assert plan(traffic=(b,)) == (TransferEntry("a", SLOW.route_token),)
    assert plan(traffic=(replace(b, direction="out"),)) == (TransferEntry("a", FAST.route_token),)
    # Relabel opaque strings only: decision follows same granted attributes.
    other = replace(FAST, route_token="A:looks:like:wrong:plane")
    assert plan(routes=(SLOW, other)) == (TransferEntry("a", other.route_token),)


def test_projection_has_no_route_fields_beyond_signed_four_and_no_path_in_plan():
    assert [f.name for f in fields(RouteInfo)] == ["route_token", "plane", "direction", "conservative_bw"]
    assert [f.name for f in fields(TransferEntry)] == ["state_id", "route_token"]
    assert plan(routes=(replace(FAST, conservative_bw=0),)) == ()
    assert plan(routes=()) == ()


def test_known_deadlines_and_predictor_local_batch_load_not_simulator_clock():
    # a and b cost 100 ns each; second cannot also meet now+100 on one plane.
    due = tuple(api.StateDeadline(s.state_id, 300) for s in STATES)
    assert plan(states=STATES, routes=(FAST,), due=due) == (TransferEntry("a", FAST.route_token),)
    # Reorder by deadline; now choose b first and keep a on the same channel when slack allows.
    later_a = (api.StateDeadline("a", 500), api.StateDeadline("b", 320))
    assert [x.state_id for x in plan(states=STATES, routes=(FAST,), due=later_a)] == ["b", "a"]
    assert plan(due=(api.StateDeadline("a", 299),)) == ()
    assert plan(replace(BASE, recompute_ns=99)) == ()
    assert plan(replace(BASE, recompute_ns=100)) == ()  # tie: no copy
    assert finish_estimate_ns(3, 1, 3_000_000_000, startup_ns=7) == 9


@pytest.mark.parametrize("operation", ["demand", "offload", "prefetch"])
def test_active_recurrence_always_local_on_both_arms(operation):
    cfg = replace(BASE, operation=operation, state_kind="active_state", prefetch=True)
    assert plan(cfg) == ()
    assert not BlindPlacement(cfg).default_candidates(STATES, sample(tier=1))


@pytest.mark.parametrize("kind", ["history_kv", "checkpoint", "sparse_index", "sparse_hot_kv"])
def test_separate_prefetch_needs_switch_known_deadline_and_sufficient_expected_reuse(kind):
    cfg = replace(BASE, operation="prefetch", state_kind=kind)
    due = (api.StateDeadline("a", 300),)
    hi = (v.ReuseDistanceBin(0, 2, 40),)
    lo = (v.ReuseDistanceBin(0, 2, 1), v.ReuseDistanceBin(10, None, 9))
    assert not plan(cfg, due=due, hist=hi)
    assert not plan(replace(cfg, prefetch=True), hist=hi)
    assert plan(replace(cfg, prefetch=True), due=due, hist=hi)
    assert not plan(replace(cfg, prefetch=True), due=due, hist=lo)
    # Demand does not silently become a prefetch when the feature is toggled.
    assert plan(replace(cfg, operation="demand", prefetch=True)) == plan(BASE)


def test_pressure_writeout_charges_one_time_write_and_independent_future_restore_cost():
    cfg = replace(BASE, operation="offload", prior_reuse_ppm=1_000_000, restore_prior_ns=50)
    assert not plan(cfg, pages=cfg.low_watermark_pages + 1)
    assert plan(cfg, pages=cfg.low_watermark_pages)
    assert not plan(replace(cfg, restore_prior_ns=1_100))
    assert plan(replace(cfg, restore_prior_ns=1_100, pressure_relief_ns=300))
    assert not plan(replace(cfg, prior_reuse_ppm=0))
    assert reuse_ppm((), 8, 13) == 13


def test_blind_proposes_only_ids_while_trusted_adapter_can_use_same_backend():
    policy = BlindPlacement(BASE)
    view = sample(tier=1)
    assert type(view) is v.L1State
    assert policy.place(STATES, (), (), view) == TransferPlan()
    assert policy.default_candidates(STATES, view) == ("a", "b")
    # Never invent a token from L1's empty route set, even under pressure.
    assert not BlindPlacement(replace(BASE, operation="offload")).default_candidates(
        STATES, sample(tier=1, pages=2))


def test_invalid_config_and_zero_rate_rejected_no_false_cost():
    with pytest.raises(ValueError):
        PlacementConfig(operation="future-event")
    with pytest.raises(ValueError):
        PlacementConfig(unit_bytes=0)
    with pytest.raises(ValueError):
        finish_estimate_ns(1, 0, 0)
