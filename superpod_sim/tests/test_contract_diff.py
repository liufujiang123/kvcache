"""Static comparison against independent P0 v1.0 T1-confirmed shapes.

The ruling and design specify semantic access and units. These literals pin
the authorized Python projection of both views and all non-view inputs.
They are not generated from the contracts under test.
"""

from dataclasses import FrozenInstanceError, fields, is_dataclass
from inspect import Parameter, isabstract, signature
from typing import Callable, get_type_hints

import pytest

from superpod_sim.frozen import engine_api as api
from superpod_sim.frozen import views as v


# Views draft, "信息集档位": each row is the incremental, allowed information set.
VIEW_ROWS = [
    (v.L0Bare, {
        "occupied_bytes": v.Observed[int],
        "free_pages": v.Observed[int],
        "inflight_bytes": v.Observed[int],
        "queued_count": v.Observed[int],
        "generation": int,
    }),
    (v.L1State, {
        "state_occupancy": v.Observed[tuple[v.StateOccupancy, ...]],
        "refcount_summary": v.Observed[tuple[v.RefcountBin, ...]],
        "checkpoint_positions": v.Observed[tuple[v.CheckpointBin, ...]],
        "reuse_distance_histogram": v.Observed[tuple[v.ReuseDistanceBin, ...]],
    }),
    (v.L2Traffic, {
        "link_bandwidth": v.Observed[tuple[v.LinkBandwidth, ...]],
        "traffic_by_plane_direction": v.Observed[tuple[v.TrafficBucket, ...]],
        "hbm_contention": v.Observed[tuple[v.HBMContention, ...]],
        "numa_ownership": v.Observed[tuple[v.NUMAOwnership, ...]],
    }),
    (v.L3Full, {
        "global_prefix_index": v.Observed[tuple[v.PrefixStatus, ...]],
        "pd_instance_load": v.Observed[tuple[v.InstanceLoad, ...]],
        "slo_slack": v.Observed[tuple[v.SLOSlack, ...]],
    }),
]

# Literal shapes distinguish counts, bytes, token offsets, estimates, and IDs.
VIEW_SUPPORT = [
    (v.Window, {"start_ns": int, "end_ns": int}),
    (v.Observed, {"window": v.Window, "generation": int, "value": v.T}),
    (v.StateOccupancy, {"state_kind": str, "occupied_bytes": int}),
    (v.RefcountBin, {"refcount": int, "object_count": int}),
    (v.CheckpointBin, {"token_offset": int, "checkpoint_count": int}),
    (v.ReuseDistanceBin, {
        "lower_requests": int, "upper_requests": int | None, "sample_count": int,
    }),
    (v.LinkBandwidth, {"link_id": str, "bytes_per_second": float}),
    (v.TrafficBucket, {"plane_id": str, "direction": str, "inflight_bytes": int}),
    (v.HBMContention, {"device_id": str, "read_fraction": float, "write_fraction": float}),
    (v.NUMAOwnership, {"resource_id": str, "numa_id": str}),
    (v.PrefixStatus, {"prefix_id": str, "location_id": str, "ready": bool}),
    (v.InstanceLoad, {
        "instance_id": str, "prefill_queued_count": int, "decode_queued_count": int,
    }),
    (v.SLOSlack, {"request_id": str, "slack_ns": int}),
]


def assert_immutable_shape(record, annotations):
    assert is_dataclass(record)
    assert record.__dataclass_params__.frozen
    assert "__slots__" in record.__dict__
    assert [field.name for field in fields(record)] == list(annotations)
    assert get_type_hints(record) == annotations


def test_policy_observation_tiers_have_exact_field_diff():
    flattened = {}
    previous = object
    for record, added in VIEW_ROWS:
        assert record.__bases__ == (previous,)
        assert not flattened.keys() & added.keys()
        flattened.update(added)
        assert_immutable_shape(record, flattened)
        previous = record


@pytest.mark.parametrize("record,annotations", VIEW_SUPPORT)
def test_observation_payloads_are_frozen_and_unit_typed(record, annotations):
    assert_immutable_shape(record, annotations)


def test_lower_view_does_not_expose_higher_tier_fields_or_allow_mutation():
    observed = v.Observed(v.Window(1, 2), 3, 4)
    bare = v.L0Bare(observed, observed, observed, observed, 3)
    assert not hasattr(bare, "__dict__")
    for _, added in VIEW_ROWS[1:]:
        for field in added:
            assert not hasattr(bare, field)
    with pytest.raises(FrozenInstanceError):
        bare.occupied_bytes = observed
    with pytest.raises(FrozenInstanceError):
        observed.window.start_ns = 0


# T1 B0-03 event phases and v1.0 resource/operation types.
def test_event_key_order_and_operation_contract():
    assert_immutable_shape(api.EventKey, {"tick_ns": int, "phase": api.Phase, "seq": int})
    phases = ["COMPLETE_RELEASE", "ADMISSION", "DECISION", "LAUNCH"]
    assert [phase.name for phase in api.Phase] == phases
    expected = [(8, 3, 9), (9, 0, 5), (9, 1, 1), (9, 1, 3), (9, 2, 0), (9, 3, 0)]
    events = [api.EventKey(tick, api.Phase(phase), seq) for tick, phase, seq in expected]
    assert sorted(reversed(events)) == events
    assert [kind.value for kind in api.OperationKind] == [
        "CpuTask", "Op", "Copy", "Collective", "Alloc", "Free", "Fence",
        "Publish", "Commit", "Abort",
    ]
    assert [mode.value for mode in api.CopyMode] == [
        "local", "registered_async", "device_initiated", "mapped_remote", "staged",
    ]
    assert_immutable_shape(api.Operation, {
        "operation_id": api.OperationId,
        "kind": api.OperationKind,
        "predecessors": tuple[api.OperationId, ...],
        "resources": tuple[api.ResourceId, ...],
        "cancel_on": tuple[api.CancellationTrigger, ...],
    })


def test_copy_plan_has_exact_required_v1_fields():
    assert_immutable_shape(api.CopyPlan, {
        "src": api.EndpointId,
        "dst": api.EndpointId,
        "bytes": int,
        "priority": int,
        "cancel_on": tuple[api.CancellationTrigger, ...],
        "route_token": api.RouteToken,
        "mode": api.CopyMode,
    })
    assert api.RouteToken.__supertype__ is str
    assert all(p.default is Parameter.empty
               for p in signature(api.CopyPlan).parameters.values())


def assert_method(method, arguments, returns):
    parameters = signature(method).parameters
    assert list(parameters) == ["self", *arguments]
    assert all(p.default is Parameter.empty for p in parameters.values())
    assert all(p.kind is Parameter.POSITIONAL_OR_KEYWORD for p in parameters.values())
    assert get_type_hints(method) == arguments | {"return": returns}


def test_engine_abstract_methods_and_signatures():
    methods = {
        "CopyAsync": ({"plan": api.CopyPlan}, api.CopyHandle),
        "OnComplete": ({"h": api.CopyHandle, "cb": Callable[[int], None]}, type(None)),
        "FenceState": ({"h": api.CopyHandle}, api.Pending | api.Completed),
        "Publish": ({"handle": api.CopyHandle}, type(None)),
        "Alloc": ({"kind": api.MemoryKind, "bytes": int, "align": int}, api.AllocationHandle),
        "Reclaim": ({"plan": api.ReclaimPlan}, type(None)),
    }
    assert isabstract(api.EngineAPI)
    assert api.EngineAPI.__abstractmethods__ == methods.keys()
    assert {name for name in vars(api.EngineAPI) if not name.startswith("_")} == methods.keys()
    assert not hasattr(api.EngineAPI, "Fence")
    for name, (args, result) in methods.items():
        assert_method(getattr(api.EngineAPI, name), args, result)
    with pytest.raises(TypeError):
        api.EngineAPI()


def test_v1_policy_action_signatures():
    assert_method(
        api.AllocationPolicy.allocate,
        {"demand": api.AllocationDemand, "views": api.View},
        api.Grant | api.Wait | api.ReclaimPlan,
    )
    assert_method(
        api.PlacementPolicy.place,
        {
            "states": tuple[api.StateCandidate, ...],
            "deadlines": tuple[api.StateDeadline, ...],
            "routes": tuple[api.RouteCandidate, ...],
            "views": api.View,
        },
        api.TransferPlan,
    )
    assert_method(
        api.PrefixPolicy.select_prefix,
        {
            "request": api.ArrivedRequest,
            "ready_bundles": tuple[api.ReadyBundle, ...],
            "routes": tuple[api.RouteCandidate, ...],
            "views": api.View,
        },
        api.RestorePlan,
    )



def test_completion_observation_has_no_predicted_time_or_extra_variant():
    assert_immutable_shape(api.Pending, {})
    assert_immutable_shape(api.Completed, {"tick_ns": int})
    assert api.FenceState == api.Pending | api.Completed
    assert not hasattr(api, "FenceStatus")
    assert api.CompletionCallback == Callable[[int], None]
    pending = api.Pending()
    assert not hasattr(pending, "tick_ns")
    assert api.Completed(22).tick_ns == 22


def test_lifecycle_contains_only_durable_states():
    assert [state.value for state in api.Lifecycle] == [
        "reserved", "writing", "ready", "tombstone",
    ]


# T1 B0-09: same exact-field static gate as VIEW_ROWS. In particular, a
# RouteCandidate is opaque, the current request carries no future lengths,
# and a ReadyBundle carries no global inventory or routing data.
POLICY_INPUTS = [
    (api.AllocationDemand, {"kind": api.MemoryKind, "bytes": int, "align": int}),
    (api.StateCandidate, {"state_id": str}),
    (api.StateDeadline, {"state_id": str, "deadline_ns": int}),
    (api.RouteCandidate, {"route_token": api.RouteToken}),
    (api.ArrivedRequest, {"request_id": str, "arrival_ns": int, "input_tokens": int}),
    (api.ReadyBundle, {"bundle_id": str, "prefix_tokens": int}),
]


@pytest.mark.parametrize("record,annotations", POLICY_INPUTS)
def test_policy_non_view_arguments_match_read_only_allowlists(record, annotations):
    assert_immutable_shape(record, annotations)


def test_policy_arguments_are_value_projections_not_engine_records():
    route = api.RouteCandidate(api.RouteToken("fabric-issued-test-token"))
    request = api.ArrivedRequest("arrived", 0, 17)
    ready = api.ReadyBundle("authorized-ready", 11)
    assert not hasattr(route, "path")
    assert not hasattr(request, "output_tokens")
    assert not hasattr(ready, "global_prefix_index")
    for projection in (route, request, ready):
        assert not hasattr(projection, "__dict__")
    with pytest.raises(FrozenInstanceError):
        route.route_token = api.RouteToken("other")
