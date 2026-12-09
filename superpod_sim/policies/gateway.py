"""Trusted P4 boundary, not a plugin. No changes to the signed simulator core."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from itertools import count

from ..frozen import engine_api as api
from ..frozen.views import PrefixStatus
from ..runtime.authorization import PolicyArgumentIssuer, authorize_copy_route
from .contracts import (
    Grant, LocalReadyEntry, ReclaimPlan, RestorePlan, RouteInfo, TransferEntry,
    TransferPlan, Wait, WaitReason,
)

TIERS = ("L0_bare", "L1_state", "L2_traffic", "L3_full")


@dataclass(frozen=True, slots=True)
class LocalRecord:
    """Owned by the trusted adapter; emitted only as a LocalReadyEntry."""
    entry: LocalReadyEntry
    sharing_domain: str
    instance: str
    ready: bool
    compat_key: tuple[str, ...]
    generation: int
    locality_domain: str


def local_ready(tier, records, *, sharing_domain, instance, input_tokens, compat_key,
                generation, locality_domain):
    if TIERS.index(tier) < 1:
        return ()
    scoped = (
        r.entry for r in records
        if r.ready and r.sharing_domain == sharing_domain and r.instance == instance
        and r.compat_key == compat_key and r.generation == generation
        and r.locality_domain == locality_domain
        and type(r.entry) is LocalReadyEntry and type(r.entry.prefix_tokens) is int
        and 0 < r.entry.prefix_tokens <= input_tokens
    )
    return tuple(sorted(scoped, key=lambda x: (x.prefix_tokens, x.bundle_id)))


def global_ready(tier, role, records, *, input_tokens):
    if tier != "L3_full" or role != "reuse":
        return ()
    return tuple(sorted(
        (r for r in records if type(r) is api.ReadyBundle and type(r.prefix_tokens) is int
         and 0 < r.prefix_tokens <= input_tokens),
        key=lambda x: (x.prefix_tokens, x.bundle_id),
    ))


def policy_view(sim, tier, *, role, scopes=None, allowed_global_bundles=()):
    """Issue exact tier view through a role guard; no L3 index from an unscoped list."""
    if role not in {"allocation", "placement", "reuse"}:
        raise PermissionError("unknown P4 policy role")
    if tier == "L3_full" and role != "reuse":
        raise PermissionError("the L3 global index is exclusive to consistency-aware reuse")
    scoped = dict(scopes or {})
    if "ready_prefixes" in scoped:
        ids = {b.bundle_id for b in allowed_global_bundles if type(b) is api.ReadyBundle}
        scoped["ready_prefixes"] = tuple(
            r for r in scoped["ready_prefixes"]
            if tier == "L3_full" and role == "reuse" and type(r) is PrefixStatus
            and r.ready is True and r.prefix_id in ids
        )
    return PolicyArgumentIssuer(sim, tier)._view(scoped)


class FabricIssuer:
    """Bind RouteInfo to real topology-issued routes without interpreting tokens.

    Rates are an exploratory lower estimate (unused directional capacity) at the
    observation tick, not an estimate of a future fence or device performance.
    """
    def __init__(self, sim, topology):
        self.sim, self.topology = sim, topology
        self._routes = {}
        self._attested = {}

    def install(self, src, dst, mode, **kwargs):
        route = self.topology.install_route(self.sim, src, dst, mode, **kwargs)
        self._routes[route.token] = route
        # Bind the invariant fields using the Fabric route object at issuance,
        # never inferred from the serialized token. Rate is refreshed per view.
        ledger = self.sim.resources.bandwidth
        demands = tuple((name, coef) for leg in route.legs for name, coef in leg.demand)
        planes = sorted({ledger[name].plane for name, _ in demands if ledger[name].plane})
        directional = {ledger[name].direction for name, _ in demands if ledger[name].plane}
        direction = "out" if "out" in directional else ("in" if "in" in directional else "local")
        self._attested[route.token] = ("+".join(planes) or "local", direction, demands)
        return route.token

    def route(self, token):
        return self._routes[token]

    def project(self, tier, tokens):
        if TIERS.index(tier) < 2:
            return ()
        result = []
        stream, ledger = self.sim.stream, self.sim.resources.bandwidth
        current = {}
        for flow in stream.active.values():
            for resource, coefficient in flow.demand:
                current[resource] = current.get(resource, 0) + coefficient * flow.rate * 10**9
        # Candidate order is preserved (no trusted performance ranking).
        for token in dict.fromkeys(tokens):
            route = self._routes.get(token)
            if route is None or not authorize_copy_route(
                    self.sim, route_token=token, src=route.src, dst=route.dst, mode=route.mode).allowed:
                continue
            plane, direction, demands = self._attested[token]
            if not demands:
                continue
            residual = min(max(0, ledger[name].capacity_Bps - current.get(name, 0)) // coeff
                           for name, coeff in demands)
            result.append(RouteInfo(token, plane, direction, int(residual)))
        return tuple(result)


class Code(StrEnum):
    ACCEPTED = "accepted"
    WAIT = "wait"
    BAD_PAYLOAD = "bad_payload"
    CONFLICT = "conflict"
    OUT_OF_SCOPE = "out_of_scope"
    STALE = "stale"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"


@dataclass(frozen=True, slots=True)
class Receipt:
    code: Code
    retry_on_state_event: bool = False


@dataclass(frozen=True, slots=True)
class Scope:
    states: frozenset[str] = frozenset()
    routes: frozenset[str] = frozenset()
    bundles: frozenset[str] = frozenset()
    state_kinds: frozenset[str] = frozenset()
    state_route_pairs: frozenset[tuple[str, str]] | None = None
    conflict_keys: frozenset[str] = frozenset()  # trusted overlapping resource/object claims


class ProposalBroker:
    """Consume exactly once at the same decision tick and scope generation.

    P1 owns CPU cost. Receipt ACCEPTED is *preflight*, not a commit or a fence.
    Trusted callers must validate state/path/allocations atomically before any
    async submission, and commit publication only after all required fences.
    """
    def __init__(self, sim, cpu_pool, *, policy_cost_ns=1_000):
        if type(policy_cost_ns) is not int or policy_cost_ns <= 0:
            raise ValueError("policy CPU charge must be strictly positive")
        self.sim, self.cpu_pool, self.policy_cost_ns = sim, cpu_pool, policy_cost_ns
        self._serials = count()
        self._issued = {}
        self._accepted_tick = None
        self._accepted_keys = set()

    def issue(self, generation: int, scope: Scope, *, action: str):
        if action not in {"allocate", "place", "reuse"}:
            raise ValueError("unrecognized proposal action")
        self._issued = {k: v for k, v in self._issued.items() if v[0] == self.sim.now_ns}
        serial = next(self._serials)
        self._issued[serial] = (self.sim.now_ns, generation, scope, action)
        return serial

    @staticmethod
    def _text(x):
        return type(x) is str and bool(x)

    def consume(self, serial, generation, plan, *, action, revalidate=lambda _: True):
        record = self._issued.pop(serial, None)
        if record is None or record[:2] != (self.sim.now_ns, generation):
            return Receipt(Code.STALE, True)
        scope = record[2]
        if action != record[3]:
            return Receipt(Code.OUT_OF_SCOPE)
        if action == "allocate" and type(plan) in (Grant, Wait, ReclaimPlan):
            if type(plan) is Wait:
                if plan.reason is not None and type(plan.reason) is not WaitReason:
                    return Receipt(Code.BAD_PAYLOAD)
                return Receipt(Code.WAIT, True)
            if type(plan) is ReclaimPlan:
                if type(plan.target_bytes) is not int or plan.target_bytes < 1:
                    return Receipt(Code.BAD_PAYLOAD)
                if plan.state_kind is not None:
                    if not self._text(plan.state_kind):
                        return Receipt(Code.BAD_PAYLOAD)
                    if plan.state_kind not in scope.state_kinds:
                        return Receipt(Code.OUT_OF_SCOPE)
        elif action == "place" and type(plan) is TransferPlan and type(plan.entries) is tuple:
            seen = set()
            for part in plan.entries:
                if (type(part) is not TransferEntry
                        or not self._text(part.state_id) or not self._text(part.route_token)):
                    return Receipt(Code.BAD_PAYLOAD)
                if part.state_id in seen:
                    return Receipt(Code.CONFLICT)
                seen.add(part.state_id)
                if (part.state_id not in scope.states or part.route_token not in scope.routes
                        or (scope.state_route_pairs is not None
                            and (part.state_id, part.route_token) not in scope.state_route_pairs)):
                    return Receipt(Code.OUT_OF_SCOPE)
        elif action == "reuse" and type(plan) is RestorePlan:
            if plan.bundle_id is not None:
                if not self._text(plan.bundle_id):
                    return Receipt(Code.BAD_PAYLOAD)
                if plan.bundle_id not in scope.bundles:
                    return Receipt(Code.OUT_OF_SCOPE)
        else:
            return Receipt(Code.BAD_PAYLOAD)
        keys = {("trusted", ident) for ident in scope.conflict_keys}
        if type(plan) is TransferPlan:
            keys.update(("state", e.state_id) for e in plan.entries)
        if self._accepted_tick != self.sim.now_ns:
            self._accepted_tick = self.sim.now_ns
            self._accepted_keys.clear()
        if self._accepted_keys.intersection(keys):
            return Receipt(Code.CONFLICT)
        if not revalidate(plan):
            return Receipt(Code.TEMPORARILY_UNAVAILABLE, True)
        self._accepted_keys.update(keys)
        return Receipt(Code.ACCEPTED)

    def invoke(self, *, action, scope: Scope, generation: Callable[[], int],
               decide, apply, revalidate=lambda _: True, request=None):
        """Even exceptions/rejections never bypass the fixed virtual CPU charge."""
        def with_cpu():
            serial = self.issue(generation(), scope, action=action)
            try:
                plan = decide()
            except Exception:
                self._issued.pop(serial)
                return Receipt(Code.BAD_PAYLOAD), None
            return self.consume(serial, generation(), plan, action=action,
                                revalidate=revalidate), plan

        def finished(tick, result):
            receipt, plan = result
            self.sim.record.emit(tick, "p4_proposal", request=request, action=action,
                                 code=receipt.code.value)
            apply(receipt, plan)
        return self.sim.call_policy(self.cpu_pool, with_cpu, cost_ns=self.policy_cost_ns,
                                    request=request, on_complete=finished)


@dataclass(frozen=True, slots=True)
class CopyIntent:
    plan: api.CopyPlan
    buffers: tuple[api.AllocationHandle, ...] = ()


def transfer_batch(sim, intents, *, finish):
    """Preflight all copy intents; publish only after every real successful fence.

    The trusted caller reserves and pins source/destination backing beforehand.
    No policy-supplied endpoints or path may be substituted. If a later physical
    failure occurs, drain the accepted work without falsely erasing its traffic,
    withhold publication, and let the caller release the generation.
    """
    intents = tuple(intents)
    for item in intents:
        p = item.plan
        if (type(p) is not api.CopyPlan or type(p.bytes) is not int or p.bytes <= 0
                or type(p.priority) is not int or p.priority < 0
                or type(p.cancel_on) is not tuple
                or not authorize_copy_route(sim, route_token=p.route_token,
                                            src=p.src, dst=p.dst, mode=p.mode).allowed
                or any(h not in sim.resources.allocations for h in item.buffers)):
            finish(False, ())
            return ()
    if not intents:
        finish(True, ())
        return ()
    handles, terminal = [], {}
    submitted_all = False

    def settle():
        if not submitted_all or len(terminal) != len(handles):
            return
        ok = len(handles) == len(intents) and all(s == "completed" for s in terminal.values())
        if ok:
            for h in handles:
                sim.Publish(h)
        finish(ok, tuple(handles))

    for item in intents:
        try:
            h = sim.CopyAsync(item.plan)
        except (ValueError, MemoryError):
            # The synchronous preflight usually catches this. A submitted copy
            # is nevertheless real work and is awaited rather than rewritten.
            break
        handles.append(h)

        def ended(status, _, h=h):
            terminal[h] = status
            settle()
        sim.when_copy_terminal(h, ended)
        sim.protect_copy_buffers(h, item.buffers)
    submitted_all = True
    settle()
    return tuple(handles)
