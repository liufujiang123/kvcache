"""Validated topology templates and lazy per-engine route registration."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from ipaddress import ip_address
import json
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping
from weakref import WeakKeyDictionary
from zlib import crc32

from ..fabric.bandwidth import Profile, load_profile
from ..frozen.engine_api import CopyMode
from .asserts import TopologyError, require, validate
from .ports import Port, equivalent_ports, modelarts_link, modelarts_ports

if TYPE_CHECKING:
    from ..simkernel.kernel import SimKernel
    from ..simkernel.transfers import Leg, Route


_FLAGS = {
    CopyMode.LOCAL: "local_copy_enabled",
    CopyMode.REGISTERED_ASYNC: "registered_async_copy_enabled",
    CopyMode.DEVICE_INITIATED: "device_initiated_copy_enabled",
    CopyMode.MAPPED_REMOTE: "mapped_remote_load_store_enabled",
    CopyMode.STAGED: "staged_copy_enabled",
}


@dataclass(frozen=True, slots=True)
class Endpoint:
    name: str
    kind: str
    pod: int
    rack: int
    node: int
    numa: str
    rank: int | None


@dataclass(frozen=True, slots=True)
class RankAddress:
    device_id: int
    local_id: int
    net_layer: int
    instance: str
    net_type: str
    plane: str
    address_type: str
    address: str
    ports: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Resource:
    name: str
    rate_Bps: int
    kind: str
    direction: str
    plane: str | None = None


def _uint(value: object) -> int:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return int(value)
    raise TopologyError(f"expected a nonnegative integer, got {value!r}")


def parse_root_info(data: str | dict) -> tuple[RankAddress, ...]:
    """Parse the CANN 950 root_info rank_list (logical net_layer, not HW leaf/spine)."""
    try:
        doc = json.loads(data) if isinstance(data, str) else data
        ranks = doc["rank_list"]
        require(isinstance(ranks, list) and len(ranks) == _uint(doc["rank_count"]),
                "rank_count does not match rank_list")
        seen_devices = set()
        records = []
        for rank in ranks:
            device, local = _uint(rank["device_id"]), _uint(rank["local_id"])
            require(device not in seen_devices, "duplicate device_id in one export")
            seen_devices.add(device)
            seen_planes = set()
            for layer in rank["level_list"]:
                level = _uint(layer["net_layer"])
                require(level in (0, 1, 2), "unknown CANN net_layer")
                for addr in layer["rank_addr_list"]:
                    category, address = addr["addr_type"], addr["addr"]
                    plane = str(addr["plane_id"])
                    if level in (0, 1):
                        require(category == "EID" and bool(re.fullmatch(r"[0-9a-fA-F]{32}", address)),
                                "invalid 128-bit EID for a UB layer")
                    else:
                        require(category.upper() in ("IP", "IPV4", "IPV6"), "scale-out addressing is IP")
                        parsed = ip_address(address)
                        require(category.upper() in ("IP", f"IPV{parsed.version}"), "wrong IP address family")
                    if level == 1:
                        require(plane not in seen_planes, "duplicate layer-1 plane on one rank")
                        seen_planes.add(plane)
                    ports = addr["ports"]
                    require(isinstance(ports, list) and bool(ports)
                            and all(isinstance(x, str) and bool(x) for x in ports)
                            and len(set(ports)) == len(ports), "invalid root_info port list")
                    records.append(RankAddress(device, local, level, str(layer["net_instance_id"]),
                                               str(layer["net_type"]), plane, category, address, tuple(ports)))
        return tuple(records)
    except (TypeError, KeyError, ValueError, AttributeError) as exc:
        if isinstance(exc, TopologyError):
            raise
        raise TopologyError(f"invalid root_info: {exc}") from exc


class Topology:
    """O(endpoints + external ports) passive template, with no all-pairs path creation."""

    def __init__(self, profile: Profile, endpoints: dict[str, Endpoint],
                 membership: dict[str, frozenset[str]], ports: tuple[Port, ...],
                 rank_addresses: Mapping[str, tuple[RankAddress, ...]]):
        self.profile = profile
        self.endpoints = MappingProxyType(endpoints)
        self.membership = MappingProxyType(membership)
        self.ports = MappingProxyType({p.name: p for p in ports})
        self.rank_addresses = MappingProxyType(dict(rank_addresses))
        self.equivalence = profile.val("topology_equivalence", "synthetic lab-4 graph")
        require(len(self.ports) == len(ports), "duplicate external directed port")
        self._installed = WeakKeyDictionary()
        self._routes = WeakKeyDictionary()
        cuts = defaultdict(list)
        for port in ports:
            if port.source_rack is not None:
                cuts[(port.source_rack, port.plane, "out")].append(port)
            if port.destination_rack is not None:
                cuts[(port.destination_rack, port.plane, "in")].append(port)
        self._cuts = dict(cuts)
        validate(self)

    @property
    def capabilities(self) -> Mapping[CopyMode, bool]:
        """Whether a path class can be modeled, not a device registration grant."""
        return MappingProxyType({k: self.profile.val(v) for k, v in _FLAGS.items()})

    def cut_rate(self, rack: int, plane: str, *, direction: str = "out", spec: bool = False) -> int:
        require(direction in ("out", "in"), "a cut must be one-way")
        ports = self._cuts.get((rack, plane, direction), ())
        require(bool(ports), "no external cut for this rack and plane")
        if spec:
            require(all(p.spec_Bps is not None for p in ports), "physical spec for this cut is unknown")
            return sum(p.spec_Bps for p in ports)
        return sum(self._port_resource(port).rate_Bps for port in ports)

    def internal_port_pair(self, endpoint: str, plane: str) -> tuple[Port, Port]:
        """Directed two-way equivalent graph for a local endpoint-to-switch wire."""
        e = self.endpoints[endpoint]
        require(endpoint in self.membership.get(plane, ()), f"{endpoint} not on {plane}")
        family = "nvlink" if e.kind == "gpu" else "ub"
        stem = f"{family}:{plane}:{endpoint}"
        switch = f"pod{e.pod}.rack{e.rack}.{plane}.equivalent"
        return (
            Port(stem + ":in", endpoint, switch, stem + ":out", family, plane, e.rack, e.rack, None, True),
            Port(stem + ":out", switch, endpoint, stem + ":in", family, plane, e.rack, e.rack, None, True),
        )

    def _port_resource(self, port: Port) -> Resource:
        rate = "roce_uplink_rate" if port.network == "roce-cut" else "ub_uplink_payload_rate"
        return Resource(port.name, self.profile.rate(rate), port.network,
                        "out" if port.source_rack is not None else "in", port.plane)

    def _port_pair(self, a: Endpoint, b: Endpoint, plane: str) -> tuple[Port, Port]:
        if a.pod != b.pod:
            keys = (f"roce-cut:pod{a.pod}:up", f"roce-cut:pod{b.pod}:down")
        elif self.profile.name == "atlas950-1024-modelarts":
            # Select one consistent path from available equal-cost choices;
            # CANN firmware's routing and striping are not modeled.
            digest = _digest(a, b)
            p = int(plane.removeprefix("ub"))
            keys = tuple(modelarts_link(e.rack, p, digest % 4, (digest >> 2) % 2, (digest >> 3) % 2)
                         + ":" + direction for e, direction in ((a, "up"), (b, "down")))
        else:
            keys = (f"ub-cut:rack{a.rack}:up", f"ub-cut:rack{b.rack}:down")
        return self.ports[keys[0]], self.ports[keys[1]]

    def _memory_resource(self, e: Endpoint, flow: str) -> Resource:
        family = "ddr" if e.kind == "numa" else "hbm"
        return Resource(f"{family}:{e.name}:{flow}", self.profile.rate(f"{family}_{flow}_rate"),
                        family, flow)

    def _install_bandwidth(self, kernel: SimKernel, resource: Resource) -> None:
        installed = self._installed.setdefault(kernel, set())
        if resource.name not in installed:
            kernel.add_bandwidth(resource.name, resource.rate_Bps, kind=resource.kind,
                                 direction=resource.direction, plane=resource.plane)
            installed.add(resource.name)

    def _install_slot(self, kernel: SimKernel, name: str, size: int, depth: int | None = None) -> None:
        installed = self._installed.setdefault(kernel, set())
        if name not in installed:
            kernel.add_slots(name, size, queue_depth=depth)
            installed.add(name)

    def _install_memory(self, kernel: SimKernel, e: Endpoint) -> None:
        installed = self._installed.setdefault(kernel, set())
        v = self.profile.val
        if e.name in installed:
            return
        if e.kind == "numa":
            staging = v("ddr_pinned_staging_capacity_per_numa") if self.capabilities[CopyMode.STAGED] else 0
            # A distinct pinned subset is deducted from ordinary allocatable DDR.
            kernel.add_memory(e.name, v("ddr_capacity_per_numa"), reserved_bytes=staging)
            if staging:
                kernel.add_memory(f"staging:{e.name}", staging)
        else:
            kernel.add_memory(e.name, v("hbm_capacity_per_npu"), reserved_bytes=v("hbm_reserved_per_npu"))
        installed.add(e.name)

    def install_compute(self, kernel: SimKernel, endpoint: str) -> Mapping[str, str]:
        """Install local memory controllers and finite workers or accelerator streams."""
        e = self.endpoints[endpoint]
        v = self.profile.val
        self._install_memory(kernel, e)
        for mode in ("read", "write", "shared"):
            self._install_bandwidth(kernel, self._memory_resource(e, mode))
        if e.kind == "numa":
            names = {kind: (f"cpu:{e.name}:{kind}", v(param)) for kind, param in {
                "scheduler": "cpu_scheduler_workers_per_numa", "submit": "cpu_submit_workers_per_numa",
                "completion": "cpu_completion_workers_per_numa",
            }.items()}
            # Static slices avoid advertising the same core to both generic and dedicated workers.
            residual = v("cpu_cores_per_numa") - sum(count for _, count in names.values())
            if residual:
                names["general"] = (f"cpu:{e.name}:general", residual)
        else:
            names = {"stream": (f"{e.name}:stream", v("npu_stream_slots"))}
            if e.kind == "npu":
                names["aicpu"] = (f"{e.name}:aicpu", v("aicpu_slots_per_npu"))
        for name, count in names.values():
            self._install_slot(kernel, name, count)
        return MappingProxyType({role: name for role, (name, _) in names.items()})

    def compute_duration_ns(self, endpoint: str, *, cube_flops: int = 0, vector_flops: int = 0,
                            overlap: bool = False) -> int:
        """Translate logical work into virtual compute time, not fake physical byte demand."""
        require(self.endpoints[endpoint].kind != "numa", "compute proxy is for accelerators")
        values = []
        for kind, work in (("cube", cube_flops), ("vector", vector_flops)):
            require(type(work) is int and work >= 0, "work must be nonnegative integer FLOPs")
            rate = self.profile.parameters[f"{kind}_service_rate"].service(
                "FLOP/s", calibrated=self.profile.calibrated)
            values.append((work * 10**9 + rate - 1) // rate)
        return max(values) if overlap else sum(values)

    def _plane(self, a: Endpoint, b: Endpoint, plane: str | None) -> str:
        if a.pod != b.pod:
            require(self.profile.val("cross_superpod_roce_enabled") and plane in (None, "roce0"),
                    "cross-superpod requires a modeled RoCE path")
            return "roce0"
        options = tuple(p for p, members in self.membership.items() if a.name in members and b.name in members)
        require(bool(options), "no common simulated plane")
        if plane is None:
            return options[_digest(a, b) % len(options)]
        require(plane in options, f"plane {plane!r} unavailable to both endpoints")
        return plane

    def _fabric(self, a: Endpoint, b: Endpoint, plane: str) -> tuple[list[Resource], int]:
        p = self.profile
        local = "ub0" if plane == "roce0" else plane
        source_port, _ = self.internal_port_pair(a.name, local)
        _, target_port = self.internal_port_pair(b.name, local)
        family = source_port.network
        demand = [
            Resource(f"{family}-endpoint:{a.name}:out", p.rate("ub_endpoint_injection_rate"), family, "out"),
            Resource(source_port.name, p.rate("ub_port_payload_rate"), family, "out", local),
            Resource(target_port.name, min(p.rate("ub_port_payload_rate"), p.rate("ub_switch_egress_rate")),
                     family, "in", local),
            Resource(f"{family}-endpoint:{b.name}:in", p.rate("ub_endpoint_ejection_rate"), family, "in"),
        ]
        startup = 2 * p.latency("ub_port_latency")
        if (a.pod, a.rack) != (b.pod, b.rack):
            demand[2:2] = [self._port_resource(port) for port in self._port_pair(a, b, plane)]
            startup += 2 * p.latency("roce_uplink_latency" if plane == "roce0" else "ub_uplink_latency")
        return demand, startup

    def _leg(self, kernel: SimKernel, a: Endpoint, b: Endpoint, plane: str | None) -> Leg:
        from ..simkernel.transfers import Leg

        p = self.profile
        self._install_memory(kernel, a)
        self._install_memory(kernel, b)
        items = [self._memory_resource(a, "read"), self._memory_resource(a, "shared")]
        slots = []
        for ep, direction in ((a, "send"), (b, "receive")):
            if ep.kind != "numa":
                name = f"dma:{ep.name}:{direction}"
                self._install_slot(kernel, name, p.val(f"dma_{direction}_slots"), p.val("dma_queue_depth"))
                slots.append((name, 1))
        startup = p.latency("dma_setup_latency") if slots else 0
        if plane is not None:
            fabric, latency = self._fabric(a, b, plane)
            items.extend(fabric)
            startup += latency
        elif (a.kind == "numa") != (b.kind == "numa"):
            device = b if a.kind == "numa" else a
            direction = "h2d" if a.kind == "numa" else "d2h"
            family = "pcie" if device.kind == "gpu" else "host-io"
            items.append(Resource(f"{family}:{device.name}:{direction}",
                                  p.rate("host_device_path_rate"), family, direction))
            startup += p.latency("host_device_path_latency")
        if plane is None and a.numa != b.numa:
            items.append(Resource(f"numa-bridge:{a.numa}:{b.numa}", p.rate("numa_bridge_rate"),
                                  "numa-bridge", f"{a.numa}->{b.numa}"))
            startup += p.latency("numa_bridge_latency")
        items.extend((self._memory_resource(b, "write"), self._memory_resource(b, "shared")))
        for item in items:
            self._install_bandwidth(kernel, item)
        return Leg(demand=tuple(Counter(item.name for item in items).items()),
                   slots=tuple(slots), startup_ns=startup)

    def install_route(self, kernel: SimKernel, src: str, dst: str, mode: CopyMode, *,
                      plane: str | None = None, registered: bool = False, mapped: bool = False,
                      staging_numa: str | None = None) -> Route:
        """Register a validated scenario route. Explicit authorization is not inferred from hardware."""
        from ..simkernel.transfers import Route

        require(self.capabilities.get(mode, False), f"{mode!s} unavailable in {self.profile.name}")
        require(src in self.endpoints and dst in self.endpoints, "unknown copy endpoint")
        a, b = self.endpoints[src], self.endpoints[dst]
        p = self.profile
        choice = None
        staging_pool = None
        if mode in (CopyMode.LOCAL, CopyMode.STAGED):
            require(plane is None, "host-local routes do not use a UB plane")
        if mode is CopyMode.STAGED:
            require(a.kind != "numa" and b.kind != "numa" and a.node == b.node,
                    "explicit staged copies require two devices on one host")
            staging = staging_numa or a.numa
            h = self.endpoints.get(staging)
            require(bool(h and h.kind == "numa" and h.node == a.node), "staging buffer must be local to both devices")
            require(p.val("ddr_pinned_staging_capacity_per_numa") > 0, "route needs pinned DDR")
            staging_pool = f"staging:{staging}"
            steps = ((a, h), (h, b))
        else:
            require(staging_numa is None, "staging_numa is only valid for staged copies")
            if mode is CopyMode.LOCAL:
                require(a.name == b.name or (a.node == b.node and "numa" in (a.kind, b.kind)),
                        "local permission cannot access a remote device or host")
            else:
                require(registered is True, "explicit endpoint registration required for remote access")
                require(a.name != b.name, "remote mode is not a local permission")
                # The default scenarios intentionally provide no arbitrary remote host addresses.
                require("numa" not in (a.kind, b.kind), "no configured backend mapping for remote DDR")
                if mode is CopyMode.MAPPED_REMOTE:
                    require(mapped is True, "explicit mapping permission required")
                if a.pod != b.pod:
                    require(mode is CopyMode.REGISTERED_ASYNC, "RoCE scenario supports only registered copies")
                choice = self._plane(a, b, plane)
            steps = ((a, b),)
        key = f"{self.profile.name}:{mode.value}:{src}:{dst}:{choice or staging_pool or '-'}"
        cache = self._routes.setdefault(kernel, {})
        if key not in cache:
            legs = tuple(self._leg(kernel, left, right, choice) for left, right in steps)
            charge = {}
            if mode not in (CopyMode.DEVICE_INITIATED, CopyMode.MAPPED_REMOTE):
                for ep, phase, worker, param in (
                    (a, "submit", "submit", "cpu_launch_ns"), (b, "complete", "completion", "cpu_completion_ns")
                ):
                    cost = p.latency(param)
                    if cost:
                        workers = self.install_compute(kernel, ep.numa)
                        charge.update({phase + "_pool": workers[worker], phase + "_ns": cost})
            route = Route(token=key, src=src, dst=dst, mode=mode,
                          legs=legs, staging_pool=staging_pool, **charge)
            kernel.register_route(route)
            cache[key] = route
        return cache[key]


def _digest(a: Endpoint, b: Endpoint) -> int:
    return crc32(":".join(sorted((a.name, b.name))).encode())


def build_topology(name: str | Profile = "lab-4", *, mode: str | None = None,
                   numa_bindings: Mapping[str, str] | None = None,
                   root_infos: Mapping[str, str | dict] | None = None,
                   root_plane_map: Mapping[tuple[int, str, str], str] | None = None) -> Topology:
    """Load and validate a profile. Live rank addresses never imply physical PCB wiring."""
    require(isinstance(name, str) or mode is None, "mode already defined by supplied Profile")
    p = load_profile(name, mode=mode) if isinstance(name, str) else name
    v = p.val
    n, domains = v("npu_count"), v("cpu_numa_domain_count")
    ppn, dpn = v("accelerators_per_node", n), v("numa_domains_per_node", domains)
    racks, pods = v("rack_count_per_superpod", 1), v("superpod_count", 1)
    family = v("accelerator_kind", "npu")
    require(all(type(x) is int and x > 0 for x in (n, domains, ppn, dpn, racks, pods)), "invalid counts")
    require(family in ("npu", "gpu"), "invalid device family")
    require(n % ppn == 0 and (n // ppn) % (racks * pods) == 0 and domains == n // ppn * dpn,
            "nondivisible node, NUMA, cabinet and pod counts")
    if p.name == "atlas950-1024-modelarts":
        require((n, racks, pods, v("ub_plane_count")) == (1024, 16, 1, 8), "wrong ModelArts size")
    if p.name == "atlas950-1024-product":
        require((n, racks, pods, v("ub_plane_count")) == (1024, 16, 1, 1), "wrong product size")
    if p.name == "multi-superpod":
        require((n, racks, pods, v("ub_plane_count")) == (128, 1, 2, 1), "wrong multi-pod template")
    for cap, reserve in (("hbm_capacity_per_npu", "hbm_reserved_per_npu"),
                         ("ddr_capacity_per_numa", "ddr_pinned_staging_capacity_per_numa")):
        require(type(v(cap)) is int and type(v(reserve)) is int and 0 <= v(reserve) < v(cap),
                f"invalid capacity/partition {cap}")
    require(v("cpu_scheduler_workers_per_numa") + v("cpu_submit_workers_per_numa")
            + v("cpu_completion_workers_per_numa") <= v("cpu_cores_per_numa"), "CPU worker pools overcommit host cores")
    hosts_per_rack = n // ppn // (racks * pods)

    def location(node: int) -> tuple[int, int, int]:
        cabinet = node // hosts_per_rack
        return cabinet // racks, cabinet % racks, node

    devices = [f"{family}{i}" for i in range(n)]
    bindings = v("npu_numa_binding", {d: f"numa{i//ppn*dpn + (i%ppn)*dpn//ppn}" for i, d in enumerate(devices)})
    if numa_bindings is not None:
        bindings = dict(numa_bindings)
    require(set(bindings) == set(devices), "NUMA bindings must describe every accelerator")
    endpoints = {f"numa{i}": Endpoint(f"numa{i}", "numa", *location(i//dpn), f"numa{i}", None)
                 for i in range(domains)}
    endpoints.update({d: Endpoint(d, family, *location(i//ppn), bindings[d], i)
                      for i, d in enumerate(devices)})
    prefix = "nv" if family == "gpu" else "ub"
    default_planes = {f"{prefix}{i}": devices for i in range(v("ub_plane_count"))}
    membership = {key: frozenset(value) for key, value in v("ub_plane_membership", default_planes).items()}
    imported = {}
    physical_devices = set()
    for dev, export in (root_infos or {}).items():
        require(dev in bindings and family == "npu", "root_info endpoint is not an Ascend device")
        addresses = parse_root_info(export)
        require(len({a.device_id for a in addresses}) == 1, "one device per root_info endpoint overlay")
        physical = (endpoints[dev].node, addresses[0].device_id)
        require(physical not in physical_devices, "one physical device bound to multiple simulator ranks")
        physical_devices.add(physical)
        imported[dev] = addresses
    if root_plane_map is not None:
        require(set(imported) == set(devices), "explicit live plane binding needs a complete rank export")
        require(set(root_plane_map.values()) <= set(membership), "mapped plane has no simulated plane")
        bound = {plane: set() for plane in membership}
        for dev, addresses in imported.items():
            for a in addresses:
                plane = root_plane_map.get((a.net_layer, a.instance, a.plane))
                if plane is not None:
                    bound[plane].add(dev)
        membership = {k: frozenset(v) for k, v in bound.items()}
    external = modelarts_ports() if p.name == "atlas950-1024-modelarts" else equivalent_ports(p.name, racks, pods)
    return Topology(p, endpoints, membership, external, imported)
