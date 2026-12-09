"""Lint trusted-source policy plug-ins: B0-09, C3, A1/A2.

This is a build-time source check for the project's restricted Python plugins,
NOT a security sandbox. The trusted issuer/action validator remain necessary.
Policy files are registered explicitly; trusted adapters, metric readers, and
this checker are never policy modules. No dynamic imports/reflection or token
string inspection in this policy language. Run: python -m superpod_sim.policies.staticcheck
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


LEVEL = {"L0_bare": 0, "L1_state": 1, "L2_traffic": 2, "L3_full": 3}
PLUGIN_TIERS = {
    "base_static": 0, "base_dynamic": 0, "base_lru": 0, "base_scaleup": 0,
    "alloc_elastic": 1, "place_topo": 2, "reuse_joint": 3, "static_queue": 1,
}
# Pinned caps, not inferred from the type of the object in the source.
CLASS_CAPS = {"BlindPlacement": 1}
VIEW_FIELDS = (
    {"occupied_bytes", "free_pages", "inflight_bytes", "queued_count", "generation"},
    {"state_occupancy", "refcount_summary", "checkpoint_positions", "reuse_distance_histogram"},
    {"link_bandwidth", "traffic_by_plane_direction", "hbm_contention", "numa_ownership"},
    {"global_prefix_index", "pd_instance_load", "slo_slack"},
)
FIELD_TIER = {name: i for i, names in enumerate(VIEW_FIELDS) for name in names}
ARGS = {"views": "view", "routes": "*route", "deadlines": "*deadline", "states": "*state",
        "ready_bundles": "*ready", "request": "request", "demand": "demand"}
SHAPES = {
    "state": {"state_id"}, "route": {"route_token", "plane", "direction", "conservative_bw"},
    "deadline": {"state_id", "deadline_ns"}, "request": {"request_id", "input_tokens", "arrival_ns"},
    "demand": {"kind", "bytes", "align"}, "ready": {"bundle_id", "prefix_tokens"},
}
NESTED = {
    "state_occupancy": ("occupancy", {"state_kind", "occupied_bytes"}),
    "refcount_summary": ("refcount", {"refcount", "object_count"}),
    "checkpoint_positions": ("ckpt", {"token_offset", "checkpoint_count"}),
    "reuse_distance_histogram": ("dist", {"lower_requests", "upper_requests", "sample_count"}),
    "link_bandwidth": ("bw", {"link_id", "bytes_per_second"}),
    "traffic_by_plane_direction": ("traffic", {"plane_id", "direction", "inflight_bytes"}),
    "hbm_contention": ("contention", {"device_id", "read_fraction", "write_fraction"}),
    "numa_ownership": ("numa", {"resource_id", "numa_id"}),
    "global_prefix_index": ("prefix", {"prefix_id", "location_id", "ready"}),
    "pd_instance_load": ("pdload", {"instance_id", "prefill_queued_count", "decode_queued_count"}),
    "slo_slack": ("slack", {"request_id", "slack_ns"}),
}
SHAPES.update(dict(NESTED.values()))
SHAPES["window"] = {"start_ns", "end_ns"}
ANNOT = {"StateCandidate": "state", "StateDeadline": "deadline", "RouteInfo": "route",
         "RouteCandidate": "route", "ReadyBundle": "ready", "LocalReadyEntry": "ready",
         "ArrivedRequest": "request", "AllocationDemand": "demand", "RouteToken": "token",
         **{n: "view" for n in ("L0Bare", "L1State", "L2Traffic", "L3Full")}}
ENTRY = {"allocate": ["demand", "views"], "place": ["states", "deadlines", "routes", "views"],
         "select_prefix": ["request", "ready_bundles", "routes", "views"]}
ALLOWED_IMPORTS = {"__future__", "dataclasses", "enum", "typing", "collections",
                   "collections.abc", "math", "fractions", "functools", "itertools",
                   "operator", "copy", "bisect", "heapq", "statistics",
                   "frozen", "frozen.engine_api", "frozen.views", "contracts", *PLUGIN_TIERS}
BANNED_CALLS = {"getattr", "setattr", "delattr", "vars", "dir", "eval", "exec", "compile",
                "globals", "locals", "__import__", "open", "asdict", "astuple", "fields",
                "attrgetter", "methodcaller", "RouteToken", "EngineAPI"}


def _level(value):
    if type(value) is int and 0 <= value <= 3:
        return value
    if value in LEVEL:
        return LEVEL[value]
    raise ValueError(f"unknown declared policy tier: {value!r}")


def _leaf(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


@dataclass(frozen=True, order=True)
class Finding:
    line: int
    message: str


def _annotation(node):
    if isinstance(node, ast.Subscript):
        inner = _annotation(node.slice)
        return {"*" + x for x in inner}
    if isinstance(node, ast.Tuple):
        return set().union(*(_annotation(n) for n in node.elts))
    return {ANNOT[_leaf(node)]} if _leaf(node) in ANNOT else set()


def _items(tags):
    return {x[1:] for x in tags if x.startswith("*")}


class _Audit:
    def __init__(self, root, tier, name, declared, siblings=None):
        self.root, self.tier, self.name = root, tier, name
        self.declared = declared
        self.siblings = siblings or {}
        self.problems = set()
        self.alias = {}
        self.functions = {}
        self.closures = {}
        self.module_env = {}
        self.classes = {n.name: n for n in root.body if isinstance(n, ast.ClassDef)}
        for node in ast.walk(root):
            if isinstance(node, ast.FunctionDef):
                self.functions.setdefault(node.name, []).append(node)

    def error(self, node, message):
        self.problems.add(Finding(node.lineno, message))

    def check_import(self, node):
        if isinstance(node, ast.ImportFrom):
            target = node.module or ""
            short = target.removeprefix("superpod_sim.").removeprefix("policies.")
            if short not in ALLOWED_IMPORTS or not node.module or node.level > 2:
                self.error(node, "policy cannot import " + (target or "unknown relative module"))
            for alias in node.names:
                self.alias[alias.asname or alias.name] = alias.name
                if short in self.siblings:
                    for imported in self.siblings[short].body:
                        if getattr(imported, "name", None) == alias.name:
                            if isinstance(imported, ast.ClassDef):
                                self.classes[alias.asname or alias.name] = imported
                            if isinstance(imported, ast.FunctionDef):
                                self.functions.setdefault(alias.name, []).append(imported)
                if alias.name == "*" or (alias.name in BANNED_CALLS and alias.name != "RouteToken"):
                    self.error(node, "unapproved policy import: " + alias.name)
        else:
            for alias in node.names:
                self.alias[alias.asname or alias.name] = alias.name
                if alias.name not in ALLOWED_IMPORTS:
                    self.error(node, "policy cannot import " + alias.name)

    def run(self):
        for node in ast.walk(self.root):
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                self.check_import(node)
        module_flow = _Flow(self, self.tier, self.module_env, ())
        for node in self.root.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                module_flow.statement(node)
        module_flow.check_deferred()
        for node in self.root.body:
            if isinstance(node, ast.ClassDef):
                cap = min(self.tier, CLASS_CAPS.get(node.name, 3))
                if node.name in self.declared:
                    cap = min(cap, _level(self.declared[node.name]))
                for item in node.body:
                    if isinstance(item, (ast.Assign, ast.AnnAssign)):
                        targets = item.targets if isinstance(item, ast.Assign) else (item.target,)
                        if (any(_leaf(t) in {"tier", "declared_tier", "TIER"} for t in targets)
                                and isinstance(item.value, ast.Constant) and item.value.value in LEVEL):
                            cap = min(cap, _level(item.value.value))
                # Reading only leaf-class bodies misses inherited high-tier decisions.
                # Analyze inherited helpers/entrypoints with the *child's* declared tier.
                def methods(c, seen):
                    if c.name in seen:
                        return {}
                    result = {}
                    for base in c.bases:
                        if _leaf(base) in self.classes:
                            result.update(methods(self.classes[_leaf(base)], seen | {c.name}))
                    result.update({m.name: m for m in c.body if isinstance(m, ast.FunctionDef)})
                    return result
                for item in methods(node, set()).values():
                    self.function(item, cap)
            elif isinstance(node, ast.FunctionDef):
                self.function(node, self.tier)
        return tuple(sorted(self.problems))

    def function(self, fn, tier, passed=(), chain=(), *, keywords=None,
                 captured=None, defaults=None):
        if id(fn) in chain:
            self.error(fn, "recursive processing of policy projections is unsupported")
            return set()
        args = fn.args
        positional = args.posonlyargs + args.args
        params = positional + args.kwonlyargs
        names = [a.arg for a in positional if a.arg not in {"self", "cls"}]
        env = {k: set(v) for k, v in (self.module_env if captured is None else captured).items()}
        for arg in params:
            env[arg.arg] = _annotation(arg.annotation) | ({ARGS[arg.arg]} if arg.arg in ARGS else set())
        for n, roles in (defaults or {}).items():
            env[n].update(roles)
        for n, role in zip(names, ENTRY.get(getattr(fn, "name", ""), [])):
            env[n].add(ARGS[role])
        for n, roles in zip(names, passed):
            env[n].update(roles)
        if args.vararg:
            env[args.vararg.arg] = {"*" + t for tags in passed[len(names):] for t in tags}
        elif any(passed[len(names):]):
            self.error(fn, "cannot bind projected values to an unknown parameter")
        declared_keywords = {a.arg for a in args.args + args.kwonlyargs}
        extras = set()
        for name, tags in (keywords or {}).items():
            if name in declared_keywords:
                env[name].update(tags)
            else:
                extras.update(tags)
        if args.kwarg:
            env[args.kwarg.arg] = {"*" + t for t in extras}
        elif extras:
            self.error(fn, "cannot bind projected values to an unknown keyword parameter")
        flow = _Flow(self, tier, env, (*chain, id(fn)))
        if isinstance(fn, ast.Lambda):
            flow.ret.update(flow.expr(fn.body))
        else:
            for stmt in fn.body:
                flow.statement(stmt)
        flow.check_deferred()
        return flow.ret


class _Flow:
    def __init__(self, audit, tier, env, chain):
        self.audit, self.tier, self.env, self.chain = audit, tier, env, chain
        self.ret = set()
        self.deferred = []

    def capture(self, fn):
        args = fn.args
        positional = args.posonlyargs + args.args
        defaults = {a.arg: self.expr(d)
                    for a, d in zip(positional[len(positional) - len(args.defaults):], args.defaults)}
        defaults.update({a.arg: self.expr(d)
                         for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
        # Keep just this lexical environment, by reference: closure free names
        # bind at use time even if an alias was established after definition.
        tag = f"callable:{len(self.audit.closures)}"
        self.audit.closures[tag] = (fn, self.env, defaults, self.tier)
        self.deferred.append(tag)
        return {tag}

    def call(self, tags, params=(), keywords=None):
        result = set()
        for tag in sorted(tags & self.audit.closures.keys()):
            fn, captured, defaults, declared = self.audit.closures[tag]
            result.update(self.audit.function(
                fn, min(declared, self.tier), params, self.chain,
                keywords=keywords, captured=captured, defaults=defaults,
            ))
        return result

    def callback(self, node, tags, supplied):
        """Audit higher-order uses with the element's provenance, not its type name."""
        name = _leaf(node)
        local = tags & self.audit.closures.keys()
        if local:
            return self.call(local, supplied)
        if isinstance(node, ast.Name) and name in self.audit.functions:
            return set().union(*(self.audit.function(fn, self.tier, supplied, self.chain)
                                 for fn in self.audit.functions[name]))
        if any(t.lstrip("*") in {"token", "route"} for group in supplied for t in group):
            self.fail(node, "cannot pass a route or token to an unresolved callback")
        return set()

    def check_deferred(self):
        # Check bodies even when they are not invoked on the visible branches,
        # including late-bound captured tokens and defaults.
        for tag in self.deferred:
            self.call({tag})

    def fail(self, node, text):
        self.audit.error(node, text)

    def bind(self, node, tags):
        if isinstance(node, ast.Name):
            self.env.setdefault(node.id, set()).update(tags)
        elif isinstance(node, (ast.Tuple, ast.List)):
            if "token" in tags:
                self.fail(node, "cannot unpack an opaque route token")
            for child in node.elts:
                self.bind(child, _items(tags))
        elif isinstance(node, (ast.Attribute, ast.Subscript)):
            # No retaining references to engine projections across invocations.
            self.expr(node)
            if tags.intersection({"view", "route", "*route", "request", "*ready", "token"}):
                self.fail(node, "cannot store opaque/projected state on mutable objects")

    def gate(self, node, tags):
        for t in tags:
            base = t.lstrip("*")
            if base in {"route", "token", "deadline"} and self.tier < 2:
                self.fail(node, f"{base} is an L2+ argument")
            if base == "ready" and self.tier < 1:
                self.fail(node, "local ready entries require L1; global entries require L3")

    def statement(self, n):
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            tags = self.expr(n.value)
            for target in (n.targets if isinstance(n, ast.Assign) else (n.target,)):
                self.bind(target, tags)
            return
        if isinstance(n, (ast.For, ast.AsyncFor)):
            tags = self.expr(n.iter)
            if "token" in tags:
                self.fail(n, "cannot iterate a route token")
            self.bind(n.target, _items(tags))
            for child in n.body + n.orelse:
                self.statement(child)
            return
        if isinstance(n, ast.Return):
            self.ret.update(self.expr(n.value))
            return
        if isinstance(n, ast.expr):
            self.expr(n)
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in n.decorator_list:
                self.expr(decorator)
            self.env.setdefault(n.name, set()).update(self.capture(n))
            return
        if isinstance(n, (ast.Nonlocal, ast.Global)):
            self.fail(n, "mutating nonlocal/module bindings is not supported in policies")
            return
        if isinstance(n, ast.ClassDef):
            self.fail(n, "nested policy classes are unsupported")
            return
        for child in ast.iter_child_nodes(n):
            self.statement(child)

    def expr(self, n):
        if n is None:
            return set()
        if isinstance(n, ast.Lambda):
            return self.capture(n)
        if isinstance(n, ast.Name):
            tags = self.env.get(n.id, set())
            self.gate(n, tags)
            if self.audit.alias.get(n.id, n.id) in BANNED_CALLS - {"RouteToken"}:
                self.fail(n, "reflection/dynamic access is not allowed: " + n.id)
            return tags
        if isinstance(n, ast.Attribute):
            src = self.expr(n.value)
            if "token" in src:
                self.fail(n, "cannot inspect route token attributes")
            if n.attr.startswith("__") or n.attr in BANNED_CALLS - {"RouteToken"}:
                self.fail(n, "reflection/dynamic access is not allowed: " + n.attr)
            if "view" in src:
                level = FIELD_TIER.get(n.attr)
                if level is None or self.tier < level:
                    self.fail(n, f"{n.attr} is not authorized at L{self.tier}")
                if n.attr == "global_prefix_index" and self.audit.name != "reuse_joint":
                    self.fail(n, "global prefix index is for the reuse policy only")
                if level is not None and n.attr != "generation":
                    return {"obs:" + n.attr}
            observed = {t[4:] for t in src if t.startswith("obs:")}
            if observed:
                if n.attr not in {"value", "window", "generation"}:
                    self.fail(n, "invalid observed sample field: " + n.attr)
                if n.attr == "window":
                    return {"window"}
                if n.attr == "value":
                    return {"*" + NESTED[t][0] for t in observed if t in NESTED}
            for tag in src & SHAPES.keys():
                if n.attr not in SHAPES[tag]:
                    self.fail(n, f"{tag}.{n.attr} is outside the authorized projection")
            if n.attr == "route_token":
                self.gate(n, {"token"})
                return {"token"}
            # Nested fields cannot be used to smuggle upper-tier data through
            # an alias or an unannotated external helper's result.
            if n.attr in FIELD_TIER and n.attr not in {"generation"} and self.tier < FIELD_TIER[n.attr]:
                self.fail(n, f"{n.attr} requires L{FIELD_TIER[n.attr]}")
            return set()
        if isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
            outer = self.env
            self.env = {key: set(tags) for key, tags in outer.items()}
            for gen in n.generators:
                tags = self.expr(gen.iter)
                if "token" in tags:
                    self.fail(n, "cannot iterate route token characters")
                self.bind(gen.target, _items(tags))
                for cond in gen.ifs:
                    self.expr(cond)
            if isinstance(n, ast.DictComp):
                self.expr(n.key)
                tags = self.expr(n.value)
            else:
                tags = self.expr(n.elt)
            self.env = outer
            return {"*" + x for x in tags}
        if isinstance(n, ast.Subscript):
            src, idx = self.expr(n.value), self.expr(n.slice)
            if "token" in src:
                self.fail(n, "cannot extract path information by indexing a route token")
            if src & {"view", *SHAPES}:
                self.fail(n, "cannot index an observation record dynamically")
            return _items(src)
        if isinstance(n, ast.Call):
            name = self.audit.alias.get(_leaf(n.func), _leaf(n.func))
            callable_tags = self.expr(n.func)
            positional = [self.expr(x) for x in n.args]
            kw = {k.arg: self.expr(k.value) for k in n.keywords}
            args = positional + list(kw.values())
            alltags = set().union(*args)
            if callable_tags & self.audit.closures.keys():
                if None in kw and kw[None]:
                    self.fail(n, "cannot bind projected values through dynamic keyword expansion")
                if any(isinstance(arg, ast.Starred) and tags for arg, tags in zip(n.args, positional)):
                    self.fail(n, "cannot bind projected values through dynamic argument expansion")
                return self.call(callable_tags, positional, kw)
            if isinstance(n.func, ast.Attribute):
                subject = self.expr(n.func.value)
                if name in {"get", "pop", "setdefault"}:
                    return _items(subject) | (args[1] if len(args) > 1 else set())
                if name in {"values", "copy"}:
                    return subject
                if name == "items":
                    return {"*" + x for x in subject}
                if name in {"keys", "index", "count"} and "token" in subject:
                    self.fail(n, "cannot extract a string index from a route token")
            if positional and name in {"sorted", "min", "max"} and "key" in kw:
                key = next(k.value for k in n.keywords if k.arg == "key")
                score = self.callback(key, kw["key"], [_items(positional[0])])
                if any(x.lstrip("*") == "token" for x in score):
                    self.fail(n, "cannot use opaque token text as an ordering key")
            if len(positional) >= 2 and name in {"map", "filter"}:
                mapped = self.callback(n.args[0], positional[0],
                                       [_items(tags) for tags in positional[1:]])
                if name == "filter":
                    return positional[1]
                return {"*" + t for t in mapped}
            if name in {"enumerate", "zip"} and args:
                return {"**" + t for arr in args for t in _items(arr)}
            if alltags and name in {"str", "bytes", "repr", "format", "ascii"}:
                self.fail(n, "cannot stringify a projection or opaque token")
            if name in BANNED_CALLS:
                self.fail(n, "unapproved dynamic access or construction: " + name)
            if name in {"tuple", "list", "set", "frozenset", "iter", "sorted", "reversed"} and args:
                if "token" in args[0] or (name == "sorted" and "*token" in args[0]):
                    self.fail(n, "opaque route tokens cannot be enumerated or lexically sorted")
                return args[0]
            if name == "next" and args:
                return _items(args[0])
            if name in {"min", "max"} and any(x.lstrip("*") == "token" for x in alltags):
                self.fail(n, "route tokens cannot be ranked as strings")
            if name in {"min", "max"} and args:
                return _items(args[0]) | args[0]
            if alltags and name in self.audit.functions and name not in {"place", "allocate", "select_prefix"}:
                return set().union(*(self.audit.function(fn, self.tier, positional, self.chain,
                                                          keywords=kw)
                                     for fn in self.audit.functions[name]))
            if any(x.lstrip("*") == "token" for x in alltags):
                # Hashing for identity and forwarding the issued token are OK.
                # Untyped helpers may not accept token values.
                if name not in {"TransferEntry", "hash"}:
                    self.fail(n, "opaque route token passed to unapproved operation: " + name)
                if name == "TransferEntry" and args and "token" in args[0]:
                    self.fail(n, "cannot use a route token as a state identifier")
            return set()
        if isinstance(n, (ast.List, ast.Set, ast.Tuple, ast.Dict)):
            for key in n.keys if isinstance(n, ast.Dict) else ():
                self.expr(key)
            vals = n.values if isinstance(n, ast.Dict) else n.elts
            return {"*" + x for e in vals for x in self.expr(e)}
        if isinstance(n, ast.IfExp):
            self.expr(n.test)
            return self.expr(n.body) | self.expr(n.orelse)
        if isinstance(n, ast.NamedExpr):
            val = self.expr(n.value)
            self.bind(n.target, val)
            return val
        if isinstance(n, ast.Compare):
            lhs = self.expr(n.left)
            for op, rhs_node in zip(n.ops, n.comparators):
                rhs = self.expr(rhs_node)
                if "token" in lhs | rhs and not (isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)) or
                                                  (isinstance(op, (ast.In, ast.NotIn)) and "token" not in rhs)):
                    self.fail(n, "only equality or container identity membership on opaque tokens")
                lhs = rhs
            return set()
        tags = set().union(*(self.expr(c) for c in ast.iter_child_nodes(n)))
        if (("token" in tags and isinstance(n, (ast.BinOp, ast.UnaryOp))) or
                (tags and isinstance(n, ast.FormattedValue))):
            self.fail(n, "cannot transform/format opaque route token")
        return tags if isinstance(n, (ast.BoolOp, ast.Starred, ast.Await, ast.Yield, ast.YieldFrom)) else set()


def audit_source(source: str, tier, *, module: str = "<policy>", class_tiers=None):
    """Return findings (empty = pass). The caller supplies the registered cap."""
    return _Audit(ast.parse(source), _level(tier), module, class_tiers or {}).run()


def audit_file(path, tier=None, *, class_tiers=None):
    path = Path(path)
    cap = PLUGIN_TIERS[path.stem] if tier is None else tier
    siblings = {name: ast.parse(p.read_text(encoding="utf-8")) for name in PLUGIN_TIERS
                if (p := path.parent / (name + ".py")).is_file() and p != path}
    return _Audit(ast.parse(path.read_text(encoding="utf-8")), _level(cap), path.stem,
                  class_tiers or {}, siblings=siblings).run()


def audit_repository(directory=None):
    """Check every registered plugin (absence is an error, not skipped)."""
    root = Path(directory) if directory else Path(__file__).parent
    return tuple((name, finding) for name in sorted(PLUGIN_TIERS)
                 for finding in audit_file(root / (name + ".py")))


if __name__ == "__main__":
    diagnostics = audit_repository()
    for filename, finding in diagnostics:
        print(f"{filename}.py:{finding.line}: {finding.message}")
    raise SystemExit(bool(diagnostics))
