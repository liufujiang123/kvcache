from textwrap import dedent

import pytest

from superpod_sim.policies.staticcheck import audit_repository, audit_source


def check(body, *, tier=2, module="place_topo"):
    return audit_source("def place(self, states, deadlines, routes, views):\n" +
                        "\n".join("    " + line for line in dedent(body).strip().splitlines()),
                        tier, module=module)


def test_all_registered_sources_pass():
    assert not audit_repository()


@pytest.mark.parametrize("operation", [
    "t.split(':')[0]", "t[:4]", "t.startswith('plane')", "t.partition('/')",
    "str.split(t, ':')", "str(t)", "f'{t}'", "'UB' in t", "t < 'another'",
    "list(t)", "'x' + t", "sorted([t])", "re.match('(.*):', t)", "'{}'.format(t)",
    "next(iter(t))", "sorted(routes,key=lambda r:r.route_token)", "hash(t.split(':')[0])",
])
def test_route_token_string_inspection_always_fails(operation):
    assert check(f"t=routes[0].route_token\nreturn {operation}")


@pytest.mark.parametrize("operation", [
    "stored={'item': routes[0].route_token}\nx=stored.get('item')\nreturn x[0]",
    "a=routes\nfor r in a:\n    t=r.route_token\n    if t[-1:]: return 1",
    "for i,r in enumerate(routes):\n    if r.private_path: return i",
    "for t in (r.route_token for r in routes):\n    if ':port' in t: return 1",
    "t=routes[0].route_token\nfor c in t: return c",
    "return repr(routes[0])",
    "return views.link_bandwidth.value[0].future_peak",
])
def test_provenance_and_nested_projection_checks(operation):
    assert check(operation)


def test_token_forwarding_and_identity_lookup_allowed():
    assert not check("""
        r=routes[0]
        t=r.route_token
        if t == routes[-1].route_token and t in {routes[-1].route_token}:
            return TransferEntry(states[0].state_id,t)
        return hash(t)
    """)


@pytest.mark.parametrize("source", [
    "from ..runtime import authorization as a", "from .. import simkernel as k",
    "import superpod_sim.simkernel as kernel", "from superpod_sim.policies.gateway import FabricIssuer",
    "from ..fabric import route", "import importlib as il", "exec('x=3')",
    "v=views\ngetattr(v, 'global_prefix_index')",
    "v=views\nreturn v.__dict__",
    "d=deadlines\nreturn len(d)", "return bool(routes)", "return views.link_bandwidth.value",
    "rr=states[0]\nreturn rr.nbytes",
])
def test_low_tier_cannot_import_truth_or_read_unauthorized_argument(source):
    assert check(source, tier=1)


def test_derived_class_checked_against_declared_tier_not_inherited_implementation():
    source = dedent("""
        class Traffic:
            tier="L2_traffic"
            def place(self, s, d, r, v):
                return v.link_bandwidth.value
        class Local(Traffic):
            tier="L1_state"
    """)
    assert audit_source(source, "L2_traffic")
    assert not audit_source(source.replace('return v.link_bandwidth.value', 'return v.free_pages.value'), 2)


def test_global_index_role_and_auxiliary_arg_scopes():
    assert check("return views.global_prefix_index", tier=3, module="place_topo")
    assert not check("return views.global_prefix_index", tier=3, module="reuse_joint")
    for which in ["request.output_tokens", "request.next_arrival_ns", "ready_bundles[0].location"]:
        src = f"def select_prefix(self, request, ready_bundles, routes, views): return {which}"
        assert audit_source(src, 1)
    assert not audit_source("def select_prefix(self, r,b,t,v): return b[0].prefix_tokens", 1)
    assert audit_source("def select_prefix(self, r,b,t,v): return len(b)", 0)


def test_local_helper_cannot_launder_tokens_or_invoke_undeclared_view():
    assert audit_source(dedent("""
        def discard_prefix(s):
            return s[8:]
        def place(self, states, deadlines, routes, views):
            return discard_prefix(routes[0].route_token)
    """), 2)
    assert audit_source(dedent("""
        def score(x):
            return x.global_prefix_index.value
        def place(self, states, deadlines, routes, views):
            return score(views)
    """), 1, module="reuse_joint")


def test_imported_parent_and_alias_are_checked_against_child_cap(tmp_path):
    from superpod_sim.policies.staticcheck import audit_file
    (tmp_path / "alloc_elastic.py").write_text(
        "class Rich:\n def allocate(self, demand, views): return views.state_occupancy.value\n")
    child = tmp_path / "base_static.py"
    child.write_text("from .alloc_elastic import Rich as Parent\nclass Lower(Parent):\n tier='L0_bare'\n")
    assert audit_file(child)
    child.write_text(child.read_text() + " def allocate(self,demand,views): return views.free_pages.value\n")
    assert not audit_file(child)


@pytest.mark.parametrize("source", [
    "t=routes[0].route_token\npick=lambda: t.split(':')[0]\nreturn pick()",
    "pick=lambda: t[:2]\nt=routes[0].route_token\nalias=pick\nreturn alias()",
    "pick=lambda probe=routes[0].route_token: probe[:2]\nreturn pick()",
    "return (lambda probe: probe[:2])(routes[0].route_token)",
    "return (lambda *, probe: f'{probe}')(probe=routes[0].route_token)",
    "pick=lambda p:p[:2]\nreturn list(map(pick,[routes[0].route_token]))",
    "pick=lambda p:p.startswith('UB')\nreturn list(filter(pick,[routes[0].route_token]))",
    "return list(map(str, [routes[0].route_token]))",
    "return sorted(routes,key=repr)",
    "key=lambda r:r.route_token\nalias=key\nreturn sorted(routes,key=alias)",
    "pick=lambda v:v\nalias=pick\nreturn alias(routes[0].route_token)[:2]",
    "pick=lambda: (lambda p:p[:2])\nalias=pick()\nreturn alias(routes[0].route_token)",
    "return [lambda: x[0] for x in [routes[0].route_token]]",
    "def pick():\n    x=t\n    return x[:2]\nt=routes[0].route_token\nreturn pick()",
    "def pick(name):\n    return name[:2]\nreturn pick(name=routes[0].route_token)",
    "def pick():\n    return t\nt=routes[0].route_token\nalias=pick\nreturn alias()[:2]",
    "def apply(fn, value):\n    return fn(value)\npick=lambda p:p[:2]\nreturn apply(pick,routes[0].route_token)",
])
def test_token_inspection_through_deferred_and_late_capture_is_rejected(source):
    assert check(source)


def test_callbacks_preserve_opaque_identity_forwarding_and_signed_route_ranking():
    assert not check("""
        order = sorted(routes, key=lambda x: x.conservative_bw, reverse=True)
        t = order[0].route_token
        pick = lambda: t
        def forward(*, tok=pick()):
            return TransferEntry(states[0].state_id, tok)
        return forward()
    """)


def test_declared_tier_also_limits_reads_inside_nested_callbacks():
    assert not check("rank=lambda snapshot: snapshot.free_pages.value\nreturn rank(views)", tier=1)
    assert check("rank=lambda snapshot: snapshot.link_bandwidth.value\nreturn rank(views)", tier=1)
    assert check("read=lambda: v.global_prefix_index\nv=views\nreturn read()", tier=2)
