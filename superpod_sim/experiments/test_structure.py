from superpod_sim.experiments.structure import structural_evidence


def test_1024_profiles_are_distinct_and_structure_only():
    a, b = structural_evidence()["rows"]
    assert a["status"] == b["status"] == "structure_only"
    assert a["rank_count"] == b["rank_count"] == 1024
    assert a["external_directional_ports"] == 4096
    assert b["external_directional_ports"] == b["equivalent_external_directional_ports"] == 32
    assert a["profile_sha256"] != b["profile_sha256"]
    assert sum(x["executed_inference_requests"] for x in (a, b)) == 0
    assert all(x["performance_or_deployment_claim"] is None for x in (a, b))
