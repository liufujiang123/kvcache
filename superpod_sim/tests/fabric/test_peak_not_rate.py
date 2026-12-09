from importlib.resources import files

import pytest
import yaml

from superpod_sim.fabric.bandwidth import PROFILE_FILES, load_profile, parse_profile


def test_service_profile_cannot_consume_peak_even_when_units_match():
    profile = yaml.safe_load(files("superpod_sim.params").joinpath("lab4.yaml").read_text())
    profile["parameters"]["hbm_read_rate"] = profile["reference_limits"]["hbm_950dt_peak"]
    with pytest.raises(ValueError, match="SPEC_PEAK"):
        parse_profile(profile)


@pytest.mark.parametrize("name", PROFILE_FILES)
def test_calibrated_mode_fails_closed_with_no_service_trace(name):
    with pytest.raises(ValueError, match="ASSUMED"):
        load_profile(name, mode="calibrated")


def test_assumed_service_bounds_are_validated():
    profile = yaml.safe_load(files("superpod_sim.params").joinpath("atlas950-64.yaml").read_text())
    profile["parameters"]["hbm_read_rate"]["bounds"] = [1, 10]
    with pytest.raises(ValueError, match="bounds"):
        parse_profile(profile)


def test_new_profiles_cannot_drop_effective_rate_assumption_intervals():
    profile = yaml.safe_load(files("superpod_sim.params").joinpath("atlas950-64.yaml").read_text())
    del profile["parameters"]["hbm_read_rate"]["bounds"]
    with pytest.raises(ValueError, match="bounded"):
        parse_profile(profile)
