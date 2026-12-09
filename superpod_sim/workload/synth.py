"""Seeded synthetic open-loop mixes, independent of policy and service times."""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate

from .trace import RequestSLO, RequestTrace, SyntheticTrace, _identifier, _integer


@dataclass(frozen=True, slots=True)
class SynthConfig:
    seed: int = 0
    request_count: int = 24
    interarrival_ns: int = 1_000_000
    jitter_ns: int = 0
    model_version: str = "synthetic-mixed-v1"
    short_input_tokens: tuple[int, int] = (24, 64)
    long_input_tokens: tuple[int, int] = (256, 512)
    output_tokens: tuple[int, int] = (2, 6)
    long_context_fraction: float = 0.25
    multiturn_fraction: float = 0.40
    shared_prefix_fraction: float = 0.65
    pd_fraction: float = 0.50
    branch_fraction: float = 0.25
    agent_turns: tuple[int, int] = (2, 4)
    turn_input_growth_tokens: int = 12
    prefix_families: int = 8
    prefix_zipf_alpha: float = 1.1
    shared_prefix_tokens: int = 16
    prefill_instance: str = "p"
    decode_instance: str = "d"
    colocated_instance: str = "e"
    slo: RequestSLO = RequestSLO(ttft_ns=100_000_000, tpot_ns=10_000_000)

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise TypeError("synthetic seed must be an integer")
        for field in ("request_count", "interarrival_ns", "prefix_families",
                      "shared_prefix_tokens"):
            if not _integer(getattr(self, field), 1):
                raise ValueError(f"{field} must be a positive integer")
        if not _integer(self.jitter_ns) or self.jitter_ns >= self.interarrival_ns:
            raise ValueError("jitter must be >= 0 and smaller than the open-loop period")
        if not _integer(self.turn_input_growth_tokens):
            raise ValueError("turn_input_growth_tokens must be nonnegative")
        for field, minimum in (("short_input_tokens", 1), ("long_input_tokens", 1),
                               ("output_tokens", 1), ("agent_turns", 2)):
            bounds = getattr(self, field)
            if (not isinstance(bounds, tuple) or len(bounds) != 2
                    or not all(_integer(x, minimum) for x in bounds) or bounds[0] > bounds[1]):
                raise ValueError(f"{field} must be an ordered pair of integer counts")
        if self.shared_prefix_tokens > min(self.short_input_tokens[0], self.long_input_tokens[0]):
            raise ValueError("shared prefix must fit every request's input")
        for field in ("long_context_fraction", "multiturn_fraction", "shared_prefix_fraction",
                      "pd_fraction", "branch_fraction"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{field} must be between 0 and 1")
        if (type(self.prefix_zipf_alpha) not in (int, float)
                or self.prefix_zipf_alpha < 0 or not math.isfinite(self.prefix_zipf_alpha)):
            raise ValueError("prefix_zipf_alpha must be finite and nonnegative")
        if not all(_identifier(x) for x in (self.model_version, self.prefill_instance,
                                            self.decode_instance, self.colocated_instance)):
            raise ValueError("model and instance targets must be identifiers")
        if self.pd_fraction and self.prefill_instance == self.decode_instance:
            raise ValueError("P/D split requests need two distinct instance targets")
        if not isinstance(self.slo, RequestSLO):
            raise TypeError("slo must be a RequestSLO")


def generate_synthetic(config: SynthConfig = SynthConfig()) -> SyntheticTrace:
    """Build every arrival before replay; rounds never wait for completion.

    Multiturn selection is per synthetic session. The final session can be
    shortened to fit the fixed request count. Prefix Zipf rank 1 is hottest
    for alpha > 0; alpha=0 is uniform. A prefix signature identifies only
    the explicitly fixed-size shared portion, not generated suffix content.
    """
    rng = random.Random(config.seed)
    cumulative = tuple(accumulate(
        rank ** -config.prefix_zipf_alpha for rank in range(1, config.prefix_families + 1)
    ))
    rows = []
    session_no = 0
    while len(rows) < config.request_count:
        session_no += 1
        is_agent = rng.random() < config.multiturn_fraction
        turns = rng.randint(*config.agent_turns) if is_agent else 1
        turns = min(turns, config.request_count - len(rows))
        is_long = rng.random() < config.long_context_fraction
        initial_tokens = rng.randint(*(config.long_input_tokens if is_long else config.short_input_tokens))
        is_shared = rng.random() < config.shared_prefix_fraction
        if is_shared:
            family = bisect_right(cumulative, rng.random() * cumulative[-1])
            label = f"family:{min(family, config.prefix_families - 1)}"
        else:
            label = f"session:{session_no}"
        digest = sha256(f"synthetic:{config.seed}:{config.model_version}:{label}".encode()).hexdigest()
        branch = "main"
        parent = None
        for turn in range(turns):
            index = len(rows)
            if turn and rng.random() < config.branch_fraction:
                parent, branch = branch, f"fork-{turn}"
            split = rng.random() < config.pd_fraction
            tags = [
                "long_context" if is_long else "short_context",
                "agent_multiturn" if turns > 1 else "single_turn",
                "shared_prefix" if is_shared else "private_prefix",
                "pd" if split else "colocated",
            ]
            if parent is not None:
                tags.append("branch")
            rows.append(RequestTrace(
                request_id=f"r{index:06}",
                session_id=f"s{session_no:06}",
                arrival_ns=index * config.interarrival_ns + rng.randint(0, config.jitter_ns),
                model_version=config.model_version,
                prefix_signature=digest,
                branch_id=branch,
                input_tokens=initial_tokens + turn * config.turn_input_growth_tokens,
                output_tokens=rng.randint(*config.output_tokens),
                prefill_instance=config.prefill_instance if split else config.colocated_instance,
                decode_instance=config.decode_instance if split else config.colocated_instance,
                slo=config.slo,
                tags=tuple(tags),
                parent_branch_id=parent,
                prefix_tokens=config.shared_prefix_tokens,
            ))
    return SyntheticTrace(tuple(rows), config.seed)
