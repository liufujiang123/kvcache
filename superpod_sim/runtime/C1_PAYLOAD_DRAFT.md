# C1 handoff: policy proposals (draft, not enabled)

T1 froze five **nominal** return types, not payload fields, constructors, or
their interpretation. The following is a P4 review starting point, not a new
contract. P3 authorizes the inputs, charges the decision via the existing CPU
path, and does not apply these proposals. No policy can use a proposal to
submit or mutate directly.

| Nominal type | Proposed immutable fields, defaults, and cardinality | Trusted execution checks to review |
|---|---|---|
| `Grant` | **Zero fields.** Accepts exactly the invocation’s whole scoped demand; no allocation handle, endpoint, or budget override. | Match the current invocation; recheck requested alignment, bytes, and budget through `Alloc`. |
| `Wait` | `reason: WaitReason \| None = None`; zero or one reason. Proposed finite codes: `CAPACITY`, `DEPENDENCY`, `POLICY_BUDGET`. No free text or retry time. | Select reevaluation from actual engine events, not a future trace timestamp or guessed fence tick. |
| `ReclaimPlan` | `target_bytes: int`, required and positive, in B; `state_kind: str \| None = None`, zero or one kind from the projected state summary if authorized, otherwise any eligible kind in the current scope. | `allocate` does not receive victim IDs. The runtime selects victims in the authorized demand scope and resolves its captured generation and dependency closure. Recheck lifecycle, lease/pin, and in-flight constraints. Never reclaim another generation. |
| `TransferPlan` | `entries: tuple[TransferEntry, ...] = ()`, zero or more entries; empty means no move, with at most one entry per state for the initial form. Every entry requires `state_id: str` (the exact opaque ID of a supplied `StateCandidate`) and `route_token: RouteToken` (the exact string of a supplied `RouteCandidate`). **The only route reference per entry is `route_token`.** | Resolve endpoints, access mode, size, and launch parameters in trusted code. Recheck invocation scope, generation, endpoint/registration, deadline policy, availability, and budgets at execution. Submit only via `CopyAsync`; no raw paths, legs, endpoint overrides, or private resource IDs in entries. |
| `RestorePlan` | `bundle_id: str \| None = None`, zero or one exact opaque ID of a supplied `ReadyBundle`; `None` means no restore proposal. | Recheck common prefix, layout/shards, tenant/domain, readiness, and generation. Pin and revalidate through restore; never advertise a partial hit as a consistent joint hit. |

State and bundle IDs refer to runtime objects in the invocation’s authorized
scope, not Python instances, raw addresses, layout identifiers, or proof of
current ownership. The trusted executor must bind them to the actual current
generation rather than letting a policy choose a generation or lease handle.

Decide at P4: batch atomicity, duplicate/conflicting actions, lifetime of a
proposal, rejection and retry codes, and the policy CPU accounting for plans
that fail validation. These are not changes to T1’s frozen `CopyPlan`.

## B0-09 / C3 handoff

- `allocate`: current scoped `AllocationDemand` at every tier.
- `place`: scoped opaque `StateCandidate` IDs at every tier; current known
  deadlines for those IDs and scoped live fabric tokens at L2 or higher. The
  L1 topology-blind baseline gets empty deadlines/routes; the trusted runtime
  can still use the same backend. A declared deadline can be in the future; it
  is a current input, not a future event or predicted completion.
- `select_prefix`: exact `ArrivedRequest` at every tier (only ID, arrival ns,
  input tokens); scoped live tokens at L2 or higher. `ReadyBundle` candidates
  require L3 plus a current request-scoped TruthState eligibility source. No
  output length, future arrivals, private keys, raw paths, or rich objects.
- The T1 signatures and signed register cover **every** argument but do not
  explicitly allocate each auxiliary argument to a minimum tier. The defaults
  above are conservative P3 interpretations for P4 to verify. In particular,
  the L1 “KV only + state recompute” comparison must not gain L3 global-ready
  information indirectly. A separate L1 local-only ready subset would need
  explicit authorization. Static checks cannot rely on Python subclass rules.
- The argument issuer is not a Python security sandbox. The runtime still owns
  local scope selection, the provenance of historical summaries, and the
  TruthState-ready callback. Scope filtering is not a replacement for P4’s
  tier-aware static checks or engine action validation.

## Separate P2 upstream discrepancy: parseable route handles

P3 passes only the frozen `RouteCandidate(route_token=...)`, not a route
object or legs. Existing P2 scenario handles are descriptive strings. L0/L1
never receive them. High tier policies must treat them opaquely and not parse
them for metadata; P4 must enforce that limitation. If runtime string opacity
is required, change issuance at the fabric boundary through protocol review,
not by minting tokens in a P3 or policy adapter.

The signed `RouteCandidate` also contains no relation between a token and
link/plane telemetry. Do not silently infer that relation by parsing the
string. If P4 cannot implement the desired comparison with current views,
review a trusted route-ranking step or request a scoped interface extension;
do not credit trusted ranking alone as a policy-side decision.
