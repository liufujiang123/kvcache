# Superpod simulator: T2 kernel and hardware profiles

CPU-only discrete-event simulation for Ascend 950 research, not a hardware
emulator or a 950 performance claim. P1 models ordered events, CPU and device
resources, flow-level contention, copy lifecycles and deterministic accounting.
P2 generates explicit resource graphs and separates published specifications,
public workload measurements and assumed effective rates. T1's frozen APIs and
goldens are unchanged. Serving runtime, persistent inference state, and policy
implementations are later stages.

From the repository root, with Python 3.11 or newer:

```sh
python -m pip install './superpod_sim[test]'
python -m pytest -q -W error
mkdir -p t2-results
python -m superpod_sim.experiments.t2_saturation --enforce-lab4-gate \
  --output t2-results/benchmark.json --traces t2-results
```

- `simkernel/`: event kernel, exact weighted progressive filling and resource
  accounts. `topology/` and `fabric/`: profile graph, directed routes, and
  parameter evidence. `frozen/`: signed T1 interfaces.
- See [T2 verification and handoffs](T2_NOTES.md) for the gate and deviations.
- The three hand-calculated `tests/golden/` fixtures are synthetic. Their
  expected ticks have not changed.
- The wall-clock diagnostic times submission plus event processing with trace
  capture on, excluding YAML/graph/route setup; the report also records a
  separate ratio including setup. Output writing and comparisons are not
  timed. Both profiles exercise the same four devices and eight colliding
  copies. The declared lab-4 gate is the 1 GiB row (10×); 16 and 64 MiB rows
  show sensitivity. The atlas950-64 row is **not** a 64-active-rank scale
  result. No measured physical device takes part in this benchmark.
- Public [HIXL batch results](https://gitcode.com/cann/hixl/blob/cd4c5e86f5ca5a654226b0a677eb07915540e03c/benchmarks/performance_en.md)
  apply only to their measured protocol, direction, concurrency, and
  single-machine scope. They do not supply individual copy latency or
  automatically calibrate the modeled UB fabric.

## T1 disposition register

| ID | Status | Operational decision |
|---|---|---|
| B0-01 | T1-confirmed | Weighted progressive filling, lexicographic max-min over normalized rates, not a weighted-sum LP. Existing flow goldens unchanged. |
| B0-02 | T1-confirmed | Separate byte reservation including pin constraints from transfer launch descriptor acquisition. |
| B0-03 | T1-confirmed | Same-tick completion/release first, no phase rewind; inert zero-duration operations may settle in place, resource-consuming ones advance one tick. |
| B0-04 | T1-confirmed | Deterministic virtual CPU cost only in canonical events; real wall time is diagnostic and the throughput-of-simulation gate is later P1. |
| B0-05 | T1-confirmed | OnComplete and FenceState; only COMPLETED carries the actual tick. Publish before completion violates the contract. |
| B0-06 | T1-confirmed | Four durable states; transfer-in-flight and lease count orthogonal, with generation-safe release deferred to P3. |
| B0-07 | T1-confirmed | Complete signatures, fields, units and visibility signed off at T1; no runtime implementation in P0. |
| B0-08 | T1-confirmed | One copy entry point, with seven explicitly enumerated fields; the fabric issues route tokens, the engine validates them, policies cannot supply raw paths. |
| B0-09 | T1-confirmed | Field authorization applies to every policy argument, not just views; runtime enforcement/staticcheck are later stages. |

The explicitly enumerated seven CopyPlan fields take precedence over the
checklist shorthand “六字段”. The legacy `Fence(h) -> int` stub is retained
in the [P0 draft revision](https://github.com/liufujiang123/kvcache/blob/1cdd711ea4af6579e06b830778be1ed70ea3df3c/superpod_sim/frozen/engine_api.py),
not as a v1.0 execution method. The T1 review revision contains no
executable kernel, and the original v0.9 inputs were not edited.

## P1 / P4 移交（不属 P0 实现）

| ID | 负责阶段 | 移交约定 |
|---|---|---|
| C1 | P1 + P4 | 联合定义 `TransferPlan` / `ReclaimPlan` 的 payload；条目只引用 `route_token`，不携带原始路径。 |
| C2 | P1 | 开工首周确定主动取消在途 copy 的语义，并写入偏差清单。 |
| C3 | P4 | 档位降级按“子类合法、语义越权”处理，staticcheck 按策略声明的档位检查。 |

## T1 裁定原文

**T1 裁定：9 项全部按你提案确认，其中 B0-01/02/05/06/08/09 按此措辞定稿。逐条结论：**



B0-01 确认。公平目标 = 字典序最大化归一化速率向量 x_f/w_f，算法为加权渐进填充，非加权和 LP。golden 双流等权用例期望值不变，勿改。\
&#x20;B0-02 确认。Alloc 仅预留字节容量（含固定页约束）；描述符在 CopyAsync 启动时竞争获取并受该 copy 自身依赖约束；槽位不足时 copy 排队，不预占、不阻塞分配路径。\
&#x20;B0-03 确认。同 tick 单 COMPLETE/RELEASE 阶段先于 ADMISSION/DECISION/LAUNCH；新事件不得回退至本 tick 更早阶段；零时长操作：无副作用 no-op 就地 settle，耗资源操作推进 1 tick，禁止静默运行已过阶段。\
&#x20;B0-04 确认。种子回放 CPU 成本只走固定成本模型/参数；wall-clock 实测仅诊断、不进 canonical 事件记录；10× 可扩性目标属于 P1 的独立 wall-clock 基准。\
&#x20;B0-05 确认。API 改为 `OnComplete(h, cb)` + `FenceState(h) -> PENDING | COMPLETED(tick_ns)`，完成前不暴露 tick；不变量表述改为"complete 前 Publish 即违例"。草稿 `Fence(h)` 形状仅保留在 P0 契约桩中。\
&#x20;B0-06 确认（P3 落地，P0 不实现）。持久生命周期 = reserved/writing/ready/tombstone 四态；in-flight 为传输作用域标志、pinned 为租约计数，均正交于生命周期；释放代际安全，旧代租约不得解除新代对象。\
&#x20;B0-07 照办。请输出 `frozen/views.py` 与 `frozen/engine_api.py` 的完整签名表，这是 T1 签核的最后一项，签核后放行 P1/P2。\
&#x20;B0-08 确认。`CopyAsync` plan = `{src, dst, bytes, priority, cancel_on, route_token, mode}`；route_token 由 fabric 层签发、引擎在唯一入口校验；策略只持 token、不构造原始路径；不得出现绕过校验的第二搬运入口。\
&#x20;B0-09 确认。档位授权覆盖全部策略实参（routes / ready_bundles / 请求数据 / deadlines），均为只读授权投影，不带额外全局元数据、不含未来事件；staticcheck 对参数投影与 views 字段同规格越权检查。



**执行清单（做完即收口，P0 到此结束）：**

1. 将 `frozen/*.py` 契约桩同步到上述决定（OnComplete/FenceState、六字段 plan、四态+正交标志注释、Alloc 仅字节语义、渐进填充的公平定义注释）；
2. 契约 diff 测试更新为对 v1.0 裁定，CI 全绿；
3. 输出两份 .py 的完整签名表（含字段单位与类型），作为交付物附在回报里；
4. 仓库偏差文档中 B0-01\~09 全部标 "T1-confirmed"，附本裁定原文；
5. 不写内核实现（P1 范围），交付物不出 P0 文件清单。

回报格式同上次：闸门状态 + 偏差条数 + 本代理实际 token 消耗。
