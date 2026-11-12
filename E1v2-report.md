# E1 v2：多次劣化、多层迁移、权重计入

日期：2026-11-06
分支：`exp/multifault-weights`

上一轮 E1 的所有数字作废，原因见最后一节。这一轮换了三样东西，并把它们跑通了。

## 1. 权重按需加载

**问题。** 上一轮每个 stage 在启动时就把边界两侧各 8 层权重装进了显存（`runtime plan: active=36 redundant=48`）。所有臂都一样，所以谁也未曾为"迁入侧需要这层权重"付过时间。8B 搬的 layer 18 正好落在 stage 1 预先装好的那一组里。

**改法。** 新增 `EDGEVISOR_WEIGHT_RESIDENCY`，两个取值：

| 取值 | 含义 |
| --- | --- |
| `preallocated` | EV 命中。劣化前已经持有该层权重，触发时只切归属 |
| `on_demand` | 其他一切。劣化之后才知道要哪层，这时才从模型文件把它搬进显存 |

`on_demand` 走 `sendWeightLoadRequest`：根节点在 KV 传输之前把层号发给迁入 stage，worker 在 `applyPendingWeightLoads` 里真的从模型文件读这层的全部张量并上传显存，然后回 ACK。根节点等这个 ACK，所以这段时间落在 `stall_time_ms` 里，而不是落在准备阶段。

实测（Qwen3-8B，一层 108.6 MB）：

| 层数 | 权重上传 | KV 字节 | 总停顿 |
| ---: | ---: | ---: | ---: |
| 1 | 72.9 ms | 9.9 MB | 218 ms |
| 3 | 200.0 ms | 29.7 MB | 542 ms |

一层 108.6 MB 是 Qwen3-8B 的层大小（6.75 GB / 36 层 ≈ 187 MB 文件占用，Q40 张量实际驻留 108.6 MB）。上传 73 ms 是 mmap 加 H2D 拷贝，没有算进任何"准备时间"。

## 2. 一次 episode 内多次劣化

**改法。** 新增 `DLLAMA_FAULT_SCHEDULE`，格式 `node:posBegin-posEnd:slowdown[,...]`，可写多段。每段在自己的位置窗口内把该 stage 的一次 forward 按比例拉长，等价于锁频降算力。

校准不依赖 `benchmark` 模式：`forward()` 自己计时，取第一个故障窗口之前的 decode forward 作基线（8 次取样后发布）。实测 4× 降速把每 token 从 227 ms 拉到 294 ms。

**惩罚按层缩放。** 第一版按节点加固定时长，结果搬走 6 层后仍然付满额惩罚，稳态只从 485 ms 降到 454 ms。那是"每 token 固定损失"，不是"每层按比例降频"。改成按当前实际执行的层数缩放后：

| 配置 | 降速 stage 层数 | 稳态 | tok/s |
| --- | ---: | ---: | ---: |
| 不迁移 | 9 | 485 ms | 3.28 |
| 迁走 6 层 | 2（`ratio=0.222`） | 187 ms | **5.35** |

迁完之后比正常状态还快，因为降速 stage 从瓶颈变成了最轻的一段。这才是重平衡应有的形状。

**多轮迁移。** 一条 episode 内可以注入多次迁移，但有两个约束：

1. plan 命令缓存一次只存一条，所以第二条要等第一条 apply 之后才发。
2. 静态边界推导总是给出同一个边界层。搬过一次之后源就不拥有它了，第二次会被 `source does not currently own the requested layer` 拒绝。

为此新增 `resolvePpMigrationLayersByOwnership`：按**当前所有权**从边界往里取源还拥有的层，所以连续单层迁移会依次搬 layer 18、19、20。验收日志：

```
apply pp command cacheSeq=4 route=2->1 layers=[18]
apply pp command cacheSeq=6 route=2->1 layers=[19]
```

## 3. 六臂，权重都算进去

| 臂 | 影子 KV | 权重 |
| --- | --- | --- |
| bounded | 不迁移 | 预置（不迁） |
| transfer | `disabled_transfer` | on_demand |
| replay | `disabled_recompute` | on_demand |
| pipelive | `disabled_transfer` + patch | on_demand |
| ev_hit | `enabled` | **preallocated** |
| ev_miss | `disabled_transfer` | on_demand |

`ev_miss` 是 EV 未命中：劣化方向不在预留集合里，退回整段传输，代价等同 transfer。

## 4. Pilot 结果（8B，两次劣化，每次 1 层）

故障窗口：位置 600–760 降速 4×，位置 1500–1640 降速 6×。

| 臂 | 触发点 | 迁移停顿 | 其中权重 | KV 字节 | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| bounded | 600 | — | — | — | 3.61 |
| transfer | 600 | 218 ms | 74 ms | 9.9 MB | 3.63 |
| replay | 600 | 113,104 ms | 75 ms | 0 | 1.92 |
| pipelive | 600 | 188 ms | 72 ms | 9.9 MB | 3.65 |
| **ev_hit** | 600 | **0.19 ms** | 0 | 0 | 3.63 |
| ev_miss | 600 | 223 ms | 73 ms | 9.9 MB | 3.63 |
| transfer | 1500 | 349 ms | 64 ms | 24.7 MB | |
| replay | 1500 | 350,043 ms | 69 ms | 0 | |
| pipelive | 1500 | 77 ms | 72 ms | 0.15 MB | |
| **ev_hit** | 1500 | **0.14 ms** | 0 | 0 | |
| ev_miss | 1500 | 397 ms | 83 ms | 24.7 MB | |

三次一层的三组（`ev_hit` 0.28 / 0.30 ms，transfer 542 / 1035 ms）同样随层数线性。

要点：

- 权重这一项对短迁移是显著构成。一层 73 ms 的权重上传，与 600 位置 9.9 MB 的 KV（约 145 ms）同量级。上一轮把这项漏掉，等于给所有 baseline 少算了近一半。
- `pipelive` 第二跳只花 77 ms，因为预拷贝在两次故障之间的正常区间里已经把大部分 KV 搬走了。这是它的真实优势，不该被抹掉；但它的权重仍是触发时才付的 72 ms，所以下限摆在那里。
- `replay` 的代价随上下文平方增长，600 位置已经 113 秒。
- `ev_hit` 两跳都在 0.2 ms 量级，且权重与 KV 都是 0。

## 5. 为什么不设 ReMP

这轮路线仍是 stage 2 → 1，ReMP 在这条路线上与已有臂重叠：影子关掉就是 transfer，影子开着就是 ev_hit。加进来只会重复两行数。等有多路线（比如同时允许前向和反向迁移）时再补，那时 ReMP 才有独立的一格。

## 6. 上一轮为什么作废

1. **权重没算。** 所有臂都预置了冗余权重，迁移路径上没有权重上传。见第 1 节。
2. **`state_transfer_bytes` 是双计的。** `sourceBytes` 和 `targetBytes` 各记一次，报的 270 MB 实为 135 MB 过线。`stall_time_ms` 是准确的。
3. **只有一次劣化。** 单次注入，测不到"恢复之后再次劣化"这一情形，也测不到第一次迁移改变了所有权之后第二次还能不能迁。
4. **只迁一层。** 层数是固定 1，测不到代价随迁移规模的缩放。

旧结果已移到 `/tmp/ev_e1_deprecated/`。

## 7. 复现

```bash
cd /home/byh/B01/baseline/_harness
python3 e1_v2.py --model-key 8b \
  --faults "1024-1400:4,2600-3000:6" \
  --layers 1 --out /tmp/ev_v2/pilot
```

`--faults` 每项是 `pos_begin-pos_end:slowdown[:layers]`，省略层数时用 `--layers`。
