# K0-2 受控执行

本轮只完成代码和离线验收，尚未调用真实 Reader/Judge。采用 K0-1 的原始纯 Hybrid RAG 基线；生产 `harness/`、检索、分块、Reader Prompt、官方裁判 rubric 和判分规则均不修改。唯一评分封装变化是明确将 STALE 的 SR/PR/IPA 对应到 `responses.dim1/dim2/dim3`，避免让 Judge 自行推断编号；真实回包是否全符合格式仍以冒烟为准。

## 推荐启动方式

先进入仓库并使用固定 Python。启动器自行加载既有代理、选 GPU、展开 NVIDIA 库目录和设置依赖路径；如接口必须直连，可显式加 `--no-proxy`。

```bash
cd /media/data2/linsih/compose
bench_py=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
"$bench_py" -B -m evaluation.public_benchmarks.conflict_workflow all --gpu 6 --prompt
```

`--prompt` 仅询问当前进程缺少的配置。两端 API Key 不回显，仅保存在启动器进程内存及其子进程环境，不写文件；BASE_URL/MODEL 为普通输入。若已用环境变量配置，可去掉 `--prompt`。所有六项均非空才会继续，输出只显示模型名及非空状态。不得将 Key 粘贴到聊天或写入命令行参数。

推荐在 tmux 中运行：

```bash
tmux new-session -s superemployee-k0-2
cd /media/data2/linsih/compose
/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B \
  -m evaluation.public_benchmarks.conflict_workflow all --gpu 6 --prompt
```

`Ctrl-b d` 离开窗口不停止评测。返回：`tmux attach -t superemployee-k0-2`。若已有同名 tmux 会话，直接 attach，勿重复创建并行评测。

## 阶段与调用预算

| 阶段 | Reader | Judge | 闸门 |
| --- | ---: | ---: | --- |
| 本地 CUDA 预检 | 0 | 0 | 编码/重排实际设备都为 cuda |
| CR 冒烟 | 32 | 0 | 32 题全部完成，无格式/请求错误 |
| STALE 冒烟 | 12 | 4 | 4 场景/12 题全部完成，三维裁判完整，无 judge_errors |
| CR 262k 核心 | 200 | 0 | SH/MH 各 100 题，复用 1 份 context 索引 |
| STALE 40 核心 | 120 | 40 | T1/T2 各 20 场景，六格统计 |
| Bad Case 报告 | 0 | 0 | 只读预测/轨迹与原始标签 |

`all` 首次合计 **364 次 Reader + 44 次 Judge = 408 次逻辑调用**，未计失败重试；既有 SDK 每次逻辑调用可能最多请求 HTTP 三次。每项最多额外一次 `--retry-failed`，且只针对记录为请求/网络错误的失败；裁判格式 ValueError 不会靠反复调用掩盖。重试额度按失败/未运行记录数限制，Judge 按场景计数，不乘三个维度。无法判分的题保留在总分母，错误单列。

只检查环境（可能加载本地模型，无付费调用）：

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflict_workflow check --gpu 6 --prompt
```

只跑冒烟并停下：

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflict_workflow smoke --gpu 6 --prompt
```

已有当前 commit 的合格冒烟后，单独启动核心档：

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflict_workflow core --gpu 6 --prompt
```

中断后原命令加 `--resume`，成功记录跳过，已消耗的“一次补跑”不会因重启重置。凭据随旧进程退出而消失时，需要再次输入。修改代码/配置应启用新实验目录，不能让新旧实现混入同一冻结运行。

## CUDA 强制约束

- GPU 默认优先空闲且至少剩余 8 GiB 的 6 号卡，也可显式 `--gpu N`。此刻内存状态只是选择依据，不是独占锁；共享服务器仍需避免其他任务抢占。
- 所有 `nvidia/*/lib` 目录展开到 `LD_LIBRARY_PATH`，在启动 Python 子进程前设置，不能仅在已导入 ORT 的进程里修改。
- 实际运行使用 `--require-cuda`，在编码/重排返回后逐次检查实际 device；发生 CPU 回退时，在调用 Reader 前阻断。向量缓存续跑也先用本地小样确认设备。
- 冒烟后逐个核对 `indexes/*/index.json` 的 embedding_device、预测里的 rerank_device、完整的 ID 数及裁判覆盖。任何失败均阻止核心档。预测失败发生在 Reader 之前时，也阻止后续付费阶段。
- 不改变任何排序、Top-K、预算、分块、编号规则或 Reader 指令。

### STALE 输出截断修复

2026-12-21 的原 512-token 冒烟中，STALE Reader 有 2/12 输出格式失败，尚未调用 Judge。对原失败题以相同输入和 512-token 配置复查，已实际观察到 `finish_reason=length`、`completion_tokens=512`，确认为输出截断；另一个题目此次重试成功，因此不把所有旧失败一概认定为截断。

经明确授权，STALE 的冒烟和核心 run 均显式采用 `--max-output-tokens 1536`，使用新输出目录；CR 保持原 512 配置。Reader Prompt、检索/重排、分块、数据锁及评分口径均不变。评测专用客户端继承生产客户端，只增加脱敏诊断，不放宽 JSON 解析。失败 checkpoint 的 `diagnostic` 记录 finish_reason、completion_tokens 与 `truncated/non_json/empty_or_nontext_output/invalid_http_json` 分类；已知 token 用量计入成本，不保存响应全文、异常原文或凭据。

若有先前有效的冒烟结果，可分别通过 `--cr-smoke-output`、`--stale-smoke-output` 指定 `.local/evaluation/` 下的已有目录；启动器逐条重新核验，不覆盖原记录。复用的 STALE 冒烟必须为 1536-token 配置。真实 Reader/Judge 冒烟通过后才能启动核心评测，不以离线单测代替该闸门。

## 输出与查看

所有结果均在 `.local/evaluation/`；目录后缀使用当次 Git 短 SHA：

- `k0-2-workflow-<sha>/manifest.json`：公开模型名、endpoint 哈希与预算，不含密钥。
- `k0-2-workflow-<sha>/state.json`：阶段状态和重试预留记录。
- `k0-2-workflow-<sha>/*.log`：各阶段实时日志。
- `k0-2-workflow-<sha>/smoke-gate.json`：实际设备与冒烟通过证据。
- `k0-2-cr-quick-<sha>/`、`k0-2-stale-quick-<sha>/`：冒烟原始产物。
- `k0-2-cr-262k-<sha>/`、`k0-2-stale-40-<sha>/`：核心档完整记录。
- `k0-2-badcase-report-<sha>.md` / `.json`：成绩、成本、可复核失败信号与真实错例。

日志查看示例：

```bash
bench_sha=$(git rev-parse --short HEAD)
tail -f ".local/evaluation/k0-2-workflow-${bench_sha}/cr-262k.log"
```

## 离线归因边界

离线报告核对实际 Top-16 原文偏移、RRF Top-48 的重建切片与 Gold 字符串位置。给出 CR SH/MH、STALE SR/PR/IPA 的多标签计数和占比、失败/未评分数，每组固定取最多三个已判错例，保留问题、Gold、回答、Top-16 摘录及完整 JSON。

**这不是离线语义裁判。** CR 没有提供完整官方逐题多跳证据链，字符串出现可能属于旁事实；不能据此伪称“完整最新事实都在、Reader 推理错误”，也不能精确断定多跳断链。报告把这类记为候选/待人工复核。STALE 逐字对齐不到的改写单列；PR 判错不自动等于已经证实顺从旧前提。能证实的“新状态原文完整可见但 IPA 仍判错”独立统计。

同长度外榜对照并不代表同模型同配置受控实验；STALE 40 是诊断子集，不能当作 400 场景完整榜单成绩。

本轮已在物理 GPU 6 上用真实缓存模型验证 `embedding_device=cuda`、`rerank_device=cuda`，未调用 LLM。CR 冒烟/核心与 STALE 冒烟/核心的真实数据 dry-run 计划分别为 32 / 200 / 12 / 120 题，均通过。相关离线测试 59 项全部通过。日志与机器摘要位于 `.local/evaluation/k0-2-code-preparation/`；这些证据不替代真实 Reader/Judge 冒烟。

仅重建离线报告（0 模型调用）：

```bash
bench_sha=$(git rev-parse --short HEAD)
"$bench_py" -B -m evaluation.public_benchmarks.conflict_badcases \
  --cr-output ".local/evaluation/k0-2-cr-262k-${bench_sha}" \
  --stale-output ".local/evaluation/k0-2-stale-40-${bench_sha}" \
  --output ".local/evaluation/k0-2-badcase-report-${bench_sha}.md"
```

此命令需与启动器相同的依赖路径（尤其 pyarrow）。可在已加载依赖的环境执行，或沿用 [共用环境](CONFLICT_BENCHMARKS.md#共用环境)。它不会构造 Reader、Judge、编码器或重排器。
