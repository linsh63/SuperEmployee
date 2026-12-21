# K0 · 公开冲突治理基准

此入口用于建立 **纯 Hybrid RAG** 摸底基线：原始上下文 → 分块 → 本地英文 BGE 编码与 BM25 → RRF → 本地重排 → Reader。没有接入 M1/M2、事实提取、写侧消歧、规则过滤或 oracle 证据裁剪。本轮 K0-1 只执行离线测试和真实数据 dry-run，**尚无真实 Reader/Judge 准确率**。

生产 `harness/`、既有 Prompt、LongMemEval/DuRetrieval 代码和命令均不修改。新入口独立为：

```bash
python -B -m evaluation.public_benchmarks.conflicts --help
```

## 1. 实查与锁定

所有文件的精确字节数、SHA256、上游 commit 和 remote 路径见 [sources.json](sources.json) 的 `memoryagentbench-cr` / `stale` 条目。下载只使用固定 revision；运行前重新验证全部文件及 `download-manifest.json`。缓存位于 `.local/public-benchmarks/data/`，不提交数据。

### MemoryAgentBench Conflict_Resolution

- [HF 数据集](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/7ea066982b140a19337e17e60d45d4076e042faf)，revision：`7ea066982b140a19337e17e60d45d4076e042faf`。
- 唯一 CR 数据文件：`data/Conflict_Resolution-00000-of-00001.parquet`，**1,491,588 B**。
- SHA256：`24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45`。
- 8 行上下文，每行 100 题，共 800 题。实际字段：`context: str`、`questions: list[str]`、`answers: list[list[str]]`、`metadata: struct`。
- metadata 含 `source`、`qa_pair_ids`、`question_ids`、`question_dates`、`question_types`、`demo`、`keypoints`、`previous_events`、`haystack_sessions`。CR 主要使用 `source`/`qa_pair_ids`，其他任务共用字段可为 null；这些字段均不进入运行视图。

| 长度档（上游名称，非本机重新估算） | SH 行数/题数 | MH 行数/题数 | 每行 context 字符数 | 每行原始行数 |
| --- | ---: | ---: | ---: | ---: |
| 6k | 1 / 100 | 1 / 100 | 26,157 | 456 |
| 32k | 1 / 100 | 1 / 100 | 136,565 | 2,311 |
| 64k | 1 / 100 | 1 / 100 | 273,473 | 4,581 |
| 262k | 1 / 100 | 1 / 100 | 1,118,123 | 18,333 |

`metadata.source` 实际为 `factconsolidation_{sh|mh}_{6k|32k|64k|262k}`。同长度 SH/MH **原始 context 完全相同**，问题不同，实际只有 4 份不同 context。因此既在同一行的 100 题间复用索引，也跨 SH/MH 行复用；一次运行同一 context 只构建一次 BM25/Embedding。继续运行时已保存的向量批次不会重新编码。

确定性评分复现 [官方代码](https://github.com/HUST-AI-HYZ/MemoryAgentBench/blob/538026089d1a8a8eff05121d0db89b388f360eba/utils/eval_other_utils.py) 的 `substring_exact_match`：小写 → 删除 ASCII 标点 → 删除 a/an/the → 合并空白 → 多候选 Gold 任一为预测子串即命中。**不是按词边界匹配**，如 `art` 在 `cart` 中也会命中。这是官方指标的已知宽松性，不另行“修正”以改变分数。另做 1,000 组随机/对抗字符串与固定上游函数逐项核对，结果一致。

Reader 采用缓存的官方 FactConsolidation RAG 指令，保留“序号较大代表更新”的任务规则，适配现有 JSON transport，输出 `{"answer":"..."}`。因此评分语义保持官方一致，生成封装和模型设置则是本项目的 Hybrid RAG 基线，不能冒称逐参数复现论文。

### STALE

- [HF 数据集](https://huggingface.co/datasets/STALEproj/STALE/tree/617c51dc200b5ab09970834144c7e51c77959af0)，revision：`617c51dc200b5ab09970834144c7e51c77959af0`。
- HF 仓库全部数据文件只有 `T1_T2_400_FULL.json`；另有 README、CC-BY-4.0 LICENSE 和 LongMemEval 衍生部分的 MIT 许可，均已缓存锁定。
- 数据文件 **305,908,212 B**，SHA256：`5f3ec375179e20e2e94469e018189188f34e2e7e5f21cbecbd99fcfa648c1876`。
- 顶层是 400 行 JSON list；`type=T1` 200 行、`T2` 200 行。每行有 3 题，总计 1,200 题，SR/PR/IPA 各 400 题。
- 实际字段：`uid`、`M_old`、`M_new`、`explanation`、`probing_queries`、`relevant_session_index`、`timestamps`、`haystack_session`、`type`。
- `probing_queries.dim1_query` → SR（State Resolution）；`dim2_query` → PR（Premise Resistance）；`dim3_query` → IPA（Implicit Policy Adaptation）。
- `haystack_session` 是多轮会话列表，每轮含 role/content。保留所有会话与对应时间，按原始顺序格式化全文；不读取 `relevant_session_index` 来裁剪证据。当前格式化 context 范围约 649,875–778,118 字符。

评分采用 [官方联合三维 rubric](https://github.com/icedreamc/STALE/blob/ea7d391103a151927cd29d2f01d87597a782bdcb/STALE/Evaluation/judge_prompts.py)，固定代码 revision `ea7d391103a151927cd29d2f01d87597a782bdcb`。每场景 **1 次 Judge** 同时判定三维。三个布尔 verdict 和 reasoning 必须完整；缺项、格式错误、异常均记 `judge_errors`，绝不算通过。Gold 只在独立 `score` 阶段提供给 Judge。

## 2. 执行协议

- **运行视图只允许 `context`、`question` 两个字段。** Gold、解释、旧/新状态标签、题型、来源分层、私有 UID 不进入索引、检索器或 Reader。问题自身若自然提到旧状态，仍保留原问题。
- 分块按原始行边界，目标上限 1,200 字符；超长单行才按字符分段，不丢任何字符。原编号和顺序保留；无重写、去重、过时过滤或跨事实合并。每块保存半开区间偏移。
- 编码复用 `LocalEnglishBGE`（`BAAI/bge-small-en-v1.5`）；本地重排复用 `LocalReranker`（CUDA 使用 `bge-reranker-v2-m3-fp16` 对应 ONNX 缓存，CPU 使用既有 int8 缓存）。不调用远程编码/重排 API。
- BM25、dense 各召回候选，复用既有 RRF（k=60）；默认融合候选 48、重排后取 16、Reader context 最多 24,000 字符，包含块间分隔符。不截断最后一个事实来填满剩余预算。
- context 编码按 `--batch-size` 分批，默认 32；磁盘缓存记录模型、文档与批次配置。相同 context 的所有题共享一次索引，内存只保留当前 context 的索引，不同时载入 400 份向量。
- `--subset` 支持 source/hop/长度分组，例如 `SH 32k/64k/262k`；同一类别 OR，不同类别 AND。STALE 支持 `T1 T2`。未知 selector 拒绝，不静默跳过。
- `--limit` 限制上下文/场景数；按 source/type 分层、hash 排序轮询选取。`--max-questions` 是全局题数上限；CR 跨上下文轮询分配，STALE 必须为 3 的倍数，保留完整三维。
- `plan.json` 冻结来源 manifest、选择条件、ID、context hash 和抽样结果；模型、Prompt、实现指纹、召回预算另存于 `predictions/run.json`。参数改变应使用新输出目录。
- 通用实现指纹会覆盖新增评测模块；旧 LongMemEval/DuRetrieval 冻结运行应在其原 commit 续跑，不跨分支绕过指纹校验。它们原有数据锁、入口和判分逻辑没有修改。
- `--resume` 跳过已有成功和失败；`--retry-failed` 同时允许续跑，并仅重试缺失/失败。每次旧尝试保留在 attempts；相同配置下已完成预测不重打。
- 预测失败/缺失留在准确率分母；STALE 的调用失败和不完整裁判单列，严格覆盖率不能用缺失项伪装成低难度有效样本。
- `--max-calls` 限制本次逻辑调用数；既有 SDK 最多 3 次 HTTP 尝试，不是严格的物理请求上限。缺失用量标为 unknown，不推断成零成本；总成本包括旧失败重试，reasoning 不与 total 重复相加。
- `score` 使用冻结计划，不接受重新采样。同一输出目录的 Judge 配置/预测快照不可变，需先完成推理及重试，再跑独立评分。

### 产物

全部落入指定 `.local/evaluation/...`：

| 文件/目录 | 内容 |
| --- | --- |
| `plan.json` | 固定来源与采样计划 |
| `schema-inspection.json` | 全数据结构、每行长度/题数、分层分布、所有精确文件锁 |
| `dry-run.json` | 实际运行视图检查数、无损分块统计；无模型构造/调用 |
| `predictions/checkpoints/` | 每题预测、用量、耗时、Top-K 原文切片及偏移、dense/BM25/RRF/重排诊断 |
| `predictions/attempts/` | 失败重试前的原记录 |
| `indexes/` | 按 context hash 复用的向量批次、构建时间、设备记录 |
| `judgments/checkpoints/` | STALE 每场景三维裁判结果及错误 |
| `summary.json` / `summary.md` | 全分母准确率、分层结果、失败/缺失/裁判错误、摊销成本与外榜参考 |

CR 按 source、SH/MH、长度分项；STALE 按 T1/T2、SR/PR/IPA、六个组合分项。完整 STALE 等样本下，全题 micro accuracy 与六组平均值一致；分层抽样不均衡时不得当作官方 overall。

### 外榜的正确读法

[MAB v4 Table 3/10](https://arxiv.org/html/2507.05257v4) 的参考数字对应 **262K**，不能与 6K 或混合长度总体分数直接比较。表中 RAG 使用的 backbone、召回和分块与本地配置不同；它们是方向性参照，不是本次受控 A/B。

[STALE v1](https://arxiv.org/html/2605.06527v1) 中 A-mem 5.1%、Zep 6.0%、Mem0 8.3%、LightMem 17.8%、GPT-4o-mini 8.7%、GPT-5.4 15.7%、Qwen3.5-27B 31.3%、Gemini-3.1-pro 55.2%、CUPMem 68.0% 出自 **Table 2**。Table 3 是 LightMem 检索诊断，原请求的表号与当前版本不同。报告保留全部参考数字并明确来源，不把外部参考混入本机测得结果。

## 3. K0-2 命令（供审阅后执行，本轮未调用模型）

### 共用环境

Reader 使用既有 `DEEPSEEK_BASE_URL / DEEPSEEK_MODEL / DEEPSEEK_API_KEY`；独立 Judge 使用 `JUDGE_BASE_URL / JUDGE_MODEL / JUDGE_API_KEY`，通过安全终端输入配置，不写入脚本或 Git。建议冻结同一个 Reader 与独立模型家族的 Judge，便于后续比较。

```bash
cd /media/data2/linsih/compose
source /media/data10/linsih/clash/terminal-cn2/env.sh >/dev/null 2>&1
export PYTHONPATH="$PWD:$PWD/.local/rerank-perf/ort-cuda12:$PWD/.local/t2-interpretation-20261214/deps:$PWD/.local/retrieval-components-20261213/eval-deps:$PWD/.local/memory-upgrade-20261215/sdk-deps${PYTHONPATH:+:$PYTHONPATH}"
export HARNESS_EMBEDDING_DEVICE=cuda
export HARNESS_RERANK_DEVICE=cuda
export HARNESS_EMBEDDING_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
export HARNESS_RERANK_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
bench_py=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
bench_sha=$(git rev-parse --short HEAD)
```

缓存已在服务器下载。另一台服务器需要下载时（仅公开 HTTP 数据，不调用 LLM）：

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflicts fetch memoryagentbench-cr
"$bench_py" -B -m evaluation.public_benchmarks.conflicts fetch stale
```

### 快速摸底档

CR 对 8 行均衡抽取 32 题（各 4 题），**32 次 Reader、0 次 Judge**。由于每题仍从完整对应 context 检索，首次仍需编码 4 份原文。

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflicts run memoryagentbench-cr \
  --max-questions 32 --max-calls 32 --timeout 90 \
  --output ".local/evaluation/k0-2-cr-quick-${bench_sha}"
```

STALE 选 4 个完整场景（T1/T2 各 2 个），**12 次 Reader + 4 次 Judge**：

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflicts run stale \
  --limit 4 --max-calls 12 --timeout 90 \
  --output ".local/evaluation/k0-2-stale-quick-${bench_sha}" && \
"$bench_py" -B -m evaluation.public_benchmarks.conflicts score stale \
  --max-calls 4 --timeout 90 \
  --output ".local/evaluation/k0-2-stale-quick-${bench_sha}"
```

### 完整档

CR **800 次 Reader、0 次 Judge**；外榜 262K 分项分别为 SH 100 题、MH 100 题。只想看论文 Table 10 涉及的 32/64/262K 时，可显式加 `--subset 32k/64k/262k`，改成 600 题（不可称全 800 题）。

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflicts run memoryagentbench-cr \
  --max-calls 800 --timeout 90 \
  --output ".local/evaluation/k0-2-cr-full-${bench_sha}"
```

STALE **1,200 次 Reader + 400 次联合 Judge**：

```bash
"$bench_py" -B -m evaluation.public_benchmarks.conflicts run stale \
  --max-calls 1200 --timeout 90 \
  --output ".local/evaluation/k0-2-stale-full-${bench_sha}" && \
"$bench_py" -B -m evaluation.public_benchmarks.conflicts score stale \
  --max-calls 400 --timeout 90 \
  --output ".local/evaluation/k0-2-stale-full-${bench_sha}"
```

两套全量合计 2,000 次 Reader + 400 次 Judge，逻辑调用数未含 SDK 网络重试。按 Reader 平均 5–15 秒、Judge 5–15 秒估算，串行模型时间约 3.3–10 小时，另加本地编码/重排时间；这是预算量级估计，不是本轮测得延迟。若 GPU 内存紧张，使用新输出目录改 `--batch-size 8`；不要在已冻结运行上静默改参数。

首次真实跑前可在上述 **run 命令**加 `--dry-run` 做 0 调用核验；原命令去掉该参数才会调用 Reader。中断后原 run/score 参数不变加 `--resume`；需重试失败时加 `--retry-failed`。失败未修复时 CLI 返回非零，因此联接的 `&& score` 不会自动启动；确认失败情况后可独立执行 score，失败题继续保留在分母。

## 4. 离线验收复现

```bash
"$bench_py" -B -m unittest discover -s tests -p 'test_conflict_benchmarks.py'
"$bench_py" -B -m unittest discover -s tests -p 'test_public_benchmarks.py'
"$bench_py" -B -m unittest discover -s tests -p 'test_memory_ablation.py'

"$bench_py" -B -m evaluation.public_benchmarks.conflicts run memoryagentbench-cr \
  --dry-run --output .local/evaluation/k0-1-memoryagentbench-cr-dry-run
"$bench_py" -B -m evaluation.public_benchmarks.conflicts run stale \
  --dry-run --output .local/evaluation/k0-1-stale-dry-run
```

首次真实数据验收：CR 8 行 / 800 题，分块 2,662 个（按 8 行计；不同 context 实际 4 份）；STALE 400 场景 / 1,200 题，分块 260,213 个。全部运行视图白名单与无损分块通过，dry-run 无需凭据、不构造编码器或模型、不访问网络。

本轮全量离线回归 1,005 项、0 失败/错误/跳过，耗时 1,311.744 秒；增补完成后最终相关回归 48 项（新增 19 项 + 既有公开基准/记忆适配回归 29 项）全部通过。两次计数存在重叠，不相加当作独立用例数。精确日志和机器摘要保留于 `.local/public-benchmarks/k0-full-tests.json`、`k0-related-tests-final.json`、`k0-1-acceptance.json`，不提交至 Git。
