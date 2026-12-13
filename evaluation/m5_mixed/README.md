# M5 同源混杂基准

## 数据与评分契约

目标规模为 22 场跨项目会议、12 份综合文档、4 条协同群聊共 360 条消息。10 条完整事件链分入开发与留出集合，目标为 110 个 Dev 和 40 个 Holdout 检查点。检查点包括 80 个写侧与事件判定、60 个问答、10 个投递。同一来源包含多个项目在预算、报销、审批等领域的相似术语，也包含普通讨论、提议、规则冲突、改期和撤回。

| 产物 | 内容与消费者 |
| --- | --- |
| `<split>/containers/` | UTF-8 原始会议、文档和群聊材料。模型使用原文，`byte_start` 与 `byte_end` 是程序计算的半开区间。 |
| `<split>/runtime.json` | 运行方可见的项目和成员、容器级来源权限、记录锚点、输入事件和检查点请求。以 `chain_id` 和时间重建当时可见输入。 |
| `<split>/gold.json` | 评分方使用的逐记录归属、类型、事项标识、检查点所允许的范围、要求与禁止出现的证据、事实和预期状态。 |
| `manifest.json` | 两个分片及逐文件 SHA-256、总清单 SHA-256 与生成配置。加载 Dev 只读取和校验 Dev 文件。Holdout 单独显式开启。 |

三阶段的模型调用负责生成情境计划、正文和问题。程序负责稳定 ID、坐标与时间校验。质量门禁核验结构和时间完整性、可定位的原文证据、跨模型家族复核，以及最终逐文件冻结。每个分片的 `quality-audit.json` 保存种子来源、原文引文和独立审阅结果。拟议内容和正式发布的区别须保留在原始事件及 Gold 中。结构化的预期状态或动作供后续验证。现有 V3 数据路径、M0–M4 执行入口与测试均继续使用原契约。

## 三组痛点复现

| 模式 | 比较口径 |
| --- | --- |
| `direct` | 使用同一问答底模和当前问题直接回答。 |
| `raw_rag` | 对授权可读的整份混合来源切块并检索，群聊只重放当时的消息前缀。 |
| `old_harness` | 固定提交 `e8da362` 的问答编排及原检索逻辑。兼容壳使用发问者当前项目权限和原容器绑定推导粗范围。另记录原生入口省略范围时的响应。 |

三组读同一冻结分片和事件快照。旧版整份资料检索的访问判断保守按整份权限处理，可以如实记录它不能处理混合权限材料的情况。金标用于评分；不会作为检索输入或兼容范围。写侧与投递缺失用能力缺口表示，问答入口失败、模型/供应商失败、答错和禁用证据命中分别统计。旧系统报告保留真实输出，定向比较不预设哪组必须失败。

## 运行

在同一终端配置问答模型 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` 及可选的 `DEEPSEEK_BASE_URL`。默认用该系列配置合成，也可单独配置 `SYNTH_*`。如果 DeepSeek 经代理访问，为合成显式指定 `SYNTH_FAMILY=deepseek`。另配置异模型家族的 `JUDGE_API_KEY`、`JUDGE_BASE_URL`、`JUDGE_MODEL`。正式合成需要独立模型做质量门禁，评测加 `--judge` 时也需要异模型家族。

```bash
cd /media/data2/linsih/compose
m5_python=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
export HARNESS_EMBEDDING_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
export HARNESS_RERANK_CACHE="$HARNESS_EMBEDDING_CACHE"
unset HARNESS_DISABLE_RERANK

"$m5_python" -B -m harness.synthesis.v4_mixed --plan
"$m5_python" -B -m harness.synthesis.v4_mixed --workers 4
"$m5_python" -B -m evaluation.m5_mixed --pilot --plan
"$m5_python" -B -m evaluation.m5_mixed --pilot --judge --output .local/evaluation/m5-mixed-dev
"$m5_python" -B -m evaluation.m5_mixed --all --judge --output .local/evaluation/m5-mixed-dev
```

生成默认落到 `.local/synthesis/corp-ops-v4-mixed`，冻结前可用相同命令从同级检查点目录恢复。名义预算为 168 次调用，含独立复核。校正和传输重试可能增加实际调用。重新使用同一评测输出目录可续跑。Holdout 在冻结切分后留作验收，调用形式为 `--split holdout --allow-holdout --all`，输出到独立目录。

## 记录问答的 Dev 与盲测回放

使用已配置的 DeepSeek 与独立裁判，在仓库根目录运行。两组结果各写入一个目录。盲测需要显式传入 `--allow-holdout`，原文与金标从所选分片加载。问答使用与 Chat 对接的 `evidence_mode: "records"`。

```bash
m5_python=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
export HARNESS_EMBEDDING_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
export HARNESS_RERANK_CACHE="$HARNESS_EMBEDDING_CACHE"
unset HARNESS_DISABLE_RERANK

"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 \
  --split dev --current-only --all --evidence-mode records --judge \
  --timeout 60 --judge-timeout 70 --output .local/evaluation/m5-v2-records-dev

"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 \
  --split holdout --allow-holdout --current-only --all --evidence-mode records --judge \
  --timeout 60 --judge-timeout 70 --output .local/evaluation/m5-v2-records-holdout
```

报告中的 `verified_task_pass` 用于历史基准对照。它要求命中指定出处和预期状态，正文也须覆盖金标列出的每项事实。判断 Chat 是否符合事实型助手的目标，还应结合 `judge.faithfulness`、`judge.citation_support_precision` 及少量原文复核，检查关键结论是否有出处、是否直接回答了实际问题。资料相互冲突时，助手应交代来源和时间。缺少证据时，应先提供可核对的部分，再指出具体缺项。是否已执行或生效，以记录能支持的表述为准。选择新改动时使用 Dev，留出结果用于独立验收。

## 冻结留出复测结果（2026-12-13）

本轮仅运行当前 Harness 的 `records` 模式，40 个检查点全部处理完：17 个问答、20 个写侧、3 个投递。其中 2 项定时投递明确为 `not_supported`，不是通过。生成模型为 `deepseek-flash`，独立裁判为 `gpt-5.6-sol`；17/17 问答均完成裁判，裁判错误 0，问答供应商失败 0。本地 BGE 编码与 BGE 重排沿用生产提供方，17 次重排均实际使用 CUDA。

| 指标 | 本轮 Holdout | 较早记录问答 Dev |
| --- | ---: | ---: |
| 检查点处理 | 40/40 | 110/110 |
| 问答状态正确 | 15/17 | 38/43 |
| 确定性问答通过 | 12/17（70.6%） | 28/43（65.1%） |
| 独立裁判语义通过 | 13/17 | 未运行 |
| 确定性与独立裁判共同通过 | 12/17 | 未测，不能记为 28/43 |
| 写侧状态 / 完整检查 | 19/20、16/20 | 56/60、32/60 |
| 事项续接 | 10/13 | 18/43 |
| 群投递 / 不支持的定时投递 | 1/1、2 项 | 2/3、4 项 |

Dev 是开发评测集，没有进行模型参数训练。该 Dev 和本轮使用同一冻结资料包的不同事件链，但源码指纹不同；历史留出裁判为 `gpt-5.6-luna`，本轮改为 `gpt-5.6-sol`，不能把历史与本轮分数视为同条件因果比较。已有留出曾在旧实现上使用，本次是复测，不是从未使用的新盲测。

本轮最终作答上下文与引用的旁项目混入均为 0/17；项目探测阶段仍有 11/17，2/17 最终上下文含该题禁用的提议记录，禁用引用为 0/17。这些证据适用性指标与资源 ACL 越权分开解释。问答平均 6.66 秒，P50 6.33 秒、P95 9.53 秒，不含裁判及整轮摄入；45 个冻结文件前后哈希一致。

5 个严格问答失败分别涉及：答案正确但上下文带入禁用提议、群聊事件结论遗漏、缺证时作出额外推断、冲突与候选流程遗漏、跨来源回答与引用不完整。写侧有 1 个分类检查失败，3 个事项关联检查失败，合计 4 个完整检查点未通过。保留原始判分，没有针对留出结果修改 Prompt、Gold 或评分。

[可提交的脱敏汇总与失败编号](results/2026-12-13-holdout-summary.json)不包含密钥、原文或金标答案。完整运行报告、原始轨迹、启动及完整性检查留在本机 `.local/evaluation/m5-v2-records-holdout-20261213-retest/`，不整体提交。复跑应指定新的独立输出目录，避免复用旧检查点来冒充新运行。

当前 Harness 报告同时按原文记录统计正式检索各阶段的证据覆盖。`initial_recall` 为 FTS 与向量候选的并集，`shortlist` 为融合后交给重排的候选，`pre_rerank_top` 与 `post_rerank_top` 在相同 K 下比较，`selected_evidence` 为检索节点输出，`answer_context` 为实际提交给回答模型的证据。阶段覆盖率取命中比例最高的一组备选证据，完整命中要求该组全部出现。项目探测独立计数。没有正式检索或没有必需证据的题不进入相应分母。报告也保留答复运行的 `timings_ms`。

## V4 v2 写侧验收

配置 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` 和本地模型缓存后，在仓库根目录运行：

```bash
"$m5_python" -B -m evaluation.m5_mixed.write_acceptance
```

入口固定使用 v2 Dev 的四份指定样本，以文本提交综合文档，以保留原始记录 ID 的 JSON 提交两场会议及 90 条群消息。每次创建独立 SQLite 工作区，通过正式容器 API 入队并启动 `worker --qa-index`。Worker 完成之后再加载 Dev 金标。输出默认写入 `.local/mixed-ingestion-verification/v2-dev-real-eval.{md,json}`，每次运行的报告与 Worker 日志分别保存在当次目录。

专项事实准确率的分母是已投影的专项事实记录，召回率的分母是全部专项事实记录。正确跨度按同一记录内的有效字符位置合并。共享事实单列，容器的候选范围沿用冻结输入。检索用原文片段分别探测正确项目和旁项目，区分索引范围错误和语义误投。耗时包含排队，慢路径按输入单位统计，调用数按逻辑批次统计。

## Step 2B 四组正式对照

使用前面的本地模型缓存和模型凭据。在仓库根目录运行：

```bash
"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 --split dev \
  --include-current --all --judge --timeout 60 \
  --output .local/evaluation/m5-v2-dev-step2b
```

`--include-current` 纳入当前 Harness，同时沿用提交 `e8da362` 的三组旧基线。v2 Dev 共有 43 个问答、60 个写侧和 7 个投递检查点，四组共 440 条结果。加 `--plan` 可先检查数据和任务数。中断后用相同命令续跑，已落盘的检查点会复用。报告记录冻结集指纹、当前源码指纹及提示词版本。

新版通过 `POST /containers`、生产 Worker 的处理服务、免勾选 `POST /qa/ask` 和收件箱回放。各事件链使用独立工作区。群聊只提交当时可见的原文前缀，前缀扩展后撤下旧投影。启用授权的 shared 归属候选，保留冻结资料的原始阅读名单，以冻结群聊阅读名单作为群受众。仅评分端读取金标。

问答继续按最终生成上下文、引用、状态和独立裁判打分。检索候选和用于收敛项目的上下文另行报告。写侧分别统计分类与归属状态、当前阶段可完整验证的检查点及事项归并等能力缺口。三条群投递实测固定提示与站内交付，四条定时投递标记为未支持。

## Step 2C 只复测当前 Harness

沿用冻结的 v2 Dev 和 Step 2B 的问答判分。使用相同的 DeepSeek、独立裁判和本地模型缓存，在仓库根目录运行下列命令。

```bash
"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 --split dev \
  --current-only --all --judge --timeout 60 --judge-timeout 70 \
  --output .local/evaluation/m5-v2-dev-step2c
```

`--current-only` 运行 43 个问答、60 个写侧和 7 个投递检查点。可追加 `--plan` 核对任务数。评测复用实际事项 Worker 的 SQLite 结果，按原文跨度核对归并、错并、拆散，以及实际记录的 `observe_change` 动作。群聊前缀扩展时保留相同原文、时间、项目和归属类型的已处理事件结果。四条定时投递继续标为未支持。

复测输出使用独立目录。以相同命令重跑可复用已有的问答和已完成裁判，恢复失败的评判。单次运行也会在主回放完成后补试一次暂时不可用或输出仍无效的裁判。只有所有裁判调用正常结束时报告才会标为 `completed`。

## Step 2D 两阶段检索与事项归并复测

沿用 Step 2C 的 Dev 冻结集、底模、裁判和缓存配置。问答严格判分继续检查最后的生成上下文、引用、状态和独立裁判。回放将项目探测、锁定后的检索候选、生成上下文和引用分别记录，便于定位阶段性差异。

```bash
"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 --split dev \
  --current-only --all --judge --timeout 60 --judge-timeout 70 \
  --output .local/evaluation/m5-v2-dev-step2d
```

## Dev 按事件链调试

`--chain` 可重复传，支持一到两条 Dev 事件链。单用 `--chain` 时按原时间顺序运行所选链的全部检查点。结合 `--pilot` 时，从所选链抽取覆盖各题型的检查点。`--plan` 可核对实际选择，`run.json` 记录链 ID，续跑时校验链范围一致。

```bash
"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 --split dev --current-only \
  --chain mixed-05 --chain mixed-06 --timeout 60 \
  --output .local/evaluation/m5-v2-dev-shared-step1
```

这两条链共 30 个检查点，其中 12 道问答和 16 个写侧检查。用确定性结果检查回答上下文串台和专项事实是否仍索引到正确项目，语义裁判可用 `--judge` 另行启用。

复测项目选择时可只留 `--chain mixed-06`，使用新的输出目录。检查流程问题能否锁定项目并进入第二阶段检索，同时确认真正含糊的问题仍会澄清，回答上下文维持零串台。问题所需原文缺失时，从相应写侧检查点核对该记录是否已经索引。

## 逐段引用专项复测

这组复测包含 v19 中所需证据已进入生成上下文、但严格评分失利的 10 道题，以及原本通过的 5 道对照题。10 道里有 5 道只差引用，对照覆盖拍板、共享规范、群投递问答、项目澄清和多源组合。沿用冻结 Dev、模型及评分，使用已配置 DeepSeek 和异底模裁判的终端运行。

```bash
cd /media/data2/linsih/compose
m5_python=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
export HARNESS_EMBEDDING_CACHE=/media/data2/linsih/compose_ref/rag/m2-runtime/models
export HARNESS_RERANK_CACHE="$HARNESS_EMBEDDING_CACHE"
unset HARNESS_DISABLE_RERANK

"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 --split dev \
  --current-only --judge --timeout 60 --judge-timeout 70 \
  --checkpoint mixed-01-qa-01 --checkpoint mixed-02-qa-01 \
  --checkpoint mixed-02-qa-02 --checkpoint mixed-02-qa-06 \
  --checkpoint mixed-03-qa-02 --checkpoint mixed-03-qa-03 \
  --checkpoint mixed-03-qa-04 --checkpoint mixed-04-qa-03 \
  --checkpoint mixed-04-qa-05 --checkpoint mixed-05-qa-06 \
  --checkpoint mixed-01-qa-05 --checkpoint mixed-01-qa-06 \
  --checkpoint mixed-03-qa-01 --checkpoint mixed-06-qa-04 \
  --checkpoint mixed-07-qa-04 \
  --output .local/evaluation/m5-v2-dev-v20-citations-15
```

`--checkpoint` 仅用于 Dev，可重复传参。加 `--plan` 可离线确认待跑题目。报告中的 `run.answer_parts` 记录每段答案的引用及对应的原文记录 ID，可结合生成上下文、严格门禁和裁判结果区分漏引与答错。按指定题目重跑仍经过正常的数据接入和检索流程。

引用复核参考本地 RAGFlow 快照 `70ed4c9` 的 `internal/agentic_rag/evidence_registry.go`，引用 ID 始终解析到本轮实际交给模型的证据。Team Pulse 保留原有引用协议。多段回答或同轮有其他适用证据时，最多增加一次复核，用来补齐直接所问的细节、移除无关文字并修正引用。复核保留状态、项目适用范围和已引用的权威依据。

运行下面的命令可单独回放 5 道兼有引用和内容或状态问题的 Dev 题。它们沿用冻结数据及正式判分。评测中涉及会议拍板的题同时重走写侧归属、Owner 身份核验和读侧状态判断。

```bash
"$m5_python" -B -m evaluation.m5_mixed \
  --dataset .local/synthesis/corp-ops-v4-mixed-v2 --split dev \
  --current-only --judge --timeout 60 --judge-timeout 70 \
  --checkpoint mixed-01-qa-01 --checkpoint mixed-02-qa-02 \
  --checkpoint mixed-03-qa-02 --checkpoint mixed-03-qa-03 \
  --checkpoint mixed-05-qa-06 \
  --output .local/evaluation/m5-v2-dev-v21-followup-5
```
