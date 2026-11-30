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

## V4 v2 写侧验收

配置 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` 和本地模型缓存后，在仓库根目录运行：

```bash
"$m5_python" -B -m evaluation.m5_mixed.write_acceptance
```

入口固定使用 v2 Dev 的四份指定样本，以文本提交综合文档，以保留原始记录 ID 的 JSON 提交两场会议及 90 条群消息。每次创建独立 SQLite 工作区，通过正式容器 API 入队并启动 `worker --qa-index`。Worker 完成之后再加载 Dev 金标。输出默认写入 `.local/mixed-ingestion-verification/v2-dev-real-eval.{md,json}`，每次运行的报告与 Worker 日志分别保存在当次目录。

专项事实准确率的分母是已投影的专项事实记录，召回率的分母是全部专项事实记录。正确跨度按同一记录内的有效字符位置合并。共享事实单列，容器的候选范围沿用冻结输入。检索用原文片段分别探测正确项目和旁项目，区分索引范围错误和语义误投。耗时包含排队，慢路径按输入单位统计，调用数按逻辑批次统计。
