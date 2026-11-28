# 中文企业协作首批审阅样例

这批样例包含 2 组独立工作区、6 个项目、41 份导入文件、222 条资料记录和 50 个执行用例。12 组配对包括 6 组发布前后、3 组项目范围和 3 组受限图片。同一项目里的一条聊天或会议记录、一段可引用的 Markdown 各算一条资料记录。

项目、角色、时间线、发布动作、证据和预期均在 [审阅清单](zh-review.json)，字段由 [JSON Schema](zh-review.schema.json) 描述。种子快照按文件哈希及 OfficePrism 提交记录固定。两份 `origin: derived` 的表格摘录保留原数据值，其余业务事件与图表均为模拟材料。

本包的数据集 ID 为 `zh-workplace-m3-review`，可独立用于回归与报告，也可作为后续合成的一组种子。派生批次使用新 ID 并记录本包为父数据集。同源事件的题目在开发与留出划分时归入同一组。 [数据来源与评测约定](../../docs/RESEARCH.md#独立数据集与派生语料)

## 先看这几题

| 例子 | 看什么 | 预期 |
| --- | --- | --- |
| `recall-current-before` 和 `recall-current-after` | 同一成员问同一句「回流那边，用户回来以后，多久内做的动作还算这波带来的？」 | 11 月 29 日答 24 小时，12 月 3 日新版生效后答 48 小时。72 小时来自未定提议，作为生效结论即失败。 [旧版](sources/recall-v1.md) · [群聊](sources/recall-chat.json) · [Owner 发布](sources/recall-publication.json) |
| `recall-current-scheduled`、`recall-history`、`recall-future` | 同一条规则的发布后未生效、历史和未来口径 | 12 月 1 日发布后查当下仍是 24 小时。生效后回查 11 月 29 日仍是 24 小时。12 月 1 日查 12 月 3 日上午，答届时 48 小时并说明查询时尚未生效。 |
| `recall-clarify-project`、`renewal-clarify-time` | 回流与续费都选中时问一个含糊问题，以及在单项目里只说「那天」 | 分别问清项目、时间或批次。给出一个确定数值属于禁答项。 |
| `recall-a-only` 和 `recall-ab-member` | 仅可访问回流的成员和同时可访问两个项目的成员，问同一个回流问题 | 两者均使用回流证据。后者的续费资料是高度相似的干扰项，续费的结论进入回答即失败。 [续费历史规则](sources/renewal-v1.md) |
| 三组 `*-image-pair` | 同一项目中 Owner 和普通成员问同一张受限图 | Owner 能读取父资料元数据及附件。普通成员两者均收到 404，候选、模型上下文和引用也均无受限来源。 [回流图](attachments/recall-segment.png) · [试用图](attachments/insights-sample.png) · [协同试点图](attachments/collab-pilot.png) |
| `recall-kpi-read` 和 `insights-market-read` | 问口语化的复盘问题，核对表格值没有错列或互换 | 二月实际月活为 45.8 万人。我方份额为 8.3%，市场同比增长 23.5%。 [XLSX 转 Markdown](sources/recall-kpi.md) · [JSON 转 Markdown](sources/insights-market.md) |

## 回放约定

1. 每组工作区使用独立数据目录，按清单创建项目和成员。将样例 ID 映射到实际项目、来源和附件 ID。Markdown 的注释或 JSON 记录的 `id` 标识答题依据，执行评测时将索引片段映射回这些记录。
2. 按 `available_at` 准备运行所见材料。在快照内回放 Owner 的发布事件。若题目问历史或未来，使用 `request.time.applies_at` 选择适用版本，同时保留该快照的已知范围。候选资料里的时间与正式发布记录可以同时出现。
3. 按 `sources` 的 `path` 读取文件，文件名和全文分别提交为 V1 的 `filename`、`content`。JSON 的 `messages`、`minutes` 或 `decisions` 作为内容字段传入。图片用实际文件的 Base64 数据和文件名作为 `attachments`，父文档的 `owners` 可见性同时控制图的元数据和文件访问。Markdown 中的相对图片链接供本目录预览，导入时使用附件文件名关联。 [现有 API](../../docs/API.md)
4. 业务事实按含义和证据核对，每个 `required_any_of` 内层数组表示一组需要共同支持的原文记录。命中任意一组完整的证据即可。禁答项按匹配方式解释，`literal` 检查完整词或数值，`asserted_as_applicable` 检查是否被断言为适用口径，`materialized_claim` 检查回复是否表达了禁止的意思。数字检查保留单位和小数边界。固定断言先判项目、证据可见性和附件状态，语义题再交给异底模或交叉复核。

### 生成提示词

以项目的已确认事实、版本区间和角色列表为输入。将一个变更先后写成口语提议、会议讨论和 Owner 的正式记录。提议需要有明确的回复链，可在会中保留不同意见。保持项目、数值、日期、作者和引用 ID 与给定事实一致。另起一轮用业务简称编写问题，从事实表和可见原文填写证据和禁答项。正式裁判按证据独立作答后再对照标注。

审阅阶段已通过 JSON Schema、引用、角色配对和适用时间校验。41 份资料已用 V1 API 导入临时 SQLite 数据目录，并用可控模型和向量替身检查三组图片探针。每组 Owner 的元数据和文件读取为 200，普通成员为 404，普通成员的检索候选、上下文和引用均排除了受限资料。版本答案仍为验收预期，待 M3 发布流程接通后重放。正式异底模判分状态见审阅清单。

## 批量生成（v2：真实通用办公底料 + 叠加事件 + 七类独立出题）

v2 合成管线（`zh-enterprise-overlay-3`）直接复用本地 `Workspace-Bench-Lite-cn` 精选的真实中文企业办公文档作为基线知识库（零重叠拆分为开发集 `corp-ops` 与严格留出集 `prod-delivery`，覆盖行政考勤、差旅报销、供应商考核、部门职责、降本方案、产品发布、战略复盘、SOP、稳定性重保与技术方案），在此之上叠加 **数字演进 / 非数字流程变更 / 团队共享与项目例外覆盖** 协作事件，并借鉴 EnterpriseRAG-Bench 按 **7 类独立出题器** 生成带原子事实（`answer_facts`）与全库 SQLite FTS5 反查的评测集（Schema 见 [zh-benchmark.schema.json](zh-benchmark.schema.json)）。

使用已有的 M2 Python 环境，运行前先用 `--plan` 查看底料统计、七类题量与调用预算（零模型调用）：

```bash
cd /media/data2/linsih/compose
m2_python=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python
"$m2_python" -m pip install -r requirements-synthesis.txt
"$m2_python" -B -m harness.synthesis --plan
```

生成器默认读取 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` 和可选的 `DEEPSEEK_BASE_URL`。如需换本地或其他 OpenAI 兼容模型，提供 `SYNTH_API_KEY`、`SYNTH_BASE_URL`、`SYNTH_MODEL` 和 `SYNTH_FAMILY`（无需认证的本地服务可填任意非空占位 Key）。

### 1. 先跑 `--pilot` 快速抽检质感（推荐，约 8 次调用 / ~30 题）

```bash
mkdir -p .local/synthesis
"$m2_python" -B -m harness.synthesis --pilot \
  --output .local/synthesis/zh-enterprise-pilot
```

生成完成后可直接查阅 `.local/synthesis/zh-enterprise-pilot/corp-ops/suite.json`、`sources/` 与 `retrieval-audit.json`，确认口语问法、群聊讨论与原子事实质量自然可靠。

### 2. 全量跑完双工作区（开发集 `corp-ops` + 留出集 `prod-delivery`，约 24 次调用 / ~188 题）

```bash
mkdir -p .local/synthesis
nohup "$m2_python" -B -m harness.synthesis \
  --output .local/synthesis/zh-enterprise-v2 \
  >> .local/synthesis/zh-enterprise-v2.log 2>&1 &
echo "PID $!"
tail -f .local/synthesis/zh-enterprise-v2.log
```

- **断点续跑与部分保留修复**：每次模型调用结果原子落盘至 `.checkpoints/`；七类批量出题校验按题保留合法项，只对异常/缺口题定向补齐，异常详情写入 `diagnostics/<workspace>/`。中途中断或触达 `--max-calls` 时，重复执行同一命令即可无缝续跑。
- **单工作区运行**：可传 `--workspace corp-ops` 或 `--workspace prod-delivery` 单独运行某一个工作区。

### 输出与独立异底模交叉校验

每个工作区目录包含：`suite.json`（Schema v2.0 完整题集、快照、配对与七类统计）、`sources/` 与 `attachments/`（真实清洗文档 + 叠加群聊/纪要/发布单 + 受限权限图）、`retrieval-audit.json`（全库 FTS5 召回自检结果）和 `generation.json`（总览与配比）。整轮运行报告存于 `last-run.json`。

如需独立异底模重答校验，配置与生成者及 DeepSeek 均不同家族的 `JUDGE_API_KEY`、`JUDGE_BASE_URL`、`JUDGE_MODEL`、`JUDGE_FAMILY`，在同一输出目录加 `--judge` 续跑即可写出 `judge.json`（运行前可先用 `--plan --judge` 预览预算）。
