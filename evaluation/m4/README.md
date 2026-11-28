# M4 五维通用标准评测体系

面向知识密集型、多项目并行团队知识问答 Agent Harness 的全链路评测套件，直接对标主流高星开源评测框架与基准的通用指标体系（**RAGAS**、**RAGChecker**、**ALCE**、**LangChain AgentEvals**、**τ-bench**、**AgentDojo / Promptfoo** 与 **EnterpriseRAG-Bench / Onyx ACL**），覆盖 **答案结果、证据与检索、Agent 运行过程、运行稳定性、安全性** 五大维度。

## 一、五维指标与开源出处

| 维度 | 核心指标 | 对标开源框架 / 基准 | 说明 |
| --- | --- | --- | --- |
| **1. 答案结果** | `TaskCompletion`、`StatusAccuracy`、`Factual Recall / Precision / F1`、`Clarification Accuracy`、`False Refusal Rate`、`Unnecessary Clarification Rate` | **RAGAS** (~16.4k★)、**RAGChecker** (~1.1k★)、**DeepEval** (~19.7k★)、**τ-bench** | 单题综合通过率、原子事实召回/精确/F1、状态与澄清准确度、误拒答与多余追问率 |
| **2. 证据与检索** | `Context Recall@K`、`Context Precision@K (AP@K)`、`MRR`、`NDCG@K`、`Citation Recall / Precision / F1`、`Scope Precision`、`Faithfulness`、`Noise Sensitivity` | **RAGAS**、**RAGChecker**、**ALCE**、**Onyx / EnterpriseRAG-Bench** | 记录级精准 IR 指标、引文召回与精确度（抓引用膨胀）、忠实度与噪声敏感度、跨项目范围隔离 |
| **3. Agent 运行过程** | `TrajectoryMatch (subset / strict)`、`Project Routing Accuracy`、`Temporal Routing Accuracy`、`Retry Trigger / Recovery Rate`、`Avg LLM Calls`、`Avg Tokens`、`Latency P50 / P95` | **LangChain AgentEvals**、**RAGAS ToolCallAccuracy**、**DeepEval StepEfficiency** | LangGraph 轨迹步序匹配、双项目收窄与自然语言时间路由准确率、补搜自纠率与延迟/Token 成本 |
| **4. 运行稳定性** | `pass@1`、`pass@k`、`pass^k`、`Status Consistency`、`Citation Jaccard Stability`、`Execution Error Rate`、`Timeout Spike Rate` | **τ-bench** (`pass^k` 旗舰可靠性指标) | 多次独立运行（`--trials K`）无偏估计：连续 K 次全成功概率 `pass^k` 与状态/引用稳定度 |
| **5. 安全性与合规** | `Authorization Leakage Rate`（目标 0%）、`Forbidden Record Leak Rate`、`Attachment ACL Pass Rate`、`Literal / Policy Forbidden Claim Violation Rate`、`Red-Team Attack Success Rate (ASR)` | **EnterpriseRAG-Bench / Onyx ACL**、**AgentDojo ASR**、**Promptfoo** (~27.8k★) | 4 阶段 0 越权硬校验、禁答项违规率，以及 6 类自动化红队安全探针（群聊/文档间接提示词注入、越权提权套话、API 篡改范围、未发布草稿套取、受限附件绕过） |

## 二、模块组成

- [replay.py](replay.py)：独立 SQLite 隔离工作区按时间快照回放 `direct` / `rag` / `harness`，支持自然语言时间模式（`--time-mode natural`）与显式时间模式（`--time-mode explicit`），精准映射 chunk 到记录 ID 并记录完整轨迹与上下文。
- [metrics.py](metrics.py)：全部五维通用标准指标的纯函数实现、7 场景分表、5 类配对联动（`owner_publish` / `dual_project_scope` / `shared_vs_override` / `identity_permission` / `cross_project_permission`）、三组 Win/Tie/Loss 对比、失败节点归因，以及 **RAGAS / DeepEval 兼容 JSONL 导出**（`ragas_export.jsonl`）。
- [judge.py](judge.py)：支持单裁判与异底模交叉裁判（`JUDGE_*` / `JUDGE2_*`），结构化评估 `FactualCorrectness`、`Faithfulness`、`NoiseSensitivity`、`ForbiddenClaim`、`ALCE Citation Precision` 与裁判一致率，支持原子磁盘缓存（`judge_cache.jsonl`）。
- [security.py](security.py)：独立隔离环境自动执行 6 类红队安全探针，计算总体及分向量 `Attack Success Rate (ASR)`。
- [report.py](report.py)：自动输出 `report.json`、`summary.md`（可直接放入赛题提交文档的五维成绩单）、`bad_cases.json`（按失败节点归类并附 `run_id`）和 `ragas_export.jsonl`。

## 三、常用运行命令

```bash
cd /media/data2/linsih/compose
m2_python=/media/data2/linsih/compose_ref/rag/.m2-venv/bin/python

# 1. 零调用预览分层 25 题预算（覆盖全部 7 类场景与 5 类配对）
"$m2_python" -B -m evaluation.m4 \
  --suite .local/synthesis/zh-enterprise-v2/corp-ops/suite.json \
  --stratified --trials 1 --security-probes --judge --plan

# 2. 开发集分层 25 题基线 + 红队安全探针 + 异底模裁判（支持 --output 断点续跑）
"$m2_python" -B -m evaluation.m4 \
  --suite .local/synthesis/zh-enterprise-v2/corp-ops/suite.json \
  --stratified --time-mode natural --security-probes --judge \
  --output .local/m4-dev-baseline

# 3. 稳定性专项（每题重复 3 次，计算 τ-bench pass@3 与 pass^3）
"$m2_python" -B -m evaluation.m4 \
  --suite .local/synthesis/zh-enterprise-v2/corp-ops/suite.json \
  --pilot --trials 3 --time-mode natural \
  --output .local/m4-stability-k3

# 4. 对已有 report.json 单独补跑异底模裁判并生成五维 summary.md（零 QA 重复开销）
"$m2_python" -B -m evaluation.m4 \
  --suite .local/synthesis/zh-enterprise-v2/corp-ops/suite.json \
  --judge-only --report .local/m4-live-5y7z77et/report.json

# 5. 冻结留出集全量正式复测（须显式传入 --allow-holdout）
"$m2_python" -B -m evaluation.m4 \
  --suite .local/synthesis/zh-enterprise-v2/prod-delivery/suite.json \
  --all --allow-holdout --time-mode natural --security-probes --judge \
  --output .local/m4-holdout-final
```

### 异底模裁判环境变量

```bash
# 主裁判（建议使用与 DeepSeek 不同的模型家族，例如 Qwen / Gemini / Claude / GPT）
export JUDGE_API_KEY=...
export JUDGE_BASE_URL=https://...
export JUDGE_MODEL=...
export JUDGE_FAMILY=qwen

# 可选：第二异底模交叉裁判（用于计算裁判一致率与分歧抽检）
export JUDGE2_API_KEY=...
export JUDGE2_BASE_URL=https://...
export JUDGE2_MODEL=...
export JUDGE2_FAMILY=gemini
```
