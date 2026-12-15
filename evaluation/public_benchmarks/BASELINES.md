# 原始基线与冻结口径

冻结日期：2026-12-14，标识：`upstream-baselines-20261214-v1`。机器可读定义见 [baselines.lock.json](baselines.lock.json)，数据和代码来源沿用现有版本锁。本轮只核对原始方法、保留公开参考成绩和当前组件代码快照，没有运行新的付费实验。

## 原始 bench 的基线是什么

| 任务 | 原始参考方法 | 已核实的公开结果 | 我们的解释 |
| --- | --- | --- | --- |
| DuRetrieval | 全库检索，比较不同编码模型；以 nDCG@10 等 IR 指标评价 | C-MTEB 历史表中旧 `bge-small-zh` 为 77.89；这不是 `bge-small-zh-v1.5` | 没有统一固定的“DuRetrieval 基线分数”。当前模型需在同一套完整数据上实测，不用旧模型数字或检索类别均分代替 |
| LongMemEval_S | 全历史直接读取；另有平面检索后读取及 Chain-of-Note 等对照 | GPT-4o 全历史直接读取 60.6%；加入 Chain-of-Note 为 64.0% | 这是原论文 Figure 3(b) 的 S 成绩，不能当成我们的 DeepSeek 基线 |
| LongMemEval Oracle | 只把证据会话给 Reader | 同表 GPT-4o 直接读取 87.0%；Chain-of-Note 92.4% | 单独用于诊断读取能力，不能把证据筛选后的结果混报为 S |
| τ 系列 | 原生 `llm_agent` 依据域策略与工具，与模拟用户交互，按真实环境状态验收 | 未核实当前固定 2.0/text-v1、English/retail 同配置的公开基线数值 | 固定参考实现和配置后实测；旧 τ²/1.x 榜单不替换为当前版本成绩 |
| Harness² | 固定底模在原生 OpenCode/Codex Harness 中执行；再与改进、记忆和多次尝试比较 | 论文 JobBench 的 34 题测试集上，Gemini 3.5 Flash＋OpenCode：Base 31.5±1.1，单步 Harness² 36.0±2.3 | 是 3 个独立任务流的加权产物评分，不是通过率，也不是我们的本地结果 |

公开结果来源：[C-MTEB 固定版本表](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/C_MTEB/README.md#21-retrieval) · [LongMemEval Figure 3](https://arxiv.org/html/2410.10813v2#S3.F3) · [τ 当前版本说明](https://github.com/sierra-research/tau2-bench/blob/d92229001ad574251e4696545abcae1e74c3edaf/docs/running-the-benchmark.md) · [Harness² Table 2](https://arxiv.org/html/2610.14224v1#S3.T2)。

## 先冻结哪些原始条件

- **数据**：DuRetrieval 原始 dev 的 2000 问题与全部 100001 文档；LongMemEval_S 的原始 500 题，Oracle 独立；τ 固定 text-v1 的 English/retail 50 题。完整发布矩阵与所选单域分开报告。
- **方法**：纯 dense 作为当前检索锚点，不加重排、混合检索或 ANN；LongMemEval 先对照全历史读取与原始 flat retrieval；τ 使用原生参考 Agent；Harness² 的 Base 不带跨任务记忆或自动改进。
- **模型**：原论文/源码模型明确记录；本机替换 Reader、编码模型、裁判或执行器后另立配置，不能把替换版本称为原论文精确复现。
- **指标**：保留原任务的答案或产物评分，工具任务检查真实状态。长期记忆的官方 retrieval 指标排除 30 道拒答题，QA 正确率仍保留这些题。
- **证据**：代码、依赖、数据校验、模型权重和运行条件留快照；公开参考值、本机实测值、未运行值分开保存。未运行值保持 `null`，不能填 0 或复制论文成绩。

LongMemEval 原仓库的平面检索包含 BM25、Contriever、Stella V5 1.5B 和 gte-Qwen2-7B，可选 turn/session 粒度。本轮冻结其方法家族和原始来源；具体复现采用哪一个 dense 模型、Top-K 与读取预算仍需单独选定，不宣称这些选择已经运行。

## τ 原始配置与前一轮 dry-run 的区别

当前固定源码的发布配置为：Agent `gpt-4.1-2025-04-14`，用户模拟器 `openai/gpt-5.5`、low reasoning，通信检查 `gpt-5.5`，NL-assertion 检查 `gpt-5.4-mini-2026-03-17`；seed 300、一次 trial、最大 200 步、10 次错误。需要重复运行可靠性时另行冻结 trials，不从一次运行推导多次均成功的分数。

前一轮包装器的两题 dry-run 显式换了模型，并设置了 100 步、3 次错误，只能证明环境和入口可用。原始基线应从固定的原生 CLI/配置启动，或在明确适配配置下复测；不把那次 dry-run 当成原始方法已复现。

## 本机冻结状态

当前 `BAAI/bge-small-zh-v1.5` 的 ONNX 导出与 tokenizer 来自固定模型快照，权重哈希与现有评测代码、配置一起留存。代码冻结副本位于本机 `.local/public-benchmarks-20261214/baseline-freeze-v1`，后续修改工作目录不会覆盖该副本。

本机实际已有的仅是 3 题全库检索冒烟：nDCG@10 0.8424、Recall@100 1.0；不与上面完整公开结果直接比较。LongMemEval 与 τ 仍没有本机实际模型任务分数；Harness² 只有对照统计入口，完整改进机制未引入。

下一步先绑定可用的 Reader/裁判/模拟用户和预算，再在固定数据上跑本机原始方法基线。用 DeepSeek 作为后续实验底模时，应让基线与改进组都使用相同 DeepSeek；论文中的 GPT/Gemini 数字只提供外部参照。
