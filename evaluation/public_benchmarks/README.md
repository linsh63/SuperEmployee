# 公开评测入口

本目录接入公开原始任务，数据只写入 `.local` 的隔离目录，不修改业务库、飞书或前端。当前具备数据获取、固定抽样、组件基线、独立评分、断点续跑和成对比较入口。运行环境检查与 Mock 测试不等于模型能力成绩。

原始方法、公开参考成绩与冻结口径见[基线说明](BASELINES.md)和[机器可读基线锁](baselines.lock.json)。本机未运行的分数保持为空，不复制公开数字当作本机成绩。

已完成的 [v0 Dev 结果汇总](results/v0-dev-20261215-summary.json)：DuRetrieval 1000 题、LongMemEval_S 250 题，均为原始数据的内部开发子集，不是完整公开榜单或完整 Chat 成绩。该新结果单独留存，原始冻结基线锁不回写。细分表现、离线理想排序诊断及适配限制见本机调研记录。

| 入口 | 本轮范围 | 尚未代表的能力 |
| --- | --- | --- |
| DuRetrieval | 原始完整语料上的 dense 精确检索，可选用生产重排提供器；官方 qrels 与 `pytrec_eval` 计分 | 生产混合检索、组织权限或 Qdrant ANN 的完整成绩 |
| LongMemEval_S | 原始英文历史、时间顺序、历史检索基线、Reader、独立评分；可接其他记忆实现 | 已完成团队记忆设计或偏好学习 |
| LongMemEval Oracle | 仅相关会话的独立诊断入口 | S/M 的检索难度与分数 |
| τ 系列 | 固定仓库 2.0.0 的 text-v1、retail、English 环境，使用上游 `llm_agent` 作为参考基线；默认只 dry-run | SuperEmployee 的工具执行适配；它目前明确为 `not_supported` |
| Harness² 对照 | 同题成对统计收益、退化与调用总量 | 已接入自动改进、已完整复现论文或已保证等预算 |

新执行器接入 τ 后，继续使用相同原始工具环境与评分器比较。Mem0、Ragas 及自动改进实现不因评测入口存在而自动安装或生效。原有业务 Dev/留出集保留，继续承担项目权限、知识状态、写入和恢复回归。

## 环境和数据

在仓库根目录运行。默认基础依赖保持在 `requirements.txt`，评测额外依赖安装在独立环境或目录，不改变生产依赖锁。本地模型参考[后端工作台](../../docs/BACKEND_WORKBENCH.md)。例如在已有研究环境中安装评测额外依赖：

```bash
python -m pip install --target .local/public-eval-deps \
  pyarrow==23.0.1 pytrec-eval-terrier==0.5.11
export PYTHONPATH="$PWD/.local/public-eval-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -B -m evaluation.public_benchmarks list
```

下载不需要模型凭据，沿用当前进程的 `HTTPS_PROXY` / `NO_PROXY`。`sources.json` 固定 HF revision、文件名、字节数和 SHA256；每次准备及运行前重新校验。任何坏文件拒绝使用，数据不随代码提交。

```bash
python -B -m evaluation.public_benchmarks fetch duretrieval --data .local/public/data
python -B -m evaluation.public_benchmarks fetch longmemeval-s --data .local/public/data
python -B -m evaluation.public_benchmarks fetch longmemeval-oracle --data .local/public/data
```

DuRetrieval 此快照实际有 100001 份文档、2000 个问题。选择问题子集时保留完整语料，不能只导入相关文档。其数据卡未明确许可，原始资料只在本地评测，不重新分发；LongMemEval 数据及评分源码为 MIT，下载时保留相应上游许可。

## 先冻结问题，再运行检索

```bash
python -B -m evaluation.public_benchmarks prepare duretrieval \
  --data .local/public/data --output .local/public/du-dev \
  --partition dev --count 20

export HARNESS_EMBEDDING_PROVIDER=local
export HARNESS_EMBEDDING_DEVICE=cuda
export HARNESS_EMBEDDING_CACHE=/path/to/model-cache
export CUDA_VISIBLE_DEVICES=0
python -B -m evaluation.public_benchmarks run-retrieval \
  --data .local/public/data --output .local/public/du-dev --top-k 100
```

确认使用空闲 GPU，并按已有开发环境加载匹配的 CUDA/ONNX 库。这里复用生产 `configured_embedder`；当前默认是中文 `bge-small-zh-v1.5`。不额外按字符截断、不按 qrels 选候选、不再次切块，模型自身的 token 上限仍生效。`--rerank` 使用生产重排提供器对 dense Top-K 重新排序，记录其实际设备；更换配置使用新的输出目录。

指标为 `pytrec_eval` 的 nDCG@10、Recall@10/100、MAP@1000、MRR；本入口默认只输出 Top-100，因此 MAP/MRR 也受该截断限制，应一并报告 Top-K。它不是完整 C-MTEB 榜单成绩。搜索 P95 只计向量搜索阶段，编码建库、查询编码及重排耗时分别保存。

语料与问题编码按批次原子保存，可复用已完成批次；缓存命中与原始编码耗时分开记录。编码失败会中止当前配置，不丢文档后继续评分。文件和模型配置变化会拒绝旧目录续跑。

## 记忆与独立评分

```bash
python -B -m evaluation.public_benchmarks prepare longmemeval-s \
  --data .local/public/data --output .local/public/memory-dev \
  --partition dev --count 20

python -B -m evaluation.public_benchmarks run-memory \
  --data .local/public/data --output .local/public/memory-dev \
  --top-k 16 --max-context-chars 24000

python -B -m evaluation.public_benchmarks score-memory \
  --data .local/public/data --output .local/public/memory-dev
```

Reader 沿用 `DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`、`DEEPSEEK_API_KEY`；评分端使用独立的 `JUDGE_BASE_URL`、`JUDGE_MODEL`、`JUDGE_API_KEY`。凭据只在启动进程环境中提供，不放命令参数或评测产物；该入口不会自动从磁盘载入密钥。真实 Reader 和评分会调用 API，本轮适配没有自动运行它们。

基线按时间保留 user/assistant 两侧消息，使用生产分块函数和编码提供器检索历史，再由固定 Reader 提示作答。上下文预算明确为正文字符数，元数据与问题另占输入；实际 Token 从接口 usage 保存。英文原始数据先验证编码器适用性，不自动翻译或偷偷换模型。这里测记忆组件，不把它称作包含路由、总结和业务授权的完整 Chat。

`answer`、`answer_session_ids`、`has_answer`、`question_type` 和带 `_abs` 的题目 ID 不发送给 Reader/记忆实现。原始会话 ID 可能透露证据标记，运行时改成不透明 ID；原始 S 有 13 题重复使用会话 ID，适配器保留各时间戳的全部出现记录，既不删题也不覆盖。原始 ID 映射仅在推理结束后用于计算 session recall。

评分复用固定上游 `get_anscheck_prompt` 函数，下载源码先核验哈希，只加载该函数，不执行上游模块的 CLI 和导入。判定使用严格 yes/no 解析，歧义输出算评分失败；它与上游的子串解析存在差异，报告已注明。若裁判模型不同于上游配置，也不能称作原论文同条件分数。

`--adapter trusted.module:factory` 可替换历史基线；factory 接收 `embedder`、`reader`、`top_k`、`max_chars`，返回实现 `answer(sanitized_view)` 的对象。输出应包含 `status=completed`、`hypothesis`，并保留实际上下文和调用量；可选 `close()`。它只供受信任的开发代码使用，外部资料不能指定插件。具体 Mem0 和团队记忆实现留待下一步接入与受控比较。

完成与失败逐题保存，失败默认不会自动重跑；显式 `--retry-failed` 保存旧尝试后再重跑。`hypotheses.jsonl` 兼容上游预测格式；所有计划题的分母仍留在 `plan.json` 和结果中。未全部评分时 `overall_accuracy` 为 `null`，已评分子集正确率另报，不能拿它冒充完整结果。更换裁判或生成结果后使用 `--judgement-output /new/directory` 保留不同评分版本。

`--partition dev/holdout` 是按 ID 哈希预先对半划分的内部实验分区，不是上游新发布的官方 split。准备全体原始题目使用 `--partition all` 且省略 `--count`；正式比较前冻结开发范围、报告范围、模型、预算和重复次数。

## τ 原始环境

该仓库版本要求 Python 3.12/3.13，单独安装，避免挤入当前应用的 Python 3.14 环境。固定版本与数据见 `tau-assets.json`；安装后核验 429 个 Python 源文件的整体哈希，防止仅版本号相同但实现不同。

```bash
python3.12 -m venv .local/tau-env
.local/tau-env/bin/python -m pip install \
  'git+https://github.com/sierra-research/tau2-bench@d92229001ad574251e4696545abcae1e74c3edaf'

python -B -m evaluation.public_benchmarks.tau fetch --data .local/public/data
python -B -m evaluation.public_benchmarks.tau check \
  --data .local/public/data --python .local/tau-env/bin/python
python -B -m evaluation.public_benchmarks.tau run \
  --data .local/public/data --python .local/tau-env/bin/python \
  --output .local/public/tau-dry --count 2
```

使用 Python 3.13 时补装 `audioop-lts`；即使只做文本，上游公共导入仍会引用它。本机已在独立 Python 3.13 环境完成安装，不改生产环境。上游文本 frame 即使只选一个域，也会校验所有语言/域的官方绑定，锁中保留所需的原生任务、数据库、策略、语言包和抽样文件；实际只选择 English/retail 运行。

默认调用上游 dry-run，不调用模型、不产生分数。明确添加 `--execute` 才实际运行原生参考 Agent，使用 `--agent-model` / `--user-model` 及进程环境中的对应凭据。原生框架保存实际任务选择、轨迹和评分；包装器保留模型、试验次数、源代码/数据版本和命令。关闭自动 dotenv 和联网价格表获取，凭据不会从参考项目或别的 `.env` 意外带入。

此版本属于 τ-bench 2.0/text-v1，不能与旧 τ²/τ-bench 1.x 分数直接横比。retail 原始 base 有 114 题，发布 frame 为 50 题，`--count 2` 只是其中的小样本；不得称作全量成绩。上游 `llm_agent` 是参考系统，尚未接入 SuperEmployee 的通用工具执行器。

## Harness² 对照与输出

```bash
python -B -m evaluation.public_benchmarks compare \
  --reference baseline.json --candidate refined.json --output comparison.json
```

输入为同一组任务 ID 到 `{ "score": 0.0, "total_tokens": 123 }` 的映射。评分先归一化到相同的 0–1 口径；Token 需包含执行、提案、试跑、选择和反思全部调用。工具拒绝任务集合不一致或缺成本的比较，输出提升题、退化题、逐题差异和总 Token。该工具不自动校验成本记录真实性、预算是否匹配或经验是否来自过去任务，正式实验还需保存真实轨迹。

固定方案、多次尝试、当前任务优化、跨任务经验四组实验的预算与经验可见范围按[总体协议](../PROTOCOL.md)冻结。不能用“自评更好”替代最终独立验收。

主要产物：`download-manifest.json`、`plan.json`、各运行的 `run.json`、逐题 checkpoints、`rankings.json`/`hypotheses.jsonl`、评分与耗时结果。换模型、数据、预算、实现或评分器时使用新目录；之前的分数和日志保留。

来源：[DuRetrieval](https://huggingface.co/datasets/C-MTEB/DuRetrieval) · [LongMemEval](https://github.com/xiaowu0162/LongMemEval) · [τ 官方仓库](https://github.com/sierra-research/tau2-bench) · [Harness² 实验指南](https://github.com/google-research/harness2/blob/main/docs/EXPERIMENTS.md)。

## v0.1 适配对照与记忆组件

默认 Reader 仍为 `v0`。`run-memory --reader-profile v0.1` 显式启用新策略：历史事实不能编造，建议可以依据已知偏好生成；不使用题型或答案标签。先在新目录 prepare 同一题集，再用 `--replay-contexts` 复用已完成运行的原上下文，只比较 Reader 改动：

```bash
python -B -m evaluation.public_benchmarks prepare longmemeval-s \
  --data .local/public/data --output .local/public/reader-v01 --partition dev
python -B -m evaluation.public_benchmarks run-memory \
  --data .local/public/data --output .local/public/reader-v01 \
  --reader-profile v0.1 --replay-contexts .local/public/memory-v0
```

回放不将旧答案、Gold 或来源召回分数送给 Reader，并校验题目、预算和模型。还可复用 `memory_contexts` 的独立上下文产物；这种产物没有旧答案，也不会伪造答案来兼容接口。运行环境中的凭据沿用本页既有设置方法。

本地中文默认模型不变。英文对照显式设置 `HARNESS_LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`，复用 FastEmbed 与现有设备配置；安装对应固定权重后使用。权重来源及哈希见 [英文模型锁](english-embedding.lock.json)。[检索诊断结果](results/v01-memory-retrieval-20261215-summary.json)与[升级实录](../../docs/experiments/team-memory-upgrade.md)区分了会话覆盖、最终 QA 与机制贡献。

可选 Hindsight 通道使用未修改的官方 `hindsight-client==1.3.2`，不装入基础 API 环境也可使用其他评测。已有真实 Hindsight 服务、记录服务内部模型/预算/配置，并准备隔离的公开历史实验后，才运行该适配器：

```bash
python -m pip install 'hindsight-client==1.3.2'
export HINDSIGHT_URL=http://127.0.0.1:8888
export HINDSIGHT_EVAL_NAMESPACE=dev-pilot-v1
python -B -m evaluation.public_benchmarks run-memory \
  --data .local/public/data --output .local/public/hindsight-pilot \
  --reader-profile v0.1 --adapter evaluation.public_benchmarks.hindsight:create
```

上面的输出目录须先用 `prepare` 固定小批量 Dev 任务。此通道使用原生 retain/recall 与共同 Reader，首轮不含 reflect/observation，记录提取与召回时间、实际来源、写入 usage 和未知成本。当前仅验证 SDK 契约，不表示真实记忆质量或生产授权已验证；细节见[复用登记](upstream-adapters.lock.json)。

裁判与独立人工标签的一致性入口为 `python -m evaluation.public_benchmarks.calibration --help`；同题消融汇总入口为 `python -m evaluation.public_benchmarks.upgrade_report --help`。它们不会生成模型答案或代替人工标签。正式实验规则见 [v0.1 对照计划](upgrade-plan-v01.json)。
