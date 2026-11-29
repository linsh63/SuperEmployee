# 多项目团队知识问答 Harness 分段路线图

审核稿 · 2026 年 11 月 27 日

按评测先行推进。阶段以可复跑的证据交付，赛题截止为 12 月 6 日 23:59。V1 的演示包含多项目资料、授权问答、人工发布、异步待办和回归，前端框架在后端闭环完成后确定。 [产品规格](SDD.md) · [技术架构](ARCHITECTURE.md) · [赛题 PDF](<resource/【05挑战赛题】为知识密集型、多项目并行团队构建知识问答 Agent Harness.pdf>)

**分步演进、按步现调研（Just-in-Time Research）。** 先确定顶层架构和接口边界。每进入一步，围绕该步的实际痛点和验收目标，查阅当时适用的开源实现或轻量库，验证关键能力并确认取舍，再按 TDD 实现。下表列出各步的决策主题，具体库和参数在对应阶段确定。

**开源复用优先。** 每阶段启动时先查可直接采用的库和可独立复用的模块，结合许可证、无 Docker 运行与权限边界决定如何采用。把主要实现建立在合适的开源组件上，按需要补齐本项目的业务规则和适配。

| 阶段 | 目标与实现 | 阶段产物与验收证据 | 届时现调研与拍板 |
| --- | --- | --- | --- |
| M0 评测和原生环境 | 确定多项目样例、角色、预期证据与任务结果。建立开发集、留出集和权限专项。实测无 Docker 安装、Python 与 SQLite FTS5，约定首批 API 契约、测试替身和三组对照的共同输入。 | 可重复的原生安装说明、首批依赖锁和运行命令、带版本的样例与题集、明确断言和判分口径。 | Python 与依赖锁定方式、样例与题集格式、最小评测 CLI 契约。 |
| M1 身份与多源接入 | 建立账号会话、项目授权、Markdown 图文与文本或 JSON 手动导入。用 `JobQueue` 处理大文档解析。提供 FTS5 索引、进程内缓存与限流、基本耗时和 `/healthz`。 | 注册登录和手动导入 API、可查的后台任务、授权原文与附件读取、SQLite 集成测试和本机健康状态。 | 会话和解析库、SQLite 任务领取与失败恢复、权限变更后的缓存失效实现。 |
| M2 问答与诊断 | 接入 DeepSeek、模型替身与本地 BGE 中文模型，批量编码由 Worker 执行。先跑通直接问答和一次授权混合检索的基础 RAG，再在同一检索底座上用 LangGraph 接通澄清、补搜、冲突处理和回答。 | 三组能在同一批问题上实跑，记录证据、节点决策、耗时和实际降级。 | BGE 型号和本地推理运行时、中文分词及召回参数、问答图和超时预算。 |
| M3 人工变更闭环 | 人工发起变更，展示 AI 建议和版本差异，授权 Owner 显性确认后发布，旧版置为 Deprecated。分组派发由人发起，批量执行与回归进入后台队列。成员逐条确认并可派生待办。 | 同一问题的版本前后对照和回归记录。成员待办尚未完成时，已生效新版可用于回答。验证重试、并发发布、版本失效和权限。 | 发布与回归任务的关联方式、批量派发去重和部分失败恢复、权限及发布版本失效验收。 |
| M4 优化与复测 | 从三组结果和执行轨迹定位真实坏例，按 TDD 修复并复测。用不同底模交叉裁判和人工抽检，持续核对 0 泄露目标。 | 优化前后结果、冻结的知识和题集版本、模型配置、权限专项报告及坏例轨迹。 | 本次优化目标、异底模裁判和抽检方法、延迟与权限等指标的取舍。 |
| M5 工作台与提交 | 后端闭环通过后确定前端框架，按 API 构建类飞书工作台。用同一浏览器的独立窗口走查问答、Owner 发布、站内待办和诊断。 | 通过实际运行验证的 Demo、模拟走查记录、汇总方案、配置、样例、运行、测评和演进的提交文档，以及贡献说明。 | 前端框架与组件、站内操作路径、最能体现闭环价值的 Demo 案例。 |

## 实施顺序和检查点

- M0 先约定任务状态和权限断言，再逐段实现 M1 至 M3。每个业务节点以确定性测试推进，Mock LLM 的运行和实际模型评测分别记录。
- M1 至 M5 持续运行权限专项，以 0 泄露为目标。每次记录检索、模型上下文、引用、待办、通知与轨迹的异常项并关联运行 ID，纳入后续回归。
- M3 的知识回归固定 Harness 和题集，比较两版知识。M4 的优化复测固定知识快照、底模和评分口径，比较 Harness 版本。被用来分析坏例的留出题加入开发或回归集，并补充未见过的项目和规则。
- HERB 和 EnterpriseRAG-Bench 各自按项目或共用证据划分开发集与测试集，分别报告结果。开发集用于调优。中文小闭环用于快速回归与演示。正式中文实验扩大到多项目、多角色、多来源和连续业务变更，并按项目或来源保留独立的留出用例。
- M3 并行准备正式中文集。先审阅生成方法、候选种子和首批多项目用例，再扩充语料。 [中文数据合成草案](docs/RESEARCH.md#6-中文企业协作评测数据合成草案)
- M5 演示优先展示资料来源、实际使用场景和发布前后的结果，再展开为什么回答变了。跑通用户提问、Owner 发布和成员跟进三个身份的操作，并回查同一次运行的证据。站内工作台的视觉完善和正式提交以实跑结果为依据。

### M0 评测骨架

首批用例记录问题、身份、允许访问的项目、查询时点、知识快照和预期结果。Mock 回复独立保存，评测检查所选项目、检索候选、模型上下文和最终引用。事实来源与 Mock 结果均可回查。项目范围错误与越权证据单独报告，使得拥有两个项目权限的人选错项目时能够定位为串台。

目标机以 Python 3.14.9 和 SQLite 3.53.4 通过内存 FTS5 探测。本阶段使用 Python 标准库及 `unittest`。

```bash
python3 -B -m unittest discover -s tests -v
python3 -B -m harness.evaluation --suite evaluation/m0/en_herb_cases.json --mock-replies evaluation/m0/en_herb_mock_replies.json --output /tmp/harness-m0-en.json
python3 -B -m harness.evaluation --suite evaluation/m0/zh_cases.json --mock-replies evaluation/m0/zh_mock_replies.json --output /tmp/harness-m0-zh.json
```

英文样例取自 HERB MonitorForce 的一道证据不足题，适配为本地 Mock 判分格式。中文用例使用模拟业务资料，覆盖待确认与正式发布前后的预期、项目澄清与越权。运行报告标注 Mock 模式，实际检索、权限强制校验和串台表现由后续真实服务的回归确定。 [HERB 原始项目数据](https://huggingface.co/datasets/Salesforce/HERB/blob/main/products/MonitorForce.json)

### M1 本地 API 与导入 Worker

依赖通过项目锁文件安装。先初始化管理员，再在两个终端分别启动 API 和 Worker。默认用 `.local/harness` 持久化数据，API 监听本机。管理员注册由本机命令完成，其他账号走注册 API。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-m1.txt
.venv/bin/python -B -m harness.backend bootstrap-admin admin@example.com
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m harness.backend serve
```

```bash
.venv/bin/python -B -m harness.backend worker
```

打开本机 `http://127.0.0.1:8000/docs` 查看 API 契约。用登录返回的独立 Bearer 令牌调用业务接口。导入向项目上传 UTF-8 Markdown、文本或 JSON，图片等附件用文件名和 Base64 内容提交。导入接口返回源与任务 ID，可查任务状态，解析完成后按权限读原文、附件和全文检索结果。团队共享资料面向团队成员，Owner 可设置仅 Owner 可见的资料。M1 全文检索使用 FTS5 基础分词，中文分词和向量融合在 M2 接入。

参考仓库位于 `/media/data2/linsih/compose_ref/backend`。FastAPI 模板 `f8c6c147` 的密码哈希采用相同的 pwdlib/Argon2 实现。Huey `7ea73730` 的 SQLite 短事务领取作为参考，领域状态由本地 JobQueue 保存。cachetools `321a3b6` 作为 TTL 缓存和限流基础，共用 SQLite 修订号校验跨进程缓存。三个源码仓库均带 MIT 许可证。 [FastAPI 模板](https://github.com/fastapi/full-stack-fastapi-template/blob/f8c6c147b12bb1c4d3253cc1b06f8b5ef81b10dd/backend/app/core/security.py) · [Huey SQLite 存储](https://github.com/coleifer/huey/blob/7ea73730b9b6d413effdd67880970eb3e674974c/huey/storage.py) · [cachetools](https://github.com/tkem/cachetools/blob/321a3b6bbece97b4b40ac92e72267067aad474d3/src/cachetools/__init__.py)

### M2 问答与基线联调

在 M1 的本地数据目录上安装 M2 的锁定依赖。准备一次 BGE 模型后，用带问答索引功能的 Worker 启动。它会补索引已入库的 M1 资料。当前运行使用 FastEmbed 的 `BAAI/bge-small-zh-v1.5`、jieba 搜索分词、FTS5 和授权范围内的余弦相似度，结果按 RRF 融合。

```bash
.venv/bin/python -m pip install -r requirements-m2.txt
.venv/bin/python -B -m harness.backend prepare-embeddings
.venv/bin/python -B -m unittest discover -s tests -v
```

API 进程需要提供 `DEEPSEEK_API_KEY` 和账号可用的 `DEEPSEEK_MODEL`。Worker 与 API 使用同一数据目录。若已经在其他位置准备了 BGE，可通过 `HARNESS_EMBEDDING_CACHE` 指定缓存目录。

```bash
# 终端一
.venv/bin/python -B -m harness.backend serve
# 终端二
.venv/bin/python -B -m harness.backend worker --qa-index
```

在 `/docs` 里调用问答接口，或者用本地测试账号、已入库的两个项目 ID 与同一问题运行三组对照。

```bash
.venv/bin/python -B -m harness.qa --email admin@example.com --mode all \
  --project PROJECT_A_ID --project PROJECT_B_ID --question 'A 项目的上线时间是什么？'
```

CLI 中途出错时会打印已完成的结果，并在错误信息中标出失败的对照组。模型请求错误附模型调用阶段、HTTP 状态码或网络异常类型。官方 DeepSeek 的 Flash 和 V4 Pro 在这条结构化问答链路中使用非思考模式，暂态请求失败时最多重试一次。

参考源码位于 `/media/data2/linsih/compose_ref/rag`。LangGraph 的条件路由用于问答编排，FastEmbed 加载中文 BGE，检索先收窄项目范围的设计参考 SurfSense。 [LangGraph 路由](https://docs.langchain.com/oss/python/langgraph/workflows-agents#routing) · [FastEmbed 模型清单](https://qdrant.github.io/fastembed/examples/Supported_Models/) · [SurfSense 检索设计](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/docs/architecture/search.md)

2026 年 11 月 28 日，使用 `deepseek-flash` 在两个模拟项目上完成首题真实联调。用户同时选择大促上线和售后培训，询问大促已确认的上线日期。原始轨迹可在本机 `.local/m2-live-78tkp_ca/harness.sqlite3` 按以下 ID 查阅。

| 对照组 | 实际结果 | 运行 ID |
| --- | --- | --- |
| 直接问答 | 返回证据不足。 | `1f3f510cf9064b2caecafd09e70fce89` |
| 基础 RAG | 两个项目的证据都进入上下文。答对大促日期 12 月 3 日，并额外提到售后培训日期 12 月 9 日。引用来自大促。 | `6d6d92bfc7074a8f9c5b30163ac09bdd` |
| 完整 Harness | 将检索范围收窄到大促，模型上下文和引用均来自大促，答对 12 月 3 日。 | `62b934c7df2a49c9b1f9dd1538dc70da` |

这次运行验证了指定问题的模型调用和项目取证。正式效果对比按 M4 的固定留出集执行。

### M3 人工变更闭环联调

沿用 M2 API 和 `worker --qa-index`，有模型调用时在 API 及 Worker 进程中配置同一模型。SQLite 的新表自动创建，已有资料可继续查询。使用 `governed: true` 手动导入规则版本，等候索引后先发布旧版，再让成员提问和反馈。Owner 查差异、显性发布候选并执行反馈同题回归。按适用时点检查候选排除、历史回溯和未来生效。分组派发可在发布后单独操作，并在成员存在未确认待办时查询生效规则。

```bash
.venv/bin/python -B -m unittest discover -s tests -p test_changes.py -v
```

本地集成用例使用实际 API、SQLite、FTS5 和 LangGraph，以及可控的 LLM 和向量替身。候选的基础版本检查借鉴 Harbor 的变更集，发布与派发复用 SQLite 短事务和现有 Worker。 [联调接口](docs/API.md#5-m3-反馈发布与协作) · [Harbor 变更协议](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/packages/protocol/src/changeset.ts)

配置 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` 和已下载 BGE 的 `HARNESS_EMBEDDING_CACHE` 后运行单案例验收。命令自动创建隔离的数据目录并启动按次运行的 Worker，保留 SQLite 轨迹和 `report.json`。

```bash
.venv/bin/python -B -m evaluation.m3.smoke_live
```

通过时输出 `PASS M3 acceptance`。报告记录四个直接问答时点、发布和待办、后台回归的两次问答及对应运行 ID。

2026 年 11 月 28 日，真实 `deepseek-flash` 和本地 BGE 的 M3 单案例验收通过。发布前、已发布未生效及历史回查均答 90 分并引用旧版。新版生效后答 95 分并引用新版，成员待办随后确认。后台回归两侧分别答 90 分和 95 分，证据断言通过。报告和轨迹留在本机 `.local/m3-live-97s_esmo/`，M4 继续在固定题集上执行批量对照。

### M4 中文开发集首轮回放

先用 `corp-ops` 的 8 题验证三组运行和证据映射，覆盖发布前、已发布未生效、已生效、历史回查、双项目干扰、澄清和附件身份配对。回放使用独立 SQLite 和真实角色，按 `captured_at` 导入并发布已知来源，按 `applies_at` 或快照时点检索。新版以正式发布单取证，群聊与会议保留在当时的语料中。运行与语义裁判独立，参考 Workspace-Bench 的隔离运行和 OfficePrism 的结构断言。 [Workspace-Bench 评测流程](https://github.com/OpenDataBox/Workspace-Bench/blob/3fbd0f1/docs/evaluation.md) · [OfficePrism 结构与语义评分](https://github.com/Leozyu/OfficePrism/blob/060c271/bench/evaluator/evaluator_db_text.py)

```bash
.venv/bin/python -B -m evaluation.m4 \
  --suite .local/synthesis/zh-enterprise-v2/corp-ops/suite.json --pilot
```

加 `--plan` 可零模型调用预览同一批题。正式运行沿用 M3 的 DeepSeek 和本地 BGE 环境变量，常规调用约 32 次。报告保存在 `.local/m4-live-*/report.json`，包含运行 ID、版本、模型上下文、检索候选、引用和确定性断言。答案语义和留出集成绩在后续裁判及冻结复测中记录。

### M4 检索升级

正文按句分块，表格按行保留表头，结构化 JSON 按单条记录索引。每块保存对应原文的字符区间，M4 以该区间归因。表格分块参考 Chonkie，并用本地 `financial_research_assistant` 的行保护实现补充校验。FTS5 和向量先扩大候选池，再按查询词覆盖率与精准编号融合，参考 SurfSense 与 RAGFlow。已生效的权威规则和多来源证据在最终选择阶段保留。 [Chonkie 表格切分](https://github.com/chonkie-inc/chonkie/blob/664454b/src/chonkie/chunker/table.py) · [SurfSense 词法检索](https://github.com/MODSetter/SurfSense/blob/5d9e129/surfsense_local/backend/shared/search.py) · [RAGFlow 精排](https://github.com/infiniflow/ragflow/blob/70ed4c9/internal/service/nlp/reranker.go)

用 `python -B -m harness.backend prepare-embeddings --with-reranker` 准备本地 INT8 模型。运行时优先使用 `HARNESS_RERANK_CACHE`，其次使用 `HARNESS_EMBEDDING_CACHE`。设置 `HARNESS_DISABLE_RERANK=1` 可做关闭精排的对照，缓存缺失时使用混合融合排序。

精排可用 `HARNESS_RERANK_DEVICE=auto|cuda|cpu` 选择设备，默认 `auto`。CUDA 需要可加载的 ONNX Runtime CUDA Provider、可见显卡和同一模型的本地 `onnx/model_fp16.onnx` 缓存。CUDA 不可用时使用本地 INT8 模型和按长度分批的 CPU 路径。问答轨迹保留本轮累计 `timings_ms.rerank`，M4 报告单列带精排轮次的 P50 和 P95。

## V1 后的演进验证

| 方向 | 启动依据 | 交付验证 |
| --- | --- | --- |
| 本地模型 | 实际需要控制调用成本、延迟或模型数据访问时，评估服务器推理能力。 | 用相同问答和判分口径比较主模型、本地模型和 Embedding 选项，量测资源。 |
| 自动化 | 意图、语气和变更影响的评测稳定后，按捕获、识别、派发逐项评估。自动确认作为后续能力，可在验证置信度与实际错误率后另行评估。 | 用带授权和去重的真实事件与手动结果对照，记录误识别、遗漏、错误派发和回退行为。 |
| RSI 自我优化 | 轨迹和坏例足够形成可泛化的改进候选时开始。 | 候选配置可重跑、可审查、可回退，留出评测和权限专项可核验。 |
| 飞书与扩展协作 | 站内工作台角色、权限和确认流程验证后，再接入外部身份和事件。 | 文档和群聊事件进入同一来源契约，卡片操作通过业务鉴权并可回查。 |
| 存储与流程扩容 | 实测出现 SQLite 写锁、向量扫描或跨进程恢复瓶颈。 | 比较替代存储、索引或持久流程的用例表现、运维成本与迁移结果。 |

团队试用阶段由项目维护者处理来源、巡检和待办，由授权 Owner 决定规则生效和回退，由系统维护者负责部署、权限配置和评测运行。职责和巡检频率根据实际使用负担调整。
