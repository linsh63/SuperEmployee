# 后端开发与终端试用

当前阶段只改后端，前端保持稳定。终端和 HTTP API 是主要试用渠道；功能回归、真实模型能力评测和公开基准分别验收，见[评测协议讨论稿](../evaluation/PROTOCOL.md)。

2026-12-16 增加统一写入与 Schedule 后端，可使用 `python -m harness.schedule --help` 试用成员审核、知悉通知和个人提醒／周报任务。接口见[Schedule API](API-SCHEDULE.md)，实现和固定 Dev 诊断见[本轮记录](experiments/unified-writing-schedule.md)。

写入分诊已恢复旧单条方案为新任务默认，三态保留为显式实验模式。补证不自动创建投票项，可用 `writing-recheck` 按原模式重查。阶段边界见[恢复基线](experiments/admission-baseline-stage1.md)。[评测入口](../evaluation/review_admission/README.md)中 `legacy` 对应生产基线、`current` 对应三态实验；阶段一不启动新模型评测。

后续已完成[分层冻结版](experiments/admission-layered-freeze.md)：独立识别候选与状态请求，原60条各跑两次对照。召回与补证识别增加，但误送审也增加，稳定基线继续默认，分层仅显式实验。本轮已停止继续调参。

可选项目记忆已提供独立的正常登录入口 `python -m harness.memory --help`；部署、权限边界和真实试验见[项目记忆闭环](experiments/project-memory-lifecycle.md)。默认关闭，个人上下文不接入。

最近修复：[正式规则状态与评分契约](experiments/authority-and-scoring.md)。终端与网页 Chat 均会保留经授权、按知识快照确认的发布依据，区分历史提议、现行规则与后续新提议。

## 终端 Chat

服务端先按已有流程启动 API 和 Worker，并使用相同数据目录与模型配置。终端客户端只需要站内账号；模型凭据和飞书凭据继续保留在服务端。已有数据不会因打开终端而重置。

从仓库根目录运行，`--url` 按实际 API 端口填写：

```bash
python -B -m harness.chat_cli \
  --url http://127.0.0.1:8037 \
  --email your-account@example.com
```

密码由终端不回显输入，不放在命令行或日志。多个团队时选择当前团队；随后可连续对话。客户端复用 `/api/v1/chat/ask/stream`，包含正式 Chat 的总结、正文、引用和实际处理步骤；登录、历史和权限也与网页使用相同接口，不直接读取或修改数据库。

| 命令 | 作用 |
| --- | --- |
| `/new` | 开始新会话 |
| `/chats` | 列出本账号在当前团队的会话 ID 和标题 |
| `/use ID` | 继续一条已有会话；可以继续网页创建的会话 |
| `/history` | 按当前权限回读当前会话 |
| `/trace` | 查看当前终端上一轮已完成答复的实际处理步骤 |
| `/help`、`/quit` | 帮助、退出 |

也可以单次提问，并指定会话用于续问：

```bash
python -B -m harness.chat_cli \
  --url http://127.0.0.1:8037 --email your-account@example.com \
  --session terminal-trial --question '这个项目最近有哪些已确认的变化？'
```

未配置当前会话的项目线索时，系统可以澄清；终端不会代替服务端预选项目或注入标准答案。输出保留状态、run_id、服务端耗时与来源位置，方便关联后端记录。待核对的 `delta` 草稿不当作最终答复显示；若服务端重置或最终内容发生修正，终端会标明重新核对或最终答复。交互中不自动重发失败的提问。

已有 Token 可通过 `SUPEREMPLOYEE_TOKEN` 环境变量传入，不在命令参数中传 Token。客户端退出时注销它自己登录创建的 Token，不注销外部传入的 Token。`SUPEREMPLOYEE_API_URL` 可作为默认接口地址。远程连接使用 HTTPS，或经 SSH 转发后访问本机回环地址。

**取消边界：** 当前服务端允许连接断开后继续完成本轮并释放租约。终端 Ctrl+C 只断开等待，不宣称取消服务端模型或后台工作；可通过 `/history` 查看结果。真正的任务取消和恢复是后续待设计能力。

## 本地 GPU 开发配置

当前讨论优先采用本地 GPU 编码和重排，暂缓部署优化。[GPU 配置模板](../config/runtime.local-gpu.env.example) 与既有 API 模板分别保留。

- 编码继续使用 `BAAI/bge-small-zh-v1.5`，512 维；新增 `HARNESS_EMBEDDING_DEVICE=cpu/cuda/auto`，默认 `cpu` 兼容旧配置。
- 显式 `cuda` 会检查可用 CUDA 和加载后实际 provider；不可用时编码报错，由现有检索链记录降级，不静默改成 CPU 后宣称 GPU 成功。
- 本地重排沿用 `BAAI/bge-reranker-v2-m3`，CUDA 路径加载 FP16。它原有 CPU 回退仍保留，因此性能和评测必须记录实际设备。
- CPU/GPU 编码使用相同权重和向量空间标识；若另换编码模型，应另行建索引和做质量对照。
- 本地运行需要 FastEmbed、匹配的 GPU ONNX Runtime、CUDA 库和模型缓存。不要在同一环境同时安装两个 ONNX Runtime 分发包。已有开发环境可复用；基础 API 安装环境不因此自动获得 GPU 支持。

API 和 Worker 启动前加载同一份配置，按实际空闲设备设置 `CUDA_VISIBLE_DEVICES`：

```bash
export HARNESS_EMBEDDING_PROVIDER=local
export HARNESS_EMBEDDING_DEVICE=cuda
export HARNESS_RERANK_PROVIDER=local
export HARNESS_RERANK_DEVICE=cuda
export HARNESS_EMBEDDING_CACHE=/path/to/model-cache
export HARNESS_RERANK_CACHE="$HARNESS_EMBEDDING_CACHE"
```

本轮设备 smoke 使用临时计算和已有模型缓存，不读取业务数据库、不调用问答模型；只证明实际设备与向量/分数输出可用，不能作为检索或问答质量成绩。

## 评测与迭代

公开检索、记忆和 τ 环境的隔离运行命令见[公开评测入口](../evaluation/public_benchmarks/README.md)。该入口不改业务库或飞书，组件基线、原生参考 Agent 与完整业务 Chat 分别报告；真实模型调用与确定性测试分开运行。

先确定首批数据、任务和评分协议，校准后冻结，再保存当前系统基线。以可信聚合指标驱动优化；案例用于失败归因、边界解释和回归补充。运行版本、策略、模型、设备、预算及错误都保留，适配公开任务时说明协议差异。

终端 Chat 可以复用服务端显式开启的项目记忆，该功能仍属默认关闭的实验接入。Schedule 已提供净赞成票达到 2 后锁定的成员审核。团队偏好学习和自适应免审留待后续研发，当前写入采用保守策略。暂未确定的 Bot 策略与反馈语义继续以产品讨论为准。
