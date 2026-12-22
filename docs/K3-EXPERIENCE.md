# K3 前后端实连体验（45-cn2）

两个仓库均使用 `feat/k3-api-integration`。API / Worker 共用一个数据目录；前端通过 Vite 的 `/api/v1` 代理访问 API。本地只需转发前端端口。

## 首次创建本地账号

在服务器执行，按提示设置登录密码（不回显）：

```bash
cd /media/data2/linsih/compose
source scripts/k3-experience-env.sh
"$K3_PYTHON" -B -m harness.backend --data-dir "$K3_DATA_DIR" bootstrap-admin k3-owner@example.com
```

此脚本只在当前终端显式启用本次体验配置，未更改程序默认值。使用现有 `.m2-venv`、本地 BGE / reranker 缓存、CUDA ONNX Runtime 和已安装的 CuDNN 库，GPU 默认 6；更换时在 source 前 `export K3_GPU=0`。网络使用既有 `terminal-cn2/env.sh` 的 7892 代理，不修改 7890 / Codex 配置。脚本不保存或打印 Key。

## 终端 1：API

```bash
cd /media/data2/linsih/compose
source scripts/k3-experience-env.sh
read -rsp 'DeepSeek API Key: ' DEEPSEEK_API_KEY; echo
export DEEPSEEK_API_KEY
"$K3_PYTHON" -B -m harness.backend --data-dir "$K3_DATA_DIR" serve --host 127.0.0.1 --port 8000
```

## 终端 2：后台 Worker

```bash
cd /media/data2/linsih/compose
source scripts/k3-experience-env.sh
read -rsp 'DeepSeek API Key: ' DEEPSEEK_API_KEY; echo
export DEEPSEEK_API_KEY
"$K3_PYTHON" -B -m harness.backend --data-dir "$K3_DATA_DIR" worker --qa-index
```

公共脚本显式开启：

```bash
export HARNESS_OPERATING_MEMORY_AUTO_EXTRACT=1
export HARNESS_CHAT_MEMORY_CONTEXT=1
export HARNESS_GOVERNANCE_RAG=1
export HARNESS_BOT_AUTOMATION_ENABLED=1
export HARNESS_LIVE_DOC_AUTO_ENABLED=1
```

## 终端 3：前端

```bash
export PATH="/home/linsih/.local/bin:$PATH"
cd /media/data2/linsih/super-employee/frontend
VITE_DATA_MODE=api VITE_CHAT_MODE='' VITE_API_PROXY_TARGET=http://127.0.0.1:8000 \
  npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

在自己电脑执行：

```bash
ssh -N -L 5173:127.0.0.1:5173 45-cn2
```

浏览器打开 http://127.0.0.1:5173，用刚创建的账号密码登录。纯前端 Demo 可将前端命令中的 `VITE_DATA_MODE=api` 改为 `VITE_DATA_MODE=mock`，无需 API / Worker。

## 体验动线

1. 登录后创建团队；在 Space 新建文档并勾选「通用」或已授权的项目，等待索引就绪。未绑定项目的个人草稿不会进入团队治理。
2. 为同一项目录入明确的新版规则；相关来源完成接入与运行记忆提取后，文档会出现在「待治理」。群聊提议仍遵循既有审核规则，不能只凭一句“已批准”跳过成员审核。
3. 点开旧文档 → 生成/查看 Diff → 应用并升版。「索引中…」结束后正文、版本历史和治理角标自动刷新；历史菜单可回滚为新版本。
4. 在 Bot 中选择 `auto` 才会后台起草；选择 `full_access` 后也仅在既有安全门禁全部满足时自动升版。默认团队档位仍是 `manual`。
5. 本人单项目问答出现证据不足后，Space → 待治理 → 知识缺口可新建文档或忽略；不会公开其他成员的私聊问题。

真实体验命令会调用真实模型，本轮验证过程未使用付费模型。可以在三个终端分别 Ctrl-C 停止服务，数据保留在 `.local/k3-experience/`。

## 本轮验证

后端 `test_live_doc_governance_k3` + `test_space`：32 项通过，包含手动/后台草案、忽略和缺口状态更新推进 `/space/revision`。展示中的 `SpaceItem.revision` 对应其当前展示正文的版本：索引中的提交者预览与其他成员的旧活跃版本可不同；索引就绪后与治理 `version/active_version` 一致，不用旧正文冒充新版本。

前端构建与离线检查包含：任务索引等待、超时继续由 revision 轮询接管、卸载/切号取消、迟到响应围栏、权限失效详情清理、项目切换请求序列，以及 mock 应用/回滚不访问真实接口。页面仅复用现有按钮和状态位显示「索引中…」，不新增说明段落或提示横幅。

真实 HTTP 烟测使用临时工作区、注入确定性模型和真实 BackgroundWorker，通过 Vite proxy 执行真实前端 API 适配器。覆盖登录、创建团队/文档、通用/普通项目名、治理、Diff、应用、任务就绪、回滚、未纳管协同源纳管、真实 qa_runs 证据不足及缺口处理。可复现命令：

```bash
cd /media/data2/linsih/compose
PYTHONPATH=.:tests /media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B \
  scripts/k3_http_smoke.py --frontend-dir /media/data2/linsih/super-employee/frontend
```

脚本只用本机随机空闲端口，移除模型凭据并阻止 Python 访问外网；结束自动停止临时 API、Worker 和 Vite，并清理临时数据。它验证接口和状态衔接，不代表真实模型语义质量或真实飞书事件验收。
