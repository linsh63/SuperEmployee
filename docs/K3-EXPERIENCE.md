# K3 完整体验：一键启动（45-cn2）

## 服务器只执行一条命令

```bash
cd /media/data2/linsih/compose && bash scripts/k3.sh restart
```

依次输入 **DeepSeek API Key** 和 **飞书 App Secret**，各一次，均不回显。飞书 App ID、企业、团队、顾明远/许知夏身份与当前群绑定从已有配置及数据库读取，无需重新设置账号或群聊。两项凭据也可由当前终端环境提供，脚本不会重复询问。

默认复用 `.local/demo-trial-20261218/workspace`。登录原来的顾明远 `demo-owner@example.com` 或许知夏 `demo-new@example.com`，密码不变。`K3_DATA_DIR` 显式设置时使用指定目录；完整飞书启动要求该工作区已有合法的团队与飞书身份绑定。

脚本统一后台启动：

1. **API**：`127.0.0.1:8000`，包含真实群列表、群成员同步、日历、妙记导入与维护等现有飞书服务。
2. **后台 Worker**：资料入库与索引、审核、运行记忆、治理等现有后台任务。
3. **前端**：`127.0.0.1:5173`，`VITE_DATA_MODE=api`，通过同源代理访问 API。
4. **飞书长连接监听**：群消息、群文件、机器人问答/文件发送、成员进出/机器人移除/群解散/消息撤回，以及已实现的会议事件处理；开启 `--meeting-team-id` 与 `--auto-join-bound-meetings`，仅处理已绑定且满足飞书授权条件的会议。

四个服务使用同一工作区和飞书企业配置。飞书真实长连接建立后才显示启动完成；进程退出或启动失败会统一停止本次启动的服务，避免只起了网页却漏了监听。脚本仅管理自己创建的进程组，不停止其他端口占用者。

## 自己电脑转发端口

```bash
ssh -N -L 5173:127.0.0.1:5173 45-cn2
```

打开 http://127.0.0.1:5173。若浏览器还记着新建的空账号，先退出再使用原演示账号登录。

## 状态与停止

```bash
bash /media/data2/linsih/compose/scripts/k3.sh status
bash /media/data2/linsih/compose/scripts/k3.sh stop
```

再次运行 `start` 不会重复拉服务；从旧版三进程环境升级时运行 `restart`。关闭 SSH 终端不会停止后台服务。重启需再次提供两项凭据，数据保留。

日志位于所选工作区的 `.stack/`，默认是 `.local/demo-trial-20261218/workspace/.stack/`：

- `api.log`、`worker.log`、`web.log`、`feishu.log`；
- `state.json` 只保存进程和就绪状态；
- `feishu.json` 保存当前群/成员等非密钥配置，权限 0600，不包含 App Secret 或模型 Key。

凭据只经匿名管道和服务进程环境传递，不写入磁盘；前端进程不会继承模型 Key 或飞书 App Secret。生成的飞书配置以数据库当前主群为准，不恢复旧 JSON 中的旧群绑定。`K3_FEISHU_CONFIG` 可指定其他已有合法飞书配置；配置或应用/团队身份不一致时拒绝启动。

## GPU、代理与开关

`scripts/k3-experience-env.sh` 复用服务器既有 `.m2-venv`、CUDA ONNX Runtime、BGE/reranker 缓存和 CuDNN 库路径。GPU 默认 6，改用其他 GPU 可在命令前设置 `K3_GPU=0`。使用既有 `terminal-cn2/env.sh` 的 7892 代理，不修改 7890 或 Codex 配置；飞书 WebSocket 沿用既有 SDK 的连接方式，需要代理时显式设置 `K3_FEISHU_WS_PROXY=1`。

启动脚本在当前进程显式开启：

```bash
export HARNESS_OPERATING_MEMORY_AUTO_EXTRACT=1
export HARNESS_CHAT_MEMORY_CONTEXT=1
export HARNESS_GOVERNANCE_RAG=1
export HARNESS_BOT_AUTOMATION_ENABLED=1
export HARNESS_LIVE_DOC_AUTO_ENABLED=1
```

程序和单元测试的默认关闭契约不变。团队 Bot 默认仍是 `manual`，选择 `auto` 才后台起草，选择 `full_access` 后仍须通过既有安全门禁。来源权限、审核阈值和飞书开放平台权限/订阅不会被启动脚本绕过。

仅做无飞书的离线隔离验证时可设置 `K3_FEISHU_ENABLED=0`；正常一键体验默认必须启动飞书，缺少凭据或绑定不会静默跳过。没有演示数据的新工作区应先按 [部署说明](DEPLOYMENT.md) 完成账号、团队与飞书绑定，不能将其他企业账号自动接到演示企业。

## 体验动线

- 在已绑定真实群中发普通消息，Space 对应群归档追加；@ 机器人问答，按现有权限和文件请求逻辑回复。
- 在网页中选群、绑定可访问的日历会议/妙记；实时事件及后台维护共用当前绑定。会议入会依赖现有绑定、主持授权、平台能力和事件订阅。
- 新版规则通过现有写入/审核流程后，在 Space → 待治理查看旧文档，生成 Diff、应用，等待「索引中…」结束后正文与治理队列自动刷新；历史菜单可回滚为新版本。
- 本人单项目问答证据不足时，可在知识缺口新建文档或忽略；不公开其他成员私聊问题。

## 验证记录

后端 K3 + Space 32 项通过，前端双模式构建和 Space/Autonomy/CRUD 检查全绿；治理同步 13 项检查通过。已有真实 API + Worker + Vite 代理烟测执行 67 次请求、0 HTTP 错误、0 付费调用，包含未纳管源纳管、应用/任务就绪、回滚和缺口处理。

启动器 11 项离线测试覆盖四进程启停、失败清理、旧连接日志不误报当前就绪、凭据隔离、当前群/成员绑定生成和会议参数传递。飞书 SDK 导入和本地配置已核对；未用真实凭据执行本轮飞书在线联调，运行一键脚本时才连接真实飞书。

```bash
cd /media/data2/linsih/compose
source scripts/k3-experience-env.sh
"$K3_PYTHON" -B -m unittest discover -s tests -p test_k3_stack.py
```

如需复现无付费完整 HTTP 烟测，独立执行（不会启动真实飞书连接）：

```bash
cd /media/data2/linsih/compose
export PATH="/home/linsih/.local/bin:$PATH"
PYTHONPATH=.:tests /media/data2/linsih/compose_ref/rag/.m2-venv/bin/python -B \
  scripts/k3_http_smoke.py --frontend-dir /media/data2/linsih/super-employee/frontend
```
