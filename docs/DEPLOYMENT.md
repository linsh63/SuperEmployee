# 部署与接入

[返回项目首页](../README.md)

以下命令从后端仓库根目录执行；前端位于单独的仓库。

后端开发阶段可通过[终端 Chat 和本地 GPU 工作台说明](BACKEND_WORKBENCH.md)试用，不需要启动前端。下面的 API 部署配置仍保留，当前后端研发的设备选择另按工作台配置。

## 本地部署

### 1. 环境与安装

单机部署由 API、后台 Worker 和可选的飞书监听器组成，无需 Docker。标准部署使用 API 完成问答生成、向量编码和重排，无需 GPU、CUDA 或本地模型权重。服务端运行 Python 业务逻辑、SQLite 和检索索引。当前后端环境为 Linux、Python 3.14，SQLite 需支持 FTS5；完整前端另需 Node.js 22 或更新版本及 npm。

```bash
git clone https://github.com/linsh63/SuperEmployee.git compose
cd compose
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` 统一包含后端、LangGraph、检索索引及通用数据和评测工具的依赖，默认不安装 FastEmbed、ONNX Runtime、模型下载工具或 CUDA。

实验性项目记忆为可选依赖，默认关闭。需要时单独安装 `hindsight-client==1.3.2`，配置私有 Hindsight 服务并运行独立记忆 Worker；不替换原业务数据库，不接入个人画像。配置、正常登录的终端入口和已知边界见[项目记忆闭环](experiments/project-memory-lifecycle.md)。

### 2. 模型与运行配置

复制 API 部署模板，再填写自己的服务和凭据。`.local/` 不受 Git 跟踪，API 与 Worker 启动时都需要加载同一份配置。代码保留旧版 Provider 兼容路径；标准部署通过本模板显式选择全 API，避免依赖旧环境中的本地模型设置。

```bash
mkdir -p .local
cp config/runtime.env.example .local/runtime.env
chmod 600 .local/runtime.env
```

```dotenv
DEEPSEEK_BASE_URL='https://api.deepseek.com'
DEEPSEEK_MODEL='替换为接口实际支持的模型名'
DEEPSEEK_API_KEY='替换为自己的API密钥'
HARNESS_EMBEDDING_PROVIDER='siliconflow'
HARNESS_EMBEDDING_MODEL='BAAI/bge-m3'
HARNESS_RERANK_PROVIDER='siliconflow'
HARNESS_RERANK_MODEL='BAAI/bge-reranker-v2-m3'
SILICONFLOW_BASE_URL='https://api.siliconflow.cn/v1'
SILICONFLOW_API_KEY='替换为自己的硅基流动API密钥'
SILICONFLOW_MIN_INTERVAL_SECONDS='2'
```

```bash
mkdir -p .local
chmod 600 .local/runtime.env
set -a
source .local/runtime.env
set +a
```

上面的环境文件需先手动保存并替换占位值，程序不会自动读取它。历史实验记录中的模型别名不保证在任意服务都可用，应以实际接口支持的名称为准。若环境需要代理，在启动进程前配置 `HTTPS_PROXY`，并核对 `NO_PROXY` 是否使模型请求绕过代理。

本模板选择 `BAAI/bge-m3` 编码和 `BAAI/bge-reranker-v2-m3` 重排，两者均通过硅基流动接口调用；不执行 `prepare-embeddings`，也不需要模型缓存目录。API、Worker 与评测 CLI 使用同一套 Provider 配置。`SILICONFLOW_MIN_INTERVAL_SECONDS` 控制同一进程内、同接口/模型/凭据的最小请求间隔，各进程仍需按账号总限额安排并发。

API 编码维度为 1024，旧版本地编码为 512；不同模型即使维度相同也不共用向量。Worker 依据 Provider、接口地址、模型和维度标识重新索引；历史向量在重建前不会混用，可能暂时只剩关键词检索，因此应先在隔离工作区完成建索引与验收。API 与 Worker 必须使用相同配置，不要一边重建一边让另一边以旧配置重建回来。

API 客户端读取标准代理变量，复用连接，默认单次请求 20 秒、连接 5 秒，暂时性错误最多尝试三次；认证错误不重试。重排失败保留已授权的原检索排序并记录降级，编码失败沿用关键词降级，不静默调用本地模型。API 重排概率直接参与融合，不重复 sigmoid。配置成功不代表上游实时可用，应实际调用验证。

旧版 `local` / `none` 配置仍保留用于兼容历史实验。需要运行历史本地模型工具时，另行安装 `fastembed==0.9.1` 及其依赖，再显式选择本地 Provider；它们不属于本次 API 部署的必需项。

在切换前先运行[独立组件验证](../evaluation/retrieval_components/README.md)，再另行进行完整 Dev 复测。

### 3. 初始化与启动

先初始化一个管理员账号，密码由终端交互输入，不使用内置账号密码。

```bash
python -B -m harness.backend --data-dir .local/workspace bootstrap-admin admin@example.com
```

每个新终端先进入克隆后的仓库根目录。终端一运行 API。

```bash
source .venv/bin/activate
set -a
source .local/runtime.env
set +a
python -B -m harness.backend --data-dir .local/workspace serve --host 127.0.0.1 --port 8000
```

终端二运行后台导入、归属、索引和已入队的后续任务，使用相同工作区。

```bash
source .venv/bin/activate
set -a
source .local/runtime.env
set +a
python -B -m harness.backend --data-dir .local/workspace worker --qa-index
```

API 与 Worker 的命令都在仓库根目录执行，并指向同一个数据目录。

```bash
curl http://127.0.0.1:8000/healthz
```

健康检查分别返回 SQLite、Worker 心跳和本地 Embedding 可用状态。模型就绪且 Worker 正常执行后总体应为 `ready`；该接口不验证生成服务的凭据或实际回答质量。API 交互文档位于 <http://127.0.0.1:8000/docs>。

新工作区从空资料开始，可以登录并创建团队。要复现报告中的二十项目场景，需要另外导入演示数据；Git 克隆不会带入本机数据库、模型缓存和账号状态。

### 4. 启动 React 前端

在与后端并列的位置克隆前端，进入其中的 `frontend` 目录。

```bash
cd ..
git clone https://github.com/linsh63/super-employee.git
cd super-employee/frontend
npm ci
```

保存以下内容到前端的 `.env.local`。

```dotenv
VITE_DATA_MODE=api
VITE_API_PROXY_TARGET=http://127.0.0.1:8000
```

```bash
npm run dev -- --host 127.0.0.1 --port 5177 --strictPort
```

打开 <http://127.0.0.1:5177>，使用初始化账号登录。浏览器经 Vite 将 `/api/v1` 代理到后端。切换环境配置后需重新启动前端开发服务器。

仅预览产品界面与已保存的演示问答时，可在前端目录使用 Mock 模式，无需启动 Python 后端，也不会产生新的模型问答。

```bash
VITE_DATA_MODE=mock npm run dev -- --host 127.0.0.1 --port 5177 --strictPort
```

远程服务器部署时，在自己电脑执行端口转发，把 `user@server` 替换为实际服务器账号。

```bash
ssh -N -L 5177:127.0.0.1:5177 -L 8000:127.0.0.1:8000 user@server
```

随后仍从本机打开上述地址。当前命令是本地或演示环境的开发启动方式。

## 测试与样例

本节命令均在后端 `compose` 仓库根目录执行。若上一节停留在并列的 `super-employee/frontend`，先运行 `cd ../../compose`，再运行 `source .venv/bin/activate` 并加载 `.local/runtime.env`。

### 不调用模型的检查

以下评测使用仓库自带的固定样例与 Mock 输出，验证评分逻辑，不代表真实模型效果。

```bash
mkdir -p .local/checks
python -B -m harness.evaluation \
  --suite evaluation/m0/zh_cases.json \
  --mock-replies evaluation/m0/zh_mock_replies.json \
  --output .local/checks/mock-report.json
```

可以运行后端接口测试，使用临时数据库及测试替身。

```bash
python -B -m unittest discover -s tests -p 'test_backend.py' -v
```

### 真实反馈、发布与回归

加载模型配置并准备好本地模型缓存后，可运行独立后台闭环验收。该命令会创建隔离工作区并调用真实生成模型，保存新的报告，不覆盖在线演示库。

```bash
python -B -m evaluation.m3.smoke_live --output-root .local/checks
```

完整问答比较和混合来源评测入口分别见 [问答评测说明](../evaluation/m4/README.md) 与 [混合来源评测说明](../evaluation/m5_mixed/README.md)。它们需要对应的冻结题集，启用独立裁判时还需配置 `JUDGE_BASE_URL`、`JUDGE_MODEL`、`JUDGE_API_KEY` 和模型家族。

### 导入二十项目演示

该步骤需要另行准备演示复用包和完整的中文原始资料目录，它们不包含在默认 Git 工作区中。使用一个尚未创建的新目录导入，避免覆盖已有数据。

```bash
python -B -m evaluation.m5_mixed.final_demo \
  --workspace .local/ecommerce-demo seed \
  --bundle /path/to/ecommerce-618-demo-reuse \
  --workspace-bench /path/to/task_lite_clean_cn
```

将两个 `/path/to/` 参数替换为实际材料位置。导入会创建团队、项目、资料和本地演示账号，账号信息存入该工作区的 `accounts.json`。随后将 API 和 Worker 的 `--data-dir` 同时改为 `.local/ecommerce-demo`。主群演示绑定和本地授权推进不等于真实飞书邀请，真实账号和群仍需单独核验。

## 飞书接入

本节也在后端仓库根目录执行，并使用已激活的后端虚拟环境。飞书属于可选外部接入。先在飞书自建应用中启用机器人、长连接和所需权限，再建立站内团队、成员身份映射和主群或额外来源绑定。主群承担参与关系，额外来源提供材料。

官方 SDK 另行安装到本地目录。已核对的 SDK 为 `lark-oapi 1.9.0`，其 WebSocket 依赖范围与后端依赖锁不同，因此使用独立目标目录加载。

```bash
python -m pip install --target .local/feishu-sdk 'lark-oapi==1.9.0'
export PYTHONPATH="$PWD/.local/feishu-sdk${PYTHONPATH:+:$PYTHONPATH}"
```

以下参数由本地环境提供。首次身份核验时先配置 `FEISHU_APP_ID` 和 `FEISHU_APP_SECRET`，团队级自动接入配置在身份同步完成后启用。

| 参数 | 用途 |
| --- | --- |
| `FEISHU_APP_ID`、`FEISHU_APP_SECRET` | 应用身份与凭据 |
| `HARNESS_FEISHU_TEAM_ID`、`HARNESS_FEISHU_TENANT` | API 服务端的团队与租户关联，用于来源选择等能力 |
| `HARNESS_FEISHU_CALENDAR_IDS` | 可选的已授权共享日历，多个以逗号分隔 |

### 首次建立身份与主群关系

1. 在飞书创建一个真实项目群，加入机器人和操作管理员；群内其他人员先注册站内账号并加入同一团队。首次部署的 API 暂不配置 `HARNESS_FEISHU_TEAM_ID`，先完成下述引导。
2. 操作管理员在网页创建团队。打开后端 `/docs`，调用 `/api/v1/auth/login` 获取本人的访问令牌，通过页面的 Authorize 授权。调用 `/api/v1/teams/{team_id}/projects`，以真实飞书 `chat_id` 登记首个项目主群，使用下方请求体。团队和项目标识由 API 返回。
3. 把主群、站内项目和所有群内人员的映射填入 `.local/feishu.json`。`members` 必须包含操作管理员在内的所有非机器人账号，且这些账号均已加入该团队。
4. 执行名单核验，再逐个执行成员同步。`--verify-only` 只核验名单，不会完成站内飞书身份写入；`--sync-member` 在真实群名单核验后写入成员身份和相应访问关系。
5. 管理员身份同步成功后，再为 API 配置 `HARNESS_FEISHU_TEAM_ID`、`HARNESS_FEISHU_TENANT`，重启 API。之后即可使用前端群列表创建更多项目、追加来源，并按条件启用会议监听。

首个项目登记请求体如下，使用真实群标识，调用同步的项目创建接口。

```json
{
  "name": "首个项目",
  "bound_group_ids": ["<真实飞书chat_id>"],
  "new_external_groups": [{
    "id": "<真实飞书chat_id>",
    "platform": "feishu",
    "platformLabel": "飞书",
    "groupName": "首个项目群",
    "isMultiProject": false
  }]
}
```

长连接配置文件 `.local/feishu.json` 使用以下结构，将占位符替换为已核验的站内外身份和绑定。

```json
{
  "tenant_key": "<飞书租户标识>",
  "bot_open_id": "<机器人open_id>",
  "operator_email": "admin@example.com",
  "members": {
    "<管理员open_id>": "admin@example.com",
    "<成员open_id>": "member@example.com"
  },
  "rooms": [{
    "chat_id": "<群chat_id>",
    "name": "项目群",
    "project_ids": ["<站内项目ID>"]
  }]
}
```

加载相同模型环境后，先核验群名单，再为管理员和已有成员逐一补同步，最后运行监听器。下面的 `CHAT_ID`、`ADMIN_OPEN_ID`、`MEMBER_OPEN_ID` 需替换为真实值。

```bash
python -B -m harness.channels.feishu_live \
  --data-dir .local/workspace --config .local/feishu.json --verify-only

python -B -m harness.channels.feishu_live \
  --data-dir .local/workspace --config .local/feishu.json \
  --sync-member CHAT_ID ADMIN_OPEN_ID

python -B -m harness.channels.feishu_live \
  --data-dir .local/workspace --config .local/feishu.json \
  --sync-member CHAT_ID MEMBER_OPEN_ID

python -B -m harness.channels.feishu_live \
  --data-dir .local/workspace --config .local/feishu.json
```

普通消息经获授权的来源绑定收录，主群成员事件用于相应授权，提及机器人可触发问答。会议自动入会需团队参数、事先绑定、主持授权和相关事件，在连续监听命令上追加 `--meeting-team-id <站内团队ID> --auto-join-bound-meetings`。

项目主群还须订阅 `im.chat.member.user.deleted_v1`（用户主动退出或被移出群聊），并使订阅配置生效；SDK 已注册这一回调。收到事件后撤销该成员在对应项目的访问权限，原文、附件、检索及历史回答按当前权限重新核验。API 与群监听器启动后会定期核对主群名单，约每 30 秒补偿一次漏事件；前端约每 5 秒检查当前权限，撤权后清除旧项目和回答缓存。平台请求耗时和在途任务会影响实际延迟。

消息撤回须另行订阅并使 `im.message.recalled_v1` 生效；SDK 已注册该回调。事件不含操作者身份，按已验证应用、企业、群聊和消息 ID 处理，不要求撤回者匹配站内账号。服务端同步保存撤回墓碑并更新权限修订，原文、Space 归档、检索、话题上下文及依赖审核/发布源停止读取，晚到和重放事件不能恢复内容。原始文件及审计保留；已批准审单仍锁定，不把消息撤回当作业务规则作废。必须同时升级并重启 API、Worker 和监听器，指向同一工作区；仅处理收到的撤回事件，不能补齐平台未投递的历史。详见[阶段记录](experiments/feishu-message-recall.md)。

群聊写入状态机继续通过 `HARNESS_WRITE_ADMISSION_MODE=topic_state_machine` 显式启用，默认仍为baseline。新版API、Worker与监听器共同保存回复坐标和窗口执行记录；启动时新增表并仅补齐旧事件中实际保存的坐标，不重写原文。过期窗口记为失败而非自动重复调用模型。有全部来源当前读权的成员可用 `python -m harness.schedule writing-windows TEAM_ID` 查看，再用 `writing-window WINDOW_ID` 与 `writing-window-retry WINDOW_ID` 检查或整体重试。命令沿用登录会话，详见[回复与窗口恢复](experiments/chat-replies-and-window-recovery.md)和[接口说明](API-SCHEDULE.md#群聊窗口与恢复)。

退出主群也会收回同项目的旧 Owner/member 访问关系，不因残留角色保留资料访问权；其他项目和团队通用资料不受影响。退出额外来源群不等于退出项目。重新加入主群并完成核验后可恢复原项目角色。迁移新增 `feishu_project_access` 表记录已核验来源和撤销状态，不删除原始资料；旧成员关系在首次成功核对后按已知身份逐个同步，不凭缺失或不完整名单全员撤权。升级时使用新版 API、监听器与前端，保持同一服务端工作区。

项目页面的“关联群聊 → 更换”可切换主群，无需重启监听器或修改 JSON。服务端核验新群后原子更新权限并停用旧路由，历史收录记录保存在 `feishu_room_archives`，新绑定起点保存在 `feishu_binding_epochs`。重新切回曾绑定的群时创建新的收录入口，避免旧事件混入；这些新增表不会改写原文和引用 ID。监听器启动时从数据库解析配置中项目的当前主群，旧 JSON 内的群 ID 不会将已换好的项目绑回去。首次账号引导与应用凭据仍使用原有配置方式，尚未实现全套企业安装管理。

同一群在 Space 的增量收录统一显示为稳定群归档，新消息追加到该文档。升级时新增 `feishu_group_archives`，从可确认的实时/历史群来源登记归档身份；无需重新导入、改写原文或重做旧索引。后台仍逐条保存原始事件，前端按每条权限显示正文、作者和时间。团队、应用或租户不同的群不会合并；主群换出再换回时，原有可见历史和新消息仍可位于同一稳定入口。导入的独立历史文档不因标题相同自动合并。

群生命周期还须订阅并使以下事件生效：`im.chat.member.bot.added_v1`、`im.chat.member.bot.deleted_v1`、`im.chat.disbanded_v1`。来源已绑定时，移除机器人或解散群的通知不依赖操作者注册站内账号；后台按应用、租户和群身份处理。收到可靠失效通知即暂停对应来源并停用实时路由，保留历史。主群失效还暂停项目资料访问，负责人仍可从原“更换”入口接入新群。

后台同时调用群信息和 `members/is_in_chat`，并核验完整名单，以补偿漏事件和保留历史的解散方式；网络超时、限流或不完整名单不凭空判为群解散。重新邀请机器人并通过当前平台核验后恢复合法访问，更新原始受众并恢复可合法处理的待导入资料，不重发旧回复。新增 `feishu_group_states`、`feishu_group_events` 和 `runtime.access_revision` 保存状态、事件收据与权限修订，重启不会清掉失效状态。升级时同步更新 API、后台 Worker、监听器和前端，统一工作区后再联调。

会议来源的统一进度由 API 从同一工作区的会话、容器、子源任务和检索索引计算；必须继续运行带问答索引的后台 Worker，不能把配置已保存或妙记 `imported` 当成完成索引。升级 API 会迁移会议归档视图，使重新绑定的旧妙记在平台核验完成前保持不可读，不改变历史业务表值。来源列表打开期间读取进度，代码升级后同步重启 API、Worker 并更新前端。

CRUD 一致性升级还会为 `runtime` 增加 `team_revision`、`content_revision`，迁移 Space 新版本激活触发器。权限失效、目录更新和内容发布分别刷新，避免普通改名中断回答。触发器在归档范围退出后仍允许共享文档其他项目的新版本激活。升级必须同步 API、后台 Worker 和前端，指向同一工作区；迁移只添加必要结构和替换触发器，不批量改写历史业务值。文档、项目与会话删除仍按原权限和保留规则执行，不等同删除审计原件。

妙记任务的 INFO 日志使用 `feishu_minutes_import`，记录导入 ID、项目 ID、重绑、原文入库、快照复用、重试核验与固定错误码；不输出凭据、原文或完整平台响应。常规 `serve` 入口已启用 INFO 日志，可将标准输出/错误保存在服务端受限日志目录。独立部署应自行配置日志轮换。

API 常驻任务负责会议维护：已完成妙记约每 60 秒进入核验；已知日历及同场录制关联约每 30 秒核验一轮，实际延迟还受队列、网络和平台限流影响。目录保留稳定日历/日程 ID，已知日程即使离开未来 30 天窗口仍可直接核验。核验结果和租约保存在服务端数据库，重启不重建绑定，不需要浏览器保持打开。后台 Worker 继续负责新快照的处理与索引，飞书监听器继续负责事件与会中收录，三者必须指向同一工作区。

新增会议维护表保存读者初始授权、当前核验结果、日程身份、入会快照、租约及录制关联。升级 API 时自动创建，既有业务表旧值不批量改写。使用 INFO 日志 `feishu_minutes_check`、`feishu_calendar_observed`、`feishu_meeting_admission_denied` 和 `feishu_meeting_artifact` 回查处理阶段。录制关联使用官方 `GET /vc/v1/meetings/{meeting_id}/recording`，需要 `vc:record:readonly`；未授权时保留两份来源，不影响各自合法收录。不要仅凭同名会议、相似正文或目录暂时为空推断来源身份和授权。

API 进程启用飞书来源选择时，也需加载 SDK 的 `PYTHONPATH` 和团队配置。各进程使用同一应用时集中使用一条事件长连接，避免事件被分发到其他测试监听器。详细配置、事件及权限说明见 [飞书渠道文档](../harness/channels/README.md)。
