# 写入机制真实联调：2026-12-17

本轮在本机隔离工作区执行真实飞书与DeepSeek联调，不接入前端，不切换全局默认模式，不修改旧演示库。已按[完整自主验收清单](live-writing-self-acceptance-20261217.md)完成全部 1–14 步真实飞书与 DeepSeek 闭环验收（保存至 `checkpoint final`），仅第 12 步“失败窗口显式重试”因 8/8 窗口全部一次成功而记为“真实场景未触发，离线回归已通过”。

## 运行环境

- 工作区与运行记录：`.local/feishu-writing-integration-20261217/`，数据库位于其 `workspace/`。
- API：`http://127.0.0.1:8031`；tmux：`superemployee-live-integration:run`。
- 模式：仅本轮服务显式启用 `topic_state_machine`。问答/写入模型为官方DeepSeek的 `deepseek-flash`，沿用已通过冻结复测的提示与协议处理。
- 网络：加载服务器 `terminal-cn2/env.sh`，经127.0.0.1:7892；未改动7890或编辑器配置。
- 编码、重排沿用本地BGE缓存，在GPU上计算，无需硅基流动Key。真实本地组件自检已完成：编码512维，编码与重排均报告cuda；两个候选重排通过。
- DeepSeek与飞书凭据只保留在控制器及所启动进程的内存/环境中，不写入配置、参数、结果或日志。站内测试账号通过正式认证接口登录，会话也只保留在控制器内存中。

## 已验证与待执行

| 项目 | 当前证据 | 状态 |
| --- | --- | --- |
| 官方API网络 | 无Key请求DeepSeek收到401，飞书返回HTTP响应，仅说明接口可达 | 已验证 |
| 真实模型凭据 | 原客户端收到JSON模型输出，约1.126秒 | 已验证 |
| 飞书凭据与应用身份 | 官方SDK读取机器人身份，约3.163秒；匹配原已核验应用 | 已验证 |
| 群目录 | 读取机器人已加入的群；新增测试群后目录从25更新到26，未发送消息或邀请 | 已验证 |
| 隔离API与登录 | 独立团队、两名测试成员与无关用户；API在线，登录通过 | 已验证 |
| GPU组件 | 真实本地编码和重排各一次，结果见retrieval-health.json | 已验证 |
| 指定测试群绑定、实时连接 | SuperEmployee 写入联调，完整名单核验2人，项目绑定及长连接成功 | 已验证 |
| 讨论静默、回复收敛送审 | 首窗discussing且0审单；次窗真实parent_id回复，生成1项pending，2份证据，保留800元及外包例外 | 已验证 |
| 净票达到2、发布与问答变化（步骤3–5） | 投票前问答 `insufficient_evidence`、`outsider` 全 404；净票 `1→0→2(approved)` 发布 `P0`，反悔投票 `409 review_locked`；发布后成员问答准确引用 `P0`，双 `ack` 幂等 | 已通过 |
| 迟到附和、实质改口与增量追加（步骤6–7、9） | 迟到附和与普通消息 A/B 均 `no_review`（0 误弹、同归档追加）；800→900 新建待审 `R1`，`R0` 保持 `approved`，问答仍以 800 元为准 | 已通过 |
| 物理撤回与传递依赖停读（步骤8、13） | 补订并发布 `im.message.recalled_v1` 后，撤回 `R1` 证据使 `R1` `404`/`superseded` 且 `R0` 不受影响；最后撤回 `R0` 原始提案使 `P0`/`R0` 均 `404`、问答转 `insufficient_evidence`（未脑补恢复 500 元），服务端审计仍保留 `R0=approved` | 已通过 |
| 退群重进、换绑与重启恢复（步骤10–12） | `member_left`/`member_joined` 实时收权与复权；两次 `rebind` 均 `204` 无需重启，新旧群分流与原归档追加稳定；隔离监听器重启（PID `1145223→1210013`）无损恢复；8/8 窗口一次成功（失败重试记“真实场景未触发，离线回归已通过”） | 已通过 |
| 移出机器人暂停访问（步骤14） | `bot_removed` 实时触发，全员对项目 `sources`/`pending`/`probe` 均 `404`、Space 为空，历史审计保留 | 已通过 |

群监听及其附带Worker已启动。健康检查中的worker状态也受空闲心跳约定影响，不能仅凭API可访问或一条健康字段就认定收录已经通过，实际通过以平台事件、入库及窗口证据为准。

## 启动时发现的导入问题

独立凭据检查先导入 `harness.qa.providers`，触发 `harness.backend.__init__` 立即导入HTTP应用，再经chat回到尚未初始化的providers，产生循环导入。它发生在联网前，与Key无关。

最小修复是将backend包的 `create_app` 公共导出延迟加载，仍返回原API工厂，不改提示词、业务判断、数据库或权限。先用独立子进程复现，再验证模型优先导入和原工厂导出；相关12项回归已通过。最终全量842/842项通过，68个模块，0失败、0错误、0跳过，约304秒，源码指纹一致；结果在运行目录的regression/保留。这是工程回归，不计作真实平台验收。原控制器在内存中保留凭据，直接重试通过，无需再次输入。

## 实际交互安排

1. 使用用户指定的专用群，核验机器人及顾明远、许知夏的不可变身份和完整名单；不凭群名猜身份、不沿用旧群绑定。
2. 先发送“暂不定案”的业务提案，等第一窗处理后核对没有提前发审；再明确回复原消息，使第二窗承接数值、例外与确认条件。
3. 核对审核陈述和原文依赖，再通过站内认证API投票，核对第一票未通过、第二票通过锁定。相同问题在发布前后及新会话中复查，保存run_id、引用与时间。
4. 使用真实客户端撤回消息、执行测试成员退群等操作，检查来源、Space接口、审核及问答依赖停读。只在专用测试群进行，不删除旧演示资料。

后续结果以实际接收事件与业务接口返回为准。真实平台未操作的场景保留为待验收，不用伪造回调代替真实联调通过。

## 2026-12-17 完整验收结论（步骤 1–14）

- **结论**：14 项端到端真实平台验收全部通过，所有多角色 HTTP 快照与检查点保存在运行目录 `.local/feishu-writing-integration-20261217/acceptance-results/`（含 `before-vote`、`approved`、`late-echo`、`revision-pending`、`revision-evidence-recalled-v2`、`archive-append`、`employee-left`、`employee-rejoined`、`rebound-to-backup`、`rebound-back`、`before-restart`、`after-restart`、`approved-evidence-recalled`、`bot-removed`、`final`）。
- **关键实测发现（上线必查清单）**：第 8 步首次物理撤回时，监听日志未收到事件，定位为飞书开放平台应用尚未订阅 `im.message.recalled_v1`。在开放平台补订并发布新版本后，无需重启监听器，通过撤回许知夏第 7 步回复立即触发 `feishu_event_applied kind=message_recalled` 并验证通过。后续上线真实飞书应用前，必须订阅并发布版本启用以下 5 项事件：`im.message.receive_v1`、`im.message.recalled_v1`、`im.chat.member.user.deleted_v1`、`im.chat.member.user.added_v1`、`im.chat.member.bot.deleted_v1`。
- **边界声明**：本轮 8 个真实写入窗口全部一次 `completed`、0 失败，因此第 12 步中的“失败窗口显式重试”按规范记为“真实场景未触发，离线回归已通过”；同样不等于验证模型执行中进程硬崩溃，该路径仍由已有离线回归覆盖。
