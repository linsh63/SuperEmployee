# Team Pulse 渠道协议边界

站内和外部交互最终共享业务事件契约。当前适配模块负责将已验证的外部报文转为统一事件，或把业务层授权后的投递请求转为平台请求与回执。调用方注入报文验签或已认证连接的验证钩子，发送由注入的传输实现执行。私聊消息在解析层排除。

| 平台 | 入站 | 出站或取数 |
| --- | --- | --- |
| 飞书 | 群文本、机器人进群、已知群卡片动作，保留租户、应用、消息和话题坐标。 | 群文本、互动卡片、来源消息回复，群成员分页加载返回完整性标记。 |
| 企微 | 群文本及群模板卡片动作，保留 `chatid`、发言人、消息 ID 与回调序号。 | 同回调回复或主动群发送，使用匹配序号的 WS 回执。 |
| QQ | 官方群 @ Bot 事件，群成员 ID 与私聊账号命名空间分离。 | 群文本，区分主动发送与带原消息、序号的回复。 |
| 腾讯会议 | 会议结束、云录制完成、转写和智能纪要结果。 | 授权下的纪要或转写段落查询。会议产生的后续通知通过绑定的通知渠道处理。 |

入站接纳、平台接受发送和业务授权是三种独立结果。处理方提交收件事务后才能创建 `InboundAck`。适配器解析到卡片动作时只产生外部身份下的动作声明。飞书群成员返回未知、分页不完整或受平台安全策略裁剪时，`complete` 为假。平台返回畸形回执或网络失败时，`OutboundReceipt` 返回未知，业务层据此决定恢复。适配层契约测试使用注入传输。真实租户的事件覆盖、验签、平台配额和发送能力须另行联调。

参考 [软件接入调研](../../../compose_ref/harness/integrations/CHANNEL-INTEGRATIONS.md) 与 [渠道实现选读](../../../compose_ref/harness/integrations/PERSONAL-AGENT-INTEGRATION-PATTERNS.md)。

## 飞书测试版收发验证

`python -m evaluation.feishu_smoke` 通过官方 Python SDK 建立长连接。已在本机参考 SDK `2bff3fb`（MIT）上核对事件结构。测试版凭据由终端中的 `FEISHU_APP_ID` 和 `FEISHU_APP_SECRET` 提供。默认只记录群聊坐标，消息正文无需落盘。出现 `Feishu long connection connected` 后，在测试应用的「事件与回调」选择长连接并保存，再订阅接收消息 `im.message.receive_v1`。

在测试群发 `@SuperEmployee ping`，日志给出 `chat_id` 和被提及的 `open_id`。要验证回复，可重启监听并加 `--reply-chat <chat_id> --bot-open-id <open_id>`。只有指定群内、明确提及该 Bot 的 `ping` 会触发固定回复。业务入库和问答接入另行验收。 [官方 Python SDK 长连接](https://open.feishu.cn/document/server-side-sdk/python--sdk/handle-events)

启动长连接超过 25 秒会退出并报告超时。若服务器直连 WebSocket 不稳定，先配置终端的 HTTPS 代理，再加 `--ws-proxy` 启动。连接日志保留结果，过滤 SDK 打印的带临时凭据的 WebSocket URL。

## 飞书项目群联调

准备已导入历史群聊、文档和纪要的隔离 Harness 工作区。使用测试版自建应用及其凭据，本地配置已核验的飞书身份和站内账号。以下是配置形状。

```json
{
  "tenant_key": "<测试企业标识>",
  "bot_open_id": "<机器人 open_id>",
  "operator_email": "importer@example.com",
  "members": {
    "<测试成员 open_id>": "user-3@example.com"
  },
  "rooms": [{
    "chat_id": "<测试群标识>",
    "name": "618 专项测试群",
    "project_ids": ["<后端项目 ID>"]
  }]
}
```

配置文件放在本地工作区，凭据通过终端环境提供。使用已安装的官方 Python SDK 和 Harness Python 环境启动。

```bash
python -B -m harness.channels.feishu_live \
  --data-dir .local/feishu-test/workspace \
  --config .local/feishu-test/config.json \
  --ws-proxy
```

Worker 按绑定群接收 `im.message.receive_v1`。普通文本追加到群记录，通过写侧异步切分和索引。首个附件闭环验收 UTF-8 Markdown 或纯文本。专属群按绑定归档，协作群仅在配置的项目范围内做归属和分段。成员提到 Bot 才触发回答。收到文件尚未完成索引时，明确索要该文件可获得处理状态。单项目原文件回传前会重新核对群成员和读取权。

答复投递优先核验专属群绑定。仅使用该项目全员可见资料的答复可以直接回群，即使群名单尚未全部映射。附加来源权限的资料和协作群答复仍核对全员权限。群内不能公开时，Bot 使用原提问者的飞书 `open_id` 发送私信，发前复核本人权限。缺证和澄清留在原群。私信接收人须在测试应用的可用范围内。 [飞书发送消息](https://open.feishu.cn/document/uAjLw4CM/ukTMukTMukTM/reference/im-v1/message/create)

测试版需要普通群消息、群成员查看、消息读取、资源上传和机器人发消息权限。测试应用下载消息附件时，飞书返回的可满足权限包括 `im:message.history:readonly`。运行期间可查看 `feishu_events`、`feishu_files` 和 `feishu_deliveries` 的处理状态，回复发出后保留飞书消息回执。配置使用预先绑定的演示身份。 [消息权限](https://open.feishu.cn/document/uAjLw4CM/ukTMukTMukTM/reference/im-v1/guide/faq) · [群成员接口](https://open.feishu.cn/document/server-docs/group/chat-member/get)

### 项目主群授权与退群撤权

进群事件 `im.chat.member.user.added_v1` 会走同一条持久化事件队列。Worker 核对主群绑定、站内身份映射和完整群成员名单，给事件里的已入团队成员补上对应项目的 `member` 权限。Demo 预先用显式 `shared` 成员关系表示已加入团队。重复事件去重，已有项目角色继续按数据库读取。当前演练用模拟回调和群名单，通过实际资料列表、原文和问答接口验收。真实回调需在飞书测试版订阅用户进群事件。 [飞书进群事件示例](https://open.feishu.cn/community/articles/7309039319054106652) · [群成员接口](https://open.feishu.cn/document/server-docs/group/chat-member/get)

对新版 Team 项目，专属群绑定由该团队负责人或管理员管理，进群账号须已加入对应团队。可在启动命令后加 `--verify-only` 检查真实飞书群名单并退出。对于绑定前已经进群的成员，可用 `--sync-member CHAT_ID OPEN_ID` 从官方名单补同步一次。同一账号须匹配已核验的服务端身份或首次引导映射，且群名单须完整；这两个操作均无需调用大模型。运行器优先使用当前应用和租户下已核验的数据库身份。

同时订阅 `im.chat.member.user.deleted_v1`，它覆盖主动退群和被移出。事件持久化后由 Worker 处理：当前完整名单确认已离群，或已收到退群事件但名单暂不可用时，撤销对应 Team 项目访问；延迟事件遇到名单已确认重新入群时不误撤权。API 和长连接 Worker 另有约 30 秒的名单对账，补偿漏事件和重启期间的变化。部分、截断或失败的名单不会被当成全员退群；未映射成员不妨碍完整平台名单撤销已知离群者。完整分页没有可选 `member_total` 时仍可使用，若平台提供总数则必须匹配。 [群成员接口](https://open.feishu.cn/document/server-docs/group/chat-member/get) · [出群事件说明镜像](https://feishu.fate.red/group/chat-member/event/deleted-events)

项目资料授权以主群当前成员身份为准，同项目旧角色不能绕过退群。授权来源和撤销状态写入 `feishu_project_access`，其他项目和团队通用权限不受影响。此行为不适用于仅承担材料收录的额外来源群。迁移不删除原文或历史问答；旧回答和引用按当前权限过滤。已完成离线事件、数据库、API 和浏览器回归，平台真实订阅及退群投递需在对应企业另行联调。

主群可通过现有项目页面更换。换绑前核验新群和操作者，事务内重算已核验成员权限、停用旧路由；仍在新群的原项目成员保留角色。`feishu_rooms` 只保存当前实时路由，旧路由移入 `feishu_room_archives`，原始容器、消息、文件与引用继续留存。新群由运行器读取数据库动态接管，重启时也以数据库当前主群为准，不由旧 JSON 覆盖。再次绑定同一群采用新的入口和绑定起点，旧绑定的迟到消息不能混入。旧群若仍作为其他项目的额外来源，仅向那些显式绑定项目供稿。平台时钟沿用 SDK 已有的校时能力。

Space 按群使用稳定归档条目展示已收录消息，不再为每条实时群消息增加一个列表文件。归档映射以团队、应用、租户和 chat_id 为键，与每次绑定使用的 room_id 分开；换绑不改旧事件，换回同群也不打散其可见历史。归档逐消息保留作者、时间及真实引用来源，多项目消息仅显示当前身份可见的片段。追加新消息不改变旧索引的 ID、正文和字符范围。完整原文、单条来源接口和原始消息链接仍可用。

### 群失效与重新接入

SDK 订阅机器人进群、被移出和群解散。移除/解散事件通过独立持久收据处理，在回调入库时先停供，不等待模型或普通消息队列；无需将飞书操作者映射成产品成员。状态限定应用、租户和群，其他应用的 Worker 不消费该生命周期队列。失效后原入口退休，原文与引用保留；主群关联项目暂停资料访问，额外来源仅停用自身证据。原受众与现有角色作为待核验的历史保留，不能绕过失效状态读取。

恢复以平台当前群状态、应用在群身份、完整名单和站内已核验身份为依据，重新计算合法成员和原始受众；不凭旧名单恢复已经离群者。旧响应、重复事件或先前邀请不能覆盖更新状态；解散状态不自动恢复。来源恢复后设置新的收录起点，断开期间的迟到消息不会冒充新收录。对仍具备合法处理权限的原始导入，可恢复因暂停产生的失败任务，保留原 ID；不会复活已取消的外部回复。

平台对账约每 30 秒运行，有限并行核对来源，实际延迟受平台与网络影响。通过群信息的 `chat_status` 识别解散，使用应用身份的 `members/is_in_chat` 判断机器人是否仍在群中；保留群历史的解散方式可能没有对应事件。 [机器人移出事件](https://open.feishu.cn/document/uAjLw4CM/ukTMukTMukTM/reference/im-v1/chat-member-bot/events/deleted) · [群解散说明镜像](https://feishu.fate.red/group/chat/events/disbanded) · [群状态字段镜像](https://feishu.fate.red/group/chat/get-chat) · [应用在群判断](https://open.feishu.cn/document/server-docs/group/chat-member/is_in_chat)

### 项目的额外飞书群来源

把 Bot 已加入的独立协作群用真实 `chat_id` 登记为项目额外来源。Team 接口 `PUT /api/v1/teams/{team_id}/projects/{project_id}/data-sources` 接收完整的来源列表。如果协作群尚未登记，在同一请求中通过 `new_external_groups` 添加飞书群记录，令 `data_sources` 中 `kind=group_chat`、`provider=feishu` 的配置以 `externalRefId` 指向这个群 ID。

Worker 收到该群的普通文本后读取当前数据来源配置，使用现有群名单核验、原文归档及项目索引。真机试跑时，连接操作员需要在该群中、有对应项目写权限和团队管理权限，群名单须可核验并映射为站内账号。Space 显示飞书来源和实际发送人。移除来源后停止处理该群新消息，对应项目也失去对该群已有资料的访问。只有专属主群的进群事件授予项目成员权限。

部署时在 Web API 的服务端环境配置 `HARNESS_FEISHU_TEAM_ID`、`HARNESS_FEISHU_TENANT` 和该飞书应用的凭据。服务启动后预同步 Bot 的群和成员名单，每轮完成后约 15 秒再同步。Team 管理员凭已验证的飞书身份访问 `GET /api/v1/teams/{team_id}/feishu/groups`，接口从最近的名单筛选该管理员和 Bot 都在的群。还没有可用名单时返回 `ready: false`。Team 的主群和额外来源选择器使用同一群列表。

选中的主群和额外来源回填原表单。飞书项目可通过 `POST /api/v1/teams/{team_id}/project-requests` 提交，服务保存请求后立即返回 202，后台用飞书接口重新核验。提交者通过 `GET /api/v1/teams/{team_id}/project-requests/{request_id}` 读取状态，核验成功后才创建真实项目和初始授权。新主群收到首条适用事件时由 Worker 按项目绑定自动加载。Space 读取已归档消息时使用记录里的发送时间及成员姓名。
