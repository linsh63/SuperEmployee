# 团队 Bot 配置（M2-A）

使用现有站内登录会话与 `/api/v1` 前缀。配置按团队隔离，不授予项目或来源读权。

| 方法 | 路径 | 权限 |
| --- | --- | --- |
| GET | `/teams/{team_id}/bot-settings` | 本团队成员可读；非成员返回404 `not_found` |
| PUT | `/teams/{team_id}/bot-settings` | 本团队owner/admin可写；普通member返回403 `team_admin_required` |

请求仅接受以下顶层snake_case字段，能力对象内部保留前端的camelCase键：

```json
{
  "autonomy_level": "manual",
  "capabilities": {
    "groupQaZeroLeak": true,
    "silentChangeMonitor": true,
    "autoArchiveMeetings": true,
    "permissionedFileSend": true,
    "teamMemory": false,
    "scheduledDigest": false
  },
  "expected_revision": 0
}
```

`autonomy_level`只允许`manual / auto / full_access`。字段均可省略；能力对象支持按已知键局部更新，未提供的键保留当前值。存储与响应始终包含完整六键。未知字段、未知能力、非布尔能力值、负数或非整数revision返回422。

响应字段为`team_id, autonomy_level, capabilities, revision, updated_by, updated_at`，其中时间为Unix秒。旧团队未保存过配置时GET返回默认manual、上述六个能力值、revision=0，updated_by/updated_at均为null；GET不会创建设置行或推进修订。成功PUT在同一事务内保存设置、推进配置revision和团队修订并清缓存；首次写入revision=1。传入expected_revision且不匹配返回409 `bot_settings_conflict`，失败不产生部分更新。未传expected_revision时按数据库串行执行更新。

M2-A 只落地配置存储。后续 M2-C 增加了默认关闭的 `HARNESS_BOT_AUTOMATION_ENABLED`：关闭时上述配置不会触发免审或额外 M1 入队；开启后按团队档位执行两阶段免审，`teamMemory=true` 可以触发审核后的 M1 提取，但不会开启 Chat 记忆注入。完整规则、同事务熔断和异议入口见 [两阶段免审与异议回退](API-AUTONOMY-GATE.md)。前端未在这些阶段修改。

审核详情新增`initiator_user_id`与`approval_mode`：普通已鉴权群消息使用room_messages.actor_id，代录者或创建审单的执行人不能替代原发言人；会议来源保持null，单作者文档使用有效的sources.imported_by。多人支撑证据以主来源作者为发起人，不改变发审、去重、投票或发布行为。无鉴权消息作者的历史群聊容器保持null，不推断上传者就是发言人。

旧审单的initiator_user_id、domain_key、policy_id、auto_approval_state默认null，approval_mode默认manual_vote，不凭历史文本回填身份。数据库启动时增量创建设置表并添加审计列，保留已有原文、审单、投票和来源ID。
