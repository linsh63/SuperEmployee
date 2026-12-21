# 两阶段免审与异议回退（M2-C）

## 启用边界

`HARNESS_BOT_AUTOMATION_ENABLED` 默认 `0`。仅 `1 / true / yes / on`（不区分大小写）开启，之后才读取团队自动化档位参与自动审批。不开启时不标记免审、不自动发布、不因团队记忆设置额外入队、不运行自动化失效巡检；原有 M1 环境开关仍按原契约工作。Chat 和 M1 自动提取的原有默认开关没有改变。

API、飞书监听和 Worker 应使用同一套环境开关；不要只给其中一个进程开启自动化。

本阶段没有修改前端、Chat Prompt 或 `chat_topics.py`。原始来源与 Space 原文继续保留；自动审批、异议和提醒都追加在治理记录上。

## 两阶段门控

写入服务在建审单及追加证据的事务末执行第一阶段。身份取自已落库的主引用来源；主来源无法确定作者、会议纪要、模型转述的身份、发起人与主引用真实作者不一致，或**审单证据表 `schedule_review_evidence` 中任一支撑来源的真实作者与发起人不一致（多发言人群聊聚合）**时，均不进入自动审批（返回 `multi_speaker_evidence` 并回退人工）。

| 团队档位 | 第一阶段允许条件 |
| --- | --- |
| manual | 不进入免审。 |
| auto | 当前身份、项目和可见性匹配一条 active 策略，且策略活源校验通过。 |
| full_access | 满足 active 策略，或真实发起人当前为本项目 Owner。Owner 直通也受来源、冷却、反对票和关联影响检查约束，不依赖 `teamMemory` 开启。 |

策略匹配复用 M2-B 的 `evaluate_policy_match`，不从文本中匹配业务关键词判断授权。M1 关联影响检查按规范实体名和别名定位，并在同团队、项目、可见性分区内沿真实、活跃、可读的依赖边遍历 1–2 跳。有下游影响就记为 `fallback_manual` 和 `blast_radius_blocked`，即使拥有 Owner 身份或白名单也不能直通。

第一阶段成功仅记录 `eligible`，并未发布。Worker 在索引处理之后检查候选的 `sources.ready + qa_index + qa_chunks`，再在一个 SQLite 写事务与 SAVEPOINT 内复验：总开关/团队档位、pending 状态及无反对票、基线版本、全部证据和依赖、当前成员身份及主源作者、绑定策略状态及活源、冷却/复议，以及新出现的 M1 关联影响。

全部通过后，以真实发起人身份调用既有 `_publish`，记录 `approval_mode=auto_policy`、免审审计、策略累计次数，并通知所有当前有权读取该审单的成员。任何失败都保留原审单并回到人工审核；已回退人工的记录不会因为重复消息而自行恢复免审。发布中途异常回滚 SAVEPOINT，避免半条发布记录。

## 同事务失效与熔断

服务初始化时向 `Database.connect(write=True)` 安装事务提交前的负向检查，并配合 `autonomy_reconcile_queue` SQLite 脏表触发器队列实现增量执行：覆盖权限、成员、群读者集（`group_audiences / container_readers / room_source_grants`）、来源投影、撤回、会议归档/检查、M1 依赖图（`memory_edges / memory_entities / memory_edge_sources`）、反对票、复议、角色记忆与团队 Bot 配置等安全相关表；未触碰这些表的常规事务直接零开销跳过，不开启新事务、不调用模型（总开关默认关闭时仅在提交前轻清理队列，不执行任何策略扫描、自动审批或后台回放）。来源撤回/删除/版本切换、成员退出/降权、反对票（即使发生在 `manual` 暂停期间或审单已降级之后）和策略支撑证据失效，均在业务变更的同一提交中使对应策略进入 `tripped`，待免审记录回到人工。

团队从自动化档切回 `manual` 时，采用**无损暂停而非破坏性熔断**：同事务将尚未发布的 `eligible` 待审记录降级回 `fallback_manual`，但**保留团队已生效策略的 `active` 状态（不打 `tripped`、不加冷却锁）**；`manual` 档期间策略不参与自动放行，但期间发生的撤权、撤回或反对票仍会即时熔断对应策略；无负面事件时切回 `auto` / `full_access` 已审批规则可直接恢复生效（仍须通过实时活源校验）。

这不会授予任何权限，检查复用当前 ACL、PROJECTION_ACCESS 和审单依赖闭环。索引等待期间同样执行检查；第二阶段发布前还会强制 `force=True` 全量复验一次。手动档下预先创建的白名单可以保留记录，但不能自动审批；切回手动档会立即拦截所有未发布自动审单，但不再要求重新审批全部已有自动规则。

## 一键异议

`POST /api/v1/schedule/reviews/{review_id}/dispute`

```json
{"reason": "这条结论的适用范围需要重新确认"}
```

当前有权读取审单的成员可以提出异议；无权访问为 404。仅已通过且 `approval_mode=auto_policy` 的审单可被异议，其他状态为 409；重复异议返回 `409 already_disputed`。

同一事务中：

1. 追加 `schedule_review_disputes`，不删除发布记录，不改写历史 qa_runs。
2. 熔断绑定策略并清空冷却解除时间；若为 Owner 直通，创建该规则键的冷却记录。
3. 原审单保留 approved 作为历史事实，补记异议人、时间、理由与审计。
4. 复用相同内容的 pending 审单，或创建新的人工复投记录；关联原审单，预记异议人一票 oppose，并通知当前有权成员。
5. 推进 revision、清缓存。

`active_version` 在候选自身和“是否存在更新版本”的选择中使用同一个争议排除条件，因此异议一经提交，检索和写侧规则快照就回到上一正式版本；没有上一版本则停用本规则。M1 读取及正在提取任务的提交也排除争议版本的派生来源，避免旁路继续使用争议结论。没有改写原始来源或 Space 文档。

复投审单仍走原有净票数规则：同意人数减反对人数达到 2 后通过并锁定；不会自动通过，也不自动解除策略冷却。复议入口同样熔断关联策略。后续异议和历史快照都受当前权限约束。

## 审前、审后 M1 联动

审前检查依赖影响，只阻止免审，不阻止成员发起和人工审核。

发布后，当原有 `HARNESS_OPERATING_MEMORY_AUTO_EXTRACT=1`，或“总开关开启且团队 `teamMemory=true`”任一成立，才复用 M1 提取队列。提取完成后若出现 open 的 `direct_override / dependency_impact`，通知有权成员，并在审单响应中返回 `post_approval_conflicts`。提醒按当前来源和可见性实时复核，不修改相关文档原文。

审单响应新增：`policy_id`、`auto_approval_state`、`disputed_at`、`disputed_by`、`dispute_reason`、`impact_warnings`、`post_approval_conflicts`。其中提醒不会把 owners 分区内容带入 project 分区。
