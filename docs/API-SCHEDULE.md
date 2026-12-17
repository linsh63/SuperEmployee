# Schedule 与统一写入接口

2026-12-16。接口使用 `/api/v1` 前缀及现有登录会话。调用方通过 `Authorization: Bearer <session>` 提交站内会话，服务端计算当前团队、项目和来源读权。

## 统一写入

群聊状态机安全修复见[阶段记录](experiments/chat-topic-safety-fixes.md)：scope独占租约、看板写入比较、来源传递依赖及旧数据补齐已接入。直投群原文使用中性未核验标记，可在all/discussion与Space读取，普通knowledge通道不将其作为已确认资料。默认仍为baseline。[飞书消息撤回接入](experiments/feishu-message-recall.md)已实现并纳入离线回归，真实平台推送尚待联调。

回复关系及失败窗口恢复见[阶段说明](experiments/chat-replies-and-window-recovery.md)。群聊状态机读取已落库的明确回复链；缺失、无权或超过预算的引用统一等待补证，不按最近消息猜测。失败窗口可按当前读权查询并整体显式重试，默认不自动反复调用模型。

当前新任务默认采用旧单条分诊基线，只返回送审或无候选，不具备明确补证判断。可显式设置 `HARNESS_WRITE_ADMISSION_MODE=three_way` 启用三态实验；API与Worker应使用一致配置。结果与进度增加 `admission_mode`，已有任务重试或重查沿用其原模式，避免改变既有补证的含义。以下三态能力为保留的实验模式行为，不代表默认基线已经支持。

新增显式 `HARNESS_WRITE_ADMISSION_MODE=layered` 实验：模型分别输出候选与状态查询请求，后端查询实际审核记录后处理；候选可与等待补证同时存在。进度返回 `candidate_count`、`state_requests`，单位结果保存可读的匹配记录线索。话题命中不授权撤回；未确定的权限继续等待。当前已生效陈述的完全一致复述可核验后直接记录，同义改写和任意旧制度对照尚未实现。该实验已冻结并完成两轮对照，仍保留基线为默认，见[冻结说明](experiments/admission-layered-freeze.md)。

团队的新来源在原导入事务中进入 `write_intakes`。单项目绑定直接确定范围，内容分析仍识别变更。多项目材料沿用原混源分诊；已经确认的普通事实分类会被复用。`worker --qa-index` 承担导入、索引、写入分析、事项及个人任务处理。

| 方法 | 路径 | 行为 |
| --- | --- | --- |
| POST | `/sources/{source_id}/writing` | 显式提交已有团队来源，重复提交复用当前记录，返回 202 |
| GET | `/sources/{source_id}/writing` | 查看来源分诊进度与安全错误码 |
| POST | `/sources/{source_id}/writing/retry` | 有读权主体显式接手重试失败分析，返回 202 |
| POST | `/sources/{source_id}/writing/recheck` | 有读权主体补齐材料后显式重查等待补证的来源，返回 202 |

进度为 `queued / running / completed / failed / superseded`。它表达写入分析阶段，资料导入、索引和审核各有自己的进度。分析保留来源摘要、处理主体、策略、候选陈述及模型返回用量。来源超过本阶段的 100,000 字符限制时保留原资料并报告 `write_source_too_large`，需分批或显式处理。

三态分诊另返回 `admission=review/no_review/needs_context`、`units`、`missing_context`、`review_ids`、`context_state`。`completed`仅表示本次分析结束；`needs_context`对应 `context_state=waiting`，不会自动创建投票项或反复入队。含多个主张时分别保存，整体动作按送审、补证、直接处理排序，仍可同时存在已送审主张与等待补证的主张。原文及Space按现有权限继续保留。

`recheck`只用于已完成且存在缺项的来源；普通已完成来源返回 `write_not_waiting_context`，分析异常继续用 `retry`。每次尝试留存 `write_admission_runs`，不覆盖历史依据。终端可用 `python -m harness.schedule writing-status SOURCE_ID` 查看，`python -m harness.schedule writing-recheck SOURCE_ID` 重新入队。

### 群聊窗口与恢复

| 方法 | 路径 | 行为 |
| --- | --- | --- |
| GET | `/teams/{team_id}/schedule/writing-windows` | 默认查询失败窗口，按开始时间与ID倒序 |
| GET | `/schedule/writing-windows/{window_id}` | 获取当前可读窗口的运行元数据，不返回模型上下文原文 |
| POST | `/schedule/writing-windows/{window_id}/retry` | 原子重排整个失败窗口，返回202；重复提交不重复执行 |

列表支持 `status=failed/running/completed`、`project_id`、`limit=1..100` 和 `cursor`，返回 `{items,next_cursor}`；游标绑定团队、状态和项目筛选。每项包含 `id/project_id/room_id/status/started_at/completed_at/error/source_ids/attempt/admission_mode/retry_of/retry_window_id/retry_status`。时间为 Unix 秒；`retry_of` 指向原失败窗口，旧失败记录保留。审核状态与窗口执行状态彼此独立。

查询和重试要求当前可以读取窗口全部原始来源，项目、可见范围和摘要仍一致；失权或撤回后返回404或从列表中过滤。来源暂未就绪时仍可在具备读权的前提下查看失败元数据，重试返回 `write_retry_source_not_ready`。过期租约会被后台或窗口查询确认成失败，保存审计，不会自动重发模型请求。新任务失败记录自本次升级开始持久化；旧版未登记的失败窗口仍可通过原来源进度入口核查，不从不完整历史猜测分组。

重试固定原窗口全部消息及顺序，重新核验当前规则和读权，使用新的执行记录并保留旧记录。新消息另开窗口；基线单条Worker不领取保留给状态机的重试。原 `/sources/{source_id}/writing/retry` 对已登记失败群聊窗口也会整体重排，避免只重跑一半。待补证来源仍使用 `recheck`。排队后输入失效会记录失败，修复后可再次显式提交；已执行的失败重试应使用其新的窗口ID继续重试。

终端入口共用上述HTTP接口与登录身份：

```bash
python -m harness.schedule writing-windows TEAM_ID --status failed --project PROJECT_ID
python -m harness.schedule writing-window WINDOW_ID
python -m harness.schedule writing-window-retry WINDOW_ID
```

项目范围由后端固定。当前规则、待审登记及相关资料先按当前读权读取，再受8项、5,200字符的上下文预算限制；最多各3份正式规则和待审项，剩余预算用于相关原文。只允许当前目标原文生成新候选。条件引文保留到审核陈述，新增数值、未知规则ID或未保留的明确限制会转入补证；这类程序约束不能代替完整语义核验。

草案撤回权尚未定稿，本轮不自动关闭候选。完全相同的待审陈述可追加证据，保留原投票及通过阈值；数值、条件或内容不同的不因议题相近而合并。每项新增 `evidence_count`，只统计调用方当前可读的有效证据。上下文来源作为依赖留存，来源摘要改变、失效或读权收回后，相应分析详情、审核、派生资料及检索元数据继续受依赖读权约束。

## 团队审核

| 方法 | 路径 | 行为 |
| --- | --- | --- |
| GET | `/teams/{team_id}/schedule/reviews` | 查询审核列表 |
| POST | `/teams/{team_id}/schedule/reviews` | 根据可读原文显式创建审核候选，返回 201 |
| GET | `/schedule/reviews/{review_id}` | 获取陈述、引文、票数及本人处理情况 |
| POST | `/schedule/reviews/{review_id}/votes` | 同意／反对 |
| DELETE | `/schedule/reviews/{review_id}/votes` | 待审期间撤回本人表态（可选 `content_digest` 校验） |
| POST | `/schedule/reviews/{review_id}/reconsiderations` | 对已通过事项发起具有新内容或来源的复议，返回 201 |
| GET | `/teams/{team_id}/schedule/notifications` | 获取分配给当前成员的变更知悉通知 |
| POST | `/schedule/reviews/{review_id}/acknowledgement` | 确认本人已知悉，重复提交保持同一确认时间 |
| POST | `/schedule/reviews/{review_id}/preparation/retry` | 有证据读权的成员接手重试失败的候选导入，返回 202 |

列表查询参数如下。

| 参数 | 含义 |
| --- | --- |
| `status=pending` | 按进入审核队列时间升序，默认值 |
| `status=reviewed` | 按审核完成时间降序 |
| `project_id` | 筛选当前有权访问的本团队项目 |
| `limit` | 每页 1～100 条，默认 50 |
| `cursor` | 使用上页返回的 `next_cursor`，须沿用相同团队、状态及项目筛选 |

返回为 `{ "items": [...], "next_cursor": null }`。相同时间以 ID 保持确定次序。每项包含 `id`、`team_id`、`project_id`、`project_name`、`source_id`、`source_kind`、`source_title`、`source_space_item_id`、`statement`、`quote`、`subject`、`content_digest`、`status`、时间、`agree_count`、`oppose_count`、`net_votes`、`votes`（可见成员的表态明细，结案后冻结）、`my_vote`、`required_net_votes`、`candidate_source_id`、`published_source_id`、`version_id` 和 `acknowledged_at`。

审核状态为 `pending / approved / rejected / superseded`。净赞成票达到 2 时通过并锁定发布；净反对票达到 2 时归为 `rejected`（未通过并锁定，不发布至知识库）；`superseded` 表示原文或适用来源失效。撤权后列表只返回当前可见项目及原文。审核的知悉进度按人保存。

投票请求示例如下。

```json
{
  "vote": "agree",
  "content_digest": "<详情返回的64位摘要>",
  "request_id": "<本次投票的唯一请求标识>"
}
```

`vote` 可为 `agree` 或 `oppose`。同一成员在待审期间可以更新自己的票，或调用 `DELETE /schedule/reviews/{review_id}/votes` 撤回本人表态。原请求重放返回原回执；界面可重新获取详情查看最新整体结果。净赞成票达到 2 时通过并锁定，净反对票达到 2 时归为未通过（`rejected`）并锁定；锁定后后续普通投票或撤票均返回 `review_locked`，已通过事项的异议使用复议入口。

显式创建和复议的请求如下。

```json
{
  "source_id": "<原始来源ID>",
  "statement": "预算执行率考核权重调整为20%。",
  "quote": "<支持该陈述的逐字原文>",
  "subject": "预算执行率考核权重",
  "rule_key": null
}
```

`rule_key` 可指定当前可见且同项目的既有规则。缺省使用稳定议题名生成规则键，同义议题的自动归并还需后续研发。候选基版本在创建时固定，同时竞争同一旧版本的审核不会互相覆盖，过期审核返回 `stale_review_base`。原文摘要变化返回不可用，审核条目内容不原地改写。

候选陈述会先按原来源可见范围建立受治理的来源并索引，详情中的 `candidate_status`、`candidate_indexed`、`candidate_error` 返回其进度。失败后有原文读权的成员可以通过准备重试接口接手，实际执行人记入审计。投票通过与发布记录在同一事务中完成，要求候选索引就绪，尚未就绪时返回 `review_index_not_ready`。新发布沿用当前知识版本表，带 `member_vote` 授权依据。原来源更新、撤回、群失效或读权收回后，派生结论也按原来源依赖停读。

变更通过后，后台为当时可读的团队成员保存知悉通知。`acknowledgement` 只表达本人已知悉，审核结果和规则生效不等待全部成员确认。

## 个人提醒和周报

| 方法 | 路径 | 行为 |
| --- | --- | --- |
| GET | `/teams/{team_id}/schedule/tasks` | 列出当前用户创建的任务 |
| POST | `/teams/{team_id}/schedule/tasks` | 创建任务，返回 201 |
| PUT | `/schedule/tasks/{task_id}` | 提交完整新配置及当前 `revision` |
| POST | `/schedule/tasks/{task_id}/actions` | 暂停、恢复或取消，提交 `action` 及 `revision` |
| GET | `/schedule/tasks/{task_id}/runs` | 按时间倒序读取本人运行结果，最多最近 100 次 |

一次性提醒请求如下。

```json
{
  "title": "提交周报",
  "kind": "reminder",
  "instruction": "请提交本周周报。",
  "project_ids": [],
  "recurrence": "once",
  "timezone": "Asia/Shanghai",
  "run_at": "2026-12-18T17:00:00+08:00",
  "request_id": "<创建请求的唯一标识>"
}
```

`run_at` 使用带时区的未来时间。每周周报请求如下。

```json
{
  "title": "项目周报",
  "kind": "report",
  "instruction": "整理本周项目进展、已确认变化和待处理问题，并引用依据。",
  "project_ids": ["<项目ID>"],
  "recurrence": "weekly",
  "timezone": "Asia/Shanghai",
  "weekday": 4,
  "local_time": "17:00",
  "request_id": "<创建请求的唯一标识>"
}
```

`weekday` 为 0～6，周一为 0。周报必须指定可读项目，执行与结果读取复用正式 Chat 和当前来源权限。提醒不调用模型。未配置模型时周报等待，提醒仍可执行。结果先保存在个人运行记录，由接口交付到 Schedule。

任务状态为 `active / paused / cancelled / completed`，每次执行另有 `queued / running / completed / failed / cancelled`。一次性任务在实际执行终结后完成，每周任务保持活跃。恢复每周任务计算下一个未来时间，停机期间错过的周次不逐次补发。夏令时不存在的本地时间跳过该周，重复小时使用第一次出现。

执行中取消会停止交付该运行结果，已经开始的模型调用可能继续消耗资源。进程崩溃后过期租约保留为失败记录，避免后台自动重复付费或重复投递。失败可通过修改或新建任务安排下一次执行。后台任务按当前租约和配置版本提交结果，旧任务无法覆盖新配置。

## 终端试用

服务启动沿用现有 API 和 `worker --qa-index`。终端使用原有账号登录，密码不回显。

```bash
python -m harness.schedule --url http://127.0.0.1:8000 --email member@example.com reviews TEAM_ID
python -m harness.schedule --url http://127.0.0.1:8000 --email member@example.com vote REVIEW_ID agree
python -m harness.schedule --url http://127.0.0.1:8000 --email member@example.com tasks TEAM_ID
python -m harness.schedule --url http://127.0.0.1:8000 --email member@example.com create-task TEAM_ID --file task.json
python -m harness.schedule --url http://127.0.0.1:8000 --email member@example.com runs TASK_ID
```

`task.json` 放任务字段。调用已有 `SUPEREMPLOYEE_TOKEN` 时客户端沿用该会话，退出时不注销外部传入的会话。其他命令通过 `--help` 查看。
