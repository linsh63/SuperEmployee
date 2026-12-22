# Space 活文档治理 API（K3-1）

复用现有登录鉴权、Space 不可变源与异步索引激活机制。接口均在 `/api/v1` 下，错误采用既有 `{code, request_id}` 格式。

## 查询与草案

| 方法 | 路径 | 参数 / 结果 |
| --- | --- | --- |
| GET | `/space/governance/queue` | `team_id` 必填；可选 `project_id`、`kind=all|docs|gaps`；返回 `docs`、`gaps`、`doc_count`、`gap_count`、`draft_count` |
| GET | `/space/items/{key}/governance` | 当前可见文档的过时、上游影响、TTL、冲突、实体生命周期、草案摘要与版本历史 |
| POST | `/space/items/{key}/revision-drafts` | 无请求正文；返回 201，含完整正文、`diff_text`、摘要、依据及基准版本 |
| GET | `/space/revision-drafts/{id}` | 获取当前有效待确认草案的完整 Diff；失效依据或旧草案返回 404 |
| POST | `/space/revision-drafts/{id}/apply` | `{"expected_base_version":1}`；返回审单 ID、`applied_version`、`task_id` |
| POST | `/space/revision-drafts/{id}/dismiss` | 忽略草案；重复忽略幂等 |
| POST | `/space/items/{key}/rollback` | `{"target_version":1,"expected_revision":2}`；通过同一索引通道发布新版本，返回新版本及任务 ID |
| POST | `/space/governance/gaps/{gap_key}/state` | `{"team_id":"…","project_id":"…","status":"open|dismissed|resolved"}` |
| PATCH | `/projects/{project_id}/operating-memory/entities/{entity_id}/lifecycle` | `{"lifecycle_status":"active|verified|deprecated","description":null}`；仅项目 Owner |

应用、回滚支持 `Idempotency-Key` 请求头（最多 200 字符）。同一操作者、同一 Key 和同一操作/正文重试返回同一结果；复用 Key 提交不同操作或正文返回 409。仍会检查当前文档权限，不因幂等缓存越过撤权。

`apply` 成功表示新版本已入队，不表示索引已完成。使用已有 `/space/tasks/{task_id}` 轮询；全部有效项目的来源完成索引后，`space_activate_revision` 才激活新版，旧版退出检索。草案状态以 `draft/applied/dismissed/superseded_by_newer_version` 表示；自动应用用 `origin_mode=auto_applied` 标识，状态仍为 `applied`。

## 权限与确定性校验

- 队列只使用当前 actor 可读的现行来源；原始未纳管协同文档可查询、手动编译时复用 Space `_adopt` 纳管。治理只读接口不进行纳管写入。
- 成员可编辑其完整可见范围内的协同文档，遵循现有 Space 协作权限。跨多个项目的文档，缺少任意项目权限时禁止生成、应用、忽略草案和回滚。查询只返回当前可见的项目，不暴露不可见范围。
- 替代值、上游事实、冲突、草案依据均实时检查 ACL、`PROJECTION_ACCESS`、来源 digest、撤回与 Space 现行版本。隐藏的 owners/旁项目证明不进入标注或计数。owners 依据不允许编译成 project 可见正文，手动与自动路径均拦截。
- 草案模型只收到原文与经过核验的更新。结构化输出必须有摘要、非空且有实质差异的正文、合法且不重复的 `applied_edge_ids`；正文不得含 NUL。服务端计算 Diff，并保存本次全部提供的边与证明来源，不仅是模型自报使用的子集。
- 模型前后分离事务，生成结束重新核对版本与完整治理依据。最终应用再按 `status/base_version/active_version/version/base_digest` 做 CAS，并逐条重验活源与边状态。依据失效返回 `409 governance_proof_stale`；原文并发升版返回 `409 space_revision_conflict`。
- 无可编译变更返回 `422 no_governance_updates`。模型失败为 `503 revision_model_unavailable`，非法输出为 `502 invalid_revision_output`；不写入草案、审计或新版本。

结构校验不等于模型语义完全正确：服务端能证明依据集合、权限、并发与版本有效，无法用 JSON Schema 证明每一句修订都忠实于依据。K3-1 未跑付费模型质量评测。

## 自动化

新增 `HARNESS_LIVE_DOC_AUTO_ENABLED=0`，必须与既有 `HARNESS_BOT_AUTOMATION_ENABLED=1` 同时开启才执行空闲治理。既有 M1/M2/Chat 开关和默认值不变。

- `manual`：不扫描文档，不调用编译器，不自动升版。
- `auto`：对已经纳管的现行 Space 文档生成 `auto_draft`；人工查看 Diff 后确认。同一基准版本已有草案（包括已忽略）时不重复自动打扰。
- `full_access`：仍先编译；只有单项目、已批准且干净的替代边、project 依据、当前文档活跃源不存在阻塞性 open 冲突、无待索引版本、无 TTL 清理或依赖影响时才直接应用。本次已批准 `(旧边, replacement)` 精确配对闭环的纯 `direct_override` 可放行，同项目无关文档的冲突不误挡；当前文档任何其他类型或未配对的 open 冲突（包括隐藏冲突）仍降级人工。其他可安全编译情况降为待确认草案；私有依据直接拦截。这里 superseded 原边是历史定位锚点，承载新内容的 replacement 必须 approved。

自动 Worker 选择当前团队 owner/admin，仍须通过全部项目读写检查。按文档取得 300 秒租约；模型调用期间不持写锁，提交检查同一 token 与有效期，重启可在租约过期后接管。失败保留租约作为重试退避。默认双开关关闭时不访问治理表，不进行治理扫描或模型调用。知识缺口从不自动建文档。

## 缺口隐私与版本历史

缺口使用最近 30 天**当前成员自己的**单项目问答，排除无归属、多项目、闲聊、澄清、失败或权限失效记录。`insufficient_evidence` 或没有引用的业务回答按 NFKC、大小写、去空白/标点后的精确形式聚类；不使用业务词表。标记状态按团队、项目、成员和 gap_key 保存。当前 qa_runs 没有“向项目公开会话”契约，故不汇总或公布其他成员的私聊提问；将来若需要团队总榜，须先引入明确的会话共享授权。

个人未公开草稿的历史和回滚只对原作者可见，不进入团队治理队列；无项目来源的草稿不会触发规则编译。

新 `_queue` 与 `_adopt` 均保存 `space_item_revisions` 快照，包含精确 title、file_name、digest、项目范围、操作者及草案血缘。回滚是新增版本和 `rollback` 审计，保留当前项目范围，不恢复历史授权或删除既有版本；也不反向撤销团队的独立已批准规则和记忆。

迁移为当前版本保留精确标题；旧库历史版本如果从未保存界面标题，只能用不可变源文件名恢复，并标记 `title_recovered=1`，不会编造丢失的标题。无法确认唯一 digest 的历史版本不虚构快照。原文 blob 不存在时拒绝回滚，不发布空文档。
