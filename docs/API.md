# 团队知识问答 API 契约

各阶段的 API 可以通过 FastAPI 的 `/docs` 试用，参数也可查阅 `/openapi.json`。前端可以按下列用户路径联调。 [本地运行说明](../ROADMAP.md)

## 1. 已确定的问答入口

| 打开方式 | 窗口初始状态 | 用户动作 |
| --- | --- | --- |
| 从工作台打开 | 统一问答窗口，范围显示「请选择范围」 | 选择团队共享知识、单个项目或多个项目，再提问。 |
| 从项目页打开 | 打开同一个问答窗口，预选当前项目并显示项目名 | 在当前项目范围提问，也可以主动调整范围。 |

服务端根据登录身份返回可选项目。用户可在同一个窗口主动增加或移除项目。前端显示的范围随本轮请求提交。后端再次核验访问权限，并用已确认的范围限制全文和向量检索。项目问答可使用适用于该项目的团队共享知识。明确的多项目比较分别标注各项目的结论和证据。 [项目路由设计](../ARCHITECTURE.md)

## 2. 已实现的 M1 接口

业务请求使用 `Authorization: Bearer <access_token>`。登录返回独立会话令牌，退出注销当前令牌。注册、登录和健康检查可直接调用。业务响应的 `X-Request-ID` 可用于关联请求记录，已处理的业务错误返回 `code` 和 `request_id`。

| 方法及路径 | 调用和返回要点 |
| --- | --- |
| `POST /api/v1/auth/register` | 提交 `email`、`password`。返回账号信息和 HTTP 201。 |
| `POST /api/v1/auth/login` | 提交相同凭证字段。返回 `access_token`、`token_type`。 |
| `GET /api/v1/auth/me` 和 `POST /api/v1/auth/logout` | 查看当前身份，或注销当前会话。 |
| `GET /api/v1/projects` | 返回账号可见项目，包含 `id`、`name`、`role`。可用于填写问答范围选择器。 |
| `POST /api/v1/projects` | 管理员提交 `name` 创建项目，返回项目 ID 和角色。 |
| `GET /api/v1/projects/{project_id}/members` | Owner 查看该项目的成员 ID、邮箱和角色，用于设置通知分组。 |
| `PUT` 或 `DELETE /api/v1/projects/{project_id}/members/{user_id}` | 授权负责人管理成员。PUT 用 `role` 指定 `member` 或 `owner`。 |
| `POST /api/v1/projects/{project_id}/sources` | 提交 `filename`、`content`，可选 `visibility` 和 `attachments`。返回 HTTP 202，以及来源 ID、任务 ID 和当前状态。附件字段为 `name`、`content_base64`。 |
| `GET /api/v1/projects/{project_id}/sources` | 查看有权读取的项目资料和入库状态。 |
| `GET /api/v1/sources/{source_id}` | 查看资料元数据及附件清单。原文用该路径下的 `/raw`，附件用 `/attachments/{attachment_id}`。 |
| `GET /api/v1/projects/{project_id}/search` | 传 `q`，可选 `limit`，返回该项目和授权共享范围内的 FTS5 命中。 |
| `GET /api/v1/jobs/{job_id}` | 查看授权可见的入库任务。任务状态为 `queued`、`running`、`succeeded` 或 `failed`。 |
| `GET /healthz` | 检查 SQLite、Worker 心跳和 BGE 已加载状态或本地缓存。返回 `sqlite`、`worker`、`embeddings` 与整体 `status`。三者就绪为 `ready`。Worker 未就绪或 BGE 不可用为 `degraded`，HTTP 200。SQLite 不可用为 `unavailable`，HTTP 503。 |

## 3. M2 问答接口

### 请求

`POST /api/v1/answers` 每次执行一轮问答。以下以从 A 项目页发起提问为例，项目 ID 为示意。

```json
{
  "question": "这个项目现在什么时候上线？",
  "scope": {
    "kind": "projects",
    "project_ids": ["project-a"]
  }
}
```

- 团队共享范围采用 `{"kind":"team_shared"}`，对应项目列表里的 `shared`。单项目和多项目共用 `projects` 类型，分别传一个或多个项目 ID。
- 范围未选时，窗口停留在「请选择范围」。API 对缺少范围的请求返回 `422 scope_required`。
- 服务端按登录会话核验每个请求的范围，用户不可见的项目和不存在的项目都返回 `404 not_found`。
- 用户增减项目后，下一轮提交更新后的完整范围。移除最后一个项目时，窗口回到「请选择范围」，也可由用户选中团队共享范围。
- 若保持多轮问答，可附可选的 `conversation_id`。沿用会话时，每轮重新校验授权和已选范围，并按本轮范围选取可以提供给模型的历史证据。
- 可用带时区的 `knowledge_at` 指定规则适用时点。未显式指定时，Harness 尝试从自然语言提取时点，对模糊时点返回 `time_unresolved`，一般当前问题采用服务器时间。历史和未来查询仅能使用本轮开始时已经发布的版本。

### 响应

问答成功执行一轮后返回 HTTP 200，具体交互由 `status` 决定。

```json
{
  "status": "answered",
  "answer": "A 项目已确认在 11 月 30 日上线。",
  "scope": {
    "kind": "projects",
    "project_ids": ["project-a"]
  },
  "citations": [
    {
      "id": "launch-v2:1",
      "source_id": "launch-v2",
      "project_id": "project-a",
      "locator": "索引片段 1",
      "applicable_project_ids": ["project-a"]
    }
  ],
  "scope_issue": null,
  "conversation_id": "example-conversation",
  "run_id": "example-run"
}
```

| 问答状态 | 前端行为 |
| --- | --- |
| `answered` | 展示结论、实际使用的项目范围和引用。引用通过现有鉴权资料接口打开。 |
| `clarify` | 展示澄清问题或范围调整建议，例如补充适用时点或增加一个项目。范围建议可附经过核验的候选项目 ID，供用户主动选择。 |
| `insufficient_evidence` | 展示已能核验的情况，以及缺少哪一类证据。 |
| `pending_confirmation` | 展示现有依据、冲突或候选变更，以及需要确认的事项。变更发布操作由 M3 的业务接口处理。 |

范围调整建议用 `scope_issue.reason` 和经过权限核验的 `candidate_project_ids` 表达。用户增减项目后提交新范围并继续提问。用 `GET /api/v1/runs/{run_id}` 查看自己的问答轨迹，服务端在读取时再次校验权限。受治理的引用包含 `knowledge_version_id`，用来定位本轮采用的发布版本。共享资料入库时，导入者可用 `applies_to` 指定适用项目。空列表用于团队共享问答，指定项目的资料纳入相应项目问答，指定 `["shared"]` 的资料可供各项目使用。

Harness 对缺证的子问可在同一授权范围和知识快照内定向补搜一次，合并证据后生成最终答案。发生补搜时，轨迹的 `retry_from_status` 记录首次回复的状态。Direct 和 RAG 模式各执行一次逻辑模型调用。

问答的模型请求失败时仍返回 HTTP 503、`code: "model_unavailable"` 和 `request_id`，另附 `run_id` 与 `evidence`。证据为当前身份复核通过的来源、项目、定位及版本元数据。路由阶段失败时证据列表为空。轨迹记录失败阶段、尝试次数、Prompt 版本、逻辑模型调用次数、供应商返回的累计 Token 用量和阶段耗时。未执行的阶段耗时为 0。

### 首批验收场景

1. 从 A 项目进入，提交 A 范围。双项目成员也只能拿到适用于 A 的证据和共享资料。
2. 从工作台进入，界面初始提示选择范围。用户明确选多个项目后，答案和引用按项目区分。
3. 即使客户端传入用户无权访问的项目 ID，服务端也会拒绝相应检索。
4. 命中待确认的更新时，回答区分当前生效的结论和待确认变化，并给出相应依据。
5. 已选 A 而本题需要 B 资料时，若 B 对用户可见，返回范围调整建议。若项目在用户可见目录中无法确认，提示核对项目名称或访问权限，返回内容限于可见信息。
6. 用户在同一窗口添加 B 或移除 A 后，下一轮按新范围检索。历史引用也按本轮范围和当前权限筛选后供模型使用。

## 4. 范围提示与回复生成

先从当前问题和可用对话信息提取提到的项目，再由系统用当前账号可见的项目目录核验。发现问题需要访问已授权但尚未选中的项目时，Harness 返回可操作的范围提示，等待用户调整。实际检索遵循每轮由用户提交的范围。已处理的访问错误沿用 M1 的响应方式。

模型根据当前问题和系统核验的事实生成自然语言回复。范围判断和可操作项目由结构化状态表达，候选 ID 由应用核验。Prompt 负责提取项目线索、表达已知情况和下一步。验收按选择的动作、可见项目、实际检索范围和答复含义来检查。

### 开源参照

- **Dify 参数提取器与 LangGraph 路由**。借用结构化提取的做法。模型识别问题指向的项目、是否需要特定项目证据，流程按核验结果进入检索或澄清。提取示例可以覆盖简称、歧义和多个项目。 [Dify 参数提取器](https://docs.dify.ai/en/cloud/use-dify/nodes/parameter-extractor) · [LangGraph 工作流与路由](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- **Onyx 检索过滤**。项目范围和 ACL 是两个独立的查询约束。我们沿用这种组合方式，按当前轮的选择收窄检索。 [Onyx 过滤规则](https://github.com/onyx-dot-app/onyx/blob/b85cb01a43d91c4c5194d00b6a5e84bcd6adc02b/backend/onyx/document_index/FILTER_SEMANTICS.md)
- **Open WebUI 回答提示**。借鉴用证据 ID 约束引用和按用户语言作答。项目规则的结论沿用本项目的作答门槛，证据缺口由澄清、补搜或待确认流程承接。 [Open WebUI 检索回答提示](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/backend/open_webui/config.py#L1082)

## 5. M3 反馈、发布与协作

导入规则候选时在资料请求中传 `"governed": true`。候选预先解析和索引，发布后才按适用时点进入关键词、向量和模型证据。原文及附件仍适用资料权限，可用于人工审阅。M1 已有资料按原导入方式继续查阅。

| 方法及路径（省略 `/api/v1`） | 调用和返回要点 |
| --- | --- |
| `POST /feedback` | 提交自己的 `run_id`、实际问答范围内的 `project_id` 和 `message`，返回反馈 ID。 |
| `GET /projects/{id}/feedback` | 作者查看本人的反馈，Owner 查看该项目反馈。原问答轨迹仍限运行者访问。 |
| `POST /changes` | 提交 `project_id`、`rule_key`、候选 `source_id`、可选 `feedback_id` 和 `summary`。更新还须提交所审阅的 `base_version_id`。首版的基础版本为空。 |
| `GET /projects/{id}/changes` 与 `GET /changes/{id}` | 查看可见的候选、审批历史、适用范围及候选与基础版本的差异。 |
| `POST /changes/{id}/analysis` | 手动生成基于两版差异的冲突和影响建议。返回结构化建议与模型名。 |
| `POST /changes/{id}/publish` | Owner 显式提交 `confirmed: true`。默认立即生效，可传将来生效的 `effective_at`。候选对应固定版本，同参数重试返回已有发布记录。过期基础版本返回 409。 |
| `POST` 和 `GET /changes/{id}/regressions` | Owner 手动入队或读取与反馈关联的发布回归。Worker 以原提问者当前权限、同一问题、模型及适用时间，对照发布前后的索引快照。检查是否使用了正确版本并排除了另一版，结果包含两次运行 ID。 |
| `POST /changes/{id}/dispatches/preview` 与 `POST /changes/{id}/dispatches` | 预览和手动入队。提交 `operation_id`、`title` 与 `groups`。每组给出 `name` 和 `assignee_ids`；同一账号每次操作只分配一条。派生时由父待办执行人提交 `parent_task_id`。 |
| `GET /dispatches/{id}` | 发起人读取后台派发状态、成功与跳过数。Worker 重新校验发起人及收件人权限。 |
| `GET /tasks`、`GET /notifications` 与 `POST /tasks/{id}/confirm` | 成员查看自己的可见条目，逐条用 `confirmed: true` 确认；确认不影响规则生效。 |

同一规则流由项目与 `rule_key` 确定。当前实现固定同一流的资料可见性和适用范围。团队共享规则在声明 `allow_project_override: true` 后，可由项目在相同规则键下发布本地覆盖。已被后继计划替代的版本显示为 `Deprecated`，在后继版生效前仍在原有效区间内供检索。已有未来版时，后继版的生效时间须晚于它。

回归的 `status` 表示 Worker 是否执行完成，`result.passed` 表示版本与证据断言是否通过。正式答案语义和禁答项仍由评测流程核验。

回归和派发状态包含 `queue_ms`（入队至首次处理）和 `duration_ms`（执行耗时）。尚未采集的字段为 `null`。

## 6. 混源资料归属

用 `python -B -m harness.backend worker --qa-index` 启动后台。资料按原文保存，Worker 处理归属后，经原有入库队列和混合索引发布获授权的原文片段。

| 方法与路径（省略 `/api/v1`） | 调用和返回要点 |
| --- | --- |
| `POST /containers` | 提交 `filename`、`kind`（`document`、`meeting`、`chat`）和 `content` 字符串，返回 HTTP 202、容器 ID 和状态。同一上传者重交相同内容、项目与阅读权限配置时复用同一容器。 |
| `GET /containers/{id}` | 获取归属、原文定位、候选引用、模型批次数和处理毫秒数。`status=classified` 表示归属完成。分别用 `index_status`、`change_index_status` 查看事实和变更证据的索引进度。`ready` 表示索引已完成，`no_projections` 表示该通道没有子源。变更证据用 `change_source_id` 和 `evidence_kind` 标识。 |
| `GET /containers/{id}/raw` | 在原始阅读名单内且仍能访问容器所绑定的所有项目时，读取完整原文。 |
| `POST /containers/{id}/segments/{segment_id}/assignment` | 上传者用 `project_id` 和 `confirmed: true` 确认或纠正普通事实片段的归属。旧子源在同一事务内退出检索，新子源进入索引队列。含多个项目、提议或拍板的片段继续保留原文供核对。 |

`project_ids` 可选，省略时用上传者可写的项目作为候选。`aliases` 可提供从候选项目 ID 到简称列表的映射。`reader_ids` 可指定同一原始资料的其他阅读者。默认只有上传者在名单内。片段可见性取原始阅读名单与该片段项目权限的交集。会议与文档中归属可能混杂的片段，只有经原句或同业务对象的上下文确认归属后才进入对应项目索引。对子源调用 `GET /sources/{source_id}` 返回 `origin`，包括容器 ID、`container_kind` 和零基半开原文字符区间。具备整份原文权限时也返回容器名称。子源的 `/raw` 返回该片段。

文本支持 Markdown 和纯文本。JSON 会议与协同群分别用 `minutes` 和 `messages` 记录数组，每条带稳定的 `id` 和 `text`，可附 `reply_to`。结构化片段的 `origin` 另外包含原始记录 ID 和解码后记录内的字符区间。显式标为私聊的结构化报文在提交时拒绝。

分诊优先保留长度适中的结构化记录，过长时再切分。难段按有限窗口交给已配置的 DeepSeek，群聊最多并发处理三个批次，输出保持原文顺序。歧义和跨项目关系保留在容器结果里。单项目的提议、冲突、拍板、改期和撤销使用独立的变更证据索引。规则发布仍走 M3 的授权确认入口。历史已分类容器保留原结果，新分类时生成这类索引。 [MindRoom 持久入站](https://github.com/mindroom-ai/mindroom/blob/4b290d029d93ee7400f759f1d0d70819d88731c6/src/mindroom/matrix/durable_ingestion.py#L125)

可信导入管理员可另传 `record_provenance`。该对象以结构化记录 ID 为键，每项包含本地 `author_id` 和带时区的 `occurred_at`。系统按当时的项目角色核验。获得证实的拍板标为 `owner_decision`，其余标为 `reported_decision`。成员角色的历史记录从迁移后开始保留。

## 7. 站内收件箱与定向投递

Worker 在 SQLite 事务内重新校验发起人与收件人的权限，再更新投递状态。收件箱只保存已授权结果的资源引用。列表、打开及标记已读每次都按收件人和当前资源权限核验。原问答和变更正文通过对应的鉴权接口读取。该设计参考 Hermes 的稳定投递标识和 DeerFlow 的发前授权复核，站内投递直接由现有 Worker 执行。 [Hermes 投递队列](https://github.com/NousResearch/hermes-agent/blob/bcda26ea60cd839f4f149e0d82b85ac669ec0da5/cron/delivery_queue.py#L165) · [DeerFlow 发前复核](https://github.com/bytedance/deer-flow/blob/7bc22218380fbe1d2bfc2f61d8928eaa1bb1c16c/backend/app/scheduler/notification_delivery.py#L437)

| 方法与路径（省略 `/api/v1`） | 调用和返回要点 |
| --- | --- |
| `POST /inbox/deliveries` | 提交 `operation_id`、`kind`、`resource_id` 和 `recipient_id`，返回 HTTP 202 与投递记录。同一发起人重试同一操作和参数复用原记录，改参数重用操作 ID 返回 409。 |
| `GET /inbox/deliveries/{id}` | 发起人查看 `queued`、`delivered` 或 `cancelled` 及对应时间。 |
| `GET /inbox` 与 `GET /inbox/{id}` | 收件人列出及打开当前有权访问的已送达消息，返回消息类型、`resource_path`、送达时间和已读状态。列表可传 `limit`，默认 20，范围 1–100。 |
| `POST /inbox/{id}/read` | 收件人标记已读，重复调用复用首次已读时间。 |

`kind=answer` 使用问答运行 ID，发起人和收件人都是原提问者。`kind=change_review` 使用规则变更 ID，发起人是原作者或项目 Owner，收件人须是有权读取该变更的项目 Owner。`kind=matter_review` 由后台创建，指向原事项，收件箱同时返回当前的 `project_name` 和 `matter_state`。资源权限不足或消息不属于当前账号时统一返回 404。送达前撤权时放入取消状态。送达后撤权时从收件箱隐藏，打开原链接仍按资源权限校验。现有 M3 待办通知继续使用 `/notifications`。

## 8. 免勾选问答与群回复

`POST /api/v1/qa/ask` 可使用 `evidence_mode: "records"` 检索当前身份可见的文档、会议与群聊记录。引用中的提议、决定及其时间均作为原文记录呈现。规则效力以正式发布记录为准。问答沿用项目授权、原文可见范围和索引快照。普通资料用默认的 `governed: false` 导入。旧的受治理资料按对应版本读取。

个人问答使用 `records` 且省略范围时，先判断本轮是否需要团队资料或工作操作。需要团队证据、请求操作团队资源、或明确承接已有工作问题时，才进入权限和项目流程。可直接回应的消息返回 `status: "conversational"`。意图不足以决定是否动用团队范围时，返回 `status: "clarify"` 和 `scope_issue.reason: "work_scope_unresolved"`。两类都返回简短 `answer`、空项目范围和空引用，若请求时间线也返回空数组。分类读取本轮文字、本人上一轮的状态和同会话最多四轮历史，每条历史最多 512 字符。历史只包含本人输入及没有项目和证据引用的轻量回复或工作范围追问。显式范围、群问答和 `governed` 模式沿用原有入口。

工作分流之后，后端固定本轮项目和角色上限。历史读取、项目探测、正式检索、补搜、引用核验和运行记录写入，都按本轮上限与当前权限的交集执行，并复核资料可见性。中途新增的项目权限或角色升级从下一轮生效。本轮所需的权限被撤回时返回 `404 not_found`。

个人无范围 `records` 问答通常先定位项目，再分析具体意图。明确项目名或已登记简称可直接定位。明确点名多个项目的对比可直接限定在这些有权项目。项目未定位时返回 `clarify`，范围已定而证据缺失时返回 `insufficient_evidence`。明确针对团队通用事项时可定位到 `team_shared`。自然语言指定历史查询时点且尚未解析时，沿用先解析时点再探测的路径，让项目探测使用对应的资料快照。

同会话的项目澄清可用项目名或已登记简称续答。后端按当前授权核对唯一匹配，并兼容全角字符和中英文之间的输入空格，然后将原问题、项目和已指定的查询时点带入检索。缺少可核对的项目时，返回 `clarify` 和 `scope_issue.reason: "scope_unresolved"`。一般工作续问可借助已授权的历史问题解析指代，答复围绕当前消息提出的问题。新话题保留原句。运行记录保留用户原始输入，并按需附 `resolved_question` 和 `continued_from_run_id`。

个人无范围 `records` 问答把记录日期、单一适用时点和跨时点对比分开处理。记录日期和对比条件随完整问句进入检索。自然语言指定单一适用时点时，模型需从问句原文标明时间依据。无法核对时返回 `time_unresolved`。请求显式传入的 `knowledge_at` 保持优先。识别出的子问仅从原文提取，辅助组织回答。

个人无范围 `records` 在取证后按意图区分已知记录和未确认变更。查询当前做法时，先过滤未确认的提议和待核对记录。查询讨论、记录日期或跨时点对比时，保留原始记录并按可用时间排序。用户明确询问冲突且证据含待确认事项时，核对同一项目、同一事项和适用范围，仍存在的冲突可返回 `pending_confirmation`。

在个人问答请求中设置 `include_steps: true` 可获得 `processing_steps`。发给 Chat 的是实际完成的工作流节点及结果摘要。示例请求如下。

```json
{"question":"文档和会后群聊分别记载了什么？","evidence_mode":"records","include_steps":true}
```

| `stage` | 前端可显示为 | 可能的补充字段 |
| --- | --- | --- |
| `request_classification` | 判断工作范围 | `request_type` 为 `work`、`reply` 或 `clarify`。`work` 带 `work_reason`，可为 `team_evidence`、`team_action` 或 `work_followup`。有历史时带 `history_message_count` |
| `authorization_scope` | 确定本轮授权范围 | `project_count`，包含可访问的团队通用范围 |
| `query_contextualization` | 续接澄清或补全检索问句 | `query_rewritten`，成功续接项目澄清时带 `resumed_clarification` |
| `intent_recognition` | 理解问题 | `intent`、`needs_clarification`。个人无范围 `records` 另有 `time_focus` 和 `question_part_count` |
| `context_selection` | 确定项目范围 | `project_count`、`needs_clarification` |
| `evidence_retrieval` / `supplemental_retrieval` | 检索资料 / 补充检索 | `evidence_count`，`records` 补搜另有 `retry_trigger`，取值 `answer` 或 `citation_verification` |
| `answer_generation` | 整理回答 | — |
| `citation_verification` | 核对引用 | — |
| `change_assessment` | 核对证据关系和变更 | — |

每步的 `status` 为 `completed`、`skipped`、`failed` 或 `unavailable`。`skipped` 用于未调用模型的回答生成或引用复核节点，回答的引用 ID 仍经服务端校验。未经过的节点不出现在列表中。步骤和答案一同返回，亦可由提问者通过 `GET /api/v1/runs/{run_id}` 回看。群公开响应沿用原有字段，步骤只在提问者的运行记录中可见。

运行记录的正式检索轨迹包含 `lexical_ids`、`vector_ids`、融合后的 `shortlist_ids`、重排前后的 `pre_rerank_top_ids` 和 `post_rerank_top_ids`，以及经选证后返回的 `evidence_ids`。新字段只记录片段 ID，沿用运行记录的权限校验。项目探测轨迹仍可通过 `stage: "probe"` 识别。

### Chat 事实时间线

个人问答传入 `include_timeline: true` 后，响应和提问者的运行记录中会带上 `timeline`。每项取自最终回答中带引用的事实，已知时间按从早到晚排列，未知时间排在末尾。答案正文仍在 `answer`，`citation_ids` 关联同一响应的 `citations[].id`。配置示例为 `{"question":"设备领用有哪些变化？","evidence_mode":"records","include_timeline":true}`。

```json
{
  "timeline": [
    {"time":"2024-01-02","time_source":"source_text","fact":"设备领用开始使用电子登记表。","citation_ids":["source-a:1"]},
    {"time":"2024-01-04T08:30:00+00:00","time_source":"record_metadata","fact":"群消息提到了新的查询入口。","citation_ids":["source-b:1"]},
    {"time":null,"time_source":null,"fact":"群消息中有人提议增加提醒。","citation_ids":["source-c:1"]}
  ]
}
```

`source_text` 表示引用原文写出了具体日期或带时区的时刻，服务端核对原文后保留日期精度。若事实没有提供可核验的时间引文，但它包含唯一一个完整日期且引用原文有相同表述，也会采用该日期。`record_metadata` 表示所引用的记录有一致的原始时间，含义是记录出现的时间。事件是否发生或变更是否生效，以事实和原文表述为准。无法定位日期时，前端可把对应条目标为「时间未注明」。澄清或无可引用事实时返回空数组。群公开响应不携带时间线，可从提问者有权读取的定向问答记录查看。

回答复核可根据本轮可见证据补齐用户明确问到的独立事实。新增段落须引用至少一条尚未使用的证据，同出处的缺漏可通过修订已有段落补齐。已有事实与资料缺口可同轮返回，复核也会校对其中已有引用的事实。若请求了时间线，复核补充或修订的事实同样经过原文日期和引用 ID 校验，时间线与最终正文使用同一组引用。

`POST /api/v1/qa/ask` 接受 `question`，可传 `scope_project_ids`、`knowledge_at` 和 `conversation_id`。省略范围时使用登录者有权访问的项目和团队共享。显式传入的范围会先校验权限。原 `scope` 格式也可用于这个入口，和 `scope_project_ids` 二选一。原 `POST /api/v1/answers` 继续要求显式范围。

免勾选入口先按授权项目探测少量候选，仅判断项目范围。范围未明确时，路由区分问题指向的业务对象与仅相关的背景，并用所属项目的探测证据支持选择。多个项目都有直接证据且目标无法确定时，返回 `scope_issue.reason=evidence_conflict`，生成澄清时不带证据。锁定单项目、团队共享或明确的比较范围后，按项目分别执行混合检索与重排，保留同项目的事实和已核验结论。普通提问按服务端当前时点检索，显式历史或未来时点用于查询对应版本。正式制度的生效仍以发布记录为准。待确认的同项目、同事项变动若已被同时或更晚的核验拍板或撤销裁决，从回答上下文移除。仅当询问的主题仍待裁决时返回 `pending_confirmation`。核心数值、生效日或细则缺失时返回 `insufficient_evidence`，可同时说明已经核实的背景。变更引用继续遵循项目权限、原始阅读名单和请求时点，附带 `change_evidence` 中的 `kind`、Unix 秒 `occurred_at` 与 `owner_verified`。

明确只问正式执行口径且检索到适用的发布记录时，生成阶段使用知识证据。明确只问拍板且检索到核验决策或撤销时，生成阶段省去正式规则版本。明确要求对照两者时，各自按对应证据作答并引用。两类证据均参与召回，检索轨迹保留候选来源。

问题指代未定时，若至少两个具体项目各自有授权片段支持一种合理解读，则先澄清用户所指的项目。具体流程已经明确时，其他项目的相似议题仅作探测背景。

同一具体对象的字面名称在两份授权来源中一致，且探测范围内仅对应一个项目时，可以直接锁定项目。常规现行流程问答会从生成上下文中排除未经确认的普通提议，相关且尚未裁决的冲突继续按待确认处理。回答引用已核验的 Owner 决定时，服务端可补充支持现有答复的同项目原始条文，或同一原始资料中在决定之后记录的办理说明。

在 `/qa/ask` 带协同群的 `container_id` 启用群回复。范围受群绑定限制。可信管理员用 `PUT /api/v1/containers/{id}/audience` 登记 `member_ids` 和 `complete`。名单维护方须在成员变动或同步失效时更新状态。服务端出站前重读名单，对所有引用及生成上下文逐一检查群全员当前权限。可公开时返回 `status`、`answer` 和 `citations`。任一成员不可见或名单不完整时返回 `private_delivery`、固定提示和空引用，定向结果由 Worker 投递到原提问者的站内收件箱。

`records` 问答可由首次回答请求补搜，也可由引用复核指出仍缺证的原文子问后触发。最多补搜一次，沿用本轮锁定项目、当前权限和知识快照。补搜经证据关系判断后若回答上下文相同，沿用原答复；有变化则重新作答。运行记录的 `supplemental_outcome` 对应 `unchanged_context` 或 `context_updated`。

免勾选问答遇到无效模型输出时，尝试用同一批经重新鉴权的证据修复一次，修复与定向补搜共享一次重试预算。仍无法作答时，站内请求返回 HTTP 502、`code: "invalid_model_output"`、`message`、`run_id` 和 `evidence`。出处只含当前身份可见的元数据。群请求的错误响应只返回错误码和请求 ID。

## 9. 站内群消息与持续事项

浏览器工作台通过 `/workbench/` 使用同一组 API。 [工作台运行与验收](WORKBENCH.md)

首版复用已经绑定项目的 `chat` 容器作为站内群。管理员登记当前成员名单后，群成员可提交新消息。`worker --qa-index` 从新纪要和群消息的变更片段中发现事项并尝试续接。

单项目提议或疑似规则冲突进入待跟进事项后，Worker 在同一事务中尝试向唯一有权阅读该事项且当前具备发布权的 Owner 入队一条站内提醒。同一事项只入队一次。没有唯一符合条件的 Owner 时，事项保留在工作台供核对。发送前复核事项仍待跟进以及收发双方权限。送达后，提醒打开原事项时间线，可查看最新状态和来源。

| 方法及路径（省略 `/api/v1`） | 调用和返回要点 |
| --- | --- |
| `GET /rooms` | 返回当前仍具备项目访问权限、且被完整名单确认属于该群的站内协同群。每条含 `id` 和 `name`。 |
| `GET /containers/{room_id}/messages` | 返回 `messages`、`next_before` 和 `bot_replies`。`limit` 默认 30，最大 100，向前翻页用 `before=next_before`。原始消息须在发送时读者名单内，且当前仍可访问消息的全部项目。Bot 公开答复只在最近一页返回，读取时重新核验群受众。受限问答从站内收件箱读取。 |
| `POST /containers/{room_id}/messages` | 提交稳定的 `event_id` 和 `text`，返回 HTTP 202、该消息容器的 `id` 与处理状态。作者和时点由服务端记录。相同群、作者和事件键重投时复用原记录，改用不同内容返回 409。名单须完整，消息引用继续检查原始读者、当前群成员与项目授权。 |
| `GET /containers/{id}` | `matter_events` 显示已归属的变更片段处理进度。状态为 `queued`、`running`、`linked`、`needs_review` 或 `failed`。 |
| `GET /projects/{project_id}/matters` 与 `GET /matters/{matter_id}` | 项目内可见事项列表及完整时间线。状态为 `open`、`decided` 或 `cancelled`。详情包含原文容器、记录 ID 或字符跨度、发言者以及调用者可见的关联发布版本。时间线各来源均须通过当前权限复核。 |

Owner 可以在 `/changes/{id}/publish` 的显式确认请求中附带 `followup`，在同一事务中关联同项目已拍板事项、入队版本回归及站内待办。`groups` 沿用派发接口的分组形状；回归以发布者当前授权运行，并比较同一生效时间的发布前后快照。成员从 `/tasks` 或 `/notifications` 查看通知，Owner 从 `/changes/{id}/regressions` 检查回归结果。

```json
{
  "confirmed": true,
  "followup": {
    "matter_id": "可见的事项 ID",
    "regression_question": "发布后，工单复核期限是多久？",
    "groups": [{"name": "运营", "assignee_ids": ["成员 ID"]}]
  }
}
```

## 10. 团队与项目绑定

机器人被移出或群解散时，已绑定来源进入持久化失效状态。主群失效暂停该项目资料访问；团队负责人和管理员仍可查看配置并更换主群，普通成员不再获得该项目资料。额外来源失效只屏蔽该来源的原始记录、片段和引用，不撤销正常主群授予的项目权限。数据原文、索引 ID、历史问答和来源映射保留。

`GET /teams` 的项目项带 `primaryGroupState: {status, reason}` 和 `sourceStates: {来源ID: {status, reason}}`，与可编辑的 `dataSources` 分开，不能将状态回填为来源配置字段。`status` 为 `active`、`bot_removed`、`disbanded` 或 `unavailable`。失效状态不是读取业务资料的额外授权。

`GET /auth/access-revision` 返回服务端修订标记 `{revision, team_revision, content_revision}`，要求登录。`revision` 表示权限、受众或证据可见性变化，前端清除受限内容并重新核验；`team_revision` 表示团队、成员或项目元数据变化，只更新目录；`content_revision` 表示协作文档新版已激活，在回答空闲时刷新保存的聊天历史。普通追加消息与健康轮询不反复触发撤权刷新。实际原文、检索和交付仍按服务端当前权限检查。

重新邀请机器人后，后台核验平台群状态、应用是否仍在群中、完整成员名单及已绑定身份，事务内恢复合法访问；离线期间已退群的人不会恢复。已解散来源保持停用，不能被旧邀请或旧缓存自动复活，可由负责人选择新群接管项目。失效前已接收、因权限暂停失败的合法导入任务可从保留原文恢复；已取消的消息交付不重发。

以下路径均在 `/api/v1` 下，使用现有 Bearer 会话。团队的 `sharedProjectId` 对应一个独立资料范围，可通过现有项目资料接口读取。专属项目资料按经核验的项目成员角色开放，团队管理员可以查看项目配置。

成员退出或被移出项目主群后，撤销该项目的访问关系，`/projects`、Space、原文、附件和新问答不再提供该项目内容。`/chat/sessions` 会重新核验旧回答，资料失去访问权时返回安全提示和空引用；原有审计记录保留。主群撤权对同项目旧角色也生效；`/teams` 不再向已确认退群的成员返回该项目，其他项目和团队通用资料保持原授权。额外数据来源群不承担项目授权。浏览器会定期检查 `/projects` 的当前 ID 与角色，撤销或降权时清理缓存并重读授权后的历史。

| 方法与路径 | 用途 |
| --- | --- |
| `GET /teams` | 列出当前成员加入的团队及其可见成员、项目和群。邀请代码仅向团队管理员返回。 |
| `POST /teams`、`POST /teams/join` | 创建团队，或凭 `invite_code` 加入团队。加入立即获得本团队通用资料访问权。 |
| `PATCH /teams/{team_id}`、`PATCH/DELETE /teams/{team_id}/members/{user_id}` | 团队管理员可修改名称。团队负责人可调整管理员角色或移除非负责人成员。 |
| `POST /teams/{team_id}/projects`、`PATCH/DELETE /teams/{team_id}/projects/{project_id}` | 新建、修改或归档项目。新建时 `bound_group_ids` 含一个专属群 ID。 |
| `PUT /teams/{team_id}/projects/{project_id}/groups` | 团队负责人或管理员更换专属主群。新群须通过当前团队飞书应用核验，调用者须在新群内。可传 `expected_bound_group_id` 防止旧页面覆盖更新；成功返回 204。 |
| `PUT /teams/{team_id}/projects/{project_id}/data-sources` | 管理员保存来源配置；普通项目成员可以保留全部已有来源并追加经过核验的飞书来源，不能修改或移除已有来源。 |
| `POST /teams/{team_id}/projects/{project_id}/source-requests` | 项目成员提交新增来源进入后台核验，核验后追加到最新配置；不会覆盖等待期间其他人添加的来源。通过原 `project-requests/{request_id}` 接口查询自己发起的任务，执行和查询都会复核项目权限。 |
| `GET /teams/{team_id}/feishu/groups` | 已绑定飞书身份的团队成员查看本人实际加入且机器人可读的群。 |
| `GET /teams/{team_id}/projects/{project_id}/feishu-minutes/{source_id}` | 发起导入且仍有项目权限的成员查看飞书妙记收录状态。`source_id` 是 Team 数据来源 ID。返回 `status`、`container_id` 和安全 `error`。 |
| `GET /teams/{team_id}/projects/{project_id}/meeting-sources` | 查看当前项目已绑定会议来源的端到端状态，按来源 ID 返回 `{status, reason}`，不请求外部平台、不返回原文、摘要或容器 ID。 |
| `POST /teams/{team_id}/projects/{project_id}/meeting-sources/{source_id}/retry` | 原妙记添加者重新核验平台和项目权限后，重试指定来源的失败收录或下游处理；保留原证据 ID。普通保存来源不会顺带重试失败任务。实时会议入会结果不确定时返回 `409 meeting_retry_requires_new_invitation`，避免重复入会。 |
| `GET /teams/{team_id}/feishu/meetings` | 查看当前登录者邀请的会议。返回会议状态、摘要、归档容器 ID 和安全错误码。项目归档的读取沿用当前项目权限和来源绑定。 |
| `GET /teams/{team_id}/feishu/calendar-meetings` | 已绑定飞书身份的团队成员查看现有可读日历链路中未来 30 天可绑定的视频会议。返回 `status`、`meetings`，列表项含 `meetingNumber`、`name` 和 `startsAt`。 |

日历选择器使用应用身份权限 `calendar:calendar:read` 与 `calendar:calendar.event:read`，也可用 `calendar:calendar:readonly`。`HARNESS_FEISHU_CALENDAR_IDS` 配置为逗号分隔的已授权共享日历 ID。未配置时查询应用拥有的日历。选择器仅返回可读日历中的飞书视频会议，跳过私密及已取消日程。同一会议号只显示最近一场，选中后沿用现有项目会议绑定。`status` 为 `ready`、`permission_required`、`calendar_access_required` 或 `unavailable`，保留手动粘贴入口。 [飞书权限列表](https://open.larkoffice.com/document/ukTMukTMukTM/uYTM5UjL2ETO14iNxkTN/scope-list) · [日程视图](https://open.feishu.cn/document/server-docs/calendar-v4/calendar-event/instance_view)

主群更换在一个事务中更新绑定、实时路由和项目权限，失败保留原状态。成员关系按新群完整名单与当前团队已核验身份重算；仍在新群的原项目 Owner/member 保持角色，旧群独有成员失权。历史原文和引用 ID 保留，群聊原始证据仍要求原读者授权与当前项目权限。旧群不再向该项目收录新消息；若另有显式来源绑定，仍可向那些项目提供资料。新群如原为本项目额外来源，将从额外来源中去重。

重复保存当前主群不重复创建收录入口。返回 `409 group_binding_changed` 表示核验期间绑定已被修改或页面预期主群过期；`409 group_already_bound` 表示新群已被其他项目作为主群占用。缺少当前团队飞书接入时不会仅凭客户端提供的群 ID 完成换绑。换绑后按平台时间记录新绑定起点，迟到的上次绑定消息不能进入新收录入口；缺少消息时间时拒绝跨此边界收录。

```json
{
  "bound_group_ids": ["oc_new_group"],
  "expected_bound_group_id": "oc_previous_group",
  "new_external_groups": []
}
```

普通成员新增群聊来源时，后端直接重查其群成员资格；新增飞书会议时，会议号必须仍在当前日历选择器返回的列表中。手填 ID、旧的选择器缓存或其他成员曾添加的会议均不能替代核验。追加来源只保存来源关联，不会授予项目成员资格或发布权限。普通成员移除或修改既有来源返回 `403 source_add_only`；未通过可见性检查的会议返回 `404 source_not_visible`。管理员的项目创建、主群配置和来源管理权限保持原有规则。

额外来源群同步文本时，Worker 选择当前已核验群成员中、对关联项目仍有写入权限的成员作为接入身份，并按该身份的实际项目范围入队。团队管理员无需同时加入该来源群；当群内不再有具备对应项目权限的成员时停止接入。消息原发言者及群读者名单仍保留，来源群本身不授予项目权限。

会议来源为 `feishu_minutes` 时，`externalRefId` 可填 HTTPS 妙记链接。现有表单每行接收一个链接，保存后后台读取飞书产物。`imported` 只表示原文已写入会议容器；统一的会议来源状态继续检查原文处理、子源导入和检索索引。`GET /teams` 的项目项同时返回 `meetingSourceStates`，现有来源列表在打开期间通过上述状态接口刷新，不重置表单。

会议来源状态为 `waiting`、`joining`、`recording`、`processing`、`indexing`、`ready`、`failed` 或 `unavailable`。只有原文处理完成、当前项目的有效子源全部导入且检索片段存在，才返回 `ready`。状态读取执行项目及原文读者检查，不能借状态接口取得另一个阅读者的私有摘要。周期会议依据最近实际会话实例显示进度，不能沿用上一场的 `ready`。

解绑后立即撤下原文、Space、检索和引用，并更新浏览器权限修订标记；历史原件仍保留。同一添加者重新绑定同一妙记时，核验通过前保持原件不可读；原文快照未变化则复用原归档及引用，变化时保留旧快照的失效记录并创建新快照。旧快照的读者只允许在重新核验时收窄，不自动扩大。单项目解绑不解除其他项目的独立绑定。重启可恢复未完成导入，重试不覆盖进行中的有效租约。

收录者须有项目访问权，且其绑定的飞书身份是妙记所有者或直接可编辑协作者。资料可读范围取最初合法读者、飞书当前核验的直接协作者及当前项目权限的交集。若飞书允许应用读取妙记，却因分享权限拒绝列出协作者，只有已绑定且通过核验的妙记所有者可以收录和读取。解除来源绑定立即撤下 Space 资料和检索引用。后台对已完成妙记周期核验；明确拒绝或读者移除会同步撤下原文、Space、检索、历史问答和引用，原件保留。网络不确定不会恢复已经暂停的访问。恢复只作用于原先合法读者，不自动扩大历史阅读名单。 [飞书妙记产物](https://github.com/larksuite/cli/blob/main/skills/lark-meeting/references/lark-minutes-detail.md) · [飞书妙记权限设置](https://www.feishu.cn/hc/zh-CN/articles/821155971912-设置妙记权限)

已完成妙记的标题与正文也由同一核验任务检查。仅标题变化时保留容器和引用并刷新 Space 修订；正文变化时保留旧快照、撤下旧证据，创建新快照并通过原有队列索引。后台只自动恢复因撤权失败的下游任务，不周期重试解析、模型输出等其他失败。核验使用持久租约和权限版本，旧响应不能覆盖后来的撤权、解绑或成功重绑。

协作者核验和转写读取分别处理：即使转写尚未生成或暂时不可读，已确认的读者移除仍会先撤权；未完整读取的结果不能恢复此前暂停的权限。产物接口的明确访问拒绝也会更新浏览器权限修订标记，避免只在服务端拒绝而页面仍保留旧内容。

现有飞书会议来源输入框也接受九位会议号或官方会议链接，并保存为 `feishu_meeting`。同一团队内的多个项目可以绑定同一个会议号或妙记链接，每个项目单独校验读者和解绑。打开飞书 Worker 的 `--meeting-team-id` 后，它在同一长连接上接收 `vc.bot.meeting_invited_v1`，核验主持人的飞书绑定和团队角色，入会后主动轮询字幕，散会后自动整理摘要。同场会议只入会和生成一次摘要，按主持人有权且开始时已绑定的项目分别归档。归档前再次核验绑定和权限。绑定项目的会议进入 Space，先仅对已核验的邀请者或主持人开放。未绑定的会议摘要保留在邀请者的会议记录中。 [飞书会议频道](https://github.com/larksuite/channel-sdk-python/blob/main/docs/meeting-channel.md)

项目专属群可用 `@SuperEmployee 加入会议 <九位会议号或官方会议链接>` 发起相同任务。仅接受该项目内已验证的团队负责人或管理员发出的显式指令。机器人在群中确认请求已受理，会议内容仍沿用前述归档范围。

同一长连接也处理 `vc.meeting.all_meeting_started_v1` 和 `vc.meeting.all_meeting_ended_v1`。启用 `--auto-join-bound-meetings` 后，只有会议号已绑定项目、主持人已绑定为团队管理员或负责人且有该项目权限时，才自动入会。实际入会前再核对来源绑定。无匹配的开始事件只记投递状态。 [飞书企业会议开始](https://open.feishu.cn/document/server-docs/vc-v1/meeting/events/all_meeting_started)

日历发现保存应用、租户、日历和日程的稳定 ID。后台直接复核已知日程，不以“已不在未来 30 天列表”推断删除；取消、私密化、明确的日历访问拒绝或改期，会停止关联的排队任务及继续收录。已归档历史依其独立资料权限保留。改期只等待新的开始事件，不重发旧入会请求；日程更换会议号必须显式重新绑定，不能继承旧项目来源。只改标题不会取消排队任务。没有日历来源身份的旧手动绑定仍走显式邀请路径，后台仅能补充其实际可读的日程。 [读取日程](https://open.feishu.cn/document/server-docs/calendar-v4/calendar-event/get)

会议与妙记仅通过飞书录制接口给出的关联链接识别同场关系。两份逐条原文相同、属于同一项目且当前用户对妙记有权、妙记索引完整时，Space 列表及同时检出的重复候选只呈现一份。旧原文与引用 ID 仍可通过授权详情接口打开；妙记解绑或失权时，独立可读的会议归档自动恢复展示。内容不同、仅同名或没有平台关联证据时保留各自原件。关联查询需要 `vc:record:readonly`；接口未授权、未生成录制或无法核验时不合并，不阻塞独立收录。 [获取录制文件](https://open.feishu.cn/document/server-docs/vc-v1/meeting-recording/get)

当测试应用未订阅会议事件时，可在现有 Worker 命令上追加 `--meeting-team-id <team-id> --join-meeting <九位会议号或链接>`。现有配置中的 `operator_email` 必须对应已绑定的团队负责人或管理员。该命令显式启动一场会议的 Bot 入会与字幕轮询，按游标和事件 ID 去重，Bot 离开或会议结束后归档实际收到的字幕。 [飞书会中事件查询](https://github.com/larksuite/cli/blob/main/skills/lark-meeting/references/lark-vc-meeting-events.md)

群目录项只保存配置。飞书 Worker 依据已配置的应用、租户、群 ID、预绑定账号及完整成员名单核验进群事件，之后才为已经加入团队的账号授予项目权限。专属群可以添加为团队其他项目的数据来源，新增文本按当前配置归属，读取仍须同时满足群受众和项目权限。额外数据源登记不触发成员授权，解除关联后该项目的来源片段即时失效。已连接的专属飞书群换绑返回 409，以便先处理渠道解绑。

飞书群内 `@SuperEmployee` 的文本答复复用网页版 Chat 的意图分流。寒暄直接回应，工作问题使用当前群和提问者授权的项目范围检索。显式索取文件时沿用飞书发送流程，也可在同一轮提问并索取原件。上传和发送前检查群成员名单及文件可见权限。

## 11. Space 资料与个人标签

实时飞书群聊在列表中按团队、应用、租户和群 ID 汇总为一个稳定的 `group_*` 归档条目。`archiveMessages` 按消息发生时间与接收顺序排列，每项包含 `id`、`author`、`sentAt`、`text` 和该条消息可见的 `sourceIds`。归档的 `content` 为这些可见正文的顺序拼接，`sourceIds` 为可引用证据的真实来源 ID，不能用归档 ID 替代检索或引用来源 ID。没有产生索引证据的普通消息可保留在归档中，其 `sourceIds` 为空。

`GET /space/items/{key}` 默认保留旧单条来源和原消息地址的行为；增加 `group_view=true` 时，获授权的群消息来源可解析到所属群归档。归档自身的地址保持稳定，作者、时间和来源别名支持精确定位同文不同消息。`GET /sources/{source_id}/raw`、原始索引片段和历史引用 ID 不改变。只有当前授权且原始读者授权成立的消息或片段进入归档，不因聚合扩大多项目群资料范围。

归档只读，个人标签保存到稳定条目；显式修改标签时，当前用户旧的可见消息别名标签随之更新，避免删除后复现。允许修改可见范围的归档对当前可见证据逐条执行原有授权；`originScopeTags` 列出不得取消的原项目，含无可分配证据的消息时不开放整份归档的范围修改。新消息继续按原文流程独立收录与索引，不对旧原文就地追加或整群重建索引。

以下路径在 `/api/v1` 下，以当前会话身份核验团队和项目权限。Space 列表包含可见的投影资料、自动收录记录和成员的手动文档。手动文档用稳定的 Space ID，`sourceIds` 对应当前可引用的来源。外部记录沿用原文及来源权限，可添加个人标签。

| 方法及路径 | 用途 |
| --- | --- |
| `GET /space/items?team_id=…`、`GET /space/items/{id}` | 读取授权资料及原文，显示当前索引状态。 |
| `GET /space/items/{id}/team`、`GET /space/revision?team_id=…` | 定位引用所在团队，以及查询可用于刷新列表的修订号。 |
| `POST /space/documents`、`POST /space/upload` | 新建或上传。未设置可见范围时仅创建者可见。上传支持 UTF-8 Markdown、TXT、JSON。 |
| `GET /space/tasks/{task_id}` | 查看上传结果。处理中返回 202，完成返回 200，入库失败或任务被新版替代返回 409。 |
| `PUT /space/items/{id}`、`PATCH /space/items/{id}/rename`、`DELETE /space/items/{id}` | 维护授权手动资料。编辑的新版本经现有 Worker 建索引后自动替换，删除即时撤下旧证据。 |
| `PATCH /space/items/{id}/tags`、`GET/POST /space/tags?team_id=…`、`PATCH/DELETE /space/tags/{name}?team_id=…` | 更新协作文档的可见范围和个人私有标签。可阅读协作文档的成员可以维护正文、标题和可见范围，也可以删除。新增范围可选本团队通用或成员有权访问的项目。 |

使用现有 `worker --qa-index` 处理入库和索引。手动编辑替换、移除可见范围和删除会使已撤下来源的旧链接失效；外部事件原文继续按来源保留。

手动资料返回整数 `revision`。正文、重命名和可见范围修改可提交 `expected_revision`：版本不一致且内容不同，返回 `409 space_revision_conflict`，不覆盖他人的修改；内容完全相同的安全重投可复用当前结果。旧调用者省略该字段时沿用原契约，当前前端会传入编辑器实际基线，并顺序发送同文档保存。后台刷新不静默提升旧草稿的基线，失败草稿仅留在当前浏览器会话内，切换账号或撤权后清除。

手动资料的 `ingestState` 可为 `processing`、`ready`、`failed`。原文已保存但导入失败时，仍保留原文并显示失败，不冒充持续处理中；重新提交相同正文可建立新修订重试。删除文档取消其未完成导入，后来的修订取消尚未处理的中间稿。最新版本只需等待仍有效的项目范围，单项目归档不阻塞其他项目的共享文档。若原编辑者已失去全部相关权限且未发布修订已经失败，合法成员可从最后可见的已发布基线继续维护。

移除团队成员、管理员降权和项目归档更新权限修订，旧资料、引用、历史回答与后台任务继续检查当前权限；没有权限的排队会议和来源配置任务停止。共享会议仍有其他合法项目时继续处理。项目归档保留历史原件，不作为硬删除或归档恢复入口。全量替换数据来源可传 `expected_data_sources` 比较原配置；旧配置不能无提示覆盖其他管理员已经添加的来源，冲突返回 `409 source_configuration_changed`，失败事务不留下新群注册。

协作修改记录操作人、操作类型、前后可见范围、请求 ID 与时间。会议及群聊记录的正文只读，可调整 Space 可见范围并添加个人标签。成员须同时满足选定范围和原始读者名单、群受众等来源限制。此次设置用于 Space，Chat 检索及原文引用仍依照原始来源权限。

## 12. 浏览器 Chat 会话

以下路径在 `/api/v1` 下。Chat 使用当前会话身份和指定团队，服务端根据团队与项目成员资格限制可用于既有 Harness 的范围。会话按用户和团队隔离。

| 方法及路径 | 用途 |
| --- | --- |
| `POST /chat/ask` | 提交 `team_id`、`session_id` 和 `content`。首次创建会话，后续问答沿用同一上下文。返回回答状态、引用、处理步骤和耗时。传 `include_timeline: true` 时另外返回时间线。 |
| `POST /chat/ask/stream` | 请求字段与 `/chat/ask` 相同，通过 SSE 发送实时进度、回答增量和最终结果。 |
| `GET /chat/sessions?team_id=…` | 列出本人的会话及目前仍有权读取的问答记录。 |
| `PATCH /chat/sessions/{id}?team_id=…` | 更新标题。 |
| `DELETE /chat/sessions/{id}?team_id=…` | 从 Chat 历史移除该会话，已有运行记录继续按审计权限保存。 |

同一会话的上一轮仍在执行时返回 409。前端通过 Space API 打开当前可见的来源。团队问答与现有 `/qa/ask` 复用同一编排，浏览器会话 ID 不作为旧接口的会话入口。

浏览器回答和历史中的引用可带 `snippet`，取自该引用对应的已授权索引片段的原文，用于 Space 中的定位。旧引用可能没有定位片段。

当答复保留了校验后的分段关系时，返回 `answer_parts`。每段包含 `text` 和属于该段的 `citation_ids`，用于在正文后放编号引用。编号对应可见引用，点开后仍通过 Sources 面板读取原文及 Space 位置。

浏览器有据回答的最终 `answer_parts` 保持原问答链的内容和顺序。配置了总结能力时，Chat 用一次独立调用从校验后的正文生成简短 `summary`，通过同名事件先发给浏览器，再依次发送带引用的最终正文 `part`。会话历史返回同一条摘要；旧记录可以仍有 `presentation_role`。

最终答复和历史引用带有 `display`，其中包含经过 Space 授权的标题、资料类型和项目名，前端可同时呈现正文和链接。当前在 Space 不可见的资料返回 `null`。

流式响应的每条 `data:` 都是 JSON。事件 `progress` 提供阶段与状态，读取资料时可带当前可见的 `source_names`。事件 `delta` 的 `text` 是待核对正文，补搜或重试时 `reset` 清除草稿。事件 `done` 的 `answer` 是最终保存的答复，含已核对的引用。事件 `error` 结束请求并返回安全错误码。模型的内部推理文本和逐步草稿正文不进入历史。

新会话用首条问题并行生成标题。事件 `title` 携带已保存的标题，可在 `done` 前后到达。客户端收到 `done` 即可展示最终答复。生成失败时保留首问摘录，手动改名优先。

有证据的 Chat Completions 回答通过 `part` 逐段发送，每段同时携带 `text`、`citation_ids` 和带显示信息的 `citations`。该事件只引用本轮授权证据，整轮仍以核对后的 `done` 为准。`reset` 同时清除草稿的文字和引用。

最终答复和会话历史均返回 `processing_steps`。新版会话保存本轮实际使用的来源，回读时重新核验权限并解析文件名。

参考事件设计与上游传输。 [AI SDK UI 流协议](https://github.com/vercel/ai/blob/main/content/docs/04-ai-sdk-ui/50-stream-protocol.mdx) · [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)
