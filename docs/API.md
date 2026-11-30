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
| `GET /containers/{id}` | 获取归属、原文定位、候选引用、模型批次数和处理毫秒数。`status=classified` 表示归属完成。`index_status=ready` 表示生成的子源已经可检索，`no_projections` 表示目前没有可投影片段。 |
| `GET /containers/{id}/raw` | 在原始阅读名单内且仍能访问容器所绑定的所有项目时，读取完整原文。 |
| `POST /containers/{id}/segments/{segment_id}/assignment` | 上传者用 `project_id` 和 `confirmed: true` 确认或纠正普通事实片段的归属。旧子源在同一事务内退出检索，新子源进入索引队列。含多个项目、提议或拍板的片段继续保留原文供核对。 |

`project_ids` 可选，省略时用上传者可写的项目作为候选。`aliases` 可提供从候选项目 ID 到简称列表的映射。`reader_ids` 可指定同一原始资料的其他阅读者。默认只有上传者在名单内。片段可见性取原始阅读名单与该片段项目权限的交集。对子源调用 `GET /sources/{source_id}` 返回 `origin`，包括容器 ID 和零基半开原文字符区间。具备整份原文权限时也返回容器名称。子源的 `/raw` 返回该片段。

文本支持 Markdown 和纯文本。JSON 会议与协同群分别用 `minutes` 和 `messages` 记录数组，每条带稳定的 `id` 和 `text`，可附 `reply_to`。结构化片段的 `origin` 另外包含原始记录 ID 和解码后记录内的字符区间。显式标为私聊的结构化报文在提交时拒绝。

分诊采用分段规则与授权候选目录。明确项目标记可直接归属。难段按有限窗口批量交给已配置的 DeepSeek，短确认在必要时补查同一原文中的前文。模型输出必须逐字映射到输入；歧义、跨项目关系、待确认变动和拍板记录保留在容器结果里。规则发布仍通过 M3 的授权确认入口。事件先保存、再由后台处理的做法参考 [MindRoom 持久入站](https://github.com/mindroom-ai/mindroom/blob/4b290d029d93ee7400f759f1d0d70819d88731c6/src/mindroom/matrix/durable_ingestion.py#L125)。

## 7. 站内收件箱与定向投递

Worker 在 SQLite 事务内重新校验发起人与收件人的权限，再更新投递状态。收件箱只保存已授权结果的资源引用。列表、打开及标记已读每次都按收件人和当前资源权限核验。原问答和变更正文通过对应的鉴权接口读取。该设计参考 Hermes 的稳定投递标识和 DeerFlow 的发前授权复核，站内投递直接由现有 Worker 执行。 [Hermes 投递队列](https://github.com/NousResearch/hermes-agent/blob/bcda26ea60cd839f4f149e0d82b85ac669ec0da5/cron/delivery_queue.py#L165) · [DeerFlow 发前复核](https://github.com/bytedance/deer-flow/blob/7bc22218380fbe1d2bfc2f61d8928eaa1bb1c16c/backend/app/scheduler/notification_delivery.py#L437)

| 方法与路径（省略 `/api/v1`） | 调用和返回要点 |
| --- | --- |
| `POST /inbox/deliveries` | 提交 `operation_id`、`kind`、`resource_id` 和 `recipient_id`，返回 HTTP 202 与投递记录。同一发起人重试同一操作和参数复用原记录，改参数重用操作 ID 返回 409。 |
| `GET /inbox/deliveries/{id}` | 发起人查看 `queued`、`delivered` 或 `cancelled` 及对应时间。 |
| `GET /inbox` 与 `GET /inbox/{id}` | 收件人列出及打开当前有权访问的已送达消息，返回消息类型、`resource_path`、送达时间和已读状态。列表可传 `limit`，默认 20，范围 1–100。 |
| `POST /inbox/{id}/read` | 收件人标记已读，重复调用复用首次已读时间。 |

`kind=answer` 使用问答运行 ID，发起人和收件人都是原提问者。`kind=change_review` 使用规则变更 ID，发起人是原作者或项目 Owner，收件人须是有权读取该变更的项目 Owner。资源权限不足或消息不属于当前账号时统一返回 404。送达前撤权时放入取消状态。送达后撤权时从收件箱隐藏，打开原链接仍按资源权限校验。现有 M3 待办通知继续使用 `/notifications`。
