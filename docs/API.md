# 团队知识问答 API 契约

M1 接口和 M2 问答接口可以通过 FastAPI 的 `/docs` 试用，参数也可查阅 `/openapi.json`。前端可以按下列用户路径联调。 [本地运行说明](../ROADMAP.md)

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
| `GET /healthz` | 查看 SQLite 和本地 Worker 的状态。 |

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

范围调整建议用 `scope_issue.reason` 和经过权限核验的 `candidate_project_ids` 表达。用户增减项目后提交新范围并继续提问。用 `GET /api/v1/runs/{run_id}` 查看自己的问答轨迹，服务端在读取时再次校验权限。共享资料入库时，导入者可用 `applies_to` 指定适用项目。空列表用于团队共享问答，指定项目的资料纳入相应项目问答，指定 `["shared"]` 的资料可供各项目使用。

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
