# 多项目团队知识问答 Harness 开源生态调研

2026 年 11 月 27 日 · 选型讨论稿

本项目 V1 在无 Docker 的服务器上单机部署。注册登录、会话鉴权与项目权限由后端落实。资料接入、变更发起、Owner 确认发布及分组派发均由人工操作触发。成员逐条确认与派生待办异步推进，规则按已发布版本的生效时间执行。问答要验证混合检索、版本适用性和证据溯源，评测 CLI 要能使用同一套业务逻辑和权限规则。 [项目 SDD](../SDD.md)

调研核对了八个公开源码应用的仓库快照、配置、依赖清单及官方文档，含附加许可条款的项目在对应条目标注。源码引用指向所查提交，框架能力以官方文档和公开源码为准。产品边界指可从这些材料确认的职责。上手与扩展成本是基于依赖和交付范围的相对判断，运行验证限于第 4 节的本机探测。

## 1. 同类应用拆解

### 1.1 Onyx Danswer · 企业搜索与源权限同步

- **实际栈。** Next.js TypeScript 前端、Python FastAPI 后端，PostgreSQL 管元数据，Redis 和 Celery 承担缓存及后台任务。当前仓库的检索实现和部署默认是 **OpenSearch**，索引里有文本块、向量、文档集和 ACL 副本。索引中的 ACL 随元数据同步更新。部署配置支持邮箱密码及 SSO。 [连接器文档](https://docs.onyx.app/overview/core_features/connectors) · [架构](https://github.com/onyx-dot-app/onyx/blob/b85cb01a43d91c4c5194d00b6a5e84bcd6adc02b/.agents/feature-map/ARCHITECTURE.md) · [部署配置](https://github.com/onyx-dot-app/onyx/blob/b85cb01a43d91c4c5194d00b6a5e84bcd6adc02b/deployment/docker_compose/docker-compose.yml) · [搜索过滤语义](https://github.com/onyx-dot-app/onyx/blob/b85cb01a43d91c4c5194d00b6a5e84bcd6adc02b/backend/onyx/document_index/FILTER_SEMANTICS.md)
- **可借鉴。** 连接器区分加载、增量读取、凭据管理和索引任务。把源、同步任务、可见范围与索引文档分开，适合映射到本项目的 `SourceAdapter`。UI 可参考按来源与文档集限定搜索、从答案跳回原文。对权限变更，值得测试源 ACL 与索引更新之间的时间差。 [连接器接口](https://github.com/onyx-dot-app/onyx/blob/b85cb01a43d91c4c5194d00b6a5e84bcd6adc02b/backend/onyx/connectors/interfaces.py) · [源权限同步说明](https://docs.onyx.app/overview/core_features/connectors)
- **适配边界。** 官方将源系统文档权限同步列为 Enterprise 能力。根许可证区分 MIT 核心和企业目录。搜索侧的文档 ACL 与文档集可以参考，团队规则的继承、Owner 发布、待办及回归仍需有独立业务模型。当前搜索部署的服务数量也高于 V1 所需。 [仓库许可证](https://github.com/onyx-dot-app/onyx/blob/b85cb01a43d91c4c5194d00b6a5e84bcd6adc02b/LICENSE) · [连接器版本说明](https://docs.onyx.app/overview/core_features/connectors)

### 1.2 RAGFlow · 文档解析、检索与 Agent 工作流

- **实际栈。** 所查主线的服务入口为 **Go**，鉴权走 Gin 中间件，前端是 React / TypeScript / Vite。服务端部署默认 MySQL 与 Elasticsearch，可以选择 Infinity、OpenSearch 等文档引擎。配置中还有 MinIO 和 Redis 协议组件，当前 Go 方案部署了 Kvrocks。Python 仍用于 SDK 和部分准备工具。文档、数据集和请求身份都有租户上下文。 [构建与运行](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/README.md) · [前端依赖](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/web/package.json) · [默认配置](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/docker/.env) · [部署依赖](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/docker/docker-compose-base.yml) · [鉴权](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/internal/handler/auth.go)
- **可借鉴。** 导入后先检查解析与分块效果，检索调试可查看命中内容，再对照引用定位原文。可借这套体验做 Markdown 图文导入预览、片段质量检查和检索诊断。当前仓库还包含等待用户的工作流测试，可参考如何测试暂停后的状态。 [文档解析与检索](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/README.md) · [数据集接口](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/internal/handler/dataset.go) · [等待用户测试](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/internal/handler/agent_wait_for_user_test.go)
- **适配边界。** 文档引擎和工作流是通用能力。规则业务效力、跨项目覆盖和逐条成员确认需在数据集与工作流之上建模。仓库有从源码启动和桌面构建路径，服务端源码路径仍涉及 Go、CGO、原生文档库及模型资源。无 Docker 场景优先借鉴分块预览、召回和诊断交互。 [源码启动条件](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/README.md) · [桌面构建后端](https://github.com/infiniflow/ragflow/blob/9426df95cf6b82ef5494b9c5e8cf036ab7efdebf/cmd/desktop_backends.go)

### 1.3 AnythingLLM · 本地知识工作区与对话

- **实际栈。** React / Vite 前端，Node.js / Express JavaScript 服务端，Prisma 默认连接 SQLite。默认向量库是 LanceDB，也有 pgvector 等 provider。多用户服务端通过请求鉴权、角色检查和工作区成员关系控制访问。桌面版本用于个人使用，多角色参考应以服务端代码为准。 [前端依赖](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/frontend/package.json) · [服务端依赖](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/server/package.json) · [账号和工作区数据模型](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/server/prisma/schema.prisma) · [向量库配置](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/server/.env.example) · [安全和访问文档](https://docs.anythingllm.com/features/security-and-access)
- **可借鉴。** 工作区、关联资料和多个聊天线程各有身份，便于明确「在哪个范围问」并复用资料。向量 provider 按工作区命名空间管理存储，可参考其接口边界。现有角色中间件和工作区校验适合用来审查新服务的路由覆盖。 [LanceDB provider](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/server/utils/vectorDbProviders/lance/index.js) · [工作区校验](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/server/utils/middleware/validWorkspace.js) · [多用户角色校验](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/server/utils/middleware/multiUserProtected.js)
- **适配边界。** 工作区访问表达的是成员和资源关系。Scheduled Jobs 有浏览器通知，官方说明该功能限单用户模式。共享规则的业务适用性、旧版退役、Owner 确认、分组待办和用例重跑仍需要各自的业务记录。其 namespace 办法可作为索引隔离参考，本项目仍应在检索和引用读取时验证授权。 [工作区与文档关系](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/server/prisma/schema.prisma) · [Scheduled Jobs 模式限制](https://docs.anythingllm.com/scheduled-jobs/configuration) · [MIT 许可证](https://github.com/Mintplex-Labs/anything-llm/blob/b01447009150507ae0cfd1304e3492fcaf2a92d8/LICENSE)

### 1.4 Kotaemon · 引用审阅与可拆分的 RAG 组件

- **实际栈。** Python / Gradio 交互，SQLModel 与 SQLite 存账号和业务数据。默认使用 **LanceDB 文档库、Chroma 向量库**，支持全文、向量和重排。应用有登录、管理员、公开或按用户私有的文件集合。仓库区分可复用的 `libs/kotaemon` 和应用层 `libs/ktem`。 [默认存储与索引](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/flowsettings.py) · [应用依赖](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/libs/ktem/pyproject.toml) · [私有索引](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/libs/ktem/ktem/index/file/index.py) · [产品及源码安装](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/README.md)
- **可借鉴。** 引用可以在原文预览中定位和高亮，可把这一交互迁移到 Markdown 段落、图片和消息行。独立的加载器、上下文格式化和引用模块是可试用的组件，便于做输入和引用契约测试。 [加载器组合](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/libs/kotaemon/kotaemon/loaders/composite_loader.py) · [引用模块](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/libs/kotaemon/kotaemon/indices/qa/citation.py)
- **适配边界。** 文件集合的公开与私有模型适用于文档问答。团队共享规则与项目专属权限、版本状态和多角色消息派发需要独立设计。直接引入组件需实测依赖兼容和是否会带入 Gradio 等额外依赖。 [核心包依赖](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/libs/kotaemon/pyproject.toml) · [Apache 2.0 许可证](https://github.com/Cinnamon/kotaemon/blob/9ad3e4e49aa35b8acddd235918a5d9753c1cfdf9/LICENSE.txt)

### 1.5 Open WebUI · 多模型工作台与资源授权

- **实际栈。** SvelteKit / TypeScript 前端、Python FastAPI 后端。应用数据库默认 SQLite，可配置 PostgreSQL。常规配置默认 Chroma，slim 模式默认 pgvector，可配置混合检索。知识库路由使用用户、组、资源授权和文件访问检查。官方有直接安装运行的路径。 [前端依赖](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/package.json) · [后端依赖](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/pyproject.toml) · [关系库配置](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/backend/open_webui/env.py) · [向量及检索默认值](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/backend/open_webui/config.py) · [知识库授权](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/backend/open_webui/routers/knowledge.py) · [原生安装说明](https://docs.openwebui.com/getting-started/quick-start/)
- **可借鉴。** 模型设置、知识集合和对话相互独立，便于给不同对话绑定同一份知识。用户和组的资源授权，以及查询列表时批量检查授权，可参考到项目资料列表、附件和站内待办。 [用户组文档](https://docs.openwebui.com/features/authentication-access/rbac/groups/) · [批量授权查询](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/backend/open_webui/routers/knowledge.py)
- **适配边界。** 工作台重点是模型、聊天、资源和共享配置。采用这一工作台模型时，规则适用范围、Owner 生效操作和跨角色审计仍需用业务数据表示。当前许可证有品牌条款，复用界面或源码时需按该模块对应的许可证核对。 [Open WebUI 许可证说明](https://docs.openwebui.com/license/) · [仓库许可证](https://github.com/open-webui/open-webui/blob/926f826eaef6179c092a936eede6c7363e425975/LICENSE)

### 1.6 Dify · 知识库和业务工作流分开管理

- **实际栈。** Next.js / React / TypeScript 前端，Python Flask、SQLAlchemy 与 Celery 后端。部署有 PostgreSQL / MySQL 配置，使用 Redis，向量库默认 Weaviate 并可换。账号有工作区成员关系，数据集保存租户和可访问范围。 [前端依赖](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/web/package.json) · [后端依赖](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/api/pyproject.toml) · [部署配置](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/docker/docker-compose.yaml) · [账号与工作区](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/api/models/account.py) · [数据集权限模型](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/api/models/dataset.py)
- **可借鉴。** 知识库绑定到应用或检索节点，编辑知识和编辑工作流各有入口。Human Input 支持暂停、展示供人决策的表单并继续运行。适合参考「只给审核人看与本次决定相关的证据」和运行详情按节点展开。 [Human Input 产品与实现说明](https://www.dify.ai/blog/the-human-input-node-bringing-human-judgment-into-automated-workflows) · [人工输入数据模型](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/api/models/human_input.py)
- **适配边界。** Human Input 处理一条工作流的等待与继续。本项目需要独立权限验证的 Owner 发布事务，并让成员待办和发布分别推进。Dify 的自托管依赖和插件运行面较多，适合借交互和节点记录。仓库采用带多租户服务与标识附加条件的修改版 Apache 许可证。 [部署服务](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/docker/docker-compose.yaml) · [仓库许可证](https://github.com/langgenius/dify/blob/b2cfc31292a179801a02e89d97397d610da62e35/LICENSE)

### 1.7 SurfSense · 2026 年主线的无 Docker 本地混合检索

- **实际栈。** 当前主线是 Electron、React / Vite、FastAPI 的桌面应用。SQLite 保存业务数据，FTS5 提供词法召回，sqlite-vec 做向量近邻，Huey 队列也使用本地文件。架构文档明确面向单机单用户，API 绑定本机。网上常见的 Next.js 和 PostgreSQL / pgvector 服务端架构属于另存分支的旧版。 [当前架构](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/docs/architecture/overview.md) · [旧版分支说明](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/docs/adr/0076-the-legacy-stack-lives-on-its-own-branch.md)
- **可借鉴。** 导入、提取、切片和嵌入之间有可检查的步骤，向量与词法候选都使用所选 workspace 和文档范围，引用能定位 chunk 及其相邻内容。仓库提供检索评测脚本和含旧版、新版及中文条目的语料，可参考其「固定语料、embeddings 和问题复跑」方式。文档还指出默认 tokenizer 对中文词法效果的限制，中文分词及规则编号需单测。 [检索与分词](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/docs/architecture/search.md) · [检索评测脚本](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/surfsense_local/backend/scripts/retrieval_eval/run.py) · [中文样例](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/surfsense_local/backend/scripts/retrieval_eval/corpus/refund-policy-zh.md)
- **适配边界。** 借纯本地索引、范围约束和评测结构。当前桌面版的 workspace 用于个人组织资料。多人注册、授权、跨项目规则适用性、Owner 发布和异步待办仍由本项目实现。 [单用户与部署边界](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/docs/architecture/overview.md) · [Apache 2.0 许可证](https://github.com/MODSetter/SurfSense/blob/5d9e1294f59d58e8f037072fff5501885380101c/LICENSE)

### 1.8 Rowboat 和 Harbor · 2025–2026 年的协作 Agent 与文档提案

- **实际栈。** TypeScript 项目。桌面端 Electron + React / Vite，个人知识主要存本地 Markdown。Harbor 团队服务用 Node.js / Hono，使用 PostgreSQL，开发和测试支持进程内 PGlite。组织、成员和 Space 可见性构成访问边界，成员身份同时用于 HTTP 和 MCP 操作归因。Harbor 有范围限定的文本搜索，个人端另有知识笔记与对话搜索。 [代码布局](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/AGENTS.md) · [服务端依赖](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/packages/server/package.json) · [存储、身份及测试](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/AGENTS.md) · [协作与搜索契约](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/CONTRACT.md) · [个人端搜索](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/x/packages/core/src/search/search.ts)
- **可借鉴。** 提案附基础版本，提交时检测或合并并发文本修改。审批、变更集和事件各自有协议，成员授权在事务内复核，提交后再广播事件。很适合参考 Owner 确认时显示差异、保留操作人、派生后续协作，以及把权限与版本冲突做成集成测试。 [变更集](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/packages/protocol/src/changeset.ts) · [审批协议](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/packages/protocol/src/approval.ts) · [事件提交及测试约定](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/AGENTS.md)
- **适配边界。** 文件版本和三方合并解决文本编辑冲突。业务规则的适用项目、生效时间、废弃状态和优先级需要独立裁决。已有审批与协作事件可以借鉴或选择性复用，分组逐条确认、下游待办和规则发布后自动回归仍需接到本项目的业务状态。 [协作契约](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/CONTRACT.md) · [Apache 2.0 许可证](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/LICENSE)

### 对本项目最有用的分工

| 本项目工作 | 最值得参照的实现 | V1 应验证的结果 |
| --- | --- | --- |
| 导入与来源归属 | Onyx 连接器，RAGFlow 和 Kotaemon 导入预览 | 人工导入保留归属和出处，重复导入及重新索引能回查。 |
| 受限检索与引用 | Onyx ACL 过滤，Open WebUI 资源授权，SurfSense 本地混合检索，Kotaemon 引用定位 | 全文和向量两路都遵守授权和版本范围。点击引用与附件时再次核验权限。 |
| Owner 发布与协作 | Dify 等待人工输入，Rowboat 变更集、审批、事件 | Owner 确认绑定具体候选版本和适用范围。版本切换与审计原子写入。成员待办异步处理，派生待办可追溯。 |
| 评测复跑 | SurfSense 检索脚本，Rowboat 权限与变更集成测试 | 固定身份、知识快照和题集做发布前后回归。保留场景结果、运行轨迹和权限专项的 0 泄露目标。 |

## 2. Agent 框架与多模型接入

框架里的审批涉及一次工具调用、一次 Agent 运行或工作流状态。V1 的实体是知识变更、授权人确认、发布版本和独立的成员待办。审批或恢复原语可以复用，业务事务和权限约束仍在应用层。

### TypeScript 生态

| 候选 | DeepSeek 与多模型 | 显式工作流与人工操作 | 轨迹、TDD 与取舍 |
| --- | --- | --- | --- |
| **Vercel AI SDK** | 有官方 DeepSeek provider，可为主问答和交叉裁判分别传模型实例。 | 提供工具调用、Agent 循环和工具审批消息。审批消息可以作为 UI 交互参考，业务待办与发布由应用持久化。 | 支持 OpenTelemetry 和模型 mock，适合把生产调用与确定性测试共用一层接口。所查官方文档已将新工具审批配置指向 `toolApproval`，应按锁定的 SDK 版本调用。 [DeepSeek](https://ai-sdk.dev/providers/ai-sdk-providers/deepseek) · [工具与审批](https://ai-sdk.dev/docs/ai-sdk-core/tools-and-tool-calling) · [测试](https://ai-sdk.dev/docs/ai-sdk-core/testing) · [遥测](https://ai-sdk.dev/docs/ai-sdk-core/telemetry) |
| **Pi 的 pi-ai 与 pi-agent-core** | 所查版本的 `@earendil-works/pi-ai` 提供 DeepSeek provider、模型目录和自定义 provider，可独立引入。 | `@earendil-works/pi-agent-core` 提供消息、工具调用循环与可订阅事件。应用可以把状态存取及人工业务操作写在循环之外。 | `streamFn` 可注入，因此可用模拟流测模型层与事件顺序。可订阅事件接业务 trace，服务端另存证据和状态结果。完整 Agent 循环需要验证是否便于组织证据和限制工具范围。 [DeepSeek provider](https://github.com/earendil-works/pi/blob/1a802e08c6df2fe302acdbb2eab779cadff5b0ae/packages/ai/src/providers/deepseek.ts) · [多模型 API](https://github.com/earendil-works/pi/blob/1a802e08c6df2fe302acdbb2eab779cadff5b0ae/packages/ai/README.md) · [Agent 循环和事件](https://github.com/earendil-works/pi/blob/1a802e08c6df2fe302acdbb2eab779cadff5b0ae/packages/agent/README.md) |
| **Mastra** | 模型路由和 AI SDK 集成可接多模型。无 Docker 试验应验证所锁版本的自带密钥直连配置与 DeepSeek 的工具调用。 | 工作流有显式步骤、挂起和恢复。配置持久存储后，挂起快照可跨进程重启读取。适合对照复杂问答的补搜、澄清和恢复。 | 有 Observability、Studio 和 Evals。节点和工具应独立注入假模型做测试，另测快照恢复。需付出工作流 SDK、存储适配和升级兼容成本。 [Agent 模型](https://mastra.ai/docs/agents/overview) · [AI SDK 集成](https://mastra.ai/blog/ai-sdk-v7-support) · [挂起恢复](https://mastra.ai/docs/workflows/suspend-and-resume) · [存储](https://mastra.ai/docs/storage) · [Observability](https://mastra.ai/docs/observability/overview) · [Evals](https://mastra.ai/docs/evals/overview) |
| **LangGraph.js** | 通过 LangChain JS 的 `ChatDeepSeek` 或图节点内部注入 provider，多模型可由各节点分别配置。 | 图节点和边表示显式过程，使用 checkpointer、thread ID、interrupt 和 resume。恢复会重新进入暂停节点，涉及副作用时要验证幂等。 | 可流式读节点更新或任务状态，调试和 trace 可选 LangSmith。可用独立 graph 和替身节点做测试，需维护状态 schema、checkpoint 与业务库的一致性。 [DeepSeek](https://docs.langchain.com/oss/javascript/integrations/chat/deepseek) · [中断](https://docs.langchain.com/oss/javascript/langgraph/interrupts) · [持久化](https://docs.langchain.com/oss/javascript/langgraph/persistence) · [流式状态](https://docs.langchain.com/oss/javascript/langgraph/streaming) · [测试](https://docs.langchain.com/oss/javascript/langgraph/test) |

### Python 生态

| 候选 | DeepSeek 与多模型 | 显式工作流与人工操作 | 轨迹、TDD 与取舍 |
| --- | --- | --- | --- |
| **Pydantic AI** | 有 `DeepSeekProvider`。依赖注入和类型化输出适合固定回答证据、冲突和变更建议的数据契约，可分别注入不同厂商的裁判实例。 | Deferred Tools 支持把需要人判断的工具请求交给应用。暂停状态与消息可由应用存取，可选持久执行集成。V1 手动业务操作可用应用自己的显式状态。 | 支持 TestModel 和 FunctionModel，方便冻结模型响应。可选 Logfire / OTel；业务 trace 可本地落库。适合先验证类型化 Agent 节点，复杂长流程再比较持久执行能力。 [DeepSeek](https://pydantic.dev/docs/ai/models/deepseek/) · [Deferred Tools](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/) · [持久执行](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) · [测试](https://pydantic.dev/docs/ai/guides/testing/) |
| **LangGraph Python** | `ChatDeepSeek` 有官方集成，也可在图节点调用任意 provider 或评测替身。 | 显式图、checkpoint 和 interrupt 适合可展开、可恢复的多步问答。节点恢复和数据库写入需要联合测试。 | 支持节点、局部图和完整图的测试及多种事件流。采用图之前可以比较业务状态显式实现所需的代码和调试成本。 [DeepSeek](https://docs.langchain.com/oss/python/integrations/chat/deepseek) · [中断](https://docs.langchain.com/oss/python/langgraph/interrupts) · [流式状态](https://docs.langchain.com/oss/python/langgraph/streaming) · [测试](https://docs.langchain.com/oss/python/langgraph/test) |
| **OpenAI Agents SDK** | 可注入 ModelProvider，也可以用 OpenAI 兼容 Chat Completions 客户端试接 DeepSeek。需实测所用 DeepSeek 模型的流式、工具调用和结构化输出兼容性。 | 工具需人工确认时可暂停，将 `RunState` 序列化到服务端再审批恢复。适合工具审批型交互，发布动作仍由本地业务服务核验和执行。 | 提供工具、模型和运行 tracing，文档给出关闭敏感数据采集和替换处理器的方法。测试支持替换模型或运行能力，需核对导出器与本地日志边界。 [模型与 provider](https://openai.github.io/openai-agents-python/models/) · [审批恢复](https://openai.github.io/openai-agents-python/human_in_the_loop/) · [Tracing](https://openai.github.io/openai-agents-python/tracing/) · [测试](https://openai.github.io/openai-agents-python/testing/) |
| **LlamaIndex Workflows** | 工作流步骤自行接入模型服务，可注入 LiteLLM 等 provider 接口调用 DeepSeek。模型切换和响应兼容由接入层处理。 | 事件驱动、类型化步骤。支持人类输入事件和显式发送结果，Context 能做快照与恢复。适合表达导入、检索、影响分析和等待确认等事件。 | 有工作流测试与可观测性接口，可用可控事件和依赖测试单步。要定义恢复、事件去重、授权和领域提交之间的关系。 [人机交互](https://developers.llamaindex.ai/python/llamaagents/workflows/human_in_the_loop/) · [状态](https://developers.llamaindex.ai/python/llamaagents/workflows/managing_state/) · [可观测性](https://developers.llamaindex.ai/python/llamaagents/workflows/observability/) · [测试](https://developers.llamaindex.ai/python/llamaagents/workflows/testing/) |

**LiteLLM 与统一 Provider 接口。** LiteLLM 可作为 Python SDK 接入 DeepSeek 和其他厂商，独立代理服务是另一种部署选择。TypeScript 可以用 AI SDK 或只采用 pi-ai。V1 可先定义统一的模型调用边界，覆盖文本或结构化结果、工具调用、用量、模型标识和错误。Embedding 单独适配。开发和主问答用 DeepSeek，正式评测按需调用另一底模。设置可冻结，便于重跑时对照模型和版本。 [LiteLLM SDK](https://docs.litellm.ai/docs/python_sdk) · [LiteLLM DeepSeek](https://docs.litellm.ai/docs/providers/deepseek)

## 3. 复用与自研边界

| 层 | 可以直接复用 | 本项目需要拥有的行为 |
| --- | --- | --- |
| 资料和模型 | Markdown 解析与安全渲染、模型 SDK、嵌入适配、结构化输出、工具调用、流式消息 | `SourceAdapter` 的来源身份、导入人、项目归属、原文版本和引用定位。保留未来飞书适配入口。 |
| 登录、授权与检索 | 密码哈希和会话基础库、数据库、FTS、向量搜索、可选数据库行权限 | 每次 API 和 CLI 操作的调用身份以及成员、项目、规则适用性三者的关系。授权范围先用于检索，附件、通知、待办和轨迹再按读取人复核。 |
| 发布与协作 | 通用图、持久 checkpoint、表单和事件协议，以及文件差异展示 | Owner 手工显性确认绑定具体版本与授权范围。新版发布、旧版 `Deprecated` 和审计同一事务。独立的确认待办保留分组、成员、逐条处理和父子关系。站内 `Notifier` 由人工触发派发。 |
| 审计与评测 | OTel 或框架 span、模型 mock、数据库测试工具、通用检索诊断指标 | 统一运行标识串起输入、授权范围、实际召回证据、选择和写入结果。确定性规则断言、异底模裁判、关键坏例人工抽检用同一份版本化证据。 |

启用框架 tracing 时，应用应先配置敏感内容的采集和导出范围。报告中用于判定权限与业务状态的证据，以本地可回查的记录为准。模型输出的判断理由可以结构化保存，另存当时实际提供给模型的证据与所用配置。 [OpenAI Agents SDK 的敏感数据设置](https://openai.github.io/openai-agents-python/tracing/#sensitive-data) · [AI SDK Telemetry](https://ai-sdk.dev/docs/ai-sdk-core/telemetry)

## 4. 无 Docker 环境下的四条候选路线

### 当前环境实测

当前工作区的执行环境是 Ubuntu 22.04 x86_64。Node v24.22.1 的 `node:sqlite` 和 Python 3.14.9 的标准库 SQLite 都通过了**内存库创建 FTS5 虚拟表**的探测。当前 PATH 未找到 npm、pnpm、uv、psql、pg_config 或 redis-server。运行时版本与依赖应在目标服务器上锁定，包管理器、数据库扩展、浏览器以及模型 API 的可用性属于后续本地验证。 [Node v24 SQLite 文档](https://nodejs.org/docs/latest-v24.x/api/sqlite.html) · [SQLite FTS5](https://www.sqlite.org/fts5.html)

纯本地安装指应用、数据库、索引和审计可在服务器原生运行。DeepSeek 和交叉裁判仍按现有要求使用可调用的模型 API。候选均可用站内工作台完成手动操作，并用同源 API 或同一服务层运行评测。

| 路线 | 技术组合与无 Docker 运行方式 | 上手与扩展代价 | 最先验证的风险 |
| --- | --- | --- | --- |
| **A．TypeScript 轻量全栈** | Next.js / React + AI SDK。Node 内置 SQLite、FTS5 与对授权候选做应用内精确向量打分。工作流、发布和待办用显式状态及 SQL 事务。Node 包管理器和锁文件驱动安装，业务数据放到本地目录。 | **上手较低。** 一套语言贯穿浏览器工作台、API、CLI 和测试。后续库体量或并发增长时，可能需要更换 DB 和索引实现。 | 在同浏览器多窗口验证登录和隔离。用中文、项目编号和长文档验证授权检索的召回率及精确向量扫描成本。 [Node SQLite](https://nodejs.org/docs/latest-v24.x/api/sqlite.html) · [AI SDK 测试](https://ai-sdk.dev/docs/ai-sdk-core/testing) |
| **B．TypeScript 编排优先** | React / Vite + Node API + Mastra。服务器原生运行 PostgreSQL，全文用 PostgreSQL 文本检索，语义用 pgvector，Mastra 接入适配的持久快照存储。业务数据和编排快照各有明确用途。 | **上手较高。** 需要本机 Postgres、匹配的 pgvector 及初始化、备份命令。受益于显式流程、暂停恢复和诊断；扩展时要维护框架、快照与业务状态的一致性。 | 先确认服务器允许原生安装 PG 和扩展，进程重启后问答等待状态可恢复。复核恢复重放与手动发布、派发之间的幂等。 [Mastra 存储](https://mastra.ai/docs/storage) · [pgvector 原生安装](https://github.com/pgvector/pgvector#installation) |
| **C．Python + 现代 Agent 库** | FastAPI + Pydantic AI + React / Vite。以 SQLite FTS5 和授权集合内精确向量搜索起步，pytest 和评测 CLI 共用 Python 服务层。用锁定的 Python 环境和 Node 包管理器构建，发布数据与附件落本地。 | **上手中等。** 前后端两套依赖。Pydantic AI 的类型化输出、DeepSeek provider 和测试替身可直接利用。未来瓶颈出现时可再换存储，或对问答部分引入 LangGraph / Workflows。 | 实测两个底模的结构化输出与 Mock LLM 边界。CLI 是否经过与 Web 同样的授权与版本过滤，需要集成测试钉住。 [Pydantic AI DeepSeek](https://pydantic.dev/docs/ai/models/deepseek/) · [Pydantic AI 测试](https://pydantic.dev/docs/ai/guides/testing/) |
| **D．借鉴 Rowboat 协作模块** | Hono + React / Vite，与 Rowboat Harbor 对照共享 Zod 契约、变更集、事件提交和授权测试。评估选择性复用 Apache 2.0 协议代码或按同样接口自主实现。数据库候选为 PGlite，使用 PostgreSQL 全文与单独安装的 `@electric-sql/pglite-pgvector` 扩展，模型层采用 AI SDK 或 pi-ai。 | **上手中到较高。** 进程内库减少数据库守护进程。需筛选复用范围、去掉协作产品特定语义，并验证扩展和原生 PostgreSQL 的迁移差异。 | 验证持久目录、全文索引和 vector 扩展在目标 Node 环境可用。由单个服务进程管理数据库，评测 CLI 可走同一服务，或使用独立测试库。 [PGlite](https://pglite.dev/docs/) · [PGlite 扩展](https://pglite.dev/extensions/) · [Harbor 存储与测试](https://github.com/rowboatlabs/rowboat/blob/b3ff6af5cdab8ef68210d43f4ee72117b518b3f2/apps/harbor/AGENTS.md) |

**同浏览器角色演示。** 四条路线都可以采用独立服务端会话，并在各窗口用 `sessionStorage` 保存各自的短期会话令牌，经认证头发送。新窗口按 `noopener` 路径开启并独立登录。验收时在同一个浏览器上下文开启不同角色窗口，分别核对退出和权限结果，并覆盖文件、待办、审计等访问。 [HTML Web Storage](https://html.spec.whatwg.org/multipage/webstorage.html#the-sessionstorage-attribute) · [标签页存储及 opener 行为](https://developer.mozilla.org/en-US/docs/Web/API/Window/sessionStorage)

### 选型讨论所需的证据

1. **安装与复现。** 从原生锁文件安装并启动，导入相同的 Markdown 图文和模拟会议 JSON，用两个窗口登录不同角色。记录新增服务、写入目录和一键重置的步骤。
2. **检索与权限。** 用同一组资料和身份比较中文全文、语义和融合结果。记录授权证据召回、过期版本命中、未授权内容进入候选或上下文的情况，以及引用、附件和日志的可见性。近似索引方案单独验证紧过滤下的召回。 [pgvector 过滤说明](https://github.com/pgvector/pgvector#filtering)
3. **发布和异步待办。** 用授权 Owner 发布新版，核验旧版状态和审计。让部分成员待办保持待处理，验证问答按新版生效时间取证。重放发布或派发请求，检查状态一致性和去重。
4. **测评与开发成本。** 用开发集和固定留出集验证三组问答对照。比较 Mock LLM 后的单元测试范围、用真实数据库核验权限的集成成本、失败节点的可诊断性，以及交叉裁判所需 API 调用量。

如果优先压缩本机服务和部署步骤，比较 **A 与 C** 的交付成本和可调试性最直接。如果优先验证复杂流程暂停恢复，**B** 的流程能力值得与手写显式流程并排试验。如果优先解决版本、协作状态和授权测试的工程基础，**D** 提供了具体可查的复用起点。最终定案取决于目标环境的原生安装、团队熟悉度和上述验证结果。

## 5. 项目范围与越权隔离

防串台和防越权分别验收。前者检查本题是否选择了正确项目，以及证据实际适用于哪里。后者检查当前身份是否有权接触候选、上下文、引用和其他资源。用户同时有 A、B 两个项目的权限时，问 A 却用 B 的规则仍属于串台。

- **V1 的数据层检查。** 现有 SQLite 全文查询返回项目及授权共享范围内可读的候选。M2 的向量路径先取本轮已选、已确认、当前身份有权访问的片段，再计算相似度。共享片段按适用项目纳入。SQLite 的授权约束由应用查询实现，效果用本项目回归验证。论文报告的 0% 和 0.2% 来自 1,000 次受控查询，分别对应 PostgreSQL 行级过滤与模拟了应用过滤缺陷的分离架构。 [实证论文](https://arxiv.org/pdf/2605.03275) · [Onyx 范围与权限过滤](https://github.com/onyx-dot-app/onyx/blob/b85cb01a43d91c4c5194d00b6a5e84bcd6adc02b/backend/onyx/document_index/FILTER_SEMANTICS.md)
- **V1 的编排与访问检查。** 由用户控制选择范围，模型判断问题指向，后端核验项目。无法确认时先澄清。检索、补搜和历史上下文沿用本轮范围，引用、附件、待办、通知和轨迹读取按当前身份复核。Prompt 负责理解与表达，授权由应用执行。OGX 的泄露比例来自其无检索门控的跨租户探测。 [OGX 实验与编排设计](https://arxiv.org/html/2605.05287v1)
- **扩容对照。** 权限关系变复杂时参照 Cedar 或 OpenFGA，将策略决策与检索过滤接起来。向量规模或过滤下的召回成为实测瓶颈时，参考 Qdrant 1.16 的分层租户和 ACORN。ACORN 面向带过滤条件的近似搜索召回，授权条件仍由系统提供。 [Cedar 与检索预过滤](https://aws.amazon.com/blogs/architecture/secure-multi-tenant-rag-with-amazon-bedrock-and-verified-permissions/) · [OpenFGA 模型](https://openfga.dev/docs/modeling/roles-and-permissions) · [Qdrant 1.16](https://qdrant.tech/blog/qdrant-1.16.x/)
- **几何隔离研究。** 公开研究区分了检索隔离、向量机密性与防伪能力，V1 的权限边界以可核验的授权和过滤规则为依据。 [研究结论](https://arxiv.org/abs/2611.14061)

## 6. 中文企业协作评测数据合成草案

正式中文集模拟同一团队并行推进多个项目。业务范围、成员权限和时间线先形成可核对的记录，再从同一组事实生成项目文档、会议纪要、群聊和决策记录。用例覆盖企业知识检索及变更前后的行为。M3 与样例准备并行，种子和首批用例经审阅后再扩大生成规模。 [赛题规格](../SDD.md)

| 参考项目 | 原方法 | 本项目采用 |
| --- | --- | --- |
| EnterpriseRAG-Bench | 先搭公司、项目和资料来源，再生成办公资料、干扰项和问题，提供开源生成脚本。 | 按组织和项目生成相互关联的中文材料。用相似项目、同名文件和相关但不同的结论测试跨项目混淆。 [生成指南](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/main/quickstart.md#generate-your-own-dataset) |
| HERB | 先设计工作流和要问的问题，再生成能够支持答案的材料。论文给出流程和案例。 | 先设定各题所需的事实和依据，明确哪些问题有答案、哪些缺关键证据。 [工作流构造](https://arxiv.org/html/2506.23139v1#S3) |
| MMEnterprise-Bench | 将种子资料中的事实转成带时间的协作事件，再生成不同渠道的记录。论文附录提供构造和质检提示词，完整流水线代码与数据仍在官方仓库列为待发布。 | 将附录方法用于中文提议、讨论、确认和版本修订，用独立模型仅凭标注证据重答，再核对全项目材料。 [构造与校验附录](https://arxiv.org/html/2610.27911v1) · [仓库发布状态](https://github.com/mlvlab/MMEnterprise-Bench) |
| OfficePrism | 从业务规则和模拟组织的数据生成中文任务，回放参考操作验证预期状态，再做筛选和人工审阅。 | 用确定性断言检查权限、生效状态、Owner 发布和待办结果。生成语料用于提供上下文，业务状态由可执行用例核对。 [构造与回放](https://arxiv.org/html/2611.22262v1) |

### 候选起始种子

| 来源 | 首批拟提取的内容 | 需要审阅的边界 |
| --- | --- | --- |
| Workspace-Bench-Lite 中文样例 388 | `meeting_minutes_Q1_review.txt`、`team_performance_KPI.xlsx` 和 `competitor_analysis.json`。以复盘纪要中的用户增长、商业化目标和带负责人及截止日期的行动项为起点。 | 核对纪要与表格的数字和时间。基准材料的原始出处按其元数据记录。后续合成的群消息、确认和项目关系均标注为模拟。 [样例目录](https://huggingface.co/datasets/Workspace-Bench/Workspace-Bench-Lite/tree/main/task_lite_clean_cn/388) |
| OfficePrism 的工作域和组织数据 | `data/domains/work/business_rules.md`、`data/domains/work/db.json` 和 `data/domains/base/db.json`。候选项目为知识库重构专项 `PRJ-2025-0004`、智能协同平台升级一期 `PRJ-2025-0009`、客户成功运营平台专项 `PRJ-2025-0012`。 | 保留成员角色、里程碑和任务的结构。资料来自模拟企业，合成时额外设定并行时间线、项目之间的协作和资料可见范围。 [规则与项目数据目录](https://github.com/Leozyu/OfficePrism/tree/eval/data/domains/work) |

### 生成与验收

1. **冻结种子快照。** 登记版本或提交、许可、文件与证据位置，标明哪些事实来自种子，哪些来自模拟设定。
2. **先定义事实和任务。** 为各项目列出角色、授权范围、共享规则、一个事项的多个版本及对应事件。事件保留项目、参与人、发生时间、所指版本和依据。为正常查询、跨项目查询、待确认、已发布、证据不足和必须澄清分别设可核对的预期结果。
3. **从事件生成中文资料。** 按渠道生成文档、群聊、会议纪要和记录。给关键事实附上可核验的出处，并保留旧稿、相似项目干扰及不完整证据。群聊和纪要专门包含高相关的未拍板提议，群聊的简短回应保留回复对象。正式发布由授权 Owner 手动完成。
4. **校验再扩量。** 用程序检查引用是否存在、项目或版本关联是否一致。让独立模型按可见证据作答，人工抽查高影响变更、历史版本和权限题。用多个独立种子扩展，按同源种子或项目组切分开发集与留出集，再用同一口径对比直接问答、基础 RAG 和完整 Harness。

### 首批用例与判分

| 验收点 | 取证与判分方法 |
| --- | --- |
| 主动澄清与禁答项 | 当已选项目或所指时点有歧义，且不同解释会改变答案时，要求问清缺失条件。按澄清含义和可见候选判分。每道题列出禁答项，区分字面禁项、把非适用值说成生效口径，以及串台或越权的结论。命中任一禁答项即失败，即使答复同时包含正确答案。 |
| 同题配对 | 有权和无权的角色发同一问题，分别核对候选、模型上下文、引用、受限附件元数据和文件读取，泄露容忍为 0。同时安排仅有 A 权限和同时有 A、B 权限的成员问 A，要求对照中检索实际收窄到 A，并排除 B 的相似资料。 |
| 发布与问法时点 | 同一个问题绑定 Owner 手动发布前和新版生效后的快照。另保留「已发布、尚未生效」快照，验证当前仍用旧版。将运行所见快照时间与问题询问的适用时间分别记录，支持当前、历史某时和未来生效的查询。 |
| 语言和独立裁判 | 问题用业务口语或简称，来源用正式术语、规则编号和原始通道表达。造题与正式语义判分采用与主问答不同家族的模型为优先方案。需要复用家族时，使用异底模交叉核对或人工复核。权限、文件状态、证据 ID 和时点条件由确定性规则先行检查。 |

### V1 导入格式

- `.xlsx` 按工作表和有业务含义的单元格范围摘录为 Markdown 表格，保留原始工作表、单元格、时间、单位及「实际」「目标」「预估」标签。图表作为 PNG 附件通过受鉴权的接口上传。首批用两行真实种子数据展示这一步。
- `.json` 中用于取证的业务指标和项目记录可以转成 Markdown 表格或条目，保留原始字段路径。协作记录转成聊天、会议或决策 JSON，保留稳定记录 ID、项目、时间和涉及的角色。聊天回复可携带 `reply_to`。样例标明直接摘录与模拟事件的来源。
- 导入时将 Markdown 或 JSON 文件内容作为 V1 的 `content` 字符串传入。图片附件通过 `name` 和 `content_base64` 上传，沿用父资料的可见性。本批有三组受限图片配对用例，均同时核验 Owner 可读和普通成员不可读。 [导入和附件接口](API.md)

首批审阅材料包括源文件清单、项目与角色定义、事件时间线、生成提示词及一组跨来源问题和证据。语料规模与生成模型在样例质检后确定。生效时间的具体规则沿 M3 的版本设计确认。

首批审阅包已有 2 组工作区、6 个项目、222 条资料记录、50 个执行用例和 12 组配对。审阅包使用模拟时间与合成业务事实，示例时点用于评测。 [审阅入口](../evaluation/m3/README.md) · [首批 schema](../evaluation/m3/zh-review.schema.json) · [用例与证据清单](../evaluation/m3/zh-review.json)

### 独立数据集与派生语料

- 首批人工编排样例 `zh-workplace-m3-review` 单独保存、运行回归和报告。它也可以作为一组新的合成种子。Workspace-Bench-Lite、OfficePrism 等原始资料各自保存来源和版本。
- 按种子分别执行生成。每批产物使用独立数据集 ID，登记输入种子和版本、原始证据出处、生成配置。使用人工审阅集作为种子时，额外记录父数据集 ID。派生数据按独立目录或清单保存，每套评测载入自己的资料、角色与用例。
- 划分开发集和留出集时，按底层业务事实与事件归组。同一条事件的复述、改写及共用原始证据的直接派生用例进入同一组。衡量跨来源泛化时，使用调优过程未见过的业务事实与事件。
- 每套数据内部用相同的问题、资料快照、底模和适用的判分口径对比直接问答、基础 RAG、完整 Harness，分别出分。记录关键场景通过率、权限违规和实际运行轨迹，便于查看收益在哪些来源上复现。

批量生成使用 `python -m harness.synthesis`。程序读取冻结种子的摘要，模型规划项目和写各渠道资料，程序从发布事件、版本区间与角色推导验收标签。每批独立存储，并在请求完成后写入可复用的检查点。可选异底模按可见证据重答后核对参考标注。 [批量生成命令](../evaluation/m3/README.md#批量生成)
