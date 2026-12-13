<p align="center">
  <img src="docs/images/logo.svg" width="112" alt="SuperEmployee Logo">
</p>

<h1 align="center">SuperEmployee</h1>

<p align="center">
  <strong>接入现有协作软件的 Always-on 知识 Agent</strong><br>
  协作事件接入 · 知识持续治理 · 项目权限隔离 · 回答有据可查
</p>

<p align="center">
  <img src="docs/images/badge-python.svg" alt="Python 3.14">
  <img src="docs/images/badge-fastapi.svg" alt="FastAPI 后端">
  <img src="docs/images/badge-react.svg" alt="React 19">
  <img src="docs/images/badge-langgraph.svg" alt="LangGraph 编排">
  <img src="docs/images/badge-sqlite.svg" alt="SQLite FTS5">
</p>

## 项目介绍

**SuperEmployee 面向多项目团队，从现有协作软件接入知识与组织关系。** 使用者在网页端或飞书中提问，系统在授权范围内查证并给出原文引用；后台随协作事件收录新内容、判断项目归属、更新知识索引，让后续问答跟上变化。

目前已接入飞书群聊与飞书会议（通过测试企业机器人接入，能够自动收录群聊记录和会议总结）。企微等渠道属于扩展方向，接入层与知识处理分离，为后续适配保留入口。

![SuperEmployee 协作软件接入：飞书与飞书会议已接入，企业微信、腾讯会议、微信和 QQ 为未来计划，由常驻 Agent 衔接组织、维护知识并提供可信问答](docs/images/software-integration.png)

## 产品演示

### 主要功能演示

目前已支持飞书群聊与会议接入，并提供以下功能：
- **飞书群聊**：在群内回答问题；在用户明确索取时提供其有权访问的原始文件。
- **飞书会议**：受邀后加入会议，会后收录会议总结。
- **Chat (网页端问答模块)**：展示问答思考过程，引用可追溯至原文。
- **Space (网页端数据管理模块)**：按项目集中管理文档、会议与群聊记录。

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <p><strong>飞书群聊</strong></p>
      <p><a href="docs/images/demo-feishu-chat.png"><img src="docs/images/demo-feishu-chat.png" width="100%" alt="飞书群聊：许知夏提问，机器人回答满减券规则并返回活动方案文件"></a></p>
      <p>依据资料回答问题，用户明确索取时提供原始文件</p>
    </td>
    <td width="50%" align="center" valign="top">
      <p><strong>飞书会议</strong></p>
      <p><a href="docs/images/demo-feishu-meeting.png"><img src="docs/images/demo-feishu-meeting.png" width="100%" alt="飞书会议：SuperEmployee 作为参会者加入会议，AI 总结已开启"></a></p>
      <p>受邀并完成绑定与授权后参会，会后收录总结</p>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <p><strong>Chat</strong></p>
      <p><a href="docs/images/demo-chat.png"><img src="docs/images/demo-chat.png" width="100%" alt="Chat：展开实际处理步骤，展示满减券问答与可跳转的原文引用"></a></p>
      <p>问答：展示思考过程，引用可追溯</p>
    </td>
    <td width="50%" align="center" valign="top">
      <p><strong>Space</strong></p>
      <p><a href="docs/images/demo-space.png"><img src="docs/images/demo-space.png" width="100%" alt="Space：618 项目资料列表，包含活动方案、会议和群聊记录及其来源"></a></p>
      <p>项目数据空间：集中管理文档、会议、群聊记录</p>
    </td>
  </tr>
</table>

### 典型问答场景

以下实测案例展示范围不明、证据不足、事项待确认，以及知识更新后的问答处理。点击图片可查看原图。

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <p><strong>澄清与续答</strong></p>
      <p><a href="docs/images/1.png"><img src="docs/images/1.png" width="100%" alt="澄清与续答：先询问这个项目的活动起止时间，补充 618 项目名称后，系统承接原问题并引用资料回答"></a></p>
      <p>项目不明时先追问，补充项目名后继续回答原问题</p>
    </td>
    <td width="50%" align="center" valign="top">
      <p><strong>证据不足</strong></p>
      <p><a href="docs/images/2.png"><img src="docs/images/2.png" width="100%" alt="证据不足：询问 618 实际支出和 ROI，系统区分计划预算与实际数据，并说明证据缺口"></a></p>
      <p>不胡编乱造，明确缺少实际数据</p>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <p><strong>待确认事项</strong></p>
      <p><a href="docs/images/3.png"><img src="docs/images/3.png" width="100%" alt="待确认事项：查询 618 KPI，系统引用会议记录说明权重调整仍为建议，未将活动目标作为正式考核口径"></a></p>
      <p>据会议记录识别待确认提议，不将建议当作正式结论</p>
    </td>
    <td width="50%" align="center" valign="top">
      <p><strong>更新后复问</strong></p>
      <p><a href="docs/images/4.png"><img src="docs/images/4.png" width="100%" alt="更新后复问：负责人在飞书群将演示安排从 12 月 10 日改至 11 日，成员原样重问后得到更新后的时间"></a></p>
      <p>改期消息收录后，同一问题从旧安排更新为新安排</p>
    </td>
  </tr>
</table>

## 核心设计

整体框架如下：

- **实时问答**：收到成员问题后，按当前权限定位项目、检索证据并组织回答，附上可回查原文的引用。
- **后台维护**：常驻监听群成员变化、群消息与文件、会议产物，收到事件后触发对应任务，更新知识与权限。

两条链路共享知识、权限与执行状态。知识治理随协作事件持续推进，更新后的知识成为实时问答的依据。

![SuperEmployee Always-on 架构：持续协作事件经常驻监听进入 Router 和持久队列，后台 Worker 处理后继续等待；问答链路共享知识、权限与执行状态](docs/images/always-on-architecture.png)

问答链路如下：

- **先确定范围**：本人同会话的历史用于理解问题，当前权限限定可读资料；项目不明时先澄清，补充后续接原问。
- **再核对证据**：在目标范围内检索与重排，区分提议、确认和历史记录，逐项回答并核验引用。
- **缺证时继续推进**：回答或核验时发现缺证，可针对性补搜一次；仍缺证时明确说明缺口，并保留实际处理记录。

![问答链路数据流：会话历史、用户问题和组织权限输入请求处理，结合知识库检索证据，经回答与引用核验后交付答复；范围不明时澄清续答，缺证时定向补搜，并保存会话与运行记录](docs/images/qa-workflow-dataflow.png)

## 评测结果

我们基于 **[Workspace-Bench-Lite-cn](https://huggingface.co/datasets/Workspace-Bench/Workspace-Bench-Lite/tree/main/task_lite_clean_cn)** 的中文办公资料，以及 **[OfficePrism](https://github.com/Leozyu/OfficePrism)** 的部分业务规则与结构化台账，构造相似项目、混合来源、信息变化和缺证场景，建立自建评测集。评分结合程序检查与独立模型裁判。

![评测结果：43 道混合来源题中，混入其他项目资料的题数由 40 降至 0；30 道相似项目题中，任务通过数由 0 提高至 28](docs/images/evaluation-results.png)

- **串台率：93.0% → 0%（越低越好）。** 统计回答模型读到了其他项目资料的题目比例。在 43 道混合来源题中，整份原文 RAG 有 40 题出现串台，SuperEmployee 为 0 题。
- **相似项目问答通过率：0% → 93.3%（越高越好）。** 在 30 道相似项目题中，基础 RAG 通过 0 题，SuperEmployee 通过 28 题。通过要求事实、项目范围、引用等检查及独立裁判均合格。

具体数据划分、判分口径以及评测标准见[完整评测说明](docs/REPORT.md#第四章-验证与评测)。

**留出集复测（2026-12-13）：** 严格问答通过 **12/17（70.6%）**，写侧完整检查通过 **16/20（80.0%）**；问答平均 **6.66 秒**，P95 **9.53 秒**。最终作答上下文与引用未出现旁项目记录，但项目探测阶段仍有旁项目线索，2 题最终上下文含该题禁止使用的提议记录；另有 2 项定时投递未支持。上图及两项对照来自历史开发集，本轮仅复跑当前 Harness。[本轮配置与汇总](evaluation/m5_mixed/results/2026-12-13-holdout-summary.json)

## 快速开始

### 预览界面与保存的演示问答

需要 Node.js 22 或更新版本及 npm，在前端仓库运行：

```bash
git clone https://github.com/linsh63/super-employee.git
cd super-employee/frontend
npm ci
VITE_DATA_MODE=mock npm run dev -- --host 127.0.0.1 --port 5177 --strictPort
```

打开 <http://127.0.0.1:5177>。Mock 模式提供预置资料、已保存问答和过程回放，不调用模型，也不连接真实飞书。

### 运行完整服务

后端需要 Linux、Python 3.14、支持 FTS5 的 SQLite，以及可用的模型 API 和本地检索模型。API 与后台 Worker 共用工作区，飞书监听器按需启用。

按[部署指南](docs/DEPLOYMENT.md)完成依赖安装、模型配置、账号初始化及前端 API 模式切换；[飞书接入步骤](docs/DEPLOYMENT.md#飞书接入)包含身份映射、来源绑定与监听器配置。

## 更多资料

| 资料 | 内容 |
| --- | --- |
| [完整报告](docs/REPORT.md) | 架构、核心设计、数据构造、评测、限制与演进规划 |
| [部署指南](docs/DEPLOYMENT.md) | 完整启动、模型配置、健康检查、测试与飞书接入 |
| [API 文档](docs/API.md) | 身份、团队、资料、问答和接入契约 |
| [飞书渠道文档](harness/channels/README.md) | 渠道能力、事件、权限及会议接入说明 |
| [参考项目与数据来源](docs/REPORT.md#参考资料) | 直接依赖、设计参考和原始素材的使用方式 |
| [前端仓库](https://github.com/linsh63/super-employee) | React 工作台与离线演示数据 |
