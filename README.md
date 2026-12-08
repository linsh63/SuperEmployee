<p align="center">
  <img src="docs/images/logo.svg" width="112" alt="SuperEmployee Logo">
</p>

<h1 align="center">SuperEmployee</h1>

<p align="center">
  <strong>接入现有协作软件的 Always-on 知识 Agent</strong>
</p>

<p align="center">
  <img src="docs/images/badge-python.svg" alt="Python 3.14">
  <img src="docs/images/badge-fastapi.svg" alt="FastAPI 后端">
  <img src="docs/images/badge-react.svg" alt="React 19">
  <img src="docs/images/badge-langgraph.svg" alt="LangGraph 编排">
  <img src="docs/images/badge-sqlite.svg" alt="SQLite FTS5">
</p>

<p align="center">
  <a href="#项目介绍">项目介绍</a> ·
  <a href="#产品演示">产品演示</a> ·
  <a href="#核心设计">核心设计</a> ·
  <a href="#评测结果">评测结果</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/REPORT.md">完整报告</a>
</p>

## 项目介绍

**SuperEmployee 面向多项目团队，从现有协作软件接入知识与组织关系。** 使用者在网页端或飞书中提问，系统在授权范围内查证并给出原文引用；后台随协作事件收录新内容、判断项目归属、更新知识索引，让后续问答跟上变化。

目前已接入飞书群聊与飞书会议（通过测试企业机器人接入，能够自动收录群聊记录和会议总结）。企微等渠道属于扩展方向，接入层与知识处理分离，为后续适配保留入口。

![SuperEmployee 协作软件接入：飞书与飞书会议已接入，企业微信、腾讯会议、微信和 QQ 为未来计划，由常驻 Agent 衔接组织、维护知识并提供可信问答](docs/images/software-integration.png)

## 产品演示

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
      <p>依据资料回答问题，用户明确索取时提供原始文件。</p>
    </td>
    <td width="50%" align="center" valign="top">
      <p><strong>飞书会议</strong></p>
      <p><a href="docs/images/demo-feishu-meeting.png"><img src="docs/images/demo-feishu-meeting.png" width="100%" alt="飞书会议：SuperEmployee 作为参会者加入会议，AI 总结已开启"></a></p>
      <p>受邀并完成绑定与授权后参会，会后收录总结。</p>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <p><strong>Chat</strong></p>
      <p><a href="docs/images/demo-chat.png"><img src="docs/images/demo-chat.png" width="100%" alt="Chat：展开实际处理步骤，展示满减券问答与可跳转的原文引用"></a></p>
      <p>问答：展示思考过程，引用可追溯。</p>
    </td>
    <td width="50%" align="center" valign="top">
      <p><strong>Space</strong></p>
      <p><a href="docs/images/demo-space.png"><img src="docs/images/demo-space.png" width="100%" alt="Space：618 项目资料列表，包含活动方案、会议和群聊记录及其来源"></a></p>
      <p>项目数据空间：集中管理文档、会议、群聊记录。</p>
    </td>
  </tr>
</table>

## 核心设计

| 特点 | 具体做法 |
| --- | --- |
| **沿用现有协作方式** | 绑定飞书身份与项目主群，经核验的成员变化同步为项目访问关系，减少重复维护。 |
| **知识随事件持续更新** | 来源绑定后，持续收录消息、文件和会议产物，保留作者、时间与原文，后台完成归属和索引。 |
| **多项目内容分别管理** | 区分相似项目，以及同一群聊、会议中的不同项目内容；归属不清时留待核对，保留回查原文的关系。 |
| **回答有据可查** | 检索前限定权限与项目范围，按需澄清、补搜并核验引用；点击引用可在资料空间（Space）定位原文，再返回对话。 |

**Always-on 由常驻监听与后台任务支撑：协作事件到来时推进知识维护，成员提问时执行查证。** 两条链路共享知识、权限和状态。

![SuperEmployee 架构：多源事件经 Router 分发至问答、知识维护、组织权限及更新回归 Worker，共享知识与执行状态](docs/report-figures/fig-02-overview.png)

| 链路 | 处理过程 |
| --- | --- |
| **写入** | 事件核验 → 原文与任务保存 → 内容归属 → 入库与索引更新 |
| **问答** | 工作分流 → 授权与项目定位 → 检索取证 → 回答与引用核验 |

Harness 负责组织模型运行所需的上下文、工具、约束与状态：范围不明时保留问题并澄清，证据不足时定向补搜，新旧记录不一致时核对适用条件。程序执行授权与结构校验，模型承担语义判断和生成。

Router/Worker 是对现有 API、渠道处理和任务编排的职责抽象。系统采用 FastAPI、LangGraph、SQLite，以及本地 BGE 检索和重排；详细流程见[完整报告](docs/REPORT.md#第二章-整体架构)。

飞书会议收录或自动入会需要相应绑定、授权与配置，当前已验证绑定会议路径。

## 评测结果

我们基于 **[Workspace-Bench-Lite-cn](https://huggingface.co/datasets/Workspace-Bench/Workspace-Bench-Lite/tree/main/task_lite_clean_cn)** 的中文办公资料，以及 **[OfficePrism](https://github.com/Leozyu/OfficePrism)** 的部分业务规则与结构化台账，构造相似项目、混合来源、信息变化和缺证场景，建立自建评测集。评分结合程序检查与独立模型裁判。

![评测结果：43 道混合来源题中，混入其他项目资料的题数由 40 降至 0；30 道相似项目题中，任务通过数由 0 提高至 28](docs/images/evaluation-results.png)

- **串台率：93.0% → 0%（越低越好）。** 统计回答模型读到了其他项目资料的题目比例。在 43 道混合来源题中，整份原文 RAG 有 40 题出现串台，SuperEmployee 为 0 题。
- **相似项目问答通过率：0% → 93.3%（越高越好）。** 在 30 道相似项目题中，基础 RAG 通过 0 题，SuperEmployee 通过 28 题。通过要求事实、项目范围、引用等检查及独立裁判均合格。

两项结果分别来自混合来源开发集和基础业务开发集，RAG 对照配置不同。数据划分、判分口径与局限见[完整评测说明](docs/REPORT.md#第四章-验证与评测)。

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
