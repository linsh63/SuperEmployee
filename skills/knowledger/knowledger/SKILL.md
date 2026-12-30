---
name: knowledger
description: "连接云端企业级可信知识库 Knowledger（100% 纯只读代理，不下载本地库）：支持两阶段设备授权登录、拉取面向 PPT/文档 Agent 的结构化事实简报（含旧口径黑名单 superseded_traps）、带 [E#] 引用的可信问答，以及按实时项目权限检索和读取 Space 活文档。"
---

# Knowledger — 云端可信知识库统一入口（100% 纯只读）

当你被用户以 `/knowledger`、`$knowledger` 调用，或在帮用户做 **PPT、方案、周报、查最新业务口径、读 Space 项目文档** 时，按本规程通过无状态 `knowledger` CLI（或已配置的 Knowledger MCP）从共享云端后端拉取权威数据。

## 硬性边界与安全红线

1. **100% 纯只读对外层**：Knowledger 仅开放 `qa:read` / `brief:read` / `space:read` / `governance:read` 四项只读权限；绝不修改任何 Space 正式文档或写入草案（所有文档修订与 Diff 审阅均留在工作台内部完成）。
2. **云端单一事实源**：本机 `~/.config/knowledger/credentials.json`（`0600`）仅保存作用域令牌，零本地 SQLite / 零业务库落盘；任何输出中严禁回显原始 `knw_` 令牌。
3. **检查 JSON 契约**：所有 CLI 调用必须加 `--json`，先验证 `ok == true` 再使用 `data`。

## 第一步：检查登录态（未登录则走两阶段浏览器确认）

先运行：

```bash
knowledger whoami --json
```

若返回 `not_authenticated` 或 `invalid_token`（可先确认服务端地址，默认 `KNOWLEDGER_SERVER_URL` 或用户提供）：

```bash
# 1. 非阻塞获取飞书官方设备授权链接（零密码、零端口转发）
knowledger auth login --server <SERVER_URL> --domain all --no-wait --json
```

把返回的 `verification_url`（飞书模式下为官方 `https://accounts.feishu.cn/oauth/v1/device/verify?...`）与 `user_code` 发给用户，请用户在手机或电脑飞书里直接点开同意授权；用户确认后再执行：

```bash
# 2. 换取作用域令牌（0600 落盘，不打印明文）
knowledger auth login --server <SERVER_URL> --device-code <DEVICE_CODE> --json
```

（如果是人类自己在终端里执行，直接跑不带 `--no-wait` 的 `knowledger auth login --server <SERVER_URL> --domain all` 即可一步等待飞书确认并自动领证。）

## 第二步：按任务选择能力

| 用户场景 | 推荐命令 | 消费要点 |
|---|---|---|
| 做 PPT / 写方案 / 汇总专题底稿 | `knowledger brief "<主题>" --json` | 优先以 `verified_facts` 为准，**严禁沿用 `superseded_traps` 中的旧口径**，`open_conflicts` 标为待确认；若老项目尚未编译双时态规则（`verified_facts` 为空但 `evidence_catalog` 非空），先明确注明「该主题暂无结构化规则台账」，再基于 `evidence_catalog` 并补调 `knowledger ask` 核实关键口径后给出带 `[E#]` 提纲。 |
| 核实某条具体规则、数字、截止时间或历史口径 | `knowledger ask "<问题>" [--as-of <ISO带时区>] --json` | 保留 `[E#]` 引用；若 `status == "insufficient_evidence"` 严禁脑补；关注 `superseded_warnings`。 |
| 浏览与阅读授权项目的 Space 活文档 | `knowledger space list [--query "<词>"] --json`<br>`knowledger space read <ITEM_ID> --json` | 先看 `governance_status`；若为 `superseded / stale_recheck / expired_ttl / has_conflicts`，必须提示 `governance_warnings` 并结合 `brief/ask` 核对最新口径。 |
| 巡检当前有哪些过时或冲突文档 | `knowledger governance stale --json` | 仅提示清单与风险点，引导用户回到工作台处理修订与升版。 |
| 查看外调审计 / 登出吊销 | `knowledger audit --json` / `knowledger auth logout --json` | 登出后云端令牌即时失效（401）且删除本地凭证。 |

## 缺权限（`missing_scope`）处理

如接口返回 `error.code == "missing_scope"`，按 `error.hint` 发起增补授权（仅限上述 4 个只读 scope），完成后重放原只读查询。
