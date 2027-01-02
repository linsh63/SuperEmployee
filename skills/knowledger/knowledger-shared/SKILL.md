---
name: knowledger-shared
description: "Knowledger 认证、身份与路由总控：使用 lark-cli 同款两阶段设备授权（auth login）、whoami 验活与最小权限只读 scope 补授权，连接云端公共知识库而不下载任何本地数据库。"
---

# Knowledger Shared — 认证、权限与路由规范

`knowledger` 是 **100% 纯只读**的无状态云端代理 CLI（不下载任何公共数据库或 SQLite 文件到员工本机），所有检索、双时态口径裁决与项目权限交集均在共享后端实时执行；所有文档修改、草案起草、Diff 审阅与升版均收敛在工作台内部完成。

## 核心安全红线（不可违反）

1. **云端单一事实源**：本机 `~/.config/knowledger/credentials.json`（权限 `0600`）只存最小化只读作用域令牌，严禁缓存或落盘企业公共知识库。
2. **仅限用户态只读身份**：始终以当前员工本人账号的实时项目 ACL 交集运行；离开项目/飞书群后令牌立即失去对应项目访问权（零延迟回收）；对外仅开放 `qa:read` / `brief:read` / `space:read` / `governance:read` 四项只读 scope。
3. **严禁泄露令牌**：任何命令输出、总结或日志中绝不允许打印原始 `knw_` 令牌内容。
4. **结构化 JSON 契约**：所有自动化调用加 `--json`，必须先检查 `ok == true` 再消费 `data` 字段。

## 技能路由表

| 需求类型 | 路由目标 | 典型命令 |
|---|---|---|
| 统一入口（Codex `/knowledger`） | `knowledger` | `knowledger whoami / brief / ask / space` |
| 登录、校验身份、登出、补只读权限 | `knowledger-shared`（本技能） | `knowledger auth login` / `knowledger whoami` |
| 核实具体业务规则、数据、时间口径 | `knowledger-qa` | `knowledger ask "<问题>" --json` |
| 为 PPT / 文档 / 方案 Agent 拉取结构化底稿 | `knowledger-brief` | `knowledger brief "<主题>" --json` |
| 浏览与按权限读取 Space 活文档正文 | `knowledger-space` | `knowledger space list` / `knowledger space read` |

## 两阶段设备登录流程（Split-Flow，严禁阻塞挂起）

当 `knowledger whoami --json` 返回 `not_authenticated` 或 `invalid_token` 时：

### Step 1：非阻塞发起飞书设备授权（`--no-wait`）

```bash
knowledger auth login --server <SERVER_URL> --domain all --no-wait --json
```

向用户展示返回的 `verification_url`（服务端启用飞书登录时直接指向飞书官方 `https://accounts.feishu.cn/oauth/v1/device/verify?...`，零密码、零端口转发）和 `user_code`。用户在手机/电脑浏览器或飞书客户端点开确认即可（默认即为全部 4 项只读权限）。

### Step 2：用户确认后换取作用域令牌

```bash
knowledger auth login --server <SERVER_URL> --device-code <DEVICE_CODE> --json
```

成功后验证身份与实时可见项目：

```bash
knowledger whoami --json
knowledger auth status --verify --json
```

## 缺权限（`missing_scope`）自愈协议

当任意只读接口返回 `error.code == "missing_scope"` 时：
1. 读取 `error.missing_scopes` 与 `error.hint`；
2. 告知用户当前操作需要额外只读权限，引导执行 `hint` 中的 `knowledger auth login --scope <scope> --no-wait --json` 完成增量授权；
3. 授权完成后重放原只读查询。

## 登出与吊销

```bash
knowledger auth logout --json
```
