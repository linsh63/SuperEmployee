---
name: knowledger-space
description: "Knowledger Space 活文档按权限检索与读取：浏览授权项目内的文档/会议纪要/群记录并检查实时 governance_status 与过时口径警告。"
---

# Knowledger Space — 活文档目录与正文读取规程

> 前置要求：先确保已通过 `knowledger-shared` 完成认证并具备 `space:read` 权限。

## 1. 列出授权 Space 文件（带实时新鲜度标签）

```bash
knowledger space list --project <project_id> --query "<关键词>" --json
```

支持按 `--team`、`--project`、`--query`、`--kind (document|meeting|group_chat)`、`--limit` 过滤。

重点检查每个文件的 `governance_status` 字段：
- `fresh`：当前无已知过时或冲突条款，可直接作为参考底稿；
- `superseded`：文档中含已被后续决议覆盖的旧口径，**严禁直接全文照搬**；
- `stale_recheck`：上游依赖口径刚变更，相关条款待核对；
- `expired_ttl`：文档包含已过有效期的临时规则；
- `has_conflicts`：文档存在未决规则冲突。

## 2. 按权限分段读取正文（带 `governance_warnings`）

```bash
knowledger space read <item_id> --offset 0 --max-chars 12000 --json
```

当 `truncated == true` 时，可递增 `--offset` 继续分段读取。

## 防引用过期文档规则

1. 若 `governance_status != "fresh"` 或 `governance_warnings` 非空：
   - 必须向用户显式提示警告内容（包括被覆盖的旧口径和替代来源）；
   - 立即调用 `knowledger brief` 或 `knowledger ask` 核实最新生效口径，再将内容写入下游 PPT 或方案文档；
   - 如需修订该过时文档，请提示用户回到团队工作台发起修订草案与 Diff 审阅（Knowledger 外部通道保持 100% 纯只读）。
2. 若返回 `404 not_found`：说明该文档不存在或超出当前令牌/账号的实时项目权限，严禁猜测或绕过。
