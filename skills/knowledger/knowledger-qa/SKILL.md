---
name: knowledger-qa
description: "Knowledger 可信知识问答：通过 knowledger ask 获取带 [E#] 证据引用、双时态最新口径裁决与过时预警的企业级答复，依据不足时严格拒答。"
---

# Knowledger QA — 可信问答规程

> 前置要求：先确保已通过 `knowledger-shared` 完成认证并具备 `qa:read` 权限。

## 标准调用

```bash
knowledger ask "<你的业务问题>" --json
```

可选参数：
- `--project <project_id>`（可重复）：显式限定目标项目；
- `--team <team_id>`：限定所属团队；
- `--as-of <ISO-8601带时区>`：查询历史时点快照（如 `2026-01-05T18:00:00+08:00`）；
- `--mode governed|records`：默认 `governed`（启用双时态口径治理与冲突拦截）。

## 输出处理铁律

1. **必须检查 `ok == true`**：若 `error.code == "missing_scope"`，按 `knowledger-shared` 流程引导补授权 `qa:read`。
2. **保留 `[E#]` 证据引用**：向用户转述或写入下游文档时，保留来源标题与 `[E#]` 证据编号，不得篡改数字、日期或责任人。
3. **尊重拒答与待确认状态**：
   - `data.status == "insufficient_evidence"`：明确告知用户授权范围内缺失依据，**严禁脑补或编造结论**；
   - `data.status == "pending_confirmation"`：同时呈现现行口径与待审变更提案，提示需项目 Owner 拍板确认。
4. **关注 `superseded_warnings`**：若返回中出现过时预警，务必提醒用户勿再沿用已失效的旧文档口径。
