---
name: knowledger-brief
description: "Knowledger 可信事实简报：面向 PPT、方案、PRD、周报等外部 Agent，零额外模型开销拉取结构化最新事实（verified_facts）、严禁沿用的旧口径（superseded_traps）、未决冲突与负责人。"
---

# Knowledger Brief — 下游 Agent 结构化事实底稿规程

> 前置要求：先确保已通过 `knowledger-shared` 完成认证并具备 `brief:read` 权限。

## 何时使用本技能（优先于 `knowledger ask`）

当你正在帮员工**制作 PPT、撰写方案/PRD、汇总项目周报或编排工作流**时，先调用 `knowledger brief` 一次性拉取结构化事实包，再进入你自己的写作/排版/画图流程：

```bash
knowledger brief "<主题关键词，如：618大促上线排期与预算>" --project <project_id> --json
```

可选参数：`--project <id>`（可重复）、`--team <id>`、`--as-of <ISO-8601>`、`--limit <1-16>`。

## 五段输出消费规则

1. **`verified_facts`（优先采信的结构化事实）**：
   - 所有写入 PPT/文档的日期、金额、规则、阈值优先以此字段为准，并在脚注或备注中标注对应的 `citation`（如 `[E1]`）与 `source_title`。
   - 若某条事实 `dependency_state == "stale_recheck"`，需在交付物中标注“上游依赖刚变更，待复核”。
   - **未编译项目的降级规程**：若 `verified_facts` 为空但 `evidence_catalog` 非空，说明该历史项目尚未执行双时态结构化编译——此时不要直接空白拒答，而应明确说明「当前主题暂无结构化双时态规则台账」，随后按需补调 `knowledger ask` 核实关键数字/时间口径，并基于 `evidence_catalog`（保留 `[E#]` 与文档标题）整理参考提纲。
2. **`superseded_traps`（旧口径黑名单 — 严禁沿用！）**：
   - 列表中每一条都是已被新决议覆盖或超过 TTL 有效期的旧口径（含 `obsolete_value` 与 `replaced_by`）。
   - **硬性规则**：即使你在其他旧文档或群聊中看到了 `obsolete_value`，也绝对禁止写入最终 PPT/文档；必要时在修订说明中注明“已由旧口径更新为新口径”。
3. **`open_conflicts`（未决冲突）**：
   - 存在未审批提案或规则冲突时，不得擅自二选一拍板，必须在交付物中列为“待确认事项”。
4. **`stakeholders`（相关负责人）**：
   - 可用于生成 PPT 中的“职责分工 / 联系人 / 审批链”模块，勿编造未出现的联系人。
5. **`evidence_catalog`（证据索引）**：
   - 若需核对某条来源的完整上下文，可结合 `knowledger-space` 技能读取对应原文。
