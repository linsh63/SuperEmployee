---
name: live-doc-governance
description: 过时活文档巡检与修订草案起草规程
triggers: [过时文档, 活文档, 修订草案, Diff, 文档治理, 同步文档]
priority: 65
evidence_modes: [records, governed]
recommended_tools: [list_stale_docs, lookup_entity_memory, propose_doc_revision]
---
## 活文档治理与修订草案 SOP

1. **先盘点再定位**：
   - 收到文档保鲜、过时检查或同步修订需求时，先调用 `list_stale_docs` 获取当前团队或项目下存在 `superseded` / `stale_recheck` / 未决冲突的 Space 文档队列及 `item_id`。
2. **核对上游变更依据**：
   - 如需解释某文档为何过时，结合 `lookup_entity_memory(include_hops=2)` 查明触发过时的上游最新口径与因果依赖链。
3. **受控暂存态起草（仅 Owner）**：
   - 仅当用户明确要求生成修订草案且当前会话具备 `propose_doc_revision` 权限时，调用 `propose_doc_revision(item_id, reason)` 生成暂存态 Unified Diff 草案。
   - 必须在回复中明确说明：草案处于**暂存待审状态**，不会直接覆盖正式文档，须经人工审阅确认后才会升版生效。
