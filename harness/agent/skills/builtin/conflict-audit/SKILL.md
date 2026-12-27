---
name: conflict-audit
description: 实时权威口径、审核状态、双时态覆盖与历史时点核查规程
triggers: [变更, 冲突, 覆盖, 待审, 驳回, 正式生效, 历史时点, 截至, 影响范围]
priority: 80
evidence_modes: [records, governed]
recommended_tools: [search_knowledge, lookup_entity_memory, ask_clarification, report_pending_confirmation]
---
## 实时权威口径与双时态冲突核查 SOP

1. **双路查证**：
   - 涉及规则变更、版本覆盖、条款联动影响或历史口径对比时，在同一轮并行调用 `search_knowledge` 与 `lookup_entity_memory(include_hops=2)`。
2. **权威优先级与审核状态判别**：
   - **最高权威**：带 `rule_publication` 且 `rule_effective_status="effective_at_requested_time"` 的正式发布结论，以及 `change_evidence.kind="owner_decision"` 且 `owner_verified=true` 的已核验决策。
   - **未来生效**：若 `rule_effective_status="scheduled_for_requested_time"`，须明确告知该版本尚未到生效时间，不得当作当下已生效规则。
   - **已失效旧口径**：`governance.status` 为 `superseded` / `expired_ttl` 或 `event_state="superseded"` 的片段严禁当作现行规则引用；优先采信 `replacement_refs` / `resolved_by_ref` 指向的最新替代证据。
   - **下游复核提醒**：若 `governance.status="stale_recheck"` 或存在 `stale_clauses`，须明确提示该条款受上游规则变更影响需人工复核。
   - **群聊与审核状态**：`team_reviews` 中 `status="pending"` 或 `source_review_state="unclassified_chat"` 属于**尚未正式生效的提议/讨论**，不得冒充现行正式规则；`status="rejected"` 已被团队否决，**绝不可采信**。
3. **历史时点与 governed 冲突门禁**：
   - 用户指定具体历史日期（如“截至 2025年3月1日”）时，向 `search_knowledge` / `lookup_entity_memory` 传入 ISO 8601 格式的 `as_of` 参数；若时间表述含糊无法定位具体日期，调用 `ask_clarification(reason="time_unresolved", ...)`。
   - 在 `governed` 模式下，若检索到阻塞性未决规则变更（`change_evidence.kind="suspected_rule_change"` 且无 `event_state="superseded"`）与现行口径直接冲突，调用 `report_pending_confirmation` 给出双方依据，不擅自拍板。
