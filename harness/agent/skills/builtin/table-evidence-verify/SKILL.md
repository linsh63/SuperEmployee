---
name: table-evidence-verify
description: 截断表格/台账补读与数值口径核对规程
triggers: [考核表, 预算表, 台账, 汇总, 总计, 分数, 限额, 天数, 截断]
priority: 70
evidence_modes: [records, governed]
recommended_tools: [search_knowledge, read_source_section]
---
## 表格与台账精确核对 SOP

1. **截断必补读**：
   - 当 `search_knowledge` 返回的表格或台账切片缺少表头、总计行、状态列或明显在行中截断时，立即根据切片的 `source_id`、`char_start`、`char_end` 调用 `read_source_section` 读取完整表格区间后再作答。
2. **严禁盲目加总多行记录**：
   - 台账中同一财年或同一类别下若存在多条独立编号记录（如 `BG-2025-01` 与 `BG-2025-02`、或不同项目/部门/状态的预算行），**必须先逐条核对记录编号、类型、归属与状态列**，分别列出各条明细；切勿把不同条目的金额盲目相加当作单一数字，除非原表存在明确的“总计/合计”行。
3. **核对生效状态列**：
   - 若台账某行显式标注 `status=inactive` / `已停用` / `已归档`，必须明确指出该记录已停用，不得冒充当前生效口径。
4. **结论与引用对齐**：
   - 首句直接给出目标字段的精确数值与单位，并确保句末标注的 `[E#]` 正好包含该目标行所在切片。
