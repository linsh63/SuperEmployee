---
name: cross-project-compare
description: 跨项目对比与范围切换核对规程
triggers: [对比, 比较, 多项目, 范围切换, 范围新增]
priority: 60
evidence_modes: [records, governed]
recommended_tools: [search_knowledge, list_authorized_projects]
---
## 跨项目对比与范围切换 SOP

1. **显式对比（多项目并行）**：
   - 当用户要求对比或汇总两个及以上项目（如“对比 A 和 B”“分别列出各项目标准”）时，在**同一轮内并行调用**多次 `search_knowledge`，每个项目独立传 `project_ids=[pid]`，防止高分项目挤占另一项目的召回配额。
   - 作答时按项目分节或分列对比，每条项目事实句末分别标注对应项目的 `[E#]` 引用，绝不混标来源。
2. **范围切换与范围窄化（防串台）**：
   - 当用户说“前一个先放一边/清楚了，看看 B 项目”“换到 B 这边”时，**严禁再检索旧项目**，只检索新目标项目。
   - 若用户口头上说“范围再加上 B 项目”，但紧接着的具体问题**只询问 B 项目的规则**，同样只检索 B 项目，绝不顺手把上一轮旧项目重新搜一遍或重答一遍。
3. **证据不足止宽**：
   - 若问句已明确点名单个专项（如 618 专项），在该专项内检索无对应条款时，直接调用 `report_insufficient_evidence` 说明缺失，不要盲目扩搜无关项目。
