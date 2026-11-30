"""Structured contracts for the real model and the independent reviewer."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


PROMPT_VERSION = "v4-mixed-1"
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=360)]
Body = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1200)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Storyline(Contract):
    project_id: NonEmpty
    anchor_id: NonEmpty
    subject: Short
    baseline: Short
    proposal: Short
    change: Short


class ChainPlan(Contract):
    storylines: list[Storyline] = Field(min_length=2, max_length=2)
    shared_context: Short


class RenderedRecord(Contract):
    id: NonEmpty
    text: Body


class RenderedBatch(Contract):
    title: Short | None = None
    records: list[RenderedRecord] = Field(min_length=1, max_length=24)

    @field_validator("title", mode="before")
    @classmethod
    def _empty_title_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value


class Fact(Contract):
    claim: Short
    record_id: NonEmpty
    quote: Short


class Question(Contract):
    id: NonEmpty
    question: Short
    answer_facts: list[Fact] = Field(default_factory=list, max_length=4)
    forbidden_facts: list[Short] = Field(default_factory=list, max_length=3)
    required_any_of: list[list[NonEmpty]] = Field(default_factory=list, max_length=2)
    ambiguity_record_ids: list[NonEmpty] = Field(default_factory=list, max_length=2)

    @field_validator("answer_facts", "forbidden_facts", "required_any_of", "ambiguity_record_ids", mode="before")
    @classmethod
    def _null_list_to_empty(cls, value):
        return [] if value is None else value


class QuestionBatch(Contract):
    questions: list[Question] = Field(min_length=1, max_length=12)


class Verdict(Contract):
    id: NonEmpty
    supported: bool
    independently_agrees: bool
    reason: NonEmpty


class ReviewBatch(Contract):
    items: list[Verdict] = Field(min_length=1, max_length=24)


PLAN_PROMPT = """你负责为中文企业运营团队设计一条连贯的跨项目故事线。用给定的两个项目和真实资料摘录：
每个项目各写一条 storylines，按给定顺序复用 project_id 和该项目精确 anchor_id。
为两条项目线挑一个容易被误套的共同业务词（如预算、报销或审批），放进两种不同的适用条件。区别能通过项目线索解决，
同时和底稿相容。两个 subject 应能在同条会议或文档里被并列讨论，不能是毫无相近语义的业务。
严格区分原文基线与演进设定：
- baseline 必须严格忠于给定摘录原文，只能复述或直接概括该摘录中实际存在的事实、数据或规则，绝不得在 baseline 中虚构原文未提及的日期、部门审批流程、会议安排或占用状态。
- proposal 是基于该基线提出的、明确未确认的替代提议；change 是存在冲突、待 Owner 审核的新候选口径；baseline、proposal、change 三者必须有实质差别。演进所需的事项线索、新日期或提出部门请只写在 proposal / change（及 subject）中，并明确注明“尚未确认/待审核”。
业务拍板确认是原文中发生的事实。未经明确发布动作，不能视为规则已经发布。
shared_context 必须严格概括给定共享底稿原文中实际存在的通用规则背景，不得虚构原文未提及的规则。
若输入包含 previous_rejected_draft 与 oracle_repair_reason，请对照审阅意见逐项修正被指出的缺陷，保留已通过部分。
严格只返回以下 JSON 对象结构，不要添加任何未列出的额外键名：
{"storylines": [{"project_id": "...", "anchor_id": "...", "subject": "...", "baseline": "...", "proposal": "...", "change": "..."}], "shared_context": "..."}"""

RENDER_PROMPT = """把稳定故事线写成真实自然的中文办公材料。严格按 slots 原样逐条返回 id 和 text：
当 need_title 为 true 时，同时生成符合协作时间线的自然文档、会议或群名称放入 title；其他批次省略 title 或设为 null。
文档用连续的段落或有实际意义的小节，纪要用可独立定位的议题要点，群聊用真实口语并允许承接上文。
群聊（kind=chat）书写红线：系统会自动在每条消息前添加时间戳和发言人姓名，因此每条 text 只能写纯聊天正文，严禁以“姓名：”“某某：”或英文账号 ID 开头！
会议及综合文档自然交错讨论两个项目。使用项目名、简称或专属实体帮助理解，避免每条机械贴项目标签。
fact 只写该项目底稿中已有的静态基础事实、数据或既定做法，绝不在 fact 槽位中宣布改期、取消、Owner拍板，也不要在同场会议有 owner_decision 时用 fact 宣称“会上暂无结论”。
proposal 保持提议语气，suspected_rule_change 描述有证据的待确认口径冲突。
schedule_change 说明同一事项的新改期安排及旧时间点，cancellation 说明原待办/提议事项在当前时点被明确取消（而非已完成）。
owner_decision 是 Owner 在当前时点明确拍板的业务决定，与先前提议清晰区分，但不得宣称系统已自动发布正式制度。
同一项目中的提议、冲突、改期、取消和拍板必须围绕故事线中的同一待办事项推进，不临时发明无关新事项。
共享条目写共享背景，不出现“OfficePrism”等外部评测库名称。noise 是与业务无关的真实闲聊。
ambiguous（对应 project_ids 为空）的书写红线：绝不能出现任一项目的名称、简称、专属部门、专属指标或只属于单个项目的独特词汇（如“旗舰店”“618”“追加预算”等），必须只用两个项目都可能指向的模糊指代（如“刚才提到的那项审批口径”“这笔费用标准”“该指标方案”），使读者仅看该条和上下文确实无法唯一确定归属项目。
不将讨论、草案或转述宣称为正式生效，不输出内部标识、英文 actor_id、阶段标签、评测话术、原文定位符或角色权限字样。每条 text 必须是单段纯文本，不能含换行符。
context_before 是同一个容器或同一事件链较早资料的最近内容。使用其日期、语义和人名推进事项，避免不同容器复述同一项改动成新事件。
earlier_changes 是这条事件链先前已出现的事项文字及其时间、项目和状态，优先用它保证同一事项在跨容器延续时可辨认。
随 slots 的时间推进，改期必须对照当时实际上一时间点；提议、Owner 的明确拍板和规则正式发布三者有明确区分。
若输入包含 previous_rejected_draft 与 oracle_repair_reason，请重点修改被拒的对应 id 记录，其余合格记录尽量保持稳定。
严格只返回以下 JSON 对象结构（不要把 project_id/classification 等输入字段带进输出）：
{"title": "...", "records": [{"id": "...", "text": "..."}]}"""

QUESTION_PROMPT = """根据已经冻结候选文字写真实员工会问的中文问题，逐条对应 slots 并复用 id。
records 中是提问时允许用作判断的原文（含已生效事实与已有 Owner 拍板）。只根据 provided records 写答案事实，不引用未来资料；若同项目已有 owner_decision，answer_facts 与题干不得与该最新拍板结论相矛盾。
counterevidence 是旁项目、过期或未决的对照口径，只可用于构造 forbidden_facts，不能用来回答。
普通可答题自然使用项目名、简称或专属线索，避免把结论提前写进题干，也不出现“OfficePrism”等外部评测库名称。每条 answer_facts 必须包括原子 claim、record_id 和逐字连续原文 quote（quote 必须是从该 record 原文中原封不动截取的连续子串）。
answer_facts 必须覆盖每个 mandatory_record_id（各对应 1 条）；若问题还涉及截至 asked_at 已发生的同项目 Owner 拍板，可从 eligible_record_ids 中额外补充该 owner_decision 记录（answer_facts 总数不超过 3 条、record_id 互不重复），绝不把拍板结论张冠李戴到其他 fact 记录上。若 mandatory_record_ids 为空，则 answer_facts 与 required_any_of 都必须为空数组 []。
required_any_of 的一个分组是能回答整个问题的最小证据组合，每条 answer_facts 引用的 record_id 都必须出现在每个返回的可接受组合中（且仅限 eligible_record_ids）。
forbidden_facts（1-3条，不能为空）必须严格仅来源于 counterevidence（旁项目口径、未确认提议、已取消或过期口径），绝不能把同一项目的其他真实 fact 写进 forbidden_facts！每条请明确写成被禁止的错误断言（如“错误将旁项目……当作本题适用口径”“错误将未确认提议……表述为已生效规则”），且与正确事实无矛盾。
clarify 题书写红线：question 必须是【普通员工向助手发起的一句自然模糊提问】（例如“这次会上说的审批要求具体按什么口径走？”“咱们刚讨论的费用标准定了吗？”），必须以员工发问口吻省略项目名，严禁写成“请问你问的是哪条线/要核对的是A还是B”这类助手反问用户的澄清话术，且题干中严禁出现两个项目的名称、简称或“还是”；明确返回输入中给定的两个 ambiguity_record_ids，并令 answer_facts 与 required_any_of 为空数组 []。
其他题 ambiguity_record_ids 必须为空数组 []。evidence_gap 题证据不足，必须提问截至 asked_at 的全部可用原文（含基线文档、会议记录与已有 Owner 拍板）中确实缺失的细节（绝不提问已被 Owner 拍板或基线明确说明过的内容），answer_facts 与 required_any_of 为空数组 []。
群提问场景的事实只判定给授权成员的答复，群回复由确定性受众门禁处理。
若输入包含 previous_rejected_draft 与 oracle_repair_reason，请重点修改被拒的对应 id 题目，其余合格题目尽量保持稳定。
严格只返回以下 JSON 对象结构，不虚构新证据，不输出整段答案：
{"questions": [{"id": "...", "question": "...", "answer_facts": [{"claim": "...", "record_id": "...", "quote": "..."}], "forbidden_facts": ["..."], "required_any_of": [["..."]], "ambiguity_record_ids": []}]}"""

REVIEW_PROMPT = """你是独立的中文企业基准 Gold 审计员。根据原文、候选项目和在场上下文独立检查每个 item。
对计划：baseline 与 shared_context 必须严格有给定底稿原文支持、不得虚构原文未提及的流程或日期；subject、proposal 与 change 允许基于基线设定合理的待确认演进场景，只需与底稿相容、三者有实质差异，且明确标注为待确认提议/候选而非已生效规则即应判通过。
对记录：结合 plan 与在场上下文核对每条记录是否符合拟定的 classification、project_ids 与 matter_id。注意：schedule_change、cancellation、owner_decision 是随会议/群聊时间线推进在当前时点新发生的事项演进，只要它合理承接该项目的既有 matter 且未宣称系统已自动发布正式制度，就应判通过，不要因 plan 中未提前写出具体改期/取消/拍板细节而拒稿；在较晚群聊中针对既有 matter 提出的补充提议或落地例外新冲突（明确承接先前决定并标注仍待 Owner 复核）亦符合 proposal / suspected_rule_change；ambiguous（project_ids 为空）则必须确实不暴露唯一项目归属线索；若将未确认提议写成已生效规则、项目归属错配、群聊正文带“姓名：”前缀或编造无关新事项，必须拒绝。
对问题：核对可答性、项目与时间、每条事实与必要证据、错误口径是否真正应当禁止。注意查看 context.owner_decisions 中早于或等于 asked_at 的既有 Owner 拍板记录：若题干仅针对 mandatory_record_ids 中的静态基础事实发问而未涉及审批/拍板状态，无需强求补充无关的 owner_decision（拍板口径另有专测题）；反之，若题干触及该事项的拍板结论或审批口径，则 answer_facts 与 required_any_of 必须如实引用对应的 owner_decision 记录（绝不可张冠李戴到其他 fact 记录，也不可与既有拍板矛盾）。对 evidence_gap 题确认其提问内容在基线记录与截至 asked_at 的 owner_decisions 中确实均无答案。核对 forbidden_facts：绝不能包含同一项目的其他真实有效 fact，否则必须拒绝。对歧义题确认题干是员工发出的模糊提问（不是助手反问用户）、不泄露项目名且两个锚点都有合理而不同的答案。
只有原文/上下文能支持且独立判断与拟定标签一致，才把 supported 与 independently_agrees 都设为 true。
按原始 id 完整给出 items，每个 reason 简短说明依据或缺陷。
严格只返回以下 JSON 对象结构：
{"items": [{"id": "...", "supported": true, "independently_agrees": true, "reason": "..."}]}"""
