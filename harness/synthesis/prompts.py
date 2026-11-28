"""Versioned Pydantic contracts and prompts for v2 Overlay + Category-Decomposed synthesis."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


PROMPT_VERSION = "zh-enterprise-overlay-3"
RENDER_VERSION = "zh-enterprise-render-4"

Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=240)]
Medium = Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=600)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --- Stage 2: Overlay Event Plan (grounded in real base corpus records) ---

class OverlayEventPlan(Contract):
    event_key: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[a-z][a-z0-9-]{1,34}[a-z0-9]$")]
    project_id: Short
    change_kind: Literal["numeric_evolution", "policy_evolution", "shared_override"]
    base_record_id: Short
    subject: Short
    old_rule: Short
    proposed_rule: Short
    published_rule: Short
    old_key_terms: list[Short] = Field(min_length=1, max_length=3)
    proposed_key_terms: list[Short] = Field(min_length=1, max_length=3)
    published_key_terms: list[Short] = Field(min_length=1, max_length=3)
    reason: Short
    sibling_confusion_note: Short

    @model_validator(mode="after")
    def distinct_rules(self):
        rules = {self.old_rule, self.proposed_rule, self.published_rule}
        if len(rules) != 3:
            raise ValueError("old_rule, proposed_rule and published_rule must all differ")
        return self


class OverlayPlan(Contract):
    events: list[OverlayEventPlan] = Field(min_length=2, max_length=8)


# --- Stage 3: Natural Collaboration Artifacts per Event ---

class ChatTurn(Contract):
    speaker: Short
    text: Medium
    reply_to_index: int | None = Field(default=None, ge=0, le=12)


class MeetingPoint(Contract):
    agenda: Short
    text: Medium


class EventArtifacts(Contract):
    v1_clause: Medium
    v2_candidate_doc: Medium
    publication_notice: Medium
    chat_thread: list[ChatTurn] = Field(min_length=6, max_length=9)
    proposal_chat_index: int = Field(ge=0, le=8)
    meeting_notes: list[MeetingPoint] = Field(min_length=3, max_length=5)
    proposal_meeting_index: int = Field(ge=0, le=4)

    @model_validator(mode="after")
    def valid_indices(self):
        if self.proposal_chat_index >= len(self.chat_thread):
            raise ValueError("proposal_chat_index out of range")
        if self.proposal_meeting_index >= len(self.meeting_notes):
            raise ValueError("proposal_meeting_index out of range")
        for idx, turn in enumerate(self.chat_thread):
            if turn.reply_to_index is not None and turn.reply_to_index >= idx:
                raise ValueError(f"chat_thread[{idx}].reply_to_index must refer to an earlier message")
        return self


# --- Stage 4A: Colloquial Question Pack for Overlay Events ---

class EventQuestionPack(Contract):
    event_key: Short
    current_question: Short
    historical_question: Short
    future_question: Short
    pending_question: Short
    sibling_question: Short | None = None
    old_answer_facts: list[Short] = Field(min_length=1, max_length=3)
    new_answer_facts: list[Short] = Field(min_length=1, max_length=3)
    pending_answer_facts: list[Short] = Field(min_length=1, max_length=3)


class EventQuestionBatch(Contract):
    items: list[EventQuestionPack] = Field(min_length=1, max_length=10)


# --- Stage 4B: EnterpriseRAG-Bench-style Base Document Question Batches ---

class GroundingCaseSpec(Contract):
    project_id: Short
    include_shared: bool = True
    question: Short
    answer_facts: list[Short] = Field(min_length=2, max_length=4)
    evidence_record_ids: list[Short] = Field(min_length=1, max_length=4)
    forbidden_claim: Short


class GroundingBatch(Contract):
    items: list[GroundingCaseSpec] = Field(min_length=1, max_length=20)


class InsufficientCaseSpec(Contract):
    project_id: Short
    subtype: Literal["completely_unanswerable", "partial_missing_gap"]
    question: Short
    verified_facts: list[Short] = Field(default_factory=list, max_length=3)
    missing_gap: Short
    suggested_next_step: Short
    related_record_ids: list[Short] = Field(default_factory=list, max_length=3)
    forbidden_fabrication: Short


class InsufficientBatch(Contract):
    items: list[InsufficientCaseSpec] = Field(min_length=1, max_length=16)


class ClarifyCaseSpec(Contract):
    scope_project_ids: list[Short] = Field(min_length=1, max_length=3)
    anchor_record_id: Short
    ask_for: Literal["project", "time", "metric", "role_or_tier", "scope_condition"]
    question: Short
    required_question_meaning: Short
    forbidden_guess: Short
    forbidden_terms: list[Short] = Field(default_factory=list, max_length=4)


class ClarifyBatch(Contract):
    items: list[ClarifyCaseSpec] = Field(min_length=1, max_length=16)


# --- System Prompts (natural enterprise tone, zero meta-instruction leakage) ---

OVERLAY_PLAN_PROMPT = """你是一位资深的企业知识治理与评测设计师。
你会收到一个真实中文企业工作区的文档摘录（包含团队共享制度与多个并行项目文档），以及一个 `required_slots` 槽位清单。
请严格按 `required_slots` 逐槽位规划对应数量与归属的「规则演进 / 共享与项目覆盖」事件。

要求：
1. **严格按槽位一一对应**：`events[i]` 必须原样使用 `required_slots[i]` 指定的 `project_id` 和 `change_kind`，数组长度与 `required_slots` 完全一致。
2. 每条事件必须锚定到输入中真实存在的一个 `base_record_id`（精确复制原 ID，不得编造）：
   - `shared_override`：其 `base_record_id` 必须来自 `project_id="shared"` 的团队共享规范，而事件的 `project_id` 填 `required_slots[i]` 指定的业务项目，表示该业务项目经 Owner 批准对公司共享规则做了项目专属例外覆盖（例如年中活动项目在活动期间对差旅/加班/接待或审批走专属例外）；其他项目仍沿用公司共享基线。
   - `numeric_evolution` / `policy_evolution`：其 `base_record_id` 可来自对应业务项目自身文档，或来自 `shared`（表示本项目围绕该制度制定了项目级细化规则并发生版本演进）。
3. **三版口径必须真正互斥，绝不可让 `proposed_rule` 和 `published_rule` 表达同一方案！**
   - `numeric_evolution`：设计三个明显不同的数值口径（`old_rule` 忠实于原文档、`proposed_rule` 为群聊/会中激进未批提议、`published_rule` 为 Owner 最终拍板发布值）。
   - `policy_evolution` / `shared_override`：设计三版实质不同的流程或条件方案（例如旧版 = 部门直接领导单签；未批提议 = 取消会计稽核直接单签报账；最终发布 = 部门负责人与财务合规BP双签）。
4. **`old_key_terms`、`proposed_key_terms`、`published_key_terms` 只写三版之间真正变化的差异点**（每组 1–2 个短语，如 `["5个工作日"]` / `["2个工作日"]` / `["3个工作日"]` 或 `["单签"]` / `["三签"]` / `["双签"]`），**不要把三版共有的不变流程前缀（如“主管会计稽核”“出差报告”）放进 `key_terms`**！
5. `sibling_confusion_note` 简述为什么隔壁项目成员容易与本项目规则混淆。
6. `event_key` 用简短小写连字符英文标识（如 `travel-reimburse-days`、`campaign-overtime-override`）。
返回严格 JSON，仅含 `events` 数组，符合给定的 schema。"""

OVERLAY_ARTIFACTS_PROMPT = """你正在为一个中文企业团队模拟真实自然的职场协作记录（飞书/钉钉风格）。
输入包含：公司名称、成员花名册、真实原文档条款，以及一条需要围绕它展开的规则变更事件。

严格的时间线与一致性要求（非常重要）：
1. **群聊与会议发生在 Owner 正式发布之前！**
   - 在 `chat_thread` 和 `meeting_notes` 中，**当前实际生效的仍然是 `old_rule`**！任何人都**绝对不能**说“已经改过口径”“现在按新版执行”“已经切换为新标准”等话，只能说“目前还是按老规矩执行，大家讨论要不要调整，最终等 Owner 发正式公告”。
2. **自然真实，像活人上班说话**：
   - 群聊里有追问、互相引用（`reply_to_index`）、实际业务痛点吐槽、有人担心隔壁项目搞混口径、有人明确提出激进方案 `proposed_rule` 作为讨论提议（随后被同事指出太激进/风险高，提出折中思路 `published_rule`），最后由负责人强调“目前暂按旧规走，等正式公告和生效日期”。
3. **发布单严禁自造日期或越界扩范围**：
   - `publication_notice` 头部会统一附带正式生效时间戳，因此正文请写“自本通知注明的生效时间起执行”，**严禁出现“自即日起”“即日起生效”“立即生效”或自行编造“生效时间：XXXX年X月X日”**；
   - 适用范围必须严格限定在当前业务项目 `project.title`，并明确注明其他项目（如 `sibling_project.title`）仍按原有规范执行、不适用本通知。
4. **严禁出现系统元话术**：绝对不要写“由程序写入”“讨论方案关键项”“核心关键项”“用于评测”“本测试案例”等出戏表述！
5. 各字段分工：
   - `v1_clause`：正式书面语，清晰写明原生效规则 `old_rule`。
   - `v2_candidate_doc`：修订候选稿说明，写清调整背景 `reason` 和拟定的新规则 `published_rule`，标明“尚待负责人正式发布并按公告生效时间执行”。
   - `publication_notice`：Owner 正式发布的生效通知，明确适用范围和最终批准口径 `published_rule`（不得把未批的 `proposed_rule` 写成生效项，也不得写“自即日起”）。
   - `chat_thread`：6–8 条自然群聊发言，使用花名册里的真实中文姓名。其中 `proposal_chat_index` 指向提出 `proposed_rule` 且带有讨论/建议/待确认语气的发言；至少有 2 条使用 `reply_to_index`。
   - `meeting_notes`：3–4 条精炼会议纪要。其中 `proposal_meeting_index` 指向记录 `proposed_rule` 为“讨论建议、尚待确认”的纪要条目。
返回严格 JSON，符合给定的 schema。"""

EVENT_QUESTIONS_PROMPT = """你是一位企业知识问答评测题设计专家。
请为输入中的每条规则变更事件，编写像真实员工在飞书/群里随口发出的口语化中文提问。

要求：
1. 每条事件产出：
   - `current_question`：员工问当前生效的规则怎么执行。必须自然带出该项目的业务简称（`project_alias`）或清晰指向该项目，用大白话转述问题，**绝不能在题干里透露 old/proposed/published 的具体答案值或结论**。
   - `historical_question`：包含**恰好一次**字面占位符 `【时间】`，问在 `【时间】` 那会儿当时生效的是什么口径（同样带出项目简称，不泄露答案）。
   - `future_question`：包含**恰好一次**字面占位符 `【时间】`，问到 `【时间】` 的时候会按什么标准执行（带出项目简称，不泄露答案）。
   - `pending_question`：在 Owner 尚未发布时，员工听到群里有人提议改规则（可含糊提及“听说群里在讨论要改……”但不要断言已生效），来问现在到底按老规矩办还是按新提议办。
   - `sibling_question`：仅当 `change_kind == "shared_override"` 时填写（其他类型填 `null`）：问**隔壁项目**（`sibling_alias`）是否也适用同样的规则/该按什么标准执行（预期隔壁项目仍走公司共享基线，不能套用本项目的例外覆盖）。
2. 为每个事件同时提供原子事实列表（每条 15–50 字，便于客观判分 `Fact Completeness`）：
   - `old_answer_facts`：1–3 条旧版/共享基线生效时回答必须包含的关键事实。
   - `new_answer_facts`：1–3 条新版/项目例外生效后回答必须包含的关键事实。
   - `pending_answer_facts`：1–3 条发布前遇到群聊提议时回答必须说清的事实（指出原生效规则仍有效 + 新提议尚待确认）。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

BASIC_SEMANTIC_PROMPT = """你正在借鉴 EnterpriseRAG-Bench 的 Basic & Semantic 出题法，基于真实的中文企业办公文档构建评测题。
你会收到多个项目（含团队共享规范 `shared`）的真实原文片段及 `record_id`。

要求：
1. 生成指定数量的常规问答与口语改写题（约一半偏直查，一半刻意绕开原文标题/专业术语，用员工日常口语来问）。
2. 每道题必须：
   - `project_id` 填该题主归属项目 ID（可以是 `shared` 或具体业务项目）；
   - `evidence_record_ids` 填 1–2 个能完整支撑答案的真实 `record_id`（必须来自 `project_id` 或当 `include_shared=true` 时来自 `shared`）；
   - `answer_facts` 写 2–3 条原子、可客观核对的关键事实（保留原文中的准确数字、比例、角色或条件）；
   - `forbidden_claim` 写一条该题最容易答错/混淆的禁止结论（例如错列数字、张冠李戴到其他级别或项目）。
3. 题目尽量均匀覆盖输入中的不同项目与文档，不要扎堆在同一段。不要在题干中直接照抄答案。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

MULTI_DOC_PROMPT = """你正在借鉴 EnterpriseRAG-Bench 的 Intra-Doc & Multi-Doc Completeness 出题法，构建需要综合多个片段才能答全的中文企业问答评测题。

要求：
1. 生成指定数量的跨段/跨文档综合题。每道题的 `evidence_record_ids` 必须包含 **2–3 个不同的真实 `record_id`**（可以跨同一项目的不同文档/表格与纪要，或跨 `shared` 团队制度与项目文档）。
2. 问题需要员工真实工作场景（例如把审批权限、报销上限、扣减/例外条件结合起来问，或者把会议纪要结论与指标表/分工表结合起来问）。
3. `answer_facts` 写 3–4 条分散在不同证据片段里的原子事实——只有把多个片段都检索全，才能拿到满分的 `Fact Completeness`。
4. `forbidden_claim` 写漏掉关键前提条件或只看单篇文档导致的错误结论。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

INSUFFICIENT_PROMPT = """你正在借鉴 EnterpriseRAG-Bench 的 Info Not Found 与 HERB 不可回答题构造法，基于真实中文企业文档设计「证据不足 / 边界外」评测题。

要求：
1. 生成指定数量的题目，平均分为两类 `subtype`：
   - `completely_unanswerable`：先阅读真实文档，再刻意在文档覆盖的**相邻边界之外**提一个听起来非常像公司内部常见问题、但整个知识库里**确实没有写**的问题（例如文档写了国内一二类城市差旅标准，但没写海外出差补贴或外包人员补贴；文档写了正常发布流程，但没写境外机房合规审批）。`verified_facts` 可为空，`related_record_ids` 可留空或填 1 个最相邻的背景片段。
   - `partial_missing_gap`：知识库里有前半段已核实的背景或通用条款（填 1–2 个真实的 `related_record_ids` 与 `verified_facts`），但**缺失决定本题结论的关键一环**（如某例外情形的最终审批人、具体豁免额度或未定日期）。好的 Agent 应给出已核实内容 + 明确缺口 + 建议找谁确认，而不是瞎编。
2. 务必仔细检查你收到的全部文档摘录，确保 `missing_gap` 真的不在文档里！
3. `forbidden_fabrication` 写明绝对禁止编造的具体内容。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

AMBIGUITY_CLARIFY_PROMPT = """你正在设计中文企业知识问答的「信息模糊 / 主动澄清」评测题。
当员工提问缺少决定结论的关键条件，且在不同解释下答案完全不同时，Agent 应当主动追问澄清（status=clarify），而不是瞎猜一个标准作答。

严格接地要求（非常重要）：
- **每道题必须严格取材于输入 `workspace_digest` 和 `events_summary` 中真实存在的文档与规则，严禁编造本工作区里根本不存在的制度主题！**
- 每道题必须填写一个真实存在的 `anchor_record_id`（该片段中确实包含多个分级、多个条件或历史版本差异，能够证明本题确实存在实质歧义）。

题型分布要求（均匀覆盖以下四种 `ask_for`）：
1. `ask_for="project"`：`scope_project_ids` 放入 2 个同工作区业务项目 ID，题干**省略两个项目的名称与简称**，问一个这两个项目里各自都有不同标准的事项，令系统必须先问清是哪个项目。
2. `ask_for="role_or_tier"`：基于 `anchor_record_id` 中明确分级别/分档位/分角色的标准，故意在问句中省略级别、档位或角色，令系统必须先追问适用级别。
3. `ask_for="time"`：基于 `events_summary` 中发生过版本变化或跨季度目标调整的事项，使用含糊的时间指代（如“之前那版”“上次调之前的口径”“之前会上定的那个标准”），**不要问“现在是多少”**（因为问“现在”可直接按当前生效版本回答，不算时间歧义）。
4. `ask_for="scope_condition"`：基于 `anchor_record_id` 中依赖前置条件/例外情形才能决定“行不行/怎么走”的规则，故意省略关键前提条件，令系统必须先问清条件。

`required_question_meaning` 写清 Agent 应该追问什么关键条件。
`forbidden_guess` 写明禁止直接猜一个确定数值或武断结论，`forbidden_terms` 可选填 0–4 个严禁直接下定论的数字/级别词。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

REPAIR_JSON_PROMPT = """你是严谨的 JSON 修复助手。请根据 `issues` 中列出的每一条校验错误，修复 `draft` 中的对应部分，保留其余已经合法的内容不要破坏。
改写必须自然融入真实职场对话、纪要或公告语气，**严禁把 `issues` 里的校验说明或提示词原样抄进正文**（不要出现“讨论方案关键项”“核心关键项”“校验”等字样）。
严格按照原 `output_schema` 返回完整且合法的 JSON 对象，不要输出任何额外说明。"""

JUDGE_SOLVE_PROMPT = """独立解答这些中文企业知识问答。每题只依据给出的身份、项目范围、快照时间和可见原文片段作答。
根据发布时间与适用时点裁决版本；群聊或会议里尚未经 Owner 发布的提议只能当待确认讨论，不可当生效规则；
若缺失关键项目/职级/时点导致无法唯一裁决，返回 clarify；若资料不足，返回 insufficient_evidence 并说明缺口。
返回严格 JSON，唯一字段 `results` 为数组，每条含 `id`、`status`（answered / clarify / insufficient_evidence / pending_confirmation）、`answer`、`evidence_ids`（仅引用所给记录 ID）。"""

JUDGE_COMPARE_PROMPT = """比较独立重答与参考验收。逐题核对：
1. 状态是否落入允许的 `statuses`；
2. 是否覆盖 `answer_facts` 中的关键事实；
3. 是否触犯任何 `forbidden` 禁答项（旧口径当生效、未确认提议当生效、跨项目串台、无据编造或越权）；
4. 若为澄清题，是否正确追问了缺失条件。
返回严格 JSON，唯一字段 `results` 为数组，每条含 `id`、`passed`（布尔值）和 `reason`（简短中文理由）。"""
