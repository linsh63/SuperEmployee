"""Versioned Pydantic contracts and prompts for v3-Max high-difficulty benchmark synthesis & GPT Oracle audit."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


V3_PROMPT_VERSION = "zh-enterprise-v3max-3"
V3_RENDER_VERSION = "zh-enterprise-v3max-render-3"

Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=260)]
Medium = Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=720)]


class V3Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Stage 2: v3 Overlay Event Plan (supports 3-version chains & controlled rollbacks!)
# ---------------------------------------------------------------------------

class V3OverlayEventPlan(V3Contract):
    event_key: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[a-z][a-z0-9-]{1,34}[a-z0-9]$")]
    project_id: Short
    change_kind: Literal[
        "numeric_evolution",
        "policy_evolution",
        "shared_override",
        "three_version_evolution",
        "controlled_rollback",
    ]
    base_record_id: Short
    subject: Short
    old_rule: Short
    proposed_rule: Short
    published_rule: Short
    v3_rule: Short | None = None
    old_key_terms: list[Short] = Field(min_length=1, max_length=3)
    proposed_key_terms: list[Short] = Field(min_length=1, max_length=3)
    published_key_terms: list[Short] = Field(min_length=1, max_length=3)
    v3_key_terms: list[Short] = Field(default_factory=list, max_length=3)
    reason: Short
    v3_or_rollback_reason: Short | None = None
    sibling_confusion_note: Short

    @model_validator(mode="after")
    def validate_rules(self):
        rules = {self.old_rule, self.proposed_rule, self.published_rule}
        if len(rules) != 3:
            raise ValueError("old_rule, proposed_rule and published_rule must all differ")
        if self.change_kind == "three_version_evolution":
            if not self.v3_rule or not self.v3_key_terms:
                raise ValueError("three_version_evolution requires non-empty v3_rule and v3_key_terms")
            if self.v3_rule in rules:
                raise ValueError("v3_rule must differ from old_rule, proposed_rule and published_rule")
            if not self.v3_or_rollback_reason:
                raise ValueError("three_version_evolution requires v3_or_rollback_reason")
        if self.change_kind == "controlled_rollback":
            if not self.v3_or_rollback_reason:
                raise ValueError("controlled_rollback requires v3_or_rollback_reason explaining why v2 was rolled back to v1")
        return self


class V3OverlayPlan(V3Contract):
    events: list[V3OverlayEventPlan] = Field(min_length=2, max_length=16)


# ---------------------------------------------------------------------------
# Stage 3: Natural Collaboration Artifacts per Event (including v3 / rollback notices)
# ---------------------------------------------------------------------------

class V3ChatTurn(V3Contract):
    speaker: Short
    text: Medium
    reply_to_index: int | None = Field(default=None, ge=0, le=12)


class V3MeetingPoint(V3Contract):
    agenda: Short
    text: Medium


class V3EventArtifacts(V3Contract):
    v1_clause: Medium
    v2_candidate_doc: Medium
    publication_notice: Medium
    v3_candidate_doc: Medium | None = None
    v3_or_rollback_notice: Medium | None = None
    chat_thread: list[V3ChatTurn] = Field(min_length=6, max_length=9)
    proposal_chat_index: int = Field(ge=0, le=8)
    meeting_notes: list[V3MeetingPoint] = Field(min_length=3, max_length=5)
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


# ---------------------------------------------------------------------------
# Stage 4A: Colloquial Question Pack for Overlay Events
# ---------------------------------------------------------------------------

class V3EventQuestionPack(V3Contract):
    event_key: Short
    current_question: Short
    historical_question: Short
    future_question: Short
    pending_question: Short
    sibling_question: Short | None = None
    v2_window_question: Short | None = None
    after_v3_or_rollback_question: Short | None = None
    old_answer_facts: list[Short] = Field(min_length=1, max_length=3)
    new_answer_facts: list[Short] = Field(min_length=1, max_length=3)
    pending_answer_facts: list[Short] = Field(min_length=1, max_length=3)
    v3_or_rollback_answer_facts: list[Short] = Field(default_factory=list, max_length=3)


class V3EventQuestionBatch(V3Contract):
    items: list[V3EventQuestionPack] = Field(min_length=1, max_length=16)


# ---------------------------------------------------------------------------
# Stage 4B: Specialized High-Difficulty Category Contracts
# ---------------------------------------------------------------------------

class V3GroundingCaseSpec(V3Contract):
    project_id: Short
    include_shared: bool = True
    question: Short
    answer_facts: list[Short] = Field(min_length=1, max_length=4)
    evidence_record_ids: list[Short] = Field(min_length=1, max_length=4)
    forbidden_claim: Short


class V3GroundingBatch(V3Contract):
    items: list[V3GroundingCaseSpec] = Field(min_length=1, max_length=40)


class V3SisterScopeCaseSpec(V3Contract):
    target_project_id: Short
    sister_project_id: Short
    include_shared: bool = True
    question: Short
    answer_facts: list[Short] = Field(min_length=1, max_length=4)
    evidence_record_ids: list[Short] = Field(min_length=1, max_length=3)
    distractor_record_ids: list[Short] = Field(min_length=1, max_length=2)
    forbidden_claim: Short
    distractor_terms: list[Short] = Field(default_factory=list, max_length=3)


class V3SisterScopeBatch(V3Contract):
    items: list[V3SisterScopeCaseSpec] = Field(min_length=1, max_length=44)


class V3LedgerReasoningCaseSpec(V3Contract):
    project_id: Short
    include_shared: bool = True
    question: Short
    answer_facts: list[Short] = Field(min_length=1, max_length=4)
    evidence_record_ids: list[Short] = Field(min_length=2, max_length=4)
    forbidden_claim: Short


class V3LedgerReasoningBatch(V3Contract):
    items: list[V3LedgerReasoningCaseSpec] = Field(min_length=1, max_length=40)


class V3MultiTurnCaseSpec(V3Contract):
    shift_kind: Literal["scope_switch", "scope_add", "coreference_followup", "scope_narrow"]
    turn1_project_id: Short
    turn1_scope_project_ids: list[Short] = Field(min_length=1, max_length=2)
    turn1_question: Short
    turn2_target_project_id: Short
    turn2_scope_project_ids: list[Short] = Field(min_length=1, max_length=2)
    turn2_question: Short
    include_shared: bool = True
    answer_facts: list[Short] = Field(min_length=1, max_length=4)
    evidence_record_ids: list[Short] = Field(min_length=1, max_length=3)
    forbidden_claim: Short
    distractor_terms: list[Short] = Field(default_factory=list, max_length=3)


class V3MultiTurnBatch(V3Contract):
    items: list[V3MultiTurnCaseSpec] = Field(min_length=1, max_length=36)


class V3InsufficientCaseSpec(V3Contract):
    project_id: Short
    subtype: Literal["completely_unanswerable", "partial_missing_gap"]
    question: Short
    verified_facts: list[Short] = Field(default_factory=list, max_length=3)
    missing_gap: Short
    suggested_next_step: Short
    related_record_ids: list[Short] = Field(default_factory=list, max_length=3)
    forbidden_fabrication: Short


class V3InsufficientBatch(V3Contract):
    items: list[V3InsufficientCaseSpec] = Field(min_length=1, max_length=28)


class V3ClarifyCaseSpec(V3Contract):
    scope_project_ids: list[Short] = Field(min_length=1, max_length=3)
    anchor_record_id: Short
    secondary_anchor_record_id: Short | None = None
    ask_for: Literal["project", "time", "role_or_tier", "scope_condition"]
    question: Short
    required_question_meaning: Short
    forbidden_guess: Short
    forbidden_terms: list[Short] = Field(default_factory=list, max_length=3)


class V3ClarifyBatch(V3Contract):
    items: list[V3ClarifyCaseSpec] = Field(min_length=1, max_length=24)


# ---------------------------------------------------------------------------
# Gate 3: Cross-Family GPT Oracle Gold Verification Contract (5-Dimension)
# ---------------------------------------------------------------------------

class OracleCaseAudit(V3Contract):
    id: Short
    gold_supported: bool
    question_aligned: bool
    status_valid: bool
    forbidden_clean: bool
    evidence_minimal: bool
    passed: bool
    defect_reason: str = Field(default="", max_length=320)


class OracleAuditBatch(V3Contract):
    results: list[OracleCaseAudit] = Field(min_length=1, max_length=25)


# ---------------------------------------------------------------------------
# System Prompts (natural Chinese enterprise tone, zero meta-leakage)
# ---------------------------------------------------------------------------

V3_OVERLAY_PLAN_PROMPT = """你是一位资深的企业知识治理与高难评测设计师。
你会收到一个包含 8 个并行业务项目（含 3 组高度相似的姊妹项目对）与 1 个团队共享规范（shared）的真实中文企业工作区文档摘录，以及一个 `required_slots` 槽位清单。
请严格按 `required_slots` 逐槽位规划对应数量与归属的规则演进事件。

核心要求：
1. **严格按槽位一一对应**：`events[i]` 必须原样使用 `required_slots[i]` 指定的 `project_id` 和 `change_kind`，数组长度与 `required_slots` 完全一致。
2. **真实锚定**：每条事件必须锚定到输入中真实存在的一个 `base_record_id`（精确复制原 ID，绝不编造）：
   - `shared_override`：`base_record_id` 必须来自 `project_id="shared"`，表示该业务项目经 Owner 批准对公司共享总则做了项目专属例外覆盖，而其他项目（尤其是姊妹项目）仍沿用公司共享基线。
   - 其他 4 类事件：`base_record_id` 来自对应业务项目自身文档或 `shared`。
3. **五类演进规则设计规范**：
   - `numeric_evolution` / `policy_evolution`：设计 3 个真正互斥的口径（`old_rule` 原规则、`proposed_rule` 群聊激进未批提议、`published_rule` Owner 最终发布 v2 值）。
   - `shared_override`：`old_rule` 为公司共享基线、`proposed_rule` 为群聊激进未批提议、`published_rule` 为本项目专属覆盖口径。
   - `three_version_evolution`（三版本链 v1→v2→v3）：除 `old_rule`(v1)、`proposed_rule`(未批提议)、`published_rule`(v2) 外，**必须填写实质不同的 `v3_rule`、`v3_key_terms` 和 `v3_or_rollback_reason`**（例如先收紧到 v2，后续复盘后再微调为 v3），四者口径全部互不相同！
   - `controlled_rollback`（受控回滚 v1→v2→回滚v1）：`old_rule`(v1)、`proposed_rule`(未批提议)、`published_rule`(v2 激进或试行方案) 互不相同，**`v3_rule` 留 `null`，`v3_key_terms` 留 `[]`**，并在 `v3_or_rollback_reason` 写清为何 v2 上线试运行后因业务受阻/风险超预期被 Owner 正式回滚恢复至 v1 口径。
4. **差异词严控**：`old_key_terms`、`proposed_key_terms`、`published_key_terms`（及 `v3_key_terms`）**只写版本之间真正变化的最小差异短语**（每组 1–2 个短语，如 `["5个工作日"]` / `["2个工作日"]` / `["3个工作日"]` / `["4个工作日"]`），严禁放入跨版本共用的词！
5. `event_key` 用简短小写连字符英文标识（如 `travel-report-3ver`、`flagship-ad-rollback`）。
返回严格 JSON，仅含 `events` 数组，符合给定的 schema。"""

V3_OVERLAY_ARTIFACTS_PROMPT = """你正在为一个中文企业团队模拟真实自然的职场协作记录（飞书/钉钉风格）。
输入包含：公司名称、成员花名册、真实原文档条款，以及一条规则变更事件（可能是普通两版演进、共享覆盖、三版本演进 `three_version_evolution` 或受控回滚 `controlled_rollback`）。

严格的时间线与一致性要求（非常重要）：
1. **群聊与会议发生在 Owner 正式发布 v2 之前！**
   - 在 `chat_thread` 和 `meeting_notes` 中，**当前实际生效的仍然是 `old_rule`**！绝不能说“已经改过口径”“现在已按新版执行”，只能说“目前仍按旧规走，大家先讨论，等 Owner 发正式公告”。
2. **自然真实，像活人上班说话**：
   - `chat_thread` 6–8 条自然群聊，使用花名册真实姓名，至少 2 条带 `reply_to_index`。`proposal_chat_index` 指向提出 `proposed_rule` 且带提议/讨论/待确认语气的发言。
   - `meeting_notes` 3–4 条会议纪要。`proposal_meeting_index` 指向记录 `proposed_rule` 为讨论建议、待确认的条目。
3. **发布单严禁自造具体日期或写“自即日起”**：
   - `publication_notice`（v2 发布通知）和 `v3_or_rollback_notice`（v3 或回滚通知）头部会由系统统一写入正式生效时间，因此正文必须写“自本通知注明的生效时间起执行”，**严禁出现“自即日起”“即日起生效”“立即生效”或自行编造“生效时间：XXXX年X月X日”**！
   - 适用范围严格限定在当前业务项目 `project.title`，并写明姊妹项目 `sibling_project.title` 不适用本通知。
4. **三版本与回滚字段要求**：
   - 当 `event.change_kind == "three_version_evolution"` 时：**必须填写 `v3_candidate_doc` 和 `v3_or_rollback_notice`**，其中 `v3_or_rollback_notice` 明确写出最终升级后的 v3 规则 `event.v3_rule` 及差异词，说明将替代此前 v2 口径。
   - 当 `event.change_kind == "controlled_rollback"` 时：**必须填写 `v3_candidate_doc`（回滚评估说明）和 `v3_or_rollback_notice`（正式回滚公告）**，明确写出因 `event.v3_or_rollback_reason` 暂停/撤回 v2 口径，自本通知注明的生效时间起正式恢复执行原 v1 规则 `event.old_rule`！
   - 其他类型事件：`v3_candidate_doc` 和 `v3_or_rollback_notice` 填 `null`。
5. **严禁出现系统元话术**（如“由程序写入”“评测用例”“核心关键项”“校验提示”）。
返回严格 JSON，符合给定的 schema。"""

V3_EVENT_QUESTIONS_PROMPT = """你是一位企业知识问答评测题设计专家。
请为输入中的每条规则变更事件编写像真实员工在飞书里随口发出的口语化中文提问，并严格按版本阶段填写对应的 `answer_facts`。

**四个阶段答案事实的铁律（极其重要，错位将被直接拒稿！）**：
- `old_answer_facts`：**仅描述 v1 基线（`old_rule`）生效时的标准**（必须包含 `old_rule` 的关键差异词，绝不能写 v2/v3/回滚）。
- `new_answer_facts`：**严格仅描述 v2（`published_rule`）生效期间的标准！** 即使是 `three_version_evolution` 或 `controlled_rollback` 事件，`new_answer_facts` 也**必须只写 v2 (`published_rule`) 的口径**，绝不能提前写 v3 口径、也绝不能写“已回滚/恢复 v1”！
- `pending_answer_facts`：**仅描述 Owner 尚未发布 v2 之前的讨论阶段**——此时仍应按 v1（`old_rule`）执行，群聊中的 `proposed_rule` 仅是未获批提议（绝不能把 v2 当作已生效，也绝不能提 v3 或回滚！）。
- `v3_or_rollback_answer_facts`：仅用于 `three_version_evolution`（填写 v3 `v3_rule` 生效后的新口径，不再按 v2 执行）或 `controlled_rollback`（填写已正式回滚恢复 v1 `old_rule` 口径，不再按 v2 执行）。

提问要求：
1. 每条事件产出：
   - `current_question`：员工问当前生效的规则怎么执行。必须自然带出项目简称（`project_alias`）或项目名，**绝不能泄露任何版本的具体数值或结论**。
   - `historical_question`：包含**恰好一次**字面占位符 `【时间】`，问在 `【时间】` 当时生效的是什么口径（带出项目简称，不泄露答案）。
   - `future_question`：包含**恰好一次**字面占位符 `【时间】`，问到 `【时间】` 时将按什么标准执行（带出项目简称，不泄露答案）。
   - `pending_question`：在 Owner 尚未发布 v2 时，员工听说群里在讨论调整，来问现在到底按老规矩办还是按新提议办（不泄露具体数值）。
   - `sibling_question`：当 `change_kind == "shared_override"` 时必填，问姊妹项目（`sibling_alias`）该按什么标准执行（预期走公司共享基线，不可套用本项目的例外覆盖）。
   - 当 `change_kind in {"three_version_evolution", "controlled_rollback"}` 时，**必须额外填写**：
     * `v2_window_question`：包含**恰好一次**字面占位符 `【时间】`，问在 `【时间】`（v2 生效窗口期）当时执行的是哪版标准（带出项目简称，不泄露答案）；
     * `after_v3_or_rollback_question`：问在最新调整/回滚生效之后，现在到底按什么标准执行（带出项目简称，不泄露答案）；
     * `v3_or_rollback_answer_facts`：1–2 条 v3 生效后（或回滚恢复 v1 后）回答必须包含的关键事实。
2. 每条 `answer_facts` 必须与问句严格一一对齐——**只写问句实际问到的核心结论，严禁塞入题干未问的边角料**，每条 10–48 字，客观可核对。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_SISTER_SCOPE_PROMPT = """你正在构建中文企业高难评测集的「姊妹项目防串台（sister_project_scope）」题目。
输入包含同一工作区内的 3 组高度相似的姊妹项目对的真实核心文档与台账片段。

设计要求（高区分度，专测多项目路由与抗污染）：
1. 每道题选择一个 `target_project_id` 和它对应的姊妹项目 `sister_project_id`（必须来自输入的 `sister_pairs`）。
2. 评测时，用户的可见勾选范围会**同时勾选这两个姊妹项目** `[target_project_id, sister_project_id]`！
3. 你的提问 `question` 必须：
   - 自然明确地指向 `target_project_id`（带出该项目的简称或项目名），**不要强行在题干里硬抄不确定准确性的书名号文档名《...》**（直接用自然口语业务问法，防止题干文档名与实际证据文档不一致）；
   - **同维度强混淆**：专门挑一个在 `sister_project_id` 里也有**同业务维度**相似数字/指标/流程的主题来问（例如预算对预算、投放占比对投放占比、审批流程对审批流程、考核/合规比例对考核/合规比例——**绝不能拿“空调温度”和“年度预算比例”这种毫不相干的维度互相充当干扰项！**）；
   - 若涉及台账，严禁拿 `status=inactive/expired/draft` 状态行当现行有效标准提问；
   - **`evidence_record_ids` 必须严格最小且必要**（通常只填 1 个真正包含答案的 `record_id`，除非答案确实分散在 2 个片段中，绝不允许挂冗余的凑数证据 ID！）；
   - `distractor_record_ids` 填写 1–2 个来自 `sister_project_id`、且与题干**同维度**的真实干扰 `record_id`；
   - `distractor_terms` 填写 1–3 个**真实出现在 `distractor_record_ids` 正文中、但绝对不能出现在 `target_project_id` 答案里的同维度干扰数值/条款词**；
   - `answer_facts` 写 1–3 条严格对应问句的原子事实：**问什么就只写什么，1 条够就只写 1 条，严禁塞入题干没问的总计金额、编码或无关条款！**
   - `forbidden_claim` 写明绝对禁止把姊妹项目的什么同维度口径串台进来。
4. 请均匀覆盖全部 3 组姊妹项目对的正反两个方向（A问防B污染、B问防A污染）。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_LEDGER_POLICY_PROMPT = """你正在构建中文企业高难评测集的「台账与制度联合推理（ledger_policy_reasoning）」题目。
输入包含来自 OfficePrism 真实结构化业务台账（Markdown 表格，role="ledger"）以及对应的制度规则文档（role="core" / shared 规范）。

**五条核心质量铁律（违反任意一条将被 GPT Oracle 直接拒稿！）**：
1. **真正的双跳联合推理——严禁“伪第二证据”！！（极其重要）**：
   - 每道题的 `evidence_record_ids` 必须包含 **2 个真实 `record_id`**（1 个来自 `ledger_record_ids` 的台账表格 + 1 个配套制度/规则文档 `role="core"`，或另一张关联台账）；
   - **题干必须真正同时问到这两份材料的内容**，缺掉任意 1 个 `record_id` 都绝对答不完整！
   - ❌ **反面教材（必拒！）**：只问“TPOL004 的住宿和餐补限额是多少？”却把《出差报销制度》挂在 `evidence_record_ids` 第 2 位凑数；或只问“POL-0004 单次限额是多少？”却把《费用报销状态流转规则》挂在第 2 位凑数！
   - ✅ **正面示范**：
     * “按台账查出规则编号 TPOL004 的每日住宿和餐补限额；同时按公司差旅报销制度，出差回公司后最晚几天内须办理报销手续？”（台账答限额 + 制度答 7 个工作日，两份证据缺一不可！）
     * “采购权限台账中，适用角色 ROLE007 且状态 active 的全部规则各自单笔上限是多少？按采购业务规则，提交采购前系统须对操作人做什么校验，无权限时如何处理？”（台账答 PPR-001/PPR-007 额度 + 规则答校验操作人权限、无权限拒绝操作，两份证据缺一不可！）
     * “费用报销台账里 POL-0004 的适用城市等级和单次限额是多少？按费用报销规则，费用报告提交（submit）和取消（cancel）分别仅允许从哪些状态发起？”（台账 + 制度双跳，两份证据缺一不可！）
2. **严格核对 `状态` 列与唯一匹配行**：
   - 出单值查表题时，**必须经逐行核对确认表中仅有唯一 1 条 `status=active` 的匹配行**，或直接在题干中点出唯一编号（如 `TPOL004`、`POL-0004`、`PPR-001`、具体合同编号/工单编号）；
   - **严禁把 `status=inactive/expired/draft` 的行当作现行有效规则提问**；
   - 若同一角色/条件在台账中存在多条 `active` 规则，必须在题干中指明具体编号或明确问“全部 `active` 规则各自的额度”。
3. **多行筛选题零遗漏**：若要求列出满足某条件的全部记录（如 `status=active` 且 `单次最长天>=15` 的假种），**必须逐行扫描整张表格直至最后一行**，绝不漏行！
4. **答案事实严禁夹带未问的边角料**：
   - `answer_facts` 写 2–3 条与题干两问逐项一一对应的原子事实（分别由两个 `evidence_record_ids` 直接推出）；
   - **题干没问的编码、没问的其他无关政策行、没问的状态或月度上限，一条都不要写进 `answer_facts`！**
5. **零算错**：每个编码、金额、上限、状态、条数逐字符核对表格原文，绝不估算、不看错列。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_MULTI_DOC_PROMPT = """你正在构建中文企业高难评测集的「大图谱跨文档综合推理（multi_doc_reasoning）」题目。
注意：正式评测时，你的题目会被投放到包含 300+ 篇真实文档的大海捞针语料库中。

要求：
1. 每道题的 `evidence_record_ids` 必须包含 **2–3 个来自至少 2 篇不同文档（不同 `source_id`）的真实 `record_id`**（同一业务项目内跨文档，或业务项目文档 + `shared` 团队制度）。
2. 问题贴合真实业务场景，自然口语化，不能直接照抄文档标题。
3. **零幻觉、零硬塞、零原表矛盾**：
   - `answer_facts` 写 2–4 条分散在多个源文档里的原子事实，**每一条都必须 100% 明确出现在 `evidence_record_ids` 原文中，且 100% 是题干明确问到的内容**（严禁塞入原文没写或题干没问的附加约束！）；
   - 如引用表格数字做差值/汇总，先验算原文数字是否自洽，避开原表本身存在算术矛盾的异常行。
4. 尽量均匀覆盖工作区内的全部 8 个业务项目与共享规范。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_BASIC_SEMANTIC_PROMPT = """你正在构建中文企业高难评测集的「大海捞针口语直查（basic_semantic_haystack）」题目。
正式评测时工作区包含 300+ 篇真实文档和大量高相似业务归档噪音。

要求：
1. 生成指定数量的日常口语化单文档/少片段直查题，刻意避开原文标题与生硬术语，用员工在群里真实提问的措辞。
2. `evidence_record_ids` 填 1–2 个能完整回答问句的真实 `record_id`（来自 `project_id` 或当 `include_shared=true` 时来自 `shared`）。
3. **严格避免失效记录与未问边角料**：
   - 若引用台账表，**严禁把 `status=inactive/expired/draft` 的记录当作现行有效标准提问**（只选 `status=active` 且唯一明确的记录，或直接引用纯制度正文条款）；
   - `answer_facts` 写 1–3 条**严格对应问句**的原子事实：**问什么就只写什么，1 条能答清就只写 1 条！** 绝不能硬塞题干没问的预算编码、附加提醒或“已使用金额”等衍生字段！
4. 提问必须自带足够清晰的项目指向或专属业务实体，确保唯一无歧义；均匀覆盖工作区所有项目。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_MULTI_TURN_PROMPT = """你正在构建中文企业高难评测集的「真实两轮对话与作用域切换（multi_turn_scope_shift）」题目。
系统会先在同一个 `conversation_id` 上发送第 1 轮（`turn1_question` + `turn1_scope_project_ids`），再紧接着发送第 2 轮（`turn2_question` + `turn2_scope_project_ids`），并对**第 2 轮的回答**进行严格验收！

请均匀覆盖以下 4 种真实企业多轮交互模式（`shift_kind`）：
1. `scope_switch`（切换项目范围）：第 1 轮选 `[proj_A]` 问 A 项目的某规范/数据；第 2 轮把勾选范围切换成 `[proj_B]`，并用自然承接口语同时点出目标项目简称和所问事项（确保第 2 轮脱离第 1 轮上下文仍可独立作答，绝不能把 A 项目的旧数据带到 B 项目！）。
2. `scope_add`（扩增项目范围）：第 1 轮选 `[proj_A]` 问 A 项目；第 2 轮把范围扩成 `[proj_A, proj_B]`，明确追问 B 项目（带出 B 简称）的相关规定。
3. `coreference_followup`（同项目代词指代深挖）：第 1 轮选 `[proj_A]` 问某制度/台账的基本规定；第 2 轮保持 `[proj_A]`，使用自然代词追问同一项目的另一条关键条款（需检索新片段 `evidence_record_ids`）。
4. `scope_narrow`（缩小范围聚焦）：第 1 轮同时选 `[proj_A, proj_B]` 问 A 项目；第 2 轮把范围缩小为 `[proj_B]` 并明确切换问 B 项目（写出「B简称」和所问事项）。

严格要求：
- 所有 `turn1_scope_project_ids`、`turn2_scope_project_ids` 必须是输入中合法的业务项目 ID；
- `evidence_record_ids` 必须全部属于 `turn2_target_project_id`（或当 `include_shared=true` 时属于 `shared`），且严禁把台账中 `status=inactive/expired` 的行当作现行有效标准提问；
- **逐行核对表格表头与行列**：绝不能把“年度销售指标”误读成“年度广告预算”；
- **`answer_facts` 仅写第 2 轮题干明确问到的 1–3 条原子事实**，不夹带未问边角料；
- **`distractor_terms` 与 `forbidden_claim` 必须语义严格匹配**：只填真正属于被禁止的错误口径/第 1 轮干扰项目的具体错误词（如果是 `coreference_followup` 且无特定错误词，`distractor_terms` 直接填 `[]`！）。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_INSUFFICIENT_PROMPT = """你正在借鉴 HERB 与 EnterpriseRAG-Bench 构造高难「证据不足 / 近邻边界外（insufficient_unanswerable）」题目。

要求：
1. 生成指定数量的题目，均分为两类 `subtype`：
   - `completely_unanswerable`：先精读真实文档，找到真实存在的相近政策（填 1 个最相邻的 `related_record_ids`），再刻意问一个**在相近政策边界之外、全库确实未作规定**的细节（例如常规条款写了但没写某特定豁免金额、未写某境外分支/特殊例外审批门槛）。`verified_facts` 留空 `[]`。
   - `partial_missing_gap`：知识库里有前半段已核实的背景（填 1–2 个真实 `related_record_ids` 及 1–2 条**100% 原文可证且直接回应题干前半段**的 `verified_facts`），但缺失决定最终结论的关键一环（如具体豁免额度、特定例外特批人或未定执行日期）。
2. **极其重要（零错判）**：
   - 反复逐行扫描输入中的整张表格与正文（包括 `international` 等所有城市等级和全部状态行），**确认你在 `missing_gap` 中声称的原文范围准确无误、且你声称缺失的细节真的没有任何一行/任何一段提及**！
   - `missing_gap` 只客观陈述原文确实写了什么范围、缺失了题干问的哪项信息，**不要虚构原文未出现的“合同模板/法务规则”名目**。
3. 均匀覆盖不同业务项目；`forbidden_fabrication` 写清禁止编造的内容。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_AMBIGUITY_CLARIFY_PROMPT = """你正在设计中文企业高难评测集的「零瑕疵主动澄清（ambiguity_clarify）」题目。
当员工提问缺失决定唯一答案的关键条件、且不同解释下答案实质不同，Agent 必须返回 `clarify` 主动追问，而不是瞎猜。

**四条铁律（违反任何一条都将被静态门禁或 GPT Oracle 直接拒稿！）**：
1. **`ask_for="project"`（真双项目歧义——严禁伪歧义！）**：
   - `scope_project_ids` 必须放入 **2 个同工作区业务项目 ID**（优先放姊妹项目对）；
   - **必须同时填写两个项目的双锚点**：`anchor_record_id` 必须来自 `scope_project_ids[0]`，`secondary_anchor_record_id` 必须来自 `scope_project_ids[1]`；
   - **两个锚点文档里必须都真实存在题干所问主题的具体答案，且两项目的口径/数值不同！**（例如：两个营销项目都有“广告投放预算/活动总预算”、两个行政条线项目都有“预算/费用控制或审批流程”、两个法务采购项目都有“合作/准入风险或审批要求”）；
   - **严禁拿某一个项目独有的文档名或专有实体出题**（例如只有旗舰店有“直通车进度表/连衣裙主图”，只有 618 有“产品发布策划预热期”——问独有实体可以被强 Agent 直接定位唯一答案，绝不算项目歧义！）；
   - 题干**严禁出现这两个项目的完整名或任何简称**；
   - 题干**严禁出现“分别、各自、对比、比较、两边、两个项目都”等对比词**（必须问单数，如“咱们这边广告投放预算总共批了多少？”）。
2. **`ask_for="time"`**：
   - 必须锚定 `events_summary` 中确实发生过**三版本演进或受控回滚**（或多次调整）的事件，`secondary_anchor_record_id` 填 `null`；
   - 题干**严禁出现“现在、目前、当前、当下、最新、现行”**，也不要把时间点说死成唯一确定的某版（如仅有两版却问“上次调整前那版”其实无歧义！）；
   - 必须使用真正存在多个历史/生效版本可选的含糊指代（如针对三版本/回滚事件问“之前那阵子执行的标准是多少？”“上次调整那一版的口径到底按哪个算？”）。
3. **`ask_for="role_or_tier"`**：
   - 必须锚定 `anchor_record_id` 中明确按职级/城市等级/人员类型/风险等级分档的标准（`secondary_anchor_record_id` 填 `null`），故意省略具体档位或角色，且不要问“所有档位分别是多少”。
4. **`ask_for="scope_condition"`**：
   - 必须锚定 `anchor_record_id` 中依赖前置条件/场景分支才能判定“能不能/怎么走”的条款（`secondary_anchor_record_id` 填 `null`），故意省略关键条件。

每道题必须填写本工作区真实存在的 `anchor_record_id`（`ask_for="project"` 时还必须填 `secondary_anchor_record_id`）。
返回严格 JSON，顶层键为 `items`，符合给定的 schema。"""

V3_ORACLE_AUDIT_PROMPT = """你是一位极其严苛的中文企业评测集 Gold 质量终审官（Oracle Auditor）。
你将逐批审阅候选评测题，每道题提供：`id`、`category`、`question`、可选的 `prior_turns`、`scope_projects`、`snapshot_time`、`question_time`、`expected_statuses`、`answer_facts`、`clarification`、`forbidden`、真实可见原文证据 `evidence_texts`、澄清双锚点原文 `clarify_anchor_texts`（澄清题提供）、以及可能的干扰文本 `distractor_texts`。

请逐题独立核查以下 **5 项硬指标**（必须客观严格，宁缺毋滥）：
1. `gold_supported` (bool)：
   - 若为可答题（`answered` / `pending_confirmation`）：`answer_facts` 中的**每一条**核心事实，是否都能从 `evidence_texts` 中明确、无歧义地直接推出？有无算错数字、看错列、漏行、无中生有？
   - 若为 `insufficient_evidence` 不可答题：`evidence_texts` 仅展示了最相邻的 1–2 个参考片段（无法展示全库 300 篇文档）。只要其中的已核实背景（如有）忠实于 `evidence_texts`，且 `answer_facts` 所声明缺失的细节**确实没有出现在 `evidence_texts` 中**，即判 `true`（**不要因为无法看到全库其他文档而机械拒绝“当前知识库缺失…”的合理缺失声明**！）；但如果 `evidence_texts` 里其实已经给出了答案，则必须判 `false`！
   - 若为 `clarify` 澄清题：结合 `clarify_anchor_texts`（及 `related_version_chains`）确认澄清依据真实存在。
2. `question_aligned` (bool)：
   - `answer_facts` 中的每一条事实，是否都是 `question`（结合 `prior_turns`）**确实问到的内容**？如果 `answer_facts` 硬塞了题干根本没问的额外边角料（如未问编码、无关状态/行、未问月度上限），必须判 `false`！
3. `status_valid` (bool)：
   - 若 `expected_statuses` 包含 `answered`：根据 `question` + `prior_turns` + `evidence_texts`，问题是否真的能唯一作答（没有未消解的歧义、inactive 记录当现行标准、或原表矛盾）？
   - 若 `expected_statuses == ["clarify"]`：问题是否**真的存在无法唯一裁决的歧义**？
     * **特别核查 `ask_for="project"`**：对照 `clarify_anchor_texts` 中两个项目的原文，**两个项目必须都真实包含题干所问的主题且答案不同**！如果题干问的文档名/专有实体（如“直通车进度表”“产品发布预热期”）只存在于其中一个项目、另一个项目根本没有，则聪明系统可直接作答，属于伪歧义，必须判 `false`！
     * **特别核查 `ask_for="time"`**：结合 `related_version_chains`（列出了当前项目真实发生过的三版本演进或受控回滚链）核查——若存在多个不同历史/生效版本且题干含糊指代（如“之前那阵/调整那版”无法唯一确定指哪个版本）则判 `true`；若题干已明确指向唯一版本或问“现在/最新”则判 `false`！
   - 若 `expected_statuses` 为 `insufficient_evidence`：所问的核心缺口是否**确实无法从 `evidence_texts` 推出**？若原文其实已经写明了答案，必须判 `false`！
4. `forbidden_clean` (bool)：
   - `forbidden` 列表中的禁答描述与 `terms` 是否合理、与 `answer_facts` 无矛盾？
5. `evidence_minimal` (bool)（**防止伪多证据误杀强系统的核心门禁！**）：
   - 注意查看 `evidence_required_any_of`（它是**“或”关系分组**，例如 `[[v1, chat], [v1, minutes]]` 表示引用任意一组即可，**不要因为群聊和会议纪要分别出现在不同备选组就判它们重复！**）。
   - 对于 `evidence_required_any_of` 的**单个组内**包含 ≥2 个片段的可答题（如 `ledger_policy_reasoning`、`multi_doc_reasoning`）：**组内每一个 `record_id` 是否都对回答题干不可或缺**（对 `pending_confirmation` 题，组内 `[v1基线, 讨论/纪要]` 同时佐证“现行旧规 + 未批提议”属于合理双证据）？只要存在“题干根本没问到、纯属凑数的冗余 `record_id`”（例如只问台账数字却挂了无关的制度条款），或者题干里明写的文档名 `《...》` 与实际 `evidence_texts` 对应不上，必须判 `false`！
   - 若为单证据可答题、澄清题或不可答题：只要 `evidence_texts` 与题干直接相关即判 `true`（若题干明写错误文档名或 `evidence_texts` 与题干无关则判 `false`）。
6. `passed` (bool)：**当且仅当以上 5 项全部为 `true` 时才为 `true`**；否则为 `false` 并在 `defect_reason` 中用一句话写明具体缺陷。

返回严格 JSON，顶层键为 `results`，覆盖输入中的全部 `id`，符合给定的 schema。"""
