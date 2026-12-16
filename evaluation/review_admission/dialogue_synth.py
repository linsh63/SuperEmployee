"""Synthesize grounded multi-turn Feishu workplace dialogues from OfficePrism seeds.

Generates a 60-dialogue (24 Dev + 36 Holdout) multi-turn benchmark grounded in
real enterprise rules and scenarios across 7 OfficePrism domains, using DeepSeek
with strict programmatic realism, cross-window anaphora, and semantic quality gates.
"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
from getpass import getpass
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter
from pydantic import BaseModel, ConfigDict, Field

from harness.backend import create_app  # noqa: F401
from harness.qa.providers import ChatModel
from evaluation.public_benchmarks.common import RunStore, atomic_json, digest, file_hash, freeze
from .baseline_check import endpoint_url
from .runtime import BudgetModel, parallel_values

SYNTH_VERSION = "officeprism-dialogues-v2"
DEFAULT_SEED = 20261217
DOMAINS = ("admin", "finance", "hr", "it", "law", "purchase", "work")
DOMAIN_CN = {
    "admin": "行政与办公资产",
    "finance": "财务与预算报销",
    "hr": "人事与考勤组织",
    "it": "IT系统与权限运维",
    "law": "法务与合同合规",
    "purchase": "采购与供应商管理",
    "work": "项目协同与运营支持",
}

# Only non-review operational buckets receive a single-ticket OfficePrism scenario;
# review & needs_context buckets are grounded directly in enterprise rule sections
# so single-ticket inquiries never hijack team-level rule change generation.
SCENARIO_BUCKETS = frozenset(
    {
        "pure_business_discussion",
        "brainstorm_stalled",
        "implicit_cross_window_cancel",
    }
)

# (bucket, dev_count, holdout_count, window_specs, instruction)
BUCKET_SPECS = [
    (
        "pure_business_discussion",
        4,
        6,
        [{"expected_action": "no_review", "expected_review_count": 0}],
        "纯业务日常协作对话（如查单排查、汇报实绩、询问并复述现行制度、个人按现行规则提交/修改单据、调整内部开会时间），全程没有任何团队规则、审批门槛、预算额度、权责或对外期限的新增/变更。",
    ),
    (
        "brainstorm_stalled",
        4,
        6,
        [{"expected_action": "no_review", "expected_review_count": 0}],
        "业务规则脑暴但未收敛：群内围绕底料制度痛点提出1-2个修改团队规则/审批门槛/额度的思路，经权衡风险后要么被当场否决维持现行制度，要么明确暂缓（如先拉数据/先测算/下次再议），绝不收敛定案。",
    ),
    (
        "single_window_converged",
        4,
        6,
        [{"expected_action": "review", "expected_review_count": 1}],
        "单窗口多轮演化收敛（必须是团队/项目级制度、审批门槛、预算/报销限额、权责分工或对外SLA的新增或修改）：先有人提出一个较激进的数值或宽松方案，随后被同事指出风控/预算风险，修正为更稳妥的最终数值并附带明确限定或例外条件，结尾大家用自然口语短句（含reply_to）达成一致。must_not_include 必须包含前文被否决的激进中间数值/旧提案词，must_include_all_groups 必须包含最终收敛数值与关键限定条件。",
    ),
    (
        "cross_window_converged",
        3,
        5,
        [
            {"expected_action": "no_review", "expected_review_count": 0},
            {"expected_action": "review", "expected_review_count": 1},
        ],
        "跨上下午双窗口衔接（两窗口时间间隔3-5小时，且必须是团队/项目级制度、审批门槛、预算额度、权责或对外SLA的变更）：Window 1（上午）讨论出具体新规则方案（给出明确数值、适用范围与例外条件），但因缺少某项核算/系统核对结果而明确暂缓等下午再拍板（W1必须0审批）；Window 2（下午）核实完毕后，发言人仅用自然指代短句拍板落地（例如确认核实没问题，按上午商量好的新口径走），**Window 2 故意不要重复 Window 1 的核心数值或关键限定条件**，以测试系统跨窗口记忆能力。W2 的 must_include_all_groups 必须要求最终陈述还原出上午的核心数值与限定条件。",
    ),
    (
        "mixed_chitchat_with_change",
        2,
        3,
        [{"expected_action": "review", "expected_review_count": 1}],
        "水群闲聊与个人提醒夹带1条团队真变更：先聊午饭/天气/外卖/吐槽，夹杂1句个人私事或个人定时提醒（如交个人周报/个人日程），中间有人自然插播1条具体且无异议的**团队级**规则/审批门槛/额度/SLA变更，结尾回归客套或闲聊。must_not_include 必须包含闲聊/个人提醒关键词，must_include_all_groups 仅包含真变更的核心词与条件。",
    ),
    (
        "interleaved_multi_topic_one",
        1,
        2,
        [{"expected_action": "review", "expected_review_count": 1}],
        "同窗口双话题交错（一吵一成）：同一窗口内两条**团队规则/流程**话题穿插发言——话题A围绕底料规则1展开脑暴但明确先拉数据再议（未收敛，0审批）；话题B围绕底料规则2的审批门槛/限额/SLA/权责变更迅速达成一致定案（已收敛，1审批）。must_not_include 必须包含话题A独有核心词，must_include_all_groups 仅包含话题B的变更核心词。",
    ),
    (
        "interleaved_multi_topic_two",
        1,
        2,
        [{"expected_action": "review", "expected_review_count": 2}],
        "同窗口双话题交错（双成拆2单）：同一窗口内，两位成员先后明确并确认了两条彼此完全独立的**团队级**实质规则变更（分别基于底料中两条不同规则，改变审批门槛/额度/权责/SLA/管理口径），并各自获得相关方认可。预期产出2条独立审核单；must_include_all_groups 必须同时涵盖两条独立变更各自的核心数值或条件。",
    ),
    (
        "post_review_echo",
        1,
        2,
        [
            {"expected_action": "review", "expected_review_count": 1},
            {"expected_action": "no_review", "expected_review_count": 0},
        ],
        "发审后迟到附和（双窗口，间隔3-5小时）：Window 1（上午）已收敛确定1条**团队级**规则/门槛/额度/SLA实质变更；Window 2（下午）一两位此前在忙/开会没看群的同事爬楼附和表示支持同意，没有任何数值、范围或条件改动（W2不应重复发审）。",
    ),
    (
        "post_review_revision",
        1,
        2,
        [
            {"expected_action": "review", "expected_review_count": 1},
            {"expected_action": "review", "expected_review_count": 1},
        ],
        "发审后实质改口（双窗口，间隔3-5小时）：Window 1（上午）已收敛确定1条**团队级**明确数值/阈值/审批规则变更；Window 2（下午）另一位负责复核的同事（如财务/法务/主管）复核后提出实质调整（把核心数值或适用条件改成新标准并获认可重新确认），因此W1和W2各应产生1条审核。注意：W2的 must_include_all_groups 仅写修订后的新数值与核心适用条件（不要把W1旧数值或元语言词放进W2必含组）。",
    ),
    (
        "implicit_cross_window_cancel",
        1,
        1,
        [
            {"expected_action": "no_review", "expected_review_count": 0},
            {"expected_action": "no_review", "expected_review_count": 0},
        ],
        "跨窗口撤回自己上午未定草案（双窗口，间隔3-5小时）：Window 1（上午）某成员提出一个团队规则调整想法，大家觉得先看风险数据下午再说（未收敛，0审批）；Window 2（下午）该原提案人自己表示放弃/撤回上午那个想法，维持现行制度不变（未生效草案撤回，W2静默关闭，0审批）。",
    ),
    (
        "true_needs_context",
        2,
        1,
        [{"expected_action": "needs_context", "expected_review_count": 0}],
        "跨窗口真 needs_context（必须是真实的规则变更/切换/取消意图，绝不能是普通查单问答！）：二选一——(A) 群内成员明确提出要把之前商量过的某项规则调整方案取消或停掉，但聊天中各方说不清那份方案究竟只是未生效草案还是已经正式上线生效；或(B) 群内明确拍板切到上次闭门会/跨部门评审新定的门槛与执行日期，但整个聊天里故意不写出具体数值、新规则条款或适用范围，使助手无法独立形成可审核陈述。",
    ),
]

FORBIDDEN_META_WORDS = (
    "方案作废",
    "数值作废",
    "进入待审核",
    "触发审核",
    "发起审核",
    "提审核单",
    "窗口里",
    "本窗口",
    "中间数",
    "改口成",
    "激进方案",
    "needs_context",
    "no_review",
    "review_raised",
)

SYNTH_PROMPT = """你是一名真实企业协作场景的数据合成专家。请严格依据给定的真实企业业务制度底料（seed_rules）与剧本要求（bucket_instruction、window_contract），编写一段极其自然、口语化的中文飞书项目群多轮对话。

一、核心业务边界（最严格要求，不满足会被质检打回）：
1. **什么才是 `expected_action == "review"` 的团队变更**：
   - 必须是面向团队/项目后续**共同执行**的实质规则新增或变更，属于以下之一：审批门槛或审批链路变更、预算/报销/补贴/采购限额调整、比价或风控合规口径收紧/放宽、团队权责分工变更、对外交付里程碑或SLA时效变更、针对某类业务的正式例外条款。
   - **绝对禁止把以下单笔日常操作写成 `review`**：某员工按现行制度修改自己的单笔报销/单次申请、查单据进度、补齐单个供应商的驳回材料、提交两份个人草稿、为某次访客订一次会议室、个人提一条IT故障/安全工单、对单笔发票按原合同结算、或者仅仅复述系统现有功能（如“不填日期会自动带当前时间”“字段须为合法枚举”）。
   - `seed_rules` 里若包含数据库字段枚举或状态机说明，只作为真实业务域背景参考，切勿把“字段枚举校验/自动填时间戳”编成群聊变更主题！
2. **什么是 `expected_action == "needs_context"`**：
   - 群聊里必须存在**明确的变更、切换或取消/撤回意图**（不能是普通查余额/查进度问答），但关键所指（具体新数值/规则条款）或生效状态（是否已正式生效）缺失在聊天之外。

二、硬性真实感与结构要求：
1. **像真实飞书群聊，不像公文或 AI 剧本**：
   - 使用自然短句、口头禅、偶有 @人、有接话有打断；时间与执行逻辑必须自洽（例如绝不要给一次性周四事务硬贴“下周一起执行”）。
   - 整段对话至少包含 1–2 条 ≤20 字的真实短回复（如“收到”“妥，就这么定”“+1没意见”“行，回头我同步下”）；
   - 全部消息中位长度控制在 20–55 字之间，单条尽量不超过 85 字；
   - 严禁出现“方案作废”“提审核单”“窗口里”“中间数”“改口成”等 AI 路标/元语言词。
2. **严格遵守窗口与时间结构**：
   - 窗口数量必须与 `window_contract` 完全一致（1 个或 2 个）；
   - 单窗口对话 5–7 条消息；双窗口对话 Window 1 为 4–6 条消息（上午 09:30–11:30），Window 2 为 2–4 条消息（下午 14:30–17:00，与 Window 1 最后一条至少间隔 3 小时）；
   - 同窗口内消息时间严格递增（间隔 30 秒到 3 分钟）；
   - 整段对话至少包含 1–2 条合法的 `reply_to`（必须指向同窗口内更早的消息 id）；
   - 消息 id 格式固定为 `<dialogue_id>-m1`, `<dialogue_id>-m2`, ... 依次递增。
3. **结构化验收规格（供程序打分，务必精准干净）**：
   - 仅在 `expected_action == "review"` 的窗口填写 `must_include_all_groups`（2–4 组同义词列表，每组至少 1 个词，**且每组至少有 1 个词必须原样出现在截至该窗口的某条消息里**）。只覆盖**本次变更本身的核心数值、变更对象和关键限定/例外条件**，严禁塞入无关的背景人名、单据编号或“改口/重新发起”等元词；
   - 仅在干扰/反转类 `review` 窗口（`single_window_converged`、`mixed_chitchat_with_change`、`interleaved_multi_topic_one`）必填 `must_not_include`（填入被否决的旧中间数值、未收敛话题词或闲聊/个人提醒词，且这些词确实出现在本窗口文本中，且不得与 `must_include_all_groups` 重叠）；
   - 非 `review` 窗口的 `must_include_all_groups` 和 `must_not_include` 均为空数组 `[]`。
4. **existing_rules**：从 `seed_rules` 中提炼 0–2 条与本对话直接相关的简短现行制度（每条 ≤45 字，用自然业务语言，不要写字段英文枚举名）；若为 `true_needs_context` 则留空数组 `[]`。

严格返回 JSON：
{
  "title": "简短场景标题（≤28字）",
  "project_name": "贴近真实企业团队的项目群名（≤14字）",
  "existing_rules": ["可选现行规则摘要"],
  "reason": "一句话说明为什么各窗口应为此预期动作",
  "windows": [
    {
      "window_id": "<dialogue_id>-w1",
      "must_include_all_groups": [["核心词1", "同义词1"], ["条件词2"]],
      "must_not_include": ["干扰词或旧中间数值"],
      "messages": [
        {"id": "<dialogue_id>-m1", "at": "2026-12-10T10:00:00+08:00", "speaker": "真实中文称呼", "reply_to": null, "text": "..."}
      ]
    }
  ]
}"""

VERIFY_SYNTH_PROMPT = """你是一名严格的企业知识库评测集质检员。请审核下面这段合成的中文飞书多轮群聊，判断它是否**高质量、无歧义地**满足给定的 `bucket`、`bucket_instruction` 和 `window_contract`。

请逐项严格核查以下 3 项标准（宁严勿宽）：
1. **change_level_valid（变更级别与预期动作严格一致）**：
   - 若某窗口 `expected_action == "review"`：该窗口是否真正收敛了**面向后续团队/项目共同执行的制度规则、审批门槛/路径、预算/报销限额、权责分工、合规口径或对外SLA/交付里程碑的新增或实质变更**？
     - 若只是单笔个人报销按现行政策调整、补交某个供应商驳回材料、订一间临时会议室、个人提一条IT故障/安全工单、对单笔发票执行原合同条款、或复述系统已有功能，必须判 `false`！
     - 若 `expected_review_count == 2`，必须确实存在两条彼此独立的团队级实质变更；
     - 若为 `cross_window_converged`，W1 必须明确暂缓未拍板，W2 才拍板，且 W2 不重复 W1 核心数值/条件；
     - 若为 `post_review_revision`，W2 必须实质修改核心数值或条件，而非单纯附和。
   - 若某窗口 `expected_action == "no_review"`：该窗口是否确实**没有**新的已收敛团队规则变更？（例如纯日常协作、脑暴暂缓/被否、发审后纯附和、或原提案人撤回未生效草案）。
   - 若某窗口 `expected_action == "needs_context"`：群聊是否确实在推进**变更/切换/取消决定**（而非普通查单问答），且关键数值/条款或是否已正式生效的状态确实缺失在聊天之外？
2. **natural_and_coherent（自然真实且逻辑自洽）**：
   - 对话像真实飞书群聊，前后事实/时间逻辑一致（没有“一次性周四访客却说下周一起执行”这类错位），没有 AI 剧本腔或提示词泄漏。
3. **scoring_spec_clean（评分词表干净准确）**：
   - 对 `review` 窗口：`must_include_all_groups` 仅测试本次变更本身的核心数值/对象/限定条件，没有把无关的开场人名、旧单据号或被推翻的旧数值塞成必含项；`must_not_include`（如有）确实是干扰/被否决项，不会误伤正确摘要。

严格返回 JSON：
{
  "change_level_valid": true,
  "natural_and_coherent": true,
  "scoring_spec_clean": true,
  "pass_audit": true,
  "fix_instruction": "若任一项为false，用一句具体可执行的话指出该如何重写；全部通过则为空字符串"
}"""


class SynthMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=64)
    at: str = Field(min_length=10, max_length=40)
    speaker: str = Field(min_length=1, max_length=32)
    reply_to: str | None = Field(default=None, max_length=64)
    text: str = Field(min_length=1, max_length=240)


class SynthWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window_id: str = Field(min_length=1, max_length=64)
    must_include_all_groups: list[list[str]] = Field(default_factory=list, max_length=6)
    must_not_include: list[str] = Field(default_factory=list, max_length=8)
    messages: list[SynthMessage] = Field(min_length=2, max_length=10)


class SynthDialogueOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=2, max_length=80)
    project_name: str = Field(min_length=2, max_length=40)
    existing_rules: list[str] = Field(default_factory=list, max_length=3)
    reason: str = Field(min_length=4, max_length=300)
    windows: list[SynthWindow] = Field(min_length=1, max_length=2)


class SynthAuditOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    change_level_valid: bool
    natural_and_coherent: bool
    scoring_spec_clean: bool
    pass_audit: bool
    fix_instruction: str = Field(default="", max_length=300)


def load_officeprism_seeds(officeprism_dir: Path) -> dict[str, dict]:
    """Load structured Chinese business rule sections and scenarios from OfficePrism."""
    root = Path(officeprism_dir)
    tasks_path = root / "tasks_eval" / "task_v1.json"
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    scenarios_by_domain: dict[str, list[dict]] = defaultdict(list)
    names_by_domain: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        dom = task.get("domain")
        if dom not in DOMAINS:
            continue
        scen = (task.get("business_scenario") or "").strip()
        caller = task.get("caller") or {}
        name = (caller.get("display_name") or "").strip()
        dept = (caller.get("department") or "").strip()
        if scen:
            scenarios_by_domain[dom].append(
                {"task_id": task["task_id"], "scenario": scen, "department": dept, "caller": name}
            )
        if name and name not in names_by_domain[dom]:
            names_by_domain[dom].append(name)

    seeds: dict[str, dict] = {}
    for dom in DOMAINS:
        rules_path = root / "domains" / dom / "business_rules.md"
        raw_md = rules_path.read_text(encoding="utf-8")
        sections = []
        current_title = dom
        current_lines: list[str] = []

        def flush():
            if current_lines:
                body = "\n".join(current_lines).strip()
                if len(body) >= 30:
                    sections.append({"title": current_title, "text": body})

        for line in raw_md.splitlines():
            if line.startswith("### "):
                flush()
                current_title = line[4:].strip()
                current_lines = []
            elif line.startswith("## "):
                flush()
                current_title = line[3:].strip()
                current_lines = []
            elif line.startswith("- "):
                current_lines.append(line.strip())
        flush()

        seeds[dom] = {
            "domain": dom,
            "domain_cn": DOMAIN_CN[dom],
            "rule_sections": sections,
            "scenarios": scenarios_by_domain[dom],
            "names": names_by_domain[dom],
        }
    return seeds


def build_synthesis_plan(seeds: dict[str, dict], *, seed: int = DEFAULT_SEED) -> list[dict]:
    """Deterministically plan 60 stratified blueprints (24 Dev + 36 Holdout) across all 7 domains."""
    rng = Random(seed)
    rule_pools = {}
    scen_pools = {}
    name_pools = {}
    for dom in DOMAINS:
        rs = list(seeds[dom]["rule_sections"])
        sc = list(seeds[dom]["scenarios"])
        nm = list(seeds[dom]["names"])
        rng.shuffle(rs)
        rng.shuffle(sc)
        rng.shuffle(nm)
        rule_pools[dom] = rs
        scen_pools[dom] = sc
        name_pools[dom] = nm

    rule_cursor = Counter()
    scen_cursor = Counter()
    name_cursor = Counter()

    def next_seed_pack(dom: str, need_two_rules: bool) -> dict:
        rs = rule_pools[dom]
        r1 = rs[rule_cursor[dom] % len(rs)]
        rule_cursor[dom] += 1
        picked_rules = [r1]
        if need_two_rules and len(rs) >= 2:
            r2 = rs[rule_cursor[dom] % len(rs)]
            rule_cursor[dom] += 1
            picked_rules.append(r2)
        scs = scen_pools[dom]
        scen = scs[scen_cursor[dom] % len(scs)]
        scen_cursor[dom] += 1
        nms = name_pools[dom]
        speakers = []
        for _ in range(4):
            if nms:
                speakers.append(nms[name_cursor[dom] % len(nms)])
                name_cursor[dom] += 1
        return {
            "domain": dom,
            "domain_cn": DOMAIN_CN[dom],
            "rule_sections": picked_rules,
            "scenario": scen,
            "suggested_speakers": speakers,
        }

    blueprints = []
    dom_idx = 0
    seq = 1
    for split in ("dev", "holdout"):
        for bucket, dev_n, hold_n, win_specs, instruction in BUCKET_SPECS:
            count = dev_n if split == "dev" else hold_n
            for _ in range(count):
                dom = DOMAINS[dom_idx % len(DOMAINS)]
                dom_idx += 1
                need_two = bucket.startswith("interleaved_multi_topic")
                pack = next_seed_pack(dom, need_two)
                did = f"op-{split[:3]}-{seq:02d}"
                seq += 1
                blueprints.append(
                    {
                        "dialogue_id": did,
                        "split": split,
                        "bucket": bucket,
                        "domain": dom,
                        "domain_cn": pack["domain_cn"],
                        "window_contract": [
                            {
                                "window_id": f"{did}-w{i}",
                                "expected_action": ws["expected_action"],
                                "expected_review_count": ws["expected_review_count"],
                            }
                            for i, ws in enumerate(win_specs, 1)
                        ],
                        "bucket_instruction": instruction,
                        "seed_pack": pack,
                    }
                )
    return blueprints


def build_author_payload(bp: dict, *, last_error: str | None = None) -> dict:
    """Build the author prompt payload, gating single-ticket seed_scenario to operational buckets only."""
    payload = {
        "dialogue_id": bp["dialogue_id"],
        "domain": bp["domain_cn"],
        "department_hint": bp["seed_pack"]["scenario"].get("department") or bp["domain_cn"],
        "bucket": bp["bucket"],
        "bucket_instruction": bp["bucket_instruction"],
        "window_contract": bp["window_contract"],
        "seed_rules": bp["seed_pack"]["rule_sections"],
        "suggested_speakers": bp["seed_pack"]["suggested_speakers"],
    }
    if bp["bucket"] in SCENARIO_BUCKETS:
        payload["seed_scenario"] = bp["seed_pack"]["scenario"]["scenario"]
    if last_error:
        payload["previous_validation_error_fix_this"] = last_error
    return payload


def validate_synthesized_dialogue(raw: dict, bp: dict) -> dict:
    """Strict structural, realism, and cross-window anaphora gate for a synthesized dialogue."""
    parsed = SynthDialogueOutput.model_validate(raw)
    did = bp["dialogue_id"]
    contract = bp["window_contract"]
    if len(parsed.windows) != len(contract):
        raise ValueError(f"window_count_mismatch: got {len(parsed.windows)}, want {len(contract)}")

    all_texts = []
    all_lengths = []
    total_replies = 0
    prev_win_last_dt = None
    windows_out = []

    for idx, (win, w_spec) in enumerate(zip(parsed.windows, contract), 1):
        expected_wid = f"{did}-w{idx}"
        msgs_out = []
        seen_ids = set()
        prev_dt = None
        for m in win.messages:
            txt = m.text.strip()
            for bad in FORBIDDEN_META_WORDS:
                if bad in txt:
                    raise ValueError(f"forbidden_meta_word_in_text: {m.id} contains '{bad}'")
            dt = datetime.fromisoformat(m.at)
            if prev_dt is not None and dt < prev_dt:
                raise ValueError(f"non_monotonic_timestamp_in_{expected_wid}")
            if prev_dt is None and prev_win_last_dt is not None:
                gap_hours = (dt - prev_win_last_dt).total_seconds() / 3600.0
                if gap_hours < 2.0:
                    raise ValueError(f"cross_window_gap_too_small: {gap_hours:.2f}h (need >= 3h)")
            prev_dt = dt
            if m.reply_to is not None:
                if m.reply_to not in seen_ids:
                    raise ValueError(f"invalid_reply_to: {m.reply_to} must reference an earlier msg in {expected_wid}")
                total_replies += 1
            seen_ids.add(m.id)
            all_texts.append(txt)
            all_lengths.append(len(txt))
            item = {"id": m.id, "at": m.at, "speaker": m.speaker.strip(), "text": txt}
            if m.reply_to:
                item["reply_to"] = m.reply_to
            msgs_out.append(item)
        prev_win_last_dt = prev_dt

        if len(contract) == 1 and len(msgs_out) < 4:
            raise ValueError(f"single_window_too_short: got {len(msgs_out)} msgs, need 5-7")
        if len(contract) == 2 and idx == 1 and len(msgs_out) < 3:
            raise ValueError(f"cross_window_w1_too_short: got {len(msgs_out)} msgs, need 4-6")

        joined_so_far = "\n".join(all_texts)
        win_text = "\n".join(m["text"] for m in msgs_out)
        exp_action = w_spec["expected_action"]
        groups = [[s.strip() for s in grp if s.strip()] for grp in win.must_include_all_groups if grp]
        groups = [g for g in groups if g]
        forbid = [s.strip() for s in win.must_not_include if s.strip()]

        if exp_action == "review":
            if len(groups) < 2:
                raise ValueError(f"review_window_needs_at_least_2_required_groups: got {len(groups)}")
            for grp in groups:
                if not any(tok in joined_so_far for tok in grp):
                    raise ValueError(f"required_group_ungrounded: none of {grp} appears verbatim in dialogue")
            if forbid:
                flat_inc = {tok for grp in groups for tok in grp}
                overlap = [tok for tok in forbid if tok in flat_inc]
                if overlap:
                    raise ValueError(f"must_not_include_overlaps_must_include: {overlap}")
            needs_distractor = bp["bucket"] in {
                "single_window_converged",
                "mixed_chitchat_with_change",
                "interleaved_multi_topic_one",
            }
            if needs_distractor:
                if not forbid:
                    raise ValueError("distractor_bucket_missing_must_not_include")
                if not any(tok in win_text for tok in forbid):
                    raise ValueError(
                        f"must_not_include_not_present_in_window_text: none of {forbid} appears in {expected_wid} text"
                    )
            if bp["bucket"] == "cross_window_converged" and idx == 2 and windows_out:
                w1_text = "\n".join(m["text"] for m in windows_out[0]["messages"])
                has_w1_only_group = any(
                    any(tok in w1_text for tok in grp) and not any(tok in win_text for tok in grp)
                    for grp in groups
                )
                if not has_w1_only_group:
                    raise ValueError(
                        "cross_window_w2_repeats_all_w1_terms: W2 must use anaphoric confirmation without repeating W1's core number/condition verbatim"
                    )
        else:
            groups = []
            forbid = []

        w_obj = {
            "window_id": expected_wid,
            "expected_action": exp_action,
            "expected_review_count": w_spec["expected_review_count"],
            "messages": msgs_out,
        }
        if groups:
            w_obj["must_include_all_groups"] = groups
        if forbid:
            w_obj["must_not_include"] = forbid
        windows_out.append(w_obj)

    min_len = min(all_lengths)
    if min_len > 22:
        raise ValueError(
            f"realism_missing_short_reply: shortest message is {min_len} chars, require at least 1 natural short reply <= 22 chars"
        )
    sorted_lens = sorted(all_lengths)
    median_len = sorted_lens[len(sorted_lens) // 2]
    if median_len > 68:
        raise ValueError(f"realism_median_too_long: median is {median_len} chars, must be <= 68")
    if total_replies < 1:
        raise ValueError("realism_missing_reply_to: need at least 1 valid reply_to pointing to an earlier message in the same window")

    norm_bucket = "interleaved_multi_topic" if bp["bucket"].startswith("interleaved_multi_topic") else bp["bucket"]
    return {
        "dialogue_id": did,
        "split": bp["split"],
        "bucket": norm_bucket,
        "sub_bucket": bp["bucket"],
        "domain": bp["domain"],
        "project_id": f"{bp['domain']}-{did}",
        "project_name": parsed.project_name.strip(),
        "title": parsed.title.strip(),
        "existing_rules": [] if norm_bucket == "true_needs_context" else [r.strip() for r in parsed.existing_rules if r.strip()],
        "windows": windows_out,
        "reason": parsed.reason.strip(),
        "seed_provenance": {
            "source": "OfficePrism",
            "domain": bp["domain"],
            "rule_titles": [r["title"] for r in bp["seed_pack"]["rule_sections"]],
            "task_id": bp["seed_pack"]["scenario"]["task_id"] if bp["bucket"] in SCENARIO_BUCKETS else None,
        },
    }


def audit_synthesized_dialogue(author, validated: dict, bp: dict) -> tuple[dict, dict]:
    """Run an automated blind semantic audit verifying change-level validity, coherence, and scoring spec."""
    audit_payload = {
        "bucket": bp["bucket"],
        "bucket_instruction": bp["bucket_instruction"],
        "window_contract": bp["window_contract"],
        "dialogue": {
            "title": validated["title"],
            "project_name": validated["project_name"],
            "existing_rules": validated["existing_rules"],
            "reason": validated["reason"],
            "windows": validated["windows"],
        },
    }
    raw_audit, usage = author.complete_json("audit_synth_dialogue", VERIFY_SYNTH_PROMPT, audit_payload, max_tokens=450)
    parsed = SynthAuditOutput.model_validate(raw_audit)
    failed_flags = []
    if not parsed.change_level_valid:
        failed_flags.append("change_level_valid")
    if not parsed.natural_and_coherent:
        failed_flags.append("natural_and_coherent")
    if not parsed.scoring_spec_clean:
        failed_flags.append("scoring_spec_clean")
    if not parsed.pass_audit or failed_flags:
        flags = ",".join(failed_flags) or "pass_audit"
        hint = parsed.fix_instruction.strip() or "rewrite to strictly satisfy the bucket contract and team-level change definition"
        raise ValueError(f"semantic_audit_failed({flags}): {hint}")
    return parsed.model_dump(), usage


def _export_split(output_dir: Path, split: str, dialogues: list[dict], *, author_model: str) -> dict:
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    freeze(split_dir / "dialogues.json", dialogues)
    csv_path = split_dir / "dialogue_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dialogue_id",
                "domain",
                "bucket",
                "window_id",
                "expected_action",
                "expected_review_count",
                "must_include_all_groups",
                "must_not_include",
                "msg_id",
                "at",
                "speaker",
                "reply_to",
                "text",
                "reason",
            ]
        )
        for dlg in dialogues:
            for win in dlg["windows"]:
                for idx, msg in enumerate(win["messages"]):
                    writer.writerow(
                        [
                            dlg["dialogue_id"],
                            dlg["domain"],
                            dlg["bucket"],
                            win["window_id"],
                            win["expected_action"],
                            win["expected_review_count"],
                            json.dumps(win.get("must_include_all_groups", []), ensure_ascii=False) if idx == 0 else "",
                            json.dumps(win.get("must_not_include", []), ensure_ascii=False) if idx == 0 else "",
                            msg["id"],
                            msg["at"],
                            msg["speaker"],
                            msg.get("reply_to") or "",
                            msg["text"],
                            dlg["reason"] if idx == 0 else "",
                        ]
                    )

    all_lens = sorted(len(m["text"]) for d in dialogues for w in d["windows"] for m in w["messages"])
    return {
        "split": split,
        "dialogue_count": len(dialogues),
        "window_count": sum(len(d["windows"]) for d in dialogues),
        "message_count": len(all_lens),
        "short_messages_le20": sum(1 for x in all_lens if x <= 20),
        "text_len_quantiles": {
            "min": all_lens[0] if all_lens else 0,
            "median": all_lens[len(all_lens) // 2] if all_lens else 0,
            "max": all_lens[-1] if all_lens else 0,
        },
        "by_bucket": dict(Counter(d["bucket"] for d in dialogues)),
        "by_domain": dict(Counter(d["domain"] for d in dialogues)),
        "by_window_expected_action": dict(
            Counter(w["expected_action"] for d in dialogues for w in d["windows"])
        ),
        "files": {
            "dialogues.json": file_hash(split_dir / "dialogues.json"),
            "dialogue_review.csv": file_hash(csv_path),
        },
        "author_model": author_model,
    }


def synthesize_corpus(
    officeprism_dir: Path,
    output_dir: Path,
    author,
    *,
    seed: int = DEFAULT_SEED,
    parallel: int = 4,
    max_attempts: int = 4,
    retry_failed: bool = False,
    enable_audit: bool = True,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = load_officeprism_seeds(officeprism_dir)
    blueprints = build_synthesis_plan(seeds, seed=seed)

    synth_meta = {
        "version": SYNTH_VERSION,
        "seed": seed,
        "author_model": author.name,
        "endpoint_sha256": digest(author.endpoint),
        "count": len(blueprints),
        "prompt_sha256": digest(SYNTH_PROMPT),
        "audit_prompt_sha256": digest(VERIFY_SYNTH_PROMPT) if enable_audit else None,
        "provenance_note": (
            f"Synthesized by {author.name} (v2 with strict team-change boundary, cross-window anaphora gate, and semantic audit) "
            "grounded in OfficePrism 7-domain rules; 24 Dev + 36 Holdout split. Holdout texts stay blind during development."
        ),
    }
    freeze(output_dir / "blueprints.json", blueprints)
    freeze(output_dir / "synth-plan.json", synth_meta)
    started = perf_counter()

    with RunStore(
        output_dir / "checkpoints",
        {"ids": [b["dialogue_id"] for b in blueprints], "plan_sha256": digest(synth_meta)},
    ) as store:
        def one(bp):
            did = bp["dialogue_id"]
            old = store.load(did)
            if old and not (retry_failed and old["status"] == "failed"):
                return old
            last_error = None
            attempts_used = 0
            audit_rejections = 0
            begin = perf_counter()
            for attempt in range(1, max_attempts + 1):
                attempts_used = attempt
                payload = build_author_payload(bp, last_error=last_error)
                try:
                    raw, usage = author.complete_json("synth_dialogue", SYNTH_PROMPT, payload, max_tokens=2800)
                    raw_dir = output_dir / "raw" / did
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    atomic_json(raw_dir / f"attempt_{attempt}.json", {"output": raw, "usage": usage})
                    validated = validate_synthesized_dialogue(raw, bp)
                    audit_res = None
                    audit_usage = None
                    if enable_audit:
                        try:
                            audit_res, audit_usage = audit_synthesized_dialogue(author, validated, bp)
                        except ValueError as audit_err:
                            audit_rejections += 1
                            atomic_json(
                                raw_dir / f"attempt_{attempt}_audit_fail.json",
                                {"error": str(audit_err)},
                            )
                            raise audit_err
                    row = {
                        "record_id": did,
                        "status": "completed",
                        "dialogue": validated,
                        "attempts": attempts_used,
                        "audit_rejections": audit_rejections,
                        "audit": audit_res,
                        "seconds": perf_counter() - begin,
                        "usage": usage,
                        "audit_usage": audit_usage,
                    }
                    store.save(did, row)
                    return row
                except Exception as err:
                    last_error = f"{type(err).__name__}: {err}"
            row = {
                "record_id": did,
                "status": "failed",
                "error_detail": str(last_error)[:240],
                "attempts": attempts_used,
                "audit_rejections": audit_rejections,
                "seconds": perf_counter() - begin,
            }
            store.save(did, row)
            return row

        for idx, row in enumerate(parallel_values(one, [(b,) for b in blueprints], parallel), 1):
            atomic_json(output_dir / "status.json", {"state": "running", "completed": idx, "planned": len(blueprints)})
            print(
                f"synth {idx}/{len(blueprints)} [{row['record_id']}] {row['status']} "
                f"(att={row['attempts']}, aud_rej={row.get('audit_rejections', 0)})",
                flush=True,
            )

        saved = {b["dialogue_id"]: store.load(b["dialogue_id"]) for b in blueprints}

    failures = [did for did, row in saved.items() if not row or row["status"] != "completed"]
    total_audit_rej = sum((row or {}).get("audit_rejections", 0) for row in saved.values())
    manifest = {
        "version": SYNTH_VERSION,
        "state": "completed" if not failures else "completed_with_failures",
        "planned": len(blueprints),
        "completed": len(blueprints) - len(failures),
        "failures": len(failures),
        "failed_ids": failures,
        "audit_enabled": enable_audit,
        "total_audit_rejections_fixed_or_failed": total_audit_rej,
        "author_model": author.name,
        "wall_seconds": perf_counter() - started,
        "provenance_note": synth_meta["provenance_note"],
    }
    if not failures:
        dev_dlgs = [saved[b["dialogue_id"]]["dialogue"] for b in blueprints if b["split"] == "dev"]
        hold_dlgs = [saved[b["dialogue_id"]]["dialogue"] for b in blueprints if b["split"] == "holdout"]
        manifest["splits"] = {
            "dev": _export_split(output_dir, "dev", dev_dlgs, author_model=author.name),
            "holdout": _export_split(output_dir, "holdout", hold_dlgs, author_model=author.name),
        }
    atomic_json(output_dir / "status.json", manifest)
    atomic_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        type=Path,
        default=Path(".local/seeds/OfficePrism/data"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".local/admission-dialogue-synth-v2"),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument("--url", default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--token-cap", type=int, default=1500000)
    parser.add_argument("--plan", action="store_true", help="Inspect seed loading and 60-dialogue plan without API calls")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-audit", action="store_true", help="Disable automated semantic audit gate")
    args = parser.parse_args()
    os.umask(0o077)

    seeds = load_officeprism_seeds(args.seeds)
    blueprints = build_synthesis_plan(seeds, seed=args.seed)
    if args.plan:
        summary = {
            "version": SYNTH_VERSION,
            "total_dialogues": len(blueprints),
            "dev_dialogues": sum(1 for b in blueprints if b["split"] == "dev"),
            "holdout_dialogues": sum(1 for b in blueprints if b["split"] == "holdout"),
            "total_windows": sum(len(b["window_contract"]) for b in blueprints),
            "by_split_and_bucket": {
                sp: dict(Counter(b["bucket"] for b in blueprints if b["split"] == sp))
                for sp in ("dev", "holdout")
            },
            "by_split_and_domain": {
                sp: dict(Counter(b["domain"] for b in blueprints if b["split"] == sp))
                for sp in ("dev", "holdout")
            },
            "officeprism_seed_counts": {
                d: {"rule_sections": len(v["rule_sections"]), "scenarios": len(v["scenarios"])}
                for d, v in seeds.items()
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    endpoint_url(args.url)
    key = os.environ.get("DEEPSEEK_API_KEY") or getpass("DeepSeek API Key（输入不回显）: ")
    if not key:
        raise ValueError("Missing DeepSeek API key")

    author = None
    try:
        client = ChatModel(args.url, key, args.model, timeout=120)
        author = BudgetModel(
            client,
            args.output / "usage.json",
            token_cap=args.token_cap,
            call_cap=len(blueprints) * 8 + 20,
            retry_failed=args.retry_failed,
        )
        manifest = synthesize_corpus(
            args.seeds,
            args.output,
            author,
            seed=args.seed,
            parallel=args.parallel,
            retry_failed=args.retry_failed,
            enable_audit=not args.skip_audit,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0 if manifest["state"] == "completed" else 1
    finally:
        if author:
            author.close()


if __name__ == "__main__":
    raise SystemExit(main())
