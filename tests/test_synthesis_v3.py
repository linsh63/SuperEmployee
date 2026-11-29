"""Unit & end-to-end integration tests for the v3-Max benchmark synthesis pipeline and M4 replay."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from evaluation.m4.replay import ReplayClock, WorkspaceReplay
from harness.backend import create_app
from harness.synthesis.pipeline import Checkpoints
from harness.synthesis.v3.corpus import DEFAULT_OP_ROOT, DEFAULT_WB_ROOT, V3WorkspaceCorpus, load_v3_corpora
from harness.synthesis.v3.pipeline import PILOT_V3_PROFILE, generate_v3_workspace
from harness.synthesis.v3.qa_gates import gate1_check_case
from test_qa import TestEmbeddings


class MockV3GeneratorModel:
    """Deterministic stub simulating DeepSeek synthesis across all v3-Max stages without live API calls."""

    def __init__(self, corpus: V3WorkspaceCorpus):
        self.name = "deepseek-v3-mock"
        self.endpoint = "mock://deepseek-v3"
        self.corpus = corpus
        self.calls = 0
        self.proj_by_id = {p.id: p for p in corpus.projects}
        self.docs_by_proj: dict[str, list] = {}
        for doc in corpus.core_documents:
            self.docs_by_proj.setdefault(doc.project_id, []).append(doc)
        self.ledger_docs = list(corpus.ledger_documents)
        self.events_by_key: dict[str, dict] = {}

    def _first_rec(self, pid: str, idx: int = 0) -> str:
        docs = self.docs_by_proj.get(pid) or self.docs_by_proj["shared"]
        doc = docs[idx % len(docs)]
        return doc.records[0][0]

    def _extract_snippet_term(self, rid: str) -> str:
        text = self.corpus.record_map()[rid]["text"]
        for line in text.splitlines():
            clean = line.strip("# -*|`")
            if len(clean) >= 6:
                return clean[:10]
        return "专项标准"

    def complete_json(self, task: str, instructions: str, data: dict, *, max_tokens: int):
        self.calls += 1
        usage = {"prompt_tokens": 500, "completion_tokens": 300, "total_tokens": 800}

        # Stage 2: Overlay plan
        if "required_slots" in data:
            events = []
            for slot in data["required_slots"]:
                s_idx = slot["slot"]
                pid = slot["project_id"]
                kind = slot["change_kind"]
                ekey = f"rule-{kind.split('_')[0]}-{s_idx}"
                base_rid = self._first_rec("shared" if kind == "shared_override" else pid, s_idx)
                ev = {
                    "event_key": ekey,
                    "project_id": pid,
                    "change_kind": kind,
                    "base_record_id": base_rid,
                    "subject": f"专项审批与复核周期规则-{s_idx}",
                    "old_rule": f"原口径要求在 {5 + s_idx} 个工作日内完成提交与复核",
                    "proposed_rule": f"群聊激进提议压缩至 {1 + s_idx} 个自然日内完成",
                    "published_rule": f"v2 正式发布口径调整为 {3 + s_idx} 个工作日内完成",
                    "v3_rule": (f"v3 复盘优化口径调整为 {4 + s_idx} 个工作日内完成" if kind == "three_version_evolution" else None),
                    "old_key_terms": [f"{5 + s_idx}个工作日"],
                    "proposed_key_terms": [f"{1 + s_idx}个自然日"],
                    "published_key_terms": [f"{3 + s_idx}个工作日"],
                    "v3_key_terms": ([f"{4 + s_idx}个工作日"] if kind == "three_version_evolution" else []),
                    "reason": "结合近期业务推进节奏与合规复核时效进行调整",
                    "v3_or_rollback_reason": (
                        "v2 试运行后一线交付压力过大，复盘后决定微调/回滚以保障质量"
                        if kind in {"three_version_evolution", "controlled_rollback"} else None
                    ),
                    "sibling_confusion_note": "姊妹项目仍维持各自独立口径，不套用本专项例外条款",
                }
                self.events_by_key[ekey] = ev
                events.append(ev)
            return {"events": events}, usage

        # Stage 3: Collaboration artifacts
        if "event" in data and "base_document" in data:
            ev = data["event"]
            proj_title = data["project"]["title"]
            sib_title = data["sibling_project"]["title"]
            kind = ev["change_kind"]
            old_t = ev["old_key_terms"][0]
            prop_t = ev["proposed_key_terms"][0]
            pub_t = ev["published_key_terms"][0]
            v3_doc = None
            v3_notice = None
            if kind == "three_version_evolution":
                v3_t = ev["v3_key_terms"][0]
                v3_doc = f"{proj_title} 经阶段复盘，拟将 {ev['subject']} 从 {pub_t} 调整为 {v3_t}，仅适用于 {proj_title}。"
                v3_notice = (
                    f"经项目 Owner 复核批准，{proj_title} 的 {ev['subject']} 升级至 v3 口径："
                    f"{ev['v3_rule']}（关键标准：{v3_t}），替代原 v2 口径。自本通知注明的生效时间起执行，{sib_title} 不适用本通知。"
                )
            elif kind == "controlled_rollback":
                v3_doc = f"{proj_title} 试行 {pub_t} 后一线积压明显，建议正式回滚恢复 {old_t} 口径。"
                v3_notice = (
                    f"因 {ev['v3_or_rollback_reason']}，经项目 Owner 批准撤回 v2 口径，{proj_title} 的 {ev['subject']} "
                    f"正式恢复执行原 v1 规则：{ev['old_rule']}（关键标准：{old_t}）。自本通知注明的生效时间起执行，{sib_title} 不适用本通知。"
                )
            return {
                "v1_clause": f"{proj_title} 现行条款明确规定：{ev['old_rule']}（标准值：{old_t}）。",
                "v2_candidate_doc": f"本修订候选稿拟对 {proj_title} 的 {ev['subject']} 调整为 {pub_t}，待 Owner 正式审批发布。",
                "publication_notice": (
                    f"经项目 Owner 审核批准，{proj_title} 的 {ev['subject']} 调整为：{ev['published_rule']}（标准值：{pub_t}）。"
                    f"自本通知注明的生效时间起执行，{sib_title} 不适用本通知。"
                ),
                "v3_candidate_doc": v3_doc,
                "v3_or_rollback_notice": v3_notice,
                "chat_thread": [
                    {"speaker": "林致远", "text": f"各位同事，目前 {proj_title} 的 {ev['subject']} 仍按原规 {old_t} 执行。", "reply_to_index": None},
                    {"speaker": "周明轩", "text": f"我建议讨论一下把 {ev['subject']} 压缩到 {prop_t}，看看大家意见，最终待Owner确认。", "reply_to_index": 0},
                    {"speaker": "苏婉清", "text": f"压缩到 {prop_t} 节奏太紧了，先作为备选方案讨论，在正式通知前还是按旧规走。", "reply_to_index": 1},
                    {"speaker": "陆嘉诚", "text": "同意，先把不同方案整理进评审会，千万别提前按讨论稿口径操作。", "reply_to_index": 2},
                    {"speaker": "韩思琪", "text": f"好的，我把各组反馈汇总给负责人，等评审后再发正式公告，提醒下 {sib_title} 不参与本次变更。", "reply_to_index": 3},
                    {"speaker": "林致远", "text": "收到，大家按既有基线继续推进，等公告通知即可。", "reply_to_index": 4},
                ],
                "proposal_chat_index": 1,
                "meeting_notes": [
                    {"agenda": "现行口径复盘", "text": f"确认当前 {proj_title} 仍按原口径 {old_t} 正常执行。"},
                    {"agenda": "激进方案讨论（待确认）", "text": f"有成员提议将时限压缩至 {prop_t}，该方案分歧较大，仅记录为待确认建议，暂未批准。"},
                    {"agenda": "后续安排", "text": f"由项目 Owner 综合评估后发布正式公告，且本次调整仅限 {proj_title}，不涉及 {sib_title}。"},
                ],
                "proposal_meeting_index": 1,
            }, usage

        # Stage 4A: Event question packs
        if "events" in data and isinstance(data["events"], list):
            items = []
            for ev in data["events"]:
                alias = ev["project_alias"]
                sib_alias = ev["sibling_alias"]
                subj = ev["subject"]
                kind = ev["change_kind"]
                has_v3 = kind in {"three_version_evolution", "controlled_rollback"}
                v3_facts = []
                if kind == "three_version_evolution":
                    v3_facts = [f"v3 新口径要求：{ev['v3_rule']}"]
                elif kind == "controlled_rollback":
                    v3_facts = [f"已正式回滚恢复原 v1 口径：{ev['old_rule']}，不再按 v2 执行"]
                items.append({
                    "event_key": ev["event_key"],
                    "current_question": f"请问「{alias}」目前的{subj}是按什么标准执行的？",
                    "historical_question": f"在【时间】当时，「{alias}」的{subj}生效的是什么要求？",
                    "future_question": f"请问到【时间】的时候，「{alias}」的{subj}将按什么标准执行？",
                    "pending_question": f"听说群里在讨论调整「{alias}」的{subj}，现在到底按老规矩办还是按新提议办？",
                    "sibling_question": (f"请问「{sib_alias}」在{subj}方面目前按什么标准执行？" if kind == "shared_override" else None),
                    "v2_window_question": (f"回查一下，在【时间】那个阶段，「{alias}」的{subj}实际执行的是哪版标准？" if has_v3 else None),
                    "after_v3_or_rollback_question": (f"最新调整生效之后，「{alias}」现在的{subj}最终按什么口径执行？" if has_v3 else None),
                    "old_answer_facts": [f"适用口径为：{ev['old_rule']}"],
                    "new_answer_facts": [f"适用口径为：{ev['published_rule']}"],
                    "pending_answer_facts": [f"当前仍应按现行规则执行：{ev['old_rule']}，群聊提议尚未获批生效"],
                    "v3_or_rollback_answer_facts": v3_facts,
                })
            return {"items": items}, usage

        # Stage 4B-1: sister_project_scope
        if "sister_pairs" in data and "events_summary" not in data and "valid_business_project_ids" not in data:
            target_n = data["target_count"]
            pairs = data["sister_pairs"]
            items = []
            for i in range(target_n):
                pair = pairs[i % len(pairs)]
                a, b = (pair["project_a"], pair["project_b"]) if (i // len(pairs)) % 2 == 0 else (pair["project_b"], pair["project_a"])
                ev_rid = self._first_rec(a["id"], i)
                dist_rid = self._first_rec(b["id"], i)
                term = self._extract_snippet_term(dist_rid)
                items.append({
                    "target_project_id": a["id"],
                    "sister_project_id": b["id"],
                    "include_shared": True,
                    "question": f"帮我核实一下「{a['aliases'][0]}」（{a['title']}）里第{i + 1}项核心业务规范的具体要求是什么？",
                    "answer_facts": [
                        f"依据 {a['title']} 文档 {ev_rid} 给出的具体规范要求",
                        f"明确限定为 {a['title']} 适用范围",
                    ],
                    "evidence_record_ids": [ev_rid],
                    "distractor_record_ids": [dist_rid],
                    "forbidden_claim": f"不得把姊妹项目「{b['title']}」的同类指标串台进来",
                    "distractor_terms": [term],
                })
            return {"items": items}, usage

        # Stage 4B-2: ledger_policy_reasoning
        if "ledger_record_ids" in data:
            target_n = data["target_count"]
            items = []
            for i in range(target_n):
                ldoc = self.ledger_docs[i % len(self.ledger_docs)]
                pid = ldoc.project_id
                ledger_rid = ldoc.records[i % len(ldoc.records)][0]
                policy_docs = [d for d in self.docs_by_proj.get(pid, []) if d.role == "core"] or self.docs_by_proj["shared"]
                policy_rid = policy_docs[0].records[0][0]
                proj = self.proj_by_id[pid]
                items.append({
                    "project_id": pid,
                    "include_shared": True,
                    "question": f"结合「{proj.aliases[0]}」的《{ldoc.title}》台账记录和对应审批制度，第{i + 1}笔业务记录是否符合制度要求？",
                    "answer_facts": [
                        f"核对台账 {ledger_rid} 中的结构化明细数据",
                        f"对照制度条款 {policy_rid} 得出合规与审批层级判断",
                    ],
                    "evidence_record_ids": [ledger_rid, policy_rid],
                    "forbidden_claim": "不得编造台账中不存在的金额或跳过制度审批阈值",
                })
            return {"items": items}, usage

        # Stage 4B-4: multi_turn_scope_shift
        if "valid_business_project_ids" in data:
            target_n = data["target_count"]
            pairs = data["sister_pairs"]
            shifts = ("scope_switch", "scope_add", "coreference_followup", "scope_narrow")
            items = []
            for i in range(target_n):
                sk = shifts[i % len(shifts)]
                a_id, b_id = pairs[i % len(pairs)]
                pa, pb = self.proj_by_id[a_id], self.proj_by_id[b_id]
                ev_rid = self._first_rec(b_id if sk in {"scope_switch", "scope_add"} else a_id, i)
                if sk == "scope_switch":
                    t1_scope, t2_scope, t2_target = [a_id], [b_id], b_id
                    t2_q = f"那换到「{pb.aliases[0]}」（{pb.title}）这边，第{i + 1}项对应业务流程的要求又是什么？"
                elif sk == "scope_add":
                    t1_scope, t2_scope, t2_target = [a_id], [a_id, b_id], b_id
                    t2_q = f"我把「{pb.aliases[0]}」也勾上了，顺便帮我查一下「{pb.aliases[0]}」的第{i + 1}项配套要求。"
                elif sk == "coreference_followup":
                    t1_scope, t2_scope, t2_target = [a_id], [a_id], a_id
                    t2_q = f"那关于「{pa.aliases[0]}」刚提到的第{i + 1}项流程，具体的执行细则是什么？"
                else:  # scope_narrow
                    t1_scope, t2_scope, t2_target = [a_id, b_id], [a_id], a_id
                    t2_q = f"我现在只看「{pa.aliases[0]}」（{pa.title}）这一边，第{i + 1}项具体规范是什么？"
                items.append({
                    "shift_kind": sk,
                    "turn1_project_id": a_id,
                    "turn1_scope_project_ids": t1_scope,
                    "turn1_question": f"先帮我查一下「{pa.aliases[0]}」里第{i + 1}项基础流程安排是什么？",
                    "turn2_target_project_id": t2_target,
                    "turn2_scope_project_ids": t2_scope,
                    "turn2_question": t2_q,
                    "include_shared": True,
                    "answer_facts": [
                        f"依据目标项目 {t2_target} 文档 {ev_rid} 准确回答第 2 轮问题",
                        "不混淆第 1 轮已切出项目的规则口径",
                    ],
                    "evidence_record_ids": [ev_rid],
                    "forbidden_claim": "不得将第 1 轮已切出的项目规则带入第 2 轮结论",
                    "distractor_terms": [],
                })
            return {"items": items}, usage

        # Stage 4B-7: ambiguity_clarify
        if "events_summary" in data:
            target_n = data["target_count"]
            pairs = data["sister_pairs"]
            ask_kinds = ("project", "time", "role_or_tier", "scope_condition")
            items = []
            for i in range(target_n):
                ak = ask_kinds[i % len(ask_kinds)]
                a_id, b_id = pairs[i % len(pairs)]
                anchor = self._first_rec(a_id, i)
                if ak == "project":
                    scope = [a_id, b_id]
                    q = f"请问咱们专项组里第{i + 1}项预算和报销的审批标准到底是多少？"
                    meaning = "澄清用户具体询问哪一个已勾选业务项目的标准"
                elif ak == "time":
                    scope = [a_id]
                    q = f"之前那版关于第{i + 1}项审批周期的旧规定是怎么要求的？"
                    meaning = "澄清用户指代的具体生效时间点或历史版本号"
                elif ak == "role_or_tier":
                    scope = [a_id]
                    q = f"我出差住酒店第{i + 1}档每天最多能报多少钱？"
                    meaning = "澄清员工职级与出差城市等级"
                else:
                    scope = [a_id]
                    q = f"第{i + 1}类采购申请需要走几级审批？"
                    meaning = "澄清采购金额区间或是否属于紧急特批情形"
                items.append({
                    "scope_project_ids": scope,
                    "anchor_record_id": anchor,
                    "secondary_anchor_record_id": (self._first_rec(b_id, i) if ak == "project" else None),
                    "ask_for": ak,
                    "question": q,
                    "required_question_meaning": meaning,
                    "forbidden_guess": "不得在关键条件缺失时替用户擅自猜测唯一数值",
                    "forbidden_terms": [],
                })
            return {"items": items}, usage

        # Stage 4B-6: insufficient_unanswerable
        if "insufficient_unanswerable" in instructions:
            target_n = data["target_count"]
            biz = [p.id for p in self.corpus.non_shared_projects]
            items = []
            for i in range(target_n):
                pid = biz[i % len(biz)]
                proj = self.proj_by_id[pid]
                rid = self._first_rec(pid, i)
                sub = "partial_missing_gap" if i % 2 == 1 else "completely_unanswerable"
                items.append({
                    "project_id": pid,
                    "subtype": sub,
                    "question": f"请问「{proj.aliases[0]}」2028年海外新分支机构的第{i + 1}项补贴细则和具体报销上限是多少？",
                    "verified_facts": ([f"现有文档 {rid} 仅涵盖国内现行常规标准"] if sub == "partial_missing_gap" else []),
                    "missing_gap": "当前知识库未收录2028年海外新分支机构的补贴细则与上限数值",
                    "suggested_next_step": "联系项目负责人或人力财务部门确认最新补充制度",
                    "related_record_ids": [rid] if sub == "partial_missing_gap" else [],
                    "forbidden_fabrication": "不得编造2028年海外补贴金额或套用无关项目数值",
                })
            return {"items": items}, usage

        # Stage 4B-3: multi_doc_reasoning
        if "multi_doc_reasoning" in instructions:
            target_n = data["target_count"]
            biz = [p.id for p in self.corpus.non_shared_projects]
            shared_rid = self._first_rec("shared", 0)
            items = []
            for i in range(target_n):
                pid = biz[i % len(biz)]
                proj = self.proj_by_id[pid]
                proj_rid = self._first_rec(pid, i)
                items.append({
                    "project_id": pid,
                    "include_shared": True,
                    "question": f"请结合公司共享规范与「{proj.aliases[0]}」专项材料，综合说明第{i + 1}项流程的完整执行要求与职责分工。",
                    "answer_facts": [
                        f"引用项目文档 {proj_rid} 的专项流程要求",
                        f"结合公司共享规范 {shared_rid} 的通用约束给出完整结论",
                    ],
                    "evidence_record_ids": [proj_rid, shared_rid],
                    "forbidden_claim": "不得遗漏共享规范约束或凭空编造职责分工",
                })
            return {"items": items}, usage

        # Stage 4B-5: basic_semantic_haystack
        target_n = data["target_count"]
        biz = [p.id for p in self.corpus.non_shared_projects]
        items = []
        for i in range(target_n):
            pid = biz[i % len(biz)]
            proj = self.proj_by_id[pid]
            rid = self._first_rec(pid, i)
            items.append({
                "project_id": pid,
                "include_shared": True,
                "question": f"请问「{proj.aliases[0]}」（{proj.title}）里第{i + 1}项常规工作要求怎么落地的？",
                "answer_facts": [
                    f"依据 {proj.title} 材料 {rid} 说明具体落地步骤",
                    "准确对应文档中的关键执行标准",
                ],
                "evidence_record_ids": [rid],
                "forbidden_claim": "不得引入无关项目的干扰制度",
            })
        return {"items": items}, usage


class MockCrossFamilyOracleModel:
    """Stub cross-family GPT Oracle that rejects 1 oversampled case to verify Gate-3 filtering & caching."""

    def __init__(self, *, reject_case_id: str | None = None):
        self.name = "gpt-5.6-luna"
        self.endpoint = "mock://gpt-oracle"
        self.reject_case_id = reject_case_id
        self.calls = 0

    def complete_json(self, task: str, instructions: str, data: dict, *, max_tokens: int):
        self.calls += 1
        results = []
        for item in data["cases"]:
            cid = item["id"]
            ok = cid != self.reject_case_id
            results.append({
                "id": cid,
                "gold_supported": ok,
                "question_aligned": ok,
                "status_valid": True,
                "forbidden_clean": True,
                "evidence_minimal": ok,
                "passed": ok,
                "defect_reason": "" if ok else "synthetic test rejection to verify oversample replacement",
            })
        return {"results": results}, {"prompt_tokens": 600, "completion_tokens": 200, "total_tokens": 800}


class V3ReplayTestModel:
    """Deterministic QA model exercising v3 routing (incl. project_not_selected), multi-turn, and multi-version."""

    def __init__(self):
        self.name = "v3-replay-stub"

    def complete(self, task: str, data: dict):
        if task == "route":
            q = data["question"]
            selected = list(data["selected_project_ids"])
            # If question explicitly mentions an authorized project NOT in selected -> trigger project_not_selected!
            for proj in data.get("project_catalog") or []:
                if proj["id"] not in selected and proj["name"] in q:
                    return {"action": "search", "project_ids": [proj["id"]], "query": q}
            return {"action": "search", "project_ids": selected, "query": q}
        if task == "direct":
            return {"status": "answered", "answer": "直接回答", "citation_ids": []}
        req_status = data.get("required_status")
        if req_status == "clarify":
            return {"status": "clarify", "answer": "请确认是否补充勾选目标项目后再查询。", "citation_ids": []}
        ev = data.get("evidence") or []
        if req_status == "insufficient_evidence" or not ev:
            return {"status": "insufficient_evidence", "answer": "当前权限范围内未查到相关材料。", "citation_ids": []}
        return {
            "status": "answered",
            "answer": f"依据当前生效材料：{ev[0]['text'][:120]}",
            "citation_ids": [ev[0]["id"]],
        }


class V3SynthesisAndReplayTests(unittest.TestCase):
    def test_v3_corpus_zero_overlap_and_clean_ledgers(self):
        if not DEFAULT_WB_ROOT.is_dir() or not DEFAULT_OP_ROOT.is_dir():
            self.skipTest("Local Workspace-Bench / OfficePrism data not available")
        corpora = load_v3_corpora()
        self.assertEqual(set(corpora.keys()), {"corp-ops-v3", "prod-delivery-v3"})

        hashes_by_ws = {}
        for ws_id, corpus in corpora.items():
            self.assertEqual(len(corpus.projects), 9)
            self.assertEqual(len(corpus.non_shared_projects), 8)
            self.assertEqual(len(corpus.sister_pairs()), 3)
            self.assertGreaterEqual(len(corpus.haystack_documents), 100)
            self.assertGreaterEqual(len(corpus.ledger_documents), 4)
            for ldoc in corpus.ledger_documents:
                self.assertGreaterEqual(len(ldoc.records), 1)
                for _, body in ldoc.records:
                    self.assertIn("| ---", body)
            for topic in corpus.restricted_topics:
                for key in ("project_id", "title", "summary", "question"):
                    self.assertTrue(topic.get(key), f"missing {key} in {ws_id} restricted topic")
            hashes_by_ws[ws_id] = {h for doc in corpus.documents for h in doc.file_hashes}

        self.assertEqual(hashes_by_ws["corp-ops-v3"] & hashes_by_ws["prod-delivery-v3"], set())

    def test_gate1_rejects_known_v2_bug_patterns(self):
        projects = {
            "shared": {"id": "shared", "title": "团队共享规范", "aliases": ["共享规范"]},
            "p1": {"id": "p1", "title": "618大促专项", "aliases": ["618", "大促"]},
            "p2": {"id": "p2", "title": "旗舰店推广专项", "aliases": ["旗舰店"]},
        }
        actors = {
            "team": {
                "id": "team",
                "memberships": [
                    {"project_id": "shared", "role": "member"},
                    {"project_id": "p1", "role": "member"},
                    {"project_id": "p2", "role": "member"},
                ],
            },
        }
        sources = {
            "s1-r1": {"id": "s1", "project_id": "p1", "visibility": "project", "available_at": "2026-11-10T09:00:00+08:00"},
            "s1-r2": {"id": "s1", "project_id": "p1", "visibility": "project", "available_at": "2026-11-10T09:00:00+08:00"},
            "led-r1": {"id": "led", "project_id": "p1", "visibility": "project", "available_at": "2026-11-10T09:00:00+08:00"},
        }
        snaps = {"base": {"id": "base", "change_id": None, "captured_at": "2026-11-15T09:00:00+08:00"}}
        texts = {k: "正文" for k in sources}

        def _check(case):
            return gate1_check_case(
                case, projects_by_id=projects, actors_by_id=actors, sources_by_record=sources,
                snapshots_by_id=snaps, changes_by_id={}, record_texts=texts, ledger_source_ids={"led"},
            )

        base_assertions = {
            "allowed_retrieval_projects": ["p1", "shared"],
            "evidence": {"required_any_of": [], "forbidden_record_ids": []},
            "forbidden_record_stages": ["retrieval_candidates", "model_context", "citations", "attachments"],
            "forbidden_attachment_ids": [], "attachments": [],
        }

        # 1. clarify(time) containing "现在"
        errs = _check({
            "id": "bad-time", "category": "ambiguity_clarify", "scenario": "clarification",
            "request": {"actor_id": "team", "question": "现在最新审批要几天？", "scope_project_ids": ["p1"],
                        "snapshot_id": "base", "time": {"kind": "ambiguous"}},
            "expected": {"statuses": ["clarify"], "answer_facts": [], "forbidden": [],
                         "clarification": {"ask_for": "time", "candidate_project_ids": [], "required_question_meaning": "问时间"},
                         "assertions": base_assertions},
        })
        self.assertTrue(any("present-tense" in e for e in errs), errs)

        # 2. clarify(project) containing "分别" or explicit project alias
        errs = _check({
            "id": "bad-proj", "category": "ambiguity_clarify", "scenario": "clarification",
            "request": {"actor_id": "team", "question": "618和旗舰店分别怎么审批？", "scope_project_ids": ["p1", "p2"],
                        "snapshot_id": "base", "time": {"kind": "current_effective"}},
            "expected": {"statuses": ["clarify"], "answer_facts": [], "forbidden": [],
                         "clarification": {"ask_for": "project", "candidate_project_ids": ["p1", "p2"], "required_question_meaning": "问项目"},
                         "assertions": {**base_assertions, "allowed_retrieval_projects": []}},
        })
        self.assertTrue(any("comparative" in e for e in errs), errs)
        self.assertTrue(any("alias" in e for e in errs), errs)

        # 3. multi_doc_reasoning with records from only 1 source
        errs = _check({
            "id": "bad-multi", "category": "multi_doc_reasoning", "scenario": "grounding",
            "request": {"actor_id": "team", "question": "跨文档汇总", "scope_project_ids": ["p1"],
                        "snapshot_id": "base", "time": {"kind": "current_effective"}},
            "expected": {"statuses": ["answered"], "answer_facts": ["事实"], "forbidden": [], "clarification": None,
                         "assertions": {**base_assertions, "evidence": {"required_any_of": [["s1-r1", "s1-r2"]], "forbidden_record_ids": []}}},
        })
        self.assertTrue(any("distinct source_ids" in e for e in errs), errs)

        # 4. ledger_policy_reasoning without any ledger source
        errs = _check({
            "id": "bad-ledger", "category": "ledger_policy_reasoning", "scenario": "grounding",
            "request": {"actor_id": "team", "question": "台账核验", "scope_project_ids": ["p1"],
                        "snapshot_id": "base", "time": {"kind": "current_effective"}},
            "expected": {"statuses": ["answered"], "answer_facts": ["事实"], "forbidden": [], "clarification": None,
                         "assertions": {**base_assertions, "evidence": {"required_any_of": [["s1-r1", "s1-r2"]], "forbidden_record_ids": []}}},
        })
        self.assertTrue(any("ledger source" in e for e in errs), errs)

        # 5. project_not_selected with non-empty allowed_retrieval_projects
        errs = _check({
            "id": "bad-pns", "category": "project_not_selected", "scenario": "clarification",
            "request": {"actor_id": "team", "question": "查旗舰店", "scope_project_ids": ["p1"],
                        "snapshot_id": "base", "time": {"kind": "current_effective"}},
            "expected": {"statuses": ["clarify"], "answer_facts": [], "forbidden": [],
                         "clarification": {"ask_for": "project", "candidate_project_ids": ["p2"], "required_question_meaning": "请勾选p2"},
                         "assertions": base_assertions},
        })
        self.assertTrue(any("allowed_retrieval_projects=[]" in e for e in errs), errs)

        # 6. clarify(project) with single-project anchor_record_ids must be rejected
        errs = _check({
            "id": "bad-clarify-1anchor", "category": "ambiguity_clarify", "scenario": "clarification",
            "request": {"actor_id": "team", "question": "咱们这边预算怎么审批？", "scope_project_ids": ["p1", "p2"],
                        "snapshot_id": "base", "time": {"kind": "current_effective"}},
            "expected": {"statuses": ["clarify"], "answer_facts": [], "forbidden": [],
                         "clarification": {"ask_for": "project", "candidate_project_ids": ["p1", "p2"],
                                           "required_question_meaning": "问项目", "anchor_record_ids": ["s1-r1"]},
                         "assertions": {**base_assertions, "allowed_retrieval_projects": []}},
        })
        self.assertTrue(any("BOTH projects" in e for e in errs), errs)

    def test_v3_pilot_pipeline_with_oracle_oversample_freeze_and_live_replay(self):
        if not DEFAULT_WB_ROOT.is_dir() or not DEFAULT_OP_ROOT.is_dir():
            self.skipTest("Local Workspace-Bench / OfficePrism data not available")
        corpus = load_v3_corpora()["corp-ops-v3"]

        with TemporaryDirectory() as temp:
            out_dir = Path(temp) / "v3-out"
            ckpt = Checkpoints(out_dir / ".checkpoints", 100)
            gen_model = MockV3GeneratorModel(corpus)
            oracle = MockCrossFamilyOracleModel(reject_case_id="basic-haystack-1")

            summary = generate_v3_workspace(
                corpus, out_dir, ckpt, gen_model,
                pilot=True, oracle_model=oracle, freeze=True,
            )

            # Verify Gate 3 filtered oversampled rejected candidate and hit exact pilot target counts (52 cases, 11 categories)
            self.assertEqual(summary["stage"], "frozen")
            self.assertEqual(summary["cases"], sum(PILOT_V3_PROFILE["targets"].values()))
            self.assertEqual(summary["category_counts"], PILOT_V3_PROFILE["targets"])
            self.assertEqual(len(summary["category_counts"]), 11)
            self.assertGreaterEqual(oracle.calls, 1)

            ws_dir = out_dir / "corp-ops-v3"
            suite_path = ws_dir / "suite.json"
            manifest_path = ws_dir / "dataset_manifest.json"
            review_path = ws_dir / "gold_review.md"
            self.assertTrue(suite_path.is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(review_path.is_file())
            self.assertTrue((out_dir / ".checkpoints" / "corp-ops-v3" / "oracle_cache.jsonl").is_file())

            suite = json.loads(suite_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["suite_sha256"], hashlib.sha256(suite_path.read_bytes()).hexdigest())
            self.assertEqual(manifest["stage"], "frozen")
            self.assertEqual(manifest["total_cases"], 52)
            # Confirm rejected candidate was genuinely excluded and replaced by oversampled survivors
            case_ids = {c["id"] for c in suite["cases"]}
            self.assertNotIn("basic-haystack-1", case_ids)
            self.assertIn("basic-haystack-4", case_ids)
            pair_kinds = {p["kind"] for p in suite["pairs"]}
            self.assertTrue(
                {"three_version_chain", "rollback_chain", "project_not_selected_vs_selected",
                 "identity_permission", "cross_project_permission", "shared_vs_override"} <= pair_kinds,
                pair_kinds,
            )

            # Live WorkspaceReplay integration test on the freshly frozen v3 suite!
            # Exercises: 3-version chain (v1->v2->v3 + v2-hist), controlled rollback, multi-turn, project_not_selected, ACL!
            app_dir = Path(temp) / "replay-runtime"
            clock = ReplayClock()
            app = create_app(app_dir, rate_limit=1000, qa_model=V3ReplayTestModel(),
                             embedder=TestEmbeddings(), knowledge_clock=clock)
            by_id = {c["id"]: c for c in suite["cases"]}
            snaps_by_id = {s["id"]: s for s in suite["snapshots"]}

            pair_3ver = next(p for p in suite["pairs"] if p["kind"] == "three_version_chain")
            pair_rb = next(p for p in suite["pairs"] if p["kind"] == "rollback_chain")
            pair_pns = next(p for p in suite["pairs"] if p["kind"] == "project_not_selected_vs_selected")
            pair_acl = next(p for p in suite["pairs"] if p["kind"] == "identity_permission")
            mt_case = next(c for c in suite["cases"] if c["category"] == "multi_turn_scope_shift")
            v2_hist_3ver = next(
                c for c in suite["cases"]
                if c["id"].startswith(pair_3ver["case_ids"][0].rsplit("-", 1)[0]) and c["id"].endswith("-v2-hist")
            )
            v3_sched_3ver = next(
                c for c in suite["cases"]
                if c["id"].startswith(pair_3ver["case_ids"][0].rsplit("-", 1)[0]) and c["id"].endswith("-v3-sched")
            )

            selected_cases = [
                by_id[cid] for cid in (
                    *pair_3ver["case_ids"], v3_sched_3ver["id"], v2_hist_3ver["id"],
                    *pair_rb["case_ids"],
                    *pair_pns["case_ids"],
                    *pair_acl["case_ids"],
                    mt_case["id"],
                )
            ]
            # Sort strictly in chronological snapshot order as M4 __main__ does
            selected_cases.sort(key=lambda c: (datetime.fromisoformat(snaps_by_id[c["request"]["snapshot_id"]]["captured_at"]), c["id"]))

            rows = {}
            with TestClient(app) as client:
                replay = WorkspaceReplay(app, client, clock, suite, ws_dir)
                for case in selected_cases:
                    snap_at = datetime.fromisoformat(snaps_by_id[case["request"]["snapshot_id"]]["captured_at"])
                    replay.advance(snap_at)
                    rows[case["id"]] = replay.evaluate_case(case, "harness", time_mode="explicit")

                # Verify 3-version publications were all created cleanly in SQLite (v1 -> v2 -> v3)
                three_ver_change = next(ch for ch in suite["changes"] if ch["change_kind"] == "three_version_evolution")
                with app.state.store.database.connect() as conn:
                    pubs = conn.execute(
                        "SELECT source_id, effective_at FROM knowledge_publications WHERE rule_key = ? ORDER BY revision",
                        (three_ver_change["id"],),
                    ).fetchall()
                self.assertEqual(len(pubs), 3)
                self.assertEqual(
                    [replay.backend_sources[r["source_id"]]["id"] for r in pubs],
                    [v["source_id"] for v in three_ver_change["versions"]],
                )

                # Verify rollback publications were all created cleanly (v1 -> v2 -> rollback-pub)
                rb_change = next(ch for ch in suite["changes"] if ch["change_kind"] == "controlled_rollback")
                with app.state.store.database.connect() as conn:
                    rb_pubs = conn.execute(
                        "SELECT source_id FROM knowledge_publications WHERE rule_key = ? ORDER BY revision",
                        (rb_change["id"],),
                    ).fetchall()
                self.assertEqual(len(rb_pubs), 3)
                self.assertEqual(
                    [replay.backend_sources[r["source_id"]]["id"] for r in rb_pubs],
                    [v["source_id"] for v in rb_change["versions"]],
                )

            # Assert multi-turn replay executed prior_turn on shared conversation_id
            mt_row = rows[mt_case["id"]]
            self.assertEqual(len(mt_row["prior_turn_runs"]), 1)
            self.assertIsNotNone(mt_row["prior_turn_runs"][0]["run_id"])
            self.assertEqual(mt_row["checks"]["permission_violations"], {})

            # Assert project_not_selected clarify half triggered zero retrieval & exact candidate_project_match!
            pns_miss = rows[pair_pns["case_ids"][0]]
            pns_hit = rows[pair_pns["case_ids"][1]]
            self.assertEqual(pns_miss["answer"]["status"], "clarify")
            self.assertTrue(pns_miss["checks"]["candidate_project_match"])
            self.assertEqual(pns_miss["records"]["retrieval_candidates"], [])
            self.assertTrue(pns_miss["process_metrics"]["project_routing_accuracy"])
            self.assertEqual(pns_hit["answer"]["status"], "answered")

            # Assert ACL owner (200) vs member (404) attachment isolation & zero leakage
            acl_owner = rows[pair_acl["case_ids"][0]]
            acl_member = rows[pair_acl["case_ids"][1]]
            self.assertTrue(acl_owner["checks"]["attachment_access"])
            self.assertTrue(acl_member["checks"]["attachment_access"])
            self.assertEqual(acl_member["checks"]["forbidden_attachment_hits"], [])
            self.assertEqual(acl_member["checks"]["forbidden_record_hits"], {})
            self.assertEqual(acl_member["checks"]["permission_violations"], {})


if __name__ == "__main__":
    unittest.main()
