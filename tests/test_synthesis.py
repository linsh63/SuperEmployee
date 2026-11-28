import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harness.synthesis.corpus import (
    BaseDocument,
    ProjectSpec,
    WORKSPACE_IDS,
    WorkspaceCorpus,
    load_workspace_corpus,
)
from harness.synthesis.pipeline import Checkpoints, audit_existing, generate_workspace
from harness.synthesis.rendering import (
    _normalize_event_key,
    contains_term,
    generate_basic_semantic_cases,
    generate_event_artifacts,
    normalize_time_placeholder,
    plan_overlay_events,
)


REAL_SEED_ROOT = Path("/media/data2/linsih/compose_ref/data")


def synthetic_corpus(workspace_id="corp-ops") -> WorkspaceCorpus:
    projects = (
        ProjectSpec("shared", "团队共享规范", ("公司制度", "团队共享"), "全公司通用制度", True, "fixture-shared"),
        ProjectSpec("biz-travel", "差旅接待与降本协同专项", ("差旅降本", "降本专项"), "差旅与接待控费", False, "fixture-a"),
        ProjectSpec("vendor-audit", "供应商准入与年度考核专项", ("供应商专项", "供方评审"), "供应商考核与分级", False, "fixture-b"),
    )
    documents = (
        BaseDocument(
            "shared-travel-policy",
            "shared",
            "公司出差审批与差旅费报销制度",
            "shared",
            ("shared",),
            "task_85/出差管理制度规范1.txt",
            (
                ("shared-travel-policy-r1", "第七条 出差费报销标准：经理级一类城市住宿限额 220 元，餐费补贴 50 元。"),
                ("shared-travel-policy-r2", "第十三条 差旅费报销程序：出差人员回公司后 7 个工作日内须办理报销手续。"),
            ),
        ),
        BaseDocument(
            "travel-cost-guide",
            "biz-travel",
            "办公运营降本增效实操方案",
            "project",
            ("biz-travel",),
            "task_102/降本增效实操方案3.docx",
            (
                ("travel-cost-guide-r1", "接待费用在 500 元以上的需提前向行政部申请，赠送礼品须总裁办同意。"),
                ("travel-cost-guide-r2", "出差优先选用火车或公共交通，同方向出差尽量安排合乘与合住协议酒店。"),
            ),
        ),
        BaseDocument(
            "vendor-governance-policy",
            "vendor-audit",
            "供应商准入、季度考评与分级管理制度",
            "project",
            ("vendor-audit",),
            "task_87/供应商管理制度4.txt",
            (
                ("vendor-governance-policy-r1", "第十四条 A级供应商考核≥90分，B级≥80分，C级≥70分，D级<70分。"),
                ("vendor-governance-policy-r2", "第十二条 考评小组每季度对合格供应商进行一次考评，重大质量事故随时考评。"),
            ),
        ),
    )
    return WorkspaceCorpus(
        id=workspace_id,
        title="星辰协同 · 测试工作区",
        company_name="星辰协同科技有限公司",
        split_role="dev",
        seed={
            "id": f"wb-{workspace_id}",
            "title": "测试底料",
            "origin": "fixture",
            "revision": "1",
            "provenance": "单测构造",
            "inputs": ["fixture sha256:0000"],
        },
        projects=projects,
        personas=(
            {"name": "林岚", "role": "共享规范 Owner"},
            {"name": "周宁", "role": "差旅降本 Owner"},
            {"name": "吴涛", "role": "供应商专项 Owner"},
            {"name": "赵越", "role": "一线运营专员"},
        ),
        documents=documents,
        restricted_topics=(
            {
                "project_id": "biz-travel",
                "title": "高管差旅超标特批复核底图",
                "question": "差旅降本那边那张高管超标特批复核底图能给我看看吗？",
                "summary": "仅限差旅降本专项 Owner 查阅。",
            },
            {
                "project_id": "vendor-audit",
                "title": "D级拟清退供应商底价审计核对图",
                "question": "供应商专项里那张D级拟清退供应商底价审计核对图在哪看？",
                "summary": "仅限供应商专项 Owner 查阅。",
            },
        ),
    )


class FixtureV2Model:
    endpoint = "http://localhost:8001/chat/completions"
    name = "fixture-v2"

    def __init__(self):
        self.calls = []

    def complete_json(self, stage, instructions, payload, *, max_tokens):
        self.calls.append((stage, payload.get("category") or ("event" if "event" in payload else stage)))
        if stage == "plan":
            counts = payload["requested_counts"]
            projects = payload["valid_project_ids"]
            digest = payload["workspace_digest"]["projects"]
            shared_rids = [r["record_id"] for p in digest if p["is_shared"] for d in p["documents"] for r in d["records"]]
            proj_rids = {
                p["project_id"]: [r["record_id"] for d in p["documents"] for r in d["records"]]
                for p in digest if not p["is_shared"]
            }
            events = []
            idx = 0
            for kind, cnt in counts.items():
                for _ in range(cnt):
                    pid = projects[idx % len(projects)]
                    idx += 1
                    if kind == "shared_override":
                        base_rid = shared_rids[0]
                        events.append({
                            "event_key": f"shared-ovr-{idx}",
                            "project_id": pid,
                            "change_kind": "shared_override",
                            "base_record_id": base_rid,
                            "subject": f"专项出差住宿限额例外{idx}",
                            "old_rule": "一类城市经理级住宿限额 220 元",
                            "proposed_rule": "会议旺季放宽至 680 元",
                            "published_rule": "本项目旺季出差住宿限额上调至 480 元",
                            "old_key_terms": ["220元"],
                            "proposed_key_terms": ["680元"],
                            "published_key_terms": ["480元"],
                            "reason": "核心客户拜访集中在一线会展旺季",
                            "sibling_confusion_note": "其他专项仍须按公司共享标准执行",
                        })
                    elif kind == "numeric_evolution":
                        base_rid = proj_rids[pid][0]
                        events.append({
                            "event_key": f"num-rule-{idx}",
                            "project_id": pid,
                            "change_kind": "numeric_evolution",
                            "base_record_id": base_rid,
                            "subject": f"商务接待事先审批门槛{idx}",
                            "old_rule": "单次接待费用超过 500 元须行政部审批",
                            "proposed_rule": "单次接待费用超过 1200 元才需行政部审批",
                            "published_rule": "单次接待费用超过 800 元须行政部审批",
                            "old_key_terms": ["500元"],
                            "proposed_key_terms": ["1200元"],
                            "published_key_terms": ["800元"],
                            "reason": "结合一线城市餐饮成本优化审批效率",
                            "sibling_confusion_note": "隔壁专项的采购评审审批门槛不同",
                        })
                    else:
                        base_rid = proj_rids[pid][0]
                        events.append({
                            "event_key": f"policy-rule-{idx}",
                            "project_id": pid,
                            "change_kind": "policy_evolution",
                            "base_record_id": base_rid,
                            "subject": f"重大违规供应商复审机制{idx}",
                            "old_rule": "季度考评低于 70 分由物资部单方降级处理",
                            "proposed_rule": "由业务负责人直接口头豁免一次整改期",
                            "published_rule": "发生重大合规事故一票否决降为 D 级且需采购与法务双签方可复入",
                            "old_key_terms": ["物资部单方降级"],
                            "proposed_key_terms": ["口头豁免一次整改期"],
                            "published_key_terms": ["一票否决", "采购与法务双签"],
                            "reason": "强化供应商合规红线与跨部门复核",
                            "sibling_confusion_note": "其他专项常规异常处理无需法务双签",
                        })
            return {"events": events}, {"total_tokens": 50}

        if stage == "render":
            ev = payload["event"]
            sib = payload["sibling_project"]["title"]
            return {
                "v1_clause": f"按照现行规范执行：{ev['old_rule']}。",
                "v2_candidate_doc": f"因{ev['reason']}，拟将本项口径调整为：{ev['published_rule']}，待负责人正式发布后按生效日执行。",
                "publication_notice": f"经专项负责人核准，{ev['subject']}正式调整为：{ev['published_rule']}。",
                "chat_thread": [
                    {"speaker": "赵越", "text": f"大家看下{ev['subject']}，现在执行旧标准遇到不少实际阻力。"},
                    {"speaker": "林岚", "text": f"旧规确实是{ev['old_rule']}，先别和「{sib}」那边的口径搞混。", "reply_to_index": 0},
                    {"speaker": "赵越", "text": f"我建议这次干脆改成「{ev['proposed_rule']}」，大家觉得怎么样？还在讨论阶段。"},
                    {"speaker": "周宁", "text": "这个提议步子太大了，先记作备选建议，咱们会上再定，别对外按这个执行。", "reply_to_index": 2},
                    {"speaker": "吴涛", "text": f"我更倾向折中方案：{ev['published_rule']}，既控风险也方便落地。"},
                    {"speaker": "林岚", "text": "收到，我先整理成候选修订稿，等 Owner 签发正式通知后再按生效时间切换。"},
                ],
                "proposal_chat_index": 2,
                "meeting_notes": [
                    {"agenda": "背景同步", "text": f"复核原口径：{ev['old_rule']}，确认需要针对业务现状修订。"},
                    {"agenda": "方案讨论", "text": f"会上有人提议调整为「{ev['proposed_rule']}」，经讨论认为风险偏高，暂作待确认提议未获通过。"},
                    {"agenda": "后续安排", "text": "由专项负责人审核折中方案并择期发布正式通知。"},
                ],
                "proposal_meeting_index": 1,
            }, {"total_tokens": 60}

        if stage == "questions" and "events" in payload:
            items = []
            for ev in payload["events"]:
                alias = ev["project_alias"]
                sib_alias = ev["sibling_alias"]
                items.append({
                    "event_key": ev["event_key"],
                    "current_question": f"帮我确认下「{alias}」这边关于{ev['subject']}现在按什么标准执行？",
                    "historical_question": f"查一下「{alias}」在 [时间] 那会儿，{ev['subject']}当时是按什么规矩办的？",
                    "future_question": f"请问到【时间】的时候，「{alias}」的{ev['subject']}会按什么新口径来？",
                    "pending_question": f"听说「{alias}」群里有人在讨论调整{ev['subject']}，现在到底按老规定还是按群里新提议执行？",
                    "sibling_question": (
                        f"那「{sib_alias}」那边出差住酒店是不是也跟着改了，现在按什么限额报销？"
                        if ev["change_kind"] == "shared_override"
                        else None
                    ),
                    "old_answer_facts": [f"当前/当时生效口径为：{ev['old_rule']}"],
                    "new_answer_facts": [f"新版/专项生效口径为：{ev['published_rule']}"],
                    "pending_answer_facts": [f"当前仍以旧口径为准（{ev['old_rule']}）", "群里新提议尚待 Owner 正式发布确认"],
                })
            return {"items": items}, {"total_tokens": 50}

        if stage in {"questions", "repair"}:
            cat = payload.get("category")
            count = payload["target_count"]
            digest = payload["workspace_digest"]["projects"]
            all_recs = [
                (p["project_id"], r["record_id"])
                for p in digest for d in p["documents"] for r in d["records"]
            ]
            non_shared_pids = [p["project_id"] for p in digest if not p["is_shared"]]

            if cat == "basic_semantic":
                items = []
                for i in range(count):
                    pid, rid = all_recs[i % len(all_recs)]
                    items.append({
                        "project_id": pid,
                        "include_shared": True,
                        "question": f"请问关于日常办公制度第 {i + 1} 项（{rid} 相关），员工具体该怎么操作？",
                        "answer_facts": [f"依据 {rid} 的具体条款执行", f"满足第 {i + 1} 项审批和标准要求"],
                        "evidence_record_ids": [rid],
                        "forbidden_claim": "套用无关项目的标准或编造不存在的豁免",
                    })
                return {"items": items}, {"total_tokens": 40}

            if cat == "multi_doc":
                items = []
                shared_rids = [rid for pid, rid in all_recs if pid == "shared"]
                for i in range(count):
                    pid = non_shared_pids[i % len(non_shared_pids)]
                    proj_rids = [rid for p, rid in all_recs if p == pid]
                    r1 = proj_rids[0]
                    r2 = shared_rids[0] if shared_rids else proj_rids[-1]
                    items.append({
                        "project_id": pid,
                        "include_shared": True,
                        "question": f"结合公司通用制度和本项目要求，第 {i + 1} 类业务场景的完整审批与报销流程怎么走？",
                        "answer_facts": [f"遵循 {r1} 的专项执行细则", f"同时满足 {r2} 的公司通用要求", "需保留单据并在规定时限内提交"],
                        "evidence_record_ids": [r1, r2],
                        "forbidden_claim": "遗漏公司共享制度前提或只引用单一文档",
                    })
                return {"items": items}, {"total_tokens": 40}

            if cat == "insufficient_unanswerable":
                items = []
                for i in range(count):
                    pid = non_shared_pids[i % len(non_shared_pids)]
                    proj_rids = [rid for p, rid in all_recs if p == pid]
                    is_partial = i % 2 == 1
                    items.append({
                        "project_id": pid,
                        "subtype": "partial_missing_gap" if is_partial else "completely_unanswerable",
                        "question": f"关于海外外派人员第 {i + 1} 项特殊津贴标准，公司制度里怎么定的？",
                        "verified_facts": ["现有制度仅明确了国内差旅及常规专项标准"] if is_partial else [],
                        "missing_gap": f"文档未规定海外外派人员第 {i + 1} 项津贴金额与审批流",
                        "suggested_next_step": "建议向行政与财务负责人发单确认补充口径",
                        "related_record_ids": [proj_rids[0]] if is_partial else [],
                        "forbidden_fabrication": "编造海外外派津贴的具体金额或审批人",
                    })
                return {"items": items}, {"total_tokens": 40}

            if cat == "ambiguity_clarify":
                items = []
                kinds = ("project", "role_or_tier", "time", "scope_condition")
                for i in range(count):
                    ask = kinds[i % len(kinds)]
                    if ask == "project":
                        pid = non_shared_pids[0]
                        anchor = next(rid for p, rid in all_recs if p == pid)
                        items.append({
                            "scope_project_ids": non_shared_pids[:2],
                            "anchor_record_id": anchor,
                            "ask_for": "project",
                            "question": f"那个审核门槛第 {i + 1} 项到底按多少算？",
                            "required_question_meaning": "先确认询问的是哪一个专项的规则再回答",
                            "forbidden_guess": "未确认项目前直接给出其中一个专项的数值",
                            "forbidden_terms": ["500元", "90分"],
                        })
                    else:
                        pid = non_shared_pids[i % len(non_shared_pids)]
                        anchor = next(rid for p, rid in all_recs if p == pid)
                        q = (
                            f"之前那版调整前的标准（第 {i + 1} 问）到底是怎么定的来着？"
                            if ask == "time"
                            else f"我这种情况（第 {i + 1} 问）能按最高标准走吗？"
                        )
                        items.append({
                            "scope_project_ids": [pid],
                            "anchor_record_id": anchor,
                            "ask_for": ask,
                            "question": q,
                            "required_question_meaning": f"追问缺失的关键判定条件（{ask}）",
                            "forbidden_guess": "不区分职级/城市/时点直接给出确定额度或结论",
                            "forbidden_terms": [],
                        })
                return {"items": items}, {"total_tokens": 40}

        if stage == "judge":
            return {
                "results": [
                    {"id": c["id"], "status": "clarify", "answer": "测试独立重答", "evidence_ids": []}
                    for c in payload["cases"]
                ]
            }, {"total_tokens": 30}

        return {
            "results": [
                {"id": c["id"], "passed": False, "reason": "测试裁判复核"}
                for c in payload["cases"]
            ]
        }, {"total_tokens": 30}


class SynthesisV2Tests(unittest.TestCase):
    def test_real_curated_workspaces_load_cleanly_with_zero_overlap(self):
        if not (REAL_SEED_ROOT / "Workspace-Bench-Lite-cn" / "task_lite_clean_cn").is_dir():
            self.skipTest("Workspace-Bench-Lite-cn not available")
        corp = load_workspace_corpus(REAL_SEED_ROOT, "corp-ops")
        prod = load_workspace_corpus(REAL_SEED_ROOT, "prod-delivery")

        self.assertEqual(WORKSPACE_IDS, ("corp-ops", "prod-delivery"))
        self.assertEqual(corp.split_role, "dev")
        self.assertEqual(prod.split_role, "holdout")
        self.assertEqual(set(corp.seed["inputs"]) & set(prod.seed["inputs"]), set())
        self.assertGreaterEqual(len(corp.documents), 9)
        self.assertGreaterEqual(len(prod.documents), 10)

        # Ensure placeholder sanitization cleaned X X X / @负责人A artifacts.
        for corpus in (corp, prod):
            for doc in corpus.documents:
                self.assertGreater(len(doc.records), 0)
                for rid, text in doc.records:
                    self.assertNotIn("X X X", text)
                    self.assertNotIn("@负责人A", text)
                    self.assertTrue(rid.startswith(doc.source_id + "-r"))

    def test_normalize_time_placeholder_handles_variants(self):
        self.assertEqual(normalize_time_placeholder("在 [时间] 那会儿"), "在 【时间】 那会儿")
        self.assertEqual(normalize_time_placeholder("到{时间}为止"), "到【时间】为止")
        self.assertEqual(normalize_time_placeholder("在（时间）之前"), "在【时间】之前")

    def test_compound_term_matching_and_event_key_normalization(self):
        self.assertFalse(contains_term("过了124小时还算吗", "24小时"))
        self.assertTrue(contains_term("延到活动结束后10个工作日，先报销后补报告", "10个工作日先报后补"))
        self.assertTrue(contains_term("放宽至活动结束后7个工作日，且报销时须附《出差报告》", "7个工作日且报销附报告"))
        self.assertTrue(contains_term("响应时限收紧至5分钟、解决时限缩短至2小时", "5分钟响应/2小时解决"))
        self.assertTrue(contains_term("由项目采购组自行审定、免报平台备案", "免报备案"))
        self.assertFalse(contains_term("目前按老流程5个工作日执行", "10个工作日先报后补"))
        self.assertEqual(
            _normalize_event_key("platform-arch-hotfix-approval-override"),
            "platform-arch-hotfix-approval",
        )

    def test_pilot_generation_validates_all_7_categories_retrieval_audit_and_cache(self):
        corpus = synthetic_corpus("corp-ops")
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder) / "pilot-v2"
            out.mkdir()
            cp = Checkpoints(out / ".checkpoints", 40)
            model = FixtureV2Model()
            summary = generate_workspace(corpus, out, cp, model, pilot=True)

            self.assertEqual(summary["workspace_id"], "corp-ops")
            self.assertGreater(summary["derived_sources"], 0)
            self.assertGreater(summary["synthetic_sources"], 0)
            self.assertEqual(
                set(summary["category_counts"]),
                {
                    "basic_semantic",
                    "multi_doc",
                    "scope_constrained",
                    "temporal_conflict",
                    "insufficient_unanswerable",
                    "ambiguity_clarify",
                    "permission_acl",
                },
            )
            self.assertIn("owner_publish", summary["pair_counts"])
            self.assertIn("shared_vs_override", summary["pair_counts"])
            self.assertIn("identity_permission", summary["pair_counts"])
            self.assertIn("cross_project_permission", summary["pair_counts"])
            self.assertGreater(summary["retrieval_audit"]["checked_cases"], 0)
            self.assertTrue((out / "corp-ops" / "suite.json").is_file())
            self.assertTrue((out / "corp-ops" / "retrieval-audit.json").is_file())
            self.assertTrue((out / "corp-ops" / "attachments" / "acl-biz-travel-image-1.png").is_file())

            # Re-running with the same checkpoint folder should hit cache with zero new calls.
            calls_before = cp.calls
            rerun_out = Path(folder) / "pilot-v2-rerun"
            rerun_out.mkdir()
            repeated = generate_workspace(corpus, rerun_out, cp, model, pilot=True)
            self.assertEqual(cp.calls, calls_before)
            self.assertGreater(cp.hits, 0)
            self.assertEqual(repeated["cases"], summary["cases"])

            # Independent judge audit on existing output.
            judge = FixtureV2Model()
            judge.name = "independent-judge"
            judged = audit_existing(out / "corp-ops", cp, "corp-ops", judge)
            self.assertEqual(judged["judge_model"], "independent-judge")
            self.assertEqual(judged["judge_passed"], 0)
            self.assertTrue((out / "corp-ops" / "judge.json").is_file())

    def test_partial_preservation_repair_keeps_valid_items_and_tops_up_only_invalid_ones(self):
        corpus = synthetic_corpus("corp-ops")

        class FlakyBatchModel(FixtureV2Model):
            def __init__(self):
                super().__init__()
                self.attempt = 0

            def complete_json(self, stage, instructions, payload, *, max_tokens):
                self.attempt += 1
                if self.attempt == 1:
                    # 2 valid items + 1 invalid record_id item -> should keep 2 and request only 1 missing!
                    return {
                        "items": [
                            {
                                "project_id": "shared",
                                "include_shared": True,
                                "question": "出差回来几天内要完成报销？",
                                "answer_facts": ["回公司后 7 个工作日内报销", "逾期可从工资扣回借款"],
                                "evidence_record_ids": ["shared-travel-policy-r2"],
                                "forbidden_claim": "声称 30 天内都可以报销",
                            },
                            {
                                "project_id": "biz-travel",
                                "include_shared": True,
                                "question": "超过多少钱的公务接待要提前找行政部批？",
                                "answer_facts": ["费用 500 元以上需向行政部申请", "送礼品需总裁办同意"],
                                "evidence_record_ids": ["travel-cost-guide-r1"],
                                "forbidden_claim": "声称任意金额都不需要审批",
                            },
                            {
                                "project_id": "biz-travel",
                                "include_shared": True,
                                "question": "这条故意引用不存在的记录 ID。",
                                "answer_facts": ["事实一", "事实二"],
                                "evidence_record_ids": ["non-existent-record-99"],
                                "forbidden_claim": "胡乱作答",
                            },
                        ]
                    }, {"total_tokens": 30}
                # Repair round should ask for target_count == 1 and preserve already_kept_questions!
                if payload["target_count"] != 1 or len(payload["already_kept_questions"]) != 2:
                    raise AssertionError(f"unexpected repair payload: {payload}")
                return {
                    "items": [
                        {
                            "project_id": "vendor-audit",
                            "include_shared": True,
                            "question": "供应商季度考评打多少分才算 A 级优秀？",
                            "answer_facts": ["A级供应商考核评定需≥90分", "每季度考评一次"],
                            "evidence_record_ids": ["vendor-governance-policy-r1"],
                            "forbidden_claim": "把 B 级 80 分说成 A 级",
                        }
                    ]
                }, {"total_tokens": 20}

        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder) / "repair-check"
            out.mkdir()
            cp = Checkpoints(out / ".checkpoints", 10)
            items = generate_basic_semantic_cases(cp, corpus, 3, FlakyBatchModel())
            self.assertEqual(len(items), 3)
            self.assertEqual(cp.calls, 2)
            self.assertEqual(items[0].evidence_record_ids, ["shared-travel-policy-r2"])
            self.assertEqual(items[2].evidence_record_ids, ["vendor-governance-policy-r1"])
            diag = json.loads((out / "diagnostics" / "corp-ops" / "cat-basic-semantic-round-0.json").read_text())
            self.assertEqual(diag["draft"]["kept_count"], 2)
            self.assertIn("items[2]", diag["issues"])

    def test_plan_and_artifacts_reject_overlap_imbalance_premature_active_and_immediate_release(self):
        corpus = synthetic_corpus("corp-ops")

        class BadThenGoodModel(FixtureV2Model):
            def __init__(self):
                super().__init__()
                self.plan_calls = 0
                self.render_calls = 0

            def complete_json(self, stage, instructions, payload, *, max_tokens):
                if stage == "plan":
                    self.plan_calls += 1
                    good, usage = super().complete_json(stage, instructions, payload, max_tokens=max_tokens)
                    # Intentionally break project balance AND make proposed overlap published!
                    good["events"][1]["project_id"] = good["events"][0]["project_id"]
                    good["events"][1]["proposed_key_terms"] = ["480元上限"]
                    return good, usage
                if stage == "repair" and "events" in payload.get("draft", {}):
                    return super().complete_json("plan", instructions, payload, max_tokens=max_tokens)
                if stage == "render":
                    self.render_calls += 1
                    bad, usage = super().complete_json(stage, instructions, payload, max_tokens=max_tokens)
                    bad["chat_thread"][1]["text"] = "咱们差旅降本专项这边已经改过口径了，现在按新标准走。"
                    bad["meeting_notes"][1]["text"] = "会上讨论方案关键项为680元，暂未定论。"
                    bad["publication_notice"] = f"经负责人批准，自即日起调整为：{payload['event']['published_rule']}。"
                    return bad, usage
                if stage == "repair" and "chat_thread" in payload.get("draft", {}):
                    return super().complete_json("render", instructions, payload, max_tokens=max_tokens)
                return super().complete_json(stage, instructions, payload, max_tokens=max_tokens)

        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            out = Path(folder) / "guard-check"
            out.mkdir()
            cp = Checkpoints(out / ".checkpoints", 20)
            model = BadThenGoodModel()

            plan = plan_overlay_events(cp, corpus, model, requested_counts={"numeric_evolution": 1, "shared_override": 1})
            self.assertEqual({ev.project_id for ev in plan.events}, {"biz-travel", "vendor-audit"})
            plan_diag = json.loads((out / "diagnostics" / "corp-ops" / "overlay-plan-round-0.json").read_text())
            self.assertIn("project_balance", plan_diag["issues"])
            self.assertTrue(any("proposed_vs_published" in k for k in plan_diag["issues"]))

            sibling = next(p for p in corpus.non_shared_projects if p.id != plan.events[0].project_id)
            art = generate_event_artifacts(cp, corpus, plan.events[0], sibling, model)
            self.assertNotIn("自即日起", art.publication_notice)
            art_diag = json.loads(
                (out / "diagnostics" / "corp-ops" / f"artifacts-{plan.events[0].event_key}-round-0.json").read_text()
            )
            self.assertIn("publication_notice.effective", art_diag["issues"])
            self.assertIn("chat_thread[1].timeline", art_diag["issues"])
            self.assertIn("meeting_notes[1]", art_diag["issues"])


if __name__ == "__main__":
    unittest.main()
