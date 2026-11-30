"""Read-only synthesis checks. Model text in this file is a test double, never corpus input."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.m5_mixed.contract import load_dataset
from harness.synthesis.v3.corpus import V3BaseDocument, V3ProjectSpec, V3WorkspaceCorpus
from harness.synthesis.v4_mixed.__main__ import _plan, _output_path
from harness.synthesis.v4_mixed.checkpoints import CallBudgetExceeded, Checkpoints
from harness.synthesis.v4_mixed.pipeline import AuditRejected, generate_dataset
from harness.synthesis.v4_mixed.profiles import ChainBudget, FULL_PROFILE, MARKETING, profile_counts


class V4ProfileTests(unittest.TestCase):
    def test_locked_profile_totals_and_disjoint_chain_splits(self):
        self.assertEqual(profile_counts(FULL_PROFILE), {
            "chains": 10,
            "meetings": 22,
            "documents": 12,
            "chats": 4,
            "chat_messages": 360,
            "write_checkpoints": 80,
            "qa_checkpoints": 70,
            "dev_checkpoints": 110,
            "holdout_checkpoints": 40,
        })
        self.assertEqual(len({chain.id for chain in FULL_PROFILE}), len(FULL_PROFILE))

    def test_v3_frozen_directory_is_not_a_v4_target(self):
        frozen = ".local/synthesis/zh-enterprise-v3-max"
        with self.assertRaisesRegex(ValueError, "separate from the frozen v3"):
            _output_path(Path(frozen) / "v4")


def mock_public_corpus():
    projects = ("shared", "campaign-618", "campaign-flagship", "biz-travel", "admin-assets")
    catalog = tuple(V3ProjectSpec(pid, f"项目名 {n}", (), "范围", pid == "shared", None, "")
                    for n, pid in enumerate(projects))
    docs = tuple(
        V3BaseDocument(f"seed-{pid}-{n}", pid, f"来源 {n}", "project", (), f"ref/{n}", "derived",
                       "core", ((f"seed-{pid}-{n}-p1", "真实公开底稿的替身"),), (f"sha-{pid}-{n}",))
        for pid in projects for n in range(10)
    )
    return V3WorkspaceCorpus("mock", "替身空间", "测试团队", "dev", {}, catalog, (), docs, (), ())


class Author:
    name = "mock-author"
    endpoint = "mock://author"

    def __init__(self):
        self.calls = []
        self.prior_context = []
        self.repairs = []

    def complete_json(self, stage, prompt, payload, *, max_tokens):
        self.calls.append(stage)
        if "oracle_repair_reason" in payload:
            self.repairs.append(payload["oracle_repair_reason"])
        if stage == "plan":
            output = {"storylines": [{
                "project_id": row["id"], "anchor_id": payload["anchors"][row["id"]]["anchor_id"],
                "subject": "流程改进", "baseline": "现行标准", "proposal": "讨论意见", "change": "不同口径",
            } for row in payload["projects"] if row["id"] != "shared"], "shared_context": "共同背景"}
        elif stage == "render":
            self.prior_context.append(payload["earlier_changes"])
            output = {"records": [{"id": row["id"],
                                   "text": f"这是模拟模型撰写的段落，唯一编号为 {row['at']}。"}
                                  for row in payload["slots"]]}
            if payload["need_title"]:
                output["title"] = "测试材料"
        elif stage == "questions":
            cases = []
            for slot in payload["slots"]:
                required = slot["mandatory_record_ids"]
                records = {row["id"]: row for row in slot["records"]}
                cases.append({
                    "id": slot["id"], "question": f"问题编号 {len(self.calls)}-{len(cases)}，这次怎么安排？",
                    "answer_facts": [{"record_id": key, "claim": f"内容 {n}", "quote": records[key]["text"][:16]}
                                     for n, key in enumerate(required)],
                    "required_any_of": [required] if required else [], "ambiguity_record_ids": slot["ambiguity_record_ids"],
                    "forbidden_facts": ["尽早取消"],
                })
            output = {"questions": cases}
        else:
            raise AssertionError(f"unexpected author stage {stage}")
        return output, {"total_tokens": 3}


class Oracle:
    name = "mock-oracle"
    endpoint = "mock://independent"

    def __init__(self, accept=True):
        self.accept = accept
        self.calls = 0

    def complete_json(self, stage, prompt, payload, *, max_tokens):
        self.calls += 1
        return {"items": [{
            "id": row["id"], "supported": self.accept, "independently_agrees": self.accept,
            "reason": "独立核对",
        } for row in payload["items"]]}, {"total_tokens": 5}


class V4PipelineTests(unittest.TestCase):
    profile = (
        ChainBudget("test-01", "dev", MARKETING, 2, 1, 1, 5, 7, chat_messages=10),
        ChainBudget("test-02", "holdout", MARKETING, 2, 1, 0, 5, 5),
    )

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.target = self.root / "corpus"
        self.cache = self.root / "cache"
        self.model = Author()
        self.oracle = Oracle()
        self.seed = mock_public_corpus()

    def generate(self, cap=120):
        with redirect_stdout(StringIO()):
            return generate_dataset(self.seed, self.target, Checkpoints(self.cache, cap), self.model, self.oracle,
                                    generator_family="author", reviewer_family="oracle", workers=2,
                                    profile=self.profile)

    def test_offline_plan_tracks_exact_allocations_and_separate_delivery_count(self):
        plan = _plan(self.seed, self.target)
        self.assertEqual(plan["profile"]["answer_checkpoints"], 60)
        self.assertEqual(plan["profile"]["delivery_checkpoints"], 10)
        self.assertEqual(sum(plan["checkpoint_categories"]["dev"].values()), 110)
        self.assertEqual(sum(plan["checkpoint_categories"]["holdout"].values()), 40)
        self.assertFalse(self.target.exists())

    def test_full_small_pipeline_freezes_validated_model_output_and_group_acl(self):
        manifest = self.generate()
        self.assertEqual(set(self.model.calls), {"plan", "render", "questions"})
        self.assertGreater(self.oracle.calls, 0)
        self.assertTrue(any(self.model.prior_context))
        dev, gold, frozen = load_dataset(self.target, "dev")
        self.assertEqual(manifest, frozen)
        self.assertEqual(Counter(p["kind"] for p in dev["checkpoints"]), {"write": 5, "qa": 6, "delivery": 1})
        records = {r["id"]: c for c in dev["containers"] for r in c["records"]}
        qa = next(row for row in dev["checkpoints"] if row["category"] == "group_sensitive_question")
        labels = next(row for row in gold["checkpoints"] if row["id"] == qa["id"])
        evidence = records[labels["required_any_of"][0][0]]
        public_room = next(row for row in dev["containers"] if row["id"] == qa["container_id"])
        self.assertNotIn("marketing-intern", evidence["reader_ids"])
        self.assertIn("marketing-intern", public_room["reader_ids"])
        runtime_json = (self.target / "dev/runtime.json").read_text()
        self.assertNotIn("forbidden_record_ids", runtime_json)
        self.assertNotIn("classification", runtime_json)
        for split in ("dev", "holdout"):
            load_dataset(self.target, split)
        with self.assertRaises(FileExistsError):
            self.generate()

    def test_resumes_committed_model_stages_after_the_call_cap(self):
        with self.assertRaises(CallBudgetExceeded):
            self.generate(cap=2)
        self.assertFalse(self.target.exists())
        written = list(self.cache.glob("*/*.json"))
        self.assertGreaterEqual(len(written), 1)
        manifest = self.generate()
        self.assertGreaterEqual(manifest["generation"]["cached_calls"], 1)

    def test_cross_family_rejection_never_freezes(self):
        self.oracle.accept = False
        with self.assertRaisesRegex(AuditRejected, "独立核对"):
            self.generate()
        self.assertTrue(any("独立核对" in reason for reason in self.model.repairs))
        self.assertFalse(self.target.exists())

    def test_oracle_rejection_does_not_deadlock_resume_and_reuses_repaired_approval(self):
        self.oracle.accept = False
        with self.assertRaisesRegex(AuditRejected, "独立核对"):
            self.generate()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.cache.glob("*/*.json")), [])

        reject_once = {"done": False}
        original = self.oracle.complete_json

        def reject_first_then_accept(stage, prompt, payload, *, max_tokens):
            if not reject_once["done"]:
                reject_once["done"] = True
                self.oracle.accept = False
                return original(stage, prompt, payload, max_tokens=max_tokens)
            self.oracle.accept = True
            return original(stage, prompt, payload, max_tokens=max_tokens)

        with patch.object(self.oracle, "complete_json", side_effect=reject_first_then_accept):
            manifest = self.generate()
        self.assertTrue(self.target.is_dir())
        self.assertGreaterEqual(manifest["generation"]["provider_calls"]["plan"], 2)

        # Rerunning against a fresh target with the same cache reuses every approved stage.
        self.target = self.root / "corpus-resumed"
        calls_before = len(self.model.calls)
        oracle_before = self.oracle.calls
        resumed = self.generate()
        self.assertEqual(len(self.model.calls), calls_before)
        self.assertEqual(self.oracle.calls, oracle_before)
        self.assertGreater(resumed["generation"]["cached_calls"], 0)

    def test_rejects_chat_speaker_prefix_internal_actor_and_assistant_clarify_wording(self):
        complete = self.model.complete_json

        def chat_with_prefix(stage, prompt, payload, *, max_tokens):
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "render" and payload["kind"] == "chat":
                output["records"][0]["text"] = "林岚：请确认今天安排。"
            return output, usage

        with patch.object(self.model, "complete_json", side_effect=chat_with_prefix):
            with self.assertRaisesRegex(ValueError, "must not start with a speaker prefix"):
                self.generate()

        self.profile = (
            ChainBudget("test-04", "dev", MARKETING, 2, 1, 0, 5, 7),
            ChainBudget("test-05", "holdout", MARKETING, 2, 1, 0, 5, 6),
        )
        self.cache = self.root / "cache-clarify"

        def bad_clarify(stage, prompt, payload, *, max_tokens):
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "questions":
                for row, slot in zip(output["questions"], payload["slots"], strict=True):
                    if slot["expected_status"] == "clarify":
                        row["question"] = "请问你问的是哪条线的审批口径？"
            return output, usage

        with patch.object(self.model, "complete_json", side_effect=bad_clarify):
            with self.assertRaisesRegex(ValueError, "ambiguous employee question"):
                self.generate()

        def clarify_with_project_name(stage, prompt, payload, *, max_tokens):
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "questions":
                for row, slot in zip(output["questions"], payload["slots"], strict=True):
                    if slot["expected_status"] == "clarify":
                        row["question"] = "项目名 1 的审批流程怎么定？"
            return output, usage

        self.cache = self.root / "cache-clarify-name"
        with patch.object(self.model, "complete_json", side_effect=clarify_with_project_name):
            with self.assertRaisesRegex(ValueError, "omit explicit project names"):
                self.generate()

    def test_chat_allows_natural_colon_prose_and_questions_allow_eligible_owner_decision(self):
        complete = self.model.complete_json

        def natural_colon_and_extra_eligible(stage, prompt, payload, *, max_tokens):
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "render" and payload["kind"] == "chat":
                output["records"][0]["text"] = "今天15:30前把排期发出来，编号A。"
                output["records"][2]["text"] = "补充说明：大家先按现行流程推进，编号B。"
            if stage == "questions":
                for row, slot in zip(output["questions"], payload["slots"], strict=True):
                    if slot["expected_status"] == "answered" and len(slot["mandatory_record_ids"]) < 3:
                        extra = next(
                            (rid for rid in slot["eligible_record_ids"] if rid not in slot["mandatory_record_ids"]),
                            None,
                        )
                        if extra:
                            rec = next(item for item in slot["records"] if item["id"] == extra)
                            row["answer_facts"].append({
                                "record_id": extra, "claim": "补充拍板事实", "quote": rec["text"][:12],
                            })
                            row["required_any_of"] = [[*slot["mandatory_record_ids"], extra]]
                        rid = slot["mandatory_record_ids"][0]
                        rec = next(item for item in slot["records"] if item["id"] == rid)
                        if len(row["answer_facts"]) < 4:
                            row["answer_facts"].append({
                                "record_id": rid, "claim": "同条记录的第二条原子事实", "quote": rec["text"][:12],
                            })
            return output, usage

        with patch.object(self.model, "complete_json", side_effect=natural_colon_and_extra_eligible):
            manifest = self.generate()
        self.assertEqual(manifest["dataset_id"], "corp-ops-v4-mixed")

        # Still rejects bracketed timestamp prefix at start of chat message.
        self.target = self.root / "corpus-ts"
        self.cache = self.root / "cache-ts"

        def chat_with_ts(stage, prompt, payload, *, max_tokens):
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "render" and payload["kind"] == "chat":
                output["records"][0]["text"] = "[18:05] 收到，今天确认。"
            return output, usage

        with patch.object(self.model, "complete_json", side_effect=chat_with_ts):
            with self.assertRaisesRegex(ValueError, "must not start with a speaker prefix"):
                self.generate()

    def test_validation_retry_passes_previous_invalid_draft_and_recovers_from_transient_provider_error(self):
        from harness.backend.store import StoreError

        complete = self.model.complete_json
        seen = {"bad_quote": False, "provider_err": False, "got_draft": False}

        def flaky(stage, prompt, payload, *, max_tokens):
            if stage == "plan" and not seen["provider_err"]:
                seen["provider_err"] = True
                raise StoreError(503, "model_unavailable")
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "questions" and not seen["bad_quote"]:
                seen["bad_quote"] = True
                for row in output["questions"]:
                    if row["answer_facts"]:
                        row["answer_facts"][0]["quote"] = "故意写错的引文"
                        break
            elif stage == "questions" and "previous_invalid_draft" in payload:
                seen["got_draft"] = "not an exact raw span" in payload.get("repair_reason", "")
            return output, usage

        with patch("harness.synthesis.v4_mixed.checkpoints.sleep"), \
                patch.object(self.model, "complete_json", side_effect=flaky):
            manifest = self.generate()
        self.assertEqual(manifest["dataset_id"], "corp-ops-v4-mixed")
        self.assertTrue(seen["provider_err"])
        self.assertTrue(seen["got_draft"])

    def test_seed_excerpt_cleans_officeprism_and_render_rejects_actor_id(self):
        from harness.synthesis.v4_mixed.scenario import seed_excerpt

        doc = V3BaseDocument("s1", "shared", "规则（OfficePrism）", "project", (), "ref", "derived",
                             "core", (("r1", "依据 OfficePrism 规则执行"),), ("sha1",))
        excerpt = seed_excerpt(doc)
        self.assertNotIn("OfficePrism", excerpt["title"])
        self.assertNotIn("OfficePrism", excerpt["text"])

        complete = self.model.complete_json

        def leak_actor(stage, prompt, payload, *, max_tokens):
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "render":
                output["records"][0]["text"] = "cross-ops 同步了今天进度。"
            return output, usage

        with patch.object(self.model, "complete_json", side_effect=leak_actor):
            with self.assertRaisesRegex(ValueError, "without internal identifiers"):
                self.generate()

    def test_manually_authored_fallback_is_never_used_on_bad_quotes(self):
        complete = self.model.complete_json

        def invalid_quotes(stage, prompt, payload, *, max_tokens):
            output, usage = complete(stage, prompt, payload, max_tokens=max_tokens)
            if stage == "questions":
                questions = output["questions"]
                for row in questions:
                    for fact in row["answer_facts"]:
                        fact["quote"] = "这句话不存在于原文"
            return output, usage

        with patch.object(self.model, "complete_json", side_effect=invalid_quotes):
            with self.assertRaisesRegex(ValueError, "not an exact raw span"):
                self.generate()
        self.assertFalse(self.target.exists())

    def test_full_profile_commits_only_disjoint_and_exact_splits(self):
        self.profile = FULL_PROFILE
        self.generate(cap=180)
        dev, _, _ = load_dataset(self.target, "dev")
        holdout, _, _ = load_dataset(self.target, "holdout")
        counts = Counter(row["kind"] for data in (dev, holdout) for row in data["containers"])
        self.assertEqual(counts, {"meeting": 22, "document": 12, "chat": 4})
        self.assertEqual((len(dev["checkpoints"]), len(holdout["checkpoints"])), (110, 40))
        dev_chains = {row["chain_id"] for row in dev["containers"]}
        self.assertTrue(dev_chains.isdisjoint(row["chain_id"] for row in holdout["containers"]))
        self.assertEqual(sum(len(row["records"]) for data in (dev, holdout)
                             for row in data["containers"] if row["kind"] == "chat"), 360)


if __name__ == "__main__":
    unittest.main()
