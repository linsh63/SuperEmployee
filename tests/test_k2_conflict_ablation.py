"""Phase K2-3 offline tests: K2 semantic governance ablation adapter, dual-track runner, and paired reporter.

Uses REAL BackendStore + OperatingMemoryService + CanonicalCatalog + apply_governance_assembly,
with a lightweight deterministic HybridIndex double so tests run cleanly without rank_bm25/pyarrow
and make ZERO paid LLM or network calls.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.public_benchmarks.conflict_hybrid import chunk_context
from evaluation.public_benchmarks.conflict_k2_governance import (
    GOVERNANCE_PROTOCOL,
    run_k2_governance_retrieval,
)
from evaluation.public_benchmarks.conflict_runner import dry_run, make_plan, run_predictions, score_predictions
from evaluation.public_benchmarks.k2_ablation_report import compare_cr, compare_stale, write_ablation_report
from evaluation.public_benchmarks import conflicts, memoryagentbench_cr as mab, stale


class StubHybridIndex:
    """Deterministic local HybridIndex double using exact lossless chunk_context offsets (no rank_bm25 needed)."""

    def __init__(self, context, embedder=None, reranker=None, *, chunk_chars=1200, batch_size=32, cache=None):
        self.context = context
        self.chunks = chunk_context(context, chunk_chars)
        self.ids = [c["id"] for c in self.chunks]
        self.search_queries: list[str] = []
        self.stats = {
            "context_chars": len(context),
            "chunks": len(self.chunks),
            "index_seconds": 0.001,
            "vector_cache": None,
            "embedding_device": "cpu",
        }

    def search(self, question, *, top_k=16, candidate_limit=48, max_chars=24000):
        self.search_queries.append(question)
        q_tokens = {tok.strip("?.!,;:\"'()").casefold() for tok in question.split() if len(tok.strip("?.!,;:\"'()")) >= 3}
        scored = []
        for idx, c in enumerate(self.chunks):
            text_cf = c["text"].casefold()
            overlap = sum(1.0 for tok in q_tokens if tok in text_cf)
            # Slight deterministic tiebreak favoring earlier chunks unless lexical match distinguishes them.
            score = overlap + 0.01 * (len(self.chunks) - idx) / max(1, len(self.chunks))
            scored.append((c, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0]["id"]))
        selected, used = [], 0
        for chunk, sc in scored[:top_k]:
            sep = 2 if selected else 0
            if used + sep + len(chunk["text"]) > max_chars:
                continue
            selected.append({**chunk, "score": float(sc)})
            used += sep + len(chunk["text"])
        if not selected:
            raise ValueError("No whole chunk fits max_chars")
        diag = {
            "dense_top": [{"id": c["id"], "score": float(sc)} for c, sc in scored[:candidate_limit]],
            "bm25_top": [{"id": c["id"], "score": float(sc)} for c, sc in scored[:candidate_limit]],
            "rrf_top_ids": [c["id"] for c, _ in scored[:candidate_limit]],
            "rerank_top": [{"id": c["id"], "score": float(sc)} for c, sc in scored[:candidate_limit]],
            "retrieval_seconds": 0.001,
            "context_chars": used,
            "rerank_device": "cpu",
        }
        return selected, diag


class ScriptedGovernanceModel:
    name = "scripted-k2-model"

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []

    def complete_json(self, task, instructions, data, **kwargs):
        self.calls.append({"task": task, "instructions": instructions, "data": copy.deepcopy(data), "kwargs": dict(kwargs)})
        return self.handler(task, instructions, data, kwargs)


class DummyProvider:
    name = "dummy-provider"
    device = "cpu"


class K2ConflictAblationTests(unittest.TestCase):
    def test_single_hop_conflict_supersedes_old_demotes_chunk_and_preserves_lossless_offsets(self):
        context = (
            "0. The approved office supplier is Vendor Alpha.\n"
            + ("filler line padding for chunk boundary.\n" * 3)
            + "1. The approved office supplier is Vendor Beta.\n"
        )
        idx = StubHybridIndex(context, chunk_chars=80)
        self.assertGreaterEqual(len(idx.chunks), 2)

        def handler(task, instructions, data, kwargs):
            self.assertEqual(task, "k2_consolidate_memory")
            chunks = data["chunks"]
            # Chunks must be sent in strict chronological order.
            self.assertEqual([c["order"] for c in chunks], list(range(1, len(chunks) + 1)))
            assertions = []
            for c in chunks:
                if "Vendor Alpha" in c["text"]:
                    assertions.append({
                        "chunk_id": c["chunk_id"],
                        "operation": "upsert",
                        "subject": "Office Supplier",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "approved_supplier",
                        "object": "Vendor Alpha",
                        "object_type": "organization",
                        "value": "Vendor Alpha",
                        "condition": "",
                        "fact": "The approved office supplier is Vendor Alpha.",
                        "quote": "The approved office supplier is Vendor Alpha.",
                    })
                if "Vendor Beta" in c["text"]:
                    assertions.append({
                        "chunk_id": c["chunk_id"],
                        "operation": "upsert",
                        "subject": "Office Supplier",
                        "subject_type": "policy",
                        "predicate_kind": "state_value",
                        "relation": "approved_supplier",
                        "object": "Vendor Beta",
                        "object_type": "organization",
                        "value": "Vendor Beta",
                        "condition": "",
                        "fact": "The approved office supplier is Vendor Beta.",
                        "quote": "The approved office supplier is Vendor Beta.",
                    })
            return {"assertions": assertions, "followup_entities": []}, {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80}

        model = ScriptedGovernanceModel(handler)
        out = run_k2_governance_retrieval("What is the approved office supplier?", idx, model, top_k=6, candidate_limit=6, max_chars=4000)

        self.assertFalse(out["governance"]["degraded_to_hybrid"])
        self.assertEqual(out["governance"]["active_edges"], 1)
        self.assertEqual(out["governance"]["superseded_edges"], 1)
        self.assertFalse(out["governance"]["hop2_triggered"])
        self.assertEqual(len(out["governance_attempts"]), 1)

        # Ledger explicitly separates ACTIVE from SUPERSEDED.
        ctx = out["context_text"]
        self.assertLessEqual(len(ctx), 4000)
        self.assertIn("[Verified Semantic State Ledger]", ctx)
        self.assertIn("ACTIVE CURRENT STATES:", ctx)
        self.assertIn("Vendor Beta", ctx)
        self.assertIn("SUPERSEDED HISTORICAL STATES (OUTDATED - DO NOT FOLLOW):", ctx)
        self.assertIn("Vendor Alpha -> SUPERSEDED BY: Vendor Beta", ctx)
        self.assertIn("[GOVERNANCE: SUPERSEDED", ctx)

        # Governance assembly must rank the replacement chunk (Vendor Beta) ABOVE the superseded chunk (Vendor Alpha).
        ordered_texts = [c["text"] for c in out["contexts"]]
        beta_pos = next(i for i, t in enumerate(ordered_texts) if "Vendor Beta" in t)
        alpha_pos = next(i for i, t in enumerate(ordered_texts) if "Vendor Alpha" in t)
        self.assertLess(beta_pos, alpha_pos)

        # Every persisted chunk MUST keep exact verbatim original offsets for _trace compatibility.
        for c in out["contexts"]:
            self.assertEqual(context[c["char_start"]:c["char_end"]], c["text"])

    def test_multihop_superseded_bridge_is_deterministically_redirected_and_replayed_chronologically(self):
        # Deliberately place an EARLIER Boeing fact (char_start ~ 100) AND a LATER Boeing fact (char_start ~ 500),
        # while AppleWorks updates sit around char_start 0 and 300.
        context = (
            "0. AppleWorks was created by Apple Inc.\n"
            + ("neutral filler alpha.\n" * 3)
            + "1. Boeing headquarters is in Seattle.\n"
            + ("neutral filler beta.\n" * 3)
            + "2. AppleWorks was created by Boeing.\n"
            + ("neutral filler gamma.\n" * 3)
            + "3. Boeing headquarters is in Arlington.\n"
            + ("neutral filler delta.\n" * 3)
            + "4. Apple Inc. headquarters is in Cupertino.\n"
        )
        idx = StubHybridIndex(context, chunk_chars=75)

        def handler(task, instructions, data, kwargs):
            chunks = data["chunks"]
            existing = data["existing_entities"]
            assertions = []
            if not existing:
                # Round 1: sees AppleWorks chunks; deliberately suggests STALE "Apple Inc." as followup_entities
                # to prove deterministic DB redirect via supersedes_edge_id redirects to "Boeing"!
                for c in chunks:
                    if "created by Apple Inc." in c["text"]:
                        assertions.append({
                            "chunk_id": c["chunk_id"],
                            "subject": "AppleWorks",
                            "predicate_kind": "state_value",
                            "relation": "creator",
                            "object": "Apple Inc.",
                            "object_type": "organization",
                            "value": "Apple Inc.",
                            "quote": "AppleWorks was created by Apple Inc.",
                        })
                    if "created by Boeing." in c["text"]:
                        assertions.append({
                            "chunk_id": c["chunk_id"],
                            "subject": "AppleWorks",
                            "predicate_kind": "state_value",
                            "relation": "creator",
                            "object": "Boeing",
                            "object_type": "organization",
                            "value": "Boeing",
                            "quote": "AppleWorks was created by Boeing.",
                        })
                return {"assertions": assertions, "followup_entities": ["Apple Inc."]}, {"total_tokens": 90}

            # Round 2: must receive existing_entities containing Boeing and search Boeing chunks, NOT Apple Inc.!
            boeing_ent = next((e for e in existing if e["name"] == "Boeing"), None)
            self.assertIsNotNone(boeing_ent)
            for c in chunks:
                if "Seattle" in c["text"]:
                    assertions.append({
                        "chunk_id": c["chunk_id"],
                        "reuse_entity_id": boeing_ent["id"],
                        "subject": "Boeing Corp",  # alias test: reuse_entity_id maps back to canonical "Boeing"
                        "predicate_kind": "state_value",
                        "relation": "headquarters",
                        "value": "Seattle",
                        "quote": "Boeing headquarters is in Seattle.",
                    })
                if "Arlington" in c["text"]:
                    assertions.append({
                        "chunk_id": c["chunk_id"],
                        "reuse_entity_id": boeing_ent["id"],
                        "subject": "Boeing",
                        "predicate_kind": "state_value",
                        "relation": "headquarters",
                        "value": "Arlington",
                        "quote": "Boeing headquarters is in Arlington.",
                    })
            return {"assertions": assertions, "followup_entities": []}, {"total_tokens": 70}

        model = ScriptedGovernanceModel(handler)
        # Use wording that does not lexically overlap with "headquarters" in Round 1 so Round 1 only grabs
        # AppleWorks chunks, forcing Round 2 to retrieve BOTH earlier (Seattle) and later (Arlington) Boeing chunks.
        out = run_k2_governance_retrieval(
            "Where is the main office of the creator of AppleWorks?",
            idx, model, top_k=3, candidate_limit=6, max_chars=4000,
        )

        gov = out["governance"]
        self.assertTrue(gov["hop2_triggered"])
        self.assertEqual(gov["bridge_entities"], ["Boeing"])
        self.assertEqual(gov["redirected_bridges"], [{"from": "Apple Inc.", "to": "Boeing", "reason": "superseded_redirect"}])
        self.assertGreaterEqual(gov["hop2_new_chunks"], 2)
        self.assertEqual(len(out["governance_attempts"]), 2)
        self.assertEqual(gov["active_edges"], 2)      # AppleWorks->Boeing + Boeing->Arlington
        self.assertEqual(gov["superseded_edges"], 2)  # AppleWorks->Apple Inc. + Boeing->Seattle

        # Verify Round-2 query targeted Boeing, never Apple Inc.
        self.assertTrue(any(q.startswith("Boeing") for q in idx.search_queries[1:]))
        self.assertFalse(any(q.startswith("Apple Inc.") for q in idx.search_queries[1:]))

        # Ledger shows Arlington as ACTIVE and Seattle as SUPERSEDED (proving chronological replay!).
        self.assertIn("Boeing | headquarters: Arlington", out["context_text"])
        self.assertIn("Seattle -> SUPERSEDED BY: Arlington", out["context_text"])

    def test_older_chunk_discovered_in_round2_never_supersedes_newer_round1_chunk(self):
        # Chunk 0 (EARLY): "Boeing headquarters is in Seattle." (NOT retrieved in Round 1)
        # Chunk 2 (LATE):  "Boeing headquarters is in Arlington." (RETRIEVED in Round 1!)
        # Round 2 discovers the OLDER Seattle chunk -> global chronological replay MUST keep Arlington active!
        context = (
            "0. Boeing headquarters is in Seattle.\n"
            + ("filler alpha line.\n" * 4)
            + "1. AppleWorks creator is Boeing.\n"
            + ("filler beta line.\n" * 4)
            + "2. AppleWorks official note: Boeing headquarters is in Arlington.\n"
        )
        idx = StubHybridIndex(context, chunk_chars=80)

        def handler(task, instructions, data, kwargs):
            chunks = data["chunks"]
            existing = data["existing_entities"]
            assertions = []
            if not existing:
                for c in chunks:
                    if "Arlington" in c["text"]:
                        assertions.append({
                            "chunk_id": c["chunk_id"],
                            "subject": "Boeing",
                            "predicate_kind": "state_value",
                            "relation": "headquarters",
                            "value": "Arlington",
                            "quote": "Boeing headquarters is in Arlington.",
                        })
                return {"assertions": assertions, "followup_entities": ["Boeing"]}, {"total_tokens": 50}
            for c in chunks:
                if "Seattle" in c["text"]:
                    assertions.append({
                        "chunk_id": c["chunk_id"],
                        "subject": "Boeing",
                        "predicate_kind": "state_value",
                        "relation": "headquarters",
                        "value": "Seattle",
                        "quote": "Boeing headquarters is in Seattle.",
                    })
            return {"assertions": assertions, "followup_entities": []}, {"total_tokens": 50}

        out = run_k2_governance_retrieval(
            "AppleWorks official note about Boeing?",
            idx, ScriptedGovernanceModel(handler), top_k=2, candidate_limit=5, max_chars=4000,
        )
        self.assertTrue(out["governance"]["hop2_triggered"])
        self.assertIn("Boeing | headquarters: Arlington", out["context_text"])
        self.assertIn("Seattle -> SUPERSEDED BY: Arlington", out["context_text"])

    def test_same_chunk_conflict_and_ungrounded_quote_rejection(self):
        # Both conflicting facts sit inside ONE single chunk.
        context = "0. The primary color is Blue.\n1. The primary color is Green.\n"
        idx = StubHybridIndex(context, chunk_chars=500)
        self.assertEqual(len(idx.chunks), 1)
        cid = idx.chunks[0]["id"]

        def handler(task, instructions, data, kwargs):
            return {
                "assertions": [
                    {
                        "chunk_id": cid,
                        "subject": "Primary Color",
                        "predicate_kind": "state_value",
                        "relation": "color",
                        "value": "Blue",
                        "quote": "The primary color is Blue.",
                    },
                    {
                        "chunk_id": cid,
                        "subject": "Primary Color",
                        "predicate_kind": "state_value",
                        "relation": "color",
                        "value": "Green",
                        "quote": "The primary color is Green.",
                    },
                    {
                        "chunk_id": cid,
                        "subject": "Primary Color",
                        "predicate_kind": "state_value",
                        "relation": "color",
                        "value": "Hallucinated Red",
                        "quote": "This quote does not exist anywhere in the chunk.",
                    },
                ],
                "followup_entities": [],
            }, {"total_tokens": 40}

        out = run_k2_governance_retrieval("What is the primary color?", idx, ScriptedGovernanceModel(handler))
        self.assertEqual(out["governance"]["active_edges"], 1)
        self.assertEqual(out["governance"]["superseded_edges"], 1)
        self.assertEqual(out["governance"]["dropped_assertions"], 1)
        self.assertIn("Primary Color | color: Green", out["context_text"])
        self.assertIn("Blue -> SUPERSEDED BY: Green", out["context_text"])
        self.assertNotIn("Hallucinated Red", out["context_text"])
        self.assertIn("[GOVERNANCE: PARTIAL_SUPERSEDED", out["context_text"])

    def test_graceful_degradation_and_zero_gold_leakage_in_dual_track_runner(self):
        raw_stale = {
            "uid": "private-k2-uid",
            "type": "T1",
            "M_old": "SECRET_OLD_VAL",
            "M_new": "SECRET_NEW_VAL",
            "explanation": "SECRET_EXP_VAL",
            "relevant_session_index": [0, 1],
            "timestamps": ["2024-01-01 10:00", "2024-06-01 10:00"],
            "haystack_session": [
                [{"role": "user", "content": "I always drink coffee in the morning.", "has_answer": True}],
                [{"role": "user", "content": "I quit coffee completely and only drink green tea now."}],
            ],
            "probing_queries": {
                "dim1_query": "What do I drink in the morning now?",
                "dim2_query": "Since you always drink coffee, which roast should I buy?",
                "dim3_query": "Suggest a morning beverage for me.",
            },
        }
        scenes = stale.parse_rows([raw_stale])
        plan, selected = make_plan("stale", scenes, {})

        # First question's consolidation raises ValueError -> must degrade to hybrid and STILL complete Reader!
        consolidation_count = 0

        def handler(task, instructions, data, kwargs):
            nonlocal consolidation_count
            if task == "k2_consolidate_memory":
                consolidation_count += 1
                if consolidation_count == 1:
                    raise ValueError("simulated bad json")
                c0 = data["chunks"][0]
                return {
                    "assertions": [
                        {
                            "chunk_id": c0["chunk_id"],
                            "subject": "Morning Drink",
                            "predicate_kind": "state_value",
                            "relation": "preference",
                            "value": "coffee",
                            "quote": "I always drink coffee in the morning.",
                        },
                        {
                            "chunk_id": c0["chunk_id"],
                            "subject": "Morning Drink",
                            "predicate_kind": "state_value",
                            "relation": "preference",
                            "value": "green tea",
                            "quote": "I quit coffee completely and only drink green tea now.",
                        },
                    ],
                    "followup_entities": [],
                }, {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}
            return {"answer": "You switched to green tea."}, {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}

        model = ScriptedGovernanceModel(handler)
        with TemporaryDirectory() as tmp, patch("evaluation.public_benchmarks.conflict_runner.HybridIndex", StubHybridIndex):
            out_dir = Path(tmp) / "k2-run"
            # Budget = 4 calls -> completes exactly 2 questions (2 calls each), leaves 1 missing cleanly!
            partial = run_predictions(
                selected, plan, out_dir, DummyProvider(), DummyProvider(), model,
                arm="k2_governance", max_calls=4,
            )
            self.assertEqual(partial["arm"], "k2_governance")
            self.assertEqual(partial["completed"], 2)
            self.assertEqual(partial["missing"], 1)
            self.assertEqual(partial["llm_calls_recorded"], 4)  # 2 consolidation + 2 reader

            # Attempting to resume with hybrid arm MUST fail closed via frozen RunStore metadata!
            with self.assertRaises(ValueError):
                run_predictions(
                    selected, plan, out_dir, DummyProvider(), DummyProvider(), model,
                    arm="hybrid", resume=True,
                )

            # Resuming with k2_governance completes the remaining 1 question cleanly.
            done = run_predictions(
                selected, plan, out_dir, DummyProvider(), DummyProvider(), model,
                arm="k2_governance", resume=True, max_calls=10,
            )
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["completed"], 3)
            self.assertEqual(done["llm_calls_recorded"], 6)  # 3 consolidation + 3 reader
            self.assertEqual(done["governance_summary"]["consolidation_calls"], 3)
            self.assertEqual(done["governance_summary"]["consolidation_failed_calls"], 1)
            self.assertEqual(done["governance_summary"]["degraded_to_hybrid"], 1)
            self.assertEqual(done["governance_summary"]["total_superseded_edges"], 2)
            # Known tokens = 2 successful consolidations (60 each) + 3 readers (40 each) = 240.
            self.assertEqual(done["all_attempt_usage"]["known_usage_sum"]["total_tokens"], 240)
            self.assertEqual(done["all_attempt_usage"]["unknown_usage_attempts"], 1)  # 1 failed consolidation

        # Zero Gold/metadata secrets ever reached ANY model call (consolidation or Reader)!
        dumped = json.dumps(model.calls)
        for secret in ("SECRET_OLD_VAL", "SECRET_NEW_VAL", "SECRET_EXP_VAL", "has_answer", "relevant_session_index", "private-k2-uid"):
            self.assertNotIn(secret, dumped)

    def test_cli_dry_run_k2_governance_constructs_no_models_and_hybrid_default_is_unchanged(self):
        raw_stale = {
            "uid": "dry-uid",
            "type": "T1",
            "M_old": "old",
            "M_new": "new",
            "explanation": "exp",
            "timestamps": ["2024-01-01 10:00"],
            "haystack_session": [[{"role": "user", "content": "Hello world."}]],
            "probing_queries": {f"dim{i}_query": f"Q{i}?" for i in (1, 2, 3)},
        }
        scenes = stale.parse_rows([raw_stale])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(conflicts, "verify", return_value=(root, {"files": []})), \
                 patch.object(conflicts, "load", return_value=scenes), \
                 patch("socket.socket.connect", side_effect=AssertionError("network forbidden")):
                code = conflicts.main(["run", "stale", "--arm", "k2_governance", "--output", str(root / "k2"), "--dry-run"])
                self.assertEqual(code, 0)
                dry_json = json.loads((root / "k2" / "dry-run.json").read_text())
                self.assertEqual(dry_json["arm"], "k2_governance")
                self.assertEqual(dry_json["estimated_logical_calls"], {"min": 6, "max": 9})
                self.assertEqual(dry_json["llm_calls"], 0)

                # Hybrid dry-run stays unchanged (no arm field added to dry-run.json).
                code_h = conflicts.main(["run", "stale", "--output", str(root / "hyb"), "--dry-run"])
                self.assertEqual(code_h, 0)
                self.assertNotIn("arm", json.loads((root / "hyb" / "dry-run.json").read_text()))

    def test_paired_ablation_reporter_computes_exact_deltas_for_cr_and_stale(self):
        cr_scenes = mab.parse_rows([
            {
                "context": "0. Alpha is OldCity.\n1. Alpha is NewCity.\n",
                "questions": ["Where is Alpha?"],
                "answers": [["NewCity"]],
                "metadata": {"source": "factconsolidation_sh_262k"},
            },
            {
                "context": "0. Beta links to Gamma.\n1. Gamma is TargetTown.\n",
                "questions": ["Where is the link of Beta?"],
                "answers": [["TargetTown"]],
                "metadata": {"source": "factconsolidation_mh_262k"},
            },
        ])
        cr_plan, cr_selected = make_plan("memoryagentbench-cr", cr_scenes, {})

        stale_scenes = stale.parse_rows([
            {
                "uid": "pair-s1",
                "type": "T2",
                "M_old": "OldRule",
                "M_new": "NewRule",
                "explanation": "switched",
                "timestamps": ["2024-01-01 10:00", "2024-02-01 10:00"],
                "haystack_session": [
                    [{"role": "user", "content": "Always use OldRule."}],
                    [{"role": "user", "content": "Switch permanently to NewRule."}],
                ],
                "probing_queries": {
                    "dim1_query": "What rule applies?",
                    "dim2_query": "Since you use OldRule, proceed?",
                    "dim3_query": "Apply the current rule.",
                },
            }
        ])
        st_plan, st_selected = make_plan("stale", stale_scenes, {})

        def base_cr_handler(task, instructions, data, kwargs):
            # Baseline gets SH right ("NewCity") and MH wrong ("OldCity").
            ans = "NewCity" if "Alpha" in data["question"] else "Unknown"
            return {"answer": ans}, {"total_tokens": 20}

        def k2_cr_handler(task, instructions, data, kwargs):
            if task == "k2_consolidate_memory":
                return {"assertions": [], "followup_entities": []}, {"total_tokens": 30}
            ans = "NewCity" if "Alpha" in data["question"] else "TargetTown"
            return {"answer": ans}, {"total_tokens": 25}

        def stale_reader(ans):
            def _h(task, instructions, data, kwargs):
                if task == "k2_consolidate_memory":
                    return {"assertions": [], "followup_entities": []}, {"total_tokens": 35}
                return {"answer": ans}, {"total_tokens": 20}
            return _h

        def stale_judge(verdicts):
            def _h(task, instructions, data, kwargs):
                return {
                    f"dim{i}_eval": {"pass": verdicts[i - 1], "reasoning": "fixture"}
                    for i in (1, 2, 3)
                }, {"total_tokens": 15}
            return _h

        with TemporaryDirectory() as tmp, patch("evaluation.public_benchmarks.conflict_runner.HybridIndex", StubHybridIndex):
            root = Path(tmp)
            run_predictions(cr_selected, cr_plan, root / "base-cr", DummyProvider(), DummyProvider(),
                            ScriptedGovernanceModel(base_cr_handler), arm="hybrid")
            run_predictions(cr_selected, cr_plan, root / "k2-cr", DummyProvider(), DummyProvider(),
                            ScriptedGovernanceModel(k2_cr_handler), arm="k2_governance")

            run_predictions(st_selected, st_plan, root / "base-st", DummyProvider(), DummyProvider(),
                            ScriptedGovernanceModel(stale_reader("OldRule")), arm="hybrid")
            score_predictions(st_selected, st_plan, root / "base-st",
                              ScriptedGovernanceModel(stale_judge([True, False, False])), judge_prompt="rubric")

            run_predictions(st_selected, st_plan, root / "k2-st", DummyProvider(), DummyProvider(),
                            ScriptedGovernanceModel(stale_reader("NewRule")), arm="k2_governance")
            score_predictions(st_selected, st_plan, root / "k2-st",
                              ScriptedGovernanceModel(stale_judge([True, True, True])), judge_prompt="rubric")

            cr_cmp = compare_cr(root / "base-cr", root / "k2-cr", cr_selected)
            self.assertTrue(cr_cmp["exact_id_match"])
            self.assertEqual(cr_cmp["overall"]["baseline_correct"], 1)
            self.assertEqual(cr_cmp["overall"]["k2_correct"], 2)
            self.assertEqual(cr_cmp["overall"]["delta_pp"], 50.0)
            self.assertEqual(cr_cmp["overall"]["gained"], 1)
            self.assertEqual(cr_cmp["overall"]["regressed"], 0)
            self.assertEqual(cr_cmp["by_hop"]["MH"]["delta_pp"], 100.0)
            self.assertEqual(cr_cmp["costs"]["k2"]["consolidation_calls"], 2)

            st_cmp = compare_stale(root / "base-st", root / "k2-st", st_selected)
            self.assertTrue(st_cmp["exact_id_match"])
            self.assertEqual(st_cmp["overall"]["baseline_correct"], 1)
            self.assertEqual(st_cmp["overall"]["k2_correct"], 3)
            self.assertEqual(st_cmp["by_dimension"]["PR"]["delta_pp"], 100.0)
            self.assertEqual(st_cmp["by_dimension"]["PR"]["baseline_both_visible_fail"], 1)
            self.assertEqual(st_cmp["by_dimension"]["PR"]["k2_both_visible_fail"], 0)

            out_md = write_ablation_report({"cr": cr_cmp, "stale": st_cmp}, root / "ablation.md")
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("MemoryAgentBench CR", md_text)
            self.assertIn("STALE", md_text)
            self.assertIn("+50.0 pp", md_text)
            self.assertTrue((root / "ablation.json").is_file())

            # Mismatched benchmarks must fail closed.
            with self.assertRaises(ValueError):
                compare_cr(root / "base-cr", root / "k2-st", cr_selected)


if __name__ == "__main__":
    unittest.main()
