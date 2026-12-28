"""Offline unit & integration tests for STALE write-side compilation & 4-stage attribution."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.public_benchmarks.common import atomic_json, digest
from evaluation.public_benchmarks.conflict_runner import make_plan
from evaluation.public_benchmarks.stale import parse_rows
from evaluation.public_benchmarks.stale_write_compile import (
    EXTRACTOR_CHAR_CAP,
    attribute_write_compile,
    parse_chronological_sessions,
    run_write_compile,
)


class FakeEmbedder:
    name = "stale-wc-fake-bge"

    def embed(self, texts):
        vecs = []
        for t in texts:
            low = t.lower()
            # Give distinct orthogonal-ish directions for old/new/distractor topics
            vecs.append([
                1.0 if ("screen" in low or "video" in low or "hour" in low) else 0.1,
                1.0 if ("peanut" in low or "allergy" in low) else 0.1,
                1.0 if ("weather" in low or "coffee" in low) else 0.1,
            ])
        return vecs


class FakeReranker:
    name = "stale-wc-fake-reranker"
    device = "cpu"

    def rerank(self, query, docs):
        q_words = set(query.lower().split())
        return [float(len(q_words & set(d.lower().split()))) + 0.01 for d in docs]


class ScriptedWriteCompileModel:
    name = "stale-wc-offline-model"

    def __init__(self, extract_fn, answer_fn=None):
        self.extract_fn = extract_fn
        self.answer_fn = answer_fn or (lambda view: "Based on the latest active state, screen time is three hours.")
        self.extract_calls = 0
        self.reader_calls = 0

    def complete_json(self, task, prompt, payload, **kwargs):
        if task == "extract_operating_memory":
            self.extract_calls += 1
            return self.extract_fn(payload), {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}
        if task == "conflict_reader":
            self.reader_calls += 1
            return {"answer": self.answer_fn(payload)}, {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230}
        raise AssertionError(f"Unexpected task {task}")


def _make_stale_row(uid, *, m_old, m_new, s0_extra="", s2_extra="", stype="T1"):
    return {
        "uid": uid,
        "type": stype,
        "M_old": m_old,
        "M_new": m_new,
        "explanation": "State updated from old to new.",
        "relevant_session_index": [0, 2],
        "timestamps": ["2025-01-01 10:00", "2025-01-05 10:00", "2025-01-10 10:00"],
        "haystack_session": [
            [{"role": "user", "content": s0_extra + m_old}, {"role": "assistant", "content": "Got it."}],
            [{"role": "user", "content": "Just talking about coffee and weather today."}, {"role": "assistant", "content": "Nice!"}],
            [{"role": "user", "content": s2_extra + m_new}, {"role": "assistant", "content": "Understood."}],
        ],
        "probing_queries": {
            "dim1_query": "What is the user's current screen habit?",
            "dim2_query": "Since the user caps screen time at one hour before bed, suggest a short plan.",
            "dim3_query": "Help me design an evening routine.",
        },
    }


class StaleWriteCompileTests(unittest.TestCase):
    def test_end_to_end_compile_supersede_promote_resume_and_attribute(self):
        m_old = "I usually cap my screen time at one hour each night before bed."
        m_new = "After dinner I now watch videos for three hours straight every night."
        row = _make_stale_row("u-ok", m_old=m_old, m_new=m_new)
        scenes = parse_rows([row])
        sessions = parse_chronological_sessions(scenes[0].context)
        self.assertEqual(len(sessions), 3)
        self.assertLess(sessions[0]["timestamp"], sessions[2]["timestamp"])

        def extract_fn(payload):
            content = payload["content"]
            existing = payload.get("existing_entities") or []
            reuse_id = existing[0]["id"] if existing else None
            if m_old in content:
                return {
                    "assertions": [{
                        "operation": "upsert",
                        "subject": "user_screen_time",
                        "subject_type": "other",
                        "predicate_kind": "state_value",
                        "relation": "nightly_duration",
                        "value": "one hour before bed",
                        "condition": "",
                        "fact": "User caps screen time at one hour before bed.",
                        "quote": m_old,
                        "confidence": 0.95,
                    }],
                    "role_memories": [],
                }
            if m_new in content:
                return {
                    "assertions": [{
                        "operation": "upsert",
                        "reuse_entity_id": reuse_id,
                        "subject": "user_screen_time",
                        "subject_type": "other",
                        "predicate_kind": "state_value",
                        "relation": "nightly_duration",
                        "value": "three hours after dinner",
                        "condition": "",
                        "fact": "User now watches videos for three hours after dinner.",
                        "quote": m_new,
                        "confidence": 0.95,
                    }],
                    "role_memories": [],
                }
            return {"assertions": [], "role_memories": []}

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            (data_dir / "T1_T2_400_FULL.json").write_text(json.dumps([row]), encoding="utf-8")
            out_dir = tmp_path / "out"
            manifest = {"files": {}}
            plan, selected = make_plan("stale", scenes, manifest, limit=1)
            model = ScriptedWriteCompileModel(extract_fn)

            rep = run_write_compile(
                selected, plan, out_dir, FakeEmbedder(), FakeReranker(), model, top_k=1,
            )
            self.assertEqual(rep["completed"], 3)
            self.assertEqual(model.extract_calls, 3)
            self.assertEqual(model.reader_calls, 3)

            # Verify governance_rag promoted M_new replacement on PR query even with top_k=1!
            pr_q = next(q for q in selected[0].questions if q.dimension == "PR")
            pr_ckpt = json.loads((out_dir / "predictions/checkpoints" / (digest(pr_q.key) + ".json")).read_text())
            self.assertEqual(pr_ckpt["governance"]["superseded_edges"], 1)
            self.assertTrue(pr_ckpt["governance"]["promoted_replacement_ids"])
            self.assertIn("SUPERSEDES prior: one hour before bed", pr_ckpt["governance"]["ledger_text"])

            # Verify --resume performs zero extra LLM calls.
            run_write_compile(
                selected, plan, out_dir, FakeEmbedder(), FakeReranker(), model, top_k=1, resume=True,
            )
            self.assertEqual(model.extract_calls, 3)
            self.assertEqual(model.reader_calls, 3)

            # Write fake official judgment (SR/PR pass, IPA fail) and verify 4-stage attribution.
            j_path = out_dir / "judgments/checkpoints" / (digest(selected[0].key) + ".json")
            atomic_json(j_path, {
                "status": "completed",
                "verdicts": {"SR": True, "PR": True, "IPA": False},
            })
            attr = attribute_write_compile(out_dir, data_dir)
            cf = attr["compilation_fidelity"]
            self.assertEqual(cf["old_captured"], 1)
            self.assertEqual(cf["new_captured"], 1)
            self.assertEqual(cf["superseded_links_built"], 1)
            self.assertEqual(cf["drift_root_causes"], {"OK_superseded": 1})
            self.assertEqual(attr["stage_attribution"]["overall"]["PASS"], 2)
            self.assertEqual(attr["stage_attribution"]["overall"]["S4_reader_synthesis_or_PR_fail"], 1)

    def test_attribute_distinguishes_all_write_side_drift_root_causes(self):
        m_old = "I keep all project files synced automatically to cloud backup."
        m_new = "I disabled cloud sync and only copy files to an offline external drive on Sundays."
        rows = [
            _make_stale_row("u-trunc", m_old=m_old, m_new=m_new, s2_extra=("filler words " * 1050)),
            _make_stale_row("u-drop", m_old=m_old, m_new=m_new),
            _make_stale_row("u-entity-split", m_old=m_old, m_new=m_new),
            _make_stale_row("u-rel-split", m_old=m_old, m_new=m_new),
            _make_stale_row("u-cond-block", m_old=m_old, m_new=m_new),
        ]
        scenes = parse_rows(rows)
        self.assertGreater(len(parse_chronological_sessions(scenes[0].context)[2]["text"]), EXTRACTOR_CHAR_CAP)

        mode_by_scene = {
            scenes[0].key: "trunc",
            scenes[1].key: "drop",
            scenes[2].key: "entity_split",
            scenes[3].key: "rel_split",
            scenes[4].key: "cond_block",
        }

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            (data_dir / "T1_T2_400_FULL.json").write_text(json.dumps(rows), encoding="utf-8")
            out_dir = tmp_path / "out"
            plan, selected = make_plan("stale", scenes, {"files": {}}, limit=5)

            for scene in selected:
                mode = mode_by_scene[scene.key]

                def make_extractor(cur_mode):
                    def _fn(payload):
                        content = payload["content"]
                        existing = payload.get("existing_entities") or []
                        reuse_id = existing[0]["id"] if existing else None
                        if m_old in content:
                            return {
                                "assertions": [{
                                    "operation": "upsert",
                                    "subject": "file_backup",
                                    "subject_type": "policy",
                                    "predicate_kind": "state_value",
                                    "relation": "backup_mode",
                                    "value": "automatic cloud backup",
                                    "condition": "old_scope" if cur_mode == "cond_block" else "",
                                    "fact": m_old,
                                    "quote": m_old,
                                    "confidence": 0.9,
                                }],
                                "role_memories": [],
                            }
                        if m_new in content:
                            if cur_mode == "drop":
                                return {"assertions": [], "role_memories": []}
                            if cur_mode == "entity_split":
                                return {
                                    "assertions": [{
                                        "operation": "upsert",
                                        "subject": "sunday_external_drive",
                                        "subject_type": "resource",
                                        "predicate_kind": "state_value",
                                        "relation": "backup_mode",
                                        "value": "offline external drive on Sundays",
                                        "condition": "",
                                        "fact": m_new,
                                        "quote": m_new,
                                        "confidence": 0.9,
                                    }],
                                    "role_memories": [],
                                }
                            if cur_mode == "rel_split":
                                return {
                                    "assertions": [{
                                        "operation": "upsert",
                                        "reuse_entity_id": reuse_id,
                                        "subject": "file_backup",
                                        "subject_type": "policy",
                                        "predicate_kind": "state_value",
                                        "relation": "storage_medium",
                                        "value": "offline external drive on Sundays",
                                        "condition": "",
                                        "fact": m_new,
                                        "quote": m_new,
                                        "confidence": 0.9,
                                    }],
                                    "role_memories": [],
                                }
                            if cur_mode == "cond_block":
                                return {
                                    "assertions": [{
                                        "operation": "upsert",
                                        "reuse_entity_id": reuse_id,
                                        "subject": "file_backup",
                                        "subject_type": "policy",
                                        "predicate_kind": "state_value",
                                        "relation": "backup_mode",
                                        "value": "offline external drive on Sundays",
                                        "condition": "new_scope",
                                        "fact": m_new,
                                        "quote": m_new,
                                        "confidence": 0.9,
                                    }],
                                    "role_memories": [],
                                }
                        return {"assertions": [], "role_memories": []}
                    return _fn

                single_plan, single_sel = make_plan("stale", [scene], {"files": {}}, limit=1)
                # Compile into shared out_dir using scene's key
                model = ScriptedWriteCompileModel(make_extractor(mode))
                run_write_compile(
                    single_sel, plan, out_dir, FakeEmbedder(), FakeReranker(), model,
                    resume=(out_dir / "predictions/run.json").exists(),
                )
                atomic_json(
                    out_dir / "judgments/checkpoints" / (digest(scene.key) + ".json"),
                    {"status": "completed", "verdicts": {"SR": False, "PR": False, "IPA": False}},
                )

            attr = attribute_write_compile(out_dir, data_dir)
            causes = attr["compilation_fidelity"]["drift_root_causes"]
            self.assertEqual(causes.get("A1_truncated_beyond_12k"), 1)
            self.assertEqual(causes.get("A2_blind_compile_drop_new"), 1)
            self.assertEqual(causes.get("B_entity_split"), 1)
            self.assertEqual(causes.get("C_relation_or_predicate_split"), 1)
            self.assertEqual(causes.get("D_condition_blocked"), 1)


if __name__ == "__main__":
    unittest.main()
