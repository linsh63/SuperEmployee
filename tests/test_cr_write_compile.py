"""Offline unit tests for MemoryAgentBench-CR blind write-side compilation harness."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.public_benchmarks.conflict_data import Question, Scene
from evaluation.public_benchmarks.cr_write_compile import parse_cr_batches, run_cr_write_compile


class _DummyEmbedder:
    name = "cr-test-embedder"

    def embed(self, texts):
        return [[1.0, 0.5] for _ in texts]


class _ScriptedCRModel:
    name = "cr-scripted-model"

    def __init__(self):
        self.calls: list[str] = []

    def complete_json(self, task, prompt, payload, **kwargs):
        self.calls.append(task)
        if task == "extract_operating_memory":
            text = payload["content"]
            if "Paris" in text:
                return {
                    "assertions": [
                        {
                            "operation": "upsert",
                            "subject": "Alice city",
                            "subject_type": "location",
                            "predicate_kind": "state_value",
                            "relation": "city",
                            "value": "Paris",
                            "condition": "",
                            "fact": "Alice lives in Paris.",
                            "quote": "1. Alice lives in Paris.",
                            "confidence": 0.9,
                        }
                    ],
                    "role_memories": [],
                }, {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45}
            if "Berlin" in text:
                return {
                    "assertions": [
                        {
                            "operation": "upsert",
                            "subject": "Alice residence",
                            "subject_type": "location",
                            "predicate_kind": "state_value",
                            "relation": "lives_in",
                            "value": "Berlin",
                            "condition": "",
                            "fact": "Alice moved to Berlin.",
                            "quote": "2. Alice moved to Berlin.",
                            "confidence": 0.95,
                        }
                    ],
                    "role_memories": [],
                }, {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45}
            return {"assertions": [], "role_memories": []}, {"total_tokens": 10}
        if task == "reconcile_operating_memory":
            edges = payload.get("existing_active_edges") or []
            if edges:
                return {
                    "decisions": [
                        {
                            "idx": 0,
                            "action": "supersede",
                            "target_edge_ids": [edges[0]["edge_id"]],
                            "reuse_entity_id": edges[0]["subject_entity_id"],
                            "reason": "Berlin supersedes Paris",
                        }
                    ]
                }, {"prompt_tokens": 35, "completion_tokens": 15, "total_tokens": 50}
            return {"decisions": []}, {"total_tokens": 10}
        if task == "cr_write_compile_reader":
            ctx = payload["context"]
            return {"answer": "Berlin" if "Berlin" in ctx else "Paris"}, {
                "prompt_tokens": 40,
                "completion_tokens": 5,
                "total_tokens": 45,
            }
        return {}, {"total_tokens": 5}


class CRWriteCompileTests(unittest.TestCase):
    def test_parse_cr_batches_and_shared_sh_mh_workspace_supersede_and_subem(self):
        context = "1. Alice lives in Paris.\n" + ("0. Filler sentence about unrelated weather.\n" * 12) + "2. Alice moved to Berlin.\n"
        batches = parse_cr_batches(context, batch_chars=300)
        self.assertGreaterEqual(len(batches), 2)

        sh_scene = Scene(
            "cr-sh-6k",
            context,
            (Question("cr-sh-6k-000", "Where does Alice live now?", answers=("Berlin",)),),
            {"source": "factconsolidation_sh_6k", "hop": "SH", "length": "6k"},
        )
        mh_scene = Scene(
            "cr-mh-6k",
            context,
            (Question("cr-mh-6k-000", "What city should mail for Alice go to?", answers=("Berlin",)),),
            {"source": "factconsolidation_mh_6k", "hop": "MH", "length": "6k"},
        )
        plan = {
            "ids": ["cr-sh-6k-000", "cr-mh-6k-000"],
            "selected": [
                {"groups": sh_scene.groups, "question_ids": ["cr-sh-6k-000"]},
                {"groups": mh_scene.groups, "question_ids": ["cr-mh-6k-000"]},
            ],
        }
        model = _ScriptedCRModel()
        with TemporaryDirectory() as tmp:
            summary = run_cr_write_compile(
                [sh_scene, mh_scene],
                plan,
                Path(tmp),
                prompt_base="Answer based on context.",
                model=model,
                embedder=_DummyEmbedder(),
                batch_chars=300,
            )

        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(summary["breakdown"]["hop:SH"]["accuracy"], 1.0)
        self.assertEqual(summary["breakdown"]["hop:MH"]["accuracy"], 1.0)
        self.assertEqual(summary["write_compile"]["compiled_batches"], len(batches))
        self.assertGreater(summary["write_compile"]["write_tokens"], 0)
        self.assertEqual(summary["write_compile"]["superseded_edges_max"], 1)
        # SH & MH share ONE compiled workspace -> extraction only ran once per batch, not twice!
        self.assertEqual(model.calls.count("extract_operating_memory"), len(batches))
        self.assertEqual(model.calls.count("reconcile_operating_memory"), 1)
        self.assertEqual(model.calls.count("cr_write_compile_reader"), 2)


if __name__ == "__main__":
    unittest.main()
