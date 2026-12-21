"""Offline unit tests for LongMemEval Hybrid Strong RAG & M1 OperatingMemory adapters and --plan-file."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


HAS_BM25 = importlib.util.find_spec("rank_bm25") is not None


class MemoryAdapterTests(unittest.TestCase):
    def _sample_view(self):
        return {
            "question": "Where does the user currently live, and where did they move from?",
            "question_date": "2023/05/01 (Mon) 09:00",
            "sessions": [
                {
                    "id": "s-early",
                    "date": "2023/01/01 (Sun) 10:00",
                    "messages": [
                        {"role": "user", "content": "I have been living in Boston for three years now."},
                        {"role": "assistant", "content": "Boston is a great city."},
                    ],
                },
                {
                    "id": "s-update",
                    "date": "2023/03/15 (Wed) 14:30",
                    "messages": [
                        {"role": "user", "content": "Big news: I relocated to Seattle last week for a new job!"},
                        {"role": "assistant", "content": "Congrats on moving to Seattle!"},
                    ],
                },
                {
                    "id": "s-confirm",
                    "date": "2023/04/10 (Mon) 18:00",
                    "messages": [
                        {"role": "user", "content": "My living situation remains unchanged since March."},
                        {"role": "assistant", "content": "Glad things are settled."},
                    ],
                },
            ],
        }

    def test_operating_memory_adapter_builds_real_bitemporal_supersession_and_accounts_tokens(self):
        from evaluation.public_benchmarks.memory_adapters import OperatingMemoryAdapter

        view = self._sample_view()
        # Simulate hybrid retriever ranking the newest/update chunks first (non-chronological order).
        stub_chunks = [
            {
                "session_id": "s-confirm",
                "date": "2023/04/10 (Mon) 18:00",
                "text": "user: My living situation remains unchanged since March.",
                "score": 0.95,
                "truncated": False,
            },
            {
                "session_id": "s-update",
                "date": "2023/03/15 (Wed) 14:30",
                "text": "user: Big news: I relocated to Seattle last week for a new job!",
                "score": 0.90,
                "truncated": False,
            },
            {
                "session_id": "s-early",
                "date": "2023/01/01 (Sun) 10:00",
                "text": "user: I have been living in Boston for three years now.",
                "score": 0.80,
                "truncated": False,
            },
        ]
        extract_dates_seen = []
        seen_active_states = []
        reader_payloads = []

        class DeterministicModel:
            name = "fixture-deepseek"

            def complete_json(self, task, prompt, payload, **kwargs):
                if task == "extract_operating_memory":
                    extract_dates_seen.append(payload["session_date"])
                    seen_active_states.append(payload["existing_entities"])
                    content = payload["content"]
                    if "Boston" in content:
                        return {
                            "assertions": [
                                {
                                    "operation": "upsert",
                                    "subject": "User",
                                    "subject_type": "person",
                                    "relation": "home_city",
                                    "object": None,
                                    "object_type": None,
                                    "value": "Boston",
                                    "condition": "",
                                    "fact": "User lives in Boston.",
                                    "quote": "I have been living in Boston for three years now.",
                                    "confidence": 0.95,
                                },
                                {
                                    "operation": "upsert",
                                    "subject": "User",
                                    "subject_type": "person",
                                    "relation": "hallucinated_pet",
                                    "object": None,
                                    "object_type": None,
                                    "value": "Golden Retriever",
                                    "condition": "",
                                    "fact": "Hallucinated pet.",
                                    "quote": "NOT PRESENT IN TRANSCRIPT",
                                    "confidence": 0.9,
                                },
                            ],
                            "role_memories": [],
                        }, {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}
                    if "Seattle" in content:
                        return {
                            "assertions": [{
                                "operation": "upsert",
                                "subject": "User",
                                "subject_type": "person",
                                "relation": "home_city",
                                "object": None,
                                "object_type": None,
                                "value": "Seattle",
                                "condition": "",
                                "fact": "User relocated to Seattle.",
                                "quote": "I relocated to Seattle last week for a new job!",
                                "confidence": 0.95,
                            }],
                            "role_memories": [],
                        }, {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155}
                    return {
                        "assertions": [{
                            "operation": "keep_unchanged",
                            "subject": "User",
                            "subject_type": "person",
                            "relation": "home_city",
                            "object": None,
                            "object_type": None,
                            "value": "unchanged",
                            "condition": "",
                            "fact": "Living situation unchanged.",
                            "quote": "My living situation remains unchanged since March.",
                            "confidence": 0.9,
                        }],
                        "role_memories": [],
                    }, {"prompt_tokens": 110, "completion_tokens": 30, "total_tokens": 140}
                if task == "public_memory_reader":
                    reader_payloads.append(payload)
                    return {"answer": "The user currently lives in Seattle after moving from Boston."}, {
                        "prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220,
                    }
                raise AssertionError("Unexpected task " + task)

        adapter = OperatingMemoryAdapter(
            embedder=object(),
            reranker=type("R", (), {"name": "fixture-reranker"})(),
            reader=DeterministicModel(),
            top_k=16,
            max_chars=2400,
            candidate_limit=48,
            reader_profile="v0.1",
            max_extract_sessions=6,
            max_memory_chars=800,
        )

        with patch(
            "evaluation.public_benchmarks.memory_adapters.hybrid_context",
            return_value=(stub_chunks, {"history_chunks": 3, "candidate_count": 3}),
        ):
            result = adapter.answer(view)

        # 1. Extracted strictly in chronological order (oldest -> newest) despite reverse reranker order.
        self.assertEqual(
            extract_dates_seen,
            ["2023/01/01 (Sun) 10:00", "2023/03/15 (Wed) 14:30", "2023/04/10 (Mon) 18:00"],
        )
        # 2. M1 v4 active_states propagated to later sessions.
        self.assertEqual(seen_active_states[0], [])
        self.assertEqual(seen_active_states[1][0]["active_states"][0]["value"], "Boston")
        self.assertEqual(seen_active_states[2][0]["active_states"][0]["value"], "Seattle")

        # 3. Real SQLite bi-temporal graph recorded supersession + conflict + dropped hallucinated quote + kept Seattle.
        mem = result["memory"]
        self.assertEqual(mem["extracted_sessions"], 3)
        self.assertEqual(mem["extract_calls"], 3)
        self.assertEqual(mem["extract_errors"], 0)
        self.assertEqual(mem["dropped_quotes"], 1)
        self.assertEqual(mem["active_edges"], 1)
        self.assertEqual(mem["superseded_edges"], 1)
        self.assertEqual(mem["open_conflicts"], 1)

        # 4. Transparent token accounting: extract (140+155+140=435) + reader (220) = 655.
        self.assertEqual(mem["extract_usage"]["total_tokens"], 435)
        self.assertEqual(mem["total_usage"]["total_tokens"], 655)

        # 5. Reader received bi-temporal memory ledger with explicit supersession + stayed within max_chars.
        contexts = reader_payloads[0]["history"]
        self.assertLessEqual(sum(len(c["text"]) for c in contexts), 2400)
        mem_blocks = [c for c in contexts if c.get("kind") == "operating_memory"]
        self.assertEqual(len(mem_blocks), 1)
        self.assertEqual(mem_blocks[0]["session_id"], "s-update")
        self.assertIn("Seattle", mem_blocks[0]["text"])
        self.assertIn("superseded earlier: Boston on 2023/01/01 (Sun) 10:00", mem_blocks[0]["text"])
        self.assertNotIn("Golden Retriever", mem_blocks[0]["text"])

    @unittest.skipUnless(HAS_BM25, "rank_bm25 not installed in this environment")
    def test_hybrid_rag_adapter_runs_real_bm25_dense_reranker(self):
        from evaluation.public_benchmarks.memory_adapters import HybridRagMemory

        class Embedder:
            device = "cpu"
            def embed(self, texts):
                return [[1.0, 0.0] for _ in texts]

        class Reranker:
            name = "fixture-reranker"
            device = "cpu"
            def rerank(self, q, docs):
                return [1.0 if "Seattle" in d else 0.1 for d in docs]

        class Reader:
            def complete_json(self, task, prompt, payload, **kwargs):
                return {"answer": "Seattle"}, {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}

        adapter = HybridRagMemory(Embedder(), Reranker(), Reader(), top_k=2, max_chars=2000, candidate_limit=48)
        result = adapter.answer(self._sample_view())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["contexts"][0]["session_id"], "s-update")

    def test_prepare_plan_file_enforces_dev_partition_and_dataset_hash(self):
        from evaluation.public_benchmarks.__main__ import prepare, read_plan
        from evaluation.public_benchmarks.common import file_hash, select_ids

        rows = []
        for i in range(20):
            rows.append({
                "question_id": f"q-{i:03d}",
                "question_type": "knowledge-update",
                "question": f"Question {i}?",
                "question_date": "2023/05/01 (Mon) 09:00",
                "answer": "ans",
                "answer_session_ids": ["sess-1"],
                "haystack_session_ids": ["sess-1"],
                "haystack_dates": ["2023/01/01 (Sun) 10:00"],
                "haystack_sessions": [[{"role": "user", "content": f"fact {i}"}]],
            })
        dev_ids = select_ids([r["question_id"] for r in rows], count=None, partition="dev")
        holdout_ids = select_ids([r["question_id"] for r in rows], count=None, partition="holdout")
        self.assertTrue(dev_ids and holdout_ids)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "longmemeval-s"
            data_dir.mkdir()
            data_file = data_dir / "longmemeval.json"
            data_file.write_text(json.dumps(rows), encoding="utf-8")
            data_sha = file_hash(data_file)
            manifest = {"files": [{"file": "longmemeval.json", "sha256": data_sha}]}

            good_plan_file = root / "dev-plan.json"
            good_plan_file.write_text(json.dumps({
                "protocol": "test-stratified-dev",
                "dataset_sha256": data_sha,
                "cases": [{"id": dev_ids[0]}, {"id": dev_ids[1]}],
            }), encoding="utf-8")

            bad_holdout_plan = root / "bad-holdout-plan.json"
            bad_holdout_plan.write_text(json.dumps({
                "protocol": "test-holdout",
                "dataset_sha256": data_sha,
                "cases": [{"id": holdout_ids[0]}],
            }), encoding="utf-8")

            with patch("evaluation.public_benchmarks.__main__.verify", return_value=(data_dir, manifest)):
                out_dir = root / "out"
                plan = prepare("longmemeval-s", root, out_dir, partition="dev", plan_file=good_plan_file)
                self.assertEqual(plan["ids"], dev_ids[:2])
                loaded, _ = read_plan(out_dir, root)
                self.assertEqual(loaded["ids"], dev_ids[:2])

                with self.assertRaises(ValueError):
                    prepare("longmemeval-s", root, root / "out-bad", partition="dev", plan_file=bad_holdout_plan)
