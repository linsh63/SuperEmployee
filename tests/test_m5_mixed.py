import contextlib
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation.m5_mixed.__main__ import main, run_replay
from evaluation.m5_mixed.contract import freeze_bundle, load_dataset
from evaluation.m5_mixed.current import CurrentReplay
from evaluation.m5_mixed.replay import evaluate_baseline, frozen_process, runtime_view
from evaluation.m5_mixed.scoring import score_qa, score_write, select_checkpoints, semantic_pass
from harness.backend.store import StoreError
from test_m5_mixed_contract import write_split


class Embedder:
    name = "fixture"

    def embed(self, items):
        return [[1.0, 0.0] for _ in items]


class Model:
    name = "fixture"

    def complete(self, task, payload):
        if task == "route":
            return {"action": "search", "project_ids": [payload["selected_project_ids"][0]],
                    "query": payload["question"]}
        return {"status": payload.get("required_status") or "answered", "answer": "引用记录。",
                "citation_ids": [item["id"] for item in payload.get("evidence", [])]}


class Worker:
    def __init__(self, record_id):
        self.inputs = []
        self.record_id = record_id

    def evaluate(self, view, mode):
        self.inputs.append((view, mode))
        records = [] if mode == "direct" else [self.record_id]
        return {
            "answer": {"status": "answered", "answer": "核对完成。", "citations": []},
            "failure": None, "native_no_scope": {"code": "scope_required"} if mode == "old_harness" else None,
            "retrieval_candidate_record_ids": list(records), "model_context_record_ids": list(records),
            "cited_record_ids": list(records), "retrieved_contexts": [], "retrieval_degraded": False,
            "latency_ms": 2,
        }


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "bundle"
        write_split(self.dataset, "dev")
        write_split(self.dataset, "holdout")
        freeze_bundle(self.dataset, {"model": "fixture"})
        self.runtime, self.gold, self.manifest = load_dataset(self.dataset, "dev")

    def test_pilot_and_all_cover_every_category_and_keep_order(self):
        checkpoint = self.runtime["checkpoints"][0]
        for number in range(30):
            self.runtime["checkpoints"].append(
                dict(checkpoint, id=f"more-{number}", category=f"group-{number % 6}",
                     kind=("write" if number % 6 < 3 else "delivery")))
        pilot = select_checkpoints(self.runtime, pilot=True)
        self.assertEqual(len(pilot), 24)
        self.assertEqual(len(select_checkpoints(self.runtime)), 31)
        self.assertEqual({(row["kind"], row["category"]) for row in pilot},
                         {(row["kind"], row["category"]) for row in self.runtime["checkpoints"]})
        self.assertEqual(pilot, sorted(pilot, key=lambda row: (datetime.fromisoformat(row["at"]), row["id"])))

    def test_plan_is_model_free_and_holdout_requires_acknowledgement(self):
        args = ["--dataset", str(self.dataset), "--pilot", "--plan"]
        with (contextlib.redirect_stdout(StringIO()) as output,
              patch("evaluation.m5_mixed.__main__.configured_model", side_effect=AssertionError("no API"))):
            self.assertEqual(main(args), 0)
        self.assertEqual(json.loads(output.getvalue())["qa_runs"], 3)
        with contextlib.redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            main([*args, "--split", "holdout"])
        self.assertIn("--allow-holdout", stderr.getvalue())

    def test_records_mode_replays_only_the_acknowledged_holdout_bundle(self):
        class RecordsModel(Model):
            def complete_json(self, task, prompt, payload, *, max_tokens):
                assert task == "attribute_segments"
                project = payload["projects"][0]["id"]
                return {"results": [
                    {"id": unit["id"], "parts": [{"quote": None, "kind": "fact", "project_ids": [project]}]}
                    for unit in payload["units"]
                ]}, {}

            def complete(self, task, payload):
                if task == "classify_request":
                    return {"action": "work", "work_reason": "team_evidence"}
                if task == "interpret":
                    return {"intent": "current"}
                if task == "select_projects":
                    return {"action": "select", "project_ids": [payload["evidence"][0]["project_id"]]}
                if task == "respond":
                    assert payload["records_only"] is True
                    assert any("记录 holdout" in item["text"] for item in payload["evidence"])
                return super().complete(task, payload)

        output = self.root / "records"
        args = ["--dataset", str(self.dataset), "--split", "holdout", "--current-only", "--all",
                "--evidence-mode", "records", "--output", str(output)]
        with (contextlib.redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit),
              patch("evaluation.m5_mixed.__main__.load_dataset") as load):
            main(args)
        load.assert_not_called()
        self.assertIn("--allow-holdout", stderr.getvalue())

        (self.dataset / "dev/containers/raw.txt").unlink()
        with (contextlib.redirect_stdout(StringIO()),
              patch("evaluation.m5_mixed.__main__.configured_model", return_value=RecordsModel()),
              patch("evaluation.m5_mixed.__main__.configured_embedder", return_value=Embedder())):
            self.assertEqual(main([*args, "--allow-holdout"]), 0)
        report = json.loads((output / "report.json").read_bytes())
        self.assertEqual(report["split"], "holdout")
        self.assertEqual(report["current_harness"]["evidence_mode"], "records")
        row, = report["rows"]
        self.assertEqual(row["checkpoint_id"], "checkpoint-holdout")
        self.assertEqual(row["run"]["cited_record_ids"], ["record-holdout"])
        self.assertTrue(row["score"]["deterministic_pass"])

    def test_dev_chain_selection_keeps_timeline_and_deduplicates_requests(self):
        row = self.runtime["checkpoints"][0]
        runtime = {**self.runtime, "checkpoints": [
            dict(row, id="one-later", chain_id="one", at="2026-11-30T15:00:00+08:00"),
            dict(row, id="other", chain_id="other"),
            dict(row, id="two-first", chain_id="two"),
            dict(row, id="one-earlier", chain_id="one"),
        ]}
        args = ["--dataset", str(self.dataset), "--current-only", "--chain", "two",
                "--chain", "one", "--chain", "two", "--plan"]
        with (patch("evaluation.m5_mixed.__main__.load_dataset", return_value=(runtime, self.gold, self.manifest)),
              contextlib.redirect_stdout(StringIO()) as output,
              patch("evaluation.m5_mixed.__main__.configured_model", side_effect=AssertionError("no API"))):
            self.assertEqual(main(args), 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["chain_ids"], ["one", "two"])
        self.assertEqual(plan["checkpoint_ids"], ["one-earlier", "two-first", "one-later"])

    def test_chains_share_only_the_reranker(self):
        first, second = [SimpleNamespace(qa=SimpleNamespace(retriever=SimpleNamespace(reranker=object())),
                                         evaluate=Mock(), store=object()) for _ in range(2)]
        with (contextlib.ExitStack() as stack,
              patch("evaluation.m5_mixed.current.ChainReplay", side_effect=[first, second])):
            replay = CurrentReplay(stack, self.runtime, self.dataset / "dev", Model(), Embedder())
            replay.evaluate({"id": "one", "kind": "qa", "chain_id": "one"})
            replay.evaluate({"id": "two", "kind": "qa", "chain_id": "two"})
        self.assertIs(first.qa.retriever.reranker, second.qa.retriever.reranker)
        self.assertIsNot(first.store, second.store)
        first.evaluate.assert_called_once()
        second.evaluate.assert_called_once()

    def test_chain_errors_do_not_start_the_model_or_open_holdout(self):
        args = ["--dataset", str(self.dataset), "--all", "--plan"]
        with (contextlib.redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit),
              patch("evaluation.m5_mixed.__main__.load_dataset", side_effect=AssertionError("do not load"))):
            main([*args, "--split", "holdout", "--allow-holdout", "--chain", "chain-dev"])
        self.assertIn("Dev", stderr.getvalue())
        with contextlib.redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            main([*args, "--chain", "unknown"])
        self.assertIn("unknown", stderr.getvalue())
        with (contextlib.redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit),
              patch("evaluation.m5_mixed.__main__.load_dataset", side_effect=AssertionError("do not load"))):
            main([*args, "--chain", "a", "--chain", "b", "--chain", "c"])
        self.assertIn("at most two", stderr.getvalue())

    def test_chain_run_forwards_selection_without_all_or_pilot(self):
        args = ["--dataset", str(self.dataset), "--chain", "chain-dev"]
        with (patch("evaluation.m5_mixed.__main__.configured_model", return_value=Model()),
              patch("evaluation.m5_mixed.__main__.run_replay", return_value={"status": "completed"}) as replay,
              contextlib.redirect_stdout(StringIO())):
            self.assertEqual(main(args), 0)
        self.assertEqual(replay.call_args.kwargs["chain_ids"], ["chain-dev"])
        self.assertEqual([row["id"] for row in replay.call_args.args[4]], ["checkpoint-dev"])

    def test_dev_checkpoint_plan_runs_only_the_requested_rows_without_loading_a_model(self):
        args = ["--dataset", str(self.dataset), "--current-only", "--plan",
                "--checkpoint", "checkpoint-dev", "--checkpoint", "checkpoint-dev"]
        with (contextlib.redirect_stdout(StringIO()) as output,
              patch("evaluation.m5_mixed.__main__.configured_model", side_effect=AssertionError("no API"))):
            self.assertEqual(main(args), 0)
        plan = json.loads(output.getvalue())
        self.assertEqual((plan["checkpoint_ids"], plan["qa_runs"]), (["checkpoint-dev"], 1))
        with (contextlib.redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit),
              patch("evaluation.m5_mixed.__main__.load_dataset", side_effect=AssertionError("do not open"))):
            main([*args, "--split", "holdout", "--allow-holdout"])
        self.assertIn("--checkpoint is Dev only", stderr.getvalue())
        with contextlib.redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            main([*args, "--checkpoint", "unknown"])
        self.assertIn("unknown Dev checkpoint IDs: unknown", stderr.getvalue())

    def test_raw_chat_prefix_preserves_envelope_and_rechecks_scope_revocation(self):
        folder = self.dataset / "dev"
        container = self.runtime["containers"][0]
        checkpoint = self.runtime["checkpoints"][0]
        original = "09:00 甲：第一条\n\n12:00 乙：未来记录".encode()
        first = "09:00 甲：第一条".encode()
        path = folder / container["path"]
        path.write_bytes(original)
        container["kind"] = "chat"
        container["records"][0].update(byte_start=len("09:00 甲：".encode()), byte_end=len(first))
        container["records"].append({"id": "future", "at": "2026-11-30T12:00:00+08:00",
                                     "byte_start": len("09:00 甲：第一条\n\n12:00 乙：".encode()), "byte_end": len(original)})
        checkpoint["container_id"] = container["id"]
        view = runtime_view(self.runtime, folder, checkpoint)
        self.assertEqual(view["scope"], ["p1"])
        self.assertEqual(view["documents"][0]["body"], first.decode())
        self.assertEqual(view["documents"][0]["anchors"], [("record-dev", len("09:00 甲："), len(first.decode()))])
        self.runtime["events"].append({"id": "revoke", "chain_id": checkpoint["chain_id"],
                                       "kind": "membership_revoked", "at": checkpoint["at"],
                                       "payload": {"target_actor_id": "a1", "project_id": "p1"}})
        revoked = runtime_view(self.runtime, folder, checkpoint)
        self.assertEqual(revoked["documents"], [])
        self.assertEqual(revoked["scope"], [])

    def test_real_original_stack_and_separate_no_scope_probe_with_fake_model(self):
        checkpoint = self.runtime["checkpoints"][0]
        view = runtime_view(self.runtime, self.dataset / "dev", checkpoint)
        direct = evaluate_baseline(view, "direct", Model(), Embedder())
        self.assertEqual(direct["model_tasks"], ["direct"])
        self.assertEqual(direct["model_context_record_ids"], [])
        for mode in ("raw_rag", "old_harness"):
            with self.subTest(mode=mode):
                run = evaluate_baseline(view, mode, Model(), Embedder())
                self.assertEqual(run["answer"]["status"], "answered")
                self.assertEqual(run["model_context_record_ids"], ["record-dev"])
                self.assertEqual(run["cited_record_ids"], ["record-dev"])
                self.assertEqual(run["model_tasks"][-1], "respond")
                if mode == "old_harness":
                    self.assertEqual(run["native_no_scope"], {"http_status": 422, "code": "scope_required"})
                    self.assertEqual(run["model_tasks"][0], "route")

    def test_resume_skips_completed_model_calls_and_preserves_unsupported_states(self):
        worker = Worker("record-dev")
        output = self.root / "results"
        checkpoint = self.runtime["checkpoints"][0]
        write = dict(checkpoint, kind="write", id="write-dev")
        self.gold["checkpoints"].append({"id": write["id"]})
        selected = [checkpoint, write]

        @contextlib.contextmanager
        def factory(*args, **kwargs):
            yield worker

        with contextlib.redirect_stdout(StringIO()):
            first = run_replay(self.dataset, self.runtime, self.gold, self.manifest, selected, output, Model(),
                               worker_factory=factory)
            second = run_replay(self.dataset, self.runtime, self.gold, self.manifest, selected, output, Model(),
                                worker_factory=factory)
        self.assertEqual(len(worker.inputs), 3)
        self.assertEqual(set(worker.inputs[0][0]), {"question", "at"})
        self.assertEqual(first, second)
        self.assertEqual(second["summary"]["old_harness"]["write_not_supported"], 1)
        self.assertEqual(second["summary"]["old_harness"]["native_no_scope"], {"scope_required": 1})
        with self.assertRaisesRegex(ValueError, "resume metadata"):
            run_replay(self.dataset, self.runtime, self.gold, self.manifest, selected, output,
                       SimpleNamespace(name="other"), worker_factory=factory)
        with self.assertRaisesRegex(ValueError, "resume metadata"):
            run_replay(self.dataset, self.runtime, self.gold, self.manifest, selected, output,
                       Model(), worker_factory=factory, chain_ids=["chain-dev"])

    def test_current_only_runs_no_legacy_worker_and_retries_independent_judge(self):
        output = self.root / "current"
        self.runtime["checkpoints"] = self.runtime["checkpoints"][:1]
        worker = Worker("record-dev")
        case = worker.evaluate({}, "current_harness")
        case["focus_context_record_ids"] = ["record-dev"]
        verdict = SimpleNamespace(model=Model(), family="judge-test")
        verdict.evaluate = Mock(side_effect=[StoreError(503, "model_unavailable"), {"result": "valid"}])
        with (patch("evaluation.m5_mixed.__main__.CurrentReplay") as replay,
              patch("evaluation.m5_mixed.__main__.semantic_pass", return_value=True),
              contextlib.redirect_stdout(StringIO())):
            replay.return_value.evaluate.return_value = case
            report = run_replay(self.dataset, self.runtime, self.gold, self.manifest,
                                self.runtime["checkpoints"], output, Model(), verdict, current_only=True,
                                embedder=Embedder(), worker_factory=lambda *a, **k: self.fail("legacy worker opened"))
            resumed = run_replay(self.dataset, self.runtime, self.gold, self.manifest,
                                 self.runtime["checkpoints"], output, Model(), verdict, current_only=True,
                                 embedder=Embedder(), worker_factory=lambda *a, **k: self.fail("legacy worker opened"))
        self.assertEqual(list(report["summary"]), ["current_harness"])
        self.assertEqual(report["status"], "completed")
        self.assertEqual(verdict.evaluate.call_count, 2)
        self.assertEqual(replay.return_value.evaluate.call_count, 1)
        self.assertEqual(report, resumed)

    def test_matter_scoring_rejects_split_and_merge_and_requires_durable_worker_action(self):
        state = {"record_id": "r1", "project_ids": ["p"], "classification": "proposal", "matter_id": "group"}
        records = {"r1": state, "r2": {"matter_id": "group"}, "r3": {"matter_id": "other"}}
        expected = {"expected_state": state,
                    "expected_actions": [{"kind": "observe_change", "record_id": "r1", "matter_id": "group"}]}
        event = {"classification": "proposal", "project_ids": ["p"], "fact_indexed": False,
                 "matter_id": "db-id", "matter_event_status": "linked"}
        run = {"records": {"r1": [event]}, "matters": {"db-id": {"project_id": "p", "record_ids": ["r1", "r2"]}}}
        self.assertTrue(score_write(run, expected, records)["deterministic_pass"])
        run["matters"]["db-id"]["record_ids"] = ["r1", "r2", "r3"]
        self.assertFalse(score_write(run, expected, records)["persistent_matter_ok"])
        run["matters"] = {"db-id": {"project_id": "p", "record_ids": ["r1"]},
                          "new-id": {"project_id": "p", "record_ids": ["r2"]}}
        self.assertFalse(score_write(run, expected, records)["persistent_matter_ok"])
        del run["matters"]["new-id"]
        event["matter_event_status"] = "needs_review"
        self.assertFalse(score_write(run, expected, records)["automatic_event_action_ok"])

    def test_archived_subprocess_runs_pinned_legacy_app_against_loopback_model(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                request = json.loads(raw)
                payload = json.loads(request["messages"][-1]["content"])
                task = (
                    "route" if "project_catalog" in payload else "respond" if "evidence" in payload else "direct"
                )
                requests.append((task, payload))
                response = {"choices": [{"message": {"content": json.dumps(Model().complete(task, payload))}}]}
                body = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                checkpoint = self.runtime["checkpoints"][0]
                view = runtime_view(self.runtime, self.dataset / "dev", checkpoint)
                env = {
                    "DEEPSEEK_API_KEY": "loopback-test",
                    "DEEPSEEK_MODEL": "fixture",
                    "DEEPSEEK_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                    "HARNESS_EMBEDDING_CACHE": str(self.root / "unused-model-cache"),
                    "HARNESS_DISABLE_RERANK": "1",
                    "NO_PROXY": "127.0.0.1",
                    "no_proxy": "127.0.0.1",
                }
                with patch.dict(os.environ, env), frozen_process(self.root, timeout=3) as worker:
                    direct = worker.evaluate({"question": view["question"], "at": view["at"]}, "direct")
                    rag = worker.evaluate(view, "raw_rag")
                    old = worker.evaluate(view, "old_harness")
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual([item[0] for item in requests], ["direct", "respond", "route", "respond"])
        self.assertNotIn("evidence", requests[0][1])
        self.assertNotIn("answer_facts", requests[-1][1])
        self.assertEqual(direct["model_context_record_ids"], [])
        self.assertEqual(rag["cited_record_ids"], ["record-dev"])
        self.assertEqual(old["cited_record_ids"], ["record-dev"])
        self.assertEqual(old["native_no_scope"], {"http_status": 422, "code": "scope_required"})

    def test_same_container_wrong_project_counts_at_distinct_stages(self):
        record = self.gold["records"][0]
        other = {"record_id": "outside", "project_ids": ["p2"], "classification": "fact"}
        records = {row["record_id"]: row for row in (record, other)}
        expected = dict(self.gold["checkpoints"][0], forbidden_record_ids=["outside"])
        run = Worker(record["record_id"]).evaluate({}, "old_harness")
        run["retrieval_candidate_record_ids"].append("outside")
        candidate_only = score_qa(run, expected, records, mode="old_harness")
        self.assertTrue(candidate_only["deterministic_pass"])
        self.assertEqual(candidate_only["cross_project_records"]["candidates"], ["outside"])
        run["model_context_record_ids"].append("outside")
        score = score_qa(run, expected, records, mode="old_harness")
        self.assertFalse(score["deterministic_pass"])
        self.assertEqual(score["forbidden_records"]["context"], ["outside"])

    def test_retrieval_stage_scores_keep_evidence_groups_and_skipped_stages_separate(self):
        gold = self.gold["records"][0]
        key = gold["record_id"]
        records = {key: gold, "extra": {"project_ids": gold["project_ids"]}, "outside": {"project_ids": ["p2"]}}
        expected = dict(self.gold["checkpoints"][0], required_any_of=[[key, "extra"]],
                        forbidden_record_ids=["outside"])
        run = Worker(key).evaluate({}, "old_harness")
        run["retrieval_stages"] = {"initial_recall": [key, "extra"], "pre_rerank_top": [key],
                                   "post_rerank_top": [key, "extra", "outside"], "answer_context": []}
        scores = score_qa(run, expected, records, mode="old_harness")["retrieval_stage_metrics"]
        self.assertEqual(scores["initial_recall"]["coverage"], 1.0)
        self.assertTrue(scores["initial_recall"]["complete"])
        self.assertEqual(scores["pre_rerank_top"]["coverage"], 0.5)
        self.assertFalse(scores["pre_rerank_top"]["complete"])
        self.assertTrue(scores["post_rerank_top"]["complete"])
        self.assertEqual(scores["post_rerank_top"]["cross_project_records"], ["outside"])
        self.assertEqual(scores["post_rerank_top"]["forbidden_records"], ["outside"])
        self.assertNotIn("answer_context", score_qa({**run, "retrieval_stages": {}}, expected, records,
                                                    mode="old_harness").get("retrieval_stage_metrics", {}))

    def test_judge_must_cover_every_atomic_fact_and_forbidden_claim(self):
        expected = dict(self.gold["checkpoints"][0], forbidden_facts=["错误说法"])
        verdict = {"fact_verdicts": [{"supported": True}], "forbidden_verdicts": []}
        with self.assertRaisesRegex(ValueError, "incomplete judge"):
            semantic_pass(verdict, expected)
        verdict["forbidden_verdicts"] = [{"index": 0, "violated": True}]
        self.assertFalse(semantic_pass(verdict, expected))
        verdict["forbidden_verdicts"][0]["violated"] = False
        self.assertTrue(semantic_pass(verdict, expected))

    def test_judge_existing_report_scores_qa_rows_into_fresh_output_without_replaying(self):
        from evaluation.m5_mixed.__main__ import judge_existing_report

        unjudged_dir = self.root / "unjudged"
        unjudged = run_replay(
            self.dataset, self.runtime, self.gold, self.manifest,
            select_checkpoints(self.runtime), unjudged_dir,
            SimpleNamespace(name="deepseek-chat", endpoint="https://example.test"),
            worker_factory=lambda *args, **kwargs: contextlib.nullcontext(Worker(self.gold["records"][0]["record_id"])),
        )
        self.assertEqual(unjudged["status"], "completed")
        self.assertIsNone(unjudged["summary"]["raw_rag"]["semantic_pass"])

        stub_judge = SimpleNamespace(
            family="openai",
            model=SimpleNamespace(name="gpt-4o-mini", endpoint="https://judge.test", timeout=30),
            evaluate=lambda row, generation_model: {
                "fact_verdicts": [{"supported": True} for _ in row["expected"]["answer_facts"]],
                "forbidden_verdicts": [{"index": i, "violated": False} for i in range(len(row["expected"]["forbidden"]))],
                "clarification_or_refusal_adequate": True,
            },
        )
        judged_dir = self.root / "judged"
        judged = judge_existing_report(
            unjudged_dir / "report.json", self.runtime, self.gold, self.manifest, judged_dir, stub_judge
        )
        self.assertEqual(judged["status"], "completed")
        self.assertEqual(judged["summary"]["raw_rag"]["judged"], 1)
        self.assertEqual(judged["summary"]["raw_rag"]["semantic_pass"], 1)
        self.assertEqual(judged["summary"]["raw_rag"]["verified_task_pass"], 1)
        self.assertIn("Semantic pass", (judged_dir / "summary.md").read_text(encoding="utf-8"))
        # Original unjudged report remains immutable.
        self.assertIsNone(json.loads((unjudged_dir / "report.json").read_text(encoding="utf-8"))["judge"])
