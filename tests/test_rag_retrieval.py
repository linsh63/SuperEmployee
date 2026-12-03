import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.m4.replay import indexed_record_spans
from harness.backend.knowledge import ChangeService
from harness.backend.storage import Database
from harness.backend.store import BackendStore
from harness.qa.chunking import chunk_document
from harness.qa.providers import LocalBGE, LocalReranker
from harness.qa.retrieval import SQLiteRetriever, _select_evidence, _sigmoid, chunks
from harness.qa.service import AnswerService
from test_qa import QA_TIMINGS, TestEmbeddings, TestModel


class ChunkingTests(unittest.TestCase):
    def test_fenced_html_comment_does_not_create_a_record_boundary(self):
        text = ("# 正式章节\r\n\r\n```markdown\r\n<!-- 示例注释 -->\r\n# 示例标题\r\n```\r\n"
                "后续规则保留在正式章节。\r\n<!-- second-record -->\r\n另一个记录。")
        first, second = chunk_document(text, filename="rules.md")
        self.assertIn("<!-- 示例注释 -->", first.body)
        self.assertIn("后续规则保留在正式章节。", first.body)
        self.assertIn("章节：正式章节", first.body)
        self.assertNotIn("章节：示例标题", second.body)
        self.assertIn("另一个记录。", second.body)

    def test_compact_table_empty_edge_cells_still_repeat_the_header(self):
        header = "||规则|\n|---|---|"
        rows = [f"||TPOL{i:03d} {'住宿标准' * 60}|" for i in range(5)]
        source = "\n".join([header, *rows])
        specs = chunk_document(source, filename="ledger.md")
        self.assertGreater(len(specs), 1)
        self.assertTrue(all(header in spec.body for spec in specs))
        self.assertTrue(all(any(row in spec.body for spec in specs) for row in rows))

    def test_json_record_offsets_follow_the_last_duplicate_field(self):
        source = '{"messages": 1, "messages": [{"id":"record-1","text":"正式记录"}]}'
        specs = chunk_document(source, filename="chat.json")
        self.assertEqual(len(specs), 1)
        self.assertIn("正式记录", specs[0].body)
        self.assertEqual(json.loads(source[specs[0].char_start:specs[0].char_end])["id"], "record-1")
        self.assertEqual(indexed_record_spans(source, "chat_json", ["record-1"])[0][:2],
                         (specs[0].char_start, specs[0].char_end))

    def test_table_chunks_keep_whole_rows_and_exact_record_ranges(self):
        header = "| 编号 | 职级 | 规则 |\n| --- | --- | --- |\n"
        table_rows = [f"| TPOL{i:03d} | 最高职级 7 | {'限额条款' * 25} |" for i in range(1, 10)]
        text = ("<!-- ledger-r1 -->\n# 差旅\n## 住宿\n\n" + header + "\n".join(table_rows)
                + "\n\n<!-- ledger-r2 -->\n## 报销\n\n给财务提交发票。\n")
        specs = chunk_document(text, filename="台账.md")
        tables = [spec for spec in specs if header.strip() in spec.body]
        self.assertGreater(len(tables), 1)
        self.assertIn(table_rows[3], next(spec.body for spec in tables if "TPOL004" in spec.body))
        self.assertTrue(all("章节：差旅 > 住宿" in spec.body for spec in tables))
        self.assertEqual([line for spec in tables for line in text[spec.char_start:spec.char_end].splitlines()
                          if "TPOL" in line], table_rows)
        self.assertTrue(text[tables[1].char_start:tables[1].char_end].startswith("| TPOL"))
        spans = indexed_record_spans(text, "markdown", ["ledger-r1", "ledger-r2"])
        self.assertEqual([[rid for lo, hi, rid in spans if spec.char_start < hi and spec.char_end > lo]
                          for spec in specs], [["ledger-r1"]] * len(tables) + [["ledger-r2"]])

    def test_prose_chunks_reuse_whole_sentences_within_each_section(self):
        sentences = [f"第{i}条规定" + "完整的中文句子" * 11 + "。" for i in range(18)]
        text = "# 流程\n### A组\n" + "".join(sentences) + "\n## 第二节\n仅在另一个章节。"
        specs = chunk_document(text, filename="流程.md")
        prose = specs[:-1]
        self.assertGreater(len(prose), 1)
        self.assertTrue(all("章节：流程 > A组" in spec.search_text for spec in prose))
        for left, right in zip(prose, prose[1:]):
            overlap = text[right.char_start:left.char_end]
            self.assertTrue(overlap.startswith("第") and overlap.endswith("。"))
            self.assertLessEqual(len(overlap), 100)
        self.assertTrue(all(text[spec.char_start:spec.char_end].endswith("。") for spec in specs))
        self.assertIn("章节：流程 > 第二节", specs[-1].body)
        self.assertTrue(all(isinstance(body, str) for body in chunks(text)))

    def test_json_chunks_preserve_record_offsets_and_display_metadata(self):
        for field, format_, metadata, label in (
            ("messages", "chat_json", {"speaker": "林岚"}, "发言人：林岚"),
            ("minutes", "meeting_json", {"agenda": "交通"}, "议题：交通"),
            ("decisions", "decision_json", {"version": "v2"}, "版本：v2"),
        ):
            with self.subTest(field=field):
                record = {"id": "record-1", "at": "2026-01-10", "text": "需审核。", **metadata}
                long_record = {"id": "record-2", "text": "这是一段中文规则正文。" * 90, **metadata}
                source = json.dumps({"title": "正式记录", field: [record, long_record]}, ensure_ascii=False)
                specs = chunk_document(source, filename="info.json")
                spans = indexed_record_spans(source, format_, ["record-1", "record-2"])
                self.assertGreater(len(specs), 2)
                for spec, (start, end, _) in zip(specs, [spans[0]] + [spans[1]] * (len(specs) - 1)):
                    self.assertIn("正式记录", spec.body)
                    self.assertIn(label, spec.body)
                    self.assertEqual((spec.char_start, spec.char_end), (start, end))
                self.assertTrue(all("需审核" not in spec.body for spec in specs[1:]))


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = BackendStore(self.root)
        self.admin = self.store.bootstrap_admin("owner@example.com", "testing-password")
        self.project = self.store.create_project(self.admin, "差旅")["id"]
        self.embedder = TestEmbeddings()
        self.retriever = SQLiteRetriever(self.store, self.embedder)

    def add(self, name, text, *, project=None, governed=False):
        return self.store.queue_import(self.admin, project or self.project, name, text, [],
                                       "project", "test", governed=governed)["id"]

    def index(self):
        while self.store.process_next():
            pass
        while self.retriever.index_next():
            pass

    def test_legacy_evidence_visibility_respects_snapshot_index_availability(self):
        with self.store.database.connect() as conn:
            previous = self.store.database.revision(conn)
        source = self.add("new.txt", "后来导入的标准。")
        self.index()
        refs = [{"source_id": source}]
        with self.store.database.connect() as conn:
            current = self.store.database.revision(conn)
            self.assertFalse(self.retriever.evidence_visible(
                conn, self.admin, [self.project], refs, snapshot=(previous, 100)))
            self.assertTrue(self.retriever.evidence_visible(
                conn, self.admin, [self.project], refs, snapshot=(current, 100)))

    def test_invalid_embedding_vectors_degrade_to_lexical_for_queries_and_indexing(self):
        source = self.add("policy.txt", "差旅报销标准。")
        with patch.object(self.embedder, "embed", return_value=[[float("nan"), 0.0]]):
            self.index()
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT dense_ready FROM qa_index WHERE source_id = ?", (source,)).fetchone()[0], 0)
            self.assertIsNone(conn.execute("SELECT vector FROM qa_chunks WHERE source_id = ?", (source,)).fetchone()[0])
        for vector in (None, [], [0.0, 0.0], [float("inf"), 1.0], [1e100, 1.0]):
            with self.subTest(vector=vector), patch.object(self.embedder, "embed", return_value=[vector]):
                evidence, trace = self.retriever.search(self.admin, [self.project], "差旅报销标准")
                self.assertEqual({row["source_id"] for row in evidence}, {source})
                self.assertEqual(trace["degraded_reason"], "embedding_encoding_failed")
                self.assertEqual(trace["vector_ids"], [])

    def test_legacy_invalid_indexed_vectors_are_excluded_from_dense_candidates(self):
        from array import array

        source = self.add("policy.txt", "差旅报销标准。")
        self.index()
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE qa_chunks SET vector = ? WHERE source_id = ?",
                         (array("f", [float("nan"), 1.0]).tobytes(), source))
        for use_numpy in (True, False):
            with self.subTest(use_numpy=use_numpy):
                if use_numpy:
                    evidence, trace = self.retriever.search(self.admin, [self.project], "差旅报销标准")
                else:
                    with patch("harness.qa.retrieval._np", None):
                        evidence, trace = self.retriever.search(self.admin, [self.project], "差旅报销标准")
                self.assertEqual({row["source_id"] for row in evidence}, {source})
                self.assertEqual(trace["vector_ids"], [])

    def test_loose_questions_and_exact_identifier_search(self):
        matching = self.add("limits.txt", "TPOL004 对应住宿 1000。HT-2023-00002 对应合同正本。")
        self.add("similar.txt", "请问这边什么可以现在的了。TPOL0041。HT 2023 00002 不是该合同。")
        self.index()
        self.assertEqual(self.retriever._query_terms("请问 的 呢 现在")[0], ["请问", "的", "呢", "现在"])
        for identifier in ("TPOL004", "HT-2023-00002"):
            with self.subTest(identifier=identifier):
                query = f"请问 咱们 这边 现在 的 {identifier} 呢"
                terms, _ = self.retriever._query_terms(query)
                self.assertNotIn("请问", terms)
                self.assertNotIn("现在", terms)
                evidence, trace = self.retriever.search(self.admin, [self.project], query, limit=1)
                self.assertEqual(evidence[0]["source_id"], matching)
                self.assertTrue(trace["lexical_ids"][0].startswith(matching + ":"))
                self.assertFalse(trace["reranked"])

    def test_wider_pool_is_reranked_with_only_authorized_natural_text(self):
        for i in range(34):
            self.add(f"policy-{i:02d}.md", f"# 差旅\n\n报销标准。住宿收据规则{i}。")
        self.add("target.md", "报销标准。关键结果。")
        other = self.store.create_project(self.admin, "外部")["id"]
        private = self.add("private.md", "报销标准。不可进入候选。", project=other)
        draft = self.add("draft.md", "报销标准。草案未生效。", governed=True)
        self.index()
        # Use the initial fused shortlist to find a lower-ranked candidate the mock can lift.
        seen = []

        class MockReranker:
            def rerank(self, query, documents):
                seen.extend(documents)
                return [-1000.0] * (len(documents) - 1) + [-0.1]

        self.retriever = SQLiteRetriever(self.store, self.embedder, reranker=MockReranker())
        evidence, trace = self.retriever.search(self.admin, [self.project], "报销标准", limit=8)
        self.assertEqual(len(seen), 24)
        self.assertGreaterEqual(len(trace["lexical_ids"]), 32)
        self.assertGreaterEqual(len(trace["vector_ids"]), 32)
        self.assertEqual(evidence[0]["text"], seen[-1])
        self.assertTrue(trace["reranked"])
        self.assertEqual(len(trace["shortlist_ids"]), 24)
        self.assertEqual(trace["pre_rerank_top_ids"], trace["shortlist_ids"][:8])
        self.assertEqual(trace["post_rerank_top_ids"][0], evidence[0]["id"])
        self.assertNotIn(evidence[0]["id"], trace["pre_rerank_top_ids"])
        self.assertEqual(trace["evidence_ids"], [item["id"] for item in evidence])
        self.assertTrue(all("报销标准。" in text for text in seen))
        self.assertFalse(any(item.startswith((private + ":", draft + ":"))
                             for key in ("lexical_ids", "vector_ids", "shortlist_ids", "pre_rerank_top_ids",
                                         "post_rerank_top_ids", "evidence_ids") for item in trace[key]))
        self.assertEqual(_sigmoid(-1000), 0.0)
        self.assertAlmostEqual(_sigmoid(-1), 0.26894, places=5)

    def test_source_limit_and_active_publication_survive_reranking(self):
        chat = self.add("chat.md", "\n\n".join(f"# 会话{i}\n\n差旅报销标准讨论{i}。" for i in range(10)))
        for i in range(5):
            self.add(f"aux-{i}.txt", f"差旅报销标准的补充说明{i}。")
        active = self.add("published.md", "差旅报销标准已正式发布。", governed=True)
        self.index()
        changes = ChangeService(self.store, None)
        change = changes.propose(self.admin, project_id=self.project, rule_key="travel",
                                 source_id=active)
        version = changes.publish(self.admin, change["id"], confirmed=True, effective_at=None, request_id="test")

        class MockReranker:
            def rerank(self, query, documents):
                return [2.5 if "chat.md" in doc else (1.7 if "published.md" in doc else 2) for doc in documents]

        ret = SQLiteRetriever(self.store, self.embedder, reranker=MockReranker())
        evidence, _ = ret.search(self.admin, [self.project], "差旅报销标准", limit=8)
        self.assertLessEqual(sum(item["source_id"] == chat for item in evidence), 3)
        self.assertIn(version["version_id"], {item["knowledge_version_id"] for item in evidence})
        chat_only = self.store.create_project(self.admin, "仅单一资料")["id"]
        self.add("blocks.md", "\n\n".join(f"# 对话{i}\n\n报销标准讨论{i}。" for i in range(6)), project=chat_only)
        self.index()
        evidence, _ = ret.search(self.admin, [chat_only], "报销标准", limit=5)
        self.assertEqual(len(evidence), 5)

    def test_same_query_retrieves_each_applicable_version_at_its_own_snapshot(self):
        old = self.add("old.txt", "项目差旅应在三个工作日内提交。", governed=True)
        new = self.add("new.txt", "项目差旅应在五个工作日内提交。", governed=True)
        self.index()
        service = ChangeService(self.store, None)
        first = service.propose(self.admin, project_id=self.project, rule_key="travel", source_id=old)
        published = service.publish(self.admin, first["id"], confirmed=True, effective_at=None, request_id="test")
        second = service.propose(self.admin, project_id=self.project, rule_key="travel", source_id=new,
                                 base_version_id=published["version_id"])
        now = datetime.now(timezone.utc)
        future = now + timedelta(days=1)
        service.publish(self.admin, second["id"], confirmed=True, effective_at=future.timestamp(), request_id="test")
        with self.store.database.connect() as conn:
            revision = self.store.database.revision(conn)
        for at, expected in ((now, old), (future, new)):
            with self.subTest(at=at):
                evidence, trace = self.retriever.search(self.admin, [self.project], "差旅什么时候提交？",
                                                        snapshot=(revision, at.timestamp()), channel="all")
                self.assertEqual({item["source_id"] for item in evidence}, {expected})
                for key in ("lexical_ids", "vector_ids", "shortlist_ids", "pre_rerank_top_ids", "post_rerank_top_ids"):
                    self.assertEqual({item.rsplit(":", 1)[0] for item in trace[key]}, {expected})

    def test_authority_reservation_requires_a_comparable_score(self):
        ranked = [{"id": candidate, "source_id": candidate, "knowledge_version_id": None}
                  for candidate in ("one", "two", "three", "rule")]
        ranked[-1]["knowledge_version_id"] = "active-version"
        scores = {"one": 1.0, "two": 0.95, "three": 0.92, "rule": 0.80}
        self.assertEqual([item["id"] for item in _select_evidence(ranked, scores, 3)],
                         ["one", "two", "rule"])
        scores["rule"] = 0.1
        self.assertEqual([item["id"] for item in _select_evidence(ranked, scores, 3)],
                         ["one", "two", "three"])

    def test_answer_trace_measures_reranker_without_changing_evidence(self):
        text = "差旅报销" + "完整证据条款" * 90
        self.add("travel.txt", text)
        self.index()
        qa = AnswerService(self.store, TestModel(), self.embedder)

        class MockReranker:
            def rerank(self, query, documents):
                return [1.0] * len(documents)

        qa.retriever.reranker = MockReranker()
        body = qa.answer(self.admin, "差旅报销", {"kind": "projects", "project_ids": [self.project]}, mode="rag")
        run = qa.run(self.admin, body["run_id"])
        self.assertTrue(QA_TIMINGS <= run["timings_ms"].keys())
        self.assertGreater(run["timings_ms"]["rerank"], 0.0)
        self.assertTrue(run["retrieval"][0]["reranked"])
        self.assertIn(text, qa.model.inputs[-1][1]["evidence"][0]["text"])

    def test_legacy_chunk_columns_migrate_once_and_worker_refreshes_offsets(self):
        source = self.add("legacy.md", "# 说明\n\n旧库存量内容。")
        self.index()
        with self.store.database.connect(write=True) as connection:
            for column in ("char_start", "char_end"):
                connection.execute(f"ALTER TABLE qa_chunks DROP COLUMN {column}")
        Database(self.root)
        Database(self.root)
        with self.store.database.connect() as connection:
            row = connection.execute("SELECT id, char_start, char_end FROM qa_chunks").fetchone()
            self.assertEqual(tuple(row), (source + ":1", None, None))
        self.assertTrue(self.retriever.index_next())
        self.assertFalse(self.retriever.index_next())
        with self.store.database.connect() as connection:
            row = connection.execute("SELECT char_start, char_end FROM qa_chunks").fetchone()
        self.assertEqual("# 说明\n\n旧库存量内容。"[row["char_start"]:row["char_end"]], "旧库存量内容。")

    def test_reranker_cache_probe_is_offline_and_missing_cache_falls_back(self):
        self.add("test.md", "差旅报销标准及住宿限额。")
        self.index()
        with (patch.dict("os.environ", {"HARNESS_EMBEDDING_CACHE": str(self.root),
                                        "HARNESS_RERANK_CACHE": str(self.root), "HARNESS_DISABLE_RERANK": "0"}),
              patch("fastembed.rerank.cross_encoder.TextCrossEncoder") as loader):
            model = LocalReranker(self.root)
            self.assertFalse(model.is_available())
            embedder = LocalBGE(self.root)
            ret = SQLiteRetriever(self.store, embedder)
            self.assertIsInstance(ret.reranker, LocalReranker)
            with patch.object(embedder, "embed", side_effect=self.embedder.embed):
                evidence, trace = ret.search(self.admin, [self.project], "差旅报销")
            self.assertTrue(evidence)
            self.assertFalse(trace["reranked"])
            self.assertFalse(trace["degraded"])
            folder = self.root / "models--onnx-community--bge-reranker-v2-m3-ONNX" / "snapshots" / "rev"
            (folder / "onnx").mkdir(parents=True)
            for name in ("onnx/model_int8.onnx", "tokenizer.json", "tokenizer_config.json"):
                (folder / name).write_text("local", encoding="utf-8")
            self.assertTrue(model.is_available())
            with (patch.dict("os.environ", {"HARNESS_DISABLE_RERANK": "1"}),
                  patch.object(embedder, "embed", side_effect=self.embedder.embed)):
                disabled, trace = ret.search(self.admin, [self.project], "差旅报销")
            self.assertEqual(disabled, evidence)
            self.assertFalse(trace["reranked"])
            loader.assert_not_called()

    def test_reranker_cpu_fallback_restores_scores_to_input_order(self):
        documents = ["差旅的完整长条款", "短", "中等规则"]
        calls = []

        def create(name, **kwargs):
            providers = kwargs["providers"]
            calls.append(providers)
            is_cuda = any(provider == "CUDAExecutionProvider"
                          or isinstance(provider, tuple) and provider[0] == "CUDAExecutionProvider"
                          for provider in providers)

            def score(query, inputs, *, batch_size):
                if is_cuda:
                    raise RuntimeError("CUDA inference failed")
                self.assertEqual(inputs, sorted(documents, key=len))
                self.assertGreater(batch_size, 0)
                return [float(len(item)) for item in inputs]

            session = SimpleNamespace(
                get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"] if is_cuda
                else ["CPUExecutionProvider"]
            )
            return SimpleNamespace(model=SimpleNamespace(model=session), rerank=score)

        with (patch.dict("os.environ", {"HARNESS_RERANK_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": "0"}),
              patch.object(LocalReranker, "_cuda_available", return_value=True),
              patch("fastembed.rerank.cross_encoder.TextCrossEncoder", side_effect=create),
              patch.object(LocalReranker, "_snapshot", return_value=self.root),
              patch.object(LocalReranker, "is_available", return_value=True)):
            reranker = LocalReranker(self.root)
            expected = [float(len(item)) for item in documents]
            self.assertEqual(reranker.rerank("差旅", documents), expected)
            self.assertEqual(reranker.rerank("差旅", documents), expected)
        self.assertEqual(reranker.device, "cpu")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1], ["CPUExecutionProvider"])

    def test_forced_cpu_uses_cpu_even_when_cuda_is_exposed(self):
        providers = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        scorer = SimpleNamespace(model=SimpleNamespace(model=providers),
                                 rerank=lambda query, documents, *, batch_size: [1.0])
        with (patch.dict("os.environ", {"HARNESS_RERANK_DEVICE": "cpu"}),
              patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]),
              patch("fastembed.rerank.cross_encoder.TextCrossEncoder", return_value=scorer) as loader,
              patch.object(LocalReranker, "is_available", return_value=True)):
            reranker = LocalReranker(self.root)
            self.assertEqual(reranker.rerank("差旅", ["完整规则"]), [1.0])
        self.assertEqual(loader.call_args.kwargs["providers"], ["CPUExecutionProvider"])
        self.assertEqual(reranker.device, "cpu")

    def test_reranker_availability_supports_fp16_only_and_a_loaded_model(self):
        with (patch.dict("os.environ", {"HARNESS_RERANK_DEVICE": "auto"}),
              patch.object(LocalReranker, "_cuda_available", return_value=True) as cuda):
            reranker = LocalReranker(self.root)
            with patch.object(reranker, "_snapshot",
                              side_effect=lambda filename: self.root if filename == reranker._cuda_model_file else None):
                self.assertTrue(reranker.is_available())
                cuda.return_value = False
                self.assertFalse(reranker.is_available())
                cuda.return_value = True
                cuda.reset_mock()
                reranker.requested_device = "cpu"
                self.assertFalse(reranker.is_available())
                cuda.assert_not_called()
                reranker._model = object()
                self.assertTrue(reranker.is_available())

    def test_empty_reranker_batch_does_not_load_models_or_check_cache(self):
        reranker = LocalReranker(self.root)
        with patch.object(reranker, "is_available") as available:
            self.assertEqual(reranker.rerank("差旅", []), [])
        available.assert_not_called()

    def test_cuda_invalid_scores_fall_back_to_cpu(self):
        reranker = LocalReranker(self.root)
        reranker._model = SimpleNamespace(rerank=lambda *args, **kwargs: [float("nan")])
        reranker.device = "cuda"

        def load_cpu(device):
            self.assertEqual(device, "cpu")
            reranker.device = device
            reranker._model = SimpleNamespace(rerank=lambda *args, **kwargs: [1.0])

        with patch.object(reranker, "_load_model", side_effect=load_cpu) as load:
            self.assertEqual(reranker.rerank("差旅", ["规则"]), [1.0])
        load.assert_called_once_with("cpu")

    def test_missing_cuda_library_is_detected_before_loading_a_model(self):
        with (patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}),
              patch("harness.qa.providers.sys.platform", "linux"),
              patch("onnxruntime.get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]),
              patch("harness.qa.providers.CDLL", side_effect=OSError("CUDA library missing"))):
            self.assertFalse(LocalReranker._cuda_available())
