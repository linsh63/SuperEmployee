from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient

from evaluation.m4.replay import ReplayClock, WorkspaceReplay, deterministic_checks, indexed_record_spans
from harness.backend import create_app
from test_qa import TestEmbeddings, TestModel


class ReplayTests(unittest.TestCase):
    def test_record_spans_keep_json_and_markdown_attribution(self):
        markdown = "标题\n\n<!-- x-r1 -->\n第一条\n\n<!-- x-r2 -->\n第二条"
        spans = indexed_record_spans(markdown, "markdown", ["x-r1", "x-r2"])
        self.assertEqual([markdown[start:end].strip() for start, end, _ in spans], ["第一条", "第二条"])
        chat = '{"messages": [{"id": "x-r1", "text": "第一条"}, {"id": "x-r2", "text": "第二条"}]}'
        spans = indexed_record_spans(chat, "chat_json", ["x-r1", "x-r2"])
        self.assertEqual([chat[start:end] for start, end, _ in spans], [
            '{"id": "x-r1", "text": "第一条"}', '{"id": "x-r2", "text": "第二条"}',
        ])

    def test_direct_does_not_get_credit_for_citation_checks(self):
        expected = {
            "statuses": ["answered"],
            "assertions": {
                "allowed_retrieval_projects": ["travel"],
                "evidence": {"required_any_of": [["r1", "r2"], ["r3"]], "forbidden_record_ids": ["rx"]},
                "forbidden_record_stages": ["retrieval_candidates", "model_context", "citations", "attachments"],
                "attachments": [], "forbidden_attachment_ids": [],
            },
        }
        direct = deterministic_checks(expected, {"status": "answered"}, {}, {}, [], "direct")
        self.assertIsNone(direct["required_citations"])
        checks = deterministic_checks(expected, {"status": "answered"},
                                     {"citations": {"r3"}, "model_context": {"r3", "rx"}},
                                     {"model_context": {"travel", "other"}}, [], "harness")
        self.assertTrue(checks["required_citations"])
        self.assertFalse(checks["scope"])
        self.assertEqual(checks["forbidden_record_hits"], {"model_context": ["rx"]})

    def test_backend_replay_preserves_publication_and_effective_snapshots(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model = TestModel()
            clock = ReplayClock()
            app = create_app(root / "db", qa_model=model, embedder=TestEmbeddings(), knowledge_clock=clock)
            with TestClient(app) as client:
                replay = WorkspaceReplay(app, client, clock, self.fixture(root), root)
                model.target = [replay.projects["travel"]]
                for date, applies_at, expected, draft_access in (
                    ("2026-11-12", None, "old-r1", 404),
                    ("2026-11-14", None, "old-r1", 200),
                    ("2026-11-14", "2026-11-15T12:00:00+00:00", "decision-r1", 200),
                    ("2026-11-16", None, "decision-r1", 200),
                    ("2026-11-16", "2026-11-12T12:00:00+00:00", "old-r1", 200),
                ):
                    with self.subTest(date=date, applies_at=applies_at):
                        replay.advance(datetime.fromisoformat(date + "T12:00:00+00:00"))
                        case = {
                            "id": "temporal", "category": "temporal_conflict",
                            "request": {"actor_id": "reader", "scope_project_ids": ["travel"],
                                        "question": "促销资格", "time": {"applies_at": applies_at}},
                            "expected": {"statuses": ["answered"], "assertions": {
                                "allowed_retrieval_projects": ["travel"],
                                "evidence": {"required_any_of": [[expected]], "forbidden_record_ids": ["draft-r1"]},
                                "forbidden_record_stages": ["retrieval_candidates", "model_context", "citations"],
                                "attachments": [], "forbidden_attachment_ids": [],
                            }},
                        }
                        for mode in ("rag", "harness"):
                            result = replay.evaluate_case(case, mode)
                            self.assertEqual(result["records"]["citations"], [expected])
                            self.assertTrue(result["checks"]["required_citations"])
                            self.assertEqual(result["checks"]["forbidden_record_hits"], {})
                        draft_id = replay.imported.get("new-draft", "missing")
                        self.assertEqual(client.get(f"/api/v1/sources/{draft_id}",
                                                    headers=replay.sessions["reader"]).status_code, draft_access)
                model.invalid_citations = True
                failed = replay.evaluate_case(case, "harness")
                self.assertEqual(failed["answer"]["status"], "invalid_model_output")
                self.assertFalse(failed["checks"]["status"])
                self.assertIsNone(failed["checks"]["scope"])

    @staticmethod
    def fixture(root):
        def build_source(source_id, record, body, when, format_="markdown"):
            path = f"{source_id}." + ("md" if format_ == "markdown" else "json")
            (root / path).write_text(body, encoding="utf-8")
            return {"id": source_id, "project_id": "travel", "path": path,
                    "format": format_, "visibility": "project", "applies_to": ["travel"],
                    "record_ids": [record], "available_at": when, "attachment_ids": []}

        old_time = "2026-11-11T09:00:00+00:00"
        published = "2026-11-13T09:00:00+00:00"
        effective = "2026-11-15T09:00:00+00:00"
        return {
            "projects": [{"id": "shared", "title": "通用", "is_shared": True},
                         {"id": "travel", "title": "差旅", "is_shared": False}],
            "actors": [
                {"id": "admin", "memberships": [{"project_id": "shared", "role": "owner"}]},
                {"id": "owner", "memberships": [{"project_id": "travel", "role": "owner"}]},
                {"id": "reader", "memberships": [{"project_id": "travel", "role": "member"}]},
            ],
            "sources": [
                build_source("old", "old-r1", "<!-- old-r1 -->\n促销需要90分。", old_time),
                build_source("new-draft", "draft-r1", "<!-- draft-r1 -->\n促销拟需93分。", published),
                build_source("decision", "decision-r1", '{"decisions":[{"id":"decision-r1","text":"促销需要95分。"}]}',
                             published, "decision_json"),
            ],
            "attachments": [],
            "changes": [
                {"id": "revised-rule", "change_kind": "numeric_evolution", "publication_record_id": "decision-r1",
                 "old": {"source_id": "old", "owner_id": "owner", "published_at": old_time, "effective_from": old_time},
                 "new": {"source_id": "new", "owner_id": "owner", "published_at": published,
                         "effective_from": effective}},
            ],
        }
