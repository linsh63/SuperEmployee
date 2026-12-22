"""TDD tests for production chat topic state machine, debounce windowing, and ACL fail-closed guarantees."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.schedule import chat_topics
from harness.schedule.writing import WritingService


class FakeEmbedding:
    name = "chat-sm-fixture"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class ScriptedModel:
    name = "chat-sm-fixture"

    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []

    def complete_json(self, task, prompt, payload, **kwargs):
        self.calls.append((task, payload))
        if self.handler is None:
            return {"topics": []}, {"total_tokens": 10}
        return self.handler(task, prompt, payload)


class ChatTopicUnitTests(unittest.TestCase):
    def test_quote_must_match_specific_quote_msg_id_not_stitched(self):
        msgs = [
            {"id": "s1", "at": "2026-12-10T10:00:00+08:00", "speaker": "alice", "text": "建议免签额度从500提高到800元，外包类除外。"},
            {"id": "s2", "at": "2026-12-10T10:01:00+08:00", "speaker": "bob", "text": "妥，就这么定。"},
        ]
        stitched = {
            "topics": [
                {
                    "topic_id": "t1",
                    "subject": "采购免签额度",
                    "status": "converged",
                    "latest_proposal": "免签额度提高到800元，外包类除外",
                    "open_blockers": None,
                    "evidence_msg_ids": ["s1", "s2"],
                    "emit_claim": {
                        "statement": "采购免签额度提高到800元，外包类除外。",
                        "quote_msg_id": "s1",
                        "quote": "提高到800元，妥，就这么定",
                        "subject": "采购免签额度",
                        "supporting_quotes": [],
                    },
                    "state_request": None,
                }
            ]
        }
        with self.assertRaises(ValueError) as ctx:
            chat_topics.apply_topic_step(stitched, msgs, [], [], now=1000.0)
        self.assertIn("quote", str(ctx.exception))

        valid = json.loads(json.dumps(stitched))
        valid["topics"][0]["emit_claim"]["quote"] = "建议免签额度从500提高到800元，外包类除外。"
        valid["topics"][0]["emit_claim"]["supporting_quotes"] = [{"msg_id": "s2", "quote": "妥，就这么定。"}]
        outcome, board = chat_topics.apply_topic_step(valid, msgs, [], [], now=1000.0)
        self.assertEqual(outcome["action"], "review")
        self.assertEqual(len(outcome["claims"]), 1)
        self.assertEqual(outcome["claims"][0]["quote_msg_id"], "s1")
        self.assertEqual(len(outcome["claims"][0]["supporting_quotes"]), 1)
        self.assertEqual(board[0]["status"], "review_raised")

    def test_echo_suppression_subject_dedup_and_material_revision(self):
        w1 = [
            {"id": "s1", "at": "2026-12-10T10:00:00+08:00", "speaker": "a", "text": "团建费单次超1000元须部门负责人审批。"},
            {"id": "s2", "at": "2026-12-10T10:01:00+08:00", "speaker": "b", "text": "同意，就按1000元定。"},
        ]
        raw1 = {
            "topics": [
                {
                    "topic_id": "t1",
                    "subject": "团建费审批门槛",
                    "status": "converged",
                    "latest_proposal": "团建费单次超1000元须部门负责人审批",
                    "open_blockers": None,
                    "evidence_msg_ids": ["s1", "s2"],
                    "emit_claim": {
                        "statement": "团建费单次超过1000元须部门负责人审批。",
                        "quote_msg_id": "s1",
                        "quote": "团建费单次超1000元须部门负责人审批。",
                        "subject": "团建费审批门槛",
                        "supporting_quotes": [{"msg_id": "s2", "quote": "同意，就按1000元定。"}],
                    },
                    "state_request": None,
                }
            ]
        }
        out1, board1 = chat_topics.apply_topic_step(raw1, w1, [], [], now=1000.0)
        self.assertEqual(out1["action"], "review")
        board1[0]["raised_review_id"] = "rev-1"
        board1[0]["rule_key"] = "schedule-rule-1"

        # W2 late echo: even if LLM invents a new topic_id with same subject + substance -> suppressed!
        w2 = [{"id": "s3", "at": "2026-12-10T14:00:00+08:00", "speaker": "c", "text": "刚看到，我也同意超1000元须部门负责人审批，+1"}]
        raw2 = {
            "topics": [
                {
                    "topic_id": "t_duplicate",
                    "subject": "团建费审批门槛",
                    "status": "converged",
                    "latest_proposal": "团建费单次超1000元须部门负责人审批",
                    "open_blockers": None,
                    "evidence_msg_ids": ["s3"],
                    "emit_claim": {
                        "statement": "团建费单次超过1000元须部门负责人审批。",
                        "quote_msg_id": "s3",
                        "quote": "我也同意超1000元须部门负责人审批",
                        "subject": "团建费审批门槛",
                        "supporting_quotes": [],
                    },
                    "state_request": None,
                }
            ]
        }
        out2, board2 = chat_topics.apply_topic_step(raw2, w2, board1, w1, now=5000.0)
        self.assertEqual(out2["action"], "no_review")
        self.assertEqual(out2["claims"], [])
        self.assertEqual(len(board2), 1)
        self.assertEqual(board2[0]["topic_id"], "t1")

        # W3 material revision (1000 -> 600): must emit revision with supersedes_review_id
        w3 = [{"id": "s4", "at": "2026-12-10T15:00:00+08:00", "speaker": "d", "text": "财务复核完太松了，改为单次超过600元就须部门负责人审批。"}]
        raw3 = {
            "topics": [
                {
                    "topic_id": "t1",
                    "subject": "团建费审批门槛",
                    "status": "converged",
                    "latest_proposal": "团建费单次超过600元须部门负责人审批",
                    "open_blockers": None,
                    "evidence_msg_ids": ["s4"],
                    "emit_claim": {
                        "statement": "团建费单次超过600元须部门负责人审批。",
                        "quote_msg_id": "s4",
                        "quote": "改为单次超过600元就须部门负责人审批。",
                        "subject": "团建费审批门槛",
                        "supporting_quotes": [],
                    },
                    "state_request": None,
                }
            ]
        }
        out3, board3 = chat_topics.apply_topic_step(raw3, w3, board2, w1 + w2, now=9000.0)
        self.assertEqual(out3["action"], "review")
        self.assertEqual(len(out3["claims"]), 1)
        self.assertTrue(out3["claims"][0]["is_revision"])
        self.assertEqual(out3["claims"][0]["supersedes_review_id"], "rev-1")
        self.assertEqual(out3["claims"][0]["previous_rule_key"], "schedule-rule-1")

    def test_board_ttl_and_max_five_cap(self):
        cards = [
            {
                "topic_id": f"t{i}",
                "subject": f"议题{i}",
                "status": "discussing",
                "latest_proposal": f"方案{i}",
                "open_blockers": None,
                "raised_statement": None,
                "raised_review_id": None,
                "rule_key": None,
                "evidence_sources": {},
                "evidence_snippets": [],
                "updated_at": float(1000 + i * 10),
            }
            for i in range(7)
        ]
        # Make t0 expired (> 72h old at now=300000)
        cards[0]["updated_at"] = 100.0
        pruned = chat_topics.prune_board(cards, now=260000.0, ttl_seconds=259200.0, max_topics=5)
        self.assertEqual(len(pruned), 5)
        ids = [c["topic_id"] for c in pruned]
        self.assertNotIn("t0", ids)
        self.assertNotIn("t1", ids)
        self.assertEqual(ids[-1], "t6")

    def test_top_level_json_object_echo_is_stripped_without_loosening_extra_forbid(self):
        from pydantic import ValidationError

        msgs = [{"id": "s1", "at": "2026-12-10T10:00:00+08:00", "speaker": "a", "text": "先拉数据下周再议。"}]
        out, board = chat_topics.apply_topic_step(
            {"type": "json_object", "topics": []}, msgs, [], [], now=1000.0
        )
        self.assertEqual(out["action"], "no_review")
        self.assertEqual(board, [])

        # Non-protocol extra values or additional unknown keys MUST still be rejected fail-closed!
        with self.assertRaises(ValidationError):
            chat_topics.apply_topic_step({"type": "other", "topics": []}, msgs, [], [], now=1000.0)
        with self.assertRaises(ValidationError):
            chat_topics.apply_topic_step(
                {"type": "json_object", "unexpected": 1, "topics": []}, msgs, [], [], now=1000.0
            )


class ChatTopicFixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.now_ref = [time()]
        self.clock = lambda: self.now_ref[0]
        self.model = ScriptedModel()
        with patch.dict(os.environ, {"HARNESS_WRITE_ADMISSION_MODE": "topic_state_machine"}):
            self.app = create_app(
                self.root,
                qa_model=self.model,
                embedder=FakeEmbedding(),
                knowledge_clock=lambda: datetime.fromtimestamp(self.now_ref[0], tz=timezone.utc),
            )
        # Inject deterministic test clock into WritingService & ReviewService
        self.app.state.writing.clock = self.clock
        self.app.state.writing.reviews.clock = self.clock
        self.app.state.reviews.clock = self.clock
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.owner = self.store.create_user("owner@sm.test", "fixture-password")
        self.users = [self.owner] + [
            self.store.create_user(f"m{i}@sm.test", "fixture-password") for i in range(3)
        ]
        self.tokens = {u["id"]: self.store.login(u["email"], "fixture-password") for u in self.users}

        team = self.call("POST", "/teams", self.owner, {"name": "研发协作团队"}, 201)
        self.team = team["id"]
        for u in self.users[1:]:
            self.call("POST", "/teams/join", u, {"invite_code": team["inviteCode"]})

        self.project_a = self._create_project("财务专项", "grp-fin", "财务专项群")
        self.project_b = self._create_project("研发专项", "grp-dev", "研发专项群")
        self.room_a = self._create_room("财务专项群", self.project_a)
        self.room_b = self._create_room("研发专项群", self.project_b)

    def _create_project(self, name, gid, gname):
        proj = self.call(
            "POST",
            f"/teams/{self.team}/projects",
            self.owner,
            {
                "name": name,
                "bound_group_ids": [gid],
                "new_external_groups": [
                    {"id": gid, "platform": "internal", "platformLabel": "内部", "groupName": gname, "isMultiProject": False}
                ],
            },
            201,
        )["id"]
        with self.store.database.connect(write=True) as conn:
            for u in self.users:
                conn.execute(
                    "INSERT OR REPLACE INTO memberships VALUES (?,?,?)",
                    (u["id"], proj, "owner" if u == self.owner else "member"),
                )
        self.store.cache.invalidate()
        return proj

    def _create_room(self, name, project_id):
        with self.store.database.connect(write=True) as conn:
            room_id = self.app.state.mixed._enqueue(
                conn,
                self.owner,
                name + ".json",
                "chat",
                self.store.blobs.put(b'{"messages":[]}'),
                uuid4().hex,
                [project_id],
                [u["id"] for u in self.users],
                {project_id: []},
                {},
                uuid4().hex,
            )
            conn.execute("UPDATE containers SET status = 'classified' WHERE id = ?", (room_id,))
            self.app.state.group_answers._save_audience(conn, room_id, [u["id"] for u in self.users], True)
        return room_id

    def call(self, method, path, user=None, body=None, status=200):
        user = user or self.owner
        resp = self.client.request(
            method,
            "/api/v1" + path,
            headers={"Authorization": "Bearer " + self.tokens[user["id"]]},
            json=body,
        )
        self.assertEqual(resp.status_code, status, resp.text)
        return resp.json() if resp.content else None

    def post_chat(self, room_id, speaker, text, *, advance_sec=0.0):
        self.now_ref[0] += advance_sec
        event_id = "ev-" + uuid4().hex[:10]
        res = self.app.state.group_answers.post_message(
            speaker, room_id, event_id, text, uuid4().hex, occurred_at=self.now_ref[0]
        )
        # Drain MixedIngestion + Source import + QA index, aligning write_intakes.queued_at to fake clock
        while self.app.state.mixed.process_next():
            pass
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        with self.store.database.connect(write=True) as conn:
            row = conn.execute(
                """SELECT p.source_id FROM segments g JOIN source_projections p ON p.segment_id = g.id
                   WHERE g.container_id = ? AND p.retired = 0""",
                (res["id"],),
            ).fetchone()
            self.assertIsNotNone(row, f"Room message was dropped and not projected to sources: {text}")
            sid = row["source_id"]
            conn.execute("UPDATE write_intakes SET queued_at = ? WHERE source_id = ?", (self.now_ref[0], sid))
            # The production tail debounce also uses container creation time.
            # Keep every simulated timestamp on the same controlled clock so
            # fixture seeding speed cannot determine whether a window is ready.
            conn.execute('UPDATE containers SET created_at=? WHERE id=?',(self.now_ref[0],res['id']))
        return sid

    def drain_review_index(self):
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

class ChatTopicProductionIntegrationTests(ChatTopicFixture):
    def test_trailing_debounce_max_wait_and_burst_flushing(self):
        seen_windows = []

        def handler(task, _prompt, payload):
            self.assertEqual(task, "assess_chat_window")
            seen_windows.append([m["id"] for m in payload["new_messages"]])
            return {"topics": []}, {"total_tokens": 20}

        self.model.handler = handler

        # 1) Quiet-gap debounce: 2 messages at t=0, t=10 -> NOT flushed at t=50 (<90s), flushed at t=105 (>=90s)
        s1 = self.post_chat(self.room_a, self.users[0], "大家讨论一下采购免签额度要不要调？")
        s2 = self.post_chat(self.room_a, self.users[1], "妥，就这么定。", advance_sec=10)
        # Dedicated room messages must NOT waste attribute_segments calls
        self.assertEqual([t for t, _ in self.model.calls], [])

        self.now_ref[0] += 40  # only 40s since last message
        self.assertFalse(self.app.state.writing.process_next())
        self.assertEqual(seen_windows, [])

        self.now_ref[0] += 60  # 100s since last message (>=90s)
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(seen_windows, [[s1, s2]])
        # Subsequent call has nothing left to flush
        self.assertFalse(self.app.state.writing.process_next())

        # 2) Max-wait flush: steady messages every 60s never hit 90s quiet gap, but flush once >=300s from oldest!
        batch_ids = [self.post_chat(self.room_a, self.users[0], f"持续讨论第{i}句", advance_sec=60) for i in range(5)]
        # Oldest was at +60 (i=0), newest at +300 (i=4) -> span = 240s, quiet = 0 -> should wait
        self.assertFalse(self.app.state.writing.process_next())
        batch_ids.append(self.post_chat(self.room_a, self.users[1], "第6句还在聊", advance_sec=65))
        # Span from oldest = 305s >= 300s -> flushes immediately even with quiet_gap = 0!
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(seen_windows[-1], batch_ids)

        # 3) Burst flush: 12 rapid messages flush immediately with 0s quiet gap
        burst = [self.post_chat(self.room_a, self.users[i % 3], f"刷屏讨论消息{i}", advance_sec=1) for i in range(12)]
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(seen_windows[-1], burst)

    def test_cross_window_anaphora_multi_source_evidence_and_revocation_fail_closed(self):
        s_w1_1 = self.post_chat(self.room_a, self.users[0], "建议采购免签额度从500提高到800元，外包类除外。")
        s_w1_2 = self.post_chat(self.room_a, self.users[1], "先核一下上季度单量，下午再拍板。", advance_sec=5)
        self.now_ref[0] += 95

        def w1_handler(task, _prompt, payload):
            self.assertEqual(task, "assess_chat_window")
            self.assertEqual(payload["active_topics"], [])
            return {
                "topics": [
                    {
                        "topic_id": "t1",
                        "subject": "采购免签额度",
                        "status": "stalled",
                        "latest_proposal": "采购免签额度提高到800元，外包类除外",
                        "open_blockers": "待核对上季度单量",
                        "evidence_msg_ids": [s_w1_1, s_w1_2],
                        "emit_claim": None,
                        "state_request": None,
                    }
                ]
            }, {"total_tokens": 40}

        self.model.handler = w1_handler
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"], [])

        # W2 (+4 hours): short anaphoric confirmation -> model sees W1 TopicCard + W1 snippets, emits review citing W1+W2!
        s_w2 = self.post_chat(self.room_a, self.users[1], "核完了没问题，就按上午商量好的新口径定下来。", advance_sec=4 * 3600)
        self.now_ref[0] += 95

        def w2_handler(task, _prompt, payload):
            self.assertEqual(task, "assess_chat_window")
            self.assertEqual(len(payload["active_topics"]), 1)
            self.assertEqual(payload["active_topics"][0]["topic_id"], "t1")
            return {
                "topics": [
                    {
                        "topic_id": "t1",
                        "subject": "采购免签额度",
                        "status": "converged",
                        "latest_proposal": "采购免签额度提高到800元，外包类除外",
                        "open_blockers": None,
                        "evidence_msg_ids": [s_w1_1, s_w2],
                        "emit_claim": {
                            "statement": "采购免签额度提高到800元，外包类除外。",
                            "quote_msg_id": s_w1_1,
                            "quote": "建议采购免签额度从500提高到800元，外包类除外。",
                            "subject": "采购免签额度",
                            "supporting_quotes": [
                                {"msg_id": s_w2, "quote": "核完了没问题，就按上午商量好的新口径定下来。"}
                            ],
                        },
                        "state_request": None,
                    }
                ]
            }, {"total_tokens": 50}

        self.model.handler = w2_handler
        self.assertTrue(self.app.state.writing.process_next())
        self.drain_review_index()

        pending = self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"]
        self.assertEqual(len(pending), 1)
        review = pending[0]
        self.assertEqual(review["source_id"], s_w1_1)
        self.assertEqual(review["evidence_count"], 2)

        # Verify schedule_review_dependencies includes W2 trigger source s_w2
        with self.store.database.connect() as conn:
            deps = {
                r["source_id"]
                for r in conn.execute("SELECT source_id FROM schedule_review_dependencies WHERE review_id=?", (review["id"],))
            }
            self.assertIn(s_w2, deps)

        # Retraction / ACL revocation fail-closed: retire W2 source -> review immediately disappears & TopicCard pruned!
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE source_projections SET retired = 1 WHERE source_id = ?", (s_w2,))
        self.store.cache.invalidate()
        self.assertEqual(self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"], [])
        self.call("GET", f"/schedule/reviews/{review['id']}", status=404)

        # Next W3 window in room_a MUST prune the invalidated TopicCard fail-closed before calling LLM
        self.post_chat(self.room_a, self.users[2], "再问个新事。", advance_sec=120)
        self.now_ref[0] += 95
        seen_topics = []

        def w3_handler(_task, _prompt, payload):
            seen_topics.append(payload["active_topics"])
            return {"topics": []}, {"total_tokens": 10}

        self.model.handler = w3_handler
        # First tick reconciles and supersedes the broken pending review; next tick processes W3 with pruned board.
        self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect() as conn:
            rev_row = conn.execute("SELECT status, error FROM schedule_reviews WHERE id = ?", (review["id"],)).fetchone()
            self.assertEqual((rev_row["status"], rev_row["error"]), ("superseded", "review_source_unavailable"))
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(seen_topics, [[]])

    def test_echo_suppressed_and_revision_links_without_auto_closing_pending(self):
        s1 = self.post_chat(self.room_a, self.users[0], "团建费超1000元须部门负责人审批，大家定下来吧。")
        self.now_ref[0] += 95

        self.model.handler = lambda _t, _p, _d: (
            {
                "topics": [
                    {
                        "topic_id": "t1",
                        "subject": "团建费审批门槛",
                        "status": "converged",
                        "latest_proposal": "团建费超1000元须部门负责人审批",
                        "open_blockers": None,
                        "evidence_msg_ids": [s1],
                        "emit_claim": {
                            "statement": "团建费单次超过1000元须部门负责人审批。",
                            "quote_msg_id": s1,
                            "quote": "团建费超1000元须部门负责人审批",
                            "subject": "团建费审批门槛",
                            "supporting_quotes": [],
                        },
                        "state_request": None,
                    }
                ]
            },
            {"total_tokens": 20},
        )
        self.assertTrue(self.app.state.writing.process_next())
        self.drain_review_index()
        r1 = self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"][0]

        # W2 late echo -> deterministically suppressed
        s2 = self.post_chat(self.room_a, self.users[2], "刚看到，+1我也同意1000元。", advance_sec=3600)
        self.now_ref[0] += 95
        self.model.handler = lambda _t, _p, _d: (
            {
                "topics": [
                    {
                        "topic_id": "t1",
                        "subject": "团建费审批门槛",
                        "status": "converged",
                        "latest_proposal": "团建费单次超过1000元须部门负责人审批",
                        "open_blockers": None,
                        "evidence_msg_ids": [s2],
                        "emit_claim": {
                            "statement": "团建费单次超过1000元须部门负责人审批。",
                            "quote_msg_id": s2,
                            "quote": "+1我也同意1000元",
                            "subject": "团建费审批门槛",
                            "supporting_quotes": [],
                        },
                        "state_request": None,
                    }
                ]
            },
            {"total_tokens": 20},
        )
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(len(self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"]), 1)

        # W3 material revision while r1 is still PENDING -> creates r2 linked to r1, does NOT auto-close r1!
        s3 = self.post_chat(self.room_a, self.users[1], "财务复核太松，改为单次超过600元就须部门负责人审批。", advance_sec=3600)
        self.now_ref[0] += 95
        self.model.handler = lambda _t, _p, _d: (
            {
                "topics": [
                    {
                        "topic_id": "t1",
                        "subject": "团建费审批门槛",
                        "status": "converged",
                        "latest_proposal": "团建费单次超过600元须部门负责人审批",
                        "open_blockers": None,
                        "evidence_msg_ids": [s3],
                        "emit_claim": {
                            "statement": "团建费单次超过600元须部门负责人审批。",
                            "quote_msg_id": s3,
                            "quote": "改为单次超过600元就须部门负责人审批",
                            "subject": "团建费审批门槛",
                            "supporting_quotes": [],
                        },
                        "state_request": None,
                    }
                ]
            },
            {"total_tokens": 20},
        )
        self.assertTrue(self.app.state.writing.process_next())
        self.drain_review_index()
        pending = self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"]
        self.assertEqual(len(pending), 2)
        r2 = next(item for item in pending if item["id"] != r1["id"])
        self.assertEqual(self.call("GET", f"/schedule/reviews/{r1['id']}")["status"], "pending")
        with self.store.database.connect() as conn:
            rel = conn.execute("SELECT reconsiders_id FROM schedule_review_relations WHERE review_id=?", (r2["id"],)).fetchone()
            self.assertIsNotNone(rel)
            self.assertEqual(rel["reconsiders_id"], r1["id"])

        # Approve r2 (2 net votes), then W4 revises again (600 -> 500) -> links base_version_id & schedule_review_relations!
        for voter in (self.users[1], self.users[2]):
            self.call(
                "POST",
                f"/schedule/reviews/{r2['id']}/votes",
                voter,
                {"vote": "agree", "content_digest": r2["content_digest"], "request_id": uuid4().hex},
            )
        r2_done = self.call("GET", f"/schedule/reviews/{r2['id']}")
        self.assertEqual(r2_done["status"], "approved")

        s4 = self.post_chat(self.room_a, self.users[0], "最新季度预算收紧，团建审批再调整为单次超500元须部门负责人审批。", advance_sec=3600)
        self.now_ref[0] += 95
        self.model.handler = lambda _t, _p, _d: (
            {
                "topics": [
                    {
                        "topic_id": "t1",
                        "subject": "团建费审批门槛",
                        "status": "converged",
                        "latest_proposal": "团建费单次超过500元须部门负责人审批",
                        "open_blockers": None,
                        "evidence_msg_ids": [s4],
                        "emit_claim": {
                            "statement": "团建费单次超过500元须部门负责人审批。",
                            "quote_msg_id": s4,
                            "quote": "团建审批再调整为单次超500元须部门负责人审批",
                            "subject": "团建费审批门槛",
                            "supporting_quotes": [],
                        },
                        "state_request": None,
                    }
                ]
            },
            {"total_tokens": 20},
        )
        self.assertTrue(self.app.state.writing.process_next())
        self.drain_review_index()
        pending2 = self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"]
        r3 = next(item for item in pending2 if "500元" in item["statement"])
        with self.store.database.connect() as conn:
            row3 = conn.execute("SELECT base_version_id FROM schedule_reviews WHERE id=?", (r3["id"],)).fetchone()
            rel3 = conn.execute("SELECT reconsiders_id FROM schedule_review_relations WHERE review_id=?", (r3["id"],)).fetchone()
            self.assertEqual(row3["base_version_id"], r2_done["version_id"])
            self.assertEqual(rel3["reconsiders_id"], r2["id"])

    def test_quote_mismatch_triggers_single_targeted_retry_and_recovers(self):
        s1 = self.post_chat(self.room_a, self.users[0], "报销单超3万元须加双人审批。")
        self.now_ref[0] += 95
        attempts = [0]

        def flaky_quote(task, _prompt, payload):
            attempts[0] += 1
            if attempts[0] == 1:
                return {
                    "topics": [
                        {
                            "topic_id": "t1",
                            "subject": "报销审批",
                            "status": "converged",
                            "latest_proposal": "超3万双人审批",
                            "open_blockers": None,
                            "evidence_msg_ids": [s1],
                            "emit_claim": {
                                "statement": "报销单超3万元须加双人审批。",
                                "quote_msg_id": s1,
                                "quote": "不存在的拼接引文",
                                "subject": "报销审批",
                                "supporting_quotes": [],
                            },
                            "state_request": None,
                        }
                    ]
                }, {"total_tokens": 15}
            self.assertIn("previous_validation_error", payload)
            return {
                "topics": [
                    {
                        "topic_id": "t1",
                        "subject": "报销审批",
                        "status": "converged",
                        "latest_proposal": "超3万双人审批",
                        "open_blockers": None,
                        "evidence_msg_ids": [s1],
                        "emit_claim": {
                            "statement": "报销单超3万元须加双人审批。",
                            "quote_msg_id": s1,
                            "quote": "报销单超3万元须加双人审批。",
                            "subject": "报销审批",
                            "supporting_quotes": [],
                        },
                        "state_request": None,
                    }
                ]
            }, {"total_tokens": 15}

        self.model.handler = flaky_quote
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(attempts[0], 2)
        self.assertEqual(self.call("GET", f"/sources/{s1}/writing")["status"], "completed")
        self.assertEqual(len(self.call("GET", f"/teams/{self.team}/schedule/reviews")["items"]), 1)

    def test_strict_room_isolation_and_non_chat_doc_routes_immediately_to_layered(self):
        # 1) Room A stores a stalled topic; Room B (different project/room) MUST see active_topics=[]
        s_a = self.post_chat(self.room_a, self.users[0], "财务报销门槛先定到4500元，下午再确认。")
        self.now_ref[0] += 95
        self.model.handler = lambda _t, _p, _d: (
            {
                "topics": [
                    {
                        "topic_id": "t_fin",
                        "subject": "财务报销门槛",
                        "status": "stalled",
                        "latest_proposal": "4500元",
                        "open_blockers": "待确认",
                        "evidence_msg_ids": [s_a],
                        "emit_claim": None,
                        "state_request": None,
                    }
                ]
            },
            {"total_tokens": 10},
        )
        self.assertTrue(self.app.state.writing.process_next())

        seen_b = []
        self.post_chat(self.room_b, self.users[1], "按上午说的定下来吧。", advance_sec=10)
        self.now_ref[0] += 95

        def room_b_handler(_t, _p, payload):
            seen_b.append(payload["active_topics"])
            return {"topics": []}, {"total_tokens": 10}

        self.model.handler = room_b_handler
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(seen_b, [[]])

        # 2) Non-chat uploaded document must NOT wait for 90s debounce and routes straight to layered (assess_write)
        doc_text = "研发部署新规：周五下午禁止非紧急生产发布。"
        doc_id = self.store.queue_import(
            self.owner, self.project_b, "deploy-policy.md", doc_text, [], "project", uuid4().hex
        )["id"]
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass

        doc_tasks = []

        def doc_handler(task, _prompt, payload):
            doc_tasks.append(task)
            return {
                "claims": [
                    {
                        "statement": "周五下午禁止非紧急生产发布。",
                        "quote": doc_text,
                        "subject": "生产发布规范",
                        "rule_key": None,
                    }
                ],
                "state_requests": [],
            }, {"total_tokens": 15}

        self.model.handler = doc_handler
        # Immediate process_next with 0s wait!
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(doc_tasks, ["assess_write"])
        st = self.call("GET", f"/sources/{doc_id}/writing")
        self.assertEqual(st["status"], "completed")
        self.assertEqual(st["admission"], "review")


if __name__ == "__main__":
    unittest.main()
