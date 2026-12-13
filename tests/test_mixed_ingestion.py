"""Mixed-source ingress tests using deterministic provider replies."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.__main__ import main
from harness.backend.store import StoreError
from harness.ingestion.service import MixedIngestion
from harness.ingestion.classifier import classify, split_units


class Embeddings:
    name = "test-bge"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def fragment(quote, kind, project_ids=(), reference_ids=()):
    return {"quote": quote, "kind": kind, "project_ids": list(project_ids), "reference_ids": list(reference_ids)}


class ModelStub:
    name = "test-mixed"

    def __init__(self):
        self.complete_json = Mock(side_effect=AssertionError("Unexpected attribution call"))
        self.complete = Mock(side_effect=AssertionError("Unexpected answer call"))

    def script_attribution(self, *batches):
        self.complete_json.side_effect = [
            ({"results": [{"id": unit, "parts": parts} for unit, parts in batch.items()]}, {})
            for batch in batches
        ]


class MixedIngestionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = ModelStub()
        self.app = create_app(self.root, embedder=Embeddings(), qa_model=self.model)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.store = self.app.state.store
        self.qa = self.app.state.qa
        self.admin = self.store.bootstrap_admin("admin@example.com", "testing-password")
        self.member = self.store.create_user("reader@example.com", "testing-password")
        self.other = self.store.create_user("other@example.com", "testing-password")
        self.a = self.store.create_project(self.admin, "甲项目")["id"]
        self.b = self.store.create_project(self.admin, "乙项目")["id"]
        for actor in (self.member, self.other):
            self.store.set_membership(self.admin, self.a, actor["id"], "member")
        self.ingestion = MixedIngestion(self.store, self.model)
        self.headers = self.headers_for(self.admin)

    def headers_for(self, actor):
        return {"Authorization": "Bearer " + self.store.login(actor["email"], "testing-password")}

    def submit(self, content, **options):
        response = self.client.post("/api/v1/containers", headers=self.headers, json={
            "filename": "跨项目周会.txt", "kind": "meeting", "content": content,
            "reader_ids": [self.member["id"]], **options,
        })
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["id"]

    def status(self, container_id):
        response = self.client.get(f"/api/v1/containers/{container_id}", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def drain(self):
        self.assertTrue(self.ingestion.process_next())
        while self.store.process_next():
            pass
        while self.qa.retriever.index_next():
            pass

    def test_projection_splits_single_turn_and_authorizes_before_retrieval(self):
        first = "甲项目审批阈值是500元"
        second = "而乙项目专有预算为200元。"
        raw = f"{first}，{second}"
        self.model.script_attribution({"u1": [
            fragment(first, "fact", [self.a]), fragment(second, "fact", [self.b]),
        ]})
        container = self.submit(raw)
        self.assertEqual(self.submit(raw), container)
        self.assertEqual(self.status(container)["status"], "queued")
        self.model.complete_json.assert_not_called()
        self.drain()
        status = self.status(container)
        self.assertEqual(status["index_status"], "ready")
        self.assertEqual(status["model_calls"], 1)
        a_source, b_source = [row["source_id"] for row in status["segments"]]
        self.assertNotEqual(a_source, b_source)
        for actor in (self.admin, self.member):
            evidence, trace = self.qa.retriever.search(actor, [self.a], "审批阈值")
            self.assertEqual({item["source_id"] for item in evidence}, {a_source})
            self.assertTrue(all("乙项目" not in item["text"] for item in evidence))
            self.assertEqual({chunk.rsplit(":", 1)[0] for chunk in trace["evidence_ids"]}, {a_source})
        other, trace = self.qa.retriever.search(self.other, [self.a], "审批阈值")
        self.assertEqual((other, trace["lexical_ids"], trace["vector_ids"]), ([], [], []))
        other_headers = self.headers_for(self.other)
        self.assertEqual(self.client.get(f"/api/v1/sources/{a_source}", headers=other_headers).status_code, 404)
        self.assertEqual(self.client.get(f"/api/v1/containers/{container}/raw", headers=self.headers).text, raw)
        member = self.headers_for(self.member)
        self.assertEqual(self.client.get(f"/api/v1/containers/{container}/raw", headers=member).status_code, 404)
        raw_fragment = self.client.get(f"/api/v1/sources/{a_source}/raw", headers=member)
        self.assertEqual(raw_fragment.text, first)
        origin = self.store.source_info(self.member, a_source)["origin"]
        self.assertEqual((origin["container_id"], origin["char_start"], origin["char_end"]),
                         (container, 0, len(raw_fragment.text)))
        self.assertEqual(origin["container_kind"], "meeting")
        question = "甲项目的审批阈值？"
        citation = self.qa.retriever.search(self.member, [self.a], question)[0][0]["id"]
        self.model.complete.side_effect = [
            {"action": "search", "project_ids": [self.a], "query": question},
            {"status": "answered", "answer": "有授权依据。", "citation_ids": [citation]},
        ]
        response = self.client.post("/api/v1/answers", headers=member, json={
            "question": question,
            "scope": {"kind": "projects", "project_ids": [self.a]},
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([row["source_id"] for row in response.json()["citations"]], [a_source])
        self.assertIn("原文字符", response.json()["citations"][0]["locator"])

    def test_explicit_project_fast_path_and_conservative_cross_project_handling(self):
        relation = "甲项目需要等乙项目的接口通过。"
        self.model.script_attribution({"u2": [fragment(relation, "cross_project", [self.a, self.b])]})
        container = self.submit(f"【甲项目】目前现有口径是500元。\n{relation}")
        self.drain()
        status = self.status(container)
        self.assertEqual([row["kind"] for row in status["segments"]], ["fact", "cross_project"])
        self.assertEqual([row["method"] for row in status["segments"]], ["rule", "model"])
        self.assertIsNone(status["segments"][1]["source_id"])
        self.model.complete_json.assert_called_once()
        self.assertEqual([unit["id"] for unit in self.model.complete_json.call_args.args[2]["units"]], ["u2"])

    def test_meeting_rechecks_cross_project_attribution_with_a_matching_scope_anchor(self):
        issue = "更换校准方案后，复检签字顺序是否需要调整，目前还没有明确说法。"
        anchor = "甲项目现行校准流程由班长复检，拟更换校准方案的事项还待审核。"
        genuine = "甲项目的校准验收依赖乙项目完成接口验证。"
        content = json.dumps({"minutes": [{"id": "issue", "text": issue}, {"id": "anchor", "text": anchor},
                                          {"id": "depends", "text": genuine}]})
        for claimed_anchor, expected in (("u2", "suspected_rule_change"), ("u3", "cross_project")):
            with self.subTest(anchor=claimed_anchor):
                initial = {
                    "u1": [fragment(None, "cross_project", [self.a, self.b])],
                    "u2": [fragment(None, "proposal", [self.a])],
                    "u3": [fragment(None, "cross_project", [self.a, self.b])],
                }
                self.model.complete_json.side_effect = [
                    ({"results": [{"id": key, "parts": parts} for key, parts in initial.items()]}, {}),
                    ({"results": [{"id": "u1", "project_id": self.a, "kind": "suspected_rule_change",
                                   "anchor_ids": [claimed_anchor]}]}, {}),
                ]
                result = self.submit(content, filename=f"校准纪要-{claimed_anchor}.json")
                self.drain()
                issue_segment, _, dependency = self.status(result)["segments"]
                self.assertEqual(issue_segment["kind"], expected)
                self.assertEqual(issue_segment["origin"]["record_id"], "issue")
                self.assertEqual(issue_segment["origin"]["record_text_end"], len(issue))
                self.assertEqual(dependency["kind"], "cross_project")
                self.assertIsNone(dependency["source_id"])
                self.assertEqual(self.model.complete_json.call_args.args[0], "resolve_relation_scope")
                review = self.model.complete_json.call_args.args[2]
                self.assertEqual([unit["id"] for unit in review["units"]], ["u1"])

    def test_attribution_starts_the_next_batch_before_a_slow_sibling_finishes(self):
        records = [{"id": f"m{i}", "text": f"第{i}批设备完成例行校准。"} for i in range(25)]
        units = split_units(json.dumps({"messages": records}), structured=True, kind="chat")
        third_started = Event()

        def model(task, prompt, payload, **kwargs):
            first_id = payload["units"][0]["id"]
            if first_id == units[0].id:
                self.assertTrue(third_started.wait(2), "idle worker did not pick up the next batch")
            elif first_id == units[24].id:
                third_started.set()
            return {"results": [{"id": unit["id"], "parts": [fragment(None, "fact", [self.a])]}
                                for unit in payload["units"]]}, {}

        self.model.complete_json.side_effect = model
        projects = [{"id": self.a, "name": "甲项目", "aliases": []}]
        segments, calls = classify(units, projects, self.model, workers=2)
        self.assertEqual(calls, 3)
        self.assertEqual([segment.origin.record_id for segment in segments], [row["id"] for row in records])

    def test_sparse_confirmation_requests_once_with_targeted_previous_reference(self):
        proposal_text = "甲项目建议把审批上限调整为780元。"
        confirmation_text = "就按780元那个方案走。"
        chat = [f"会议闲聊第{n}条。" for n in range(8)]
        raw = "\n".join([proposal_text, *chat, confirmation_text])
        self.model.script_attribution({
            "u1": [fragment(proposal_text, "proposal", [self.a])],
            **{f"u{n}": [fragment(text, "noise")] for n, text in enumerate(chat, 2)},
            "u10": [fragment(confirmation_text, "ambiguous")],
        }, {"u10": [fragment(confirmation_text, "decision", [self.a], ["u1"])]})
        container = self.submit(raw)
        self.drain()
        status = self.status(container)
        proposal, confirmation = status["segments"][0], status["segments"][-1]
        self.assertEqual(proposal["kind"], "proposal")
        self.assertEqual(confirmation["kind"], "decision")
        self.assertEqual(confirmation["project_ids"], [self.a])
        self.assertEqual(confirmation["references"][0]["char_start"], 0)
        self.assertIsNone(confirmation["source_id"])
        first_call, retry_call = [call.args[2] for call in self.model.complete_json.call_args_list]
        first_context = next(unit["context_ids"] for unit in first_call["units"] if unit["id"] == "u10")
        self.assertNotIn("u1", first_context)
        retried_unit, = retry_call["units"]
        self.assertEqual(retried_unit["id"], "u10")
        self.assertIn("u1", retried_unit["context_ids"])
        evidence, _ = self.qa.retriever.search(self.admin, [self.a], confirmation_text, channel="changes")
        change = next(item for item in evidence if item["change_evidence"]["kind"] == "reported_decision")
        proposal = next(item for item in evidence if item["change_evidence"]["kind"] == "proposal")
        self.assertEqual(change["linked_evidence_ids"], [proposal["id"]])

    def test_model_cannot_create_source_from_forged_project_or_quote(self):
        container = self.submit("甲项目的预算依照批准口径计算。")
        with patch.object(self.model, "complete_json", return_value=({"results": [{
            "id": "u1", "parts": [{"quote": "凭空捏造的文字", "kind": "fact", "project_ids": [self.b]}],
        }]}, {})):
            self.drain()
        rows = self.status(container)["segments"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["kind"], "ambiguous")
        self.assertIsNone(rows[0]["source_id"])

    def test_platform_record_ids_and_unicode_origin_are_preserved(self):
        text = "甲项目🙂进度已确认。"
        self.model.script_attribution({"u1": [fragment(text, "fact", [self.a])]})
        raw = json.dumps({"messages": [{"id": "group-message-1", "text": text}]})
        container = self.submit(raw, kind="chat", filename="跨项目群聊.json")
        self.drain()
        row = self.status(container)["segments"][0]
        info = self.store.source_info(self.admin, row["source_id"])["origin"]
        self.assertEqual(info["record_id"], "group-message-1")
        self.assertEqual(info["record_text_end"], len(text))
        self.assertEqual(json.loads(raw[slice(info["char_start"], info["char_end"])])["id"], "group-message-1")

    def test_structured_record_keeps_subject_and_pending_rule_in_same_unit(self):
        body = "差旅组当前按旧口径执行。新审批阈值仍待审核，现行口径和提议对不上。"
        raw = json.dumps({"minutes": [{"id": "m1", "text": body}]})
        units = split_units(raw, structured=True, kind="meeting")
        self.assertEqual([unit.text for unit in units], [body])
        self.model.script_attribution({"u1": [fragment(body, "fact", [self.a])]})
        segments, _ = classify(units, [{"id": self.a, "name": "甲项目", "aliases": []}], self.model)
        self.assertEqual([segment.kind for segment in segments], ["suspected_rule_change"])

    def test_generic_reference_and_static_continuation_do_not_override_fact(self):
        body = "现行差旅需向行政部门申请，已登记的数据就照原样留着。"
        units = split_units(body, structured=False, kind="document")
        self.model.script_attribution({"u1": [fragment(body, "fact", [self.a])]})
        projects = [{"id": self.a, "name": "差旅项目", "aliases": []},
                    {"id": self.b, "name": "行政固资项目", "aliases": ["行政"]}]
        segments, _ = classify(units, projects, self.model)
        self.assertEqual([(segment.kind, segment.project_ids) for segment in segments], [("fact", (self.a,))])

    def test_punctuation_repair_retries_only_invalid_record_and_preserves_exact_offsets(self):
        first = "甲项目在周四提交（运营确认）。"
        second = "甲项目下周先联调。完成后再发布！"
        raw = json.dumps({"minutes": [{"id": "a", "text": first}, {"id": "b", "text": second}]})
        units = split_units(raw, structured=True, kind="meeting")
        self.model.script_attribution(
            {"u1": [fragment(first.rstrip("）。"), "fact", [self.a])],
             "u2": [fragment(second.replace("。", ""), "fact", [self.a])]},
            {"u2": [fragment(second, "fact", [self.a])]},
        )
        segments, calls = classify(units, [{"id": self.a, "name": "甲项目", "aliases": []}], self.model)
        self.assertEqual(calls, 2)
        self.assertEqual([u["id"] for u in self.model.complete_json.call_args.args[2]["units"]], ["u2"])
        self.assertEqual([part.kind for part in segments], ["fact", "fact"])
        for original, part in zip((first, second), segments):
            self.assertEqual(part.text, original[part.origin.record_text_start:part.origin.record_text_end])

    def test_explicit_decision_reply_needs_no_reference_and_shared_restatement_stays_fact(self):
        first = "甲项目确定把第三方验收延至本周五。"
        shared = "再次确认，按现行共享规范执行，复核由当班组负责。"
        raw = json.dumps({"messages": [{"id": "a", "text": first, "reply_to": "old"},
                                      {"id": "b", "text": shared, "reply_to": "a"}]})
        self.model.script_attribution({"u1": [fragment(first, "decision", [self.a])],
                                       "u2": [fragment(shared, "decision", ["shared"])]})
        units = split_units(raw, structured=True, kind="chat")
        projects = [{"id": self.a, "name": "甲项目", "aliases": []},
                    {"id": "shared", "name": "团队共享", "aliases": []}]
        segments, calls = classify(units, projects, self.model)
        self.assertEqual(calls, 1)
        self.assertEqual([(part.kind, part.project_ids) for part in segments],
                         [("decision", (self.a,)), ("fact", ("shared",))])

    def test_in_record_approval_wins_over_the_word_proposal_but_reporting_does_not(self):
        approved = "试运行的调整提议，我拍板按新版流程准备，正式通知前仍按现行规则执行。"
        reported = "同事问我是否要拍板；这只是一个调整提议。"
        units = split_units(json.dumps({"minutes": [{"id": "a", "text": approved},
                                                   {"id": "b", "text": reported}]}),
                            structured=True, kind="meeting")
        self.model.script_attribution({
            "u1": [fragment(approved, "fact", [self.a])],
            "u2": [fragment(reported, "fact", [self.a])],
        })
        segments, _ = classify(units, [{"id": self.a, "name": "甲项目", "aliases": []}], self.model)
        self.assertEqual([(row.text, row.kind) for row in segments],
                         [(approved, "decision"), (reported, "proposal")])

    def test_project_fact_mislabelled_shared_retains_recall_in_its_project_only(self):
        local = "甲项目对照组的巡检上限为十八项。"
        general = "公司统一规定全体员工的办公设备须登记。"
        self.model.script_attribution({"u1": [fragment(local.rstrip("。"), "fact", ["shared"])],
                                       "u2": [fragment(general, "fact", ["shared"])]})
        container = self.submit(f"{local}\n\n{general}", project_ids=[self.a, self.b, "shared"])
        self.drain()
        own, shared = self.status(container)["segments"]
        self.assertEqual((own["kind"], own["project_ids"]), ("fact", [self.a]))
        self.assertEqual((shared["kind"], shared["project_ids"]), ("fact", ["shared"]))
        for project in (self.a, self.b, "shared"):
            evidence, _ = self.qa.retriever.search(self.admin, [project], "巡检和办公设备登记")
            sources = {row["source_id"] for row in evidence}
            self.assertEqual(own["source_id"] in sources, project == self.a)
        self.model.complete_json.assert_called_once()

    def test_shared_mixed_project_unit_gets_one_retry_to_split(self):
        left = "甲项目需做实地巡检"
        right = "乙项目用线上复核"
        text = f"{left}，{right}。"
        units = split_units(text, structured=False, kind="document")
        self.model.script_attribution({"u1": [fragment(text, "fact", ["shared"])]},
                                      {"u1": [fragment(left, "fact", [self.a]),
                                              fragment(right, "fact", [self.b])]})
        projects = [{"id": self.a, "name": "甲项目", "aliases": []},
                    {"id": self.b, "name": "乙项目", "aliases": []},
                    {"id": "shared", "name": "团队共享", "aliases": []}]
        segments, calls = classify(units, projects, self.model)
        self.assertEqual(calls, 2)
        self.assertEqual([part.project_ids for part in segments], [(self.a,), (self.b,)])

    def test_document_scope_review_uses_whole_passages_and_prior_attribution(self):
        first = "《入库设备复检手册》规定，仓库班长先核对清单；后续由值班员登记。"
        followup = "上述手册另要求保存签收凭证。"
        general = "所有部门的办公场地都须张贴急救联系方式。"
        units = split_units(f"{first}\n\n{followup}\n\n{general}", structured=False, kind="document")
        self.assertEqual([unit.text for unit in units], [first, followup, general])
        self.model.script_attribution({"u1": [fragment(first, "fact", [self.a])],
                                       "u2": [fragment(followup, "fact", [self.b])],
                                       "u3": [fragment(general, "ambiguous")]},
                                      {"u1": [fragment(first, "fact", [self.a])],
                                       "u2": [fragment(followup, "fact", [self.a])],
                                       "u3": [fragment(general, "fact", ["shared"])]})
        projects = [{"id": self.a, "name": "甲项目", "aliases": []},
                    {"id": self.b, "name": "乙项目", "aliases": []},
                    {"id": "shared", "name": "团队共享", "aliases": []}]
        segments, calls = classify(units, projects, self.model, review_scope=True)
        self.assertEqual(calls, 2)
        self.assertEqual([part.project_ids for part in segments], [(self.a,), (self.a,), ("shared",)])
        payload = self.model.complete_json.call_args.args[2]
        self.assertEqual([item["id"] for item in payload["units"]], ["u1", "u2", "u3"])
        first_context = next(item for item in payload["context"] if item["id"] == "u1")
        self.assertEqual(first_context["initial_scope"], [{"kind": "fact", "project_ids": [self.a]}])

    def test_full_unit_attribution_keeps_the_original_text_verbatim(self):
        text = "临时库位按申请材料标识；过期时由保管员核对。"
        units = split_units(text, structured=False, kind="document")
        self.model.script_attribution({"u1": [fragment(None, "fact", [self.a])]})
        projects = [{"id": self.a, "name": "甲项目", "aliases": []}]
        segments, calls = classify(units, projects, self.model)
        self.assertEqual(calls, 1)
        part, = segments
        self.assertEqual((part.kind, part.project_ids, part.text), ("fact", (self.a,), text))
        self.assertEqual(text[part.origin.char_start:part.origin.char_end], text)

    def test_malformed_scope_review_keeps_only_valid_initial_attributions(self):
        first = "仓库盘点差异为二十四件，原记录列出三名盘点人。"
        second = "备货计划已更新。"
        uncertain = "有一处需要再核对。"
        raw = "\n\n".join((first, second, uncertain))
        units = split_units(raw, structured=False, kind="document")
        self.model.script_attribution(
            {"u1": [fragment(first, "fact", [self.a])], "u2": [fragment(second, "fact", [self.b])]},
            {"u1": [fragment("捏造了新内容", "fact", [self.a])],
             "u2": [fragment(None, "ambiguous")],
             "u3": [fragment(None, "fact", ["unknown"])]},
        )
        projects = [{"id": self.a, "name": "甲项目", "aliases": []},
                    {"id": self.b, "name": "乙项目", "aliases": []},
                    {"id": "shared", "name": "团队共享", "aliases": []}]
        segments, calls = classify(units, projects, self.model, review_scope=True)
        self.assertEqual(calls, 2)
        self.assertEqual([(s.kind, s.project_ids) for s in segments],
                         [("fact", (self.a,)), ("ambiguous", ()), ("ambiguous", ())])
        self.assertEqual(raw[segments[0].origin.char_start:segments[0].origin.char_end], first)
        targets = self.model.complete_json.call_args.args[2]["units"]
        self.assertEqual(targets[0]["initial_scope"], [{"kind": "fact", "project_ids": [self.a]}])

    def test_existing_worker_indexes_mixed_projection(self):
        container = self.submit("【甲项目】已确认预算上限为500元。")
        args = ["harness.backend", "--data-dir", str(self.root), "worker", "--qa-index", "--once"]
        with (patch("sys.argv", args), patch("harness.backend.__main__.configured_model", return_value=self.model),
              patch("harness.backend.__main__.configured_embedder", return_value=Embeddings())):
            for _ in range(3):
                self.assertIsNone(main())
        self.assertEqual(self.status(container)["index_status"], "ready")
        self.model.complete_json.assert_not_called()

    def test_confirming_new_attribution_retires_the_old_source_even_for_old_snapshots(self):
        text = "会议需要确认归属的独立段落。"
        self.model.script_attribution({"u1": [fragment(text, "ambiguous")]})
        container = self.submit(text)
        self.drain()
        segment, = self.status(container)["segments"]
        self.assertEqual(segment["kind"], "ambiguous")
        url = f"/api/v1/containers/{container}/segments/{segment['id']}/assignment"
        self.assertEqual(self.client.post(url, headers=self.headers, json={
            "project_id": self.b, "confirmed": False,
        }).status_code, 422)
        for project in (self.a, self.b):
            response = self.client.post(url, headers=self.headers, json={
                "project_id": project, "confirmed": True,
            })
            self.assertEqual(response.status_code, 202, response.text)
            source = response.json()["source_id"]
            if project == self.a:
                first_review = source
                self.assertTrue(self.store.process_next())
                self.assertTrue(self.qa.retriever.index_next())
                with self.store.database.connect() as conn:
                    revision = self.store.database.revision(conn)
                evidence, _ = self.qa.retriever.search(self.admin, [self.a], "独立段落")
                self.assertEqual([item["source_id"] for item in evidence], [first_review])
        self.assertEqual(self.client.get(f"/api/v1/sources/{first_review}", headers=self.headers).status_code, 404)
        evidence, _ = self.qa.retriever.search(self.admin, [self.a], "独立段落", snapshot=(revision, 1.0))
        self.assertNotIn(first_review, {item["source_id"] for item in evidence})
        self.assertTrue(self.store.process_next())
        self.assertTrue(self.qa.retriever.index_next())
        evidence, _ = self.qa.retriever.search(self.admin, [self.b], "独立段落")
        self.assertEqual([item["source_id"] for item in evidence], [source])

    def test_explicit_private_chat_marker_is_rejected_before_model_call(self):
        content = json.dumps({"chat_type": "p2p", "messages": [{"id": "private-1", "text": "甲项目预算"}]})
        response = self.client.post("/api/v1/containers", headers=self.headers, json={
            "content": content, "kind": "chat", "filename": "聊天.json",
        })
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "private_chat_unsupported")
        self.assertFalse(self.ingestion.process_next())
        self.model.complete_json.assert_not_called()

    def test_revoking_uploader_project_during_model_call_prevents_projection(self):
        text = "甲项目的预算依照批准口径计算。"
        self.model.script_attribution({"u1": [fragment(text, "fact", [self.a])]})
        container = self.submit(text)
        complete = self.model.complete_json

        def classify_and_revoke(*args, **kwargs):
            answer = complete(*args, **kwargs)
            self.store.set_membership(self.admin, self.b, self.admin["id"], None)
            return answer

        with patch.object(self.model, "complete_json", side_effect=classify_and_revoke):
            self.assertTrue(self.ingestion.process_next())
        with self.store.database.connect() as conn:
            row = conn.execute("SELECT status, error FROM containers WHERE id = ?", (container,)).fetchone()
            self.assertEqual(tuple(row), ("failed", "access_revoked"))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0], 0)

    def test_long_fact_ending_with_reference_phrase_is_not_promoted_to_decision(self):
        long_fact = ("甲项目验收基线包含三项核心指标：一是流程单据回传时效不超过两小时，"
                     "二是巡检抽查覆盖率不低于九成，三是季度复盘材料须在月底前归档，后面都按这个口径。")
        explicit = "甲项目正式拍板将抽查覆盖率固定为九成，就这么定。"
        raw = json.dumps({"messages": [{"id": "m1", "text": long_fact}, {"id": "m2", "text": explicit}]})
        units = split_units(raw, structured=True, kind="chat")
        self.model.script_attribution({
            "u1": [fragment(long_fact, "fact", [self.a])],
            "u2": [fragment(explicit, "fact", [self.a])],
        })
        segments, _ = classify(units, [{"id": self.a, "name": "甲项目", "aliases": []}], self.model)
        self.assertEqual([segment.kind for segment in segments], ["fact", "decision"])

    def test_mixed_ingestion_retries_once_on_model_unavailable_and_serializes_retry(self):
        text = "甲项目的审批上限按300元执行。"
        raw = json.dumps({"messages": [{"id": "m1", "text": text}]})
        self.model.script_attribution({"u1": [fragment(text, "fact", [self.a])]})
        container = self.submit(raw, kind="chat", filename="群聊.json")
        seen_workers = []
        original_classify = classify

        def flaky_classify(*args, **kwargs):
            seen_workers.append(kwargs.get("workers"))
            if len(seen_workers) == 1:
                raise StoreError(503, "model_unavailable")
            return original_classify(*args, **kwargs)

        with patch("harness.ingestion.service.classify", side_effect=flaky_classify):
            self.assertTrue(self.ingestion.process_next())
            mid = self.status(container)
            self.assertEqual((mid["status"], mid["error"]), ("queued", "model_unavailable"))
            self.assertTrue(self.ingestion.process_next())
            done = self.status(container)
            self.assertEqual((done["status"], done["error"]), ("classified", None))
        self.assertEqual(seen_workers, [3, 1])

        other = self.submit(json.dumps({"messages": [{"id": "m2", "text": "甲项目补充说明。"}]}),
                            kind="chat", filename="群聊2.json")
        with patch("harness.ingestion.service.classify", side_effect=StoreError(503, "model_unavailable")):
            self.assertTrue(self.ingestion.process_next())
            self.assertEqual(self.status(other)["status"], "queued")
            self.assertTrue(self.ingestion.process_next())
            failed = self.status(other)
            self.assertEqual((failed["status"], failed["error"]), ("failed", "model_unavailable"))
            self.assertFalse(self.ingestion.process_next())
