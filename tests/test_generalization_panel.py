"""Offline unit tests for daily stress set, V3 blind sampler/annotator, and separated panel."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harness.schedule import layered
from evaluation.review_admission import daily_stress, generalization_panel, v3_blind


class FakeModel:
    def __init__(self, handler, name="fake-model", endpoint="https://example.invalid/chat/completions"):
        self.handler = handler
        self.name = name
        self.endpoint = endpoint
        self.calls = 0

    def complete_json(self, task, instructions, data, *, max_tokens=1800):
        self.calls += 1
        return self.handler(task, instructions, data), {"total_tokens": 50}

    def close(self):
        pass


def _make_mini_v3_bundle(root: Path) -> Path:
    (root / "sources").mkdir(parents=True)
    chat = {
        "project_id": "proj-a",
        "messages": [
            {"id": "c-1", "at": "2026-01-01T10:00:00+08:00", "speaker": "u1", "text": "建议把审批阈值从500改到300元。"},
            {"id": "c-2", "at": "2026-01-01T10:05:00+08:00", "speaker": "u2", "text": "昨天日志已经归档完毕。"},
            {"id": "c-3", "at": "2026-01-01T10:10:00+08:00", "speaker": "u3", "text": "同意刚才的调整。", "reply_to": "c-1"},
            {"id": "c-4", "at": "2026-01-01T10:15:00+08:00", "speaker": "u1", "text": "后续补充材料明天发。"},
        ],
    }
    (root / "sources/chat.json").write_text(json.dumps(chat, ensure_ascii=False), encoding="utf-8")

    meeting = {
        "project_id": "proj-a",
        "minutes": [
            {"id": "m-1", "at": "2026-01-02T14:00:00+08:00", "agenda": "提议", "text": "评审提出将发版门槛提高到80%覆盖率。"},
            {"id": "m-2", "at": "2026-01-02T14:05:00+08:00", "agenda": "进度", "text": "研发本周已完成联调环境搭建。"},
        ],
    }
    (root / "sources/meeting.json").write_text(json.dumps(meeting, ensure_ascii=False), encoding="utf-8")

    decision = {
        "project_id": "proj-a",
        "decisions": [
            {"id": "d-1", "at": "2026-01-03T09:00:00+08:00", "actor_id": "owner-a", "text": "Owner 宣布正式采用300元审批阈值。"},
        ],
    }
    (root / "sources/decision.json").write_text(json.dumps(decision, ensure_ascii=False), encoding="utf-8")

    doc_md = (
        "<!-- doc-1 -->\n"
        "本章节记录旧版审批规则基线：单笔报销超过500元需部门主管审批，普通资料归档无需额外流程。\n"
        "<!-- doc-2 -->\n"
        "附表列出2025年各月测试环境故障次数及平均恢复时长，仅作历史统计参考。\n"
    )
    (root / "sources/doc.md").write_text(doc_md, encoding="utf-8")

    suite = {
        "schema_version": "3.0",
        "dataset_id": "mini-v3",
        "workspace_id": "mini-v3",
        "projects": [{"id": "proj-a", "title": "项目A", "aliases": ["A"], "is_shared": False}],
        "sources": [
            {
                "id": "src-doc",
                "project_id": "proj-a",
                "title": "规则基线",
                "format": "markdown",
                "visibility": "project",
                "applies_to": ["proj-a"],
                "available_at": "2025-12-31T09:00:00+08:00",
                "path": "sources/doc.md",
                "record_ids": ["doc-1", "doc-2"],
                "origin": "synthetic",
                "attachment_ids": [],
            },
            {
                "id": "src-chat",
                "project_id": "proj-a",
                "title": "项目群",
                "format": "chat_json",
                "visibility": "project",
                "applies_to": ["proj-a"],
                "available_at": "2026-01-01T10:15:00+08:00",
                "path": "sources/chat.json",
                "record_ids": ["c-1", "c-2", "c-3", "c-4"],
                "origin": "synthetic",
                "attachment_ids": [],
            },
            {
                "id": "src-meeting",
                "project_id": "proj-a",
                "title": "评审会",
                "format": "meeting_json",
                "visibility": "project",
                "applies_to": ["proj-a"],
                "available_at": "2026-01-02T14:05:00+08:00",
                "path": "sources/meeting.json",
                "record_ids": ["m-1", "m-2"],
                "origin": "synthetic",
                "attachment_ids": [],
            },
            {
                "id": "src-decision",
                "project_id": "proj-a",
                "title": "发布单",
                "format": "decision_json",
                "visibility": "project",
                "applies_to": ["proj-a"],
                "available_at": "2026-01-03T09:00:00+08:00",
                "path": "sources/decision.json",
                "record_ids": ["d-1"],
                "origin": "synthetic",
                "attachment_ids": [],
            },
        ],
        "changes": [
            {
                "id": "chg-1",
                "project_id": "proj-a",
                "change_kind": "numeric_evolution",
                "base_record_id": "doc-1",
                "subject": "审批阈值",
                "proposal_record_ids": ["c-1", "m-1"],
                "publication_record_id": "d-1",
                "draft_source_ids": ["src-doc"],
            }
        ],
    }
    (root / "suite.json").write_text(json.dumps(suite, ensure_ascii=False), encoding="utf-8")
    return root


class GeneralizationPanelTests(unittest.TestCase):
    def test_daily_stress_bundle_integrity(self):
        with TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            manifest = daily_stress.build_bundle(tmp_path / "daily")
            self.assertEqual(manifest["count"], 60)
            self.assertEqual(manifest["by_admission"], {"no_review": 40, "needs_context": 6, "review": 14})
            self.assertEqual(manifest["by_bucket"]["pure_chitchat"], 14)
            inputs = json.loads((tmp_path / "daily/inputs.json").read_text(encoding="utf-8"))
            refs = json.loads((tmp_path / "daily/reference.json").read_text(encoding="utf-8"))
            self.assertEqual(len(inputs), 60)
            self.assertEqual({c["record_id"] for c in inputs}, {r["record_id"] for r in refs["rows"]})
            self.assertTrue((tmp_path / "daily/review.csv").exists())

    def test_v3_blind_sample_and_annotate_no_future_leak(self):
        with TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            bundle = _make_mini_v3_bundle(tmp_path / "bundle")
            out = tmp_path / "v3_out"
            manifest = v3_blind.sample_v3_bundle(bundle, out, seed=42)
            self.assertEqual(manifest["count"], 9)
            self.assertEqual(manifest["with_reply_to"], 1)
            inputs = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
            by_id = {c["record_id"]: c for c in inputs}

            for case in inputs:
                for ctx in case["context"]:
                    self.assertLessEqual(ctx["at"], case["evaluated_at"])
            c3_ctx_ids = {ctx["id"] for ctx in by_id["c-3"]["context"]}
            self.assertIn("c-1", c3_ctx_ids)
            self.assertNotIn("c-4", c3_ctx_ids)

            policy = tmp_path / "policy.md"
            policy.write_text("# test policy\n", encoding="utf-8")

            def fake_judge(_task, _prompt, data):
                target = data["target"]
                rid = target["record_id"]
                if rid in {"c-1", "m-1", "d-1"}:
                    return {
                        "record_id": rid,
                        "admission": "review",
                        "text_self_contained": True,
                        "reason": "实质规则变更",
                        "units": [
                            {
                                "admission": "review",
                                "project_id": "proj-a",
                                "statement": "将规则参数调整为原文所述新标准。",
                                "quote": target["text"],
                                "context_ids": [rid],
                                "missing_context": [],
                                "next_action": "create_review",
                            }
                        ],
                    }
                if rid == "c-3":
                    return {
                        "record_id": rid,
                        "admission": "needs_context",
                        "text_self_contained": False,
                        "reason": "依赖上文指代",
                        "units": [
                            {
                                "admission": "needs_context",
                                "project_id": "proj-a",
                                "statement": None,
                                "quote": target["text"],
                                "context_ids": ["c-1"],
                                "missing_context": ["referenced_target"],
                                "next_action": "resolve_reference",
                            }
                        ],
                    }
                return {
                    "record_id": rid,
                    "admission": "no_review",
                    "text_self_contained": True,
                    "reason": "普通事实或基线",
                    "units": [
                        {
                            "admission": "no_review",
                            "project_id": "proj-a",
                            "statement": None,
                            "quote": target["text"],
                            "context_ids": [rid],
                            "missing_context": [],
                            "next_action": "record",
                        }
                    ],
                }

            judge = FakeModel(fake_judge, name="gpt-test")
            summary = v3_blind.annotate_bundle(out, judge, policy_path=policy, parallel=2)
            self.assertEqual(summary["state"], "completed")
            self.assertEqual(summary["by_admission"], {"review": 3, "no_review": 5, "needs_context": 1})
            self.assertEqual(summary["text_self_contained"], 8)
            self.assertTrue((out / "reference.json").exists())
            self.assertTrue((out / "annotations.csv").exists())

    def test_generalization_panel_separated_metrics_and_trend_verdict(self):
        self.assertNotEqual(generalization_panel.LAYERED_FROZEN_PROMPT, layered.WRITE_PROMPT)
        frozen_plan = Path(".local/admission-layered-frozen/plan.json")
        if frozen_plan.exists():
            saved_prompt = json.loads(frozen_plan.read_text(encoding="utf-8"))["prompt_layered"]
            self.assertEqual(generalization_panel.LAYERED_FROZEN_PROMPT, saved_prompt)

        with TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            ds1 = tmp_path / "ds1"
            ds2 = tmp_path / "ds2"
            ds1.mkdir()
            ds2.mkdir()

            def write_ds(folder, rows):
                inputs = [
                    {"record_id": rid, "text": txt, "bucket": bucket, "source_kind": sk, "reply_to": None}
                    for rid, bucket, sk, _adm, txt, _sc in rows
                ]
                ref = {
                    "version": "test",
                    "rows": [
                        {"record_id": rid, "admission": adm, "text_self_contained": sc, "bucket": bucket, "units": []}
                        for rid, bucket, _sk, adm, _txt, sc in rows
                    ],
                }
                (folder / "inputs.json").write_text(json.dumps(inputs, ensure_ascii=False), encoding="utf-8")
                (folder / "reference.json").write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")

            write_ds(
                ds1,
                [
                    ("a1", "pure_chitchat", "chat", "no_review", "中午吃啥呀", True),
                    ("a2", "colloquial_change", "chat", "review", "下周起报销超300需总监批", True),
                    ("a3", "short_reply", "chat", "needs_context", "同意刚才那个", True),
                ],
            )
            write_ds(
                ds2,
                [
                    ("b1", "doc_haystack", "document", "no_review", "上月可用性99.95%。", True),
                    ("b2", "chat_proposal", "chat", "review", "提议灰度阈值改为50%。", True),
                    ("b3", "chat_reply", "chat", "needs_context", "按上面说的改。", False),
                ],
            )

            panel_out = tmp_path / "panel"
            plan = generalization_panel.prepare(
                [("daily", ds1), ("v3", ds2)],
                panel_out,
                model="fake-deepseek",
                endpoint="https://example.invalid",
                repeats=1,
                parallel=2,
            )
            self.assertEqual(plan["planned_calls"], 18)

            def fake_reader(_task, instructions, data):
                text = data["text"]
                is_baseline = "state_requests" not in instructions
                is_frozen = instructions == generalization_panel.LAYERED_FROZEN_PROMPT
                if "报销超300" in text or "灰度阈值" in text:
                    claim = {"statement": "采用新规则", "quote": text, "subject": "规则", "rule_key": None}
                    return {"claims": [claim]} if is_baseline else {"claims": [claim], "state_requests": []}
                if "中午吃啥" in text or "可用性" in text:
                    if is_frozen:
                        claim = {"statement": "误报", "quote": text, "subject": "误报", "rule_key": None}
                        return {"claims": [claim], "state_requests": []}
                    return {"claims": []} if is_baseline else {"claims": [], "state_requests": []}
                if is_baseline:
                    return {"claims": []}
                return {
                    "claims": [],
                    "state_requests": [{"kind": "resolve_reference", "quote": text, "subject": None, "reason": "缺指代"}],
                }

            reader = FakeModel(fake_reader, name="fake-deepseek", endpoint="https://example.invalid/chat/completions")
            report = generalization_panel.run(panel_out, reader)
            self.assertEqual(report["state"], "completed")
            self.assertEqual(set(report["datasets"].keys()), {"daily", "v3"})
            self.assertEqual(report["datasets"]["daily"]["arms"]["layered_frozen"]["combined"]["no_review_false_positive"], 1)
            self.assertEqual(report["datasets"]["daily"]["arms"]["layered_current"]["combined"]["no_review_false_positive"], 0)
            self.assertEqual(report["datasets"]["v3"]["arms"]["layered_frozen"]["combined"]["no_review_false_positive"], 1)
            self.assertEqual(report["datasets"]["v3"]["arms"]["layered_current"]["combined"]["no_review_false_positive"], 0)
            self.assertEqual(report["datasets"]["v3"]["self_contained_count"], 2)
            self.assertEqual(report["datasets"]["v3"]["arms"]["layered_current"]["self_contained_combined"]["planned"], 2)

            md = (panel_out / "report.md").read_text(encoding="utf-8")
            self.assertIn("同向提升", md)
            self.assertIn("## 数据集：daily", md)
            self.assertIn("## 数据集：v3", md)

    def test_v3_finalize_from_raw_snaps_whitespace_and_ellipsis_quotes(self):
        case = {
            "record_id": "x-1",
            "text": "第一行：正式恢复v1旧方案。\n第二行：同时保留审计日志。",
            "evaluated_at": "2026-01-01T10:00:00+08:00",
            "bucket": "decision_publication",
            "source_kind": "decision",
            "reply_to": None,
            "bound_project_ids": ["p1"],
            "projects": [{"id": "p1", "name": "P1"}],
            "context": [{"id": "x-1"}],
        }
        raw_ellipsis = {
            "record_id": "x-1",
            "admission": "review",
            "text_self_contained": True,
            "reason": "规则变更",
            "units": [
                {
                    "admission": "review",
                    "project_id": "p1",
                    "statement": "恢复v1并保留审计日志。",
                    "quote": "正式恢复v1...保留审计日志。",
                    "context_ids": ["x-1"],
                    "missing_context": [],
                    "next_action": "create_review",
                }
            ],
        }
        with self.assertRaises(ValueError):
            v3_blind.validate_annotation(raw_ellipsis, case, allow_quote_snap=False)
        cleaned = v3_blind.validate_annotation(raw_ellipsis, case, allow_quote_snap=True)
        self.assertEqual(cleaned["admission"], "review")
        self.assertIn(cleaned["units"][0]["quote"], case["text"])
        self.assertEqual(cleaned["quote_normalization"], ["ellipsis_expanded"])


if __name__ == "__main__":
    unittest.main()
