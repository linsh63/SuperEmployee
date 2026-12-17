"""Offline unit tests for dialogue fixtures, hardened 3-architecture runner, and OfficePrism synthesizer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.review_admission import dialogue_cases, dialogue_experiment, dialogue_synth


class FakeModel:
    def __init__(self, handler, name="fake-deepseek", endpoint="https://example.invalid/chat/completions"):
        self.handler = handler
        self.name = name
        self.endpoint = endpoint

    def complete_json(self, task, instructions, data, *, max_tokens=2400):
        return self.handler(task, instructions, data), {"total_tokens": 100}

    def close(self):
        pass


class DialogueExperimentTests(unittest.TestCase):
    def test_dialogue_fixture_v2_integrity(self):
        with TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            manifest = dialogue_cases.build_dialogue_bundle(tmp / "dlg")
            self.assertEqual(manifest["dialogue_count"], 20)
            self.assertEqual(manifest["window_count"], 25)
            self.assertEqual(
                manifest["by_window_expected_action"],
                {"no_review": 11, "review": 12, "needs_context": 2},
            )
            dialogues = json.loads((tmp / "dlg/dialogues.json").read_text(encoding="utf-8"))
            for dlg in dialogues:
                for win in dlg["windows"]:
                    seen = set()
                    for msg in win["messages"]:
                        rt = msg.get("reply_to")
                        if rt:
                            self.assertIn(rt, seen, f"Invalid reply_to {rt} in {win['window_id']}")
                        seen.add(msg["id"])

    def test_state_machine_suppresses_echo_but_allows_material_revision_and_cross_window_quote(self):
        w1_msgs = [
            {"id": "m1", "at": "t1", "speaker": "A", "text": "下个月起团建费超过1000元须部门负责人审批。"},
            {"id": "m2", "at": "t2", "speaker": "B", "text": "行，按1000元审批定下来。"},
        ]
        w2_echo = [
            {"id": "m3", "at": "t3", "speaker": "C", "text": "刚看到，我也支持超1000元走负责人审批，+1。"},
        ]
        w3_rev = [
            {"id": "m4", "at": "t4", "speaker": "D", "text": "财务复核完太松了，改为单次超过600元就须部门负责人审批。"},
        ]

        # W1: first convergence -> emits 1 review (1000元)
        raw1 = {
            "topics": [
                {
                    "topic_id": "t1",
                    "subject": "团建费审批门槛",
                    "status": "converged",
                    "latest_proposal": "团建费单次超过1000元须部门负责人审批",
                    "open_blockers": None,
                    "evidence_msg_ids": ["m1", "m2"],
                    "emit_claim": {
                        "statement": "团建费单次超过1000元须部门负责人审批。",
                        "quote": "下个月起团建费超过1000元须部门负责人审批",
                        "subject": "团建费审批门槛",
                    },
                    "state_request": None,
                }
            ]
        }
        out1, topics1 = dialogue_experiment.apply_state_machine_step(raw1, w1_msgs, [], [])
        self.assertEqual(out1["action"], "review")
        self.assertEqual(len(out1["claims"]), 1)
        self.assertEqual(topics1[0]["status"], "review_raised")

        # W2: duplicate echo (even if model accidentally sets converged + quotes W1) -> deterministically suppressed!
        raw2 = {
            "topics": [
                {
                    "topic_id": "t1",
                    "subject": "团建费审批门槛",
                    "status": "converged",
                    "latest_proposal": "团建费单次超过1000元须部门负责人审批",
                    "open_blockers": None,
                    "evidence_msg_ids": ["m1", "m3"],
                    "emit_claim": {
                        "statement": "团建费单次超过1000元须部门负责人审批。",
                        "quote": "下个月起团建费超过1000元须部门负责人审批",
                        "subject": "团建费审批门槛",
                    },
                    "state_request": None,
                }
            ]
        }
        out2, topics2 = dialogue_experiment.apply_state_machine_step(raw2, w2_echo, topics1, w1_msgs)
        self.assertEqual(out2["action"], "no_review")
        self.assertEqual(out2["claims"], [])

        # W3: material revision (1000 -> 600) -> MUST emit a NEW revision review!
        raw3 = {
            "topics": [
                {
                    "topic_id": "t1",
                    "subject": "团建费审批门槛",
                    "status": "converged",
                    "latest_proposal": "团建费单次超过600元须部门负责人审批",
                    "open_blockers": None,
                    "evidence_msg_ids": ["m4"],
                    "emit_claim": {
                        "statement": "团建费单次超过600元须部门负责人审批。",
                        "quote": "改为单次超过600元就须部门负责人审批",
                        "subject": "团建费审批门槛",
                    },
                    "state_request": None,
                }
            ]
        }
        out3, topics3 = dialogue_experiment.apply_state_machine_step(raw3, w3_rev, topics2, w1_msgs + w2_echo)
        self.assertEqual(out3["action"], "review")
        self.assertEqual(len(out3["claims"]), 1)
        self.assertTrue(out3["claims"][0]["is_revision"])
        self.assertIn("600", topics3[0]["raised_statement"])

    def test_strict_all_groups_scoring_catches_dropped_condition(self):
        win_spec = {
            "window_id": "w1",
            "expected_action": "review",
            "expected_review_count": 1,
            "must_include_all_groups": [["800"], ["外包"]],
            "must_not_include": ["1500"],
        }
        # Dropped "外包" condition -> must fail converged_exact and flag condition_dropped!
        missing_cond = dialogue_experiment.score_window_outcome(
            win_spec, {"action": "review", "claims": [{"statement": "采购免签额度提高到800元。"}]}
        )
        self.assertFalse(missing_cond["converged_exact"])
        self.assertTrue(missing_cond["condition_dropped"])

        # Both 800 and 外包 present, no 1500 -> passes strictly!
        full = dialogue_experiment.score_window_outcome(
            win_spec, {"action": "review", "claims": [{"statement": "常规办公采购免签额度提高到800元，外包服务除外。"}]}
        )
        self.assertTrue(full["converged_exact"])
        self.assertFalse(full["condition_dropped"])

    def test_end_to_end_three_architecture_runner_and_report(self):
        mini_dialogues = [dialogue_cases.DIALOGUES[3], dialogue_cases.DIALOGUES[9]]
        with TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            dlg_path = tmp / "dialogues.json"
            dlg_path.write_text(json.dumps(mini_dialogues, ensure_ascii=False), encoding="utf-8")
            out = tmp / "exp"
            plan = dialogue_experiment.prepare(
                dlg_path, out, model="fake-deepseek", endpoint="https://example.invalid", repeats=1, parallel=2
            )
            self.assertEqual(plan["planned_calls"], 20)

            def fake_handler(task, _instructions, data):
                if task == "assess_write":
                    txt = data["text"]
                    if "1000元" in txt or "300元" in txt:
                        return {
                            "claims": [{"statement": txt[:30], "quote": txt, "subject": "规则", "rule_key": None}],
                            "state_requests": [],
                        }
                    return {"claims": [], "state_requests": []}
                if task == "assess_window":
                    msgs = data["messages"]
                    if any("按上午说的" in m["text"] for m in msgs):
                        m = next(m for m in msgs if "按上午说的" in m["text"])
                        return {
                            "claims": [],
                            "state_requests": [
                                {
                                    "kind": "resolve_reference",
                                    "quote": m["text"],
                                    "evidence_msg_ids": [m["id"]],
                                    "subject": "退款分级",
                                    "reason": "上午方案不在本窗口内",
                                }
                            ],
                        }
                    return {"claims": [], "state_requests": []}
                msgs = data["new_messages"]
                topics = data["active_topics"]
                if any("300元以内" in m["text"] for m in msgs):
                    return {
                        "topics": [
                            {
                                "topic_id": "t1",
                                "subject": "退款分级权限",
                                "status": "stalled",
                                "latest_proposal": "300元以内组长直批，超300升总监",
                                "open_blockers": "待IT确认",
                                "evidence_msg_ids": [msgs[1]["id"]],
                                "emit_claim": None,
                                "state_request": None,
                            }
                        ]
                    }
                if topics and any("按上午说的" in m["text"] for m in msgs):
                    m = next(m for m in msgs if "按上午说的" in m["text"])
                    return {
                        "topics": [
                            {
                                "topic_id": "t1",
                                "subject": "退款分级权限",
                                "status": "converged",
                                "latest_proposal": topics[0]["latest_proposal"],
                                "open_blockers": None,
                                "evidence_msg_ids": [m["id"]],
                                "emit_claim": {
                                    "statement": "客服退款300元以内组长直批，超300元升总监，下周一执行。",
                                    "quote": m["text"],
                                    "subject": "退款分级权限",
                                },
                                "state_request": None,
                            }
                        ]
                    }
                return {"topics": []}

            reader = FakeModel(fake_handler)
            report = dialogue_experiment.run(out, reader)
            self.assertEqual(report["state"], "completed")
            self.assertEqual(report["metrics"]["topic_state_machine"]["cross_window_pass"], 1)
            self.assertEqual(report["metrics"]["topic_state_machine"]["dialogue_strict_pass"], 2)

    def test_dialogue_synth_plan_and_realism_gates(self):
        fake_seeds = {
            dom: {
                "domain": dom,
                "domain_cn": dialogue_synth.DOMAIN_CN[dom],
                "rule_sections": [
                    {"title": f"{dom}-规则1", "text": f"- {dom}现行审批阈值500元，超额需部门总监审批。"},
                    {"title": f"{dom}-规则2", "text": f"- {dom}外包采购须法务复核后方可下单。"},
                ],
                "scenarios": [{"task_id": f"t-{dom}-1", "scenario": f"{dom}业务背景描述", "department": dom, "caller": "张三"}],
                "names": ["张三", "李四", "王五", "赵六"],
            }
            for dom in dialogue_synth.DOMAINS
        }
        bps = dialogue_synth.build_synthesis_plan(fake_seeds, seed=123)
        self.assertEqual(len(bps), 60)
        self.assertEqual(sum(1 for b in bps if b["split"] == "dev"), 24)
        self.assertEqual(sum(1 for b in bps if b["split"] == "holdout"), 36)
        self.assertEqual(len({b["domain"] for b in bps}), 7)

        bp_conv = next(b for b in bps if b["bucket"] == "single_window_converged")
        did = bp_conv["dialogue_id"]
        good_raw = {
            "title": "采购免签阈值调整",
            "project_name": "财务采购协同",
            "existing_rules": ["现行500元以下免签。"],
            "reason": "淘汰1500后收敛到800且外包除外",
            "windows": [
                {
                    "window_id": f"{did}-w1",
                    "must_include_all_groups": [["800"], ["外包"]],
                    "must_not_include": ["1500"],
                    "messages": [
                        {"id": f"{did}-m1", "at": "2026-12-10T10:00:00+08:00", "speaker": "张三", "reply_to": None, "text": "建议免签额度从500提到1500元。"},
                        {"id": f"{did}-m2", "at": "2026-12-10T10:01:00+08:00", "speaker": "李四", "reply_to": f"{did}-m1", "text": "1500风险高，提到800元且外包类除外比较稳。"},
                        {"id": f"{did}-m3", "at": "2026-12-10T10:02:00+08:00", "speaker": "王五", "reply_to": f"{did}-m2", "text": "行，按李四说的800来，下周一试行。"},
                        {"id": f"{did}-m4", "at": "2026-12-10T10:02:30+08:00", "speaker": "张三", "reply_to": None, "text": "收到。"},
                    ],
                }
            ],
        }
        validated = dialogue_synth.validate_synthesized_dialogue(good_raw, bp_conv)
        self.assertEqual(validated["bucket"], "single_window_converged")

        # Meta signpost word must be rejected by gate (including prompt leakage like 窗口里)
        bad_meta = json.loads(json.dumps(good_raw))
        bad_meta["windows"][0]["messages"][2]["text"] = "行，按800来，窗口里1500先别管。"
        with self.assertRaises(ValueError):
            dialogue_synth.validate_synthesized_dialogue(bad_meta, bp_conv)

        # Single-ticket seed_scenario must be gated out of review & needs_context buckets
        self.assertNotIn("seed_scenario", dialogue_synth.build_author_payload(bp_conv))
        bp_pure = next(b for b in bps if b["bucket"] == "pure_business_discussion")
        self.assertIn("seed_scenario", dialogue_synth.build_author_payload(bp_pure))
        bp_nc = next(b for b in bps if b["bucket"] == "true_needs_context")
        self.assertNotIn("seed_scenario", dialogue_synth.build_author_payload(bp_nc))

        # Cross-window anaphora gate: W2 repeating all W1 core terms must fail; true anaphora must pass
        bp_cw = next(b for b in bps if b["bucket"] == "cross_window_converged")
        cw_id = bp_cw["dialogue_id"]
        cw_repeats = {
            "title": "采购免签额度跨午确认",
            "project_name": "财务采购协同",
            "existing_rules": ["现行500元以下免签。"],
            "reason": "上午暂缓下午确认",
            "windows": [
                {
                    "window_id": f"{cw_id}-w1",
                    "must_include_all_groups": [],
                    "must_not_include": [],
                    "messages": [
                        {"id": f"{cw_id}-m1", "at": "2026-12-10T10:00:00+08:00", "speaker": "张三", "reply_to": None, "text": "采购免签额度改到800元，外包类除外，下午核完预算再拍。"},
                        {"id": f"{cw_id}-m2", "at": "2026-12-10T10:01:00+08:00", "speaker": "李四", "reply_to": f"{cw_id}-m1", "text": "行，下午核完再定。"},
                        {"id": f"{cw_id}-m3", "at": "2026-12-10T10:02:00+08:00", "speaker": "王五", "reply_to": None, "text": "收到。"},
                    ],
                },
                {
                    "window_id": f"{cw_id}-w2",
                    "must_include_all_groups": [["800"], ["外包"]],
                    "must_not_include": [],
                    "messages": [
                        {"id": f"{cw_id}-m4", "at": "2026-12-10T15:00:00+08:00", "speaker": "李四", "reply_to": None, "text": "核完了没问题，按800元且外包除外定下来。"},
                        {"id": f"{cw_id}-m5", "at": "2026-12-10T15:01:00+08:00", "speaker": "张三", "reply_to": f"{cw_id}-m4", "text": "妥，就这么定。"},
                    ],
                },
            ],
        }
        with self.assertRaises(ValueError):
            dialogue_synth.validate_synthesized_dialogue(cw_repeats, bp_cw)

        cw_anaphoric = json.loads(json.dumps(cw_repeats))
        cw_anaphoric["windows"][1]["messages"][0]["text"] = "核完了没问题，就按上午商量好的新口径定下来，下月起执行。"
        validated_cw = dialogue_synth.validate_synthesized_dialogue(cw_anaphoric, bp_cw)
        self.assertEqual(validated_cw["bucket"], "cross_window_converged")

        # Automated semantic audit gate must reject change_level_valid=False and accept clean pass
        def audit_reject(_task, _inst, _data):
            return {
                "change_level_valid": False,
                "natural_and_coherent": True,
                "scoring_spec_clean": True,
                "pass_audit": False,
                "fix_instruction": "这是单笔业务执行，不是团队级规则变更",
            }

        with self.assertRaises(ValueError):
            dialogue_synth.audit_synthesized_dialogue(FakeModel(audit_reject), validated, bp_conv)

        def audit_pass(_task, _inst, _data):
            return {
                "change_level_valid": True,
                "natural_and_coherent": True,
                "scoring_spec_clean": True,
                "pass_audit": True,
                "fix_instruction": "",
            }

        res, _u = dialogue_synth.audit_synthesized_dialogue(FakeModel(audit_pass), validated, bp_conv)
        self.assertTrue(res["pass_audit"])

    def test_prod_chat_topics_arm_uses_hardened_module_reply_context_and_retry(self):
        mini_dialogues = [dialogue_cases.DIALOGUES[9]]
        with TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            dlg_path = tmp / "dialogues.json"
            dlg_path.write_text(json.dumps(mini_dialogues, ensure_ascii=False), encoding="utf-8")
            out = tmp / "exp-prod"
            plan = dialogue_experiment.prepare(
                dlg_path,
                out,
                model="fake-deepseek",
                endpoint="https://example.invalid",
                repeats=1,
                archs=("prod_chat_topics",),
                parallel=1,
            )
            self.assertEqual(plan["archs"], ["prod_chat_topics"])
            self.assertIn("harness/schedule/chat_topics.py", plan["implementation"])

            w2_attempts = [0]

            def prod_handler(task, instructions, data):
                self.assertEqual(task, "assess_chat_window")
                self.assertIn("reply_context_messages", data)
                msgs = data["new_messages"]
                if any("300元以内" in m["text"] for m in msgs):
                    m_prop = next(m for m in msgs if "300元以内" in m["text"])
                    return {
                        "topics": [
                            {
                                "topic_id": "t1",
                                "subject": "退款分级权限",
                                "status": "stalled",
                                "latest_proposal": "300元以内组长直批，超300升总监",
                                "open_blockers": "待IT确认",
                                "evidence_msg_ids": [m_prop["id"]],
                                "emit_claim": None,
                                "state_request": None,
                            }
                        ]
                    }
                w2_attempts[0] += 1
                m_confirm = next(m for m in msgs if "按上午说的" in m["text"])
                if w2_attempts[0] == 1:
                    # Trigger targeted 1-retry on bad quote
                    return {
                        "topics": [
                            {
                                "topic_id": "t1",
                                "subject": "退款分级权限",
                                "status": "converged",
                                "latest_proposal": "300元以内组长直批，超300升总监",
                                "open_blockers": None,
                                "evidence_msg_ids": [m_confirm["id"]],
                                "emit_claim": {
                                    "statement": "客服退款300元以内组长直批，超300元升总监，下周一执行。",
                                    "quote_msg_id": m_confirm["id"],
                                    "quote": "不存在的拼接引文",
                                    "subject": "退款分级权限",
                                    "supporting_quotes": [],
                                },
                                "state_request": None,
                            }
                        ]
                    }
                self.assertIn("previous_validation_error", data)
                return {
                    "topics": [
                        {
                            "topic_id": "t1",
                            "subject": "退款分级权限",
                            "status": "converged",
                            "latest_proposal": "300元以内组长直批，超300升总监",
                            "open_blockers": None,
                            "evidence_msg_ids": [m_confirm["id"]],
                            "emit_claim": {
                                "statement": "客服退款300元以内组长直批，超300元升总监，下周一执行。",
                                "quote_msg_id": m_confirm["id"],
                                "quote": m_confirm["text"],
                                "subject": "退款分级权限",
                                "supporting_quotes": [],
                            },
                            "state_request": None,
                        }
                    ]
                }

            report = dialogue_experiment.run(out, FakeModel(prod_handler))
            self.assertEqual(report["state"], "completed")
            self.assertEqual(w2_attempts[0], 2)
            self.assertEqual(report["metrics"]["prod_chat_topics"]["cross_window_pass"], 1)
            self.assertEqual(report["metrics"]["prod_chat_topics"]["dialogue_strict_pass"], 1)


if __name__ == "__main__":
    unittest.main()
