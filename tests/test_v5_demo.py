from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout

from evaluation.m5_mixed.replay import _render_raw
from harness.synthesis.v5_demo.catalog import HISTORY, LIVE, PROJECTS, SHARED
from harness.synthesis.v4_mixed.checkpoints import Checkpoints
from harness.synthesis.v5_demo.pipeline import (
    _canonical, generate, generate_project, plan, reuse_existing, slots_for, validate_batch,
)
from harness.synthesis.v5_demo.seeds import load_seeds


QUOTE = "须先整理投放资源与渠道分工后再对照原有协作流程。"


class FixtureModel:
    endpoint = "http://fixture.invalid"

    def __init__(self, name):
        self.name = name

    def complete_json(self, task, instructions, payload, *, max_tokens):
        if task == "review":
            return {"rejected": []}, {}
        key = next(iter(payload["seeds"]))
        items = []
        for row in payload["slots"]:
            suffix = "".join(chr(0x5000 + ord(value)) for value in row["id"])
            body = QUOTE * (5 if row["kind"] == "document" else 1) + suffix
            items.append({"id": row["id"], "title": "执行说明" if row["kind"] == "document" else "",
                          "text": body, "seed_id": key, "quote": QUOTE})
        return {"items": items}, {"total_tokens": 1}


def fixture_seeds(root):
    v3 = root / "v3" / "dev"
    v4 = root / "v4"
    v3.mkdir(parents=True)
    (v4 / "dev").mkdir(parents=True)
    source_numbers = {}
    for project in (*PROJECTS, SHARED):
        for source, ordinals in project.sources:
            source_numbers[source] = max(max(ordinals), source_numbers.get(source, 0))
    sources = []
    for source, n_records in source_numbers.items():
        ids = [f"{source}-r{i}" for i in range(1, n_records + 1)]
        path = f"{source}.md"
        (v3 / path).write_text("\n\n".join(f"<!-- {key} -->\n{QUOTE}" for key in ids), encoding="utf-8")
        sources.append({"id": source, "origin": "derived", "record_ids": ids, "path": path, "seed_locator": source})
    (v3 / "suite.json").write_text(json.dumps({"split_role": "dev", "stage": "frozen",
                                              "dataset_id": "zh-corp-ops-v3-zh-enterprise-v3-max",
                                              "sources": sources}))
    gold, records = [], []
    raw = bytearray()
    for key, (project, classification) in {**HISTORY, LIVE: ("campaign-618", "owner_decision")}.items():
        start = len(raw)
        raw.extend(("飞书拍板专用记录" if key == LIVE else "讨论记录").encode())
        records.append({"id": key, "byte_start": start, "byte_end": len(raw)})
        gold.append({"record_id": key, "project_ids": [project], "classification": classification})
    (v4 / "dev" / "mixed.txt").write_bytes(raw)
    meta = {"split": "dev", "dataset_id": "corp-ops-v4-mixed"}
    (v4 / "dev" / "runtime.json").write_text(json.dumps({**meta, "containers": [{"id": "mixed", "path": "mixed.txt",
                                                                              "kind": "meeting",
                                                                              "records": records}]}))
    (v4 / "dev" / "gold.json").write_text(json.dumps({**meta, "records": gold}))
    return v3, v4


class DemoSynthesisTests(unittest.TestCase):
    def test_reuse_uses_source_only_without_provider(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paths = fixture_seeds(root)
            passages, digests = load_seeds(*paths, reuse=True)
            output = root / "output"
            output.mkdir()
            inventory = reuse_existing(output, root / "calls", passages, digests)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(inventory["projects"], len(PROJECTS))
            self.assertEqual(manifest["invocation"]["calls"], 0)
            self.assertTrue((output / "live/feishu-update.json").is_file())
            self.assertFalse(any("飞书拍板专用记录" in path.read_text() for path in (output / "containers").glob("*.txt")))

    def test_full_inventory_provenance_and_live_isolation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            v3, v4 = fixture_seeds(root)
            passages, digests = load_seeds(v3, v4)
            output, repeated = root / "output", root / "repeated"
            output.mkdir()
            repeated.mkdir()
            writer, judge = FixtureModel("writer"), FixtureModel("judge")
            with redirect_stdout(io.StringIO()):
                generate(output, root / "calls", passages, digests, writer, judge)
                generate(repeated, root / "calls", passages, digests, writer, judge, max_calls=1)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["inventory"], plan(False))
            self.assertEqual(plan(False)["projects"], 20)
            self.assertEqual(plan(False)["chat_messages"], 1280)
            self.assertEqual(json.loads((repeated / "manifest.json").read_text())["invocation"]["calls"], 0)
            reused = root / "reused"
            reused.mkdir()
            reuse_existing(reused, root / "calls", passages, digests, writer, judge)
            reused_manifest = json.loads((reused / "manifest.json").read_text())
            self.assertEqual(reused_manifest["invocation"], {
                "calls": 0, "reused_approved_rows": sum(len(slots_for(project)) for project in PROJECTS),
            })
            for name, digest in manifest["sha256"].items():
                self.assertEqual(sha256((output / name).read_bytes()).hexdigest(), digest)
            runtime = json.loads((output / "runtime.json").read_text())
            provenance = json.loads((output / "provenance.json").read_text())
            new_employee = next(row for row in runtime["actors"] if row["id"] == "new-joiner")
            self.assertEqual(new_employee["memberships"], {"shared": "member"})
            for container in runtime["containers"]:
                self.assertEqual("new-joiner" in container["reader_ids"], container["project_ids"] == ["shared"])
                latest = datetime.fromisoformat(container["records"][-1]["at"])
                raw, anchors = _render_raw(container, output, latest)
                self.assertNotIn("飞书拍板专用记录", raw)
                self.assertEqual(len(anchors), len(container["records"]))
                for key, lo, hi in anchors:
                    self.assertTrue(raw[lo:hi].strip())
                    for citation in provenance["records"][key]:
                        self.assertNotEqual(citation["seed_id"], LIVE)
                        self.assertIn(citation["seed_id"], passages)
            live = json.loads((output / "live" / "feishu-update.json").read_text())
            self.assertEqual(live["text"], "飞书拍板专用记录")

    def test_rejects_invalid_quotes_new_numbers_and_duplicate_records(self):
        slot = slots_for(PROJECTS[0], pilot=True)[0]
        seeds = {"seed": {"text": QUOTE}}
        row = {"id": slot["id"], "title": "执行说明", "text": QUOTE * 5, "seed_id": "seed", "quote": QUOTE}
        validate_batch({"items": [row]}, [slot], seeds, set())
        with self.assertRaisesRegex(ValueError, "invalid exact source quote"):
            validate_batch({"items": [{**row, "quote": QUOTE + "拟造"}]}, [slot], seeds, set())
        with self.assertRaisesRegex(ValueError, "ungrounded numerical expression"):
            validate_batch({"items": [{**row, "text": row["text"] + "新增 99%"}]}, [slot], seeds, set())
        with self.assertRaisesRegex(ValueError, "empty or repeated content"):
            validate_batch({"items": [row]}, [slot], seeds, {_canonical(row["text"])})

    def test_short_exact_quote_is_extended_and_meeting_title_is_ignored(self):
        slot = slots_for(PROJECTS[0], pilot=True)[1]
        passage = "活动物料按以下要求落实，设计：3张主视觉海报，交付后归档至团队资料。"
        row = {"id": slot["id"], "title": "模型误填标题999", "text": QUOTE * 2,
               "seed_id": "seed", "quote": "设计：3张主视觉海报"}
        with self.assertRaisesRegex(ValueError, "invalid exact source quote"):
            validate_batch({"items": [row]}, [slot], {"seed": {"text": QUOTE}}, set())
        result = validate_batch({"items": [row]}, [slot], {"seed": {"text": passage}}, set()).items[0]
        self.assertEqual(result.title, "")
        self.assertIn(row["quote"], result.quote)
        self.assertIn(result.quote, passage)
        self.assertGreaterEqual(len(result.quote), 12)
        with self.assertRaisesRegex(ValueError, "invalid exact source quote"):
            validate_batch({"items": [row]}, [slot], {"seed": {"text": passage * 2}}, set())

    def test_exhausted_validation_defers_batch_and_preserves_other_project(self):
        class OneBadProject(FixtureModel):
            fail = True

            def complete_json(self, task, instructions, payload, *, max_tokens):
                raw, usage = super().complete_json(task, instructions, payload, max_tokens=max_tokens)
                if self.fail and task == "author" and payload["slots"][0]["id"].startswith("campaign-618-"):
                    raw["items"][0]["quote"] = "编造的引文"
                return raw, usage

        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            passages, digests = load_seeds(*fixture_seeds(root))
            output = root / "output"
            output.mkdir()
            writer, reviewer = OneBadProject("writer"), FixtureModel("judge")
            with self.assertRaisesRegex(ValueError, "records still pending"):
                generate(output, root / "calls", passages, digests, writer, reviewer, pilot=True)
            self.assertFalse((output / "manifest.json").exists())
            report = json.loads((root / "progress.json").read_text())
            self.assertEqual(report["approved_records"], 11)
            self.assertEqual(set(report["gaps"]), {"campaign-618"})
            writer.fail = False
            generate(output, root / "calls", passages, digests, writer, reviewer, pilot=True, max_calls=4)
            self.assertTrue((output / "manifest.json").exists())

    def test_resume_repairs_only_the_rejected_record_in_a_batch(self):
        class OneRejection(FixtureModel):
            def complete_json(self, task, instructions, payload, *, max_tokens):
                if task == "review" and not payload["slots"][0]["id"].startswith("campaign-flagship-") and len(payload["slots"]) > 1:
                    return {"rejected": [{"id": payload["slots"][-1]["id"], "reason": "needs one revision"}]}, {}
                return super().complete_json(task, instructions, payload, max_tokens=max_tokens)

        class CaptureRepair(FixtureModel):
            repaired = []

            def complete_json(self, task, instructions, payload, *, max_tokens):
                if "recent_accepted" in payload:
                    self.repaired.append([slot["id"] for slot in payload["slots"]])
                return super().complete_json(task, instructions, payload, max_tokens=max_tokens)

        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            passages, digests = load_seeds(*fixture_seeds(root))
            output = root / "output"
            output.mkdir()
            reviewer = OneRejection("judge")
            writer = CaptureRepair("writer")
            with self.assertRaisesRegex(ValueError, "records still pending"):
                generate(output, root / "calls", passages, digests, writer, reviewer, pilot=True)
            generate(output, root / "calls", passages, digests, writer, reviewer, pilot=True, max_calls=2)
            self.assertEqual(writer.repaired, [[slots_for(PROJECTS[0], pilot=True)[-1]["id"]]])
            self.assertTrue((output / "manifest.json").exists())

    def test_review_rejection_can_resume_from_last_draft(self):
        class ReviewFixture(FixtureModel):
            accepts = False

            def complete_json(self, task, instructions, payload, *, max_tokens):
                if not self.accepts:
                    return {"rejected": [{"id": payload["slots"][0]["id"], "reason": "needs revision"}]}, {}
                return super().complete_json(task, instructions, payload, max_tokens=max_tokens)

        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            passages, _ = load_seeds(*fixture_seeds(root))
            writer, reviewer = FixtureModel("writer"), ReviewFixture("judge")
            checkpoints = Checkpoints(root / "calls", 10)
            with self.assertRaisesRegex(ValueError, "rerun to retry"):
                generate_project(PROJECTS[0], passages, checkpoints, writer, reviewer, True)
            self.assertEqual(checkpoints.calls, 6)
            reviewer.accepts = True
            checkpoints = Checkpoints(root / "calls", 2)
            rows = generate_project(PROJECTS[0], passages, checkpoints, writer, reviewer, True)
            self.assertEqual(len(rows), 11)
            self.assertEqual((checkpoints.hits, checkpoints.calls), (4, 2))

    def test_rejects_seed_file_symlink_outside_dev(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            v3, v4 = fixture_seeds(root)
            outside = root / "holdout"
            outside.mkdir()
            path = v4 / "dev" / "gold.json"
            path.unlink()
            path.symlink_to(outside / "gold.json")
            with self.assertRaisesRegex(ValueError, "escapes the Dev workspace"):
                load_seeds(v3, v4)
