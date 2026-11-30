import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from evaluation.m5_mixed.contract import freeze_bundle, load_dataset, validate_bundle


def write_split(root, split):
    folder = root / split
    (folder / "containers").mkdir(parents=True)
    raw = f"记录 {split}".encode()
    (folder / "containers/raw.txt").write_bytes(raw)
    first = "2026-11-30T09:00:00+08:00"
    later = "2026-11-30T10:00:00+08:00"
    record_id = f"record-{split}"
    chain = f"chain-{split}"
    container = f"container-{split}"
    checkpoint = f"checkpoint-{split}"
    identity = {"schema_version": "4.0", "dataset_id": "corp-ops-v4-mixed", "split": split}
    runtime = {
        **identity,
        "projects": [{"id": "p1", "name": "项目", "aliases": []}],
        "actors": [{"id": "a1", "name": "成员", "memberships": {"p1": "member"}}],
        "containers": [{
            "id": container, "chain_id": chain, "kind": "meeting", "title": "容器",
            "path": "containers/raw.txt", "project_ids": ["p1"], "reader_ids": ["a1"],
            "available_at": first, "records": [{"id": record_id, "byte_start": 0, "byte_end": len(raw), "at": first}],
        }],
        "events": [{
            "id": f"event-{split}", "chain_id": chain, "kind": "container_ingested", "at": first,
            "container_id": container, "payload": {},
        }],
        "checkpoints": [{
            "id": checkpoint, "chain_id": chain, "kind": "qa", "category": "retrieval",
            "at": later, "actor_id": "a1", "question": "这条记录说了什么？",
        }],
    }
    gold = {
        **identity,
        "records": [{"record_id": record_id, "project_ids": ["p1"], "classification": "fact"}],
        "checkpoints": [{
            "id": checkpoint, "allowed_projects": ["p1"], "required_statuses": ["answered"],
            "required_any_of": [[record_id]], "forbidden_record_ids": [], "answer_facts": ["有记录"],
            "forbidden_facts": [], "expected_actions": [], "expected_state": {},
        }],
    }
    for name, value in (("runtime", runtime), ("gold", gold)):
        (folder / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    return runtime, gold


class MixedContractTests(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.runtime, self.gold = write_split(self.root, "dev")
        write_split(self.root, "holdout")

    def test_freeze_is_write_once_and_dev_does_not_open_holdout(self):
        manifest = freeze_bundle(self.root, {"runner": "offline-test"})
        self.assertEqual(len(manifest["files"]), 6)
        with self.assertRaises(FileExistsError):
            freeze_bundle(self.root, {})
        (self.root / "holdout/gold.json").unlink()
        self.assertEqual(load_dataset(self.root, "dev"), (self.runtime, self.gold, manifest))
        with self.assertRaisesRegex(ValueError, "file set"):
            load_dataset(self.root, "holdout")

    def test_detects_modified_source_and_gold(self):
        freeze_bundle(self.root, {})
        for filename in ("dev/containers/raw.txt", "dev/gold.json"):
            with self.subTest(filename=filename):
                path = self.root / filename
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    load_dataset(self.root, "dev")
                path.write_bytes(original)

    def test_detects_modified_shared_audit_without_reading_holdout(self):
        audit = self.root / "generation.json"
        audit.write_text("{}")
        freeze_bundle(self.root, {})
        audit.write_text('{"different": true}')
        with self.assertRaisesRegex(ValueError, "checksum mismatch: generation.json"):
            load_dataset(self.root, "dev")

    def test_rejects_overlapping_chain_and_identical_raw_between_splits(self):
        holdout_path = self.root / "holdout/runtime.json"
        holdout = json.loads(holdout_path.read_text())
        for name in ("containers", "events", "checkpoints"):
            holdout[name][0]["chain_id"] = "chain-dev"
        holdout_path.write_text(json.dumps(holdout))
        with self.assertRaisesRegex(ValueError, "chain or artifact"):
            freeze_bundle(self.root, {})

        (self.root / "holdout/containers/raw.txt").unlink()
        write_split_again = json.loads(holdout_path.read_text())
        for name in ("containers", "events", "checkpoints"):
            write_split_again[name][0]["chain_id"] = "chain-holdout"
        same_raw = (self.root / "dev/containers/raw.txt").read_bytes()
        write_split_again["containers"][0]["records"][0]["byte_end"] = len(same_raw)
        holdout_path.write_text(json.dumps(write_split_again))
        (self.root / "holdout/containers/raw.txt").write_bytes(same_raw)
        with self.assertRaisesRegex(ValueError, "identical raw container"):
            freeze_bundle(self.root, {})

    def test_rejects_non_character_anchor_and_future_gold(self):
        record = self.runtime["containers"][0]["records"][0]
        record["byte_start"] = 1
        with self.assertRaises(UnicodeDecodeError):
            validate_bundle(self.runtime, self.gold, self.root / "dev")
        record["byte_start"] = 0
        record["at"] = "2026-12-01T00:00:00+08:00"
        with self.assertRaisesRegex(ValueError, "evidence unavailable"):
            validate_bundle(self.runtime, self.gold, self.root / "dev")

    def test_runtime_schema_rejects_gold_and_path_traversal(self):
        checkpoint = self.runtime["checkpoints"][0]
        checkpoint["expected_state"] = {}
        with self.assertRaisesRegex(ValueError, "Extra inputs"):
            validate_bundle(self.runtime, self.gold, self.root / "dev")
        del checkpoint["expected_state"]
        self.runtime["containers"][0]["path"] = "containers/../../holdout/containers/raw.txt"
        with self.assertRaisesRegex(ValueError, "dataset file path"):
            validate_bundle(self.runtime, self.gold, self.root / "dev")

    def test_gold_cannot_be_embedded_in_a_runtime_event(self):
        self.runtime["events"][0]["payload"] = {"operation": [{"expected_state": {"id": "next"}}]}
        with self.assertRaisesRegex(ValueError, "scorer fields"):
            validate_bundle(self.runtime, self.gold, self.root / "dev")
