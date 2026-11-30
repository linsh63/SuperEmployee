"""Deterministic checks for write-side record alignment and leakage probes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evaluation.m5_mixed.contract import Container, GoldRecord
from evaluation.m5_mixed.write_acceptance import _sample, load_inputs
from evaluation.m5_mixed.write_scoring import retrieval_probes, score_container, summarize
from harness.ingestion.classifier import structured_records


AT = "2026-12-01T10:00:00+08:00"


class MixedWriteAcceptanceTests(unittest.TestCase):
    def sample(self, kind):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "dev"
        (root / "containers").mkdir(parents=True)
        first, second, third = "甲类🙂有4项。", "拟按甲类处理。", "乙类有7项。"
        raw = "\n\n".join((first, second, third))
        relative = "containers/sample.txt"
        (root / relative).write_bytes(raw.encode())
        offsets = [0, len((first + "\n\n").encode()), len((first + "\n\n" + second + "\n\n").encode())]
        spec = Container(id="sample", chain_id="chain", title="mixed", kind=kind, path=relative,
                         project_ids=["a", "b"], reader_ids=["owner"], available_at=AT, records=[
                             {"id": key, "byte_start": offset, "byte_end": offset + len(body.encode()), "at": AT}
                             for key, offset, body in zip(("first", "second", "third"), offsets,
                                                          (first, second, third), strict=True)
                         ])
        gold = {key: GoldRecord(record_id=key, project_ids=[project], classification=label)
                for key, project, label in (("first", "a", "fact"), ("second", "a", "proposal"),
                                            ("third", "b", "fact"))}
        return root, spec, gold

    def test_runtime_loader_does_not_open_gold_or_holdout(self):
        root, spec, _ = self.sample("document")
        (root / "runtime.json").write_text(json.dumps({
            "schema_version": "4.0", "dataset_id": "corp-ops-v4-mixed", "split": "dev",
            "projects": [{"id": "a", "name": "甲类", "aliases": []}],
            "actors": [{"id": "owner", "name": "Owner", "memberships": {"a": "owner"}}],
            "containers": [spec.model_dump()],
            "events": [{"id": "event", "chain_id": "chain", "kind": "update", "at": AT, "payload": {}}],
            "checkpoints": [{"id": "cp", "chain_id": "chain", "kind": "write", "category": "attribution", "at": AT}],
        }))
        with patch("evaluation.m5_mixed.write_acceptance.SAMPLE_IDS", ("sample",)):
            _, (sample,), _ = load_inputs(root)
        self.assertEqual(sample.content, sample.raw)
        with self.assertRaisesRegex(ValueError, "Dev split"):
            load_inputs(root.with_name("holdout"))

    def test_unicode_origin_scores_proposal_and_wrong_project_separately(self):
        root, spec, gold = self.sample("meeting")
        sample = _sample(root, spec)
        self.assertEqual(sample.raw[slice(*sample.ranges["first"])], "甲类🙂有4项。")
        parsed = structured_records(sample.content, "meeting")
        good, proposal, wrong = [{"id": str(i), "kind": "fact", "source_id": str(i),
                                  "origin": vars(origin), "project_ids": ["a"]}
                                 for i, (_, origin, _) in enumerate(parsed)]
        scored = score_container(sample, [good, proposal, wrong], gold, {"a": "a"})
        metrics = summarize([scored])
        self.assertEqual(metrics["fact_attribution_accuracy"]["rate"], 0.5)
        self.assertEqual(metrics["fact_record_recall"]["rate"], 0.5)
        self.assertEqual(metrics["cross_project_misprojection"]["count"], 1)
        self.assertEqual(metrics["non_fact"]["proposal"]["projected"], 1)
        gold["third"] = GoldRecord(record_id="third", project_ids=["shared"], classification="fact")
        separated = summarize([score_container(sample, [good, proposal, wrong], gold, {"a": "a"})])
        self.assertEqual(separated["fact_record_recall"]["rate"], 1.0)
        self.assertEqual(separated["shared_facts"], {"records": 1, "projected_to_other_scope": 1})
        proposal["origin"]["record_id"] = "first"
        with self.assertRaisesRegex(ValueError, "structured origin differs"):
            score_container(sample, [proposal], gold, {"a": "a"})

    def test_negative_probe_catches_semantic_misprojection_inside_allowed_scope(self):
        root, spec, gold = self.sample("document")
        sample = _sample(root, spec)
        start, end = sample.ranges["first"]
        scored = score_container(sample, [{
            "id": "bad", "kind": "fact", "source_id": "bad", "project_ids": ["b"],
            "origin": {"char_start": start, "char_end": end, "record_id": None},
        }], gold, {"b": "b"})
        retriever = Mock()

        def search(actor, projects, query, limit):
            hits = ["bad:1"] if projects == ["db-b"] else []
            return ([{"source_id": "bad"}] if hits else []), {
                "lexical_ids": hits, "vector_ids": hits, "evidence_ids": hits, "degraded": False, "reranked": False,
            }

        retriever.search.side_effect = search
        first, _ = retrieval_probes(sample, scored, retriever, {}, {"a": "db-a", "b": "db-b"}, scored["projections"])
        positive, negative = first["probes"]
        self.assertFalse(positive["hit"])
        self.assertEqual(negative["scope_errors"]["vector_ids"], [])
        self.assertEqual(negative["other_project_record_stages"]["vector_ids"], ["bad"])
        self.assertEqual(negative["wrong_project_content_stages"]["evidence_ids"], ["bad"])
