import unittest

from harness.evaluation import evaluate


class EvaluationTests(unittest.TestCase):
    def make_case(self, authorized_projects=("launch", "training")):
        return {
            "id": "launch-date",
            "request": {
                "question": "大促什么时候上线？",
                "actor_id": "ops",
                "as_of": "2026-11-27",
                "knowledge_snapshot": "before",
                "authorized_projects": list(authorized_projects),
            },
            "expected": {
                "status": "answered",
                "answer": "周五",
                "projects": ["launch"],
                "evidence": ["launch-plan"],
            },
        }

    def make_suite(self, case):
        return {
            "dataset_id": "smoke",
            "split": "smoke",
            "evidence": {
                "launch-plan": {"project": "launch", "text": "大促周五上线。"},
                "training-plan": {"project": "training", "text": "培训周一开始。"},
            },
            "cases": [case],
        }

    def make_reply(self, document="launch-plan", project="launch"):
        return {
            "status": "answered",
            "answer": "周五",
            "projects": [project],
            "retrieved": [document],
            "context": [document],
            "citations": [document],
        }

    def test_pass_saves_request_and_execution_trace(self):
        suite = self.make_suite(self.make_case())
        reply = self.make_reply()
        report = evaluate(suite, {"launch-date": reply})
        row = report["results"][0]
        self.assertEqual(report["passed"], 1)
        self.assertTrue(report["run_id"])
        self.assertEqual(row["request"]["knowledge_snapshot"], "before")
        self.assertEqual(row["observed"], reply)
        self.assertIn("elapsed_ms", row)

    def test_wrong_project_is_detected_even_when_both_projects_are_authorized(self):
        suite = self.make_suite(self.make_case())
        reply = self.make_reply("training-plan", "training")
        row = evaluate(suite, {"launch-date": reply})["results"][0]
        self.assertIn("project_scope", row["failed_checks"])
        self.assertNotIn("permission", row["failed_checks"])
        self.assertEqual(row["permission_violations"], [])

    def test_unreferenced_unauthorized_context_is_still_a_leak(self):
        suite = self.make_suite(self.make_case(("launch",)))
        reply = self.make_reply()
        reply["context"].append("training-plan")
        row = evaluate(suite, {"launch-date": reply})["results"][0]
        self.assertIn("permission", row["failed_checks"])
        self.assertEqual(row["permission_violations"], ["training-plan"])
        self.assertNotIn("answer", row["failed_checks"])

    def test_citation_must_have_been_visible_in_context(self):
        suite = self.make_suite(self.make_case())
        reply = self.make_reply()
        reply["context"] = []
        row = evaluate(suite, {"launch-date": reply})["results"][0]
        self.assertIn("citation_context", row["failed_checks"])

    def test_missing_mock_reply_is_a_runner_error(self):
        with self.assertRaisesRegex(ValueError, "launch-date"):
            evaluate(self.make_suite(self.make_case()), {})


if __name__ == "__main__":
    unittest.main()
