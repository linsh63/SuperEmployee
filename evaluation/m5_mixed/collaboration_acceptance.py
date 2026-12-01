"""Seed a local workbench or verify its two-project collaboration flow."""

import argparse
from getpass import getpass
import json
from pathlib import Path
import re
from secrets import token_urlsafe
from tempfile import mkdtemp

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.backend.__main__ import BackgroundWorker
from harness.ingestion.classifier import PROMPT_VERSION as ATTRIBUTION_PROMPT_VERSION
from harness.qa.providers import PROMPT_VERSION as QA_PROMPT_VERSION, EmbeddingUnavailable, LocalBGE, configured_model


OWNER = "owner@pulse.example"
MEMBER = "member@pulse.example"
PEER = "peer@pulse.example"
PROJECTS = ("滨海项目", "港口项目")
RULE = "case-review-window"
PROPOSALS = (
    "滨海项目提议将工单复核期限从两天改为三天，目前还没有定，请负责人会后确认。",
    "港口项目提议将工单复核期限从五天改为六天，目前还没有定，请负责人会后确认。",
)
DECISION = "滨海项目的工单复核期限我拍板定为三天，正式规则的更新另走发布流程。"
BEFORE, AFTER, ADJACENT = "两天", "三天", "五天"


class AcceptanceFailure(RuntimeError):
    pass


class CollaborationRun:
    def __init__(self, app, client):
        self.client = client
        self.store = app.state.store
        self.worker = BackgroundWorker(self.store, app.state.qa)
        self.headers = {}
        self.checks = {}

    def request(self, method, path, body=None, *, actor=OWNER, status=200):
        response = self.client.request(method, "/api/v1" + path, json=body, headers=self.headers.get(actor))
        if response.status_code != status:
            error = response.json()
            raise AcceptanceFailure(f"{method} {path} returned {response.status_code}: {error.get('code', '-')}")
        return response.json() if response.content else None

    def check(self, name, passed, **details):
        self.checks[name] = {"passed": bool(passed), **details}
        print(f"{'PASS' if passed else 'FAIL'} {name}", flush=True)

    def drain(self):
        for _ in range(80):
            if not self.worker.process_next():
                return
        raise AcceptanceFailure("background work still queued after 80 turns")

    def seed(self, password):
        owner = self.store.bootstrap_admin(OWNER, password)
        member = self.store.create_user(MEMBER, password)
        peer = self.store.create_user(PEER, password)
        for email in (OWNER, MEMBER, PEER):
            login = self.request("POST", "/auth/login", {"email": email, "password": password}, actor=email)
            self.headers[email] = {"Authorization": "Bearer " + login["access_token"]}
        a, b = [self.request("POST", "/projects", {"name": name}, status=201)["id"] for name in PROJECTS]
        self.request("PUT", f"/projects/{a}/members/{member['id']}", {"role": "member"})
        self.request("PUT", f"/projects/{b}/members/{peer['id']}", {"role": "member"})
        room = self.request("POST", "/containers", {
            "filename": "双项目周会群.txt", "kind": "chat", "content": "本群用于跨项目周会同步。",
            "project_ids": [a, b], "reader_ids": [member["id"], peer["id"]],
        }, status=202)["id"]
        self.request("PUT", f"/containers/{room}/audience", {
            "member_ids": [owner["id"], member["id"], peer["id"]], "complete": True,
        })
        # Seed the effective policies before evaluating the collaboration event.
        versions = []
        for project, name, duration in ((a, PROJECTS[0], BEFORE), (b, PROJECTS[1], ADJACENT)):
            source = self.rule_source(project, name, duration)
            # Preparing the UI requires the ordinary import queue only.
            while self.store.process_next():
                pass
            while self.worker.qa.retriever.index_next():
                pass
            version = self.propose(project, source)
            self.request("POST", f"/changes/{version}/publish", {"confirmed": True})
            versions.append((source, version))
        return {"projects": [a, b], "room": room, "members": [member["id"], peer["id"]], "rules": versions}

    def rule_source(self, project, name, duration):
        return self.request("POST", f"/projects/{project}/sources", {
            "filename": "工单复核规则.md", "content": f"# {name} 工单复核规则\n工单复核期限为{duration}。",
            "governed": True,
        }, status=202)["id"]

    def propose(self, project, source, base=None):
        return self.request("POST", "/changes", {
            "project_id": project, "source_id": source, "rule_key": RULE, "base_version_id": base,
            "summary": "工单复核期限",
        }, status=201)["id"]

    def ask(self, question, *, actor=MEMBER):
        return self.request("POST", "/qa/ask", {"question": question}, actor=actor)

    def run(self, seed):
        a, b = seed["projects"]
        member, peer = seed["members"]
        room = seed["room"]
        (base_source, base_version), (adjacent_source, _) = seed["rules"]

        meeting = self.request("POST", "/containers", {
            "filename": "双项目周会纪要.json", "kind": "meeting", "project_ids": [a, b], "reader_ids": [member, peer],
            "content": json.dumps({"minutes": [{"id": "coast-proposal", "text": PROPOSALS[0]},
                                               {"id": "harbor-proposal", "text": PROPOSALS[1]}]}, ensure_ascii=False),
        }, status=202)["id"]
        self.drain()
        initial = [self.request("GET", f"/projects/{project}/matters", actor=actor)
                   for project, actor in ((a, MEMBER), (b, PEER))]
        self.check("meeting_opens_two_project_matters", all(len(rows) == 1 and rows[0]["state"] == "open"
                                                            for rows in initial), meeting_id=meeting,
                   matters=[[row["id"] for row in rows] for rows in initial])
        if not self.checks["meeting_opens_two_project_matters"]["passed"]:
            return
        target, sibling = (rows[0] for rows in initial)
        def reviews(actor):
            return [notice for notice in self.request("GET", "/inbox", actor=actor)
                    if notice["kind"] == "matter_review"]

        expected_reviews = {f"/api/v1/matters/{row['id']}" for row in (target, sibling)}
        initial_reviews = reviews(OWNER)
        # Both member accounts belong to the room, but each only has one project grant.
        posted = self.request("POST", f"/containers/{room}/messages", {
            "event_id": "coast-owner-conclusion", "text": DECISION,
        }, status=202)
        repeat = self.request("POST", f"/containers/{room}/messages", {
            "event_id": "coast-owner-conclusion", "text": DECISION,
        }, status=202)
        self.drain()
        matter = self.request("GET", f"/matters/{target['id']}", actor=MEMBER)
        other = self.request("GET", f"/matters/{sibling['id']}", actor=PEER)
        decision_sources = {entry["source_id"] for entry in matter["entries"]
                            if entry["kind"] == "owner_decision" and entry["origin"]["container_id"] == posted["id"]}
        self.check("owner_message_continues_same_matter",
                   matter["state"] == "decided" and len(decision_sources) == 1 and posted["id"] == repeat["id"]
                   and other["state"] == "open", matter_id=target["id"], message_id=posted["id"])
        final_reviews = reviews(OWNER)
        self.check("open_matters_remind_owner_once", len(initial_reviews) == len(final_reviews) == 2
                   and {notice["resource_path"] for notice in initial_reviews} == expected_reviews
                   and {notice["id"] for notice in initial_reviews} == {notice["id"] for notice in final_reviews}
                   and not reviews(MEMBER) and not reviews(PEER),
                   delivery_ids=[notice["id"] for notice in final_reviews])
        self.request("GET", f"/matters/{target['id']}", actor=PEER, status=404)
        before = self.ask("滨海项目目前已正式生效的工单复核规则写的是几天？")
        said = self.ask("滨海项目 Owner 在群里拍板的工单复核期限是几天？")
        message = self.request("GET", f"/containers/{posted['id']}")
        # One original remark can be projected as a decision and a separate
        # factual qualifier. The verified decision itself must still be cited.
        same_record_sources = {
            segment["source_id"] for segment in message["segments"]
            if segment["source_id"] and segment["project_ids"] == [a]
            and segment["origin"]["record_id"] == posted["event_id"]
        }
        self.check("decision_is_citable_before_formal_publication",
                   bool(decision_sources) and cited(said, decision_sources | same_record_sources, AFTER,
                                                    required=decision_sources),
                   run_id=said.get("run_id"))
        self.check("old_published_rule_applies_before_release", cited(before, {base_source}, BEFORE),
                   run_id=before.get("run_id"))
        if matter["state"] != "decided":
            return

        source = self.rule_source(a, PROJECTS[0], AFTER)
        self.drain()
        version = self.propose(a, source, base_version)
        publish = {
            "confirmed": True,
            "followup": {
                "matter_id": target["id"], "regression_question": "滨海项目的工单复核期限是几天？",
                "groups": [{"name": "运营", "assignee_ids": [member]}],
            },
        }
        self.request("POST", f"/changes/{version}/publish", publish, actor=MEMBER, status=403)
        self.request("POST", f"/changes/{version}/publish", publish)
        queued = self.request("GET", f"/changes/{version}/regressions")
        self.check("release_queues_regression", queued["status"] == "queued", version_id=version)
        self.drain()
        regression = self.request("GET", f"/changes/{version}/regressions")
        self.check("release_regression_passes", bool((regression["result"] or {}).get("passed")),
                   status=regression["status"], version_id=version)
        after = self.ask("滨海项目目前已正式生效的工单复核规则写的是几天？")
        unchanged = self.ask("港口项目目前已正式生效的工单复核规则写的是几天？", actor=PEER)
        self.check("new_rule_cited_and_adjacent_project_untouched", cited(after, {source}, AFTER) and
                   cited(unchanged, {adjacent_source}, ADJACENT), target_run=after.get("run_id"), adjacent_run=unchanged.get("run_id"))
        tasks = [row for row in self.request("GET", "/tasks", actor=MEMBER) if row["version_id"] == version]
        unrelated = self.request("GET", "/tasks", actor=PEER)
        confirmed = None
        if len(tasks) == 1:
            confirmed = self.request("POST", f"/tasks/{tasks[0]['id']}/confirm", {"confirmed": True}, actor=MEMBER)
        self.check("only_target_member_can_confirm_task", len(tasks) == 1 and not unrelated and
                   confirmed and confirmed["status"] == "confirmed", task_id=confirmed["id"] if confirmed else None)


def cited(answer, allowed, duration, *, required=()):
    cited_sources = {item["source_id"] for item in answer.get("citations", [])}
    if answer.get("status") != "answered" or not cited_sources or not cited_sources <= allowed:
        return False
    if required and cited_sources.isdisjoint(required):
        return False
    number = {BEFORE: "[2２两二]", AFTER: "[3３三]", ADJACENT: "[5５五]"}[duration]
    text = answer["answer"].replace("*", "").replace("`", "")
    return re.search(rf"(?<![0-9０-９零〇一二两三四五六七八九十百千万]){number}\s*(?:个\s*)?天", text) is not None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true", help="seed a fresh workbench without model API calls")
    options = parser.parse_args(argv)
    local = Path(".local").resolve()
    local.mkdir(exist_ok=True)
    model = None if options.prepare_only else configured_model()
    if not options.prepare_only and model is None:
        parser.error("configure the DeepSeek model (DEEPSEEK_API_KEY and model/endpoint settings)")
    if options.data_dir is not None:
        root = options.data_dir.resolve()
        if not root.is_relative_to(local) or root == local or root.is_relative_to(local / "synthesis"):
            parser.error("use a new dedicated data directory under .local outside .local/synthesis")
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            parser.error("the target data directory must be empty")
        root.mkdir(parents=True, exist_ok=True)
    else:
        root = Path(mkdtemp(prefix="workbench-", dir=local))
    password = getpass("Demo account password: ") if options.prepare_only else token_urlsafe(24)
    if not 8 <= len(password) <= 128:
        parser.error("the password must have 8–128 characters")
    embedding = LocalBGE(root / "models")
    try:
        embedding.embed(["跨项目工单复核"])
    except EmbeddingUnavailable:
        parser.error("set HARNESS_EMBEDDING_CACHE to a prepared local BGE cache")
    app = create_app(root, qa_model=model, embedder=embedding)
    error = None
    with TestClient(app) as client:
        acceptance = CollaborationRun(app, client)
        try:
            seed = acceptance.seed(password)
            if not options.prepare_only:
                acceptance.run(seed)
        except AcceptanceFailure as exc:
            error = str(exc)
    if options.prepare_only and not error:
        print(f"Data directory: {root}\nAccounts: {OWNER}, {MEMBER}, {PEER}")
        return 0
    passed = not error and len(acceptance.checks) == 9 and all(row["passed"] for row in acceptance.checks.values())
    report = {"status": "passed" if passed else "failed", "checks": acceptance.checks, "error": error,
              "model": model.name if model else None, "embedding": embedding.name,
              "qa_prompt_version": QA_PROMPT_VERSION, "attribution_prompt_version": ATTRIBUTION_PROMPT_VERSION}
    (root / "collaboration-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    print(f"Report: {root / 'collaboration-report.json'}")
    if error:
        print(error)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
