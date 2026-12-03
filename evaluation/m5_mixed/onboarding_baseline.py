"""Check the existing HTTP and indexing boundary against a frozen onboarding scenario."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.qa.providers import LocalBGE, configured_model

from .contract import load_dataset


DEFAULT_DATASET = Path(".local/synthesis/corp-ops-v4-mixed-v2")
FIXTURE_RECORDS = {
    "shared": "mixed-05-meeting-1-r008",
    "project": "mixed-05-meeting-1-r006",
    "adjacent": "mixed-05-meeting-1-r007",
    "update": "mixed-05-meeting-2-r004",
}


class OfflineEmbeddings:
    """Deterministic vectors for the transport and authorization smoke."""

    name = "onboarding-offline"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class OfflineModel:
    def complete(self, task, _data):
        raise BaselineFailure(f"offline baseline unexpectedly reached model task {task}")


class BaselineFailure(RuntimeError):
    pass


def _old_records(dataset):
    runtime, _, manifest = load_dataset(dataset, "dev")
    wanted = set(FIXTURE_RECORDS.values())
    texts = {}
    for container in runtime["containers"]:
        rows = [record for record in container["records"] if record["id"] in wanted]
        if not rows:
            continue
        raw = (dataset / "dev" / container["path"]).read_bytes()
        for row in rows:
            texts[row["id"]] = raw[row["byte_start"]:row["byte_end"]].decode()
    if texts.keys() != wanted:
        raise BaselineFailure("required records missing from frozen Dev")
    projects = {project["id"]: project["name"] for project in runtime["projects"]}
    return ({kind: texts[record_id] for kind, record_id in FIXTURE_RECORDS.items()},
            projects, manifest["bundle_sha256"])


def run(dataset, client, app, *, live=False):
    texts, old_projects, seed_digest = _old_records(dataset)
    store = app.state.store
    password = token_urlsafe(24)
    admin = store.bootstrap_admin("onboarding-owner@example.com", password)
    member = store.create_user("onboarding-new@example.com", password)
    results = {}
    answers = {}

    def check(name, passed):
        results[name] = bool(passed)

    def request(method, path, headers=None, expected=200, **kwargs):
        response = client.request(method, f"/api/v1{path}", headers=headers, **kwargs)
        if response.status_code != expected:
            raise BaselineFailure(f"{method} {path}: expected HTTP {expected}, got {response.status_code}")
        return response

    def login(actor):
        session = request("POST", "/auth/login", json={"email": actor["email"], "password": password})
        return {"Authorization": f'Bearer {session.json()["access_token"]}'}

    owner, employee = login(admin), login(member)

    def project(key):
        return request("POST", "/projects", owner, 201, json={"name": old_projects[key]}).json()["id"]

    target, adjacent = project("campaign-618"), project("campaign-flagship")

    def import_record(label, project_id):
        path = f"/projects/{project_id}/sources"
        source = request("POST", path, owner, 202,
                         json={"filename": f'{FIXTURE_RECORDS[label]}.md', "content": texts[label]}).json()
        while store.process_next():
            pass
        while app.state.qa.retriever.index_next():
            pass
        check(f"{label}_source_ready", request("GET", f'/sources/{source["id"]}', owner).json()["status"] == "ready")
        return source["id"]

    def visible_project_ids():
        return {item["id"] for item in request("GET", "/projects", employee).json()}

    def visible_sources(project_id):
        return {item["id"] for item in request("GET", f"/projects/{project_id}/sources", employee).json()}

    shared_source = import_record("shared", "shared")
    initial_source = import_record("project", target)
    adjacent_source = import_record("adjacent", adjacent)

    check("employee_login_identity", request("GET", "/auth/me", employee).json()["id"] == member["id"])
    check("unaffiliated_employee_has_no_projects", not visible_project_ids())
    # The current backend has no Team API. Seed the same legacy shared membership
    # used by the mixed replay and existing Feishu Worker. Never write a shared fixture.
    with store.database.connect(write=True) as connection:
        connection.execute("INSERT INTO memberships VALUES (?, 'shared', 'member')", (member["id"],))
        store.database.bump_revision(connection)
    check("team_member_sees_only_shared_scope", visible_project_ids() == {"shared"})
    check("shared_visible_in_space_api", visible_sources("shared") == {shared_source})
    request("GET", f"/sources/{initial_source}/raw", employee, 404)
    check("project_raw_denied_before_membership", True)

    request("PUT", f'/projects/{target}/members/{member["id"]}', owner, json={"role": "member"})
    check("project_grant_only_adds_target_scope", visible_project_ids() == {"shared", target})
    check("project_source_visible_in_space_api", visible_sources(target) == {initial_source})
    check("project_original_visible", request("GET", f"/sources/{initial_source}/raw", employee).text == texts["project"])
    request("GET", f"/sources/{adjacent_source}/raw", employee, 404)
    check("adjacent_project_raw_denied_after_grant", True)

    def ask(phase):
        question = f'{old_projects["campaign-618"]}的预算执行率考核权重讨论到哪一步了？'
        result = request("POST", "/qa/ask", employee, json={
            "question": question, "evidence_mode": "records", "include_steps": True, "include_timeline": True,
        }).json()
        ids = {item["source_id"] for item in result["citations"]}
        answers[phase] = {key: result[key] for key in ("run_id", "status", "answer", "citations", "processing_steps")}
        check(f"{phase}_answer_uses_expected_evidence", (initial_source if phase == "before" else update_source) in ids)
        check(f"{phase}_answer_does_not_cite_adjacent_project", adjacent_source not in ids)

    if live:
        ask("before")
    update_source = import_record("update", target)
    check("update_visible_in_space_api", visible_sources(target) == {initial_source, update_source})
    with store.database.connect() as connection:
        indexed = {row["source_id"] for row in connection.execute(
            "SELECT DISTINCT source_id FROM qa_chunks WHERE source_id IN (?, ?)", (initial_source, update_source),
        )}
    check("both_record_snapshots_indexed", indexed == {initial_source, update_source})
    if live:
        ask("after")

    return {"fixture": "v4-mixed-v2/dev/mixed-05", "input_manifest_sha256": seed_digest,
            "profile": "live_qa" if live else "offline_api", "checks": results, "qa_answers": answers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--live-qa", action="store_true", help="also ask the configured provider before and after the update")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report and args.report.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("save the report outside the frozen dataset")
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="team-pulse-onboarding-")))
        model = configured_model() if args.live_qa else None
        if args.live_qa and model is None:
            parser.error("--live-qa requires a configured QA provider")
        if model:
            stack.callback(model.close)
        embeddings = LocalBGE(root / "models") if args.live_qa else OfflineEmbeddings()
        app = create_app(root, qa_model=model if args.live_qa else OfflineModel(), embedder=embeddings)
        client = stack.enter_context(TestClient(app))
        report = run(args.dataset, client, app, live=args.live_qa)

    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered, end="")
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
