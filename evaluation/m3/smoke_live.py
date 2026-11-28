"""Run the M3 acceptance flow with the configured chat model and local BGE."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import mkdtemp
from time import sleep, time

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.qa.providers import LocalBGE, configured_model


QUESTION = "大促项目参与促销需要达到的最低审核分是多少？请用阿拉伯数字给出门槛。"


class AcceptanceFailure(Exception):
    pass


def check(condition, message):
    if not condition:
        raise AcceptanceFailure(message)


def exercise(client, data_dir, report, password):
    def request(method, path, *, status=200, headers=None, body=None):
        response = client.request(method, "/api/v1" + path, headers=headers, json=body)
        check(response.status_code == status,
              f"{method} {path}: expected {status}, got {response.status_code}: {response.text}")
        return response.json()

    def login(email):
        result = request("POST", "/auth/login", body={"email": email, "password": password})
        return {"Authorization": "Bearer " + result["access_token"]}

    def worker():
        subprocess.run(
            [sys.executable, "-B", "-m", "harness.backend", "--data-dir", str(data_dir),
             "worker", "--qa-index", "--once"],
            check=True,
        )

    owner = login("m3-owner@example.com")
    member_id = request("POST", "/auth/register", status=201, body={
        "email": "m3-member@example.com", "password": password,
    })["id"]
    member = login("m3-member@example.com")
    project = request("POST", "/projects", status=201, headers=owner, body={"name": "大促"})["id"]
    report["project_id"] = project
    request("PUT", f"/projects/{project}/members/{member_id}", headers=owner, body={"role": "member"})

    def stage(score):
        result = request("POST", f"/projects/{project}/sources", status=202, headers=owner, body={
            "filename": "促销资格.md",
            "content": f"# 大促项目促销资格\n\n大促项目参与促销的最低审核分数为 {score} 分。\n",
            "governed": True,
        })
        worker()
        job = request("GET", f"/jobs/{result['job_id']}", headers=owner)
        check(job["status"] == "succeeded", f"Import did not succeed: {job}")
        return result["id"]

    def propose(source, *, base=None, feedback=None, headers=owner):
        return request("POST", "/changes", status=201, headers=headers, body={
            "project_id": project, "rule_key": "promotion-score", "source_id": source,
            "base_version_id": base, "feedback_id": feedback,
        })["id"]

    def verify_answer(label, answer, source, version, score, *, trace=None):
        if trace is None:
            trace = request("GET", f"/runs/{answer['run_id']}", headers=member)
        report["answers"][label] = answer
        check(answer["status"] == "answered", f"{label}: {answer['status']} - {answer['answer']}")
        check({item["source_id"] for item in answer["citations"]} == {source}, f"{label}: wrong cited source")
        check({item["knowledge_version_id"] for item in answer["citations"]} == {version},
              f"{label}: wrong cited rule version")
        check({item["source_id"] for item in trace["context_refs"]} == {source}, f"{label}: wrong model context")
        dense = {chunk.split(":", 1)[0] for step in trace["retrieval"] for chunk in step["vector_ids"]}
        lexical = {chunk.split(":", 1)[0] for step in trace["retrieval"] for chunk in step["lexical_ids"]}
        check(dense == {source} and lexical <= {source}, f"{label}: wrong retrieval candidates")
        numbers = set(re.findall(r"\d+", answer["answer"]))
        other = "95" if score == 90 else "90"
        check(str(score) in numbers and other not in numbers, f"{label}: wrong score - {answer['answer']}")
        print(f"PASS {label} · {score} 分 · run_id={answer['run_id']}", flush=True)

    def ask(label, source, version, score, **options):
        answer = request("POST", "/answers", headers=member, body={
            "question": QUESTION, "scope": {"kind": "projects", "project_ids": [project]}, **options,
        })
        verify_answer(label, answer, source, version, score)
        return answer

    old_source = stage(90)
    first = propose(old_source)
    initial = request("POST", f"/changes/{first}/publish", headers=owner, body={"confirmed": True})
    old_version = initial["version_id"]
    new_source = stage(95)
    before = ask("before_publication", old_source, old_version, 90)
    feedback = request("POST", "/feedback", status=201, headers=member, body={
        "project_id": project, "run_id": before["run_id"], "message": "请核对候选方案的最低审核分。",
    })
    candidate = propose(new_source, base=old_version, feedback=feedback["id"], headers=member)
    path = f"/changes/{candidate}"
    request("POST", path + "/publish", status=403, headers=member, body={"confirmed": True})
    report["analysis"] = request("POST", path + "/analysis", headers=owner)

    effective = datetime.now(timezone.utc) + timedelta(seconds=10)
    release = request("POST", path + "/publish", headers=owner,
                      body={"confirmed": True, "effective_at": effective.isoformat()})
    report["publication"] = release
    check(release["version_id"] == candidate, "Release does not match the chosen candidate")
    ask("published_not_effective", old_source, old_version, 90, knowledge_at=release["published_at"])

    dispatch = request("POST", path + "/dispatches", status=202, headers=owner, body={
        "operation_id": "m3-acceptance-follow-up", "title": "核对促销门槛配置",
        "groups": [{"name": "运营组", "assignee_ids": [member_id]}],
    })
    worker()
    dispatch_state = request("GET", f"/dispatches/{dispatch['id']}", headers=owner)
    tasks = request("GET", "/tasks", headers=member)
    check(dispatch_state["delivered_count"] == 1 and len(tasks) == 1
          and tasks[0]["status"] == "pending", f"Dispatch or pending task mismatch: {dispatch_state}")
    task = tasks[0]
    notifications = request("GET", "/notifications", headers=member)
    check(any(item["task_id"] == task["id"] and item["unread"] for item in notifications),
          "The pending task has no unread notification")

    sleep(max(0, effective.timestamp() - time()) + 0.1)
    ask("currently_effective", new_source, candidate, 95, conversation_id=before["conversation_id"])
    ask("historical", old_source, old_version, 90, knowledge_at=initial["effective_at"])
    confirmed = request("POST", f"/tasks/{task['id']}/confirm", headers=member, body={"confirmed": True})
    check(confirmed["status"] == "confirmed", "The task was not confirmed")
    report["task"] = confirmed
    print("PASS grouped dispatch and member confirmation", flush=True)

    request("POST", path + "/regressions", status=202, headers=owner)
    worker()
    regression = request("GET", path + "/regressions", headers=owner)
    report["regression"] = regression
    check(regression["status"] == "succeeded" and regression["result"]["passed"],
          f"Publication regression did not pass: {regression}")
    for label, source, version, score in (
        ("regression_before", old_source, old_version, 90),
        ("regression_after", new_source, candidate, 95),
    ):
        run_id = regression["result"]["phases"][label.removeprefix("regression_")]["run_id"]
        trace = request("GET", f"/runs/{run_id}", headers=member)
        verify_answer(label, trace, source, version, score, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path(".local"))
    options = parser.parse_args()
    model = configured_model()
    if model is None:
        parser.error("Set DEEPSEEK_API_KEY and DEEPSEEK_MODEL.")

    options.output_root.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="m3-live-", dir=options.output_root)).resolve()
    password = secrets.token_urlsafe(24)
    report = {"model": model.name, "data_dir": str(root), "answers": {}, "passed": False}
    print(f"M3 acceptance · {root} · model={model.name}", flush=True)
    try:
        embedder = LocalBGE(root / "models")
        embedder.embed(["促销资格"])
        app = create_app(root, qa_model=model, embedder=embedder)
        app.state.store.bootstrap_admin("m3-owner@example.com", password)
        with TestClient(app) as client:
            exercise(client, root, report, password)
        report["passed"] = True
        print("PASS M3 acceptance", flush=True)
    except Exception as error:
        report["error"] = str(error)
        print(f"FAIL {type(error).__name__}: {error}", file=sys.stderr)
    finally:
        destination = root / "report.json"
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {destination}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
