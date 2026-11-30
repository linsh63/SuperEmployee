"""Replay four frozen Dev containers through the API, worker, and local BGE."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic, sleep

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.ingestion.classifier import PROMPT_VERSION, split_units
from harness.qa.providers import EmbeddingUnavailable, LocalBGE, configured_model

from .contract import Container, GoldBundle, RuntimeBundle, _file
from .write_scoring import ratio, retrieval_probes, score_container, summarize


DEFAULT_DEV = Path(".local/synthesis/corp-ops-v4-mixed-v2/dev")
DEFAULT_OUTPUT = Path(".local/mixed-ingestion-verification/v2-dev-real-eval")
SAMPLE_IDS = ("mixed-01-document-1", "mixed-01-meeting-2", "mixed-02-meeting-1", "mixed-02-chat-1")
TERMINAL = {"ready", "failed", "no_projections"}


@dataclass(frozen=True)
class Sample:
    spec: Container
    raw: str
    ranges: dict[str, tuple[int, int]]
    content: str
    filename: str


def _sample(dev, spec):
    if not spec.path.startswith("containers/"):
        raise ValueError("container path must be under dev/containers")
    raw = _file(dev, spec.path).read_bytes()
    plain = raw.decode("utf-8")
    ranges = {}
    rows = []
    cursor = 0
    char_end = 0
    for record in spec.records:
        if record.id in ranges or not cursor <= record.byte_start < record.byte_end <= len(raw):
            raise ValueError(f"invalid frozen record range: {record.id}")
        start = char_end + len(raw[cursor:record.byte_start].decode("utf-8"))
        body = raw[record.byte_start:record.byte_end].decode("utf-8")
        char_end = start + len(body)
        ranges[record.id] = (start, char_end)
        rows.append({"id": record.id, "text": body})
        cursor = record.byte_end
    if spec.kind == "document":
        return Sample(spec, plain, ranges, plain, spec.id + ".txt")
    field = "minutes" if spec.kind == "meeting" else "messages"
    content = json.dumps({field: rows}, ensure_ascii=False)
    return Sample(spec, plain, ranges, content, spec.id + ".json")


def load_inputs(dev):
    if dev.name != "dev" or dev.is_symlink() or dev.resolve().name != "dev" or "holdout" in dev.resolve().parts:
        raise ValueError("--dev-dir must be a real Dev split directory")
    raw = _file(dev, "runtime.json").read_bytes()
    runtime = RuntimeBundle.model_validate_json(raw)
    if runtime.split != "dev":
        raise ValueError("runtime split must be dev")
    by_id = {spec.id: spec for spec in runtime.containers}
    if any(key not in by_id for key in SAMPLE_IDS):
        raise ValueError("Dev runtime is missing a selected container")
    return runtime, [_sample(dev, by_id[key]) for key in SAMPLE_IDS], sha256(raw).hexdigest()


def _http(response, expected):
    if response.status_code != expected:
        raise RuntimeError(f"{response.request.method} {response.request.url.path}: HTTP {response.status_code}")
    return response.json()


def _read_progress(client, pending, report, timeout, workspace):
    deadline = monotonic() + timeout
    with (workspace.parent / "worker.log").open("w", encoding="utf-8") as log:
        command = [sys.executable, "-u", "-B", "-m", "harness.backend", "--data-dir", str(workspace),
                   "worker", "--qa-index"]
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while pending:
                if process.poll() is not None:
                    raise RuntimeError(f"worker exited with status {process.returncode}")
                for key, (container, start) in list(pending.items()):
                    status = _http(client.get(f"/api/v1/containers/{container}"), 200)
                    report[key]["worker_status"] = status
                    if status["index_status"] in TERMINAL:
                        elapsed_ms = round((monotonic() - start) * 1000)
                        report[key]["upload_to_terminal_ms"] = elapsed_ms
                        del pending[key]
                        print(f'{key}: {status["index_status"]} · {elapsed_ms} ms · '
                              f'{status["model_calls"]} model calls', flush=True)
                if pending:
                    if monotonic() >= deadline:
                        raise RuntimeError("timeout waiting for " + ", ".join(pending))
                    sleep(0.5)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _replay(samples, runtime, app, model, workspace, report, timeout):
    store = app.state.store
    password = token_urlsafe(20)
    actor = store.bootstrap_admin("write-acceptance@example.com", password)
    directory = {project.id: project for project in runtime.projects}
    projects = {key: store.create_project(actor, directory[key].name)["id"]
                for key in sorted({key for sample in samples for key in sample.spec.project_ids})}
    with TestClient(app) as client:
        session = _http(client.post("/api/v1/auth/login", json={"email": actor["email"], "password": password}), 200)
        client.headers["Authorization"] = "Bearer " + session["access_token"]
        pending = {}
        for sample in samples:
            project_keys = sample.spec.project_ids
            start = monotonic()
            response = _http(client.post("/api/v1/containers", json={
                "filename": sample.filename, "kind": sample.spec.kind, "content": sample.content,
                "project_ids": [projects[key] for key in project_keys],
                "aliases": {projects[key]: directory[key].aliases for key in project_keys},
            }), 202)
            pending[sample.spec.id] = (response["id"], start)
            report[sample.spec.id] = {
                "id": response["id"], "input_sha256": sha256(sample.raw.encode()).hexdigest(),
                "kind": sample.spec.kind, "format": Path(sample.filename).suffix,
                "record_count": len(sample.ranges), "model": model.name,
            }
        _read_progress(client, pending, report, timeout, workspace)
        for sample in samples:
            row = report[sample.spec.id]
            response = client.get(f'/api/v1/containers/{row["id"]}/raw')
            if response.status_code != 200 or response.content != sample.content.encode("utf-8"):
                raise RuntimeError(f"{sample.spec.id} raw round-trip mismatch")
    return actor, projects


def _dense_sources(store, embedding_name):
    with store.database.connect() as conn:
        return {row["source_id"] for row in conn.execute("""
            SELECT i.source_id FROM qa_index AS i
            WHERE i.embedding_model = ? AND i.dense_ready = 1
              AND EXISTS (SELECT 1 FROM qa_chunks AS c WHERE c.source_id = i.source_id AND c.vector IS NOT NULL)
              AND NOT EXISTS (SELECT 1 FROM qa_chunks AS c WHERE c.source_id = i.source_id AND c.vector IS NULL)
        """, (embedding_name,))}


def _score(dev, runtime, samples, app, actor, projects, report):
    # The worker has stopped, and no gold contents are sent to a model or the ingest API.
    blob = _file(dev, "gold.json").read_bytes()
    annotations = GoldBundle.model_validate_json(blob)
    if annotations.split != "dev" or annotations.dataset_id != runtime.dataset_id:
        raise ValueError("gold split or dataset mismatch")
    gold = {row.record_id: row for row in annotations.records}
    if len(gold) != len(annotations.records):
        raise ValueError("duplicate gold record ID")
    report["gold_sha256"] = sha256(blob).hexdigest()
    retriever = app.state.qa.retriever
    dense_sources = _dense_sources(app.state.store, retriever.embedder.name)
    all_scores = []
    all_projections = {}
    for sample in samples:
        row = report["containers"][sample.spec.id]
        status = row["worker_status"]
        segments = status["segments"]
        unit_count = len(split_units(sample.content, structured=sample.spec.kind != "document", kind=sample.spec.kind))
        row["slow_path"] = ratio(unit_count - sum(seg["method"] == "rule" for seg in segments), unit_count) if (
            status["status"] == "classified"
        ) else None
        scored = score_container(sample, segments, gold, {value: key for key, value in projects.items()})
        row.update(scored, metrics=summarize([scored]),
                   dense_index=ratio(len(scored["projections"].keys() & dense_sources), len(scored["projections"])))
        all_scores.append(scored)
        all_projections.update(scored["projections"])
    all_probes = []
    for sample, scored in zip(samples, all_scores, strict=True):
        probes = retrieval_probes(sample, scored, retriever, actor, projects, all_projections)
        report["containers"][sample.spec.id]["retrieval_probes"] = probes
        all_probes.extend(probe for row in probes for probe in row["probes"])
    positive = [probe for probe in all_probes if probe["positive"]]
    projected = [probe for probe in positive if probe["has_correct_projection"]]
    negative = [probe for probe in all_probes if not probe["positive"]]
    report["metrics"] = summarize(all_scores)
    report["retrieval"] = {
        "gold_fact_recall_at_8": ratio(sum(probe["hit"] for probe in positive), len(positive)),
        "projected_fact_recall_at_8": ratio(sum(probe["hit"] for probe in projected), len(projected)),
        "other_project_record_hits": ratio(sum(any(probe["other_project_record_stages"].values())
                                                for probe in negative), len(negative)),
        "scope_errors": ratio(sum(any(probe["scope_errors"].values()) for probe in all_probes), len(all_probes)),
        "wrong_project_content_hits": ratio(sum(any(probe["wrong_project_content_stages"].values())
                                                for probe in all_probes), len(all_probes)),
        "degraded": ratio(sum(probe["degraded"] for probe in all_probes), len(all_probes)),
        "reranked": ratio(sum(probe["reranked"] for probe in all_probes), len(all_probes)),
        "dense_index": ratio(len(all_projections.keys() & dense_sources), len(all_projections)),
    }
    ready = all(row["worker_status"]["index_status"] == "ready" for row in report["containers"].values())
    report["status"] = "completed" if ready and all_projections.keys() <= dense_sources and not (
        report["retrieval"]["degraded"]["count"]
    ) else "incomplete"


def _rate(metric):
    if not metric or metric["rate"] is None:
        return "—"
    return f'{metric["count"]}/{metric["total"]} ({metric["rate"]:.1%})'


def render(report):
    lines = ["# V4 v2 写侧验收", "",
             f'运行状态 **{report["status"]}** · 模型 `{report["model"]}` · BGE `{report["embedding"]}`',
             "", "工作区与 Worker 日志位于 `" + report["run_dir"] + "`。", "",
             "| 容器 | 记录数 | 索引状态 | 上传到索引可用 ms | 归属 ms | 模型调用 | 慢路径 |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for key, row in report["containers"].items():
        state = row.get("worker_status", {})
        index = state.get("index_status", "unknown")
        elapsed = row.get("upload_to_terminal_ms") if index == "ready" else "—"
        lines.append(f'| {key} | {row["record_count"]} | {index} | {elapsed} | {state.get("duration_ms")} | '
                     f'{state.get("model_calls")} | {_rate(row.get("slow_path"))} |')
    lines.extend(("", "耗时包含排队、分诊与索引，按 0.5 秒间隔观察。慢路径按进入模型分诊的输入单位统计。"
                  "归属模型调用数按逻辑批次记录，供应商重试和实际账单需参考供应商用量。"))
    if "metrics" in report:
        lines.extend(("", "| 指标 | 结果 |", "| --- | ---: |"))
        metrics = report["metrics"]
        for key, label in [
            ("fact_attribution_accuracy", "已投影的单项目事实归属准确率"),
            ("fact_record_recall", "单项目事实记录召回（正确子源命中）"),
            ("fact_char_coverage", "单项目事实字符覆盖"),
            ("projection_precision", "子源投影精确率"),
            ("cross_project_misprojection", "跨项目误投率（按子源）"),
        ]:
            lines.append(f"| {label} | {_rate(metrics[key])} |")
        for key, label in [
            ("gold_fact_recall_at_8", "正确项目事实检索 Recall@8"),
            ("projected_fact_recall_at_8", "已有正确投影的事实检索 Recall@8"),
            ("other_project_record_hits", "旁项目探针命中目标记录"),
            ("scope_errors", "候选或证据越出索引项目范围"),
            ("wrong_project_content_hits", "候选或证据含误投的其他项目内容"),
            ("dense_index", "BGE 全量向量索引覆盖"),
            ("degraded", "检索降级"),
            ("reranked", "运行重排"),
        ]:
            lines.append(f'| {label} | {_rate(report["retrieval"][key])} |')
        shared = metrics["shared_facts"]
        lines.extend(("", f'团队共享事实共 {shared["records"]} 条，误投到其他范围 {shared["projected_to_other_scope"]} 条。'
                      "本轮按冻结容器的项目绑定提交，专项事实指标与检索探针单独统计。"
                      "区分索引范围错误与范围内的语义误投。",
                      "", "检索用原文片段回查，统计 FTS、向量候选及最终证据。原文回查用于测索引，口语问法另行验收。",
                      "", "| 金标非事实类型 | 记录数 | 误投影记录数 | 实际分流（片段计数） |",
                      "| --- | ---: | ---: | --- |"))
        for kind, row in sorted(metrics["non_fact"].items()):
            observed = "、".join(f"{key} {count}" for key, count in sorted(row["observed_kinds"].items()))
            lines.append(f'| {kind} | {row["records"]} | {row["projected"]} | {observed or "—"} |')
    if report.get("error"):
        lines.extend(("", f'终止原因 `{report["error"]}`。'))
    lines.extend(("", "## 读侧衔接建议", "",
                  "另设带状态的变更证据检索，沿用来源、项目、成员与时点校验。"
                  "核实作者当时的 Owner 身份后，将拍板原话作为决策证据，挂接提议、冲突来源和原文引用。"
                  "普通当前口径仍由已发布且生效的版本回答。"
                  "仅在请求讨论、决策或冲突进展时融合候选证据，区分提议、拍板待发布、已发布未生效和已生效。"
                  "冲突未裁决时返回待确认及各侧可见证据。", ""))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="report filename stem")
    parser.add_argument("--timeout", type=float, default=900, help="worker deadline in seconds")
    options = parser.parse_args()
    if options.timeout <= 0:
        parser.error("--timeout must be positive")
    outputs = [options.output.parent, options.output.with_suffix(".md"), options.output.with_suffix(".json")]
    if any(path.resolve().is_relative_to(options.dev_dir.resolve().parent) for path in outputs):
        parser.error("write reports outside the frozen dataset")
    try:
        runtime, samples, runtime_digest = load_inputs(options.dev_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    model = configured_model()
    if model is None:
        parser.error("set DEEPSEEK_API_KEY and DEEPSEEK_MODEL in this terminal")
    embedder = LocalBGE(Path(".local/harness/models"))
    try:
        if not embedder.embed(["本地向量索引验收"])[0]:
            raise EmbeddingUnavailable("empty vector")
    except EmbeddingUnavailable as error:
        parser.error(f"could not load {embedder.name}: {error}; set HARNESS_EMBEDDING_CACHE")
    # The API and worker must use the same preflighted cache even with the default.
    os.environ["HARNESS_EMBEDDING_CACHE"] = str(Path(embedder.cache_dir).resolve())
    options.output.parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=options.output.name + "-", dir=options.output.parent))
    workspace = run_dir / "workspace"
    report = {"status": "failed", "dataset": str(options.dev_dir), "runtime_sha256": runtime_digest,
              "run_dir": str(run_dir), "model": model.name, "attribution_prompt_version": PROMPT_VERSION,
              "embedding": embedder.name, "containers": {}}
    try:
        app = create_app(workspace, rate_limit=1000, qa_model=model, embedder=embedder)
        actor, projects = _replay(samples, runtime, app, model, workspace, report["containers"], options.timeout)
        _score(options.dev_dir, runtime, samples, app, actor, projects, report)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        report["error"] = str(error)
    for suffix, content in ((".md", render(report)), (".json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")):
        path = options.output.with_suffix(suffix)
        (run_dir / ("report" + suffix)).write_text(content, encoding="utf-8")
        path.write_text(content, encoding="utf-8")
        print(f"Report: {path}")
    return int(report["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
