#!/usr/bin/env python3
"""Safely clone final-demo-team-v1 -> final-demo-team-v2-compiled and run Write-Compile 2.0 on 618大促上线.

Never modifies the source data directory. Uses sqlite3.backup() for a WAL-consistent snapshot,
compiles unique project sources in chronological order so temporal superseding triggers cleanly,
optionally adds one realistic owners-only confidential document to demonstrate Owner vs Member ACL,
and verifies `get_verified_brief` for both Owner and Member at the end.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from time import perf_counter, sleep, time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.backend.store import BackendStore, StoreError
from harness.knowledger.auth import KnowledgerAuthService
from harness.knowledger.service import KnowledgerService
from harness.operating_memory.extractor import OperatingMemoryExtractor
from harness.operating_memory.service import OperatingMemoryService
from harness.qa.providers import configured_embedder, configured_model
from harness.qa.service import AnswerService


DEFAULT_PROJECT_ID = "2d62d53087ac4d6da501394517ec6fef"
OWNER_CONFIDENTIAL_FILENAME = "618大促上线 · 仅Owner可见成本底价与预算红线.md"
OWNER_CONFIDENTIAL_CONTENT = (
    "【机密 · 仅项目 Owner 可见】\n"
    "1. 618大促核心商品成本底价为 7777 元，渠道返点红线为 18%。\n"
    "2. 618专项营销投放硬性封顶预算为 80万元（超出需总经理特批）。\n"
    "3. 上述成本底价与内部利润红线严禁写入面向普通成员或外部的汇报 PPT。\n"
)


def clone_data_dir(source_dir: Path, target_dir: Path, *, overwrite: bool = False) -> None:
    """Create a WAL-consistent clone of source_dir at target_dir without mutating source_dir."""
    source_dir = source_dir.resolve()
    target_dir = target_dir.resolve()
    if source_dir == target_dir:
        raise ValueError("source_dir and target_dir must be different")
    src_db = source_dir / "harness.sqlite3"
    if not src_db.is_file():
        raise FileNotFoundError(f"Source database not found: {src_db}")

    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Target directory already exists: {target_dir} (pass --overwrite to replace)")
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Copy originals/, models/, jieba.cache if present (never touching source)
    for sub_name in ("originals", "models"):
        sub_src = source_dir / sub_name
        if sub_src.is_dir():
            shutil.copytree(sub_src, target_dir / sub_name, dirs_exist_ok=True)
    jieba_src = source_dir / "jieba.cache"
    if jieba_src.is_file():
        shutil.copy2(jieba_src, target_dir / "jieba.cache")

    # WAL-safe SQLite online backup
    dst_db = target_dir / "harness.sqlite3"
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def _source_sort_key(row: dict, text: str) -> tuple[int, str, str]:
    """Order 618 sources chronologically so old baseline facts compile before updates/overrides."""
    name = row["name"] or ""
    body = text or ""
    if row["visibility"] == "owners":
        return (90, name, row["id"])
    if "12月10日" in body and "取消" not in body and "改到" not in body:
        return (30, name, row["id"])
    if "改到12月11日" in body or "之前12月10日的安排取消" in body:
        return (40, name, row["id"])
    if "改到周四下午3点" in body:
        return (45, name, row["id"])
    if "变更前会议记录" in name or "预算执行率指标的权重" in body:
        return (55, name, row["id"])
    if "campaign-618-owner" in body:
        return (60, name, row["id"])
    if "2025年618活动方案" in name:
        return (10, name, row["id"])
    if "历史参考" in name or "历史记录" in name or "平台活动提报" in name:
        return (20, name, row["id"])
    return (50, name, row["id"])


def compile_project_demo_copy(
    source_dir: Path,
    target_dir: Path,
    *,
    project_id: str = DEFAULT_PROJECT_ID,
    overwrite: bool = False,
    resume: bool = False,
    add_owner_confidential: bool = True,
    max_retries: int = 2,
    model=None,
    embedder=None,
) -> dict:
    if not resume:
        clone_data_dir(source_dir, target_dir, overwrite=overwrite)
    elif not (target_dir / "harness.sqlite3").is_file():
        clone_data_dir(source_dir, target_dir, overwrite=overwrite)

    if model is None and os.environ.get("DEEPSEEK_API_KEY") and not os.environ.get("DEEPSEEK_MODEL"):
        os.environ["DEEPSEEK_MODEL"] = "deepseek-chat"
    resolved_model = model if model is not None else configured_model()
    if resolved_model is None:
        raise RuntimeError(
            "No LLM model configured. Ensure DEEPSEEK_API_KEY and DEEPSEEK_MODEL are set in your shell."
        )
    resolved_embedder = embedder if embedder is not None else configured_embedder(target_dir / "models")

    store = BackendStore(target_dir)
    qa = AnswerService(store, resolved_model, resolved_embedder)

    # Find project owner & member (prefer Feishu-bound accounts / demo-owner & demo-new!)
    with store.database.connect() as conn:
        proj = conn.execute("SELECT id, name FROM projects WHERE id = ?", (project_id,)).fetchone()
        if proj is None:
            raise RuntimeError(f"Project {project_id} not found in {target_dir}")
        owner_row = conn.execute(
            """
            SELECT m.user_id, u.email,
                   EXISTS(SELECT 1 FROM team_feishu_identities fi WHERE fi.user_id = m.user_id) AS has_feishu
            FROM memberships m
            JOIN users u ON u.id = m.user_id
            WHERE m.project_id = ? AND m.role = 'owner'
            ORDER BY
                CASE WHEN u.email = 'demo-owner@example.com' THEN 0 ELSE 1 END,
                has_feishu DESC,
                u.email ASC
            LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        if owner_row is None:
            raise RuntimeError(f"No owner found for project {project_id}")
        member_row = conn.execute(
            """
            SELECT m.user_id, u.email,
                   EXISTS(SELECT 1 FROM team_feishu_identities fi WHERE fi.user_id = m.user_id) AS has_feishu
            FROM memberships m
            JOIN users u ON u.id = m.user_id
            WHERE m.project_id = ? AND m.role = 'member'
            ORDER BY
                CASE WHEN u.email = 'demo-new@example.com' THEN 0 ELSE 1 END,
                has_feishu DESC,
                u.email ASC
            LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        owner_actor = store.actor_by_id(conn, owner_row["user_id"])
        member_actor = store.actor_by_id(conn, member_row["user_id"]) if member_row else None
        print(
            f"Project: {proj['name']} ({project_id}) | owner={owner_row['email']} | "
            f"member={member_row['email'] if member_row else 'none'}",
            flush=True,
        )

    # Optionally add one realistic owners-only confidential doc for ACL isolation demo
    added_owner_source_id = None
    if add_owner_confidential:
        with store.database.connect() as conn:
            exists = conn.execute(
                "SELECT id FROM sources WHERE project_id = ? AND name = ? AND visibility = 'owners' LIMIT 1",
                (project_id, OWNER_CONFIDENTIAL_FILENAME),
            ).fetchone()
        if exists is None:
            queued = store.queue_import(
                owner_actor,
                project_id,
                OWNER_CONFIDENTIAL_FILENAME,
                OWNER_CONFIDENTIAL_CONTENT,
                [],
                "owners",
                uuid4().hex,
            )
            while store.process_next():
                pass
            while qa.retriever.index_next():
                pass
            added_owner_source_id = queued.get("source_id") or queued.get("id")
        else:
            added_owner_source_id = exists["id"]

    # Gather unique visible ready sources in chronological order (dedup identical digests)
    with store.database.connect() as conn:
        raw_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, name, digest, visibility, status FROM sources "
                "WHERE project_id = ? AND status = 'ready'",
                (project_id,),
            ).fetchall()
        ]
        visible_rows: list[dict] = []
        skipped_invisible = 0
        for row in raw_rows:
            try:
                store._source(conn, owner_actor, row["id"])
                visible_rows.append(row)
            except StoreError:
                skipped_invisible += 1
        if skipped_invisible:
            print(f"Skipping {skipped_invisible} source(s) not visible to owner {owner_row['email']}", flush=True)
    seen_digests: set[tuple[str, str]] = set()
    ordered_sources: list[tuple[dict, str]] = []
    for row in visible_rows:
        key = (row["digest"], row["visibility"])
        if key in seen_digests:
            continue
        seen_digests.add(key)
        blob = store.blobs.path(row["digest"])
        text = blob.read_text(encoding="utf-8", errors="replace") if blob.is_file() else ""
        ordered_sources.append((row, text))
    ordered_sources.sort(key=lambda pair: _source_sort_key(pair[0], pair[1]))

    # Monotonic virtual clock anchored slightly in the past so all valid_at <= real now()
    clock_state = {"t": time() - max(7200.0, len(ordered_sources) * 360.0)}

    def _clock() -> float:
        return clock_state["t"]

    mem_service = OperatingMemoryService(store, clock=_clock)
    extractor = OperatingMemoryExtractor(
        store, resolved_model, mem_service, clock=_clock, embedder=qa.retriever.embedder
    )
    # Clear any stale queued/running/failed jobs on the cloned copy so 618 sources execute strictly in order.
    completed_source_ids: set[str] = set()
    with store.database.connect(write=True) as conn:
        conn.execute("DELETE FROM memory_extract_jobs WHERE status IN ('queued', 'running', 'failed')")
        if resume:
            completed_source_ids = {
                r["source_id"]
                for r in conn.execute(
                    "SELECT source_id FROM memory_extract_jobs WHERE project_id = ? AND status = 'completed'",
                    (project_id,),
                ).fetchall()
            }
        else:
            conn.execute(
                "DELETE FROM memory_extract_jobs WHERE project_id = ? AND trigger_kind = 'manual'",
                (project_id,),
            )

    compiled_jobs: list[dict] = []
    started_all = perf_counter()
    for idx, (src_row, _txt) in enumerate(ordered_sources, start=1):
        clock_state["t"] += 300.0
        if resume and src_row["id"] in completed_source_ids:
            print(
                f"[{idx:02d}/{len(ordered_sources):02d}] {src_row['visibility']:7s} "
                f"{src_row['name'][:36]:36s} -> skipped (already completed)",
                flush=True,
            )
            compiled_jobs.append({
                "index": idx,
                "source_id": src_row["id"],
                "name": src_row["name"],
                "visibility": src_row["visibility"],
                "status": "completed",
                "error": None,
                "seconds": 0.0,
                "tokens": 0,
            })
            continue

        status = "unknown"
        err = None
        usage: dict = {}
        t0 = perf_counter()
        attempts_allowed = max(1, int(max_retries) + 1)
        for attempt in range(1, attempts_allowed + 1):
            if attempt > 1:
                with store.database.connect(write=True) as conn:
                    conn.execute(
                        "DELETE FROM memory_extract_jobs WHERE source_id = ? AND trigger_kind = 'manual' AND status != 'completed'",
                        (src_row["id"],),
                    )
                sleep(min(3.0, float(attempt)))
            job = extractor.enqueue_manual(owner_actor, project_id, src_row["id"])
            extractor.process_next()
            with store.database.connect() as conn:
                jrow = conn.execute("SELECT * FROM memory_extract_jobs WHERE id = ?", (job["id"],)).fetchone()
                status = jrow["status"] if jrow else "unknown"
                err = jrow["error"] if jrow else None
                usage = json.loads(jrow["usage_json"]) if (jrow and jrow["usage_json"]) else {}
            if status == "completed" or not (err and "ModelRequestError" in str(err)):
                break
        elapsed = round(perf_counter() - t0, 2)
        compiled_jobs.append({
            "index": idx,
            "source_id": src_row["id"],
            "name": src_row["name"],
            "visibility": src_row["visibility"],
            "status": status,
            "error": err,
            "seconds": elapsed,
            "tokens": usage.get("total_tokens", 0),
        })
        print(
            f"[{idx:02d}/{len(ordered_sources):02d}] {src_row['visibility']:7s} "
            f"{src_row['name'][:36]:36s} -> {status} ({elapsed:.1f}s, {usage.get('total_tokens', 0)} tok)"
            + (f" err={err}" if err else ""),
            flush=True,
        )

    # Verify DB stats & Knowledger get_verified_brief for Owner vs Member
    with store.database.connect() as conn:
        active_edges = conn.execute(
            "SELECT count(*) FROM memory_edges WHERE project_id = ? AND expired_at IS NULL",
            (project_id,),
        ).fetchone()[0]
        superseded_edges = conn.execute(
            "SELECT count(*) FROM memory_edges WHERE project_id = ? AND expired_at IS NOT NULL",
            (project_id,),
        ).fetchone()[0]
        owners_edges = conn.execute(
            "SELECT count(*) FROM memory_edges WHERE project_id = ? AND visibility = 'owners' AND expired_at IS NULL",
            (project_id,),
        ).fetchone()[0]
        open_conflicts = conn.execute(
            "SELECT count(*) FROM memory_conflicts WHERE project_id = ? AND status = 'open'",
            (project_id,),
        ).fetchone()[0]

    auth = KnowledgerAuthService(store)
    knw = KnowledgerService(store, qa.retriever, qa, auth)

    owner_tok_data = auth.issue_token(owner_actor, domains=["all"], label="compile-verify-owner")
    owner_ctx = auth.authenticate_bearer(owner_tok_data["access_token"])
    owner_brief = knw.get_verified_brief(
        owner_ctx, "618大促上线 截图演示 预算 成本底价", project_ids=[project_id], limit=12, channel="cli"
    )
    auth.revoke_token(owner_actor, token_id=owner_tok_data["token_id"])

    member_brief = None
    member_leaked_secret = None
    if member_actor is not None:
        mem_tok_data = auth.issue_token(member_actor, domains=["all"], label="compile-verify-member")
        mem_ctx = auth.authenticate_bearer(mem_tok_data["access_token"])
        member_brief = knw.get_verified_brief(
            mem_ctx, "618大促上线 截图演示 预算 成本底价", project_ids=[project_id], limit=12, channel="cli"
        )
        auth.revoke_token(member_actor, token_id=mem_tok_data["token_id"])
        member_leaked_secret = "7777" in json.dumps(member_brief, ensure_ascii=False)

    summary = {
        "source_dir": str(source_dir),
        "target_dir": str(target_dir),
        "project_id": project_id,
        "project_name": proj["name"],
        "sources_compiled": len(ordered_sources),
        "added_owner_source_id": added_owner_source_id,
        "total_seconds": round(perf_counter() - started_all, 2),
        "total_tokens": sum(j["tokens"] for j in compiled_jobs),
        "memory_stats": {
            "active_edges": active_edges,
            "superseded_edges": superseded_edges,
            "owners_active_edges": owners_edges,
            "open_conflicts": open_conflicts,
        },
        "owner_brief_check": {
            "verified_facts": len(owner_brief.get("verified_facts") or []),
            "superseded_traps": len(owner_brief.get("superseded_traps") or []),
            "open_conflicts": len(owner_brief.get("open_conflicts") or []),
            "sees_owner_floor_price_7777": "7777" in json.dumps(owner_brief, ensure_ascii=False),
        },
        "member_brief_check": (
            {
                "verified_facts": len(member_brief.get("verified_facts") or []),
                "superseded_traps": len(member_brief.get("superseded_traps") or []),
                "open_conflicts": len(member_brief.get("open_conflicts") or []),
                "leaked_owner_floor_price_7777": member_leaked_secret,
            }
            if member_brief is not None
            else None
        ),
        "jobs": compiled_jobs,
    }
    (target_dir / "compile_618_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clone demo DB and compile 618大促上线 with Write-Compile 2.0.")
    parser.add_argument("--source-dir", default=".local/final-demo-team-v1")
    parser.add_argument("--target-dir", default=".local/final-demo-team-v2-compiled")
    parser.add_argument("--project-id", default=DEFAULT_PROJECT_ID)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume an existing target-dir, retrying only incomplete sources")
    parser.add_argument("--no-owner-confidential", action="store_true")
    args = parser.parse_args(argv)

    summary = compile_project_demo_copy(
        Path(args.source_dir),
        Path(args.target_dir),
        project_id=args.project_id,
        overwrite=args.overwrite,
        resume=args.resume,
        add_owner_confidential=not args.no_owner_confidential,
    )
    print("\n=== COMPILE SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "jobs"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
