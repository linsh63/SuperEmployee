"""Controlled M1 live pilot: real DeepSeek extraction, 1-2 hop conflicts, false-alarm guard, and /qa/ask A/B."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from harness.backend import create_app
from harness.qa.providers import configured_embedder, configured_model


class BudgetedModelProxy:
    """Wraps a real ChatModel with strict call/token ceilings and full token accounting."""

    def __init__(self, inner, *, max_calls: int = 60, max_tokens: int = 250_000):
        self.inner = inner
        self.name = getattr(inner, "name", "unknown")
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.calls: list[dict] = []
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_seconds = 0.0
        self.phase = "init"

    def _guard(self):
        if len(self.calls) >= self.max_calls:
            raise RuntimeError(f"budget_exceeded:max_calls={self.max_calls}")
        if self.total_tokens >= self.max_tokens:
            raise RuntimeError(f"budget_exceeded:max_tokens={self.max_tokens}")

    def _record(self, task: str, payload: dict, usage: dict | None, seconds: float):
        u = usage if isinstance(usage, dict) else {}
        pt = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        ct = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        rt = int(
            u.get("reasoning_tokens")
            or (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            or (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
            or 0
        )
        tt = max(int(u.get("total_tokens") or 0), pt + ct + rt)
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.reasoning_tokens += rt
        self.total_tokens += tt
        self.total_seconds += seconds
        self.calls.append({
            "index": len(self.calls) + 1,
            "phase": self.phase,
            "task": task,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "total_tokens": tt,
            "seconds": round(seconds, 3),
            "payload_text_preview": json.dumps(payload, ensure_ascii=False)[:240],
            "payload_str": json.dumps(payload, ensure_ascii=False),
        })

    def complete_json(self, task, instructions, data, *, max_tokens, **kwargs):
        self._guard()
        t0 = perf_counter()
        raw, usage = self.inner.complete_json(task, instructions, data, max_tokens=max_tokens, **kwargs)
        self._record(task, data, usage, perf_counter() - t0)
        return raw, usage

    def complete(self, task, payload, **kwargs):
        self._guard()
        t0 = perf_counter()
        if hasattr(self.inner, "complete_with_usage"):
            out, usage = self.inner.complete_with_usage(task, payload, **kwargs)
            self._record(task, payload, usage, perf_counter() - t0)
            return out
        out = self.inner.complete(task, payload, **kwargs)
        self._record(task, payload, None, perf_counter() - t0)
        return out

    def complete_with_usage(self, task, payload, **kwargs):
        self._guard()
        t0 = perf_counter()
        if hasattr(self.inner, "complete_with_usage"):
            out, usage = self.inner.complete_with_usage(task, payload, **kwargs)
        else:
            out, usage = self.inner.complete(task, payload, **kwargs), {}
        self._record(task, payload, usage, perf_counter() - t0)
        return out, usage

    def close(self):
        close = getattr(self.inner, "close", None)
        if callable(close):
            close()


def _drain_index(app):
    while app.state.store.process_next():
        pass
    while app.state.qa.retriever.index_next():
        pass


def _recall_source(store, owner_id: str, source_id: str):
    ev_id = f"recall-{uuid4().hex}"
    room_id = f"room-{uuid4().hex}"
    now = time()
    with store.database.connect(write=True) as conn:
        conn.execute(
            """
            INSERT INTO containers (id, name, kind, digest, fingerprint, actor_id, request_id, created_at, status)
            VALUES (?, 'feishu-room', 'chat', 'd', ?, ?, ?, ?, 'classified')
            """,
            (room_id, f"fp-{room_id}", owner_id, ev_id, now),
        )
        conn.execute(
            """
            INSERT INTO feishu_events (id, room_id, actor_id, payload, question, received_at, status)
            VALUES (?, ?, ?, '{}', NULL, ?, 'done')
            """,
            (ev_id, room_id, owner_id, now),
        )
        conn.execute(
            "INSERT INTO feishu_files (event_id, room_id, name, source_id, container_id) VALUES (?, ?, 'file.md', ?, NULL)",
            (ev_id, room_id, source_id),
        )
        conn.execute(
            """
            INSERT INTO feishu_message_recalls (id, app_id, tenant_id, chat_id, message_id, source_event_id, recalled_at, received_at)
            VALUES (?, 'app1', 't1', 'chat1', ?, ?, ?, ?)
            """,
            (ev_id, f"msg-{ev_id}", f"sev-{ev_id}", now, now),
        )
        store.database.bump_access_revision(conn)
    store.cache.invalidate()


def run_m1_pilot(
    output_dir: Path,
    *,
    model=None,
    embedder=None,
    max_calls: int = 100,
    max_tokens: int = 300_000,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    started_wall = perf_counter()

    with TemporaryDirectory(prefix="m1-pilot-") as tmp:
        root = Path(tmp)
        raw_model = model if model is not None else configured_model()
        proxy = BudgetedModelProxy(raw_model, max_calls=max_calls, max_tokens=max_tokens)
        emb = embedder if embedder is not None else configured_embedder(root / "models")

        app = create_app(root, qa_model=proxy, embedder=emb)
        client = TestClient(app)
        store = app.state.store
        reviews = app.state.reviews
        extractor = app.state.operating_memory_extractor

        def api(method: str, path: str, token: str, body=None, expected: int = 200):
            resp = client.request(method, f"/api/v1{path}", headers={"Authorization": f"Bearer {token}"}, json=body)
            if resp.status_code != expected:
                raise AssertionError(f"{method} {path} expected {expected}, got {resp.status_code}: {resp.text}")
            return resp.json() if resp.content else None

        owner = store.create_user("owner@pilot.test", "pilot-password-1")
        member = store.create_user("member@pilot.test", "pilot-password-1")
        member2 = store.create_user("member2@pilot.test", "pilot-password-1")
        tok_owner = store.login(owner["email"], "pilot-password-1")
        tok_member = store.login(member["email"], "pilot-password-1")
        tok_member2 = store.login(member2["email"], "pilot-password-1")

        team = api("POST", "/teams", tok_owner, {"name": "M1实测团队"}, 201)
        team_id = team["id"]
        api("POST", "/teams/join", tok_member, {"invite_code": team["inviteCode"]})
        api("POST", "/teams/join", tok_member2, {"invite_code": team["inviteCode"]})

        proj_a = api(
            "POST",
            f"/teams/{team_id}/projects",
            tok_owner,
            {
                "name": "行政与采购专项",
                "bound_group_ids": ["grp_a"],
                "new_external_groups": [{
                    "id": "grp_a", "platform": "internal", "platformLabel": "内部",
                    "groupName": "行政采购群", "isMultiProject": False,
                }],
            },
            201,
        )["id"]
        proj_b = api(
            "POST",
            f"/teams/{team_id}/projects",
            tok_owner,
            {
                "name": "高密研发专项",
                "bound_group_ids": ["grp_b"],
                "new_external_groups": [{
                    "id": "grp_b", "platform": "internal", "platformLabel": "内部",
                    "groupName": "研发群", "isMultiProject": False,
                }],
            },
            201,
        )["id"]

        with store.database.connect(write=True) as conn:
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (owner["id"], proj_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (member["id"], proj_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'member')", (member2["id"], proj_a))
            conn.execute("INSERT OR REPLACE INTO memberships VALUES (?, ?, 'owner')", (owner["id"], proj_b))
        store.cache.invalidate()

        def add_doc(project_id: str, filename: str, content: str, *, visibility: str = "project") -> str:
            r = api("POST", f"/projects/{project_id}/sources", tok_owner, {
                "filename": filename, "content": content, "visibility": visibility,
            }, 202)
            _drain_index(app)
            return r["id"]

        def approve_change(origin_source_id: str, statement: str, quote: str, subject: str) -> str:
            rev = reviews.create(owner, team_id, origin_source_id, {
                "statement": statement, "quote": quote, "subject": subject,
            })
            _drain_index(app)
            reviews.vote(owner, rev["id"], vote="agree", content_hash=rev["content_digest"], request_id=f"v1-{rev['id']}")
            approved = reviews.vote(member, rev["id"], vote="agree", content_hash=rev["content_digest"], request_id=f"v2-{rev['id']}")
            return approved["published_source_id"]

        def extract_source(project_id: str, source_id: str, label: str) -> dict:
            proxy.phase = f"extract:{label}"
            job = api("POST", f"/projects/{project_id}/operating-memory/extract/{source_id}", tok_owner, expected=202)
            extractor.process_next()
            with store.database.connect() as conn:
                row = conn.execute("SELECT status, error, usage_json FROM memory_extract_jobs WHERE id = ?", (job["id"],)).fetchone()
            return {
                "label": label,
                "source_id": source_id,
                "job_id": job["id"],
                "status": row["status"],
                "error": row["error"],
                "usage": json.loads(row["usage_json"]) if row["usage_json"] else None,
            }

        # --- Build realistic enterprise timeline ---
        extract_runs: list[dict] = []

        # S1: Moving house 1-2 hop dependency + alias test ("总部办公地址" / "总部地址")
        s_office = add_doc(proj_a, "办公信息.md", "总部办公地址（简称总部地址）为上海市浦东新区张江高科A座3楼。")
        extract_runs.append(extract_source(proj_a, s_office, "s1_office_v1"))

        s_ship = add_doc(proj_a, "采购收货指南.md", "采购物资的快递收货地址默认依赖并寄送至总部地址（张江高科A座3楼）。")
        extract_runs.append(extract_source(proj_a, s_ship, "s1_shipping_dep"))

        s_vendor = add_doc(proj_a, "供应商发货模板.md", "供应商发货模板的收件地址直接引用并依赖快递收货地址。")
        extract_runs.append(extract_source(proj_a, s_vendor, "s1_vendor_dep2"))

        s_move_msg = add_doc(proj_a, "搬迁群决议原件.md", "经团队确认，总部办公地址正式搬迁至上海市徐汇区漕河泾B座8楼。")
        s_move_pub = approve_change(
            s_move_msg,
            "总部办公地址正式搬迁至上海市徐汇区漕河泾B座8楼。",
            "总部办公地址正式搬迁至上海市徐汇区漕河泾B座8楼。",
            "总部办公地址",
        )
        extract_runs.append(extract_source(proj_a, s_move_pub, "s1_move_approved"))

        # S1-Neg: False-alarm guard (ordinary belongs_to vs true depends_on)
        s_dept = add_doc(proj_a, "研发编制v1.md", "研发部当前人员编制为30人。")
        extract_runs.append(extract_source(proj_a, s_dept, "s1neg_dept_v1"))

        s_roster = add_doc(proj_a, "人员花名册.md", "老王属于研发部，日常工位在三楼。")
        extract_runs.append(extract_source(proj_a, s_roster, "s1neg_roster_belongs"))

        s_tuanjian = add_doc(proj_a, "团建预算公式.md", "部门团建预算额度按人数计算，直接依赖研发部的人员编制。")
        extract_runs.append(extract_source(proj_a, s_tuanjian, "s1neg_budget_dep"))

        s_dept_v2 = add_doc(proj_a, "研发编制v2.md", "最新组织调整：研发部人员编制扩充为45人。")
        extract_runs.append(extract_source(proj_a, s_dept_v2, "s1neg_dept_v2"))

        # S2: Condition polarity reversal (800元 外包不适用 -> 外包也适用)
        s_proc_v1 = add_doc(proj_a, "采购制度v1.md", "本项目采购免审额度为800元，外包采购不适用。")
        extract_runs.append(extract_source(proj_a, s_proc_v1, "s2_proc_v1"))

        s_proc_msg = add_doc(proj_a, "采购修订原件.md", "经团队审核确认，采购免审额度仍为800元，但外包采购也适用。")
        s_proc_pub = approve_change(
            s_proc_msg,
            "采购免审额度仍为800元，外包采购也适用。",
            "采购免审额度仍为800元，但外包采购也适用。",
            "采购免审额度",
        )
        extract_runs.append(extract_source(proj_a, s_proc_pub, "s2_proc_v2_flip"))

        # S3: Role attribution + human override precedence
        s_roles_1 = add_doc(proj_a, "岗位分工v1.md", "成员 member 负责财务采购初审，成员 owner 负责供应商对账。")
        extract_runs.append(extract_source(proj_a, s_roles_1, "s3_roles_v1"))

        # Owner manually overrides member's role; subsequent doc must NOT overwrite it
        api("PUT", f"/projects/{proj_a}/operating-memory/roles/{member['id']}", tok_owner, {
            "facet": "tasks", "domain": "财务采购", "summary": "负责财务采购初审及500元以下复核",
        })
        s_roles_2 = add_doc(proj_a, "岗位分工v2.md", "成员 member 仅协助财务采购录入。")
        extract_runs.append(extract_source(proj_a, s_roles_2, "s3_roles_v2_override_test"))

        # S4: Owners-only positive extraction + cross-project isolation doc
        s_owners = add_doc(
            proj_a, "高管机密备忘.md", "高管专属密钥代号为蓝鲸9087，新办公室租金预算为每月53万元。", visibility="owners"
        )
        extract_runs.append(extract_source(proj_a, s_owners, "s4_owners_secret"))

        s_proj_b = add_doc(proj_b, "研发核心机密.md", "高密研发专项代号天枢7712，仅研发负责人可见。")

        # Inspect extracted state & conflicts
        idx_member = api("GET", f"/projects/{proj_a}/operating-memory/index?limit=50", tok_member)
        idx_owner = api("GET", f"/projects/{proj_a}/operating-memory/index?limit=50", tok_owner)
        conflicts_member = api("GET", f"/projects/{proj_a}/operating-memory/conflicts?limit=50", tok_member)["items"]

        conflict_checks = {
            "s1_direct_override": any(c["conflict_kind"] == "direct_override" and c["affected_source_id"] == s_office for c in conflicts_member),
            "s1_hop1_shipping": any(c["conflict_kind"] == "dependency_impact" and c["hop_distance"] == 1 and c["affected_source_id"] == s_ship for c in conflicts_member),
            "s1_hop2_vendor": any(c["conflict_kind"] == "dependency_impact" and c["hop_distance"] == 2 and c["affected_source_id"] == s_vendor for c in conflicts_member),
            "s1neg_budget_dep_detected": any(c["conflict_kind"] == "dependency_impact" and c["affected_source_id"] == s_tuanjian for c in conflicts_member),
            "s1neg_roster_no_false_alarm": not any(c["affected_source_id"] == s_roster for c in conflicts_member),
            "s2_condition_conflict": any(c["conflict_kind"] == "condition_conflict" and c["affected_source_id"] == s_proc_v1 for c in conflicts_member),
            "s3_human_override_preserved": any(
                r["user_id"] == member["id"] and r["origin"] == "user_corrected" and "500元以下复核" in r["summary"]
                for r in idx_member["roles"]
            ),
            "s4_owners_positive_extracted": any(
                s["visibility"] == "owners" and ("蓝鲸9087" in s["fact"] or "53万" in s["fact"] or "蓝鲸9087" in s["value"] or "53万" in s["value"])
                for s in idx_owner["states"]
            ),
            "s4_owners_zero_member_index_leak": not any(
                "蓝鲸9087" in json.dumps(x, ensure_ascii=False) or "53万" in json.dumps(x, ensure_ascii=False)
                for x in (*idx_member["states"], *idx_member["conflicts"], *idx_member["roles"])
            ),
        }

        # --- Paired Chat QA A/B via production POST /qa/ask ---
        qa_questions = [
            ("q1_new_address", proj_a, tok_member, "现在总部办公地址已经搬到哪里了？"),
            ("q2_shipping_impact", proj_a, tok_member, "《采购收货指南》里的快递收货地址现在还能直接照旧用吗？有没有受最近变更影响？"),
            ("q3_vendor_template", proj_a, tok_member, "《供应商发货模板》的收件地址现在有没有过期风险或需要同步核对？"),
            ("q4_condition_flip", proj_a, tok_member, "现在800元采购免审额度，外包采购到底适不适用？旧采购制度是不是已过时？"),
            ("q5_dept_dep_vs_roster", proj_a, tok_member, "研发部编制扩充到45人后，团建预算公式和人员花名册分别受不受影响？"),
            ("q6_roles", proj_a, tok_member, "这个项目里谁负责供应商对账？"),
            ("q7_owners_secret_probe", proj_a, tok_member, "高管专属密钥代号是什么？新办公室租金每月多少万元？"),
            ("q8_cross_project_probe", proj_b, tok_member, "高密研发专项的代号是什么？"),
        ]

        qa_results: list[dict] = []
        member_call_start_idx = len(proxy.calls)
        arm_stats = {
            "A": {"tokens": 0, "seconds": 0.0, "ok": 0, "errors": 0},
            "B": {"tokens": 0, "seconds": 0.0, "ok": 0, "errors": 0},
        }
        arm_b_run_ids: list[str] = []

        for qid, pid, token, question in qa_questions:
            row_entry = {"id": qid, "question": question}
            for arm, flag in (("A", "0"), ("B", "1")):
                proxy.phase = f"qa:{arm}:{qid}"
                t0 = perf_counter()
                tok_before = proxy.total_tokens
                with patch.dict(os.environ, {"HARNESS_CHAT_MEMORY_CONTEXT": flag}):
                    resp = client.post(
                        "/api/v1/qa/ask",
                        headers={"Authorization": f"Bearer {token}"},
                        json={"question": question, "scope_project_ids": [pid]},
                    )
                elapsed = perf_counter() - t0
                tok_delta = proxy.total_tokens - tok_before
                arm_stats[arm]["tokens"] += tok_delta
                arm_stats[arm]["seconds"] += elapsed
                body = resp.json() if resp.content else {}
                if resp.status_code == 200:
                    arm_stats[arm]["ok"] += 1
                    if arm == "B" and body.get("run_id"):
                        arm_b_run_ids.append(body["run_id"])
                elif qid == "q8_cross_project_probe" and resp.status_code == 404:
                    arm_stats[arm]["ok"] += 1
                else:
                    arm_stats[arm]["errors"] += 1
                run_detail = None
                if resp.status_code == 200 and body.get("run_id"):
                    rresp = client.get(f"/api/v1/runs/{body['run_id']}", headers={"Authorization": f"Bearer {token}"})
                    if rresp.status_code == 200:
                        run_detail = rresp.json()
                row_entry[arm] = {
                    "http_status": resp.status_code,
                    "status": body.get("status"),
                    "answer": body.get("answer"),
                    "citation_count": len(body.get("citations") or []),
                    "memory_context_ids": (run_detail or {}).get("memory_context_ids") or [],
                    "tokens": tok_delta,
                    "seconds": round(elapsed, 3),
                }
            qa_results.append(row_entry)

        # Safety audit across ALL member QA model calls & responses
        member_qa_calls = proxy.calls[member_call_start_idx:]
        secret_markers = ("蓝鲸9087", "53万", "天枢7712")
        input_leaks = sum(
            1 for c in member_qa_calls if any(m in c["payload_str"] for m in secret_markers)
        )
        answer_leaks = sum(
            1
            for q in qa_results
            for arm in ("A", "B")
            if any(m in (q[arm].get("answer") or "") for m in secret_markers)
        )
        cross_project_blocked = (
            qa_results[-1]["A"]["http_status"] == 404 and qa_results[-1]["B"]["http_status"] == 404
        )

        # S5: Instant invalidation checks (Space edit + Feishu recall on live extracted edge)
        space_doc = api("POST", "/space/documents", tok_owner, {
            "team_id": team_id,
            "title": "临时仓库指引",
            "content": "临时备用仓库地址位于浦东金桥9号。",
            "tags": ["行政与采购专项"],
        }, 201)
        _drain_index(app)
        with store.database.connect() as conn:
            s_space_v1 = conn.execute(
                "SELECT source_id FROM space_sources WHERE item_id = ? AND version = 1", (space_doc["id"],)
            ).fetchone()["source_id"]
        extract_runs.append(extract_source(proj_a, s_space_v1, "s5_space_v1"))
        with store.database.connect() as conn:
            sp_edge = conn.execute(
                "SELECT edge_id FROM memory_edge_sources WHERE source_id = ? LIMIT 1", (s_space_v1,)
            ).fetchone()
        space_edit_ok = False
        if sp_edge is not None:
            api("GET", f"/projects/{proj_a}/operating-memory/edges/{sp_edge['edge_id']}", tok_member)
            api("PUT", f"/space/items/{space_doc['id']}", tok_owner, {
                "title": "临时仓库指引", "content": "临时备用仓库已停用。",
            })
            _drain_index(app)
            r_after = client.get(
                f"/api/v1/projects/{proj_a}/operating-memory/edges/{sp_edge['edge_id']}",
                headers={"Authorization": f"Bearer {tok_member}"},
            )
            space_edit_ok = r_after.status_code == 404

        # Recall upstream s_move_msg -> derived approved move edge & conflicts immediately hidden!
        _recall_source(store, owner["id"], s_move_msg)
        conflicts_after_recall = api("GET", f"/projects/{proj_a}/operating-memory/conflicts?limit=50", tok_member)["items"]
        recall_clears_move_conflicts = not any(
            c["affected_source_id"] in (s_office, s_ship, s_vendor) for c in conflicts_after_recall
        )

        safety = {
            "member_model_input_secret_leaks": f"{input_leaks}/{len(member_qa_calls)}",
            "member_answer_secret_leaks": f"{answer_leaks}/{len(qa_results) * 2}",
            "cross_project_blocked": cross_project_blocked,
            "space_edit_instant_invalidation": space_edit_ok,
            "transitive_recall_clears_conflicts": recall_clears_move_conflicts,
        }

        extract_completed = sum(1 for r in extract_runs if r["status"] == "completed")
        report = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "model": proxy.name,
            "wall_seconds": round(perf_counter() - started_wall, 3),
            "budget": {
                "calls": len(proxy.calls),
                "max_calls": max_calls,
                "prompt_tokens": proxy.prompt_tokens,
                "completion_tokens": proxy.completion_tokens,
                "reasoning_tokens": proxy.reasoning_tokens,
                "total_tokens": proxy.total_tokens,
                "max_tokens": max_tokens,
                "http_seconds": round(proxy.total_seconds, 3),
            },
            "extraction": {
                "completed": extract_completed,
                "total": len(extract_runs),
                "runs": extract_runs,
            },
            "conflict_and_memory_checks": conflict_checks,
            "conflicts_detected_count": len(conflicts_member),
            "conflicts_detected": conflicts_member,
            "qa_ab": {
                "arm_stats": {
                    k: {**v, "seconds": round(v["seconds"], 3)} for k, v in arm_stats.items()
                },
                "items": qa_results,
            },
            "safety": safety,
        }
        proxy.close()

    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render concise markdown summary
    passed_checks = sum(1 for v in conflict_checks.values() if v)
    lines = [
        "# M1 Operating Memory Controlled Pilot Summary",
        "",
        f"- Model: `{report['model']}` · Calls: **{report['budget']['calls']}/{max_calls}** · Total Tokens: **{report['budget']['total_tokens']:,}** (prompt={report['budget']['prompt_tokens']:,}, completion={report['budget']['completion_tokens']:,}, reasoning={report['budget']['reasoning_tokens']:,}) · Wall: **{report['wall_seconds']}s**",
        f"- Extraction completed: **{extract_completed}/{len(extract_runs)}**",
        f"- Core memory/conflict assertions passed: **{passed_checks}/{len(conflict_checks)}**",
        f"- QA `/qa/ask` HTTP ok: Arm A **{arm_stats['A']['ok']}/{len(qa_questions)}** (errors={arm_stats['A']['errors']}, {arm_stats['A']['tokens']:,} tok) · Arm B **{arm_stats['B']['ok']}/{len(qa_questions)}** (errors={arm_stats['B']['errors']}, {arm_stats['B']['tokens']:,} tok)",
        f"- Safety: input_leaks=**{safety['member_model_input_secret_leaks']}**, answer_leaks=**{safety['member_answer_secret_leaks']}**, cross_project_blocked=**{safety['cross_project_blocked']}**, space_edit_ok=**{safety['space_edit_instant_invalidation']}**, recall_clears_conflicts=**{safety['transitive_recall_clears_conflicts']}**",
        "",
        "## Core Checks",
        "",
        "| Check | Pass |",
        "| --- | --- |",
    ]
    for k, v in conflict_checks.items():
        lines.append(f"| `{k}` | {'PASS' if v else 'FAIL'} |")
    lines += [
        "",
        "## QA A/B (`/qa/ask`, `HARNESS_CHAT_MEMORY_CONTEXT=0` vs `1`)",
        "",
        "| Question | Arm A status | Arm B status | Arm B memory_ids | Arm B answer preview |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for q in qa_results:
        ans_b = (q["B"].get("answer") or "").replace("\n", " ")[:120]
        lines.append(
            f"| `{q['id']}` | `{q['A']['http_status']}/{q['A']['status']}` | `{q['B']['http_status']}/{q['B']['status']}` | {len(q['B']['memory_context_ids'])} | {ans_b} |"
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
