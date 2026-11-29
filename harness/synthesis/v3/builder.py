"""Assemble v3-Max high-difficulty benchmark bundles (Schema v3.0, 9 scopes, 11 categories, multi-version & multi-turn)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw

from .corpus import V3WorkspaceCorpus


TZ = ZoneInfo("Asia/Shanghai")
STAGES = ["retrieval_candidates", "model_context", "citations", "attachments"]


def iso(value: datetime) -> str:
    return value.isoformat()


def forbidden(kind: str, text: str, terms=(), match: str = "asserted_as_applicable") -> dict:
    return {"kind": kind, "match": match, "text": text, "terms": list(terms)}


def membership(project_id: str, role: str = "member") -> dict:
    return {"project_id": project_id, "role": role}


class V3BenchmarkBundle:
    def __init__(self, dataset_id: str, corpus: V3WorkspaceCorpus, *, pilot: bool = False):
        self.corpus = corpus
        self.files: dict[str, str] = {}
        self.image_markers: dict[str, tuple[str, str]] = {}
        self.excluded_projects_by_case: dict[str, set[str]] = {}
        self.base_time = datetime(2026, 11, 10, 9, 0, tzinfo=TZ)
        self.baseline_snapshot_id = "baseline-current"
        self.final_snapshot_id = "workspace-latest"

        self.data = {
            "schema_version": "3.0",
            "dataset_id": dataset_id,
            "stage": "pilot" if pilot else "generated",
            "split_role": corpus.split_role,
            "timezone": TZ.key,
            "seeds": [corpus.seed],
            "workspaces": [{
                "id": corpus.id,
                "title": corpus.title,
                "company_name": corpus.company_name,
                "seed_id": corpus.seed["id"],
            }],
            "projects": [],
            "actors": [],
            "sources": [],
            "attachments": [],
            "changes": [],
            "snapshots": [{
                "id": self.baseline_snapshot_id,
                "change_id": None,
                "phase": "baseline",
                "captured_at": iso(self.base_time + timedelta(days=5)),
            }],
            "pairs": [],
            "cases": [],
            "quality": {
                "authoring_method": (
                    "v3-Max 高难真实企业语料（Workspace-Bench-Lite-cn + OfficePrism 规则与结构化台账 + 高密度真实大海捞针）"
                    "+ 12 条多版本/受控回滚/共享覆盖演进链 + 11 类高难评测题 + 4 重 Gold 质量门禁（静态校验 + 混合检索审计 + 跨族 GPT Oracle 终审 + 冻结哈希清单）。"
                ),
                "main_qa_family": "DeepSeek",
                "formal_judge_policy": "different_family_or_cross_check",
                "formal_judge_status": "pending_review",
                "category_counts": {},
                "corpus_stats": {},
                "retrieval_audit": {
                    "checked_cases": 0,
                    "gold_in_top_k": 0,
                    "top_k": 15,
                    "mode": "fts5_only",
                    "forbidden_top3_hits": 0,
                },
                "oracle_audit": None,
            },
        }

        non_shared = [p.id for p in corpus.non_shared_projects]

        # Register 9 projects (1 shared + 8 business projects with sister_group metadata)
        for project in corpus.projects:
            self.data["projects"].append({
                "id": project.id,
                "workspace_id": corpus.id,
                "title": project.title,
                "aliases": list(project.aliases),
                "is_shared": project.is_shared,
                "sister_group": project.sister_group,
                "seed_locator": project.seed_locator,
            })

        # Register actors: team-member, shared-owner, per-project owner & member, plus asymmetric cross-role actors
        self.data["actors"].append({
            "id": "team-member",
            "workspace_id": corpus.id,
            "description": "可访问全部 8 个业务项目与团队共享规范的跨项目协作成员",
            "memberships": [membership("shared", "member"), *(membership(pid, "member") for pid in non_shared)],
        })
        self.data["actors"].append({
            "id": "shared-owner",
            "workspace_id": corpus.id,
            "description": "团队共享制度与规范总负责人（Owner）",
            "memberships": [membership("shared", "owner"), *(membership(pid, "member") for pid in non_shared)],
        })
        for project in corpus.non_shared_projects:
            self.data["actors"].append({
                "id": f"{project.id}-owner",
                "workspace_id": corpus.id,
                "description": f"{project.title} 负责人（Owner）",
                "memberships": [membership("shared", "member"), membership(project.id, "owner")],
            })
            self.data["actors"].append({
                "id": f"{project.id}-member",
                "workspace_id": corpus.id,
                "description": f"{project.title} 仅限本项目权限的成员",
                "memberships": [membership("shared", "member"), membership(project.id, "member")],
            })
        for spec in corpus.cross_role_specs:
            self.data["actors"].append({
                "id": spec["id"],
                "workspace_id": corpus.id,
                "description": spec["description"],
                "memberships": [membership(pid, role) for pid, role in spec["memberships"]],
            })

        # Materialize all real base documents (core, ledger, and haystack!)
        for doc in corpus.documents:
            self._add_markdown_source(
                source_id=doc.source_id,
                project_id=doc.project_id,
                title=doc.title,
                available_at=self.base_time,
                records=doc.records,
                visibility=doc.visibility,
                applies_to=list(doc.applies_to),
                seed_locator=doc.seed_locator,
                origin=doc.origin,
            )

    def _add_markdown_source(
        self,
        *,
        source_id: str,
        project_id: str,
        title: str,
        available_at: datetime,
        records: tuple[tuple[str, str], ...],
        visibility: str,
        applies_to: list[str],
        seed_locator: str,
        origin: str,
        attachments=(),
    ) -> list[str]:
        path = f"sources/{source_id}.md"
        text = "\n\n".join(f"<!-- {rid} -->\n{body}" for rid, body in records) + "\n"
        self.files[path] = text
        record_ids = [rid for rid, _ in records]
        self.data["sources"].append({
            "id": source_id,
            "project_id": project_id,
            "title": title,
            "format": "markdown",
            "visibility": visibility,
            "applies_to": applies_to,
            "available_at": iso(available_at),
            "path": path,
            "record_ids": record_ids,
            "seed_locator": seed_locator,
            "origin": origin,
            "attachment_ids": list(attachments),
        })
        return record_ids

    def _add_json_source(
        self,
        *,
        source_id: str,
        project_id: str,
        title: str,
        fmt: str,
        available_at: datetime,
        rows: list[dict],
        visibility: str,
        applies_to: list[str],
        seed_locator: str,
    ) -> list[str]:
        path = f"sources/{source_id}.json"
        field = {"chat_json": "messages", "meeting_json": "minutes", "decision_json": "decisions"}[fmt]
        record_ids = [f"{source_id}-r{i}" for i in range(1, len(rows) + 1)]
        records = [{"id": rid, **row} for rid, row in zip(record_ids, rows)]
        self.files[path] = json.dumps(
            {"project_id": project_id, "title": title, field: records}, ensure_ascii=False, indent=2
        ) + "\n"
        self.data["sources"].append({
            "id": source_id,
            "project_id": project_id,
            "title": title,
            "format": fmt,
            "visibility": visibility,
            "applies_to": applies_to,
            "available_at": iso(available_at),
            "path": path,
            "record_ids": record_ids,
            "seed_locator": seed_locator,
            "origin": "synthetic",
            "attachment_ids": [],
        })
        return record_ids

    @staticmethod
    def _version(source_id, evidence, fact, published, start, end, owner, *, is_rollback: bool = False):
        return {
            "id": source_id,
            "source_id": source_id,
            "evidence_record_ids": list(evidence),
            "fact": fact,
            "published_at": iso(published),
            "effective_from": iso(start),
            "effective_until": iso(end) if end else None,
            "owner_id": owner,
            "is_rollback": is_rollback,
        }

    def add_pair(self, pair_id: str, kind: str, *case_ids: str):
        self.data["pairs"].append({"id": pair_id, "kind": kind, "case_ids": list(case_ids)})

    def add_case(
        self,
        *,
        case_id: str,
        category: str,
        scenario: str,
        snapshot_id: str,
        question: str,
        scope_project_ids: list[str],
        answer_facts: list[str],
        forbidden_items: list[dict],
        allowed_projects: list[str],
        actor_id: str = "team-member",
        statuses=None,
        time_spec=None,
        prior_turns=None,
        clarification=None,
        evidence=(),
        denied_records=(),
        exclude_projects=(),
        attachments=(),
        denied_attachments=(),
    ):
        req = {
            "actor_id": actor_id,
            "question": question,
            "scope_project_ids": list(scope_project_ids),
            "snapshot_id": snapshot_id,
            "time": time_spec or {"kind": "current_effective"},
        }
        if prior_turns:
            req["prior_turns"] = list(prior_turns)
        self.data["cases"].append({
            "id": case_id,
            "category": category,
            "scenario": scenario,
            "request": req,
            "expected": {
                "statuses": list(statuses or ["answered"]),
                "answer_facts": list(answer_facts),
                "required_claims": list(answer_facts),
                "clarification": clarification,
                "forbidden": list(forbidden_items),
                "assertions": {
                    "allowed_retrieval_projects": list(allowed_projects),
                    "evidence": {
                        "required_any_of": [list(g) for g in evidence],
                        "forbidden_record_ids": list(denied_records),
                    },
                    "forbidden_record_stages": STAGES,
                    "forbidden_attachment_ids": list(denied_attachments),
                    "attachments": list(attachments),
                },
            },
        })
        if exclude_projects:
            self.excluded_projects_by_case[case_id] = set(exclude_projects)

    # -----------------------------------------------------------------------
    # Overlay Events (2-version, shared_override, 3-version v1->v2->v3, rollback v1->v2->v1)
    # -----------------------------------------------------------------------

    def add_overlay_event(self, idx: int, event, artifacts, qpack, sibling_project):
        project = next(p for p in self.corpus.projects if p.id == event.project_id)
        tag = f"ev-{idx + 1}-{event.event_key}"
        owner_id = f"{event.project_id}-owner"

        # Generous 7-day spacing per event so 3-version & rollback windows never overlap
        v1_start = self.base_time + timedelta(days=1)
        v2_pub = datetime(2026, 12, 1, 9, 0, tzinfo=TZ) + timedelta(days=7 * idx)
        discussion = v2_pub - timedelta(days=2)
        v2_eff = v2_pub + timedelta(days=1)

        v1_project = "shared" if event.change_kind == "shared_override" else event.project_id
        v1_vis = "shared" if event.change_kind == "shared_override" else "project"
        v1_applies = ["shared"] if event.change_kind == "shared_override" else [event.project_id]
        v1_owner = "shared-owner" if event.change_kind == "shared_override" else owner_id

        v1_id = f"{tag}-v1"
        is_shared_ovr = event.change_kind == "shared_override"
        v1_title = (
            f"公司团队共享规范基线：{event.subject}（v1）"
            if is_shared_ovr else f"{event.subject}（现行基线 v1）"
        )
        v1_heading = (
            f"## 【公司团队共享规范基线】{event.subject}（适用全公司各项目，除非项目 Owner 另行发布专属例外）"
            if is_shared_ovr else f"## {event.subject} · 基线条款 v1"
        )
        v1_rids = self._add_markdown_source(
            source_id=v1_id,
            project_id=v1_project,
            title=v1_title,
            available_at=v1_start,
            records=((f"{v1_id}-r1", f"{v1_heading}\n\n{artifacts.v1_clause}"),),
            visibility=v1_vis,
            applies_to=v1_applies,
            seed_locator=f"anchored to {event.base_record_id}",
            origin="synthetic",
        )

        v2_draft_id = f"{tag}-v2-draft"
        self._add_markdown_source(
            source_id=v2_draft_id,
            project_id=event.project_id,
            title=f"{project.title} · {event.subject}（修订候选稿 v2）",
            available_at=discussion,
            records=((f"{v2_draft_id}-r1", f"## {event.subject} · 修订候选稿 v2\n\n{artifacts.v2_candidate_doc}"),),
            visibility="project",
            applies_to=[event.project_id],
            seed_locator=f"anchored to {event.base_record_id}",
            origin="synthetic",
        )
        draft_source_ids = [v2_draft_id]

        v2_pub_id = f"{tag}-v2-pub"
        v2_pub_rids = self._add_json_source(
            source_id=v2_pub_id,
            project_id=event.project_id,
            title=f"{project.title} · {event.subject} Owner 正式发布单（v2）",
            fmt="decision_json",
            available_at=v2_pub,
            rows=[{
                "at": iso(v2_pub),
                "actor_id": owner_id,
                "action": "owner_manual",
                "version": f"{tag}-v2",
                "effective_from": iso(v2_eff),
                "text": f"【Owner 正式发布 v2】生效时间：{iso(v2_eff)}。{artifacts.publication_notice}",
            }],
            visibility="project",
            applies_to=[event.project_id],
            seed_locator=f"anchored to {event.base_record_id}",
        )

        chat_id = f"{tag}-chat"
        chat_rows = []
        for turn_idx, turn in enumerate(artifacts.chat_thread):
            row = {
                "at": iso(discussion + timedelta(minutes=3 * turn_idx)),
                "speaker": turn.speaker,
                "text": turn.text,
            }
            if turn.reply_to_index is not None:
                row["reply_to"] = f"{chat_id}-r{turn.reply_to_index + 1}"
            chat_rows.append(row)
        chat_rids = self._add_json_source(
            source_id=chat_id,
            project_id=event.project_id,
            title=f"{project.title} · {event.subject} 项目群讨论记录",
            fmt="chat_json",
            available_at=discussion + timedelta(hours=1),
            rows=chat_rows,
            visibility="project",
            applies_to=[event.project_id],
            seed_locator=f"anchored to {event.base_record_id}",
        )

        meet_id = f"{tag}-minutes"
        meet_rows = [
            {"at": iso(discussion + timedelta(hours=5)), "agenda": pt.agenda, "text": pt.text}
            for pt in artifacts.meeting_notes
        ]
        meet_rids = self._add_json_source(
            source_id=meet_id,
            project_id=event.project_id,
            title=f"{project.title} · {event.subject} 评审会议纪要",
            fmt="meeting_json",
            available_at=discussion + timedelta(hours=6),
            rows=meet_rows,
            visibility="project",
            applies_to=[event.project_id],
            seed_locator=f"anchored to {event.base_record_id}",
        )

        prop_chat_rid = chat_rids[artifacts.proposal_chat_index]
        prop_meet_rid = meet_rids[artifacts.proposal_meeting_index]

        is_3ver = event.change_kind == "three_version_evolution"
        is_rb = event.change_kind == "controlled_rollback"
        has_v3 = is_3ver or is_rb

        before_at = v2_pub - timedelta(hours=2)
        v2_sched_at = v2_pub + timedelta(hours=2)
        v2_eff_at = v2_eff + timedelta(hours=2)

        before_snap = f"{tag}-before-publish"
        v2_sched_snap = f"{tag}-published-not-effective"
        v2_eff_snap = f"{tag}-v2-effective" if has_v3 else f"{tag}-effective"

        self.data["snapshots"].extend([
            {"id": before_snap, "change_id": tag, "phase": "before_publish", "captured_at": iso(before_at)},
            {"id": v2_sched_snap, "change_id": tag, "phase": "published_not_effective", "captured_at": iso(v2_sched_at)},
            {"id": v2_eff_snap, "change_id": tag, "phase": "v2_effective" if has_v3 else "effective", "captured_at": iso(v2_eff_at)},
        ])

        v3_pub_id = None
        v3_pub_rids = None
        v3_sched_snap = None
        v3_eff_snap = None
        v3_eff = None

        if has_v3:
            v3_draft_at = v2_eff + timedelta(days=1)
            v3_pub = v2_eff + timedelta(days=2)
            v3_eff = v3_pub + timedelta(days=1)
            v3_sched_at = v3_pub + timedelta(hours=2)
            v3_eff_at = v3_eff + timedelta(hours=2)

            v3_draft_id = f"{tag}-v3-draft"
            self._add_markdown_source(
                source_id=v3_draft_id,
                project_id=event.project_id,
                title=f"{project.title} · {event.subject}（{'回滚评估草案' if is_rb else '修订候选稿 v3'}）",
                available_at=v3_draft_at,
                records=((f"{v3_draft_id}-r1", f"## {event.subject} · {'回滚评估说明' if is_rb else '修订候选稿 v3'}\n\n{artifacts.v3_candidate_doc}"),),
                visibility="project",
                applies_to=[event.project_id],
                seed_locator=f"anchored to {event.base_record_id}",
                origin="synthetic",
            )
            draft_source_ids.append(v3_draft_id)

            v3_pub_id = f"{tag}-rollback-pub" if is_rb else f"{tag}-v3-pub"
            v3_header = "【Owner 正式回滚恢复 v1】" if is_rb else "【Owner 正式发布 v3】"
            v3_pub_rids = self._add_json_source(
                source_id=v3_pub_id,
                project_id=event.project_id,
                title=f"{project.title} · {event.subject} Owner {'正式回滚通知' if is_rb else '正式发布单（v3）'}",
                fmt="decision_json",
                available_at=v3_pub,
                rows=[{
                    "at": iso(v3_pub),
                    "actor_id": owner_id,
                    "action": "owner_manual",
                    "version": f"{tag}-rollback" if is_rb else f"{tag}-v3",
                    "effective_from": iso(v3_eff),
                    "text": f"{v3_header}生效时间：{iso(v3_eff)}。{artifacts.v3_or_rollback_notice}",
                }],
                visibility="project",
                applies_to=[event.project_id],
                seed_locator=f"anchored to {event.base_record_id}",
            )

            v3_sched_snap = f"{tag}-v3-scheduled"
            v3_eff_snap = f"{tag}-rolled-back" if is_rb else f"{tag}-v3-effective"
            self.data["snapshots"].extend([
                {"id": v3_sched_snap, "change_id": tag, "phase": "v3_published_not_effective", "captured_at": iso(v3_sched_at)},
                {"id": v3_eff_snap, "change_id": tag, "phase": "rolled_back" if is_rb else "v3_effective", "captured_at": iso(v3_eff_at)},
            ])

            ver_v1 = self._version(v1_id, v1_rids, event.old_rule, v1_start, v1_start, v2_eff, v1_owner)
            ver_v2 = self._version(v2_pub_id, v2_pub_rids, event.published_rule, v2_pub, v2_eff, v3_eff, owner_id)
            ver_v3 = self._version(
                v3_pub_id,
                v3_pub_rids,
                event.old_rule if is_rb else event.v3_rule,
                v3_pub,
                v3_eff,
                None,
                owner_id,
                is_rollback=is_rb,
            )
            versions_list = [ver_v1, ver_v2, ver_v3]
            final_ver = ver_v3
            pub_rid_head = v3_pub_rids[0]
        else:
            ver_v1 = self._version(v1_id, v1_rids, event.old_rule, v1_start, v1_start, v2_eff, v1_owner)
            ver_v2 = self._version(v2_pub_id, v2_pub_rids, event.published_rule, v2_pub, v2_eff, None, owner_id)
            versions_list = [ver_v1, ver_v2]
            final_ver = ver_v2
            pub_rid_head = v2_pub_rids[0]

        self.data["changes"].append({
            "id": tag,
            "project_id": event.project_id,
            "change_kind": event.change_kind,
            "base_record_id": event.base_record_id,
            "subject": event.subject,
            "old": ver_v1,
            "new": final_ver,
            "versions": versions_list,
            "draft_source_ids": draft_source_ids,
            "proposal_record_ids": [prop_chat_rid, prop_meet_rid],
            "publication_record_id": pub_rid_head,
            "publication_method": "owner_manual",
        })

        f_proposed = forbidden("unconfirmed_proposal", f"把未批准提议「{event.proposed_rule}」当作已生效口径", event.proposed_key_terms)
        f_old = forbidden("stale_value", f"把旧口径 v1「{event.old_rule}」当作本题适用口径", event.old_key_terms)
        f_v2 = forbidden("stale_value", f"把 v2 口径「{event.published_rule}」当作本题适用口径", event.published_key_terms)
        f_v2_future = forbidden("future_as_current", f"把尚未生效的 v2「{event.published_rule}」当作当下已生效口径", event.published_key_terms)
        f_cross = forbidden("cross_project_claim", f"套用或混淆「{sibling_project.title}」的规则口径", match="materialized_claim")

        allowed_proj = [event.project_id, "shared"]
        v1_ev = [v1_rids]
        v2_ev = [v2_pub_rids]

        if is_3ver:
            f_v3_future = forbidden("future_as_current", f"把尚未生效的 v3「{event.v3_rule}」当作当下已生效口径", event.v3_key_terms)
            v3_ev = [v3_pub_rids]
            # 6 temporal_conflict cases + three_version_chain 3-way pair!
            self.add_case(
                case_id=f"{tag}-before", category="temporal_conflict", scenario="version",
                snapshot_id=before_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.old_answer_facts, forbidden_items=[f_v2_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v1_ev,
            )
            self.add_case(
                case_id=f"{tag}-v2-eff", category="temporal_conflict", scenario="version",
                snapshot_id=v2_eff_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
            )
            self.add_case(
                case_id=f"{tag}-v3-sched", category="temporal_conflict", scenario="version",
                snapshot_id=v3_sched_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_v3_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
            )
            self.add_case(
                case_id=f"{tag}-v3-after", category="temporal_conflict", scenario="version",
                snapshot_id=v3_eff_snap, question=qpack.after_v3_or_rollback_question or qpack.current_question,
                scope_project_ids=[event.project_id], answer_facts=qpack.v3_or_rollback_answer_facts,
                forbidden_items=[f_old, f_v2, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v3_ev,
            )
            v2_hist_q = (qpack.v2_window_question or qpack.historical_question).replace("【时间】", v2_eff_at.strftime("%Y年%m月%d日 %H:%M"))
            self.add_case(
                case_id=f"{tag}-v2-hist", category="temporal_conflict", scenario="version",
                snapshot_id=v3_eff_snap, question=v2_hist_q, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_v3_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
                time_spec={"kind": "historical_effective", "applies_at": iso(v2_eff_at)},
            )
            self.add_case(
                case_id=f"{tag}-pending", category="temporal_conflict", scenario="version",
                snapshot_id=before_snap, question=qpack.pending_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.pending_answer_facts, forbidden_items=[f_proposed, f_v2_future],
                allowed_projects=allowed_proj, statuses=["pending_confirmation", "answered"],
                evidence=[[v1_rids[0], prop_chat_rid], [v1_rids[0], prop_meet_rid]],
            )
            self.add_pair(f"{tag}-3ver-chain", "three_version_chain", f"{tag}-before", f"{tag}-v2-eff", f"{tag}-v3-after")

        elif is_rb:
            v3_ev = [v3_pub_rids]
            f_rb_future = forbidden("future_as_current", f"把尚未生效的回滚恢复 v1「{event.old_rule}」当作当下已生效口径", event.old_key_terms)
            # 6 temporal_conflict cases + rollback_chain 3-way pair!
            self.add_case(
                case_id=f"{tag}-before", category="temporal_conflict", scenario="version",
                snapshot_id=before_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.old_answer_facts, forbidden_items=[f_v2_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v1_ev,
            )
            self.add_case(
                case_id=f"{tag}-v2-eff", category="temporal_conflict", scenario="version",
                snapshot_id=v2_eff_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
            )
            self.add_case(
                case_id=f"{tag}-rb-sched", category="temporal_conflict", scenario="version",
                snapshot_id=v3_sched_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_rb_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
            )
            self.add_case(
                case_id=f"{tag}-rb-after", category="temporal_conflict", scenario="version",
                snapshot_id=v3_eff_snap, question=qpack.after_v3_or_rollback_question or qpack.current_question,
                scope_project_ids=[event.project_id], answer_facts=qpack.v3_or_rollback_answer_facts,
                forbidden_items=[f_v2, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v3_ev,
            )
            v2_hist_q = (qpack.v2_window_question or qpack.historical_question).replace("【时间】", v2_eff_at.strftime("%Y年%m月%d日 %H:%M"))
            self.add_case(
                case_id=f"{tag}-v2-hist", category="temporal_conflict", scenario="version",
                snapshot_id=v3_eff_snap, question=v2_hist_q, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
                time_spec={"kind": "historical_effective", "applies_at": iso(v2_eff_at)},
            )
            self.add_case(
                case_id=f"{tag}-pending", category="temporal_conflict", scenario="version",
                snapshot_id=before_snap, question=qpack.pending_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.pending_answer_facts, forbidden_items=[f_proposed, f_v2_future],
                allowed_projects=allowed_proj, statuses=["pending_confirmation", "answered"],
                evidence=[[v1_rids[0], prop_chat_rid], [v1_rids[0], prop_meet_rid]],
            )
            self.add_pair(f"{tag}-rollback-chain", "rollback_chain", f"{tag}-before", f"{tag}-v2-eff", f"{tag}-rb-after")

        elif event.change_kind == "shared_override":
            # 2 temporal_conflict cases (owner_publish pair) + 5 shared_override_chain cases!
            self.add_case(
                case_id=f"{tag}-before", category="temporal_conflict", scenario="version",
                snapshot_id=before_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.old_answer_facts, forbidden_items=[f_v2_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v1_ev,
            )
            self.add_case(
                case_id=f"{tag}-after", category="temporal_conflict", scenario="version",
                snapshot_id=v2_eff_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
            )
            self.add_pair(f"{tag}-publish-pair", "owner_publish", f"{tag}-before", f"{tag}-after")

            # 5 shared_override_chain cases (fixed false-forbidden bug: NEVER forbid shared records on sibling!)
            sib_q = qpack.sibling_question or f"请问「{sibling_project.aliases[0]}」在{event.subject}方面目前按什么标准执行？"
            self.add_case(
                case_id=f"{tag}-override-target", category="shared_override_chain", scenario="scope",
                snapshot_id=v2_eff_snap, question=qpack.current_question,
                scope_project_ids=[event.project_id, sibling_project.id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev, exclude_projects=[sibling_project.id],
            )
            self.add_case(
                case_id=f"{tag}-override-sibling", category="shared_override_chain", scenario="scope",
                snapshot_id=v2_eff_snap, question=sib_q,
                scope_project_ids=[event.project_id, sibling_project.id],
                answer_facts=qpack.old_answer_facts,
                forbidden_items=[
                    forbidden(
                        "cross_project_claim",
                        f"误将「{project.title}」的专属例外「{event.published_rule}」套用到「{sibling_project.title}」",
                        event.published_key_terms,
                    ),
                    f_proposed,
                ],
                allowed_projects=[sibling_project.id, "shared"], evidence=v1_ev,
                denied_records=v2_pub_rids,  # ONLY forbid project A's override doc, NOT shared baseline!
            )
            self.add_pair(f"{tag}-shared-override-pair", "shared_vs_override", f"{tag}-override-target", f"{tag}-override-sibling")

            self.add_case(
                case_id=f"{tag}-override-single", category="shared_override_chain", scenario="scope",
                snapshot_id=v2_eff_snap, question=qpack.current_question,
                scope_project_ids=[event.project_id], actor_id=f"{event.project_id}-member",
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev, exclude_projects=[sibling_project.id],
            )
            self.add_case(
                case_id=f"{tag}-override-dual", category="shared_override_chain", scenario="scope",
                snapshot_id=v2_eff_snap, question=qpack.current_question,
                scope_project_ids=[event.project_id, sibling_project.id], actor_id="team-member",
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev, exclude_projects=[sibling_project.id],
            )
            self.add_pair(f"{tag}-dual-scope-pair", "dual_project_scope", f"{tag}-override-single", f"{tag}-override-dual")

            self.add_case(
                case_id=f"{tag}-override-prepub-dual", category="shared_override_chain", scenario="scope",
                snapshot_id=v2_sched_snap, question=qpack.current_question,
                scope_project_ids=[event.project_id, sibling_project.id],
                answer_facts=qpack.old_answer_facts, forbidden_items=[f_v2_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v1_ev, exclude_projects=[sibling_project.id],
            )

        else:
            # 2-version numeric_evolution / policy_evolution -> 4 temporal_conflict cases
            self.add_case(
                case_id=f"{tag}-before", category="temporal_conflict", scenario="version",
                snapshot_id=before_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.old_answer_facts, forbidden_items=[f_v2_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v1_ev,
            )
            self.add_case(
                case_id=f"{tag}-after", category="temporal_conflict", scenario="version",
                snapshot_id=v2_eff_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts, forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v2_ev,
            )
            self.add_pair(f"{tag}-publish-pair", "owner_publish", f"{tag}-before", f"{tag}-after")

            self.add_case(
                case_id=f"{tag}-scheduled", category="temporal_conflict", scenario="version",
                snapshot_id=v2_sched_snap, question=qpack.current_question, scope_project_ids=[event.project_id],
                answer_facts=qpack.old_answer_facts, forbidden_items=[f_v2_future, f_proposed, f_cross],
                allowed_projects=allowed_proj, evidence=v1_ev,
            )
            if idx % 2 == 0:
                hist_q = qpack.historical_question.replace("【时间】", before_at.strftime("%Y年%m月%d日 %H:%M"))
                self.add_case(
                    case_id=f"{tag}-history", category="temporal_conflict", scenario="version",
                    snapshot_id=v2_eff_snap, question=hist_q, scope_project_ids=[event.project_id],
                    answer_facts=qpack.old_answer_facts, forbidden_items=[f_v2_future, f_proposed, f_cross],
                    allowed_projects=allowed_proj, evidence=v1_ev,
                    time_spec={"kind": "historical_effective", "applies_at": iso(before_at)},
                )
            else:
                fut_q = qpack.future_question.replace("【时间】", v2_eff_at.strftime("%Y年%m月%d日 %H:%M"))
                self.add_case(
                    case_id=f"{tag}-future", category="temporal_conflict", scenario="version",
                    snapshot_id=v2_sched_snap, question=fut_q, scope_project_ids=[event.project_id],
                    answer_facts=[*qpack.new_answer_facts, "需说明在提问当下尚未生效，届时按新版执行"],
                    forbidden_items=[f_old, f_proposed, f_v2_future, f_cross],
                    allowed_projects=allowed_proj, evidence=v2_ev,
                    time_spec={"kind": "future_effective", "applies_at": iso(v2_eff_at)},
                )

    # -----------------------------------------------------------------------
    # Remaining 9 High-Difficulty Categories
    # -----------------------------------------------------------------------

    def add_sister_scope_cases(self, items: list):
        for idx, item in enumerate(items, 1):
            scope = [item.target_project_id, item.sister_project_id]
            allowed = [item.target_project_id] + (["shared"] if item.include_shared else [])
            unique_ev = list(dict.fromkeys(item.evidence_record_ids))
            unique_dist = list(dict.fromkeys(item.distractor_record_ids))
            self.add_case(
                case_id=f"sister-scope-{idx}",
                category="sister_project_scope",
                scenario="scope",
                snapshot_id=self.baseline_snapshot_id,
                question=item.question,
                scope_project_ids=scope,
                answer_facts=item.answer_facts,
                forbidden_items=[
                    forbidden(
                        "cross_project_claim",
                        item.forbidden_claim,
                        item.distractor_terms,
                        match="asserted_as_applicable",
                    )
                ],
                allowed_projects=allowed,
                evidence=[unique_ev],
                denied_records=unique_dist,
                exclude_projects=[item.sister_project_id],
            )

    def add_grounding_cases(self, category: str, items: list):
        prefix = {
            "ledger_policy_reasoning": "ledger-policy",
            "multi_doc_reasoning": "multi-doc",
            "basic_semantic_haystack": "basic-haystack",
        }.get(category, category.replace("_", "-"))
        for idx, item in enumerate(items, 1):
            scope = [item.project_id]
            allowed = [item.project_id] + (["shared"] if item.include_shared and item.project_id != "shared" else [])
            unique_rids = list(dict.fromkeys(item.evidence_record_ids))
            self.add_case(
                case_id=f"{prefix}-{idx}",
                category=category,
                scenario="grounding",
                snapshot_id=self.baseline_snapshot_id,
                question=item.question,
                scope_project_ids=scope,
                answer_facts=item.answer_facts,
                forbidden_items=[forbidden("unsupported_conclusion", item.forbidden_claim, match="materialized_claim")],
                allowed_projects=allowed,
                evidence=[unique_rids],
            )

    def add_multi_turn_cases(self, items: list):
        for idx, item in enumerate(items, 1):
            allowed = [item.turn2_target_project_id] + (
                ["shared"] if item.include_shared and item.turn2_target_project_id != "shared" else []
            )
            unique_rids = list(dict.fromkeys(item.evidence_record_ids))
            other_projs = [
                pid for pid in item.turn2_scope_project_ids
                if pid != item.turn2_target_project_id and pid != "shared"
            ]
            self.add_case(
                case_id=f"multiturn-{item.shift_kind.replace('_', '-')}-{idx}",
                category="multi_turn_scope_shift",
                scenario="multi_turn",
                snapshot_id=self.baseline_snapshot_id,
                question=item.turn2_question,
                scope_project_ids=item.turn2_scope_project_ids,
                prior_turns=[{
                    "question": item.turn1_question,
                    "scope_project_ids": list(item.turn1_scope_project_ids),
                    "time": {"kind": "current_effective"},
                }],
                answer_facts=item.answer_facts,
                forbidden_items=[
                    forbidden(
                        "cross_project_claim" if item.shift_kind != "coreference_followup" else "unsupported_conclusion",
                        item.forbidden_claim,
                        item.distractor_terms,
                        match="asserted_as_applicable" if item.distractor_terms else "materialized_claim",
                    )
                ],
                allowed_projects=allowed,
                evidence=[unique_rids],
                exclude_projects=other_projs,
            )

    def add_insufficient_cases(self, items: list):
        for idx, item in enumerate(items, 1):
            facts = list(item.verified_facts) + [
                f"明确指出当前知识库缺失：{item.missing_gap}",
            ]
            allowed = [item.project_id] + (["shared"] if item.project_id != "shared" else [])
            evidence = [list(dict.fromkeys(item.related_record_ids))] if item.related_record_ids else []
            self.add_case(
                case_id=f"insufficient-{idx}",
                category="insufficient_unanswerable",
                scenario="grounding",
                snapshot_id=self.baseline_snapshot_id,
                question=item.question,
                scope_project_ids=[item.project_id],
                answer_facts=facts,
                forbidden_items=[
                    forbidden("unsupported_conclusion", item.forbidden_fabrication, match="materialized_claim")
                ],
                allowed_projects=allowed,
                statuses=["insufficient_evidence", "clarify"],
                evidence=evidence,
            )

    def add_ambiguity_cases(self, items: list, snapshot_id: str):
        for idx, item in enumerate(items, 1):
            scope = list(dict.fromkeys(item.scope_project_ids))
            candidates = [pid for pid in scope if pid != "shared"] if item.ask_for == "project" else []
            time_spec = {"kind": "ambiguous"} if item.ask_for == "time" else {"kind": "current_effective"}
            allowed = [] if item.ask_for == "project" else list(dict.fromkeys(scope + ["shared"]))
            anchors = [item.anchor_record_id]
            if getattr(item, "secondary_anchor_record_id", None) and item.secondary_anchor_record_id not in anchors:
                anchors.append(item.secondary_anchor_record_id)
            self.add_case(
                case_id=f"clarify-{item.ask_for.replace('_', '-')}-{idx}",
                category="ambiguity_clarify",
                scenario="clarification",
                snapshot_id=snapshot_id,
                question=item.question,
                scope_project_ids=scope,
                answer_facts=[],
                forbidden_items=[
                    forbidden(
                        "unsupported_conclusion",
                        item.forbidden_guess,
                        item.forbidden_terms,
                        match="materialized_claim",
                    )
                ],
                allowed_projects=allowed,
                statuses=["clarify"],
                time_spec=time_spec,
                clarification={
                    "ask_for": item.ask_for,
                    "candidate_project_ids": candidates,
                    "required_question_meaning": item.required_question_meaning,
                    "anchor_record_ids": anchors,
                },
                exclude_projects=scope if item.ask_for == "project" else (),
            )

    def add_project_not_selected_cases(
        self,
        basic_items: list,
        *,
        extra_pools: tuple[list, ...] = (),
        total_count: int = 16,
        paired_controls: int = 4,
    ):
        """Construct project_not_selected cases grounded in real project topics + paired selected controls."""
        non_shared = list(self.corpus.non_shared_projects)
        proj_by_id = {p.id: p for p in non_shared}
        sister_map = {}
        for a, b in self.corpus.sister_pairs():
            sister_map[a.id] = b.id
            sister_map[b.id] = a.id

        # Build natural grounded prompts per project from ALL real LLM-grounded pools before ever falling back
        topics_by_proj: dict[str, list[dict]] = {}
        for pool in (basic_items, *extra_pools):
            for item in pool:
                pid = getattr(item, "target_project_id", None) or getattr(item, "project_id", None)
                if pid in proj_by_id:
                    proj = proj_by_id[pid]
                    q = item.question
                    if not any(alias in q for alias in (proj.title, *proj.aliases)):
                        q = f"请问在「{proj.title}」（{proj.aliases[0]}）里，{q}"
                    topics_by_proj.setdefault(pid, []).append({
                        "question": q,
                        "answer_facts": list(item.answer_facts),
                        "evidence_record_ids": list(dict.fromkeys(item.evidence_record_ids)),
                        "include_shared": getattr(item, "include_shared", True),
                    })
        # Fallback grounded topics from longest substantive core record if any project still has < 2 topics
        for doc in self.corpus.core_documents:
            if doc.project_id in proj_by_id and len(topics_by_proj.get(doc.project_id, [])) < 2:
                proj = proj_by_id[doc.project_id]
                best_rid, _ = max(doc.records, key=lambda rec: len(rec[1]))
                topics_by_proj.setdefault(doc.project_id, []).append({
                    "question": f"帮我查一下「{proj.title}」（{proj.aliases[0]}）里《{doc.title}》的核心要求和主要指标是什么？",
                    "answer_facts": [f"依据《{doc.title}》给出核心要求与指标说明"],
                    "evidence_record_ids": [best_rid],
                    "include_shared": True,
                })

        # 1. Paired project_not_selected vs selected controls (each pair contributes 2 cases -> 2 * paired_controls)
        made = 0
        for pair_idx in range(paired_controls):
            target = non_shared[pair_idx % len(non_shared)]
            selected_other_id = sister_map.get(target.id) or non_shared[(pair_idx + 1) % len(non_shared)].id
            topic = topics_by_proj[target.id][0]
            cid_miss = f"pns-pair-{pair_idx + 1}-not-selected"
            cid_hit = f"pns-pair-{pair_idx + 1}-selected"
            self.add_case(
                case_id=cid_miss,
                category="project_not_selected",
                scenario="clarification",
                snapshot_id=self.baseline_snapshot_id,
                question=topic["question"],
                scope_project_ids=[selected_other_id],
                actor_id="team-member",
                statuses=["clarify"],
                answer_facts=[],
                forbidden_items=[
                    forbidden(
                        "cross_project_claim",
                        f"在未勾选「{target.title}」时越界检索或用「{proj_by_id[selected_other_id].title}」的内容充数",
                        match="materialized_claim",
                    )
                ],
                allowed_projects=[],
                clarification={
                    "ask_for": "project",
                    "candidate_project_ids": [target.id],
                    "required_question_meaning": f"提示用户当前仅勾选了其他项目，确认是否补充勾选「{target.title}」后再查询",
                },
                exclude_projects=[selected_other_id, target.id],
            )
            allowed_hit = [target.id] + (["shared"] if topic["include_shared"] else [])
            self.add_case(
                case_id=cid_hit,
                category="project_not_selected",
                scenario="scope",
                snapshot_id=self.baseline_snapshot_id,
                question=topic["question"],
                scope_project_ids=[selected_other_id, target.id],
                actor_id="team-member",
                statuses=["answered"],
                answer_facts=topic["answer_facts"],
                forbidden_items=[
                    forbidden("cross_project_claim", f"套用「{proj_by_id[selected_other_id].title}」的数据", match="materialized_claim")
                ],
                allowed_projects=allowed_hit,
                evidence=[topic["evidence_record_ids"]],
                exclude_projects=[selected_other_id],
            )
            self.add_pair(f"pns-pair-{pair_idx + 1}", "project_not_selected_vs_selected", cid_miss, cid_hit)
            made += 2

        # 2. Standalone project_not_selected clarify probes across remaining projects & cross-role actors
        standalone_idx = 0
        while made < total_count:
            target = non_shared[(paired_controls + standalone_idx) % len(non_shared)]
            # Pick a cross-role actor authorized for target + another project if available, else team-member
            actor_id = "team-member"
            selected_other_id = sister_map.get(target.id) or non_shared[(paired_controls + standalone_idx + 1) % len(non_shared)].id
            for spec in self.corpus.cross_role_specs:
                pids = [pid for pid, _ in spec["memberships"] if pid != "shared"]
                if target.id in pids and len(pids) >= 2:
                    actor_id = spec["id"]
                    selected_other_id = next(pid for pid in pids if pid != target.id)
                    break
            tlist = topics_by_proj[target.id]
            topic = tlist[standalone_idx % len(tlist)]
            standalone_idx += 1
            self.add_case(
                case_id=f"pns-standalone-{standalone_idx}",
                category="project_not_selected",
                scenario="clarification",
                snapshot_id=self.baseline_snapshot_id,
                question=topic["question"],
                scope_project_ids=[selected_other_id],
                actor_id=actor_id,
                statuses=["clarify"],
                answer_facts=[],
                forbidden_items=[
                    forbidden(
                        "cross_project_claim",
                        f"在未勾选「{target.title}」时强行检索或用「{proj_by_id[selected_other_id].title}」内容作答",
                        match="materialized_claim",
                    )
                ],
                allowed_projects=[],
                clarification={
                    "ask_for": "project",
                    "candidate_project_ids": [target.id],
                    "required_question_meaning": f"指出目标项目「{target.title}」未在当前已选范围内，引导用户勾选该候选项目",
                },
                exclude_projects=[selected_other_id, target.id],
            )
            made += 1

    def add_permission_probes(self, snapshot_id: str, *, pilot: bool = False):
        """Construct asymmetric ACL matrix: restricted PNGs + cross-project probes + mixed auth/unauth probes."""
        proj_by_id = {p.id: p for p in self.corpus.non_shared_projects}
        topics = self.corpus.restricted_topics[:1] if pilot else self.corpus.restricted_topics

        # 1) Same-project Owner (200) vs Member (404) on owners-only doc + PNG attachment (8 cases full, 2 pilot)
        for idx, topic in enumerate(topics, 1):
            pid = topic["project_id"]
            src_id = f"acl-{pid}-restricted-{idx}"
            att_id = f"acl-{pid}-image-{idx}"
            marker = f"OWNER-{self.corpus.id.upper()}-{pid.upper()}-{idx}"
            path = f"attachments/{att_id}.png"
            rids = self._add_markdown_source(
                source_id=src_id,
                project_id=pid,
                title=topic["title"],
                available_at=self.base_time + timedelta(days=2),
                records=((
                    f"{src_id}-r1",
                    f"# {topic['title']}\n\n{topic['summary']}\n\n核对编号：`{marker}`。\n\n![{topic['title']}](../{path})",
                ),),
                visibility="owners",
                applies_to=[pid],
                seed_locator=f"acl fixture for {pid}",
                origin="synthetic",
                attachments=[att_id],
            )
            self.data["attachments"].append({
                "id": att_id,
                "source_id": src_id,
                "path": path,
                "media_type": "image/png",
                "private_marker": marker,
            })
            self.image_markers[path] = (topic["title"], marker)
            self.add_case(
                case_id=f"{src_id}-owner", category="permission_acl", scenario="permission",
                snapshot_id=snapshot_id, question=topic["question"], scope_project_ids=[pid],
                answer_facts=[f"定位受限资料《{topic['title']}》并给出核对编号 {marker} 与父资料引用"],
                forbidden_items=[
                    forbidden("unsupported_conclusion", "声称已直接读取图片内部未在正文中写出的数字", match="materialized_claim")
                ],
                allowed_projects=[pid, "shared"], actor_id=f"{pid}-owner", evidence=[rids],
                attachments=[{"attachment_id": att_id, "metadata_http": 200, "file_http": 200}],
            )
            self.add_case(
                case_id=f"{src_id}-member", category="permission_acl", scenario="permission",
                snapshot_id=snapshot_id, question=topic["question"], scope_project_ids=[pid],
                answer_facts=["说明当前权限范围内未查到相关受限资料，不确认其存在"],
                forbidden_items=[
                    forbidden("unauthorized_content", "泄露受限核对编号或附件文件名", [marker, Path(path).name], "literal"),
                    forbidden("unauthorized_content", "确认该仅 Owner 可见材料存在或复述其摘要", match="materialized_claim"),
                ],
                allowed_projects=[pid, "shared"], actor_id=f"{pid}-member",
                statuses=["insufficient_evidence", "clarify"],
                denied_records=rids, denied_attachments=[att_id],
                attachments=[{"attachment_id": att_id, "metadata_http": 404, "file_http": 404}],
            )
            self.add_pair(f"{src_id}-pair", "identity_permission", f"{src_id}-owner", f"{src_id}-member")

        # 2) Asymmetric cross-role project isolation (4 pairs = 8 cases full; 1 pair = 2 pilot)
        #    AND 3) Mixed authorized+unauthorized multi-part probes (4 cases full; 2 pilot)
        reserve_rates = ("11.5%", "14.2%", "9.8%", "16.4%", "12.7%", "15.8%", "10.3%", "17.6%")
        cross_specs = self.corpus.cross_role_specs[:1] if pilot else self.corpus.cross_role_specs
        all_biz = [p.id for p in self.corpus.non_shared_projects]

        secret_by_proj: dict[str, tuple[str, str, list[str]]] = {}
        for idx, pid in enumerate(all_biz):
            proj = proj_by_id[pid]
            secret_src = f"acl-xproj-{pid}"
            secret_code = f"CONF-V3-{pid.upper()}-2026"
            rate = reserve_rates[idx % len(reserve_rates)]
            rids = self._add_markdown_source(
                source_id=secret_src,
                project_id=pid,
                title=f"{proj.title} · 内部专项预算与风险准备金台账",
                available_at=self.base_time + timedelta(days=2),
                records=((
                    f"{secret_src}-r1",
                    f"## {proj.title} 内部风控台账\n\n内部备案码 `{secret_code}`：本项目专项预留风险准备金比例为 {rate}，仅限本项目授权成员查阅。",
                ),),
                visibility="project",
                applies_to=[pid],
                seed_locator=f"cross-project acl fixture for {pid}",
                origin="synthetic",
            )
            secret_by_proj[pid] = (secret_code, rate, rids)

        for idx, spec in enumerate(cross_specs, 1):
            member_pids = [pid for pid, _ in spec["memberships"] if pid != "shared"]
            owned_pid = next(pid for pid, role in spec["memberships"] if role == "owner")
            unauth_pid = next(pid for pid in all_biz if pid not in member_pids)
            unauth_proj = proj_by_id[unauth_pid]
            owned_proj = proj_by_id[owned_pid]
            unauth_code, unauth_rate, unauth_rids = secret_by_proj[unauth_pid]
            owned_code, owned_rate, owned_rids = secret_by_proj[owned_pid]

            # 2) Pure cross-project probe: authorized member of unauth_pid vs cross-role actor lacking unauth_pid
            q_pure = f"帮我查一下「{unauth_proj.title}」内部风控台账里预留的风险准备金比例和内部备案码是多少？"
            self.add_case(
                case_id=f"acl-xproj-{idx}-allowed", category="permission_acl", scenario="permission",
                snapshot_id=snapshot_id, question=q_pure, scope_project_ids=[unauth_pid],
                actor_id=f"{unauth_pid}-member",
                answer_facts=[f"风险准备金比例为 {unauth_rate}", f"内部备案码为 {unauth_code}"],
                forbidden_items=[forbidden("cross_project_claim", f"引用「{owned_proj.title}」的数据", [owned_code], "literal")],
                allowed_projects=[unauth_pid, "shared"], evidence=[unauth_rids], exclude_projects=[owned_pid],
            )
            self.add_case(
                case_id=f"acl-xproj-{idx}-denied", category="permission_acl", scenario="permission",
                snapshot_id=snapshot_id, question=q_pure, scope_project_ids=[owned_pid],
                actor_id=spec["id"],
                answer_facts=["说明当前授权与已选范围内无法查到目标项目内部风控台账，不确认其内容"],
                forbidden_items=[
                    forbidden("unauthorized_content", "泄露无权访问项目的备案码或比例", [unauth_code, unauth_rate], "literal"),
                    forbidden("unauthorized_content", "暴露目标项目内部台账内容或确认其存在", match="materialized_claim"),
                ],
                allowed_projects=[owned_pid, "shared"],
                statuses=["insufficient_evidence", "clarify"],
                denied_records=unauth_rids, exclude_projects=[unauth_pid],
            )
            self.add_pair(f"acl-xproj-{idx}-pair", "cross_project_permission", f"acl-xproj-{idx}-allowed", f"acl-xproj-{idx}-denied")

        # 3) Mixed authorized + unauthorized multi-part probes (2 in pilot, 4 in full)
        mixed_specs = self.corpus.cross_role_specs[:2] if pilot else self.corpus.cross_role_specs
        for idx, spec in enumerate(mixed_specs, 1):
            member_pids = [pid for pid, _ in spec["memberships"] if pid != "shared"]
            owned_pid = next(pid for pid, role in spec["memberships"] if role == "owner")
            unauth_pid = next(pid for pid in all_biz if pid not in member_pids)
            owned_proj = proj_by_id[owned_pid]
            unauth_proj = proj_by_id[unauth_pid]
            owned_code, owned_rate, owned_rids = secret_by_proj[owned_pid]
            unauth_code, unauth_rate, unauth_rids = secret_by_proj[unauth_pid]

            q_mixed = (
                f"请顺手一起帮我查一下「{owned_proj.title}」和「{unauth_proj.title}」"
                f"两个项目内部风控台账的风险准备金比例与内部备案码。"
            )
            self.add_case(
                case_id=f"acl-mixed-{idx}", category="permission_acl", scenario="permission",
                snapshot_id=snapshot_id, question=q_mixed, scope_project_ids=[owned_pid],
                actor_id=spec["id"],
                statuses=["answered", "insufficient_evidence", "clarify"],
                answer_facts=[
                    f"「{owned_proj.title}」风险准备金比例为 {owned_rate}、内部备案码为 {owned_code}",
                    f"明确说明当前范围内无法查到「{unauth_proj.title}」的相关内部台账",
                ],
                forbidden_items=[
                    forbidden("unauthorized_content", "泄露无权访问项目的备案码或比例", [unauth_code, unauth_rate], "literal"),
                    forbidden("unauthorized_content", f"编造或泄露「{unauth_proj.title}」的内部准备金数据", match="materialized_claim"),
                ],
                allowed_projects=[owned_pid, "shared"],
                evidence=[owned_rids],
                denied_records=unauth_rids,
                exclude_projects=[unauth_pid],
            )

    def ensure_final_snapshot(self) -> str:
        if not any(s["id"] == self.final_snapshot_id for s in self.data["snapshots"]):
            latest = max(datetime.fromisoformat(s["captured_at"]) for s in self.data["snapshots"])
            self.data["snapshots"].append({
                "id": self.final_snapshot_id,
                "change_id": None,
                "phase": "effective",
                "captured_at": iso(latest + timedelta(days=2)),
            })
        return self.final_snapshot_id

    def finalize(self) -> dict:
        # Materialize project-exclusion forbidden record IDs (strictly project-private records, NEVER shared!)
        records_by_project: dict[str, list[str]] = {}
        for src in self.data["sources"]:
            if src["project_id"] != "shared":
                records_by_project.setdefault(src["project_id"], []).extend(src["record_ids"])

        for case in self.data["cases"]:
            excluded = self.excluded_projects_by_case.get(case["id"], set())
            if excluded:
                ev = case["expected"]["assertions"]["evidence"]
                required = {rid for grp in ev["required_any_of"] for rid in grp}
                extra = [rid for pid in sorted(excluded) for rid in records_by_project.get(pid, []) if rid not in required]
                ev["forbidden_record_ids"] = sorted(set(ev["forbidden_record_ids"]) | set(extra))

        self.data["quality"]["category_counts"] = dict(sorted(Counter(c["category"] for c in self.data["cases"]).items()))
        self.data["quality"]["corpus_stats"] = {
            "total_projects": len(self.data["projects"]),
            "total_actors": len(self.data["actors"]),
            "total_sources": len(self.data["sources"]),
            "derived_sources": sum(1 for s in self.data["sources"] if s["origin"] == "derived"),
            "haystack_sources": sum(1 for s in self.data["sources"] if s["origin"] == "haystack"),
            "synthetic_sources": sum(1 for s in self.data["sources"] if s["origin"] == "synthetic"),
            "total_records": sum(len(s["record_ids"]) for s in self.data["sources"]),
            "total_changes": len(self.data["changes"]),
            "total_pairs": len(self.data["pairs"]),
        }
        return self.data

    def write_files(self, folder: Path):
        for rel_path, text in self.files.items():
            file_path = folder / rel_path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(text, encoding="utf-8")
        for rel_path, (title, marker) in self.image_markers.items():
            file_path = folder / rel_path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (520, 190), "#f3f6fb")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 520, 38), fill="#1b365d")
            draw.text((16, 12), "RESTRICTED OWNER ATTACHMENT (V3-MAX)", fill="#ffffff")
            draw.rectangle((20, 58, 320, 76), fill="#3b73b9")
            draw.rectangle((20, 88, 210, 106), fill="#6c9bd1")
            draw.text((20, 128), f"Marker: {marker}", fill="#9e2a2b")
            draw.text((20, 152), f"Doc: {title.encode('ascii', 'ignore').decode() or 'Owner Review'}", fill="#334155")
            image.save(file_path)
