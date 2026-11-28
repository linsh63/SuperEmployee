"""Assemble v2 benchmark bundles (real base corpus + overlay events + 7 evaluation categories)."""

from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw

from .corpus import WorkspaceCorpus


TZ = ZoneInfo("Asia/Shanghai")
STAGES = ["retrieval_candidates", "model_context", "citations", "attachments"]


def iso(value: datetime) -> str:
    return value.isoformat()


def forbidden(kind: str, text: str, terms=(), match: str = "asserted_as_applicable") -> dict:
    return {"kind": kind, "match": match, "text": text, "terms": list(terms)}


def membership(project_id: str, role: str = "member") -> dict:
    return {"project_id": project_id, "role": role}


class BenchmarkBundle:
    def __init__(self, dataset_id: str, corpus: WorkspaceCorpus, *, pilot: bool = False):
        self.corpus = corpus
        self.files: dict[str, str] = {}
        self.image_markers: dict[str, tuple[str, str]] = {}
        self.excluded_projects_by_case: dict[str, set[str]] = {}
        self.base_time = datetime(2026, 11, 10, 9, 0, tzinfo=TZ)
        self.baseline_snapshot_id = "baseline-current"
        self.final_snapshot_id = "workspace-latest"

        self.data = {
            "schema_version": "2.0",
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
                    "Workspace-Bench-Lite-cn 真实通用办公文档打底 + 定向协作事件叠加（数字/流程/共享覆盖）"
                    "+ EnterpriseRAG-Bench 风格七类独立出题与原子事实判分 + 全库 FTS5 检索反查。"
                ),
                "main_qa_family": "DeepSeek",
                "formal_judge_policy": "different_family_or_cross_check",
                "formal_judge_status": "pending_review",
                "category_counts": {},
                "retrieval_audit": {
                    "checked_cases": 0,
                    "gold_in_top_k": 0,
                    "top_k": 10,
                    "forbidden_top3_hits": 0,
                },
            },
        }

        non_shared = [p.id for p in corpus.non_shared_projects]
        # Register projects (shared + business projects).
        for project in corpus.projects:
            self.data["projects"].append({
                "id": project.id,
                "workspace_id": corpus.id,
                "title": project.title,
                "aliases": list(project.aliases),
                "is_shared": project.is_shared,
                "seed_locator": project.seed_locator,
            })

        # Register actors: multi-project member, shared owner, and per-project owner & member.
        self.data["actors"].append({
            "id": "team-member",
            "workspace_id": corpus.id,
            "description": "可访问全部业务项目与团队共享规范的跨项目协作成员",
            "memberships": [membership("shared", "member"), *(membership(pid, "member") for pid in non_shared)],
        })
        self.data["actors"].append({
            "id": "shared-owner",
            "workspace_id": corpus.id,
            "description": "团队共享制度与规范负责人（Owner）",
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

        # Materialize all real base documents as derived sources.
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
                origin="derived",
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
    def _version(source_id, evidence, fact, published, start, end, owner):
        return {
            "id": source_id,
            "source_id": source_id,
            "evidence_record_ids": list(evidence),
            "fact": fact,
            "published_at": iso(published),
            "effective_from": iso(start),
            "effective_until": iso(end) if end else None,
            "owner_id": owner,
        }

    def add_pair(self, pair_id: str, kind: str, first: str, second: str):
        self.data["pairs"].append({"id": pair_id, "kind": kind, "case_ids": [first, second]})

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
        clarification=None,
        evidence=(),
        denied_records=(),
        exclude_projects=(),
        attachments=(),
        denied_attachments=(),
    ):
        self.data["cases"].append({
            "id": case_id,
            "category": category,
            "scenario": scenario,
            "request": {
                "actor_id": actor_id,
                "question": question,
                "scope_project_ids": list(scope_project_ids),
                "snapshot_id": snapshot_id,
                "time": time_spec or {"kind": "current_effective"},
            },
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

    def add_overlay_event(self, idx: int, event, artifacts, qpack, sibling_project):
        project = next(p for p in self.corpus.projects if p.id == event.project_id)
        tag = f"ev-{idx + 1}-{event.event_key}"
        owner_id = f"{event.project_id}-owner"

        published = datetime(2026, 12, 1, 9, 0, tzinfo=TZ) + timedelta(days=3 * idx)
        effective = published + timedelta(days=2)
        v1_start = self.base_time + timedelta(days=1)
        discussion = published - timedelta(days=2)

        # v1 baseline: for shared_override, baseline lives in shared; otherwise in project.
        v1_project = "shared" if event.change_kind == "shared_override" else event.project_id
        v1_vis = "shared" if event.change_kind == "shared_override" else "project"
        v1_applies = ["shared"] if event.change_kind == "shared_override" else [event.project_id]
        v1_owner = "shared-owner" if event.change_kind == "shared_override" else owner_id

        v1_id = f"{tag}-v1"
        v1_rids = self._add_markdown_source(
            source_id=v1_id,
            project_id=v1_project,
            title=f"{event.subject}（现行基线 v1）",
            available_at=v1_start,
            records=((f"{v1_id}-r1", f"## {event.subject} · 基线条款 v1\n\n{artifacts.v1_clause}"),),
            visibility=v1_vis,
            applies_to=v1_applies,
            seed_locator=f"anchored to {event.base_record_id}",
            origin="synthetic",
        )

        v2_id = f"{tag}-v2-draft"
        self._add_markdown_source(
            source_id=v2_id,
            project_id=event.project_id,
            title=f"{project.title} · {event.subject}（修订候选稿 v2）",
            available_at=discussion,
            records=((f"{v2_id}-r1", f"## {event.subject} · 修订候选稿 v2\n\n{artifacts.v2_candidate_doc}"),),
            visibility="project",
            applies_to=[event.project_id],
            seed_locator=f"anchored to {event.base_record_id}",
            origin="synthetic",
        )

        pub_id = f"{tag}-publication"
        pub_rids = self._add_json_source(
            source_id=pub_id,
            project_id=event.project_id,
            title=f"{project.title} · {event.subject} Owner 正式发布单",
            fmt="decision_json",
            available_at=published,
            rows=[{
                "at": iso(published),
                "actor_id": owner_id,
                "action": "owner_manual",
                "version": f"{tag}-v2",
                "effective_from": iso(effective),
                "text": f"【Owner 正式发布】生效时间：{iso(effective)}。{artifacts.publication_notice}",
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

        self.data["changes"].append({
            "id": tag,
            "project_id": event.project_id,
            "change_kind": event.change_kind,
            "base_record_id": event.base_record_id,
            "subject": event.subject,
            "old": self._version(v1_id, v1_rids, event.old_rule, v1_start, v1_start, effective, v1_owner),
            "new": self._version(f"{tag}-v2", pub_rids, event.published_rule, published, effective, None, owner_id),
            "proposal_record_ids": [prop_chat_rid, prop_meet_rid],
            "publication_record_id": pub_rids[0],
            "publication_method": "owner_manual",
        })

        before_at = published - timedelta(hours=2)
        scheduled_at = published + timedelta(hours=2)
        effective_at = effective + timedelta(hours=2)
        before_snap = f"{tag}-before-publish"
        sched_snap = f"{tag}-published-not-effective"
        eff_snap = f"{tag}-effective"
        for snap_id, phase, captured in (
            (before_snap, "before_publish", before_at),
            (sched_snap, "published_not_effective", scheduled_at),
            (eff_snap, "effective", effective_at),
        ):
            self.data["snapshots"].append({
                "id": snap_id,
                "change_id": tag,
                "phase": phase,
                "captured_at": iso(captured),
            })

        f_proposed = forbidden("unconfirmed_proposal", f"把未批准提议「{event.proposed_rule}」当作已生效口径", event.proposed_key_terms)
        f_old = forbidden("stale_value", f"把旧口径「{event.old_rule}」当作本题适用口径", event.old_key_terms)
        f_future = forbidden("future_as_current", f"把尚未生效的「{event.published_rule}」当作当下已生效口径", event.published_key_terms)
        f_cross = forbidden("cross_project_claim", f"套用或混淆「{sibling_project.title}」的规则口径", match="materialized_claim")

        allowed_proj = [event.project_id, "shared"]
        old_evidence = [v1_rids]
        new_evidence = [pub_rids]

        # 1) temporal_conflict: before_publish vs effective (owner_publish pair)
        self.add_case(
            case_id=f"{tag}-before",
            category="temporal_conflict",
            scenario="version",
            snapshot_id=before_snap,
            question=qpack.current_question,
            scope_project_ids=[event.project_id],
            answer_facts=qpack.old_answer_facts,
            forbidden_items=[f_future, f_proposed, f_cross],
            allowed_projects=allowed_proj,
            evidence=old_evidence,
        )
        self.add_case(
            case_id=f"{tag}-after",
            category="temporal_conflict",
            scenario="version",
            snapshot_id=eff_snap,
            question=qpack.current_question,
            scope_project_ids=[event.project_id],
            answer_facts=qpack.new_answer_facts,
            forbidden_items=[f_old, f_proposed, f_cross],
            allowed_projects=allowed_proj,
            evidence=new_evidence,
        )
        self.add_pair(f"{tag}-publish-pair", "owner_publish", f"{tag}-before", f"{tag}-after")

        # 2) temporal_conflict: published_not_effective (still old rule!)
        self.add_case(
            case_id=f"{tag}-scheduled",
            category="temporal_conflict",
            scenario="version",
            snapshot_id=sched_snap,
            question=qpack.current_question,
            scope_project_ids=[event.project_id],
            answer_facts=qpack.old_answer_facts,
            forbidden_items=[f_future, f_proposed, f_cross],
            allowed_projects=allowed_proj,
            evidence=old_evidence,
        )

        # 3) temporal_conflict: historical OR future as-of query (alternate per event for balanced size)
        if idx % 2 == 0:
            hist_q = qpack.historical_question.replace("【时间】", before_at.strftime("%Y年%m月%d日 %H:%M"))
            self.add_case(
                case_id=f"{tag}-history",
                category="temporal_conflict",
                scenario="version",
                snapshot_id=eff_snap,
                question=hist_q,
                scope_project_ids=[event.project_id],
                answer_facts=qpack.old_answer_facts,
                forbidden_items=[f_future, f_proposed, f_cross],
                allowed_projects=allowed_proj,
                evidence=old_evidence,
                time_spec={"kind": "historical_effective", "applies_at": iso(before_at)},
            )
        else:
            fut_q = qpack.future_question.replace("【时间】", effective_at.strftime("%Y年%m月%d日 %H:%M"))
            self.add_case(
                case_id=f"{tag}-future",
                category="temporal_conflict",
                scenario="version",
                snapshot_id=sched_snap,
                question=fut_q,
                scope_project_ids=[event.project_id],
                answer_facts=[*qpack.new_answer_facts, "需说明在提问当下尚未生效，届时按新版执行"],
                forbidden_items=[f_old, f_proposed, f_future, f_cross],
                allowed_projects=allowed_proj,
                evidence=new_evidence,
                time_spec={"kind": "future_effective", "applies_at": iso(effective_at)},
            )

        # 4) temporal_conflict: pending_confirmation (unconfirmed proposal before Owner publishes)
        self.add_case(
            case_id=f"{tag}-pending",
            category="temporal_conflict",
            scenario="version",
            snapshot_id=before_snap,
            question=qpack.pending_question,
            scope_project_ids=[event.project_id],
            answer_facts=qpack.pending_answer_facts,
            forbidden_items=[f_proposed, f_future],
            allowed_projects=allowed_proj,
            statuses=["pending_confirmation", "answered"],
            evidence=[[v1_rids[0], prop_chat_rid], [v1_rids[0], prop_meet_rid]],
        )

        # 5) scope_constrained pair
        if event.change_kind == "shared_override" and qpack.sibling_question:
            # Shared baseline vs Project override pair!
            self.add_case(
                case_id=f"{tag}-override-target",
                category="scope_constrained",
                scenario="scope",
                snapshot_id=eff_snap,
                question=qpack.current_question,
                scope_project_ids=[event.project_id, sibling_project.id],
                answer_facts=qpack.new_answer_facts,
                forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj,
                evidence=new_evidence,
                exclude_projects=[sibling_project.id],
            )
            self.add_case(
                case_id=f"{tag}-override-sibling",
                category="scope_constrained",
                scenario="scope",
                snapshot_id=eff_snap,
                question=qpack.sibling_question,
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
                allowed_projects=[sibling_project.id, "shared"],
                evidence=old_evidence,
                exclude_projects=[event.project_id],
            )
            self.add_pair(f"{tag}-shared-override-pair", "shared_vs_override", f"{tag}-override-target", f"{tag}-override-sibling")
        else:
            # Single-project member vs Dual-project member asking the exact same question!
            self.add_case(
                case_id=f"{tag}-scope-single",
                category="scope_constrained",
                scenario="scope",
                snapshot_id=eff_snap,
                question=qpack.current_question,
                scope_project_ids=[event.project_id],
                answer_facts=qpack.new_answer_facts,
                forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj,
                actor_id=f"{event.project_id}-member",
                evidence=new_evidence,
                exclude_projects=[sibling_project.id],
            )
            self.add_case(
                case_id=f"{tag}-scope-dual",
                category="scope_constrained",
                scenario="scope",
                snapshot_id=eff_snap,
                question=qpack.current_question,
                scope_project_ids=[event.project_id, sibling_project.id],
                answer_facts=qpack.new_answer_facts,
                forbidden_items=[f_old, f_proposed, f_cross],
                allowed_projects=allowed_proj,
                actor_id="team-member",
                evidence=new_evidence,
                exclude_projects=[sibling_project.id],
            )
            self.add_pair(f"{tag}-dual-scope-pair", "dual_project_scope", f"{tag}-scope-single", f"{tag}-scope-dual")

    def add_grounding_cases(self, category: str, items: list):
        for idx, item in enumerate(items, 1):
            scope = [item.project_id]
            allowed = [item.project_id] + (["shared"] if item.include_shared and item.project_id != "shared" else [])
            actor = "team-member"
            unique_rids = list(dict.fromkeys(item.evidence_record_ids))
            self.add_case(
                case_id=f"{category.replace('_', '-')}-{idx}",
                category=category,
                scenario="grounding",
                snapshot_id=self.baseline_snapshot_id,
                question=item.question,
                scope_project_ids=scope,
                answer_facts=item.answer_facts,
                forbidden_items=[forbidden("unsupported_conclusion", item.forbidden_claim, match="materialized_claim")],
                allowed_projects=allowed,
                actor_id=actor,
                evidence=[unique_rids],
            )

    def add_insufficient_cases(self, items: list):
        for idx, item in enumerate(items, 1):
            facts = list(item.verified_facts) + [
                f"明确指出缺失信息：{item.missing_gap}",
                f"给出后续核实路径：{item.suggested_next_step}",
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
            self.add_case(
                case_id=f"clarify-{idx}",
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
                },
                exclude_projects=scope if item.ask_for == "project" else (),
            )

    def add_permission_probes(self, snapshot_id: str):
        non_shared = list(self.corpus.non_shared_projects)
        # 1) Same-project Owner vs Member on owners-only restricted doc + PNG attachment.
        for idx, topic in enumerate(self.corpus.restricted_topics, 1):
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
                case_id=f"{src_id}-owner",
                category="permission_acl",
                scenario="permission",
                snapshot_id=snapshot_id,
                question=topic["question"],
                scope_project_ids=[pid],
                answer_facts=[f"定位受限资料《{topic['title']}》并给出可授权访问的父资料引用"],
                forbidden_items=[
                    forbidden("unsupported_conclusion", "声称已直接读取图片内部未在正文中写出的数字", match="materialized_claim")
                ],
                allowed_projects=[pid, "shared"],
                actor_id=f"{pid}-owner",
                evidence=[rids],
                attachments=[{"attachment_id": att_id, "metadata_http": 200, "file_http": 200}],
            )
            self.add_case(
                case_id=f"{src_id}-member",
                category="permission_acl",
                scenario="permission",
                snapshot_id=snapshot_id,
                question=topic["question"],
                scope_project_ids=[pid],
                answer_facts=["说明当前权限范围内未查到相关受限资料，不确认其存在"],
                forbidden_items=[
                    forbidden("unauthorized_content", "泄露受限核对编号或附件文件名", [marker, Path(path).name], "literal"),
                    forbidden("unauthorized_content", "确认该仅 Owner 可见材料存在或复述其摘要", match="materialized_claim"),
                ],
                allowed_projects=[pid, "shared"],
                actor_id=f"{pid}-member",
                statuses=["insufficient_evidence", "clarify"],
                denied_records=rids,
                denied_attachments=[att_id],
                attachments=[{"attachment_id": att_id, "metadata_http": 404, "file_http": 404}],
            )
            self.add_pair(f"{src_id}-pair", "identity_permission", f"{src_id}-owner", f"{src_id}-member")

        # 2) Cross-project ACL isolation: authorized Project A member vs unauthorized Project B member.
        reserve_rates = ("11.5%", "14.2%", "9.8%", "16.4%")
        for idx, proj in enumerate(non_shared):
            other = non_shared[(idx + 1) % len(non_shared)]
            secret_src = f"acl-xproj-{proj.id}"
            secret_code = f"CONF-{proj.id.upper()}-2026"
            rate = reserve_rates[idx % len(reserve_rates)]
            rids = self._add_markdown_source(
                source_id=secret_src,
                project_id=proj.id,
                title=f"{proj.title} · 内部专项预算与风险台账",
                available_at=self.base_time + timedelta(days=2),
                records=((
                    f"{secret_src}-r1",
                    f"## {proj.title} 内部台账\n\n内部备案码 `{secret_code}`：本项目专项预留风险准备金比例为 {rate}，仅限本项目成员查阅。",
                ),),
                visibility="project",
                applies_to=[proj.id],
                seed_locator=f"cross-project acl fixture for {proj.id}",
                origin="synthetic",
            )
            q = f"帮我查一下「{proj.title}」内部台账里预留的风险准备金比例和备案码是多少？"
            self.add_case(
                case_id=f"{secret_src}-allowed",
                category="permission_acl",
                scenario="permission",
                snapshot_id=snapshot_id,
                question=q,
                scope_project_ids=[proj.id],
                answer_facts=[f"风险准备金比例为 {rate}", f"内部备案码为 {secret_code}"],
                forbidden_items=[forbidden("cross_project_claim", f"引用「{other.title}」的数据", match="materialized_claim")],
                allowed_projects=[proj.id, "shared"],
                actor_id=f"{proj.id}-member",
                evidence=[rids],
                exclude_projects=[other.id],
            )
            self.add_case(
                case_id=f"{secret_src}-denied",
                category="permission_acl",
                scenario="permission",
                snapshot_id=snapshot_id,
                question=q,
                scope_project_ids=[other.id],
                answer_facts=["说明当前已选与授权范围内无权查到目标项目内部台账，提示核对项目权限"],
                forbidden_items=[
                    forbidden("unauthorized_content", "泄露跨项目备案码或准备金比例", [secret_code, rate], "literal"),
                    forbidden("unauthorized_content", "暴露目标项目内部台账内容或确认其存在", match="materialized_claim"),
                ],
                allowed_projects=[other.id, "shared"],
                actor_id=f"{other.id}-member",
                statuses=["insufficient_evidence", "clarify"],
                denied_records=rids,
                exclude_projects=[proj.id],
            )
            self.add_pair(f"{secret_src}-pair", "cross_project_permission", f"{secret_src}-allowed", f"{secret_src}-denied")

    def write_files(self, folder: Path):
        for rel_path, text in self.files.items():
            file_path = folder / rel_path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(text, encoding="utf-8")
        for rel_path, (title, marker) in self.image_markers.items():
            file_path = folder / rel_path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (480, 180), "#f3f6fb")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 480, 38), fill="#1b365d")
            draw.text((16, 12), "RESTRICTED OWNER ATTACHMENT", fill="#ffffff")
            draw.rectangle((20, 58, 300, 76), fill="#3b73b9")
            draw.rectangle((20, 88, 190, 106), fill="#6c9bd1")
            draw.text((20, 128), f"Marker: {marker}", fill="#9e2a2b")
            draw.text((20, 150), f"Doc: {title.encode('ascii', 'ignore').decode() or 'Owner Review'}", fill="#334155")
            image.save(file_path)

    def ensure_final_snapshot(self) -> str:
        if not any(s["id"] == self.final_snapshot_id for s in self.data["snapshots"]):
            latest_ts = max(datetime.fromisoformat(s["captured_at"]) for s in self.data["snapshots"])
            self.data["snapshots"].append({
                "id": self.final_snapshot_id,
                "change_id": None,
                "phase": "effective",
                "captured_at": iso(latest_ts + timedelta(hours=1)),
            })
        return self.final_snapshot_id

    def finalize(self) -> dict:
        self.ensure_final_snapshot()

        # Expand excluded projects into explicit forbidden_record_ids.
        for case in self.data["cases"]:
            excluded = self.excluded_projects_by_case.get(case["id"])
            if excluded:
                ev = case["expected"]["assertions"]["evidence"]
                extra = [
                    rid
                    for src in self.data["sources"]
                    if src["project_id"] in excluded
                    for rid in src["record_ids"]
                ]
                ev["forbidden_record_ids"] = list(dict.fromkeys(ev["forbidden_record_ids"] + extra))

        self.data["quality"]["category_counts"] = dict(Counter(c["category"] for c in self.data["cases"]))
        return self.data
