"""Prepare an isolated 20-project demo from the frozen reuse bundle and complete source files."""

import argparse
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from secrets import token_urlsafe

from harness.backend import create_app
from harness.backend.store import BackendStore, identifier
from harness.backend.teams import TeamService, _grant
from harness.backend.team_api import ProjectInput
from harness.qa.providers import LocalBGE
from harness.ingestion.classifier import Origin
from harness.synthesis.corpus import extract_xlsx_markdown


BUNDLE = Path(".local/synthesis/ecommerce-618-demo-reuse")
WORKSPACE_BENCH = Path("/media/data2/linsih/compose_ref/data/Workspace-Bench-Lite-cn/task_lite_clean_cn")
RESEARCH_PROJECT = "entity-api"
TARGET = "campaign-618"
NEW_HIRE = "demo-new@example.com"
AVATAR_COLORS = ("primary", "discovery", "success", "danger", "info", "secondary")
# Fixed display identities for the 20-project scenario. Record actors and ACLs keep their original IDs.
DEMO_NAMES = {
    "demo-owner": "顾明远",
    "new-joiner": "许知夏",
    "cross-ops": "唐骏",
    "campaign-618-owner": "林岚",
    "campaign-618-member": "程晓",
    "campaign-flagship-owner": "沈悦",
    "campaign-flagship-member": "周景行",
    "search-ads-owner": "邵文哲",
    "search-ads-member": "蒋雨桐",
    "merch-quality-owner": "顾清妍",
    "merch-quality-member": "陆一鸣",
    "platform-events-owner": "许嘉宁",
    "platform-events-member": "苏煜",
    "growth-funnel-owner": "周予安",
    "growth-funnel-member": "高伊然",
    "campaign-finance-owner": "叶舒宁",
    "campaign-finance-member": "白嘉树",
    "performance-review-owner": "宋婉清",
    "performance-review-member": "沈亦舟",
    "market-research-owner": "罗星野",
    "market-research-member": "孟琪",
    "community-ops-owner": "温晓荷",
    "community-ops-member": "方景文",
    "channel-partners-owner": "何沐晴",
    "channel-partners-member": "梁子扬",
    "ad-expenses-owner": "徐瑾",
    "ad-expenses-member": "陈泽宇",
    "inventory-control-owner": "夏可欣",
    "inventory-control-member": "梁鸿远",
    "stock-exceptions-owner": "秦哲",
    "stock-exceptions-member": "章芷晴",
    "vendor-quality-owner": "钟宇辰",
    "vendor-quality-member": "邱婉仪",
    "purchase-receipt-owner": "丁乐安",
    "purchase-receipt-member": "韩静姝",
    "partner-contracts-owner": "白修远",
    "partner-contracts-member": "姚若宁",
    "refund-settlement-owner": "林景初",
    "refund-settlement-member": "江予琳",
    "regional-sales-owner": "谢承宇",
    "regional-sales-member": "姜语彤",
    "sku-margin-owner": "傅思远",
    "sku-margin-member": "乔雨薇",
}


def _directory_profile(person_id):
    index = list(DEMO_NAMES).index(person_id)
    number = index + 1
    return (
        DEMO_NAMES[person_id], AVATAR_COLORS[index % len(AVATAR_COLORS)],
        f"+1 202-555-01{number:02d}", f"team-{number:02d}@example.com",
        f"演示 · FS-{number:03d}", f"演示 · WX-{number:03d}",
    )


def _scenario_email(team_id, person_id):
    stable_key = sha256(f"{team_id}:{person_id}".encode()).hexdigest()[:24]
    return f"demo-{stable_key}@example.com"


def _bundle(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    for file, digest in manifest["sha256"].items():
        candidate = (root / file).resolve()
        if not candidate.is_relative_to(root.resolve()) or sha256(candidate.read_bytes()).hexdigest() != digest:
            raise ValueError(f"invalid demo bundle member: {file}")
    runtime = json.loads((root / "runtime.json").read_bytes())
    if any(container["path"] not in manifest["sha256"] for container in runtime["containers"]):
        raise ValueError("a container points outside the verified manifest")
    return runtime


def _original_documents(wb):
    activity = wb / "161/data/676daba52d45345e_活动方案.md"
    workbook = wb / "284/data/7bb4b62f79e736a5_月度硬性指标_.xlsx"
    tests = wb / "286/data/3af943bc3d3e41d8_IntegrationTest_1.java"
    code = tests.read_bytes().decode("utf-8")
    sheet = extract_xlsx_markdown(workbook, max_sheets=100, max_rows=1000, max_cols=100)
    if not sheet or "活动策划数量" not in sheet:
        raise ValueError("the original monthly activity table is missing")
    # Markdown headings follow the test methods; fenced blocks retain every source line.
    parts = re.split(r"(?m)(?=^[ \t]*@Test\b)", code)
    fragments = [f"```java\n{parts[0].rstrip()}\n```"]
    for part in parts[1:]:
        method = re.search(r"\bvoid (\w+)\(", part)[1]
        fragments.append(f"## {method}\n\n```java\n{part.rstrip()}\n```")
    return (
        (TARGET, "2025年618活动方案.md", activity.read_bytes().decode("utf-8")),
        ("campaign-flagship", "2024年10月月度硬性指标.md", sheet),
        (RESEARCH_PROJECT, "IntegrationTest_1.java.md", "\n\n".join(fragments)),
    )


def _operator(app, password):
    return app.state.store.bootstrap_admin("demo-owner@example.com", password)


def _seed(root, bundle, wb):
    if root.exists() or root.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("choose a new workspace outside the frozen dataset")
    runtime = _bundle(bundle)
    originals = _original_documents(wb)
    root.mkdir(mode=0o700, parents=True)
    app = create_app(root, embedder=LocalBGE(root / "models"))
    store = app.state.store
    teams = TeamService(store)
    owner_pass, hire_pass = token_urlsafe(15), token_urlsafe(15)
    operator = _operator(app, owner_pass)
    newcomer = store.create_user(NEW_HIRE, hire_pass)
    team = teams.create(operator, "电商项目协作演示", "")
    projects = {"shared": team["sharedProjectId"]}
    catalog = [(item["id"], item["name"]) for item in runtime["projects"]
               if item["id"] not in {"shared", "vendor-quality"}]
    catalog.append((RESEARCH_PROJECT, "实体服务接口重构"))
    for key, title in catalog:
        group_id = f"rehearsal-{key}"
        projects[key] = teams.create_project(operator, team["id"], ProjectInput(
            name=title, bound_group_ids=[group_id],
            new_external_groups=[{"id": group_id, "platform": "feishu" if key == TARGET else "internal",
                                  "platformLabel": "飞书" if key == TARGET else "演练", "groupName": title,
                                  "isMultiProject": False}],
        ))["id"]
    with store.database.connect(write=True) as conn:
        conn.executemany("INSERT INTO memberships VALUES (?, ?, 'owner')",
                         [(operator["id"], project) for key, project in projects.items() if key != "shared"])
        store.database.bump_revision(conn)

    def submit(key, name, body):
        return store.queue_import(operator, projects[key], name, body, [], "project", "demo-import")["id"]

    primary = {}
    for key, title, content in originals:
        primary[key] = submit(key, title, content)

    replaced = {"campaign-618-archive-2", "campaign-flagship-archive-1"}
    before = None
    for index, container in enumerate(runtime["containers"], 1):
        if len(container["project_ids"]) != 1 or container["id"] in replaced:
            continue
        key = container["project_ids"][0]
        if key not in projects:
            continue
        prechange = container["id"] == "campaign-618-prechange"
        if container["kind"] != "document" and not prechange:
            continue
        content = (bundle / container["path"]).read_bytes().decode("utf-8")
        source_id = submit(key, f"{container['title']}（{index:03d}）.md", content)
        if prechange:
            before = source_id
    if not before:
        raise ValueError("the confirmed prechange source is missing")
    while store.process_next():
        pass
    while app.state.qa.retriever.index_next():
        pass
    with store.database.connect() as conn:
        count = conn.execute("SELECT count(*) FROM sources WHERE status = 'ready'").fetchone()[0]
        for source in (*primary.values(), before):
            if not conn.execute("SELECT 1 FROM qa_chunks WHERE source_id = ?", (source,)).fetchone():
                raise ValueError("required source is not indexed")
    accounts = root / "accounts.json"
    accounts.touch(mode=0o600, exist_ok=False)
    accounts.write_text(json.dumps({"owner": {"email": operator["email"], "password": owner_pass},
                                    "new": {"email": newcomer["email"], "password": hire_pass}},
                                   ensure_ascii=False, indent=2))
    info = {"team_id": team["id"], "invite": team["inviteCode"], "new_hire_id": newcomer["id"],
            "projects": projects, "primary": primary, "before": before, "indexed_sources": count}
    (root / "fixture.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    return {"projects": len(catalog), "indexed_sources": count, "workspace": str(root)}


def _seed_team(root, bundle):
    if not (root / "fixture.json").is_file() or root.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("choose an isolated workspace created by the demo seed command")
    fixture = json.loads((root / "fixture.json").read_bytes())
    actors = _bundle(bundle)["actors"]
    actor_ids = {person["id"] for person in actors}
    if actor_ids != DEMO_NAMES.keys() - {"demo-owner"} or len(actor_ids) != len(actors):
        raise ValueError("demo directory names do not match the frozen actor roster")
    store = BackendStore(root)
    teams = TeamService(store)
    team_id = fixture["team_id"]
    projects = fixture["projects"]
    with store.database.connect() as conn:
        team = conn.execute("""
            SELECT t.invite_code, m.user_id AS owner_id
            FROM teams t JOIN team_members m ON m.team_id = t.id AND m.role = 'owner'
            WHERE t.id = ?
        """, (team_id,)).fetchone()
        if team is None or team["invite_code"] != fixture["invite"]:
            raise ValueError("the workspace does not match the demo fixture")

    members = []
    for person in actors:
        if person["id"] == "new-joiner":
            continue
        email = _scenario_email(team_id, person["id"])
        with store.database.connect() as conn:
            actor = conn.execute("SELECT id, is_admin FROM users WHERE email = ?", (email,)).fetchone()
        if actor is None:
            actor = store.create_user(email, token_urlsafe(24))
        if actor["is_admin"]:
            raise ValueError("demo identity overlaps a platform administrator")
        teams.join(actor, fixture["invite"])
        members.append((actor["id"], person))

    grants = 0
    with store.database.connect(write=True) as conn:
        for user_id, person in members:
            for project, role in person["memberships"].items():
                if project != "shared" and project in projects:
                    _grant(conn, user_id, projects[project], role)
                    grants += 1
        directory = [(user_id, person["id"]) for user_id, person in members]
        directory.extend([(team["owner_id"], "demo-owner"), (fixture["new_hire_id"], "new-joiner")])
        conn.executemany("""
            INSERT INTO team_directory_profiles VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(team_id, user_id) DO UPDATE SET
                display_name = excluded.display_name, avatar_color = excluded.avatar_color,
                phone = excluded.phone, contact_email = excluded.contact_email,
                demo_feishu = excluded.demo_feishu, demo_wechat = excluded.demo_wechat
        """, [(team_id, user_id, *_directory_profile(person_id)) for user_id, person_id in directory])
        store.database.bump_revision(conn)
    return {"scenario_members": len(members), "project_grants": grants, "workspace": str(root)}


def _seed_space(root, bundle):
    if not (root / "fixture.json").is_file() or root.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("choose an isolated workspace created by the demo seed command")
    fixture = json.loads((root / "fixture.json").read_bytes())
    runtime = _bundle(bundle)
    app = create_app(root)
    store, mixed = app.state.store, app.state.mixed
    team_id, projects = fixture["team_id"], fixture["projects"]
    with store.database.connect() as conn:
        owner_id = conn.execute("SELECT user_id FROM team_members WHERE team_id = ? AND role = 'owner'",
                                (team_id,)).fetchone()[0]
        owner = store.actor_by_id(conn, owner_id)
        users = dict(conn.execute("SELECT email, id FROM users"))
    actors = {row["id"]: users[_scenario_email(team_id, row["id"])]
              for row in runtime["actors"] if row["id"] != "new-joiner"}
    actors["new-joiner"] = fixture["new_hire_id"]
    selected = {(key, kind) for key in (TARGET, "campaign-flagship") for kind in ("meeting", "chat")}
    archive_sources, profiles = [], []
    with store.database.connect(write=True) as conn:
        for source_id in fixture["primary"].values():
            profiles.append((source_id, "Workspace-Bench-Lite-cn", "info", "基准任务原件", None))
        for index, entry in enumerate(runtime["containers"], 1):
            if len(entry["project_ids"]) != 1:
                continue
            key, = entry["project_ids"]
            if key not in projects:
                continue
            kind = entry["kind"]
            stamp = datetime.fromisoformat(entry["available_at"]).timestamp()
            if kind == "document" or entry["id"] == "campaign-618-prechange":
                name = f"{entry['title']}（{index:03d}）.md"
                found = conn.execute("""
                    SELECT s.id FROM sources s JOIN jobs j ON j.source_id = s.id
                    WHERE s.project_id = ? AND s.name = ? AND s.imported_by = ? AND j.request_id = 'demo-import'
                """, (projects[key], name, owner_id)).fetchone()
                if found:
                    authors = {record["actor_id"] for record in entry["records"]}
                    if kind == "document" and len(authors) == 1:
                        author, = authors
                        label, color, *_ = _directory_profile(author)
                    else:
                        label, color = "会议纪要导入", "discovery"
                    profiles.append((found["id"], label, color, "历史资料导入", stamp))
                continue
            if (key, kind) not in selected:
                continue
            selected.remove((key, kind))
            project = projects[key]
            body = (bundle / entry["path"]).read_bytes()
            text = body.decode("utf-8")
            fingerprint = sha256(f"demo-archive:{team_id}:{entry['id']}".encode()).hexdigest()
            existing = conn.execute("""
                SELECT s.source_id FROM containers c JOIN segments g ON g.container_id = c.id
                JOIN source_projections s ON s.segment_id = g.id
                WHERE c.actor_id = ? AND c.fingerprint = ? AND s.retired = 0
            """, (owner_id, fingerprint)).fetchone()
            if existing:
                source_id = existing["source_id"]
            else:
                digest = store.blobs.put(body)
                readers = sorted({owner_id, *(actors[reader] for reader in entry["reader_ids"])})
                provenance = {record["id"]: (actors[record["actor_id"]],
                              datetime.fromisoformat(record["at"]).timestamp()) for record in entry["records"]}
                container = mixed._enqueue(conn, owner, entry["title"] + ".txt", kind, digest, fingerprint,
                                           [project], readers, {}, provenance, "demo-archive")
                origin = asdict(Origin(0, len(text)))
                segment = identifier()
                conn.execute("INSERT INTO segments VALUES (?, ?, 1, 'archive', 'demo_archive', ?, ?, '[]')",
                             (segment, container, json.dumps([project]), json.dumps(origin)))
                conn.execute("UPDATE containers SET status = 'classified', created_at = ? WHERE id = ?",
                             (stamp, container))
                source_id = mixed._project(conn, owner, segment, project, digest, "demo-archive")
            label, color = ("会议纪要导入", "discovery") if kind == "meeting" else ("群聊归档", "info")
            if kind == "chat":
                speakers = {record["actor_id"] for record in entry["records"]}
                conn.executemany("""
                    INSERT INTO space_source_speakers VALUES (?, ?, ?)
                    ON CONFLICT(source_id, speaker_key) DO UPDATE SET user_id = excluded.user_id
                """, [(source_id, speaker, actors[speaker]) for speaker in sorted(speakers)])
            detail = "历史会议纪要" if kind == "meeting" else "历史群聊记录"
            profiles.append((source_id, label, color, detail, stamp))
            archive_sources.append(source_id)
        if selected:
            raise ValueError("demo bundle is missing a representative meeting or chat")
        conn.executemany("""
            INSERT INTO space_source_profiles VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET label = excluded.label, avatar_color = excluded.avatar_color,
                detail = excluded.detail, recorded_at = excluded.recorded_at
        """, profiles)
        store.database.bump_revision(conn)
    while store.process_next():
        pass
    while app.state.qa.retriever.index_next():
        pass
    with store.database.connect() as conn:
        for source in archive_sources:
            if not conn.execute("SELECT 1 FROM qa_index_availability WHERE source_id = ?", (source,)).fetchone():
                raise ValueError("a historical archive is not indexed")
    return {"historical_archives": len(archive_sources), "source_profiles": len(profiles), "workspace": str(root)}


def _advance(root, phase):
    if not (root / "fixture.json").is_file():
        raise ValueError("expected an isolated demo workspace made by this command")
    fixture = json.loads((root / "fixture.json").read_bytes())
    store = BackendStore(root)
    state = json.loads((root / "accounts.json").read_bytes())
    password = state["new"]["password"]
    newcomer = store.authenticate(store.login(NEW_HIRE, password))
    if newcomer["id"] != fixture["new_hire_id"]:
        raise ValueError("demo account does not match its fixture")
    if phase == "team":
        TeamService(store).join(newcomer, fixture["invite"])
    else:
        projects = (["campaign-618"] if phase == "project" else
                    [key for key in fixture["projects"] if key != "shared"])
        with store.database.connect(write=True) as conn:
            if not conn.execute("SELECT 1 FROM team_members WHERE team_id = ? AND user_id = ?",
                                (fixture["team_id"], newcomer["id"])).fetchone():
                raise ValueError("join the team before granting rehearsal project roles")
            conn.executemany("INSERT OR IGNORE INTO memberships VALUES (?, ?, 'member')",
                             [(newcomer["id"], fixture["projects"][key]) for key in projects])
            store.database.bump_revision(conn)
    return {"phase": phase, "visible_projects": len(store.list_projects(newcomer)) - 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    modes = parser.add_subparsers(dest="command", required=True)
    seed = modes.add_parser("seed")
    seed.add_argument("--bundle", type=Path, default=BUNDLE)
    seed.add_argument("--workspace-bench", type=Path, default=WORKSPACE_BENCH)
    seed_team = modes.add_parser("seed-team", help="import scenario members into an isolated demo workspace")
    seed_team.add_argument("--bundle", type=Path, default=BUNDLE)
    seed_space = modes.add_parser("seed-space", help="import representative demo archives into Space")
    seed_space.add_argument("--bundle", type=Path, default=BUNDLE)
    advance = modes.add_parser("advance", help="apply local rehearsal roles without sending a Feishu event")
    advance.add_argument("phase", choices=("team", "project", "all"))
    args = parser.parse_args()
    if args.command == "seed":
        result = _seed(args.workspace, args.bundle, args.workspace_bench)
    elif args.command == "seed-team":
        result = _seed_team(args.workspace, args.bundle)
    elif args.command == "seed-space":
        result = _seed_space(args.workspace, args.bundle)
    else:
        result = _advance(args.workspace, args.phase)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
