"""Reconcile a managed project's access with its authoritative Feishu main group.

memberships remains the effective ACL consumed throughout the application. The
scoped access record preserves provenance and the role across leave/rejoin; it is
not an independent permission that can survive departure from the main group.
"""

from time import time


def identity_map(conn, project, room, bootstrap=()):
    """Resolve only this team's verified identities and explicitly configured users."""
    team = project["team_id"]
    members = {row[0] for row in conn.execute("SELECT user_id FROM team_members WHERE team_id = ?", (team,))}
    identities = {key: user for key, user in dict(bootstrap).items() if user in members}
    for row in conn.execute("""
        SELECT open_id, user_id FROM team_feishu_identities
        WHERE team_id = ? AND app_id = ? AND tenant_id = ?
    """, (team, room["app_id"], room["tenant_id"])):
        # A verified database identity takes precedence over a stale startup map.
        identities = {key: user for key, user in identities.items()
                      if user != row["user_id"] and key != row["open_id"]}
        if row["user_id"] in members:
            identities[row["open_id"]] = row["user_id"]
    return identities


def _scope(project, room, user_id):
    return (project["project_id"], user_id, room["app_id"], room["tenant_id"], room["chat_id"])


def _prior(conn, scope):
    return conn.execute("""
        SELECT role, active FROM feishu_project_access
        WHERE project_id = ? AND user_id = ? AND app_id = ? AND tenant_id = ? AND chat_id = ?
    """, scope).fetchone()


def record_access(conn, project, room, user_id, open_id, role, active):
    scope = _scope(project, room, user_id)
    previous = _prior(conn, scope)
    if previous and previous["role"] == role and previous["active"] == int(active):
        return False
    conn.execute("""
        INSERT INTO feishu_project_access
            (project_id, user_id, app_id, tenant_id, chat_id, open_id, role, active, observed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(project_id, user_id, app_id, tenant_id, chat_id) DO UPDATE SET
            open_id = excluded.open_id, role = excluded.role, active = excluded.active,
            observed_at = excluded.observed_at
    """, (*scope, open_id, role, int(active), time()))
    return True


def revoke_access(conn, project, room, user_id, open_id):
    previous = _prior(conn, _scope(project, room, user_id))
    effective = conn.execute("SELECT role FROM memberships WHERE project_id = ? AND user_id = ?",
                             (project["project_id"], user_id)).fetchone()
    role = effective["role"] if effective else previous["role"] if previous else "member"
    changed = record_access(conn, project, room, user_id, open_id, role, False)
    removed = conn.execute("DELETE FROM memberships WHERE project_id = ? AND user_id = ?",
                           (project["project_id"], user_id)).rowcount
    return bool(removed or changed)


def grant_access(conn, project, room, user_id, open_id):
    previous = _prior(conn, _scope(project, room, user_id))
    effective = conn.execute("SELECT role FROM memberships WHERE project_id = ? AND user_id = ?",
                             (project["project_id"], user_id)).fetchone()
    role = effective["role"] if effective else previous["role"] if previous else "member"
    granted = conn.execute("""
        INSERT INTO memberships(user_id, project_id, role) VALUES (?, ?, ?)
        ON CONFLICT(user_id, project_id) DO NOTHING
    """, (user_id, project["project_id"], role)).rowcount
    changed = record_access(conn, project, room, user_id, open_id, role, True)
    return bool(granted or changed)


def roster_is_current(conn, project, room, started_at):
    return not conn.execute("""
        SELECT 1 FROM feishu_project_access
        WHERE project_id = ? AND app_id = ? AND tenant_id = ? AND chat_id = ? AND observed_at > ?
    """, (project["project_id"], room["app_id"], room["tenant_id"], room["chat_id"], started_at)).fetchone()


def reconcile_roster(conn, project, room, roster, *, bootstrap=(), started_at=None):
    """Never infer absence from a partial, truncated or failed platform roster."""
    if not roster.complete or project["archived_at"] is not None or project["main_group_id"] != room["chat_id"]:
        return False
    if conn.execute("""SELECT 1 FROM feishu_group_states WHERE app_id=? AND tenant_id=? AND chat_id=?
                       AND status!='active'""", (room["app_id"],room["tenant_id"],room["chat_id"])).fetchone():
        return False
    if started_at is not None and not roster_is_current(conn, project, room, started_at):
        return False
    # A foreign-tenant or non-open_id list cannot establish this binding's membership.
    if any(member.namespace != "open_id" or member.tenant_id not in (None, room["tenant_id"])
           for member in roster.members):
        return False
    present = {member.id for member in roster.members}
    changed = False
    for open_id, user_id in identity_map(conn, project, room, bootstrap).items():
        if open_id not in present:
            changed = revoke_access(conn, project, room, user_id, open_id) or changed
        else:
            previous = _prior(conn, _scope(project, room, user_id))
            effective = conn.execute("SELECT 1 FROM memberships WHERE project_id = ? AND user_id = ?",
                                     (project["project_id"], user_id)).fetchone()
            # New join authorization still follows the verified join flow. Reconciliation
            # can recover an existing member after a missed rejoin or a restart.
            if effective or previous:
                changed = grant_access(conn, project, room, user_id, open_id) or changed
    return changed
