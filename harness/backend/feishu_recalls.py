"""Verified, durable message withdrawal; never a business approval or cancellation."""

from time import time

from harness.channels.base import digest

from .store import StoreError


def message_key(event):
    return digest([event.application_id, event.workspace_id, event.conversation_id, event.message_id])


def require_event_available(connection, key):
    if connection.execute('SELECT 1 FROM feishu_message_recalls WHERE id=?', (key,)).fetchone():
        raise StoreError(410, 'feishu_message_recalled')


def require_room_message_available(connection, room_id, message_id, request_id):
    by_request = connection.execute('SELECT 1 FROM feishu_message_recalls WHERE id=?', (request_id,)).fetchone()
    if by_request or connection.execute('''SELECT 1 FROM feishu_room_origins o JOIN feishu_message_recalls r
        ON r.app_id=o.app_id AND r.tenant_id=o.tenant_id AND r.chat_id=o.chat_id
        WHERE o.room_id=? AND r.message_id=?''', (room_id, message_id)).fetchone():
        raise StoreError(404, 'not_found')


def accept_recall(store, event):
    """Call only after verified ingress and exact application/tenant validation.

    Keep tombstones even if intake has not yet seen the conversation. No room,
    user, membership or source is created from a recall callback.
    """
    if not event.message_id:
        return False
    key = message_key(event)
    with store.database.connect(write=True) as connection:
        inserted = connection.execute('''INSERT OR IGNORE INTO feishu_message_recalls
            (id,app_id,tenant_id,chat_id,message_id,source_event_id,recalled_at,received_at)
            VALUES (?,?,?,?,?,?,?,?)''', (key, event.application_id, event.workspace_id,
                event.conversation_id, event.message_id, event.source_event_id,
                event.occurred_at.timestamp() if event.occurred_at else None, time())).rowcount
        if not inserted:
            return False
        # Queued work is terminally denied. In-flight workers keep their leases
        # and hit the same tombstone gates before committing or delivering.
        connection.execute("""UPDATE feishu_events SET status='failed',error='feishu_message_recalled'
            WHERE id=? AND status='queued'""", (key,))
        connection.execute("""UPDATE feishu_deliveries SET status='failed',error='feishu_message_recalled'
            WHERE event_id=? AND status='queued'""", (key,))
        connection.execute("""UPDATE jobs SET status='failed',error='feishu_message_recalled',lease_token=NULL,lease_until=NULL
            WHERE status='queued' AND source_id IN (SELECT source_id FROM feishu_recalled_sources)""")
        connection.execute("""UPDATE sources SET status='failed'
            WHERE status='queued' AND id IN (SELECT source_id FROM feishu_recalled_sources)""")
        connection.execute("""UPDATE write_intakes SET status='failed',error='feishu_message_recalled'
            WHERE status='queued' AND source_id IN (SELECT source_id FROM feishu_recalled_sources)""")
        connection.execute("""UPDATE memory_extract_jobs SET status='skipped',error='feishu_message_recalled',completed_at=?
            WHERE status='queued' AND source_id IN (SELECT source_id FROM feishu_recalled_sources)""", (time(),))
        store.database.bump_access_revision(connection)
    store.cache.invalidate()
    return True
