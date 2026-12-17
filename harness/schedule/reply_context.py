"""Bounded exact reply resolution. Thread IDs are context hints, never grants."""
from harness.backend.knowledge import iso_time
from harness.backend.store import StoreError


MAX_REPLY_MESSAGES=8
MAX_REPLY_CHARACTERS=12000


def load_replies(store,connection,actor,room_id,project_id,visibility,messages):
    loaded={}
    dependencies={}
    size=0

    def coordinates(container_id):
        row=connection.execute('SELECT * FROM room_message_context WHERE container_id=?',(container_id,)).fetchone()
        return dict(row) if row else {}

    def resolve(event_id,path):
        nonlocal size
        if event_id in path:raise ValueError('reply_cycle')
        rows=connection.execute('''SELECT s.id,s.digest,g.container_id,m.event_id,u.email,
            COALESCE(p.occurred_at,c.created_at) occurred_at
            FROM room_messages m JOIN containers c ON c.id=m.container_id
            JOIN users u ON u.id=m.actor_id JOIN segments g ON g.container_id=m.container_id
            JOIN source_projections sp ON sp.segment_id=g.id AND sp.retired=0
            JOIN sources s ON s.id=sp.source_id
            LEFT JOIN container_record_provenance p ON p.container_id=m.container_id AND p.record_id=m.event_id
            WHERE m.room_id=? AND m.event_id=? AND s.project_id=?''',(room_id,event_id,project_id)).fetchall()
        if len(rows)!=1:raise ValueError('reply_unavailable')
        row=rows[0]
        source=store._source(connection,actor,row['id'])
        if source['status']!='ready' or (visibility=='project' and source['visibility']=='owners'):
            raise ValueError('reply_unavailable')
        if row['id'] in loaded:return [row['id'],*loaded[row['id']].get('reply_to_ids',[])]
        if len(loaded)>=MAX_REPLY_MESSAGES:raise ValueError('reply_budget')
        text=store.blobs.path(row['digest']).read_text(encoding='utf-8')
        size+=len(text)
        if size>MAX_REPLY_CHARACTERS:raise ValueError('reply_budget')
        meta=coordinates(row['container_id'])
        item={'id':row['id'],'at':iso_time(row['occurred_at']),'speaker':row['email'].split('@')[0],
              'text':text,'digest':row['digest'],'thread_id':meta.get('thread_id'),'reply_to_ids':[]}
        # Reserve before recursion; the path gate rejects cycles instead of treating them as cached successes.
        loaded[row['id']]=item
        linked=[]
        for key in dict.fromkeys(v for v in (meta.get('parent_message_id'),
                meta.get('root_message_id') if meta.get('root_message_id')!=event_id else None) if v):
            linked.extend(resolve(key,path|{event_id}))
        item['reply_to_ids']=list(dict.fromkeys(linked))
        dependencies[row['id']]=row['digest']
        return [row['id'],*item['reply_to_ids']]

    blocked=[]
    for message in messages:
        meta=coordinates(message['container_id'])
        message['thread_id']=meta.get('thread_id')
        message['reply_to_ids']=[]
        targets=list(dict.fromkeys(v for v in (meta.get('parent_message_id'),
            meta.get('root_message_id') if meta.get('root_message_id')!=message['event_id'] else None) if v))
        before=set(loaded)
        before_size=size
        try:
            linked=[]
            for target in targets:linked.extend(resolve(target,{message['event_id']}))
            message['reply_to_ids']=list(dict.fromkeys(linked))
            message['reply_context_state']='resolved' if targets else 'none'
        except (ValueError,StoreError):
            # Do not reveal whether a reference is missing, hidden, withdrawn or over budget.
            for key in set(loaded)-before:
                loaded.pop(key,None);dependencies.pop(key,None)
            size=before_size
            message['reply_context_state']='unavailable'
            blocked.append({'kind':'resolve_reference','quote_msg_id':message['id'],
                'quote':message['text'][:4000],'subject':None,'reason':'reply_context_unavailable'})
    return list(loaded.values()),dependencies,blocked
