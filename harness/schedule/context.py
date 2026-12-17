"""Current project evidence with bounded inputs and explicit source dependencies."""
from harness.backend.knowledge import active_version
from harness.backend.store import StoreError
from .admission import build_payload


def expand_source_dependencies(store, connection, actor, project_id, visibility, dependencies, *, limit=64):
    """Keep the full origin closure of derived sources; never trim permission dependencies."""
    result=dict(dependencies);pending=list(result);checked=set()
    while pending:
        sid=pending.pop()
        if sid in checked:continue
        if len(result)>limit:raise StoreError(409,'write_context_scope_too_large')
        source=store._source(connection,actor,sid)
        if (source['status']!='ready' or source['project_id']!=project_id or source['digest']!=result[sid]
                or (visibility=='project' and source['visibility']=='owners')):
            raise StoreError(404,'not_found')
        checked.add(sid)
        link=connection.execute('SELECT review_id,origin_source_id,origin_digest FROM schedule_review_publications WHERE source_id=?',(sid,)).fetchone()
        if link:
            parents=[(link['origin_source_id'],link['origin_digest'])]
            parents += [(r['source_id'],r['source_digest']) for r in connection.execute(
                'SELECT source_id,source_digest FROM schedule_review_dependencies WHERE review_id=?',(link['review_id'],))]
            for key,digest in parents:
                if key in result and result[key]!=digest:raise StoreError(409,'write_context_changed')
                if key not in result:result[key]=digest;pending.append(key)
    return result


def collect_context(store, reviews, connection, actor, source, text, *, now, previous=''):
    rules, pending, records = [], [], []
    sources = {}
    def readable(source_id):
        row = store._source(connection,actor,source_id)
        if (row['status']!='ready' or row['project_id']!=source['project_id']
                or (source['visibility']=='project' and row['visibility']=='owners')):
            raise StoreError(404,'not_found')
        sources[row['id']] = dict(row)
        return row
    active,args = active_version('p',(store.database.revision(connection),now))
    for row in connection.execute(f'''SELECT p.rule_key,p.source_id,p.version_id
            FROM knowledge_publications p WHERE p.project_id=? AND {active}
            ORDER BY p.revision DESC LIMIT 64''',(source['project_id'],*args)):
        try:
            entry = readable(row['source_id'])
        except StoreError:
            continue
        body = store.blobs.path(entry['digest']).read_text()
        rules.append({'id':row['version_id'],'rule_key':row['rule_key'], 'source_id':entry['id'],
                      'digest':entry['digest'],'text':body})
    for row in connection.execute('''SELECT id FROM schedule_reviews WHERE project_id=? AND status='pending'
            AND queued_at<=? ORDER BY queued_at DESC,id LIMIT 64''',(source['project_id'],now)):
        try:
            review,_ = reviews._read(connection,actor,row['id'])
            entry = readable(review['source_id'])
        except StoreError:
            continue
        pending.append({'id':review['id'],'statement':review['statement'],'status':review['status'],
                        'source_id':entry['id'],'digest':entry['digest'],
                        'rule_key':review['rule_key'],'content_digest':review['content_digest']})
    # Raw records are read through the same Store authorization as API/Chat.
    for row in connection.execute('''SELECT s.id FROM sources s JOIN jobs j ON j.source_id=s.id
            WHERE s.project_id=? AND s.status='ready' AND s.id!=? AND j.enqueued_at<=?
            AND NOT EXISTS(SELECT 1 FROM governed_sources g WHERE g.source_id=s.id)
            ORDER BY j.enqueued_at DESC,s.id LIMIT 64''',(source['project_id'],source['id'],now)):
        try:
            entry = readable(row['id'])
        except StoreError:
            continue
        body = store.blobs.path(entry['digest']).read_text()
        if len(body)<=1500:
            records.append({'id':entry['id'],'source_id':entry['id'],'digest':entry['digest'],'text':body})
    if previous:
        records.append({'id':'same-source-prefix','source_id':source['id'],
                        'digest':source['digest'],'text':previous[-1000:]})
    payload = build_payload(text,project_ids=[source['project_id']],rules=rules,reviews=pending,records=records)
    selected = {row['source_id'] for key in ('supplied_rules','supplied_reviews','context') for row in payload[key]}
    selected.discard(source['id'])
    # Flatten derived dependencies. SQL read gates then need no recursive source expansion.
    frontier = list(selected)
    while frontier:
        key = frontier.pop()
        linked = connection.execute('''SELECT review_id,origin_source_id FROM schedule_review_publications
                                      WHERE source_id=?''',(key,)).fetchone()
        extra = [] if linked is None else [linked['origin_source_id']]
        if linked:
            extra += [r[0] for r in connection.execute('SELECT source_id FROM schedule_review_dependencies WHERE review_id=?',
                                                       (linked['review_id'],))]
        for value in extra:
            if value == source['id'] or value in selected:
                continue
            readable(value)
            selected.add(value)
            frontier.append(value)
        if len(selected)>32:
            raise StoreError(409,'write_context_scope_too_large')
    return payload, {key:sources[key]['digest'] for key in sorted(selected)}
