"""Per-operation provenance batching; no authorization result survives the read transaction."""

from collections import defaultdict
import json

from harness.ingestion.schema import PROJECTION_ACCESS


class VisibleEdges:
    def __init__(self,connection,actor_id,*,snapshot_revision=None,source_scope=None):
        self.connection,self.actor_id=connection,actor_id
        self.snapshot_revision,self.source_scope=snapshot_revision,source_scope
        self.references={};self.sources={}

    def prime(self,edges):
        ids=list(dict.fromkeys(e['id'] for e in edges if e['id'] not in self.references))
        if not ids:return
        for key in ids:self.references[key]=[]
        rows=self.connection.execute('''SELECT edge_id,source_id,source_digest,quote,recorded_at,chunk_ids_json,char_start,char_end
            FROM memory_edge_sources WHERE edge_id IN (SELECT value FROM json_each(?))
            ORDER BY recorded_at,source_id''',(json.dumps(ids),)).fetchall()
        needed=[]
        for row in rows:
            self.references[row['edge_id']].append(dict(row))
            if row['source_id'] not in self.sources:needed.append(row['source_id'])
        if not needed:return
        for sid in needed:self.sources[sid]=None
        extra,args=self.source_scope if self.source_scope else ('1',[])
        found=self.connection.execute(f'''SELECT s.id,s.project_id,s.visibility,s.digest,s.status
            FROM json_each(?) requested CROSS JOIN sources s ON s.id=requested.value WHERE s.status='ready'
            AND {PROJECTION_ACCESS} AND ({extra})''',(json.dumps(list(dict.fromkeys(needed))),self.actor_id,*args)).fetchall()
        for row in found:self.sources[row['id']]=dict(row)

    def visible(self,edge):
        if self.snapshot_revision is not None and edge['created_revision']>self.snapshot_revision:return None
        if edge['id'] not in self.references:self.prime([edge])
        refs=self.references.get(edge['id'])
        if not refs:return None
        for ref in refs:
            src=self.sources.get(ref['source_id'])
            if (src is None or src['project_id']!=edge['project_id'] or src['digest']!=ref['source_digest']
                    or (edge['visibility']=='project' and src['visibility']!='project')
                    or src['visibility'] not in ('project','owners')):
                return None
        return refs


def joined_edges(connection,where,args):
    return connection.execute(f'''SELECT e.*,subj.name AS subject_name,subj.lifecycle_status AS subject_lifecycle_status,
        obj.name AS object_name FROM memory_edges e JOIN memory_entities subj ON subj.id=e.subject_entity_id
        LEFT JOIN memory_entities obj ON obj.id=e.object_entity_id WHERE {where}''',args).fetchall()
