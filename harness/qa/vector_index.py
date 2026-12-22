"""Exact, partitioned vector storage adapter; authorization remains query-time SQL.

Only immutable vectors/IDs/norms are cached. No ACL, visibility or time decision is
cached. A future external adapter implements the same authorized-source contract.
"""

from array import array
from collections import OrderedDict
from dataclasses import dataclass
import math
from threading import RLock
from typing import Protocol
from weakref import WeakKeyDictionary

try:
    import numpy as np
except ImportError:  # existing dependency-free retrieval fallback
    np = None


SCHEMA = '''
CREATE TABLE IF NOT EXISTS vector_index_identity(singleton INTEGER PRIMARY KEY CHECK(singleton=1),identity TEXT NOT NULL);
INSERT OR IGNORE INTO vector_index_identity VALUES (1,lower(hex(randomblob(16))));
CREATE TABLE IF NOT EXISTS vector_partition_epochs(kind TEXT NOT NULL,project_id TEXT NOT NULL,epoch INTEGER NOT NULL,
    PRIMARY KEY(kind,project_id));
'''


def _bump(kind, project):
    return f"INSERT INTO vector_partition_epochs SELECT '{kind}',{project},1 WHERE {project} IS NOT NULL ON CONFLICT(kind,project_id) DO UPDATE SET epoch=epoch+1;"


for _table, _kind, _ref, _columns in (
    ('qa_chunks','chunks','source_id','id,source_id,vector'),
    ('qa_index','chunks','source_id','embedding_model'),
    ('memory_entity_vectors','entities','entity_id','entity_id,embedding_model,vector'),
):
    for _event in ('INSERT','UPDATE','DELETE'):
        _sides=('NEW','OLD') if _event=='UPDATE' else ('NEW',) if _event=='INSERT' else ('OLD',)
        _body=''
        for _side in _sides:
            _parent='sources' if _kind=='chunks' else 'memory_entities'
            _body+=_bump(_kind,f'(SELECT project_id FROM {_parent} WHERE id={_side}.{_ref})')
        _of=' OF '+_columns if _event=='UPDATE' else ''
        SCHEMA+=f'CREATE TRIGGER IF NOT EXISTS vector_epoch_{_table}_{_event} AFTER {_event}{_of} ON {_table} BEGIN {_body} END;\n'
for _table,_kind in (('sources','chunks'),('memory_entities','entities')):
    SCHEMA+=f'''CREATE TRIGGER IF NOT EXISTS vector_epoch_{_table}_project AFTER UPDATE OF project_id ON {_table}
        BEGIN {_bump(_kind,'OLD.project_id')}{_bump(_kind,'NEW.project_id')} END;
    CREATE TRIGGER IF NOT EXISTS vector_epoch_{_table}_delete AFTER DELETE ON {_table}
        BEGIN {_bump(_kind,'OLD.project_id')} END;\n'''
SCHEMA+='''CREATE TRIGGER IF NOT EXISTS vector_epoch_memory_entity_visibility AFTER UPDATE OF visibility ON memory_entities
    BEGIN '''+_bump('entities','OLD.project_id')+_bump('entities','NEW.project_id')+''' END;\n'''


class VectorIndex(Protocol):
    def search(self, connection, model: str, project_id: str, query, allowed_sources: set[str], pool: int,
               *, kind: str = 'chunks', visibility: str | None = None, positive_only: bool = False) -> list[str]: ...
    def scores(self,connection,model: str,project_id: str,query,allowed_sources: set[str],pool: int) -> list[tuple[str,float]]: ...
    def candidates(self,connection,model: str,projects: list[str],query,pool: int) -> list[tuple[str,str,float]]: ...


@dataclass(frozen=True)
class Partition:
    ids: tuple
    sources: tuple
    source_ordinals: object
    matrix: object
    norms: object
    byte_size: int


class NumpyVectorIndex:
    def __init__(self, *, max_bytes=512*1024*1024):
        self.max_bytes=max_bytes
        self._lock=RLock();self._cache=OrderedDict();self._bytes=0
        self.loads=0;self.hits=0

    def _partition(self,connection,model,project,dim,kind,visibility):
        identity=connection.execute('SELECT identity FROM vector_index_identity WHERE singleton=1').fetchone()[0]
        row=connection.execute('SELECT epoch FROM vector_partition_epochs WHERE kind=? AND project_id=?',(kind,project)).fetchone()
        epoch=row[0] if row else 0
        key=(identity,kind,model,project,dim,visibility)
        # Never publish state observed after writes in a transaction: its epoch
        # may roll back and later be reused by a different committed mutation.
        publish=connection.total_changes==0
        with self._lock:
            saved=self._cache.get(key)
            if publish and saved and saved[0]==epoch:
                self._cache.move_to_end(key);self.hits+=1;return saved[1]
            if kind=='chunks':
                rows=connection.execute('''SELECT c.id,c.source_id,c.vector FROM sources s JOIN qa_chunks c ON c.source_id=s.id
                    JOIN qa_index i ON i.source_id=s.id WHERE s.project_id=? AND i.embedding_model=?
                    AND c.vector IS NOT NULL ORDER BY c.id''',(project,model)).fetchall()
            else:
                rows=connection.execute('''SELECT v.entity_id AS id,e.id AS source_id,v.vector FROM memory_entities e
                    JOIN memory_entity_vectors v ON v.entity_id=e.id WHERE e.project_id=? AND e.visibility=?
                    AND v.embedding_model=? ORDER BY v.entity_id''',(project,visibility,model)).fetchall()
            rows=[r for r in rows if len(r['vector'])==dim*4]
            ids=tuple(r['id'] for r in rows)
            sources=tuple(dict.fromkeys(r['source_id'] for r in rows));positions={s:i for i,s in enumerate(sources)}
            if np is not None:
                matrix=np.frombuffer(b''.join(r['vector'] for r in rows),dtype=np.float32).reshape(len(rows),dim)
                norms=np.linalg.norm(matrix,axis=1)
                ordinal=np.asarray([positions[r['source_id']] for r in rows],dtype=np.int32)
                size=matrix.nbytes+norms.nbytes+ordinal.nbytes+sum(len(x)*2+80 for x in ids+sources)
            else:
                matrix=tuple(r['vector'] for r in rows);norms=None
                ordinal=tuple(positions[r['source_id']] for r in rows);size=sum(map(len,matrix))+sum(len(x)*2+80 for x in ids+sources)
            part=Partition(ids,sources,ordinal,matrix,norms,size);self.loads+=1
            if publish and size<=self.max_bytes:
                previous=self._cache.pop(key,None)
                if previous:self._bytes-=previous[1].byte_size
                while self._cache and self._bytes+size>self.max_bytes:
                    _,old=self._cache.popitem(last=False);self._bytes-=old[1].byte_size
                self._cache[key]=(epoch,part);self._bytes+=size
            return part

    def _rank(self,connection,model,project_id,query,allowed_sources,pool,*,kind='chunks',visibility=None,positive_only=False):
        if not allowed_sources or not query or pool<=0:return []
        part=self._partition(connection,model,project_id,len(query),kind,visibility)
        if not part.ids:return []
        if np is None:
            result=[]
            for key,ordinal,blob in zip(part.ids,part.source_ordinals,part.matrix):
                if part.sources[ordinal] not in allowed_sources:continue
                v=array('f');v.frombytes(blob)
                norm=math.sqrt(sum(x*x for x in v)*sum(x*x for x in query))
                score=sum(x*y for x,y in zip(v,query))/norm if norm else float('nan')
                if math.isfinite(score) and (not positive_only or score>0):result.append((key,score))
            return sorted(result,key=lambda x:(-x[1],x[0]))[:pool]
        q=np.asarray(query,dtype=np.float32)
        norms=part.norms*np.linalg.norm(q);dots=part.matrix@q
        usable=(norms>0)&np.isfinite(norms)&np.isfinite(dots)
        source_mask=np.fromiter((s in allowed_sources for s in part.sources),dtype=np.bool_,count=len(part.sources))
        usable &= source_mask[part.source_ordinals]
        scores=np.divide(dots,norms,out=np.zeros_like(dots),where=usable)
        if positive_only:usable &= scores>0
        indices=np.flatnonzero(usable)
        if len(indices)>pool:
            threshold=np.partition(scores[indices],len(indices)-pool)[len(indices)-pool]
            greater=indices[scores[indices]>threshold]
            ties=indices[scores[indices]==threshold][:pool-len(greater)]
            indices=np.concatenate((greater,ties))
        return [(part.ids[int(i)],float(scores[i])) for i in sorted(indices,key=lambda i:(-float(scores[i]),part.ids[int(i)]))[:pool]]

    def search(self,connection,model,project_id,query,allowed_sources,pool,*,kind='chunks',visibility=None,positive_only=False):
        return [key for key,_ in self._rank(connection,model,project_id,query,allowed_sources,pool,
            kind=kind,visibility=visibility,positive_only=positive_only)]

    def scores(self,connection,model,project_id,query,allowed_sources,pool):
        return self._rank(connection,model,project_id,query,allowed_sources,pool)

    def candidates(self,connection,model,projects,query,pool):
        """Untrusted ID/score prefix only. The retriever must apply live SQL ACL.

        A prefix can grow until enough authorized IDs are found; this is exact
        search, not ANN/candidate truncation. No source text is returned here.
        """
        from bisect import bisect_left
        result=[]
        for project in dict.fromkeys(projects):
            part=self._partition(connection,model,project,len(query),'chunks',None)
            scores=self.scores(connection,model,project,query,set(part.sources),pool)
            for key,score in scores:
                at=bisect_left(part.ids,key)
                source=part.sources[int(part.source_ordinals[at])]
                result.append((key,source,score))
        result.sort(key=lambda item:(-item[2],item[0]))
        return result[:pool]


_stores=WeakKeyDictionary()
_stores_lock=RLock()


def vector_index_for(store):
    if store is None:
        return NumpyVectorIndex()
    with _stores_lock:
        try:
            if store not in _stores:
                _stores[store] = NumpyVectorIndex()
            return _stores[store]
        except TypeError:
            return NumpyVectorIndex()
