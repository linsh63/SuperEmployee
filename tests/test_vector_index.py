"""Exact dense parity and SQL I/O contracts before introducing the cache backend."""

from concurrent.futures import ThreadPoolExecutor
import math
import random
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from harness.backend.storage import Database


class VectorIndexTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.db=Database(Path(temp.name))
        with self.db.connect(write=True) as c:
            c.execute("INSERT INTO users VALUES ('u','u@test','x',0)")
            for p in ('p','q'):c.execute('INSERT INTO projects VALUES (?,?)',(p,p))
            rng=random.Random(17)
            for i in range(80):
                project='p' if i<60 else 'q';sid=f's{i:03d}'
                c.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?)',(sid,project,sid,'d',sid,'owners' if i%5==0 else 'project','u','ready'))
                c.execute('INSERT INTO qa_index VALUES (?,?,?)',(sid,'fixture',1))
                values=[rng.uniform(-1,1) for _ in range(8)] if i%7 else [1.,0.,0.,0.,0.,0.,0.,0.]
                if i==3:values=[float('nan')]*8
                if i==4:values=[0.]*8
                c.execute('INSERT INTO qa_chunks VALUES (?,?,?,?,?,?,?)',(sid+':1',sid,1,'body',array('f',values).tobytes(),0,4))

    def legacy(self,c,project,allowed,query,pool):
        rows=c.execute('''SELECT x.id,x.source_id,x.vector FROM qa_chunks x JOIN sources s ON s.id=x.source_id
            JOIN qa_index i ON i.source_id=x.source_id WHERE s.project_id=? AND i.embedding_model='fixture' ''',(project,)).fetchall()
        rows=[r for r in rows if r['source_id'] in allowed and len(r['vector'])==len(query)*4]
        matrix=np.frombuffer(b''.join(r['vector'] for r in rows),dtype=np.float32).reshape(len(rows),len(query))
        q=np.asarray(query,dtype=np.float32);norms=np.linalg.norm(matrix,axis=1)*np.linalg.norm(q);dots=matrix@q
        usable=(norms>0)&np.isfinite(norms)&np.isfinite(dots)
        scores=np.divide(dots,norms,out=np.zeros_like(dots),where=usable)
        ranked=[(r['id'],v) for r,v,ok in zip(rows,scores.tolist(),usable.tolist()) if ok]
        return [k for k,_ in sorted(ranked,key=lambda x:(-x[1],x[0]))[:pool]]

    def test_exact_equivalence_full_subset_ties_invalid_and_multi_partition(self):
        from harness.qa.vector_index import NumpyVectorIndex
        idx=NumpyVectorIndex()
        with self.db.connect() as c:
            for p in ('p','q'):
                for allowed in ({f's{i:03d}' for i in range(80)},{'s000','s001','s007','s014'},set()):
                    for query in ([1.]+[0.]*7,[.1]*8,[0.]*8):
                        self.assertEqual(idx.search(c,'fixture',p,query,allowed,12),self.legacy(c,p,allowed,query,12))

    def test_warm_query_does_not_read_vector_blobs_and_authorization_is_not_cached(self):
        from harness.qa.vector_index import NumpyVectorIndex
        idx=NumpyVectorIndex();query=[1.]+[0.]*7
        with self.db.connect() as c:
            idx.search(c,'fixture','p',query,{'s000','s001'},8)
            sql=[];c.set_trace_callback(sql.append)
            found=idx.search(c,'fixture','p',query,{'s001'},8)
            self.assertEqual(found,['s001:1'])
            self.assertFalse(any('x.vector' in q or 'c.vector' in q for q in sql),sql)

    def test_direct_sql_vector_changes_and_rollback_are_visible_across_connections(self):
        from harness.qa.vector_index import NumpyVectorIndex
        idx=NumpyVectorIndex();q=[1.]+[0.]*7
        with self.db.connect() as c:self.assertEqual(idx.search(c,'fixture','p',q,{'s000'},2),['s000:1'])
        with self.db.connect(write=True) as c:c.execute("UPDATE qa_chunks SET vector=NULL WHERE id='s000:1'")
        with self.db.connect() as c:self.assertEqual(idx.search(c,'fixture','p',q,{'s000'},2),[])
        try:
            with self.db.connect(write=True) as c:
                c.execute("UPDATE qa_chunks SET vector=? WHERE id='s000:1'",(array('f',q).tobytes(),))
                self.assertEqual(idx.search(c,'fixture','p',q,{'s000'},2),['s000:1'])
                raise RuntimeError('rollback')
        except RuntimeError:pass
        with self.db.connect() as c:self.assertEqual(idx.search(c,'fixture','p',q,{'s000'},2),[])

    def test_concurrent_readers_have_identical_results(self):
        from harness.qa.vector_index import NumpyVectorIndex
        idx=NumpyVectorIndex()
        def search(_):
            with self.db.connect() as c:return idx.search(c,'fixture','p',[1.]+[0.]*7,{f's{i:03d}' for i in range(60)},20)
        with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(search,range(12)))
        self.assertTrue(all(r==results[0] for r in results))

    def test_entity_visibility_move_refreshes_both_partitions(self):
        from harness.qa.vector_index import NumpyVectorIndex
        idx=NumpyVectorIndex()
        with self.db.connect(write=True) as c:
            c.execute("INSERT INTO memory_entities(id,team_id,project_id,visibility,scope_kind,canonical_key,name,entity_type,aliases_json,created_at,updated_at) VALUES ('entity','','p','project','project','entity','entity','other','[]',0,0)")
            c.execute('INSERT INTO memory_entity_vectors VALUES (?,?,?,?,?)',('entity','fixture',array('f',[1.,0.]).tobytes(),'d',0))
        with self.db.connect() as c:
            self.assertEqual(idx.search(c,'fixture','p',[1.,0.],{'entity'},4,kind='entities',visibility='owners'),[])
        with self.db.connect(write=True) as c:c.execute("UPDATE memory_entities SET visibility='owners' WHERE id='entity'")
        with self.db.connect() as c:
            self.assertEqual(idx.search(c,'fixture','p',[1.,0.],{'entity'},4,kind='entities',visibility='owners'),['entity'])

    def test_store_none_and_non_weakref_stubs_do_not_crash_caches(self):
        from harness.operating_memory.resources import Resources, resources_for
        from harness.qa.retrieval import SQLiteRetriever
        from harness.qa.vector_index import NumpyVectorIndex, vector_index_for

        self.assertIsInstance(vector_index_for(None), NumpyVectorIndex)
        self.assertIsInstance(vector_index_for({}), NumpyVectorIndex)
        self.assertIsInstance(resources_for(None), Resources)
        self.assertIsInstance(resources_for({}), Resources)
        retriever = SQLiteRetriever(None, None, reranker=None)
        self.assertIsInstance(retriever.vector_index, NumpyVectorIndex)


if __name__=='__main__':unittest.main()
