"""Cached SQL statements must never cache a transaction, grant or live lease."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import unittest

from harness.backend.store import BackendStore


class ReadPoolTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.store=BackendStore(Path(temp.name))
        self.user=self.store.create_user('reader@pool.test','fixture-password')
        with self.store.database.connect(write=True) as c:
            c.execute("INSERT INTO projects VALUES ('p','test')")
            c.execute("INSERT INTO memberships VALUES (?,'p','owner')",(self.user['id'],))

    def test_lease_ends_and_next_transaction_sees_revocation(self):
        with self.store.database.connect() as c:
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'owner')
        with self.assertRaises(sqlite3.ProgrammingError):c.execute('SELECT 1')
        with self.store.database.connect(write=True) as writer:
            writer.execute("DELETE FROM memberships WHERE project_id='p'")
        with self.store.database.connect() as again:
            self.assertNotIn('p',self.store._project_roles(again,self.user))

    def test_current_snapshot_stays_consistent_but_next_scope_is_current(self):
        with self.store.database.connect() as c:
            self.assertIn('p',self.store._project_roles(c,self.user))
            with self.store.database.connect(write=True) as writer:
                writer.execute("DELETE FROM memberships WHERE project_id='p'")
            self.assertIn('p',self.store._project_roles(c,self.user))
        with self.store.database.connect() as c:self.assertNotIn('p',self.store._project_roles(c,self.user))

    def test_promoted_read_write_invalidates_same_transaction_role_cache(self):
        with self.store.database.connect() as c:
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'owner')
            c.execute("UPDATE memberships SET role='member' WHERE project_id='p'")
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'member')

    def test_temp_schema_and_trace_callbacks_do_not_escape_scope(self):
        sql=[]
        with self.store.database.connect() as c:
            c.set_trace_callback(sql.append)
            c.execute('CREATE TEMP TABLE private_temp(v TEXT)')
        n=len(sql)
        with self.store.database.connect() as c:
            c.execute('SELECT 1')
            with self.assertRaises(sqlite3.OperationalError):c.execute('SELECT * FROM private_temp')
        self.assertEqual(len(sql),n)

    def test_rollback_to_savepoint_cannot_leave_a_cached_promoted_role(self):
        with self.store.database.connect(write=True) as c:c.execute("UPDATE memberships SET role='member' WHERE project_id='p'")
        with self.store.database.connect() as c:
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'member')
            c.execute('SAVEPOINT temporary_role')
            c.execute("UPDATE memberships SET role='owner' WHERE project_id='p'")
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'owner')
            c.execute('ROLLBACK TO temporary_role')
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'member')

    def test_active_lease_keeps_original_thread_affinity(self):
        from concurrent.futures import ThreadPoolExecutor
        with self.store.database.connect() as c:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(lambda:c.execute('SELECT 1'))
                with self.assertRaises(sqlite3.ProgrammingError):future.result()

    def test_escaped_bound_method_and_cursor_cannot_use_a_later_lease(self):
        with self.store.database.connect() as c:
            execute=c.execute
            cursor=c.cursor()
            escaped=cursor.connection
            cursor.execute('SELECT 1')
        with self.store.database.connect() as other:
            with self.assertRaises(sqlite3.ProgrammingError):execute('SELECT 1')
            with self.assertRaises(sqlite3.ProgrammingError):cursor.fetchone()
            with self.assertRaises(sqlite3.ProgrammingError):escaped.execute('SELECT 1')
            self.assertEqual(other.execute('SELECT 2').fetchone()[0],2)

    def test_cursor_savepoint_rollback_invalidates_role_cache(self):
        with self.store.database.connect(write=True) as c:c.execute("UPDATE memberships SET role='member' WHERE project_id='p'")
        with self.store.database.connect() as c:
            cursor=c.cursor()
            cursor.execute('SAVEPOINT temporary_role')
            cursor.execute("UPDATE memberships SET role='owner' WHERE project_id='p'")
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'owner')
            cursor.execute('ROLLBACK TO temporary_role')
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'member')

    def test_lexical_cache_tracks_pinned_data_version_and_rollback(self):
        with self.store.database.connect() as c:
            stamp=(c.execute('PRAGMA data_version').fetchone()[0],c.total_changes)
            c.lexical_prefixes.lookup(stamp,'q')
            c.lexical_prefixes.save('q',[{'id':'source:1','tokens':'old'}])
            with self.store.database.connect(write=True) as other:
                other.execute("UPDATE memberships SET role='member' WHERE project_id='p'")
            self.assertEqual(c.execute('PRAGMA data_version').fetchone()[0],stamp[0])
            self.assertIsNotNone(c.lexical_prefixes.lookup(stamp,'q'))
        with self.store.database.connect() as c:
            current=(c.execute('PRAGMA data_version').fetchone()[0],c.total_changes)
            self.assertIsNone(c.lexical_prefixes.lookup(current,'q'))
            c.lexical_prefixes.save('q',[{'id':'source:1','tokens':'uncommitted'}])
            c.execute('SAVEPOINT temporary_cache');c.execute('ROLLBACK TO temporary_cache')
            self.assertIsNone(c.lexical_prefixes.lookup(current,'q'))

    def test_dbapi_factories_and_cursor_arraysize_keep_original_behavior(self):
        with self.store.database.connect() as c:
            self.assertIs(c.row_factory,sqlite3.Row)
            cursor=c.cursor();cursor.arraysize=2
            cursor.execute('SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3')
            self.assertEqual([r[0] for r in cursor.fetchmany()],[1,2])

    def test_direct_dbapi_rollback_cannot_preserve_an_uncommitted_grant(self):
        with self.store.database.connect(write=True) as c:c.execute("UPDATE memberships SET role='member' WHERE project_id='p'")
        with self.store.database.connect() as c:
            c.execute("UPDATE memberships SET role='owner' WHERE project_id='p'")
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'owner')
            c.rollback()
            self.assertEqual(self.store._project_roles(c,self.user)['p'],'member')


if __name__=='__main__':unittest.main()
