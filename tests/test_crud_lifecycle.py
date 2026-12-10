"""CRUD must propagate through permissions, work queues and concurrent revisions."""

import unittest
from time import time

from tests import test_space as space
from tests import test_feishu_live_meetings as meetings
from tests import test_feishu_minutes as minutes


class CrudDependencyTests(unittest.TestCase):
    setUp=space.SpaceTests.setUp
    account=space.SpaceTests.account
    call=space.SpaceTests.call
    create=space.SpaceTests.create
    drain=space.SpaceTests.drain
    list=space.SpaceTests.list

    def project(self,name,group):
        project=self.call('POST',f'/teams/{self.key}/projects',self.owner,201,{
            'name':name,'bound_group_ids':[group],'new_external_groups':[{
                'id':group,'platform':'internal','platformLabel':'站内','groupName':name,'isMultiProject':False}]})['id']
        with self.store.database.connect(write=True) as conn:
            for token in (self.owner,self.reader):
                actor=self.store.authenticate(token)
                conn.execute("INSERT INTO memberships VALUES (?,?,'member')",(actor['id'],project))
        return project

    def revision(self,token=None):
        return self.call('GET','/auth/access-revision',token or self.owner)

    def test_team_metadata_has_a_separate_refresh_marker(self):
        before=self.revision()
        self.assertIsInstance(before.get('team_revision'),int)
        self.call('PATCH',f'/teams/{self.key}',self.owner,204,{'name':'新团队名称'})
        after=self.revision()
        self.assertGreater(after['team_revision'],before['team_revision'])
        self.assertEqual(after['revision'],before['revision'],'A rename must not clear active answers')

    def test_role_demotion_notifies_cached_clients_even_if_project_ids_unchanged(self):
        actor=self.store.authenticate(self.reader)
        path=f'/teams/{self.key}/members/{actor["id"]}'
        self.call('PATCH',path,self.owner,204,{'role':'admin'})
        before=self.revision(self.reader)['revision']
        self.call('PATCH',path,self.owner,204,{'role':'member'})
        self.assertGreater(self.revision(self.reader)['revision'],before)

    def test_removing_member_invalidates_all_team_access_and_keeps_other_team(self):
        actor=self.store.authenticate(self.reader)
        other=self.call('POST','/teams',self.reader,201,{'name':'其他团队'})
        before=self.revision(self.reader)['revision']
        self.call('DELETE',f'/teams/{self.key}/members/{actor["id"]}',self.owner,204)
        self.assertGreater(self.revision(self.reader)['revision'],before)
        self.assertEqual([team['id'] for team in self.call('GET','/teams',self.reader)],[other['id']])

    def test_delete_withdraws_evidence_and_notifies_open_chat(self):
        item=self.create('协作.md','应当撤下的旧事实',tags=['通用']);self.drain()
        source=self.call('GET',f'/space/items/{item["id"]}',self.reader)['sourceIds'][0]
        before=self.revision(self.reader)['revision']
        self.call('DELETE',f'/space/items/{item["id"]}',self.owner,204)
        self.call('GET',f'/sources/{source}/raw',self.reader,404)
        self.assertGreater(self.revision(self.reader)['revision'],before)

    def test_deleting_pending_document_cancels_jobs_without_deleting_history(self):
        item=self.create('待处理.md','未完成收录',tags=['通用'])
        self.call('DELETE',f'/space/items/{item["id"]}',self.owner,204)
        with self.store.database.connect() as conn:
            rows=conn.execute('''SELECT j.status,j.lease_token FROM jobs j JOIN space_sources x ON x.source_id=j.source_id
                WHERE x.item_id=?''',(item['id'],)).fetchall()
            self.assertTrue(rows)
            self.assertTrue(all(row['status']=='failed' and row['lease_token'] is None for row in rows))
            self.assertTrue(conn.execute('SELECT 1 FROM space_items WHERE id=?',(item['id'],)).fetchone())

    def test_document_revision_rejects_stale_content_and_supports_safe_duplicate(self):
        item=self.create('协作.md','最初正文',tags=['通用']);self.drain()
        first=self.call('GET',f'/space/items/{item["id"]}',self.reader)
        self.assertIsInstance(first.get('revision'),int)
        path=f'/space/items/{item["id"]}'
        body={'title':'协作.md','content':'第一位同事的修改','expected_revision':first['revision']}
        changed=self.call('PUT',path,self.owner,body=body)
        self.assertGreater(changed['revision'],first['revision'])
        duplicate=self.call('PUT',path,self.owner,body=body)
        self.assertEqual(duplicate['revision'],changed['revision'])
        self.call('PUT',path,self.reader,409,{**body,'content':'过时的正文覆盖'})
        self.drain()
        self.assertEqual(self.call('GET',path,self.reader)['content'],'第一位同事的修改')

    def test_document_activation_notifies_content_refresh_without_revoking_membership(self):
        item=self.create('规则.md','旧事实',tags=['通用']);self.drain()
        before=self.revision(self.reader)
        self.assertIsInstance(before.get('content_revision'),int)
        self.call('PUT',f'/space/items/{item["id"]}',self.owner,body={'title':'规则.md','content':'新事实'})
        self.drain()
        after=self.revision(self.reader)
        self.assertGreater(after['content_revision'],before['content_revision'])
        self.assertEqual(after['revision'],before['revision'])

    def test_scope_removal_notifies_other_browsers(self):
        item=self.create('规则.md','私有化正文',tags=['通用']);self.drain()
        before=self.revision(self.reader)['revision']
        self.call('PATCH',f'/space/items/{item["id"]}/tags',self.owner,204,{'tags':[]})
        self.call('GET',f'/space/items/{item["id"]}',self.reader,404)
        self.assertGreater(self.revision(self.reader)['revision'],before)

    def test_archiving_one_scope_does_not_block_other_scopes_pending_document(self):
        first=self.project('项目甲','a');second=self.project('项目乙','b')
        item=self.create('共享.md','原始正文',tags=['项目甲','项目乙']);self.drain()
        self.call('PUT',f'/space/items/{item["id"]}',self.owner,body={'title':'共享.md','content':'两项目共享的新正文'})
        self.call('DELETE',f'/teams/{self.key}/projects/{first}',self.owner,204)
        self.drain()
        current=self.call('GET',f'/space/items/{item["id"]}',self.reader)
        self.assertEqual(current['content'],'两项目共享的新正文')
        self.assertEqual(current['tags'],['项目乙'])
        visible={row['id'] for row in self.call('GET','/projects',self.reader)}
        self.assertIn(second,visible)
        self.assertNotIn(first,visible)

    def test_latest_pending_edit_cancels_only_superseded_jobs(self):
        item=self.create('共享.md','原始正文',tags=['通用']);self.drain()
        path=f'/space/items/{item["id"]}'
        self.call('PUT',path,self.owner,body={'title':'共享.md','content':'不再需要的中间稿'})
        self.call('PUT',path,self.owner,body={'title':'共享.md','content':'最终稿'})
        with self.store.database.connect() as conn:
            rows=conn.execute('''SELECT x.version,j.status FROM jobs j JOIN space_sources x ON x.source_id=j.source_id
                WHERE x.item_id=? ORDER BY x.version''',(item['id'],)).fetchall()
            self.assertEqual([(r[0],r[1]) for r in rows],[(1,'succeeded'),(2,'failed'),(3,'queued')])

    def test_stale_source_replacement_cannot_drop_another_admins_addition(self):
        project=self.project('项目','primary')
        path=f'/teams/{self.key}/projects/{project}/data-sources'
        def payload(group):
            return {'data_sources':[{'id':group,'kind':'group_chat','provider':'internal','providerLabel':'站内','name':group,'externalRefId':group}],
                    'new_external_groups':[{'id':group,'platform':'internal','platformLabel':'站内','groupName':group,'isMultiProject':True}],
                    'expected_data_sources':[]}
        self.call('PUT',path,self.owner,204,payload('source-a'))
        self.call('PUT',path,self.owner,409,payload('source-b'))
        with self.store.database.connect() as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM team_groups WHERE id='source-b'").fetchone())
        self.assertEqual(self.call('GET','/teams',self.owner)[0]['projects'][0]['dataSources'][0]['id'],'source-a')

    def test_later_edits_do_not_enqueue_work_for_an_archived_scope(self):
        first=self.project('项目甲','a');second=self.project('项目乙','b')
        item=self.create('共享.md','原始正文',tags=['项目甲','项目乙']);self.drain()
        self.call('DELETE',f'/teams/{self.key}/projects/{first}',self.owner,204)
        self.call('PUT',f'/space/items/{item["id"]}',self.owner,body={'title':'共享.md','content':'只在乙项目继续维护'})
        with self.store.database.connect() as conn:
            queued={row[0] for row in conn.execute("SELECT s.project_id FROM sources s JOIN jobs j ON j.source_id=s.id WHERE j.status='queued'")}
            self.assertEqual(queued,{second})

    def test_personal_tag_mutations_refresh_other_browsers_without_revoking_access(self):
        before=self.call('GET',f'/space/revision?team_id={self.key}',self.owner)['revision']
        access=self.revision()['revision']
        self.call('POST',f'/space/tags?team_id={self.key}',self.owner,201,{'tag':'待跟进','scope':'personal'})
        self.assertGreater(self.call('GET',f'/space/revision?team_id={self.key}',self.owner)['revision'],before)
        self.assertEqual(self.revision()['revision'],access)

    def test_failed_document_ingest_is_visible_and_same_save_can_retry(self):
        item=self.create('失败稿.md','原文无需篡改',tags=['通用'])
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE jobs SET status='failed',error='source_parse_failed'")
            conn.execute("UPDATE sources SET status='failed'")
        current=self.call('GET',f'/space/items/{item["id"]}',self.owner)
        self.assertEqual(current['ingestState'],'failed')
        changed=self.call('PUT',f'/space/items/{item["id"]}',self.owner,body={
            'title':'失败稿.md','content':'原文无需篡改','expected_revision':current['revision']})
        self.assertGreater(changed['revision'],current['revision'])
        self.drain()
        self.assertEqual(self.call('GET',f'/space/items/{item["id"]}',self.owner)['ingestState'],'ready')

    def test_abandoned_unpublished_edit_does_not_lock_the_remaining_team_out(self):
        item=self.create('协作.md','已发布正文',tags=['通用']);self.drain()
        before=self.call('GET',f'/space/items/{item["id"]}',self.owner)
        self.call('PUT',f'/space/items/{item["id"]}',self.reader,body={'title':'协作.md','content':'离队同事未发布的草稿'})
        user=self.store.authenticate(self.reader)
        self.call('DELETE',f'/teams/{self.key}/members/{user["id"]}',self.owner,204)
        self.call('PUT',f'/space/items/{item["id"]}',self.owner,body={
            'title':'协作.md','content':'剩余团队继续维护','expected_revision':before['revision']})
        self.drain()
        self.assertEqual(self.call('GET',f'/space/items/{item["id"]}',self.owner)['content'],'剩余团队继续维护')

    def test_archive_releases_a_revision_already_indexed_for_the_remaining_scope(self):
        first=self.project('项目甲','a');second=self.project('项目乙','b')
        item=self.create('共享.md','旧正文',tags=['项目甲','项目乙']);self.drain()
        self.call('PUT',f'/space/items/{item["id"]}',self.owner,body={'title':'共享.md','content':'已为乙完成索引的新正文'})
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE jobs SET status='running',lease_token='paused-worker',lease_until=? WHERE source_id IN (SELECT id FROM sources WHERE project_id=? AND status='queued')",(time()+60,first))
        self.assertTrue(self.store.process_next())
        self.assertTrue(self.app.state.qa.retriever.index_next())
        self.assertEqual(self.call('GET',f'/space/items/{item["id"]}',self.reader)['content'],'旧正文')
        self.call('DELETE',f'/teams/{self.key}/projects/{first}',self.owner,204)
        self.assertEqual(self.call('GET',f'/space/items/{item["id"]}',self.reader)['content'],'已为乙完成索引的新正文')


class ArchiveMeetingTests(unittest.TestCase):
    setUp=meetings.LiveMeetingsTests.setUp
    account=meetings.LiveMeetingsTests.account
    request=meetings.LiveMeetingsTests.request
    project=meetings.LiveMeetingsTests.project
    binding=meetings.LiveMeetingsTests.binding
    payload=meetings.LiveMeetingsTests.payload
    invite=meetings.LiveMeetingsTests.invite
    captions=meetings.LiveMeetingsTests.captions
    end=meetings.LiveMeetingsTests.end

    def test_archiving_only_project_prevents_an_existing_manual_invitation_join(self):
        self.binding();self.worker.accept(self.invite())
        self.request('DELETE',f'{self.project_path}/{self.project_id}',204)
        self.worker.process_next();self.transport.assert_not_called()

    def test_archiving_one_project_preserves_other_projects_shared_meeting(self):
        other=self.project('另一个项目','other')
        with self.store.database.connect(write=True) as conn:
            conn.execute("INSERT INTO memberships VALUES (?,?,'member')",(self.owner['id'],other))
        self.binding();self.binding(project=other);self.worker.accept(self.invite())
        self.request('DELETE',f'{self.project_path}/{self.project_id}',204)
        self.worker.process_next();self.transport.assert_called_once()


class ArchiveImportTests(unittest.TestCase):
    setUp=minutes.FeishuMinutesTests.setUp
    call=minutes.FeishuMinutesTests.call
    bind=minutes.FeishuMinutesTests.bind

    def test_archiving_project_deactivates_pending_minutes(self):
        self.bind();self.call('DELETE',self.path,self.owner,204)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT active FROM feishu_meeting_imports').fetchone()[0],0)

    def test_archiving_project_closes_queued_source_configuration_requests(self):
        result=self.call('POST',self.path+'/source-requests',self.owner,202,{'data_sources':[{
            'id':'pending','kind':'meeting','provider':'feishu_minutes','providerLabel':'飞书妙记','name':minutes.URL}]})
        self.call('DELETE',self.path,self.owner,204)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT status FROM team_project_creation_requests WHERE id=?',(result['id'],)).fetchone()[0],'failed')
