"""Stage-0 API acceptance of CRUD paths already exposed by the product."""
import unittest
from harness.backend import create_app
from harness.backend.teams import TeamService
import audit_system_integrity as fixtures


class CrudContractAcceptance(fixtures.AuditFixture):
    def checked(self, method, path, token, expected=200, body=None):
        response=self.request(method,path,token,body)
        self.assertEqual(response.status_code,expected,response.text)
        return response.json() if response.content else None

    def test_team_metadata_and_member_role_update_are_persisted(self):
        path=f'/teams/{self.team["id"]}'
        self.checked('PATCH',path,self.owner_token,204,{'name':'updated team'})
        self.checked('PATCH',path+f'/members/{self.reader["id"]}',self.owner_token,204,{'role':'admin'})
        self.checked('PATCH',path,self.reader_token,204,{'name':'admin rename'})
        self.checked('DELETE',path+f'/members/{self.owner["id"]}',self.reader_token,403)
        current=self.checked('GET','/teams',self.owner_token)[0]
        self.assertEqual(current['name'],'admin rename')
        self.assertEqual(next(x['role'] for x in current['members'] if x['userId']==self.reader['id']),'admin')

    def test_team_removal_revokes_common_and_project_raw_access(self):
        path=f'/teams/{self.team["id"]}/members/{self.reader["id"]}'
        self.checked('DELETE',path,self.owner_token,204)
        self.assertEqual(self.checked('GET','/teams',self.reader_token),[])
        self.checked('GET',f'/sources/{self.source}/raw',self.reader_token,404)
        self.checked('GET',f'/space/items?team_id={self.team["id"]}',self.reader_token,404)

    def test_project_metadata_changes_and_archive_revoke_member_read(self):
        path=f'/teams/{self.team["id"]}/projects/{self.project}'
        self.checked('PATCH',path,self.reader_token,403,{'name':'unauthorized'})
        self.checked('PATCH',path,self.owner_token,204,{'name':'renamed project','description':'updated description'})
        team=self.checked('GET','/teams',self.owner_token)[0]
        self.assertEqual(team['projects'][0]['name'],'renamed project')
        self.checked('DELETE',path,self.owner_token,204)
        self.checked('GET',f'/sources/{self.source}/raw',self.reader_token,404)
        self.assertEqual(self.checked('GET','/teams',self.owner_token)[0]['projects'],[])

    def test_document_crud_reindexes_and_revokes_deleted_source(self):
        item=self.checked('POST','/space/documents',self.owner_token,201,
            {'team_id':self.team['id'],'title':'draft.md','content':'old unique phrase','tags':['通用']})
        self.drain()
        path='/space/items/'+item['id']
        current=self.checked('GET',path,self.reader_token)
        old=current['sourceIds'][0]
        self.checked('PUT',path,self.reader_token,200,{'title':'updated.md','content':'new unique phrase'})
        self.drain()
        self.assertEqual(self.checked('GET',path,self.owner_token)['content'],'new unique phrase')
        self.checked('GET',f'/sources/{old}/raw',self.reader_token,404)
        self.checked('PATCH',path+'/rename',self.owner_token,204,{'title':'final.md'})
        self.drain()
        final=self.checked('GET',path,self.reader_token)
        self.assertEqual(final['title'],'final.md')
        source=final['sourceIds'][0]
        self.checked('DELETE',path,self.reader_token,204)
        self.checked('GET',path,self.owner_token,404)
        self.checked('GET',f'/sources/{source}/raw',self.owner_token,404)

    def test_private_document_is_not_visible_to_another_member(self):
        item=self.checked('POST','/space/documents',self.owner_token,201,
            {'team_id':self.team['id'],'title':'private.md','content':'private body','tags':[]})
        self.checked('GET','/space/items/'+item['id'],self.reader_token,404)

    def test_collaboration_scope_and_personal_tag_changes_persist(self):
        item=self.checked('POST','/space/documents',self.owner_token,201,
            {'team_id':self.team['id'],'title':'tagged.md','content':'tagged body','tags':['通用']})
        self.drain()
        path='/space/items/'+item['id']
        self.checked('PATCH',path+'/tags',self.reader_token,204,{'personal_tags':['read later']})
        self.assertIn('read later',self.checked('GET',path,self.reader_token)['personalTags'])
        self.assertNotIn('read later',self.checked('GET',path,self.owner_token)['personalTags'])

    def test_chat_greeting_history_rename_delete_use_real_storage(self):
        session='audit-conversation'
        answer=self.checked('POST','/chat/ask',self.reader_token,200,
            {'team_id':self.team['id'],'session_id':session,'content':'你好'})
        self.assertIn('你好',answer['answer'])
        path=f'/chat/sessions/{session}?team_id={self.team["id"]}'
        self.checked('PATCH',path,self.reader_token,204,{'title':'renamed conversation'})
        rows=self.checked('GET',f'/chat/sessions?team_id={self.team["id"]}',self.reader_token)
        self.assertEqual(rows[0]['title'],'renamed conversation')
        self.checked('PATCH',path,self.owner_token,404,{'title':'other user cannot rename'})
        self.checked('DELETE',path,self.reader_token,204)
        self.assertEqual(self.checked('GET',f'/chat/sessions?team_id={self.team["id"]}',self.reader_token),[])

    def test_api_session_logout_revokes_token(self):
        self.checked('GET','/auth/me',self.reader_token)
        self.checked('POST','/auth/logout',self.reader_token,204)
        self.checked('GET','/auth/me',self.reader_token,401)

    def test_server_restart_preserves_groups_identity_and_documents(self):
        app=create_app(self.root,qa_model=fixtures.AnswerModel(),embedder=fixtures.Embeddings(),feishu_setup=self.setup)
        service=TeamService(app.state.store,self.setup)
        team=service.list(self.reader)[0]
        self.assertEqual(team['projects'][0]['boundGroupIds'],['oc_a'])
        self.assertEqual(next(x['feishuId'] for x in team['members'] if x['userId']==self.reader['id']),'ou_reader')
        with app.state.store.database.connect() as conn:
            row=app.state.store._source(conn,self.reader,self.source)
        self.assertEqual(row['status'],'ready')


if __name__=='__main__':unittest.main()
