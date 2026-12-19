"""Member review contracts on real SQLite and HTTP, with deterministic content analysis."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4
import re
import os
from unittest.mock import patch

from fastapi.testclient import TestClient
from harness.backend import create_app
from harness.backend.store import StoreError


class Embedding:
    name = 'schedule-fixture'

    def embed(self, texts):
        return [[1., 0.] for _ in texts]


class WritingModel:
    name = 'schedule-fixture'

    def __init__(self):
        self.calls = []

    def complete_json(self, task, prompt, payload, **kwargs):
        self.calls.append((task, payload))
        if task == 'attribute_segments':
            return {'results':[{'id':unit['id'],'parts':[{'quote':None,
                'kind':'proposal' if '20%' in unit['text'] else 'fact',
                'project_ids':[payload['bound_project_id']]}]} for unit in payload['units']]}, {}
        text = payload['text']
        def response(claim=None):
            return {'units':[{'admission':'review' if claim else 'no_review','kind':'rule_change' if claim else 'fact',
                'quote':text,'reason':'固定业务判定','claim':claim,'missing_context':[],'existing_review_id':None}]}
        amount = re.search(r'(\d+)%',text)
        if amount is None and '部署超时' not in text:
            return response(), {}
        if '部署超时' in text:
            return response({'statement':'部署超时调整为20秒。','subject':'部署超时','rule_key':None,'condition_quotes':[]}), {}
        return response({'statement':'预算执行率考核权重调整为'+amount[1]+'%。',
                         'subject':'预算执行率考核权重','rule_key':None,'condition_quotes':[]}), {'total_tokens':10}


class ScheduleFixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = WritingModel()
        # This fixture deliberately exercises the retained experimental three-way path.
        with patch.dict(os.environ,{'HARNESS_WRITE_ADMISSION_MODE':'three_way'}):
            self.app = create_app(self.root, qa_model=self.model, embedder=Embedding())
        self.client = self.enterContext(TestClient(self.app))
        self.store = self.app.state.store
        self.owner = self.store.create_user('owner@schedule.test', 'fixture-password')
        self.users = [self.owner] + [self.store.create_user(f'm{i}@schedule.test', 'fixture-password') for i in range(3)]
        self.tokens = {u['id']: self.store.login(u['email'], 'fixture-password') for u in self.users}
        team = self.call('POST', '/teams', self.owner, {'name': '测试团队'}, 201)
        self.team = team['id']
        for u in self.users[1:]:
            self.call('POST', '/teams/join', u, {'invite_code': team['inviteCode']})
        project = self.call('POST', f'/teams/{self.team}/projects', self.owner, {
            'name': '财务项目', 'bound_group_ids': ['finance'],
            'new_external_groups': [{'id': 'finance', 'platform': 'internal', 'platformLabel': '内部',
                                      'groupName': '财务项目群', 'isMultiProject': False}]}, 201)
        self.project = project['id']
        # Fixture group membership replaces only the external directory setup.
        with self.store.database.connect(write=True) as connection:
            for user in self.users:
                connection.execute('INSERT OR REPLACE INTO memberships VALUES (?,?,?)',
                    (user['id'],self.project,'owner' if user == self.owner else 'member'))
        self.store.cache.invalidate()

    def call(self, method, path, user=None, body=None, status=200):
        user = user or self.owner
        response = self.client.request(method, '/api/v1' + path,
            headers={'Authorization': 'Bearer ' + self.tokens[user['id']]}, json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json() if response.content else None

    def source(self, text='提议将预算执行率考核权重改为20%。', **options):
        result = self.store.queue_import(self.owner, self.project, uuid4().hex+'.md', text, [],
                                         options.get('visibility', 'project'), uuid4().hex)
        self.store.process_next()
        while self.app.state.qa.retriever.index_next():
            pass
        return result['id']

    def review(self, **options):
        source = self.source(**options)
        self.assertTrue(self.app.state.writing.process_next())
        while self.store.process_next():
            pass
        while self.app.state.qa.retriever.index_next():
            pass
        items = self.call('GET', f'/teams/{self.team}/schedule/reviews?status=pending')['items']
        return next(item for item in items if item['source_id'] == source)

    def vote(self, review, user, value=1, *, request_id=None, status=200):
        return self.call('POST', f"/schedule/reviews/{review['id']}/votes", user,
            {'vote': 'agree' if value == 1 else 'oppose', 'content_digest': review['content_digest'],
             'request_id': request_id or uuid4().hex}, status)


class ScheduleReviewTests(ScheduleFixture):
    def test_two_net_votes_publish_once_and_lock_with_audited_member_authority(self):
        item = self.review()
        first = self.vote(item, self.users[1], request_id='one')
        self.assertEqual((first['status'], first['net_votes']), ('pending', 1))
        second = self.vote(item, self.users[2], request_id='two')
        self.assertEqual((second['status'], second['net_votes']), ('approved', 2))
        self.assertEqual(self.vote(item, self.users[2], request_id='two'), second)
        self.vote(item, self.users[3], -1, status=409)
        self.assertEqual(len(self.call('GET', f'/teams/{self.team}/schedule/reviews?status=reviewed')['items']), 1)
        self.assertTrue(second['version_id'])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM schedule_review_publications').fetchone()[0], 1)
        self.assertEqual(self.store.source_file(self.users[1], second['published_source_id'])[1].read_text(), item['statement'])

    def test_opposition_and_vote_changes_use_distinct_current_members(self):
        item = self.review()
        self.vote(item, self.users[1])
        self.vote(item, self.users[2], -1)
        row = self.vote(item, self.users[3])
        self.assertEqual((row['status'], row['net_votes']), ('pending', 1))
        row = self.vote(item, self.users[2])
        self.assertEqual((row['status'], row['net_votes']), ('approved', 3))

    def test_revoked_member_cannot_vote_and_earlier_vote_no_longer_counts_before_lock(self):
        item = self.review()
        self.vote(item, self.users[1])
        with self.store.database.connect(write=True) as connection:
            connection.execute('DELETE FROM memberships WHERE project_id=? AND user_id=?',
                               (self.project,self.users[1]['id']))
        self.store.cache.invalidate()
        self.vote(item, self.users[1], status=404)
        row = self.vote(item, self.users[2])
        self.assertEqual((row['status'], row['net_votes']), ('pending', 1))

    def test_owner_only_evidence_is_not_exposed_to_other_members(self):
        item = self.review(visibility='owners')
        self.assertEqual(self.call('GET', f'/teams/{self.team}/schedule/reviews', self.users[1])['items'], [])
        self.vote(item, self.users[1], status=404)

    def test_plain_facts_do_not_open_reviews_or_repeat_analysis(self):
        self.source('财务周会在周五举行。')
        self.assertTrue(self.app.state.writing.process_next())
        self.assertFalse(self.app.state.writing.process_next())
        self.assertEqual(self.call('GET', f'/teams/{self.team}/schedule/reviews')['items'], [])
        self.assertEqual(len(self.model.calls), 1)

    def test_concurrent_votes_produce_one_publication_and_one_locked_outcome(self):
        item = self.review()
        self.vote(item, self.users[1])
        with ThreadPoolExecutor(max_workers=2) as pool:
            statuses = list(pool.map(lambda user: self.client.post(
                f"/api/v1/schedule/reviews/{item['id']}/votes",
                headers={'Authorization': 'Bearer '+self.tokens[user['id']]},
                json={'vote':'agree','content_digest':item['content_digest'],'request_id':uuid4().hex}).status_code,
                self.users[2:]))
        self.assertEqual(sorted(statuses), [200,409])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM schedule_review_publications').fetchone()[0], 1)

    def test_pending_oldest_first_reviewed_newest_first_and_project_filter(self):
        first = self.review()
        second = self.review(text='提议将部署超时改为20秒。')
        pending = self.call('GET', f'/teams/{self.team}/schedule/reviews?limit=1')
        self.assertEqual(pending['items'][0]['id'], first['id'])
        self.assertTrue(pending['next_cursor'])
        rest = self.call('GET', f"/teams/{self.team}/schedule/reviews?limit=1&cursor={pending['next_cursor']}")
        self.assertEqual(rest['items'][0]['id'], second['id'])
        for item in (first,second):
            self.vote(item,self.users[1]); self.vote(item,self.users[2])
        reviewed = self.call('GET', f'/teams/{self.team}/schedule/reviews?status=reviewed&project_id={self.project}')
        self.assertEqual([i['id'] for i in reviewed['items']], [second['id'],first['id']])
        self.call('GET', f'/teams/{self.team}/schedule/reviews?project_id=foreign', status=404)

    def test_acknowledgement_is_individual_and_does_not_change_decision(self):
        item = self.review()
        self.call('POST', f"/schedule/reviews/{item['id']}/acknowledgement", self.users[1],status=409)
        self.vote(item,self.users[1]); self.vote(item,self.users[2])
        row = self.call('POST', f"/schedule/reviews/{item['id']}/acknowledgement", self.users[1])
        self.assertTrue(row['acknowledged_at'])
        self.assertEqual(row['status'],'approved')
        other = self.call('GET', f"/schedule/reviews/{item['id']}",self.users[2])
        self.assertIsNone(other['acknowledged_at'])
        notices = self.call('GET',f'/teams/{self.team}/schedule/notifications',self.users[3])
        self.assertEqual([notice['id'] for notice in notices],[item['id']])

    def test_single_project_source_uses_bound_scope_then_content_analysis(self):
        import json
        content = json.dumps({'messages':[{'id':'m1','text':'提议将预算执行率考核权重改为20%。'}]},ensure_ascii=False)
        container = self.app.state.mixed.submit(self.owner,filename_value='chat.json',kind='chat',content=content,
            project_ids=[self.project],reader_ids=[u['id'] for u in self.users],aliases={},request_id=uuid4().hex)['id']
        self.assertTrue(self.app.state.mixed.process_next())
        self.assertEqual(self.model.calls[0][0],'attribute_segments')
        self.assertEqual(self.model.calls[0][1]['bound_project_id'],self.project)
        while self.store.process_next(): pass
        self.assertTrue(self.app.state.writing.process_next())
        rows = self.call('GET',f'/teams/{self.team}/schedule/reviews')['items']
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['project_id'],self.project)
        self.assertEqual(self.model.calls[-1][0],'assess_write')
        status = self.app.state.mixed.status(self.owner,container)
        self.assertEqual(status['status'],'classified')

    def test_analysis_retry_is_explicit_and_cannot_duplicate_a_review(self):
        from unittest.mock import patch
        source = self.source()
        with patch.object(self.model,'complete_json',side_effect=RuntimeError('Do not leak detail')):
            self.assertTrue(self.app.state.writing.process_next())
        self.assertFalse(self.app.state.writing.process_next())
        self.call('POST',f'/sources/{source}/writing/retry',status=202)
        self.assertTrue(self.app.state.writing.process_next())
        self.assertFalse(self.app.state.writing.process_next())
        self.assertEqual(len(self.call('GET',f'/teams/{self.team}/schedule/reviews')['items']),1)

    def test_stale_base_does_not_publish_a_second_competing_rule(self):
        first,second = self.review(),self.review(text='提议将预算执行率考核权重改为25%。')
        self.vote(first,self.users[1]); self.vote(first,self.users[2])
        self.vote(second,self.users[1])
        result = self.vote(second,self.users[2],status=409)
        self.assertEqual(result['code'],'stale_review_base')
        with self.store.database.connect() as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM knowledge_publications').fetchone()[0],1)

    def test_approval_failure_rolls_back_vote_and_publication_atomically(self):
        from unittest.mock import patch
        item = self.review()
        self.vote(item,self.users[1])
        original = self.app.state.reviews._audit

        def audit(connection,key,actor,operation,detail):
            if operation == 'approved':
                raise RuntimeError('Injected publication failure')
            return original(connection,key,actor,operation,detail)

        with patch.object(self.app.state.reviews,'_audit',side_effect=audit),self.assertRaises(RuntimeError):
            self.vote(item,self.users[2])
        current = self.call('GET',f"/schedule/reviews/{item['id']}")
        self.assertEqual((current['status'],current['net_votes']),('pending',1))
        with self.store.database.connect() as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM knowledge_publications').fetchone()[0],0)

    def test_space_edit_revokes_the_approved_derivative_and_preserves_raw_history(self):
        document = self.call('POST','/space/documents',body={'team_id':self.team,'title':'预算变更',
            'content':'提议将预算执行率考核权重改为20%。','tags':['财务项目']},status=201)
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        self.assertTrue(self.app.state.writing.process_next())
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        item=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        self.vote(item,self.users[1]); approved=self.vote(item,self.users[2])
        self.call('PUT',f"/space/items/{document['id']}",body={'content':'预算执行率本轮未调整。','title':'预算变更'})
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        with self.assertRaises(StoreError):
            self.store.source_file(self.users[1],approved['published_source_id'])

    def test_memory_auto_collection_waits_for_review_and_records_member_vote_authority(self):
        from harness.memory.service import ProjectMemory
        from test_project_memory import MemoryClient
        item = self.review()
        memory = ProjectMemory(self.store,MemoryClient())
        for _ in range(6):
            memory.discover_next()
            memory.process_next()
        with self.store.database.connect() as connection:
            self.assertIsNone(connection.execute('SELECT 1 FROM project_memories WHERE source_id=?',
                                                (item['candidate_source_id'],)).fetchone())
        self.vote(item,self.users[1]); approved = self.vote(item,self.users[2])
        for _ in range(6):
            memory.discover_next()
            memory.process_next()
        with self.store.database.connect() as connection:
            source = self.store._source(connection,self.users[1],approved['published_source_id'])
            state = memory._source_metadata(connection,source)
            self.assertEqual(state['publication_authority'],'member_vote')
            self.assertIsNotNone(connection.execute('SELECT 1 FROM project_memories WHERE source_id=?',
                                                  (approved['published_source_id'],)).fetchone())

    def test_future_review_updates_do_not_leak_into_an_older_qa_snapshot(self):
        item = self.review()
        with self.store.database.connect() as connection:
            row = connection.execute('SELECT created_revision,queued_at FROM schedule_reviews WHERE id=?',(item['id'],)).fetchone()
            revision,stamp = row['created_revision'],row['queued_at']
        rows,_ = self.app.state.qa.retriever.search(self.users[1],[self.project],'预算考核',
            channel='all',snapshot=(revision-1,stamp+1000))
        original = next(r for r in rows if r['source_id']==item['source_id'])
        self.assertNotIn('team_reviews',original)
        self.vote(item,self.users[1]); self.vote(item,self.users[2])
        rows,_ = self.app.state.qa.retriever.search(self.users[1],[self.project],'预算考核',
            channel='all',snapshot=(revision,stamp+1000))
        original = next(r for r in rows if r['source_id']==item['source_id'])
        self.assertEqual(original['team_reviews'][0]['status'],'pending')

    def test_multi_project_change_links_existing_matter_and_votes_advance_it(self):
        import json
        from test_matters import MatterModel
        other = self.call('POST',f'/teams/{self.team}/projects',body={
            'name':'研发项目','bound_group_ids':['engineering'],
            'new_external_groups':[{'id':'engineering','platform':'internal','platformLabel':'内部',
                'groupName':'研发项目群','isMultiProject':False}]},status=201)
        with self.store.database.connect(write=True) as connection:
            connection.execute("INSERT OR REPLACE INTO memberships VALUES (?,?,'owner')",(self.owner['id'],other['id']))
        statement='提议将预算执行率考核权重改为20%。'
        model=MatterModel()
        model.assignments[statement]=(self.project,'proposal')
        self.app.state.mixed.model=model
        self.app.state.matters.model=model
        self.app.state.mixed.submit(self.owner,filename_value='mixed.json',kind='meeting',
            content=json.dumps({'minutes':[{'id':'one','text':statement}]}),
            project_ids=[self.project,other['id']],reader_ids=[u['id'] for u in self.users],aliases={},request_id=uuid4().hex)
        self.assertTrue(self.app.state.mixed.process_next())
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        self.assertTrue(self.app.state.matters.process_next())
        self.assertTrue(self.app.state.writing.process_next())
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        item=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        self.assertTrue(item['matter_id'])
        self.vote(item,self.users[1]); approved=self.vote(item,self.users[2])
        matter=self.call('GET',f"/matters/{item['matter_id']}",self.users[1])
        self.assertEqual(matter['state'],'decided')
        self.assertEqual(matter['publications'],[approved['version_id']])

    def test_schema_upgrade_preserves_review_and_original_source_data(self):
        from harness.backend.store import BackendStore
        item=self.review()
        with self.store.database.connect(write=True) as connection:
            connection.execute('ALTER TABLE schedule_reviews DROP COLUMN created_revision')
            connection.execute('ALTER TABLE schedule_reviews DROP COLUMN reviewed_revision')
        restarted=BackendStore(self.root)
        with restarted.database.connect() as connection:
            row=connection.execute('SELECT * FROM schedule_reviews WHERE id=?',(item['id'],)).fetchone()
            self.assertEqual(row['content_digest'],item['content_digest'])
            self.assertGreater(row['created_revision'],0)
        self.assertEqual(self.call('GET',f"/schedule/reviews/{item['id']}")['statement'],item['statement'])

    def test_published_source_keeps_origin_grant_and_is_filtered_before_retrieval(self):
        item = self.review()
        self.vote(item,self.users[1]); approved = self.vote(item,self.users[2])
        published = approved['published_source_id']
        # A source-level retirement invalidates the derivative even while the
        # caller retains project membership and the approved vote is locked.
        with self.store.database.connect(write=True) as connection:
            connection.execute("UPDATE sources SET status='failed' WHERE id=?",(item['source_id'],))
        with self.assertRaises(StoreError):
            self.store.source_file(self.users[1],published)
        rows,_ = self.app.state.qa.retriever.search(self.users[1],[self.project],'预算考核权重')
        self.assertNotIn(published,{r['source_id'] for r in rows})

    def test_changed_digest_and_content_hash_cannot_be_voted_through(self):
        item = self.review()
        self.call('POST', f"/schedule/reviews/{item['id']}/votes",self.users[1],
            {'vote':'agree','content_digest':'0'*64,'request_id':'changed'},409)
        with self.store.database.connect(write=True) as connection:
            connection.execute('UPDATE sources SET digest=? WHERE id=?',('f'*64,item['source_id']))
        self.vote(item,self.users[1],status=404)
        self.assertTrue(self.app.state.reviews.reconcile_next())
        with self.store.database.connect() as connection:
            self.assertEqual(connection.execute('SELECT status FROM schedule_reviews WHERE id=?',(item['id'],)).fetchone()[0], 'superseded')

    def test_review_candidates_are_not_current_rules_before_votes(self):
        item = self.review()
        rows,_ = self.app.state.qa.retriever.search(self.users[1],[self.project],'预算考核权重')
        self.assertNotIn(item['candidate_source_id'],{r['source_id'] for r in rows})
        listing = self.call('GET',f'/space/items?team_id={self.team}',self.users[1])
        self.assertNotIn(item['candidate_source_id'],{entry['id'] for entry in listing})
        self.vote(item,self.users[1]); row = self.vote(item,self.users[2])
        rows,_ = self.app.state.qa.retriever.search(self.users[1],[self.project],'预算考核权重')
        published = next(r for r in rows if r['source_id'] == row['published_source_id'])
        self.assertEqual(published['rule_publication']['authority'],'member_vote')
        listing = self.call('GET',f'/space/items?team_id={self.team}',self.users[1])
        self.assertIn(row['published_source_id'],{entry['id'] for entry in listing})

    def test_owner_cannot_use_old_publish_route_to_bypass_team_votes(self):
        source = self.store.queue_import(self.owner,self.project,'governed.md','正式规则候选。',[],
                                         'project',uuid4().hex,governed=True)['id']
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        change = self.call('POST','/changes',body={'project_id':self.project,'source_id':source,'rule_key':'old-route'},status=201)
        result = self.call('POST',f"/changes/{change['id']}/publish",body={'confirmed':True},status=409)
        self.assertEqual(result['code'],'member_review_required')

    def test_two_net_oppose_votes_reject_and_lock_without_publishing(self):
        item = self.review()
        first = self.vote(item, self.users[1], -1)
        self.assertEqual((first['status'], first['net_votes'], first['oppose_count']), ('pending', -1, 1))
        second = self.vote(item, self.users[2], -1)
        self.assertEqual((second['status'], second['net_votes'], second['oppose_count']), ('rejected', -2, 2))
        self.assertIsNotNone(second['reviewed_at'])
        self.assertIsNone(second['published_source_id'])
        self.assertIsNone(second['version_id'])
        self.assertEqual([v['user_id'] for v in second['votes']], [self.users[1]['id'], self.users[2]['id']])
        self.assertTrue(all(v['vote'] == 'oppose' and v['user_name'] and v['voted_at'] for v in second['votes']))
        self.vote(item, self.users[3], 1, status=409)
        self.call('DELETE', f"/schedule/reviews/{item['id']}/votes", self.users[1], status=409)
        reviewed = self.call('GET', f'/teams/{self.team}/schedule/reviews?status=reviewed')['items']
        self.assertEqual([r['id'] for r in reviewed], [item['id']])
        self.assertEqual(reviewed[0]['status'], 'rejected')
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM knowledge_publications').fetchone()[0], 0)
        listing = self.call('GET', f'/space/items?team_id={self.team}', self.users[1])
        self.assertNotIn(item['candidate_source_id'], {entry['id'] for entry in listing})

    def test_vote_withdraw_while_pending_updates_counts_and_is_idempotent(self):
        item = self.review()
        voted = self.vote(item, self.users[1], 1)
        self.assertEqual((voted['agree_count'], voted['my_vote']), (1, 'agree'))
        self.assertEqual(len(voted['votes']), 1)
        self.call('DELETE', f"/schedule/reviews/{item['id']}/votes?content_digest={'0'*64}", self.users[1], status=409)
        withdrawn = self.call('DELETE', f"/schedule/reviews/{item['id']}/votes?content_digest={item['content_digest']}", self.users[1])
        self.assertEqual((withdrawn['agree_count'], withdrawn['net_votes'], withdrawn['my_vote']), (0, 0, None))
        self.assertEqual(withdrawn['votes'], [])
        again = self.call('DELETE', f"/schedule/reviews/{item['id']}/votes", self.users[1])
        self.assertEqual(again['votes'], [])
        # Can vote again after withdraw and reach approval cleanly.
        self.vote(item, self.users[1], 1)
        approved = self.vote(item, self.users[2], 1)
        self.assertEqual(approved['status'], 'approved')
        self.assertEqual(len(approved['votes']), 2)
        self.call('DELETE', f"/schedule/reviews/{item['id']}/votes", self.users[1], status=409)

    def test_source_meta_returns_kind_title_and_space_item_id(self):
        document = self.call('POST', '/space/documents', body={
            'team_id': self.team, 'title': '预算权重变更说明',
            'content': '提议将预算执行率考核权重改为20%。', 'tags': ['财务项目'],
        }, status=201)
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        self.assertTrue(self.app.state.writing.process_next())
        while self.store.process_next(): pass
        while self.app.state.qa.retriever.index_next(): pass
        item = self.call('GET', f'/teams/{self.team}/schedule/reviews')['items'][0]
        self.assertEqual(item['project_name'], '财务项目')
        self.assertEqual(item['source_kind'], 'document')
        self.assertEqual(item['source_title'], '预算权重变更说明')
        self.assertEqual(item['source_space_item_id'], document['id'])
        rev = self.call('GET', '/auth/access-revision')
        self.assertIn('schedule_revision', rev)
        self.assertGreater(rev['schedule_revision'], 0)

    def test_legacy_schedule_reviews_schema_migrates_for_rejected_preserving_fk(self):
        import sqlite3
        from harness.backend.store import BackendStore
        item = self.review()
        self.vote(item, self.users[1], -1)
        # Simulate pre-upgrade DB whose schedule_reviews CHECK lacked 'rejected'.
        with sqlite3.connect(self.root / 'harness.sqlite3') as conn:
            conn.execute('PRAGMA foreign_keys = OFF')
            conn.execute('PRAGMA legacy_alter_table = ON')
            conn.execute('ALTER TABLE schedule_reviews RENAME TO schedule_reviews_new')
            conn.execute("""
                CREATE TABLE schedule_reviews (
                    id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL REFERENCES teams(id),
                    project_id TEXT NOT NULL REFERENCES projects(id),
                    source_id TEXT NOT NULL REFERENCES sources(id),
                    source_digest TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    quote TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    rule_key TEXT NOT NULL,
                    base_version_id TEXT REFERENCES knowledge_publications(version_id),
                    content_digest TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending','approved','superseded')),
                    queued_at REAL NOT NULL,
                    reviewed_at REAL,
                    created_revision INTEGER NOT NULL DEFAULT 0,
                    reviewed_revision INTEGER,
                    error TEXT,
                    version_id TEXT REFERENCES knowledge_publications(version_id),
                    UNIQUE(source_id, source_digest, content_digest)
                )
            """)
            # The fixture deliberately retains the pre-M2-A column layout.
            columns = ('id,team_id,project_id,source_id,source_digest,statement,quote,subject,rule_key,'
                       'base_version_id,content_digest,status,queued_at,reviewed_at,created_revision,'
                       'reviewed_revision,error,version_id')
            conn.execute(f'INSERT INTO schedule_reviews ({columns}) SELECT {columns} FROM schedule_reviews_new')
            conn.execute('DROP TABLE schedule_reviews_new')
            conn.execute('PRAGMA legacy_alter_table = OFF')
        restarted = BackendStore(self.root)
        with restarted.database.connect() as conn:
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])
            sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='schedule_reviews'").fetchone()[0]
            self.assertIn("'rejected'", sql)
        rejected = self.vote(item, self.users[2], -1)
        self.assertEqual(rejected['status'], 'rejected')


if __name__ == '__main__':
    unittest.main()
