"""Review counterexamples: actual SQLite, no external API calls."""
from uuid import uuid4
from unittest.mock import patch
import json

from test_chat_topic_state_machine import ChatTopicFixture
from harness.schedule.writing import WritingService
from harness.schedule import chat_topics


def emit(sid,text,subject='部署超时',tid='t'):
    return {'topics':[{'topic_id':tid,'subject':subject,'status':'converged','evidence_msg_ids':[sid],
        'emit_claim':{'statement':text,'quote_msg_id':sid,'quote':text,'subject':subject}}]}


class ChatTopicSafetyTests(ChatTopicFixture):
    def physical_recall(self, source_id):
        from harness.backend.feishu import FeishuWorker
        from harness.channels import FeishuAdapter
        with self.store.database.connect(write=True) as conn:
            row=conn.execute('''SELECT m.room_id,m.event_id FROM source_projections p
                JOIN segments g ON g.id=p.segment_id JOIN room_messages m ON m.container_id=g.container_id
                WHERE p.source_id=?''',(source_id,)).fetchone()
            conn.execute('INSERT OR IGNORE INTO feishu_rooms VALUES (?,?,?,?,?)',
                ('app','tenant','grp-fin',row['room_id'],self.project_a))
        adapter=FeishuAdapter(workspace_id='tenant',application_id='app',verify_ingress=lambda *_:True)
        event,=adapter.parse_inbound(json.dumps({'header':{'event_type':'im.message.recalled_v1',
            'event_id':uuid4().hex,'app_id':'app','tenant_key':'tenant'},
            'event':{'chat_id':'grp-fin','message_id':row['event_id']}}).encode())
        worker=FeishuWorker(app=self.app,adapter=adapter,operator_id=self.owner['id'],members={},
            bot_open_id='bot',resources=None)
        self.assertTrue(worker.accept(event))

    def test_physical_recall_invalidates_review_dependency_and_topic_memory(self):
        text='部署等待超时调整为20秒。'
        sid=self.post_chat(self.room_a,self.owner,text)
        trigger=self.post_chat(self.room_a,self.users[1],'同意，按此执行。',advance_sec=1)
        self.now_ref[0]+=95
        raw=emit(sid,text)
        raw['topics'][0]['evidence_msg_ids'].append(trigger)
        raw['topics'][0]['emit_claim']['supporting_quotes']=[{'msg_id':trigger,'quote':'同意，按此执行。'}]
        self.model.handler=lambda *_:(raw,{})
        self.assertTrue(self.app.state.writing.process_next())
        review=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        self.physical_recall(trigger)
        self.call('GET',f"/schedule/reviews/{review['id']}",status=404)
        self.assertTrue(self.app.state.reviews.reconcile_next())
        self.post_chat(self.room_a,self.owner,'讨论新的事情。',advance_sec=120)
        self.now_ref[0]+=95
        seen=[]
        self.model.handler=lambda _t,_p,data:(seen.append(data['active_topics']) or {'topics':[]},{})
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(seen,[[]])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT status FROM schedule_reviews WHERE id=?',
                (review['id'],)).fetchone()[0],'superseded')

    def test_physical_recall_hides_approved_publication_but_keeps_locked_votes(self):
        text='部署等待超时调整为20秒。'
        sid=self.post_chat(self.room_a,self.owner,text);self.now_ref[0]+=95
        self.model.handler=lambda *_:(emit(sid,text),{})
        self.app.state.writing.process_next()
        review=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        published=self.publish(review)
        self.physical_recall(sid)
        self.call('GET',f"/sources/{published['published_source_id']}/raw",self.users[1],status=404)
        self.call('GET',f"/schedule/reviews/{review['id']}",status=404)
        evidence,_=self.app.state.qa.retriever.search(self.users[1],[self.project_a],'部署等待超时',channel='knowledge')
        self.assertNotIn(published['published_source_id'],{e['source_id'] for e in evidence})
        self.assertFalse(self.app.state.reviews.reconcile_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT status FROM schedule_reviews WHERE id=?',
                (review['id'],)).fetchone()[0],'approved')
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_votes WHERE review_id=?',
                (review['id'],)).fetchone()[0],2)

    def test_recall_during_model_call_prevents_late_review_and_board_write(self):
        text='部署等待超时调整为20秒。'
        sid=self.post_chat(self.room_a,self.owner,text);self.now_ref[0]+=95
        def recalled(*_):
            self.physical_recall(sid)
            return emit(sid,text),{}
        self.model.handler=recalled
        self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_reviews').fetchone()[0],0)
            self.assertEqual(conn.execute('SELECT count(*) FROM chat_topic_boards').fetchone()[0],0)
            self.assertEqual(conn.execute('SELECT status FROM write_intakes WHERE source_id=?',
                (sid,)).fetchone()[0],'failed')

    def publish(self,review):
        self.drain_review_index()
        for user in self.users[1:3]:
            result=self.call('POST',f"/schedule/reviews/{review['id']}/votes",user,
                {'vote':'agree','content_digest':review['content_digest'],'request_id':uuid4().hex})
        return result

    def old_rule(self):
        text='预算上限为1000元。'
        source=self.store.queue_import(self.owner,self.project_a,uuid4().hex+'.md',text,[],'project',uuid4().hex)['id']
        self.drain_review_index()
        review=self.app.state.reviews.create(self.owner,self.team,source,
            {'statement':text,'quote':text,'subject':'预算上限','rule_key':None})
        return source,self.publish(review)

    def test_scope_lock_excludes_peer_and_fences_expired_window(self):
        self.app.state.writing.chat_max_window_messages=1
        self.post_chat(self.room_a,self.owner,'第一条讨论')
        self.post_chat(self.room_a,self.owner,'第二条讨论',advance_sec=1)
        first=self.app.state.writing._claim_chat_window()
        peer=WritingService(self.store,self.model,clock=self.clock,admission_mode='topic_state_machine',chat_max_window_messages=1)
        self.assertIsNone(peer._claim_chat_window())
        self.now_ref[0]+=301
        second=peer._claim_chat_window();self.assertIsNotNone(second)
        before=len(self.model.calls)
        self.app.state.writing._process_chat_window(first)
        self.assertEqual(len(self.model.calls),before)
        with self.store.database.connect() as conn:
            row=conn.execute('SELECT status,lease_token FROM write_intakes WHERE source_id=?',(second['jobs'][0]['source_id'],)).fetchone()
            self.assertEqual(tuple(row),('running',second['lease_token']))

    def test_pending_pipeline_message_resets_the_quiet_tail(self):
        self.post_chat(self.room_a,self.owner,'第一条已就绪')
        self.now_ref[0]+=80
        with patch('harness.ingestion.service.time',return_value=self.now_ref[0]):
            self.app.state.group_answers.post_message(self.owner,self.room_a,uuid4().hex,'后来的消息尚未投影',uuid4().hex,occurred_at=self.now_ref[0])
        self.now_ref[0]+=15
        self.assertIsNone(self.app.state.writing._claim_chat_window())

    def test_numeric_equality_does_not_erase_a_condition_reversal(self):
        old='采购免签额度提高到800元，外包类除外。';new='采购免签额度提高到800元，外包类也适用。'
        previous=[{'topic_id':'t','subject':'免签额度','status':'review_raised',
            'raised_statement':old,'raised_review_id':'r','updated_at':1000}]
        outcome,_=chat_topics.apply_topic_step(emit('m',new,'免签额度'),[{'id':'m','text':new}],previous,[],now=1001)
        self.assertEqual(outcome['action'],'review')
        self.assertTrue(outcome['claims'][0]['is_revision'])

    def test_rule_context_dependencies_reach_the_original_source(self):
        original,old=self.old_rule()
        text='部署等待超时调整为20秒。';sid=self.post_chat(self.room_a,self.owner,text);self.now_ref[0]+=95
        self.model.handler=lambda *_:(emit(sid,text),{})
        self.assertTrue(self.app.state.writing.process_next())
        review=next(r for r in self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'] if r['source_id']==sid)
        published=self.publish(review)
        with self.store.database.connect() as conn:
            deps={r[0] for r in conn.execute('SELECT source_id FROM schedule_review_dependencies WHERE review_id=?',(review['id'],))}
        self.assertIn(original,deps)
        with self.store.database.connect(write=True) as conn:conn.execute("UPDATE sources SET status='failed' WHERE id=?",(original,))
        self.call('GET',f"/sources/{published['published_source_id']}/raw",self.users[1],status=404)

    def test_rule_context_is_retained_on_silent_topic_cards(self):
        original,_=self.old_rule()
        sid=self.post_chat(self.room_a,self.owner,'讨论下一版额度，暂时不定。');self.now_ref[0]+=95
        self.model.handler=lambda *_:({'topics':[{'topic_id':'t','subject':'预算','status':'stalled',
            'evidence_msg_ids':[sid],'latest_proposal':'使用当前预算规则作为依据'}]}, {})
        self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect(write=True) as conn:conn.execute("UPDATE sources SET status='failed' WHERE id=?",(original,))
        self.post_chat(self.room_a,self.owner,'换一个新问题。',advance_sec=120);self.now_ref[0]+=95
        seen=[]
        self.model.handler=lambda _t,_p,data:(seen.append(data['active_topics']) or {'topics':[]},{})
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(seen,[[]])

    def test_unclassified_proposal_is_discussion_not_confirmed_knowledge(self):
        text='建议免签额度调整为800元，尚未审批。';sid=self.post_chat(self.room_a,self.owner,text)
        def search(channel):
            return self.app.state.qa.retriever.search(self.users[1],[self.project_a],'免签额度800',channel=channel)[0]
        self.assertNotIn(sid,{r['source_id'] for r in search('knowledge')})
        raw=next(r for r in search('discussion') if r['source_id']==sid)
        self.assertEqual(raw['source_review_state'],'unclassified_chat')
        self.assertEqual(self.store.source_file(self.users[1],sid)[1].read_text(),text)

    def test_external_board_change_is_not_overwritten(self):
        self.post_chat(self.room_a,self.owner,'第一次观察');self.now_ref[0]+=95
        self.assertTrue(self.app.state.writing.process_next())
        self.post_chat(self.room_a,self.owner,'第二次观察',advance_sec=120);self.now_ref[0]+=95
        def changed(*_):
            with self.store.database.connect(write=True) as conn:
                conn.execute('UPDATE chat_topic_boards SET topics_json=?',('[{"topic_id":"external"}]',))
            return {'topics':[]},{}
        self.model.handler=changed
        self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect() as conn:
            self.assertIn('external',conn.execute('SELECT topics_json FROM chat_topic_boards').fetchone()[0])

    def test_raw_marker_is_backfilled_on_database_reopen(self):
        from harness.backend.store import BackendStore
        sid=self.post_chat(self.room_a,self.owner,'暂未审核的原始群聊。')
        with self.store.database.connect(write=True) as conn:
            conn.execute('DELETE FROM unclassified_chat_sources WHERE source_id=?',(sid,))
        reopened=BackendStore(self.root)
        with reopened.database.connect() as conn:
            self.assertIsNotNone(conn.execute('SELECT 1 FROM unclassified_chat_sources WHERE source_id=?',(sid,)).fetchone())

    def test_slow_validation_retry_renews_scope_lease_between_calls(self):
        self.post_chat(self.room_a,self.owner,'只是观察。');self.now_ref[0]+=95
        count=[0]
        def slow(*_):
            count[0]+=1;self.now_ref[0]+=180
            return ({'topics':[{'topic_id':'t','subject':'某事','status':'converged'}]} if count[0]==1 else {'topics':[]}),{}
        self.model.handler=slow
        self.assertTrue(self.app.state.writing.process_next())
        self.assertEqual(count[0],2)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT status FROM write_intakes').fetchone()[0],'completed')
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM chat_topic_leases').fetchone()[0],0)

    def test_reopened_discussion_keeps_review_revision_identity(self):
        old='额度调整为800元。';new='额度调整为900元。'
        previous=[{'topic_id':'t','subject':'额度','status':'review_raised','raised_statement':old,
                   'raised_review_id':'r1','updated_at':1000}]
        _,board=chat_topics.apply_topic_step({'topics':[{'topic_id':'t','subject':'额度','status':'discussing',
            'evidence_msg_ids':['m1']}]},[{'id':'m1','text':'再讨论一下。'}],previous,[],now=1001)
        outcome,_=chat_topics.apply_topic_step(emit('m2',new,'额度','new-id'),[{'id':'m2','text':new}],board,[],now=1002)
        self.assertEqual(outcome['claims'][0]['supersedes_review_id'],'r1')
        self.assertEqual(outcome['claims'][0]['topic_id'],'t')

    def test_dependency_growth_fails_instead_of_dropping_old_lineage(self):
        previous=[{'topic_id':'t','subject':'额度','status':'stalled','updated_at':1000,
            'evidence_sources':{str(i):str(i) for i in range(chat_topics.MAX_EVIDENCE_SOURCES)}}]
        with self.assertRaisesRegex(ValueError,'topic_evidence_scope_too_large'):
            chat_topics.apply_topic_step({'topics':[{'topic_id':'t','subject':'额度','status':'discussing',
                'evidence_msg_ids':['next']}]},[{'id':'next','text':'再议','digest':'digest'}],previous,[],now=1001)

    def test_legacy_nested_dependencies_are_repaired_on_reopen(self):
        from harness.backend.store import BackendStore
        original,old=self.old_rule()
        sid=self.post_chat(self.room_a,self.owner,'新额度另行审批。');self.now_ref[0]+=95
        self.model.handler=lambda *_:(emit(sid,'新额度另行审批。','另一个额度'),{})
        self.app.state.writing.process_next()
        review=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        published=self.publish(review)
        with self.store.database.connect(write=True) as conn:
            conn.execute('DELETE FROM schedule_review_dependencies WHERE review_id=? AND source_id=?',(review['id'],original))
            conn.execute('DELETE FROM write_context_dependencies WHERE source_id=? AND dependency_id=?',(sid,original))
            conn.execute("UPDATE sources SET status='failed' WHERE id=?",(original,))
        restarted=BackendStore(self.root)
        with restarted.database.connect() as conn:
            self.assertIsNotNone(conn.execute('SELECT 1 FROM schedule_review_dependencies WHERE review_id=? AND source_id=?',(review['id'],original)).fetchone())
        from harness.backend.store import StoreError
        with self.assertRaises(StoreError):restarted.source_file(self.users[1],published['published_source_id'])

    def test_all_sources_are_authorized_for_the_model_actor_before_model_call(self):
        sid=self.post_chat(self.room_a,self.owner,'较早收到的受限消息。')
        with self.store.database.connect(write=True) as conn:
            row=conn.execute('SELECT g.container_id FROM source_projections p JOIN segments g ON g.id=p.segment_id WHERE p.source_id=?',(sid,)).fetchone()
            conn.execute('DELETE FROM container_readers WHERE container_id=? AND user_id=?',(row[0],self.users[3]['id']))
        self.post_chat(self.room_a,self.users[3],'后来的新消息。',advance_sec=5);self.now_ref[0]+=95
        before=len(self.model.calls)
        self.app.state.writing.process_next()
        self.assertEqual(len(self.model.calls),before)
