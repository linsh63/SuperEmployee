"""Reply provenance uses real SQLite and the production write pipeline."""
import json
from uuid import uuid4

from test_chat_topic_state_machine import ChatTopicFixture


class ChatReplyContextTests(ChatTopicFixture):
    def reply(self, text, parent=None, root=None, thread='thread-one', room=None,event_id=None):
        room=room or self.room_a
        result=self.app.state.group_answers.post_message(self.owner,room,event_id or uuid4().hex,text,uuid4().hex,
            occurred_at=self.clock(),parent_message_id=parent,root_message_id=root,thread_id=thread)
        while self.app.state.mixed.process_next():pass
        self.drain_review_index()
        with self.store.database.connect(write=True) as conn:
            row=conn.execute('''SELECT p.source_id,m.event_id FROM room_messages m
                JOIN segments g ON g.container_id=m.container_id JOIN source_projections p ON p.segment_id=g.id
                WHERE m.container_id=?''',(result['id'],)).fetchone()
            conn.execute('UPDATE write_intakes SET queued_at=? WHERE source_id=?',(self.clock(),row['source_id']))
        return dict(row)

    def observe(self):
        seen=[]
        self.model.handler=lambda _t,_p,data:(seen.append(data) or {'topics':[]},{})
        self.now_ref[0]+=95
        self.assertTrue(self.app.state.writing.process_next())
        return seen

    def test_reply_loads_old_parent_without_reprocessing_parent_intake(self):
        parent=self.reply('审批额度建议改为800元，外包除外。')
        self.observe()
        child=self.reply('同意这个口径。',parent['event_id'],parent['event_id'])
        data=self.observe()[0]
        self.assertEqual([m['id'] for m in data['new_messages']],[child['source_id']])
        self.assertEqual(data['new_messages'][0]['reply_to_ids'],[parent['source_id']])
        self.assertEqual(data['reply_context_messages'][0]['text'],'审批额度建议改为800元，外包除外。')
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT attempts FROM write_intakes WHERE source_id=?',(parent['source_id'],)).fetchone()[0],1)

    def test_missing_parent_waits_without_model_or_fabricated_topic(self):
        child=self.reply('同意上面那条。','missing-message','missing-message')
        self.assertEqual(self.observe(),[])
        state=self.call('GET',f"/sources/{child['source_id']}/writing")
        self.assertEqual(state['admission'],'needs_context')
        self.assertEqual(state['candidate_count'],0)
        self.assertIn('resolve_reference',state['missing_context'])

    def test_cross_room_parent_id_is_not_dereferenced(self):
        parent=self.reply('其他项目秘密额度9000元。',room=self.room_b)
        self.observe()
        child=self.reply('按引用的额度。',parent['event_id'])
        self.assertEqual(self.observe(),[])
        result=self.call('GET',f"/sources/{child['source_id']}/writing")
        self.assertEqual(result['admission'],'needs_context')

    def test_withdrawn_parent_is_not_replaced_by_a_nearby_message(self):
        parent=self.reply('原提案为800元。')
        self.observe()
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE source_projections SET retired=1 WHERE source_id=?',(parent['source_id'],))
        child=self.reply('同意原提案。',parent['event_id'])
        self.assertEqual(self.observe(),[])
        self.assertEqual(self.call('GET',f"/sources/{child['source_id']}/writing")['candidate_count'],0)

    def test_reply_parent_becomes_transitive_review_dependency(self):
        text='审批额度调整为800元，外包除外。'
        parent=self.reply(text)
        self.observe()
        child=self.reply('同意，按这个执行。',parent['event_id'])
        self.model.handler=lambda *_:({'topics':[{'topic_id':'approval','subject':'审批额度','status':'converged',
            'evidence_msg_ids':[child['source_id']],
            'emit_claim':{'statement':text,'subject':'审批额度','quote_msg_id':parent['source_id'],
                'quote':text,'supporting_quotes':[{'msg_id':child['source_id'],'quote':'同意，按这个执行。'}]}}]}, {})
        self.now_ref[0]+=95
        self.assertTrue(self.app.state.writing.process_next())
        review=self.call('GET',f'/teams/{self.team}/schedule/reviews')['items'][0]
        with self.store.database.connect(write=True) as conn:
            deps={r[0] for r in conn.execute('SELECT source_id FROM schedule_review_dependencies WHERE review_id=?',(review['id'],))}
            self.assertIn(child['source_id'],deps)
            conn.execute('UPDATE source_projections SET retired=1 WHERE source_id=?',(parent['source_id'],))
        self.call('GET',f"/schedule/reviews/{review['id']}",status=404)

    def test_reply_context_survives_database_reopen(self):
        from harness.backend.store import BackendStore
        parent=self.reply('额度800元。')
        child=self.reply('同意。',parent['event_id'],parent['event_id'],'thread-two')
        reopened=BackendStore(self.root)
        with reopened.database.connect() as conn:
            row=conn.execute('''SELECT ctx.* FROM room_message_context ctx
                JOIN source_projections p JOIN segments g ON g.id=p.segment_id AND g.container_id=ctx.container_id
                WHERE p.source_id=?''',(child['source_id'],)).fetchone()
        self.assertEqual((row['parent_message_id'],row['root_message_id'],row['thread_id']),
                         (parent['event_id'],parent['event_id'],'thread-two'))

    def test_root_self_is_a_thread_start_and_parent_chain_is_explicit(self):
        first=self.reply('额度800元，外包除外。',root='root',event_id='root')
        self.observe()
        second=self.reply('补充：只在本月执行。',first['event_id'],first['event_id'])
        self.observe()
        third=self.reply('同意这两点。',second['event_id'],first['event_id'])
        payload=self.observe()[0]
        self.assertEqual(set(payload['new_messages'][0]['reply_to_ids']),{first['source_id'],second['source_id']})
        self.assertEqual({m['id'] for m in payload['reply_context_messages']},{first['source_id'],second['source_id']})

    def test_cycle_waits_and_does_not_make_a_model_call(self):
        self.reply('回复自己。','self',event_id='self')
        self.assertEqual(self.observe(),[])

    def test_private_parent_cannot_support_a_public_claim(self):
        parent=self.reply('负责人专属额度。')
        self.observe()
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET visibility='owners' WHERE id=?",(parent['source_id'],))
        self.reply('按那个额度。',parent['event_id'])
        self.assertEqual(self.observe(),[])

    def test_missing_reference_does_not_block_an_unrelated_complete_message(self):
        child=self.reply('同意。','absent')
        other=self.reply('明天正常同步进度。',thread='other-thread')
        payload=self.observe()[0]
        self.assertEqual([m['id'] for m in payload['new_messages']],[other['source_id']])
        state=self.call('GET',f"/sources/{child['source_id']}/writing")
        self.assertEqual(state['admission'],'needs_context')

    def test_late_parent_can_be_resolved_by_explicit_recheck(self):
        child=self.reply('同意原提案。','late-parent')
        self.observe()
        parent=self.reply('预算调整为1000元。',event_id='late-parent')
        self.observe()
        self.call('POST',f"/sources/{child['source_id']}/writing/recheck",status=202)
        payload=self.observe()[0]
        self.assertEqual([m['id'] for m in payload['reply_context_messages']],[parent['source_id']])

    def test_parent_removed_during_model_call_prevents_a_review(self):
        parent=self.reply('审批额度调整为800元。');self.observe()
        self.reply('同意执行。',parent['event_id'])
        def removed(*_):
            with self.store.database.connect(write=True) as conn:
                conn.execute('UPDATE source_projections SET retired=1 WHERE source_id=?',(parent['source_id'],))
            return {'topics':[]},{}
        self.model.handler=removed;self.now_ref[0]+=95
        self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM schedule_reviews').fetchone()[0],0)
            self.assertEqual(conn.execute('SELECT status FROM write_intakes WHERE source_id!=?',
                (parent['source_id'],)).fetchone()[0],'failed')

    def test_over_budget_parent_is_not_silently_truncated(self):
        from unittest.mock import patch
        parent=self.reply('额度800元，外包类除外，本月生效。')
        self.observe()
        self.reply('照上面的完整条件执行。',parent['event_id'])
        with patch('harness.schedule.reply_context.MAX_REPLY_CHARACTERS',5):
            self.assertEqual(self.observe(),[])

    def test_original_reader_grant_is_required_even_for_the_project_owner(self):
        parent=self.reply('早期受限消息。');self.observe()
        with self.store.database.connect(write=True) as conn:
            conn.execute('''DELETE FROM container_readers WHERE user_id=? AND container_id IN
                (SELECT g.container_id FROM segments g JOIN source_projections p ON p.segment_id=g.id
                 WHERE p.source_id=?)''',(self.owner['id'],parent['source_id']))
        self.reply('同意之前那条。',parent['event_id'])
        self.assertEqual(self.observe(),[])

    def test_replaying_message_with_changed_reply_coordinates_is_rejected(self):
        from harness.backend.store import StoreError
        self.reply('重复消息。',event_id='stable')
        with self.assertRaises(StoreError) as error:
            self.app.state.group_answers.post_message(self.owner,self.room_a,'stable','重复消息。',uuid4().hex,
                thread_id='thread-one',parent_message_id='different')
        self.assertEqual(error.exception.status,409)
