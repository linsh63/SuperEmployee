"""Durable group-window attempts, authorized recovery and idempotent retries."""
from test_chat_topic_state_machine import ChatTopicFixture
from harness.schedule.writing import WritingService


class ChatWindowRecoveryTests(ChatTopicFixture):
    def fail_window(self):
        ids=[self.post_chat(self.room_a,self.owner,'讨论第一条。'),self.post_chat(self.room_a,self.owner,'第二条。',advance_sec=1)]
        self.model.handler=lambda *_:(_ for _ in ()).throw(OSError('fixture failure'))
        self.now_ref[0]+=95
        self.assertTrue(self.app.state.writing.process_next())
        items=self.call('GET',f'/teams/{self.team}/schedule/writing-windows')['items']
        self.assertTrue(items)
        return ids,items[0]

    def test_failed_attempt_lists_sources_and_retries_as_one_window(self):
        ids,row=self.fail_window()
        self.assertEqual(row['status'],'failed')
        self.assertEqual(set(row['source_ids']),set(ids))
        path=f"/schedule/writing-windows/{row['id']}/retry"
        first=self.call('POST',path,status=202)
        self.assertEqual(self.call('POST',path,status=202),first)
        self.model.handler=lambda *_:({'topics':[]},{})
        self.assertTrue(self.app.state.writing.process_next())
        completed=self.call('GET',f'/teams/{self.team}/schedule/writing-windows?status=completed')['items']
        self.assertEqual(len(completed),1)
        self.assertEqual(completed[0]['retry_of'],row['id'])
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM write_admission_runs').fetchone()[0],4)
            self.assertEqual(conn.execute('SELECT count(*) FROM chat_topic_windows').fetchone()[0],1)

    def test_source_retry_requeues_the_whole_failed_window(self):
        ids,row=self.fail_window()
        self.call('POST',f'/sources/{ids[0]}/writing/retry',status=202)
        with self.store.database.connect() as conn:
            self.assertEqual({r[0] for r in conn.execute('SELECT status FROM write_intakes')},{'queued'})

    def test_restart_expires_attempt_without_a_model_and_preserves_audit(self):
        self.post_chat(self.room_a,self.owner,'任务开始后进程消失。');self.now_ref[0]+=95
        first=self.app.state.writing._claim_chat_window()
        self.now_ref[0]+=301
        restarted=WritingService(self.store,None,clock=self.clock,admission_mode='topic_state_machine')
        self.assertTrue(restarted.process_next())
        rows=self.call('GET',f'/teams/{self.team}/schedule/writing-windows')['items']
        self.assertEqual(rows[0]['error'],'write_lease_expired')
        before=len(self.model.calls)
        self.app.state.writing._process_chat_window(first)
        self.assertEqual(len(self.model.calls),before)
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM write_admission_runs').fetchone()[0],1)

    def test_revoked_source_denies_window_query_and_atomic_retry(self):
        ids,row=self.fail_window()
        with self.store.database.connect(write=True) as conn:
            conn.execute('UPDATE source_projections SET retired=1 WHERE source_id=?',(ids[-1],))
        self.assertEqual(self.call('GET',f'/teams/{self.team}/schedule/writing-windows')['items'],[])
        self.call('POST',f"/schedule/writing-windows/{row['id']}/retry",status=404)
        with self.store.database.connect() as conn:
            self.assertEqual({r[0] for r in conn.execute('SELECT status FROM write_intakes')},{'failed'})

    def test_retry_does_not_mix_in_new_messages_or_run_in_baseline_mode(self):
        ids,row=self.fail_window()
        self.call('POST',f"/schedule/writing-windows/{row['id']}/retry",status=202)
        baseline=WritingService(self.store,self.model,clock=self.clock,admission_mode='baseline')
        job=baseline._claim()
        self.assertNotIn(job['source_id'] if job else None,ids)
        latest=self.post_chat(self.room_a,self.owner,'新来的消息。',advance_sec=1)
        window=self.app.state.writing._claim_chat_window()
        self.assertEqual({j['source_id'] for j in window['jobs']},set(ids))
        self.assertNotIn(latest,{j['source_id'] for j in window['jobs']})

    def test_concurrent_retries_create_one_request_and_one_child_attempt(self):
        from concurrent.futures import ThreadPoolExecutor
        ids,row=self.fail_window()
        with ThreadPoolExecutor(max_workers=2) as pool:
            replies=list(pool.map(lambda _:self.app.state.writing.windows.retry(self.owner,row['id']),range(2)))
        self.assertEqual(replies[0],replies[1])
        self.model.handler=lambda *_:({'topics':[]},{})
        self.assertTrue(self.app.state.writing.process_next())
        with self.store.database.connect() as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM chat_window_retries').fetchone()[0],1)
            self.assertEqual(conn.execute('SELECT count(*) FROM chat_topic_attempts').fetchone()[0],2)
        again=self.call('POST',f"/schedule/writing-windows/{row['id']}/retry",status=202)
        self.assertEqual(again['status'],'completed')

    def test_query_pagination_and_scope_bound_cursors(self):
        _,first=self.fail_window()
        self.now_ref[0]+=120
        _,second=self.fail_window()
        path=f'/teams/{self.team}/schedule/writing-windows?limit=1'
        page=self.call('GET',path)
        self.assertEqual(page['items'][0]['id'],second['id'])
        self.assertIsNotNone(page['next_cursor'])
        next_page=self.call('GET',path+'&cursor='+page['next_cursor'])
        self.assertEqual(next_page['items'][0]['id'],first['id'])
        self.assertIsNone(next_page['next_cursor'])
        self.call('GET',path+'&status=completed&cursor='+page['next_cursor'],status=422)
        self.call('GET',path+'&cursor=not-json',status=422)
        rows=self.call('GET',path+'&project_id='+self.project_b)
        self.assertEqual(rows['items'],[])

    def test_invalidated_queued_retry_keeps_audit_and_can_be_retried_after_repair(self):
        ids,row=self.fail_window()
        self.call('POST',f"/schedule/writing-windows/{row['id']}/retry",status=202)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET status='failed' WHERE id=?",(ids[0],))
        without_model=WritingService(self.store,None,clock=self.clock,admission_mode='topic_state_machine')
        self.assertTrue(without_model.process_next())
        listing=self.call('GET',f'/teams/{self.team}/schedule/writing-windows')['items']
        self.assertEqual(listing[0]['retry_status'],'failed')
        self.call('POST',f"/schedule/writing-windows/{row['id']}/retry",status=409)
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE sources SET status='ready' WHERE id=?",(ids[0],))
        self.call('POST',f"/schedule/writing-windows/{row['id']}/retry",status=202)
        with self.store.database.connect() as conn:
            self.assertEqual([r[0] for r in conn.execute('SELECT status FROM chat_window_retry_audit ORDER BY id')],
                             ['queued','failed','queued'])

    def test_late_expired_worker_cannot_overwrite_a_successful_retry(self):
        self.post_chat(self.room_a,self.owner,'原始窗口。');self.now_ref[0]+=95
        original=self.app.state.writing._claim_chat_window()
        self.now_ref[0]+=301
        self.app.state.writing.model=None
        self.assertTrue(self.app.state.writing.process_next())
        self.call('POST',f"/schedule/writing-windows/{original['window_id']}/retry",status=202)
        self.app.state.writing.model=self.model
        self.model.handler=lambda *_:({'topics':[]},{})
        self.assertTrue(self.app.state.writing.process_next())
        self.app.state.writing._process_chat_window(original)
        with self.store.database.connect() as conn:
            self.assertEqual([r[0] for r in conn.execute('SELECT status FROM chat_topic_attempts ORDER BY started_at')],
                             ['failed','completed'])

    def test_an_unrelated_user_cannot_list_inspect_or_retry_the_window(self):
        _,row=self.fail_window()
        stranger=self.store.create_user('outsider@window.test','fixture-password')
        from harness.backend.store import StoreError
        for operation in (lambda:self.app.state.writing.windows.list(stranger,self.team),
                          lambda:self.app.state.writing.windows.detail(stranger,row['id']),
                          lambda:self.app.state.writing.windows.retry(stranger,row['id'])):
            with self.assertRaises(StoreError) as error:operation()
            self.assertEqual(error.exception.status,404)
