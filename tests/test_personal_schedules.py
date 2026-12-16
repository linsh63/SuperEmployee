"""Personal schedule time, ownership, cancellation and execution contracts."""

from datetime import datetime,timezone
from unittest.mock import patch
from uuid import uuid4
import unittest

from test_schedule_reviews import ScheduleFixture
from harness.schedule.personal import PersonalSchedules,next_weekly
from harness.backend.store import StoreError


class PersonalScheduleTests(ScheduleFixture):
    def body(self, **changes):
        return {'title':'提醒提交周报','kind':'reminder','instruction':'请提交本周周报。',
                'project_ids':[],'recurrence':'once','timezone':'Asia/Shanghai',
                'run_at':datetime.fromtimestamp(self.now+60,timezone.utc),**changes}

    def setUp(self):
        super().setUp()
        self.now = datetime(2030,1,1,tzinfo=timezone.utc).timestamp()
        self.service = PersonalSchedules(self.store,self.app.state.qa,clock=lambda:self.now)

    def test_reminder_executes_once_without_a_model_and_survives_restart(self):
        task = self.service.create(self.users[1],self.team,self.body())
        self.now += 61
        with patch.object(self.model,'complete_json',side_effect=AssertionError('No model for a reminder')):
            restarted = PersonalSchedules(self.store,None,clock=lambda:self.now)
            self.assertTrue(restarted.process_next())
            self.assertFalse(restarted.process_next())
            rows = restarted.runs(self.users[1],task['id'])
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['result']['message'],'请提交本周周报。')
        self.assertEqual(rows[0]['status'],'completed')

    def test_private_owner_and_scope_are_checked_at_execution(self):
        task = self.service.create(self.users[1],self.team,self.body(project_ids=[self.project]))
        with self.assertRaises(StoreError):
            self.service.runs(self.users[2],task['id'])
        with self.store.database.connect(write=True) as connection:
            connection.execute('DELETE FROM memberships WHERE project_id=? AND user_id=?',(self.project,self.users[1]['id']))
        self.now += 61
        self.assertTrue(self.service.process_next())
        with self.store.database.connect() as connection:
            run = connection.execute('SELECT status,result FROM personal_schedule_runs WHERE schedule_id=?',(task['id'],)).fetchone()
            self.assertEqual((run['status'],run['result']),('failed',None))

    def test_pause_resume_cancel_and_optimistic_revision(self):
        task = self.service.create(self.users[1],self.team,self.body())
        paused = self.service.action(self.users[1],task['id'],'pause',task['revision'])
        self.now += 61
        self.assertFalse(self.service.process_next())
        with self.assertRaises(StoreError):
            self.service.action(self.users[1],task['id'],'resume',task['revision'])
        resumed = self.service.action(self.users[1],task['id'],'resume',paused['revision'])
        cancelled = self.service.action(self.users[1],task['id'],'cancel',resumed['revision'])
        self.assertEqual(cancelled['status'],'cancelled')
        self.assertFalse(self.service.process_next())

    def test_weekly_timezone_does_not_replay_all_missed_weeks(self):
        task = self.service.create(self.users[1],self.team,self.body(recurrence='weekly',weekday=4,local_time='09:00'))
        self.assertEqual(datetime.fromtimestamp(task['next_run_at'],timezone.utc).hour,1)
        self.now = task['next_run_at'] + 21*86400
        self.assertTrue(self.service.process_next())
        current = next(t for t in self.service.list(self.users[1],self.team) if t['id']==task['id'])
        self.assertGreater(current['next_run_at'],self.now)
        self.assertFalse(self.service.process_next())

    def test_dst_gap_and_invalid_time(self):
        before = datetime(2030,3,9,12,tzinfo=timezone.utc).timestamp()
        due = next_weekly(before,'America/New_York','02:30',6)
        self.assertEqual(datetime.fromtimestamp(due,timezone.utc).day,17)
        with self.assertRaises(StoreError): next_weekly(before,'Bad/Timezone','09:00',1)
        with self.assertRaises(StoreError): next_weekly(before,'UTC','25:10',1)

    def test_http_create_modify_and_cancel_uses_normal_login(self):
        payload=self.body()
        payload['run_at']=payload['run_at'].isoformat()
        payload['request_id']='create-reminder'
        task=self.call('POST',f'/teams/{self.team}/schedule/tasks',self.users[1],payload,201)
        repeated=self.call('POST',f'/teams/{self.team}/schedule/tasks',self.users[1],payload,201)
        self.assertEqual(task['id'],repeated['id'])
        self.assertEqual(self.call('GET',f'/teams/{self.team}/schedule/tasks',self.users[2]),[])
        payload['instruction']='请提交更新后的周报。'
        payload.pop('request_id')
        updated=self.call('PUT',f"/schedule/tasks/{task['id']}",self.users[1],{**payload,'revision':task['revision']})
        self.assertEqual(updated['revision'],2)
        self.call('POST',f"/schedule/tasks/{task['id']}/actions",self.users[2],{'action':'cancel','revision':2},404)
        self.call('POST',f"/schedule/tasks/{task['id']}/actions",self.users[1],{'action':'cancel','revision':2})

    def test_report_uses_real_chat_with_the_requested_project_scope(self):
        from test_chat import Model
        model = Model()
        original = model.complete

        def complete(task,payload):
            if task == 'select_projects':
                self.assertEqual({p['id'] for p in payload['project_catalog']},{self.project})
                return {'action':'select','project_ids':[self.project]}
            return original(task,payload)

        model.complete = complete
        self.app.state.qa.model = model
        self.source(text='财务项目本周已完成费用核对。')
        task = self.service.create(self.users[1],self.team,self.body(
            kind='report',instruction='汇总财务项目本周进展，并引用依据。',project_ids=[self.project]))
        self.now += 61
        self.assertTrue(self.service.process_next())
        result = self.service.runs(self.users[1],task['id'])[0]
        self.assertEqual(result['status'],'completed',result)
        self.assertTrue(result['result']['run_id'])
        self.assertTrue(result['result']['citations'])

    def test_cancel_inflight_report_discards_its_delivery(self):
        task = self.service.create(self.users[1],self.team,self.body(kind='report',project_ids=[self.project]))
        self.now += 61

        def report(*args,**kwargs):
            self.service.action(self.users[1],task['id'],'cancel',task['revision'])
            return {'status':'answered','answer':'stale report','citations':[]}

        with patch('harness.backend.chat.Chat.ask',side_effect=report):
            self.assertTrue(self.service.process_next())
        row = self.service.runs(self.users[1],task['id'])[0]
        self.assertEqual((row['status'],row['result']),('cancelled',None))

    def test_parallel_workers_claim_one_reminder(self):
        from concurrent.futures import ThreadPoolExecutor
        task = self.service.create(self.users[1],self.team,self.body())
        self.now += 61
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes=list(pool.map(lambda _:self.service.process_next(),range(2)))
        self.assertEqual(sorted(outcomes),[False,True])
        self.assertEqual(len(self.service.runs(self.users[1],task['id'])),1)


if __name__ == '__main__':
    unittest.main()
