"""Verified publication state must survive the full Chat records path."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from harness.backend import create_app  # noqa: F401
from harness.backend.knowledge import ChangeService
from harness.backend.store import BackendStore
from harness.qa.service import AnswerService


class Embedding:
    name = 'authority-fixture'

    def embed(self, texts):
        return [[1., 0.] for _ in texts]


class RuleAuthorityContextTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = BackendStore(Path(temp.name))
        self.owner = self.store.bootstrap_admin('owner@authority.test', 'fixture-password')
        self.member = self.store.create_user('member@authority.test', 'fixture-password')
        self.project = self.store.create_project(self.owner, 'Authority project')['id']
        self.store.set_membership(self.owner, self.project, self.member['id'], 'member')
        self.qa = AnswerService(self.store, object(), Embedding())
        self.at = datetime(2030, 1, 1, tzinfo=timezone.utc).timestamp()
        self.base = None

    def upload(self, body, *, governed=False, visibility='project'):
        source = self.store.queue_import(self.owner, self.project, 'evidence.md', body, [], visibility,
                                         uuid4().hex, governed=governed)['id']
        self.store.process_next()
        while self.qa.retriever.index_next():
            pass
        return source

    def publish(self, value, at, *, visibility='project'):
        source = self.upload('Effective KPI weight is ' + value, governed=True, visibility=visibility)
        changes = ChangeService(self.store, self.qa,
                                knowledge_clock=lambda: datetime.fromtimestamp(at, timezone.utc))
        change = changes.propose(self.owner, project_id=self.project, rule_key='kpi-weight',
                                 source_id=source, base_version_id=self.base)
        changes.publish(self.owner, change['id'], confirmed=True, effective_at=None, request_id=uuid4().hex)
        self.base = change['id']
        return source, change['id']

    def evidence(self, at):
        with self.store.database.connect() as connection:
            snapshot = self.store.database.revision(connection), at
        rows, _ = self.qa.retriever.search(self.member, [self.project], 'KPI weight',
                                           snapshot=snapshot, channel='all')
        state = {'snapshot': snapshot, 'now': self.at + 20, 'search_first': True, 'evidence_mode': 'records'}
        return self.qa._response_evidence(state, rows)

    def test_records_mode_keeps_verified_publication_and_does_not_promote_proposal(self):
        source, version = self.publish('20%', self.at)
        proposal = self.upload('Meeting proposal: raise KPI to 25%; approval is pending.')
        rows = {row['source_id']: row for row in self.evidence(self.at + 1)}
        rule = rows[source]
        self.assertEqual(rule.get('rule_effective_status'), 'effective_at_requested_time')
        self.assertEqual(rule.get('rule_publication'), {
            'rule_key': 'kpi-weight',
            'published_at_cst': '2030-01-01T08:00:00+08:00',
            'effective_at_cst': '2030-01-01T08:00:00+08:00',
        })
        self.assertEqual(rule['knowledge_version_id'], version)
        self.assertNotIn('rule_publication', rows[proposal])
        self.assertNotIn('rule_effective_status', rows[proposal])

    def test_historical_query_keeps_the_then_active_version(self):
        old, _ = self.publish('10%', self.at)
        new, _ = self.publish('20%', self.at + 10)
        historical = {row['source_id']: row for row in self.evidence(self.at + 5)}
        current = {row['source_id']: row for row in self.evidence(self.at + 15)}
        self.assertIn(old, historical)
        self.assertNotIn(new, historical)
        self.assertIn(new, current)
        self.assertNotIn(old, current)
        self.assertIn('rule_publication', historical[old])

    def test_owner_only_publication_is_not_exposed_to_member(self):
        source, _ = self.publish('20%', self.at, visibility='owners')
        self.assertNotIn(source, {row['source_id'] for row in self.evidence(self.at + 1)})

    def test_revoked_member_cannot_receive_publication_metadata(self):
        self.publish('20%', self.at)
        self.store.set_membership(self.owner, self.project, self.member['id'], None)
        from harness.backend.store import StoreError
        with self.assertRaises(StoreError):
            self.evidence(self.at + 1)


if __name__ == '__main__':
    unittest.main()
