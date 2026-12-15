"""Native MyContext contracts and our explicit team-scope/replay safeguards."""

import json
from pathlib import Path
import shutil
import unittest


@unittest.skipUnless(shutil.which('node'), 'Node.js needed for unmodified upstream TypeScript')
class PeopleContextTests(unittest.TestCase):
    def candidate(self):
        return {'facet': 'role', 'scope': 'contact', 'scopeRef': 'project-a/person-a',
                'key': 'responsibility', 'value': 'Backend service', 'confidence': .6,
                'evidence': ['msg-1'], 'source': 'llm'}

    def existing(self):
        candidate = self.candidate()
        return {'id': 'profile-1', 'facet': candidate['facet'], 'scope': candidate['scope'],
                'scopeRef': candidate['scopeRef'], 'key': candidate['key'],
                'valueJson': json.dumps(candidate['value']), 'confidence': .6,
                'evidenceJson': json.dumps(candidate['evidence']), 'source': 'llm',
                'conflictJson': None, 'revision': 1, 'windowStart': None,
                'windowEnd': None, 'updatedAt': 1}

    def test_original_files_are_unchanged_from_the_recorded_snapshot(self):
        from harness.people.mycontext import verify_upstream
        self.assertEqual(verify_upstream(), 4)

    def test_native_attribution_rejects_other_people_and_unknown_evidence(self):
        from harness.people.mycontext import native
        for authorship, reason in (({'msg-1': False}, 'no_self_evidence'),
                                   ({'msg-other': True}, 'unknown_evidence')):
            result = native('attribution', candidate=self.candidate(), authorship=authorship)
            self.assertEqual(result, {'ok': False, 'reason': reason})

    def test_native_tasks_allow_foreign_context_but_role_requires_own_evidence(self):
        from harness.people.mycontext import native
        candidate = {**self.candidate(), 'facet': 'tasks', 'evidence': ['msg-1', 'msg-2']}
        authorship = {'msg-1': True, 'msg-2': False}
        self.assertTrue(native('attribution', candidate=candidate, authorship=authorship)['ok'])
        candidate['facet'] = 'role'
        self.assertEqual(native('attribution', candidate=candidate, authorship=authorship)['reason'], 'foreign_evidence')

    def test_host_does_not_accept_the_upstream_empty_authorship_fallback(self):
        from harness.people.mycontext import validate_candidate
        # Upstream permits empty maps for legacy tests; a team adapter must not.
        result = validate_candidate(self.candidate(), {}, scope_ref='project-a/person-a')
        self.assertEqual(result, {'ok': False, 'reason': 'missing_authorship'})
        result = validate_candidate(self.candidate(), {'msg-1': True}, scope_ref='project-b/person-a')
        self.assertEqual(result['reason'], 'wrong_scope')

    def test_native_merge_retains_conflicts_and_respects_user_corrections(self):
        from harness.people.mycontext import native
        existing, candidate = self.existing(), self.candidate()
        candidate['value'] = 'Frontend service'
        result = native('merge', existing=existing, candidate=candidate)
        self.assertEqual(result['relation'], 'conflict')
        self.assertEqual(result['conflict'], {'existing': 'Backend service', 'candidate': 'Frontend service'})
        self.assertLess(result['confidence'], .6)
        existing['source'] = 'user'
        self.assertEqual(native('merge', existing=existing, candidate=candidate)['reason'], 'user_override_wins')

    def test_native_duplicate_confirmation_bumps_confidence_but_host_replay_does_not(self):
        from harness.people.mycontext import native, merge_candidate
        result = native('merge', existing=self.existing(), candidate=self.candidate())
        self.assertAlmostEqual(result['confidence'], .65)
        result = merge_candidate(self.existing(), self.candidate())
        self.assertEqual(result, {'action': 'skip', 'reason': 'replayed_evidence'})

    def test_new_evidence_keeps_original_merge_mechanism(self):
        from harness.people.mycontext import native, merge_candidate
        candidate = {**self.candidate(), 'evidence': ['msg-2']}
        self.assertEqual(merge_candidate(self.existing(), candidate),
                         native('merge', existing=self.existing(), candidate=candidate))

    def test_scope_change_is_rejected_before_native_merge(self):
        from harness.people.mycontext import merge_candidate
        candidate = {**self.candidate(), 'scopeRef': 'project-b/person-a'}
        with self.assertRaises(ValueError):
            merge_candidate(self.existing(), candidate)

    def test_unicode_survives_stream_boundaries_and_duplicate_evidence_is_rejected(self):
        from harness.people.mycontext import merge_candidate
        candidate = {**self.candidate(), 'value': '负责接口维护。' * 10000}
        self.assertEqual(merge_candidate(None, candidate)['value'], candidate['value'])
        candidate = {**self.candidate(), 'evidence': ['msg-1', 'msg-1']}
        with self.assertRaises(ValueError):
            merge_candidate(None, candidate)

    def test_native_parser_drops_fabricated_evidence_and_not_the_valid_neighbor(self):
        from harness.people.mycontext import native
        text = json.dumps({'items': [
            {'key': 'bad', 'value': 'not supported', 'evidence': [99], 'confidence': .9},
            {'key': 'ok', 'value': 'Backend service', 'evidence': [1], 'confidence': .8}]})
        result = native('parse', text=text, facet='role', messages=[{'id': 'msg-1'}],
                        scope={'scope': 'contact', 'scopeRef': 'project-a/person-a'})
        self.assertEqual(result['droppedNoEvidence'], 1)
        self.assertEqual(len(result['candidates']), 1)
        self.assertEqual(result['candidates'][0]['evidence'], ['msg-1'])


if __name__ == '__main__':
    unittest.main()
