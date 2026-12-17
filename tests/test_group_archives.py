"""Stable Feishu archive views must preserve evidence identity and per-message ACLs."""

import json
from time import time
import unittest
from unittest.mock import patch

from audit_system_integrity import AuditFixture
from harness.backend import create_app
from harness.backend.teams import TeamService
from harness.backend.feishu import FeishuWorker
from test_feishu_worker import AnswerModel, Embeddings


class GroupArchiveTests(AuditFixture):
    def recall(self, key, *, chat='oc_a'):
        payload={'header':{'event_type':'im.message.recalled_v1','event_id':'recall-'+key,
            'app_id':self.adapter.application_id,'tenant_key':self.adapter.workspace_id},
            'event':{'chat_id':chat,'message_id':key,'recall_time':str(int(time()*1000))}}
        event,=self.adapter.parse_inbound(json.dumps(payload).encode())
        self.assertTrue(self.worker.accept(event))

    def test_recall_updates_warmed_stable_archive_and_denies_old_citation(self):
        self.post('remove','这一条后来在飞书撤回。')
        old=self.original('remove')
        self.post('keep','保留的另一条记录。')
        archive=self.archive()
        self.assertEqual(len(archive['archiveMessages']),2)
        self.recall('remove')
        current=self.archive()
        self.assertEqual(current['id'],archive['id'])
        self.assertEqual([m['text'] for m in current['archiveMessages']],['保留的另一条记录。'])
        for path in (f"/sources/{old['source_id']}/raw",f"/space/items/{old['source_id']}"):
            self.assertEqual(self.request('GET',path,self.reader_token).status_code,404)

    def test_recall_hides_unprojected_raw_message_in_space(self):
        with patch.object(self.app.state.qa.model,'complete_json',return_value=({'results':[
            {'id':'waiting','parts':[{'quote':None,'kind':'noise','project_ids':[]}]}]},{})):
            self.post('waiting','收到，谢谢。')
        self.assertIsNone(self.original('waiting'))
        self.assertEqual(len(self.archive()['archiveMessages']),1)
        self.recall('waiting')
        self.assertEqual(self.listing(),[])

    def test_recall_reaches_archived_room_after_rebinding_back(self):
        self.post('old-room','旧入口已收录的消息。')
        old=self.original('old-room')
        path=f'/teams/{self.team["id"]}/projects/{self.project}/groups'
        for group in ('oc_b','oc_a'):
            self.assertEqual(self.request('PUT',path,self.owner_token,self.binding(group)).status_code,204)
        self.post('new-room','新入口保留的消息。')
        self.assertIn(old['source_id'],self.archive()['sourceIds'])
        self.recall('old-room')
        current=self.archive()
        self.assertEqual([m['text'] for m in current['archiveMessages']],['新入口保留的消息。'])
        self.assertEqual(self.request('GET',f"/sources/{old['source_id']}/raw",self.reader_token).status_code,404)

    def listing(self, token=None):
        response = self.request("GET", f'/space/items?team_id={self.team["id"]}', token or self.reader_token)
        self.assertEqual(response.status_code, 200, response.text)
        return [row for row in response.json() if row["type"] == "group_chat"]

    def archive(self, token=None):
        rows = self.listing(token)
        self.assertEqual(len(rows), 1, "One group must produce one stable Space archive")
        return rows[0]

    def post(self, key, text, *, sender="ou_owner", stamp=None, chat="oc_a", drain=True):
        body = self.envelope(key, text, sender)
        body["event"]["message"]["chat_id"] = chat
        body["event"]["message"]["create_time"] = str(int((stamp if stamp is not None else time()) * 1000))
        event, = self.adapter.parse_inbound(json.dumps(body).encode())
        self.assertTrue(self.worker.accept(event))
        self.assertTrue(self.worker.process_next())
        if drain:
            self.drain()
        return event

    def original(self, key):
        with self.store.database.connect() as conn:
            return conn.execute("""
                SELECT c.id AS container_id, c.digest, s.id AS source_id FROM room_messages m
                JOIN containers c ON c.id=m.container_id JOIN segments g ON g.container_id=c.id
                JOIN source_projections p ON p.segment_id=g.id AND p.retired=0 JOIN sources s ON s.id=p.source_id
                WHERE m.event_id=? ORDER BY g.ordinal LIMIT 1
            """, (key,)).fetchone()

    def test_same_group_is_one_stable_item_and_appends_in_chronological_order(self):
        now = time()
        self.post("first", "第一条确定的项目记录。", stamp=now-20)
        first = self.archive()
        self.post("third", "第三条确定的项目记录。", sender="ou_reader", stamp=now-2)
        self.post("second", "第二条乱序送达的记录。", stamp=now-10)
        archive = self.archive()
        self.assertEqual(archive["id"], first["id"])
        self.assertEqual(len(archive.get("archiveMessages", [])), 3, archive)
        self.assertEqual([row["text"] for row in archive["archiveMessages"]],
                         ["第一条确定的项目记录。", "第二条乱序送达的记录。", "第三条确定的项目记录。"])
        self.assertTrue(all(row["author"] and row["sentAt"] and row["id"] for row in archive["archiveMessages"]))

    def test_repeated_event_does_not_append_or_reindex_old_evidence(self):
        event = self.post("repeated", "原始确定的项目事实。")
        original = self.original("repeated")
        before = self.store.blobs.path(original["digest"]).read_bytes()
        with self.store.database.connect() as conn:
            chunks = [tuple(row) for row in conn.execute("SELECT id, body, char_start, char_end FROM qa_chunks WHERE source_id=?",
                                                       (original["source_id"],))]
        self.post("next", "后续新增的项目事实。")
        self.assertFalse(self.worker.accept(event))
        self.assertEqual(self.store.blobs.path(original["digest"]).read_bytes(), before)
        with self.store.database.connect() as conn:
            current = [tuple(row) for row in conn.execute("SELECT id, body, char_start, char_end FROM qa_chunks WHERE source_id=?",
                                                        (original["source_id"],))]
        self.assertEqual(current, chunks)
        archive = self.archive()
        self.assertEqual(len(archive.get("archiveMessages", [])), 2)

    def test_old_source_links_remain_readable_and_can_open_the_group_view(self):
        self.post("old-citation", "旧引用需要保持可定位。")
        original = self.original("old-citation")
        first = self.archive()
        self.post("after-citation", "后续新增消息。")
        individual = self.request("GET", f'/space/items/{original["source_id"]}', self.reader_token)
        self.assertEqual(individual.status_code, 200, individual.text)
        self.assertEqual(individual.json()["content"], "旧引用需要保持可定位。")
        view = self.request("GET", f'/space/items/{original["source_id"]}?group_view=true', self.reader_token)
        self.assertEqual(view.status_code, 200, view.text)
        self.assertEqual(view.json()["id"], first["id"])
        self.assertIn(original["source_id"], view.json()["sourceIds"])
        self.assertIn("archiveMessages", view.json())
        self.assertTrue(any(original["source_id"] in row["sourceIds"] for row in view.json()["archiveMessages"]))
        self.assertEqual(self.request("GET", f'/sources/{original["source_id"]}/raw', self.reader_token).status_code, 200)

    def test_new_messages_are_indexed_incrementally_and_retrievable(self):
        self.post("old-index", "已知预算是100元。")
        previous = self.original("old-index")["source_id"]
        self.post("new-index", "后续交付约定是周四提交报表。")
        new = self.original("new-index")["source_id"]
        archive = self.archive()
        self.assertIn(previous, archive["sourceIds"])
        self.assertIn(new, archive["sourceIds"])
        hits, _ = self.app.state.qa.retriever.search(self.reader, [self.project], "周四提交报表")
        self.assertIn(new, {hit["source_id"] for hit in hits})

    def test_personal_tags_persist_on_stable_archive_without_sharing(self):
        self.post("tag-first", "可标记的项目记录。")
        source = self.original("tag-first")["source_id"]
        self.assertEqual(self.request("PATCH", f'/space/items/{source}/tags', self.reader_token,
                                     {"personal_tags": ["旧的单条标签"]}).status_code, 204)
        archive = self.archive()
        self.assertIn("旧的单条标签", archive["personalTags"])
        path = f'/space/items/{archive["id"]}/tags'
        response = self.request("PATCH", path, self.reader_token, {"personal_tags": ["待跟进"]})
        self.assertEqual(response.status_code, 204, response.text)
        self.post("tag-next", "第二条记录。")
        current = self.archive()
        self.assertEqual(current["id"], archive["id"])
        self.assertIn("待跟进", current["personalTags"])
        self.assertNotIn("旧的单条标签", current["personalTags"])
        self.assertNotIn("待跟进", self.listing(self.owner_token)[0]["personalTags"])
        self.assertEqual(self.request("PATCH", path, self.reader_token, {"personal_tags": []}).status_code, 204)
        self.assertEqual(self.archive()["personalTags"], [])

    def test_departure_hides_the_entire_archive_and_all_its_source_aliases(self):
        self.post("before-leave", "退出项目后不能看到的记录。")
        archive = self.archive()
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.worker._refresh_audience(self.room, "oc_a")
        self.assertEqual(self.listing(), [])
        for key in [archive["id"], *archive["sourceIds"]]:
            self.assertEqual(self.request("GET", f"/space/items/{key}", self.reader_token).status_code, 404)
        self.assertEqual(self.request("GET", f'/space/items/{archive["id"]}/team', self.reader_token).status_code, 404)

    def test_late_newcomer_does_not_gain_old_message_reader_grants(self):
        self.post("private-before-join", "新成员入群前的原始受限记录。")
        archive = self.archive()
        TeamService(self.store).join(self.outsider, self.team["inviteCode"])
        self.worker.members["ou_late"] = self.outsider["id"]
        self.transport.groups["oc_a"].append("ou_late")
        self.worker.sync_member(self.room, "oc_a", "ou_late")
        self.post("after-newcomer", "新成员有权读取的后续记录。")
        late = self.archive(self.outsider_token)
        self.assertEqual(late["id"], archive["id"])
        self.assertNotIn("入群前", late["content"])
        self.assertEqual(len(late.get("archiveMessages", [])), 1)

    def test_noise_and_failed_attribution_stay_in_same_archive(self):
        self.post("fact", "已索引的项目事实。")
        first = self.archive()
        with patch.object(self.app.state.qa.model, "complete_json", return_value=({"results": [{
            "id": "noise", "parts": [{"quote": None, "kind": "noise", "project_ids": []}]}]}, {})):
            self.post("noise", "收到，谢谢。")
        current = self.archive()
        self.assertEqual(current["id"], first["id"])
        self.assertIn("收到，谢谢", current["content"])
        self.assertEqual(len(current.get("archiveMessages", [])), 2)
        self.assertEqual(len(current["sourceIds"]), 1)

    def test_restart_and_group_rename_keep_the_same_archive_id(self):
        self.post("before-restart", "稳定记录。")
        first = self.archive()
        with self.store.database.connect(write=True) as conn:
            conn.execute("UPDATE team_groups SET name='新的群名称' WHERE id='oc_a'")
        app = create_app(self.root, qa_model=AnswerModel(), embedder=Embeddings(), feishu_setup=self.setup)
        current = app.state.space.list(self.reader, self.team["id"]) if hasattr(app.state, "space") else None
        if current is None:
            from harness.backend.space import Space
            current = Space(app.state.store).list(self.reader, self.team["id"])
        archive, = [row for row in current if row["type"] == "group_chat"]
        self.assertEqual(archive["id"], first["id"])
        self.assertIn("新的群名称", archive["title"])

    def test_common_scope_does_not_bypass_project_revocation_for_group_evidence(self):
        self.post("scope-record", "项目原始受限证据。")
        original = self.original("scope-record")
        response = self.request("PATCH", f'/space/items/{original["source_id"]}/tags', self.owner_token,
                                {"tags": ["audit project", "通用"]})
        self.assertEqual(response.status_code, 204, response.text)
        self.transport.groups["oc_a"] = ["ou_owner"]
        self.worker._refresh_audience(self.room, "oc_a")
        self.assertEqual(self.listing(), [])

    def test_shared_source_only_exposes_the_current_users_project_fragments(self):
        second = self.request("POST", f'/teams/{self.team["id"]}/projects', self.owner_token,
            {"name": "hidden project", **self.binding("oc_b")}).json()["id"]
        self.transport.groups["oc_mixed"] = ["ou_owner", "ou_reader"]
        source = {"id": "mixed", "kind": "group_chat", "provider": "feishu", "providerLabel": "飞书",
                  "name": "mixed source", "externalRefId": "oc_mixed"}
        for project in (self.project, second):
            response = self.request("PUT", f'/teams/{self.team["id"]}/projects/{project}/data-sources', self.owner_token,
                {"data_sources": [source], "new_external_groups": [{"id": "oc_mixed", "platform": "feishu",
                  "platformLabel": "飞书", "groupName": "mixed source", "isMultiProject": True}]})
            self.assertEqual(response.status_code, 204, response.text)

        def attribution(_task, _instructions, data, *, max_tokens):
            parts = [
                {"quote": "audit project的确定预算为100元。", "kind": "fact", "project_ids": [self.project]},
                {"quote": "hidden project的保密预算为900元。", "kind": "fact", "project_ids": [second]},
            ]
            return {"results": [{"id": data["units"][0]["id"], "parts": parts}]}, {}

        with patch.object(self.app.state.qa.model, "complete_json", side_effect=attribution):
            self.post("mixed-note", "audit project的确定预算为100元。hidden project的保密预算为900元。", chat="oc_mixed")
        reader = self.archive()
        owner = self.archive(self.owner_token)
        self.assertEqual(reader["id"], owner["id"])
        self.assertIn("100元", reader["content"])
        self.assertNotIn("hidden project", json.dumps(reader, ensure_ascii=False))
        self.assertNotIn("900元", json.dumps(reader, ensure_ascii=False))
        self.assertIn("900元", owner["content"])
        self.assertLess(len(reader["sourceIds"]), len(owner["sourceIds"]))

    def test_rebinding_back_to_same_group_keeps_archive_and_source_links_stable(self):
        self.post("before-switch", "切群前的历史记录。")
        before = self.archive()
        original = self.original("before-switch")
        path = f'/teams/{self.team["id"]}/projects/{self.project}/groups'
        for group in ("oc_b", "oc_a"):
            response = self.request("PUT", path, self.owner_token, self.binding(group))
            self.assertEqual(response.status_code, 204, response.text)
        self.post("after-switch", "切回该群后的新记录。")
        current = self.archive()
        self.assertEqual(current["id"], before["id"])
        self.assertEqual(len(current["archiveMessages"]), 2)
        self.assertIn(original["source_id"], current["sourceIds"])

    def test_bulk_scope_edits_keep_original_projects_and_personal_tags(self):
        self.post("scope-first", "范围操作记录一。")
        self.post("scope-second", "范围操作记录二。")
        archive = self.archive()
        path = f'/space/items/{archive["id"]}/tags'
        response = self.request("PATCH", path, self.reader_token, {"tags": ["audit project", "通用"]})
        self.assertEqual(response.status_code, 204, response.text)
        self.assertIn("通用", self.archive()["tags"])
        self.assertEqual(self.request("PATCH", path, self.reader_token, {"tags": ["通用"]}).status_code, 422)
        self.assertEqual(self.request("PUT", f'/space/items/{archive["id"]}', self.reader_token,
                                     {"title": "rewritten", "content": "fabrication"}).status_code, 403)

    def test_one_group_cannot_merge_into_a_different_group_archive(self):
        self.post("group-a", "群A唯一可识别内容。")
        first = self.archive()
        second = self.request("POST", f'/teams/{self.team["id"]}/projects', self.owner_token,
            {"name": "second", **self.binding("oc_b")}).json()["id"]
        room = self.worker.bind_room("oc_b", "group B", [second])
        self.worker.sync_member(room, "oc_b", "ou_reader")
        self.post("group-b", "群B唯一可识别内容。", chat="oc_b")
        rows = self.listing()
        self.assertEqual(len(rows), 2)
        a = next(row for row in rows if row["id"] == first["id"])
        self.assertNotIn("群B", a["content"])

    def test_archive_mapping_can_be_rebuilt_for_old_events_without_reimport(self):
        self.post("old-database", "已有消息不用重新导入。")
        archive = self.archive()
        with self.store.database.connect(write=True) as conn:
            original_count = conn.execute("SELECT count(*) FROM sources").fetchone()[0]
            conn.execute("DELETE FROM feishu_group_archives")
        reopened = create_app(self.root, qa_model=AnswerModel(), embedder=Embeddings(), feishu_setup=self.setup)
        from harness.backend.space import Space
        visible = [row for row in Space(reopened.state.store).list(self.reader, self.team["id"]) if row["type"] == "group_chat"]
        self.assertEqual(visible[0]["id"], archive["id"])
        self.assertEqual(visible[0]["content"], archive["content"])
        with reopened.state.store.database.connect() as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM sources").fetchone()[0], original_count)


if __name__ == "__main__":
    unittest.main()
