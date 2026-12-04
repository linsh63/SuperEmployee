"""Read allowlisted passages from the two frozen Dev workspaces."""

from hashlib import sha256
import json
from pathlib import Path
import re

from .catalog import HISTORY, LIVE, PROJECTS, SHARED

MARKER = re.compile(r"^<!--\s*([\w.-]+)\s*-->\s*$", re.MULTILINE)
CONTACT = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
BLIND_DIRS = {"holdout", "prod-delivery-v3"}


def read_file(root, relative, digests):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or BLIND_DIRS.intersection(path.parts):
        raise ValueError("seed file escapes the Dev workspace")
    raw = path.read_bytes()
    digests[relative] = sha256(raw).hexdigest()
    return raw


def load_seeds(v3: Path, v4_root: Path, *, reuse=False):
    v3 = v3.resolve()
    v4 = (v4_root.resolve() / "dev").resolve()
    if BLIND_DIRS.intersection((*v3.parts, *v4.parts)) or v4.parent != v4_root.resolve() or v4.name != "dev":
        raise ValueError("seed paths must resolve to Dev")
    digests = {"v3": {}, "v4_dev": {}}
    suite = json.loads(read_file(v3, "suite.json", digests["v3"]))
    if (suite["split_role"], suite["stage"], suite["dataset_id"]) != ("dev", "frozen", "zh-corp-ops-v3-zh-enterprise-v3-max"):
        raise ValueError("expected the frozen v3-max Dev suite")
    sources = {row["id"]: row for row in suite["sources"] if row["origin"] == "derived"}
    passages = {}
    for project in (*PROJECTS, SHARED):
        for source_id, ordinals in project.sources:
            row = sources[source_id]
            raw = read_file(v3, row["path"], digests["v3"]).decode("utf-8")
            markers = list(MARKER.finditer(raw))
            bodies = {marker[1]: raw[marker.end():markers[i + 1].start() if i + 1 < len(markers) else len(raw)].strip()
                      for i, marker in enumerate(markers)}
            for ordinal in ordinals:
                record_id = row["record_ids"][ordinal - 1]
                body = CONTACT.sub("[联系方式已隐藏]", bodies[record_id])
                if not body:
                    raise ValueError(f"empty seed record {record_id}")
                passages[record_id] = {"text": body, "path": row["path"], "origin": "v3_dev_derived",
                                       "source_id": source_id, "seed_locator": row["seed_locator"]}
    runtime = json.loads(read_file(v4, "runtime.json", digests["v4_dev"]))
    gold = json.loads(read_file(v4, "gold.json", digests["v4_dev"]))
    if any(doc["split"] != "dev" or doc["dataset_id"] != "corp-ops-v4-mixed" for doc in (runtime, gold)):
        raise ValueError("expected the v4 mixed Dev input")
    labels = {row["record_id"]: row for row in gold["records"]}
    wanted = {**HISTORY, LIVE: ("campaign-618", "owner_decision")}
    for container in runtime["containers"]:
        for record in container["records"]:
            key = record["id"]
            label = labels.get(key)
            reusable = reuse and label and label["classification"] == "fact" and label["project_ids"] in (
                ["campaign-618"], ["campaign-flagship"],
            )
            if key not in wanted and not reusable:
                continue
            project_id, classification = wanted[key] if key in wanted else (label["project_ids"][0], "fact")
            if labels[key]["project_ids"] != [project_id] or labels[key]["classification"] != classification:
                raise ValueError(f"unexpected curated seed label for {key}")
            raw = read_file(v4, container["path"], digests["v4_dev"])
            body = raw[record["byte_start"]:record["byte_end"]].decode("utf-8")
            if reusable and (CONTACT.search(body) or re.search(r"预算执行率.{0,30}权重|权重.{0,30}预算执行率", body)):
                continue
            passages[key] = {
                "text": body,
                "path": container["path"], "origin": "v4_dev_synthetic", "classification": classification,
                "project_id": project_id, "source_id": container["id"], "seed_locator": key,
                "source_kind": container["kind"], "source_title": container.get("title", container["id"]),
            }
    if not wanted.keys() <= passages.keys():
        raise ValueError("the expected Dev timeline is incomplete")
    return passages, digests
