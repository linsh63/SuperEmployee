"""Freeze reference separately from runtime inputs and reuse production admission."""
import json
from pathlib import Path

from harness.backend import create_app  # noqa: F401
from harness.schedule.admission import PROMPT_VERSION, WRITE_PROMPT, aggregate, build_payload, validate_assessment
from evaluation.public_benchmarks.common import atomic_json,digest,file_hash,freeze

VERSION='review-admission-v2-component-1'
ARMS=('keyword','legacy','current')


def current_payload(case):
    context=[{k:v for k,v in row.items() if k in {'id','text','at','author_id','source_id','container_id'}}
             for row in case['context'] if row.get('id')!=case.get('record_id')]
    # The old dataset has no real vote/pending/withdrawal ledger. Never fabricate one from Gold.
    return build_payload(case['text'],project_ids=case['bound_project_ids'],records=context,registry_available=False)


def parse_current(raw,payload):
    units=validate_assessment(raw,payload)
    claims=[{**u['claim'],'quote':u['quote']} for u in units if u['admission']=='review']
    return {'prediction':aggregate(units),'units':units,'claims':claims}


def implementation():
    root=Path(__file__).resolve().parents[2]
    files=[*Path(__file__).parent.glob('*.py'),root/'harness/schedule/admission.py',
           root/'harness/schedule/baseline.py',
           root/'harness/schedule/context.py',root/'harness/schedule/writing.py',root/'harness/qa/providers.py',
           root/'harness/ingestion/classifier.py']
    return {str(p.relative_to(root)):file_hash(p) for p in sorted(files)}


def prepare(inputs,reference,output):
    inputs,reference,output=Path(inputs),Path(reference),Path(output)
    prior_manifest=inputs.parent/'reference-manifest.json'
    if prior_manifest.exists():
        prior=json.loads(prior_manifest.read_text())['files']
        if file_hash(inputs)!=prior.get('inputs.json') or file_hash(reference)!=prior.get('reference.json'):
            raise ValueError('Original frozen reference/input checksum mismatch')
    cases=json.loads(inputs.read_text());refs=json.loads(reference.read_text())
    ids=[case['record_id'] for case in cases]
    if not ids or len(set(ids))!=len(ids) or set(ids)!={r['record_id'] for r in refs['rows']}:
        raise ValueError('Reference must cover exactly the unique runtime record IDs')
    banned={'gold','original_label','expected_review','admission','predicted_review','answer_facts','reference'}
    def check(value):
        if isinstance(value,dict):
            if value.keys() & banned:raise ValueError('Reference fields in runtime input')
            for item in value.values():check(item)
        elif isinstance(value,list):
            for item in value:check(item)
    for case in cases:
        check(case)
        if not isinstance(case['text'],str) or not case['text'].strip():raise ValueError('Empty target')
        if 'evaluated_at' in case:
            if any(row.get('at',case['evaluated_at'])>case['evaluated_at'] for row in case['context']):
                raise ValueError('Future record in runtime context')
    for row in refs['rows']:
        if row['admission'] not in {'review','no_review','needs_context'}:raise ValueError('Invalid label')
    output.mkdir(parents=True,exist_ok=True)
    freeze(output/'inputs.json',cases);freeze(output/'reference.json',refs)
    audit=inputs.parent/'annotation-independence-audit.json'
    plan={'version':VERSION,'ids':ids,'records':len(ids),'arms':list(ARMS),
          'input_sha256':file_hash(output/'inputs.json'),'reference_sha256':file_hash(output/'reference.json'),
          'implementation':implementation(),'prompt_version':PROMPT_VERSION,'prompt_sha256':digest(WRITE_PROMPT),
          'scope':'Fixed original Dev component; legacy shares the production baseline, current shares the opt-in three-way prompt/schema/guards/context selection. Frozen source context, no real DB registry; not whole-system or public benchmark.',
          'production_default':'baseline; the current arm remains the explicit three_way experiment',
          'annotation_provenance':refs.get('provenance','Provided reference; no independent-human claim'),
          'annotation_independence':json.loads(audit.read_text()) if audit.exists() else None,
          'old_results':'Retained; old type-mapping 66.7% is not a comparable admission score.',
          'no_tuning':'One prediction per arm/record, failed attempts retained; no post-result relabeling.'}
    freeze(output/'plan.json',plan)
    return plan


def verify(output):
    output=Path(output);plan=json.loads((output/'plan.json').read_text())
    if plan['version']!=VERSION or plan['implementation']!=implementation():
        raise ValueError('Frozen implementation changed; use a new output directory')
    for name,key in [('inputs.json','input_sha256'),('reference.json','reference_sha256')]:
        if file_hash(output/name)!=plan[key]:raise ValueError('Frozen evaluation data changed')
    return plan
