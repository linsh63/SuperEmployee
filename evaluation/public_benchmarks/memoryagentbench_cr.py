"""Pinned MemoryAgentBench Conflict_Resolution schema and official SubEM semantics.

Scoring follows utils/eval_other_utils.py at upstream 538026089d1a8a8eff05121d0db89b388f360eba
(MIT). The upstream metric intentionally matches substrings, including inside words.
"""

import ast
from pathlib import Path
import re
import string

from .conflict_data import Question, Scene, runtime_view, scene_key, text


def normalize_answer(value):
    value = value.lower()
    value = ''.join(char for char in value if char not in string.punctuation)
    value = re.sub(r'\b(a|an|the)\b', ' ', value)
    return ' '.join(value.split())


def substring_exact_match(prediction, answers):
    if not isinstance(prediction, str) or not isinstance(answers, (list, tuple)) or not answers:
        raise ValueError('Invalid prediction or answer alternatives')
    if any(not isinstance(a, str) or not normalize_answer(a) for a in answers):
        raise ValueError('Empty normalized answer')
    return any(normalize_answer(a) in normalize_answer(prediction) for a in answers)


def parse_rows(rows):
    scenes, seen = [], set()
    for row in rows:
        context = text(row.get('context'), 'context')
        meta = row.get('metadata')
        source = meta.get('source') if isinstance(meta, dict) else None
        match = re.fullmatch(r'factconsolidation_(sh|mh)_(6k|32k|64k|262k)', source or '')
        if not match or source in seen:
            raise ValueError('Unknown/duplicate Conflict_Resolution source')
        seen.add(source)
        qs, gold = row.get('questions'), row.get('answers')
        if not isinstance(qs, list) or not qs or not isinstance(gold, list) or len(qs) != len(gold):
            raise ValueError('Question/answer lengths differ')
        key = scene_key('memoryagentbench-cr', source)
        questions = []
        for i, (q, answers) in enumerate(zip(qs, gold)):
            if not isinstance(answers, list) or not answers or any(not isinstance(a, str) or not normalize_answer(a) for a in answers):
                raise ValueError('Invalid multi-candidate answer')
            questions.append(Question(f'{key}-{i:03d}', text(q, 'question'), answers=tuple(answers)))
        scenes.append(Scene(key, context, tuple(questions),
                            dict(source=source, hop=match[1].upper(), length=match[2])))
    if not scenes:
        raise ValueError('Empty CR data')
    return scenes


def load_data(folder):
    import pyarrow.parquet as pq
    return parse_rows(pq.read_table(Path(folder) / 'Conflict_Resolution-00000-of-00001.parquet').to_pylist())


def reader_prompt(folder):
    """Read only the pinned literal rag_agent template; never execute upstream imports."""
    tree = ast.parse((Path(folder) / 'upstream-utils--templates.py').read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == 'factconsolidation':
                    query = next(vv for kk, vv in zip(v.keys, v.values) if kk.value == 'query')
                    template = next(vv.value for kk, vv in zip(query.keys, query.values) if kk.value == 'rag_agent')
                    return template.replace('{question}', 'the question in the supplied JSON') + '\nReturn JSON {"answer":"..."}.'
    raise ValueError('Pinned FactConsolidation RAG template missing')
