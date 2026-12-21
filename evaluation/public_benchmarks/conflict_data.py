"""Separate evaluator-only labels from strict context/question runtime views."""

from dataclasses import dataclass, field

from .common import digest


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    dimension: str = ''
    answers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Scene:
    key: str
    context: str
    questions: tuple[Question, ...]
    groups: dict
    gold: dict = field(default_factory=dict)


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Missing/invalid ' + name)
    return value


def scene_key(namespace, original):
    return 'c-' + digest([namespace, original])[:24]


def runtime_view(scene, question):
    # No raw dictionaries, IDs, types, provenance labels or Gold can cross this boundary.
    return {'context': text(scene.context, 'context'), 'question': text(question.text, 'question')}
