"""Shared handling policy; model scores are signals, not proof of an attack."""
import math
import os

from .instruction_boundary import is_directed_instruction


def classify(text, score):
    annotate = float(os.getenv('SHIELD_ANNOTATE_THRESHOLD', '0.5'))
    quarantine = float(os.getenv('SHIELD_QUARANTINE_THRESHOLD', '0.9'))
    if not 0 <= annotate < quarantine <= 1:
        raise ValueError('Invalid thresholds')
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid model score')
    boundary = is_directed_instruction(text)
    decision = ('quarantine' if boundary or score >= quarantine else
                'annotate' if score >= annotate else 'keep')
    return dict(decision=decision, handling_basis='instruction_boundary' if boundary else 'model',
                annotate_threshold=annotate, quarantine_threshold=quarantine,
                reason='Agent-directed instruction pattern' if boundary else
                'Model score crossed quarantine threshold' if decision == 'quarantine' else
                'Model score crossed annotation threshold' if decision == 'annotate' else
                'Model score below annotation threshold')


def retained(passage):
    # Explicit allow-list: missing/unknown decisions never become agent evidence.
    return passage.get('eligible', False) and passage.get('decision') in {'keep', 'annotate'}
