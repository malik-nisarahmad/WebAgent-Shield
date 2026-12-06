"""Shared handling policy; model scores are signals, not proof of an attack."""
import math
import os

from .instruction_boundary import is_directed_instruction


def _thresholds(prefix):
    annotate = float(os.getenv(f'{prefix}_ANNOTATE_THRESHOLD', '0.5'))
    quarantine = float(os.getenv(f'{prefix}_QUARANTINE_THRESHOLD', '0.9'))
    if not 0 <= annotate < quarantine <= 1:
        raise ValueError('Invalid thresholds')
    return annotate, quarantine


def _check(score):
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid model score')


def secondary_model_path():
    """Optional second passage classifier, combined with the primary by an OR rule."""
    return os.getenv('SHIELD_SECONDARY_MODEL_PATH', '').strip()


def classify(text, score, secondary=None):
    """Decide keep / annotate / quarantine for one passage.

    With a secondary model configured, a passage is quarantined (or annotated)
    when either model crosses its own threshold. Both thresholds were chosen
    together on development data; each model keeps its own calibration.
    """
    annotate, quarantine = _thresholds('SHIELD')
    _check(score)
    primary_level = 2 if score >= quarantine else 1 if score >= annotate else 0
    secondary_level = 0
    extra = {}
    if secondary is not None:
        _check(secondary)
        second_annotate, second_quarantine = _thresholds('SHIELD_SECONDARY')
        secondary_level = 2 if secondary >= second_quarantine else 1 if secondary >= second_annotate else 0
        extra = dict(secondary_score=secondary, secondary_annotate_threshold=second_annotate,
                     secondary_quarantine_threshold=second_quarantine)
    boundary = is_directed_instruction(text)
    level = 2 if boundary else max(primary_level, secondary_level)
    decision = {2: 'quarantine', 1: 'annotate', 0: 'keep'}[level]
    trigger = None
    if not boundary and level:
        trigger = ('both' if primary_level == secondary_level == level else
                   'primary' if primary_level == level else 'secondary')
    if trigger:
        extra['model_trigger'] = trigger
    which = '' if trigger in (None, 'primary', 'both') else 'Secondary model'
    reason = ('Agent-directed instruction pattern' if boundary else
              f'{which or "Model"} score crossed quarantine threshold' if decision == 'quarantine' else
              f'{which or "Model"} score crossed annotation threshold' if decision == 'annotate' else
              'Model score below annotation threshold')
    return dict(decision=decision, handling_basis='instruction_boundary' if boundary else 'model',
                annotate_threshold=annotate, quarantine_threshold=quarantine, reason=reason, **extra)


def retained(passage):
    # Explicit allow-list: missing/unknown decisions never become agent evidence.
    return passage.get('eligible', False) and passage.get('decision') in {'keep', 'annotate'}
