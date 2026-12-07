"""Align prefetched absolute action targets to actual executed steps."""

from __future__ import annotations

from numbers import Integral
from typing import Sequence

import numpy as np


def validate_prefetch_options(execute_horizon, prefetch_actions, blend_steps,
                              discrete_indices):
    for name, value in (('async_prefetch_actions', prefetch_actions),
                        ('async_blend_steps', blend_steps)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f'{name} must be an integer')
        if value < 0:
            raise ValueError(f'{name} must be nonnegative')
    if prefetch_actions:
        if execute_horizon is None or prefetch_actions >= execute_horizon:
            raise ValueError('Action prefetch requires an explicit execution '
                             'horizon greater than async_prefetch_actions')
        if blend_steps > execute_horizon:
            raise ValueError('async_blend_steps exceeds execute_horizon')
    elif blend_steps:
        raise ValueError('Chunk blending requires asynchronous prefetch')
    if not isinstance(discrete_indices, (tuple, list)):
        raise TypeError('async_discrete_indices must be a sequence')
    if any(
            isinstance(index, bool) or not isinstance(index, Integral)
            or index < 0 for index in discrete_indices):
        raise ValueError('Discrete action indices must be nonnegative '
                         'integers')
    indices = tuple(map(int, discrete_indices))
    if len(set(indices)) != len(indices):
        raise ValueError('Discrete action indices must be unique')
    if indices and not prefetch_actions:
        raise ValueError(
            'Discrete action indices require asynchronous prefetch')
    return int(prefetch_actions), int(blend_steps), indices


def align_action_chunk(
        actions: np.ndarray,
        skipped_actions: int,
        previous_tail: np.ndarray | None = None,
        blend_steps: int = 0,
        discrete_indices: Sequence[int] = (),
) -> np.ndarray:
    """Drop expired targets; optionally crossfade the overlapping future.

    skipped_actions counts executed commands since the observation was
    frozen, rather than estimating steps from nominal Hz and latency. Both
    tails must refer to the same next execution step. Discrete dimensions
    always retain the new prediction; no execution steps are added.
    """
    if not 0 <= skipped_actions < len(actions):
        raise ValueError('Prefetched prediction has no unexpired actions')
    result = actions[skipped_actions:].copy()
    continuous = np.ones(result.shape[1], dtype=bool)
    for index in discrete_indices:
        if not 0 <= index < result.shape[1]:
            raise ValueError('Discrete action index is outside the action')
        continuous[index] = False
    if blend_steps and previous_tail is not None:
        if previous_tail.shape[1] != result.shape[1]:
            raise ValueError('Action dimension changed between chunks')
        count = min(blend_steps, len(previous_tail), len(result))
        if count:
            weights = (np.arange(1, count + 1, dtype=np.float32) / count)[:,
                                                                          None]
            result[:count, continuous] = (
                (1 - weights) * previous_tail[:count, continuous] +
                weights * result[:count, continuous])
    if not np.isfinite(result).all():
        raise ValueError('Aligned action targets must remain finite')
    return result
