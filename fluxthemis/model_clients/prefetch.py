"""Bounded prediction prefetch with one owner for client state and sockets."""

from __future__ import annotations

import copy
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Mapping

from fluxthemis.structures import ActionChunk, PolicyStop, TaskSpec

from .base import BasePolicyClient


def _snapshot_observation(observation: Any) -> Any:
    # Resolve lazy mappings on the controller without copying their owners.
    if isinstance(observation, Mapping):
        observation = dict(observation)
    return copy.deepcopy(observation)


class PrefetchPolicyClient(BasePolicyClient):
    """One controller, one owner thread, at most one pending prediction.

    Create before setup to keep sockets and all client calls on their owner
    thread. Observation snapshots stay ordered before the next request/reset.
    """

    supports_async_prefetch = True

    def __init__(self, client: BasePolicyClient) -> None:
        if not client.supports_async_prefetch:
            raise ValueError(f'{type(client).__name__} does not support '
                             'asynchronous action prefetch')
        self._client = client
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='fluxthemis-policy')
        self._prediction: Future | None = None
        self._observations: deque[Future] = deque()
        self._closed = False

    @property
    def prediction_pending(self) -> bool:
        return self._prediction is not None

    @property
    def prediction_done(self) -> bool:
        return self._prediction is not None and self._prediction.done()

    def _submit(self, method, *args) -> Future:
        if self._closed:
            raise RuntimeError('Prefetch policy client is closed')
        return self._executor.submit(method, *args)

    def setup(self) -> None:
        self._submit(self._client.setup).result()

    def reset(self, task: TaskSpec, episode_index: int,
              policy_seed: int) -> None:
        if self.prediction_pending:
            raise RuntimeError('Discard the pending prediction before reset')
        self.flush_observations()
        self._submit(self._client.reset, task, episode_index,
                     policy_seed).result()

    def set_episode_id(self, episode_id: str) -> None:
        self._submit(self._client.set_episode_id, episode_id).result()

    def observe(self, observation: Any, *, terminal: bool = False) -> None:
        # A terminal step no longer needs the pending prediction's outcome.
        if not terminal:
            self.check_errors()
        try:
            snapshot = _snapshot_observation(observation)
        except Exception as error:
            if not terminal or self._closed:
                raise
            # Preserve a finished episode and report unused snapshot errors
            # through the same ordered cleanup path as observe failures.
            future = Future()
            future.set_exception(error)
        else:
            future = self._submit(self._client.observe, snapshot)
        self._observations.append(future)

    def check_errors(self) -> None:
        while self._observations and self._observations[0].done():
            observation = self._observations[0]
            try:
                observation.result()
            except Exception:
                self._observations.popleft()
                raise
            self._observations.popleft()
        if self.prediction_done:
            self._prediction.result()

    def flush_observations(self) -> None:
        error = None
        while self._observations:
            observation = self._observations[0]
            try:
                observation.result()
            except Exception as exc:
                if error is None:
                    error = exc
            self._observations.popleft()
        if error is not None:
            raise error

    def submit_prediction(self, observation: Any,
                          context: Mapping[str, Any]) -> None:
        self.check_errors()
        if self.prediction_pending:
            raise RuntimeError('Only one prediction may be prefetched')
        self._prediction = self._submit(self._client.predict_action,
                                        _snapshot_observation(observation),
                                        copy.deepcopy(context))

    def peek_prediction(self) -> ActionChunk | PolicyStop | None:
        self.check_errors()
        return self._prediction.result() if self.prediction_done else None

    def take_prediction(self) -> ActionChunk | PolicyStop:
        if not self.prediction_pending:
            raise RuntimeError('No prefetched prediction is available')
        prediction = self._prediction
        try:
            chunk = prediction.result()
        except Exception:
            self._prediction = None
            raise
        self._prediction = None
        # An ordered observe task may have failed while we were waiting.
        self.check_errors()
        return chunk

    def predict_action(self, observation: Any,
                       context: Mapping[str, Any]) -> ActionChunk | PolicyStop:
        self.submit_prediction(observation, context)
        return self.take_prediction()

    def close(self) -> None:
        if self._closed:
            return
        try:
            # Close queues after inference/observe and executes on the same
            # owner thread as setup. Never close an in-use socket elsewhere.
            self._submit(self._client.close).result()
        finally:
            self._closed = True
            # An interrupted wait must not cancel the queued client.close.
            self._executor.shutdown(wait=True)
            self._prediction = None
            self._observations.clear()
