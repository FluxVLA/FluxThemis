"""Prefetch lifecycle and timeline checks without hardware or a GPU."""

import queue
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, replace

import numpy as np
import pytest

from fluxthemis.engines.runners.assignment import (EpisodeAssignment,
                                                   ExecutionPolicy)
from fluxthemis.engines.runners.chunk_alignment import align_action_chunk
from fluxthemis.engines.runners.episode import (_EpisodeState,
                                                build_episode_jobs,
                                                execute_assignment)
from fluxthemis.engines.runners.evaluation import EvaluationSettings
from fluxthemis.environments.base import (BaseEnvironment,
                                          SingleEnvironmentAdapter)
from fluxthemis.model_clients.fluxvla_policy import FluxVLAPolicyClient
from fluxthemis.model_clients.mock import MockPolicyClient
from fluxthemis.model_clients.prefetch import PrefetchPolicyClient
from fluxthemis.structures import (ActionChunk, EnvironmentReset,
                                   EpisodeInterruption, PolicyStop, StepResult,
                                   TaskSpec)
from fluxthemis.transports.zmq_protocol import (decode_frame, decode_header,
                                                encode_frame, encode_header)


class TimelineEnvironment(SingleEnvironmentAdapter):

    def __init__(self, stop_at=None, interruption=False):
        self.stop_at = stop_at
        self.interruption = interruption
        self.steps = 0
        self.commands = []
        self.finalized = []
        self.model_started = threading.Event()
        self.release_model = threading.Event()
        self.await_overlap = False

    def tasks(self):
        return [TaskSpec('a')]

    def reset(self, task, episode_index, **kwargs):
        self.steps = 0
        return {'step': 0}, {}

    def step(self, action):
        if self.await_overlap and self.steps == 4:
            assert self.model_started.wait(3)
            assert not self.release_model.is_set()
        self.steps += 1
        self.commands.append(action.copy())
        if self.steps == 6:
            self.release_model.set()
        if self.stop_at == self.steps and self.interruption:
            return EpisodeInterruption({'reason': 'test interruption'})
        stopped = self.stop_at == self.steps
        return StepResult({'step': self.steps},
                          success=stopped,
                          terminated=stopped)

    def finalize_episode(self, slot, *, success, termination_reason):
        self.finalized.append((self.steps, success, termination_reason))
        self.release_model.set()
        return {}


class TimelinePolicy(MockPolicyClient):

    def __init__(self, environment, block=False, drain_delay=0.):
        super().__init__(action_dim=1, chunk_size=12)
        self.environment = environment
        self.block = block
        self.drain_delay = drain_delay
        self.requests = []
        self.owner_threads = []
        self.observations = []

    def setup(self):
        self.owner_threads.append(threading.get_ident())

    def reset(self, task, episode_index, policy_seed):
        self.owner_threads.append(threading.get_ident())
        super().reset(task, episode_index, policy_seed)

    def set_episode_id(self, episode_id):
        self.owner_threads.append(threading.get_ident())
        super().set_episode_id(episode_id)

    def predict_action(self, observation, context):
        self.owner_threads.append(threading.get_ident())
        source = observation['step']
        self.requests.append((self.episode_id, source))
        if self.block and source == 4:
            self.environment.model_started.set()
            assert self.environment.release_model.wait(3)
            time.sleep(self.drain_delay)
        return ActionChunk((source + np.arange(1, 13, dtype=np.float32))[:,
                                                                         None])

    def observe(self, observation):
        self.owner_threads.append(threading.get_ident())
        self.observations.append(observation['step'])

    def close(self):
        self.owner_threads.append(threading.get_ident())


class VectorTimelineEnvironment(BaseEnvironment):

    def __init__(self, peers):
        self.peers = peers

    @property
    def num_envs(self):
        return len(self.peers)

    def tasks(self):
        return [TaskSpec('a')]

    def reset_batch(self, requests):
        return [
            EnvironmentReset(*peer.reset(request.task, request.episode_index))
            for peer, request in zip(self.peers, requests)
        ]

    def step_batch(self, actions):
        return [
            None if action is None else peer.step(action)
            for peer, action in zip(self.peers, actions)
        ]

    def finalize_episode(self, slot, **kwargs):
        return self.peers[slot].finalize_episode(0, **kwargs)


def execute(environment, client, index=0, max_steps=14, **kwargs):
    jobs = build_episode_jobs([TaskSpec('a')], index + 1, 7, 'r')
    return execute_assignment(
        environment, [client],
        EpisodeAssignment([jobs[index]]),
        max_steps,
        6,
        True,
        execution_policy=ExecutionPolicy.from_environment(environment),
        **kwargs)[0]


def test_prefetch_overlaps_remaining_actions_and_drops_expired_targets():
    environment = TimelineEnvironment()
    environment.await_overlap = True
    policy = TimelinePolicy(environment, block=True)
    client = PrefetchPolicyClient(policy)
    client.setup()
    try:
        result = execute(environment, client, async_prefetch_actions=2)
        np.testing.assert_array_equal(
            np.asarray(environment.commands)[:, 0], np.arange(1, 15))
        assert policy.requests == [('r:1', 0), ('r:1', 4), ('r:1', 10)]
        assert result.model_calls == 3
        assert [
            m['action_prefetch']['skipped_actions']
            for m in result.prediction_metadata
        ] == [0, 2, 2]
        assert policy.observations == list(range(1, 15))
    finally:
        client.close()
    assert len(set(policy.owner_threads)) == 1
    assert policy.owner_threads[0] != threading.get_ident()


def test_pending_prediction_drains_after_finalization_before_next_reset():
    environment = TimelineEnvironment(stop_at=5)
    policy = TimelinePolicy(environment, block=True, drain_delay=.08)
    client = PrefetchPolicyClient(policy)
    client.setup()
    try:
        started = time.perf_counter()
        first = execute(environment, client, async_prefetch_actions=2)
        wall_time = time.perf_counter() - started
        assert first.success and first.steps == 5
        assert wall_time - first.duration_s >= .06
        assert first.model_calls == 2
        assert first.prediction_metadata[-1]['action_prefetch']['discarded']
        assert environment.finalized == [(5, True, 'success')]
        assert not client.prediction_pending
        second = execute(
            environment, client, index=1, async_prefetch_actions=2)
        assert second.success and second.steps == 5
        assert policy.requests == [('r:1', 0), ('r:1', 4), ('r:2', 0),
                                   ('r:2', 4)]
        np.testing.assert_array_equal(environment.commands[5:],
                                      environment.commands[:5])
    finally:
        client.close()


@pytest.mark.parametrize('failure',
                         ['prediction', 'observation', 'invalid_response'])
def test_cleanup_failure_preserves_published_success_and_next_reset(failure):
    environment = TimelineEnvironment(stop_at=5)
    environment.await_overlap = True
    published = threading.Event()
    snapshots = []

    class LateFailurePolicy(TimelinePolicy):

        def predict_action(self, observation, context):
            if self.episode_id == 'r:1' and observation['step'] == 4:
                self.environment.model_started.set()
                assert published.wait(3), 'Result must precede cleanup'
                if failure == 'prediction':
                    raise TimeoutError('unused prediction failed')
                if failure == 'invalid_response':
                    return None
            return super().predict_action(observation, context)

        def observe(self, observation):
            if (failure == 'observation' and self.episode_id == 'r:1'
                    and observation['step'] == 5):
                raise RuntimeError('unused terminal observation failed')
            super().observe(observation)

    def on_finished(job, result):
        snapshots.append(asdict(result))
        published.set()

    client = PrefetchPolicyClient(LateFailurePolicy(environment))
    client.setup()
    try:
        result = execute(
            environment,
            client,
            async_prefetch_actions=2,
            on_episode_finished=on_finished)
        assert result.success and result.steps == 5
        assert result.model_calls == snapshots[0]['model_calls'] == 2
        assert snapshots[0]['success']
        assert snapshots[0]['prediction_metadata'][-1]['action_prefetch'][
            'pending']
        assert result.info['action_prefetch_cleanup_errors'][0]['type'] == {
            'prediction': 'TimeoutError',
            'observation': 'RuntimeError',
            'invalid_response': 'TypeError',
        }[failure]
        assert result.prediction_metadata[-1]['action_prefetch']['discarded']
        assert not client.prediction_pending
        environment.await_overlap = False
        next_result = execute(
            environment, client, index=1, async_prefetch_actions=2)
        assert next_result.success and next_result.steps == 5
        assert 'action_prefetch_cleanup_errors' not in next_result.info
        assert not client.prediction_pending
    finally:
        published.set()
        client.close()


@pytest.mark.parametrize('terminal', [False, True])
def test_prediction_failure_during_step_respects_terminal_outcome(terminal):
    released = threading.Event()
    completed = []

    class FinishingEnvironment(TimelineEnvironment):

        def step(self, action):
            result = super().step(action)
            if self.steps == 5:
                assert self.model_started.wait(3)
                released.set()
                deadline = time.monotonic() + 3
                while (not client.prediction_done
                       and time.monotonic() < deadline):
                    time.sleep(.001)
                assert client.prediction_done
            return result

    class FailingPolicy(TimelinePolicy):

        def predict_action(self, observation, context):
            if observation['step'] == 4:
                self.environment.model_started.set()
                assert released.wait(3)
                raise TimeoutError('prefetch failed during step')
            return super().predict_action(observation, context)

    environment = FinishingEnvironment(stop_at=5 if terminal else 9)
    client = PrefetchPolicyClient(FailingPolicy(environment))
    client.setup()

    def run():
        return execute(
            environment,
            client,
            async_prefetch_actions=2,
            on_episode_finished=lambda job, result: completed.append(result))

    try:
        if terminal:
            result = run()
            assert result.success and result.steps == 5
            assert result.model_calls == 2 and len(completed) == 1
            assert environment.finalized == [(5, True, 'success')]
            assert result.info['action_prefetch_cleanup_errors'][0][
                'type'] == 'TimeoutError'
        else:
            with pytest.raises(TimeoutError, match='during step'):
                run()
            assert environment.steps == 5 and not completed
            assert not environment.finalized
    finally:
        released.set()
        client.close()


def test_interrupted_slot_discards_pending_prediction():
    environment = TimelineEnvironment(stop_at=5, interruption=True)
    policy = TimelinePolicy(environment, block=True)
    client = PrefetchPolicyClient(policy)
    client.setup()
    try:
        result = execute(environment, client, async_prefetch_actions=2)
        assert result is None
        assert environment.finalized == [(5, False, 'interrupted')]
        assert not client.prediction_pending
    finally:
        client.close()


def test_snapshots_and_one_prediction_limit():

    class SnapshotPolicy(MockPolicyClient):

        def predict_action(self, observation, context):
            started.set()
            assert release.wait(3)
            return ActionChunk(observation['state'].copy()[None, :])

    started, release = threading.Event(), threading.Event()
    client = PrefetchPolicyClient(SnapshotPolicy())
    observation = {'state': np.array([2.], dtype=np.float32)}
    client.setup()
    try:
        client.submit_prediction(observation, {})
        assert started.wait(3)
        observation['state'][0] = 99.
        with pytest.raises(RuntimeError, match='Only one'):
            client.submit_prediction(observation, {})
        with pytest.raises(RuntimeError, match='before reset'):
            client.reset(TaskSpec('a'), 1, 0)
        release.set()
        np.testing.assert_array_equal(client.take_prediction().actions, [[2.]])
    finally:
        release.set()
        client.close()


@pytest.mark.parametrize('stop_at', [7, 9])
def test_observation_failure_during_prediction_wait_prevents_next_command(
        monkeypatch, stop_at):
    observing, released = threading.Event(), threading.Event()
    completed = []

    def on_finished(job, result):
        completed.append(result)

    class WaitingObservationPolicy(TimelinePolicy):

        def observe(self, observation):
            if observation['step'] == 4:
                observing.set()
                assert released.wait(3)
                raise RuntimeError('observation failed during prediction wait')
            super().observe(observation)

    class WaitingEnvironment(TimelineEnvironment):

        def step(self, action):
            transition = super().step(action)
            if self.steps == 6:
                assert observing.wait(3)
                prediction = client._prediction
                result = prediction.result

                def release_during_wait():
                    monkeypatch.setattr(prediction, 'result', result)
                    assert not prediction.done()
                    released.set()
                    return result()

                monkeypatch.setattr(prediction, 'result', release_during_wait)
            return transition

    environment = WaitingEnvironment(stop_at=stop_at)
    client = PrefetchPolicyClient(WaitingObservationPolicy(environment))
    client.setup()
    try:
        with pytest.raises(RuntimeError, match='observation failed'):
            execute(
                environment,
                client,
                async_prefetch_actions=2,
                on_episode_finished=on_finished)
        assert environment.steps == len(environment.commands) == 6
        assert not completed and not environment.finalized
        assert not client.prediction_pending
    finally:
        released.set()
        client.close()


@pytest.mark.parametrize('stop_at', [7, 9])
def test_peer_wait_rechecks_errors_before_batch_commands(monkeypatch, stop_at):
    observing, release_observation, release_prediction = (
        threading.Event() for _ in range(3))
    completed = []

    def on_finished(job, result):
        completed.append(result)

    class FailingObservationPolicy(TimelinePolicy):

        def observe(self, observation):
            if observation['step'] == 6:
                observing.set()
                assert release_observation.wait(3)
                raise RuntimeError('peer observation failed during wait')
            super().observe(observation)

    class WaitingPolicy(TimelinePolicy):

        def predict_action(self, observation, context):
            if observation['step'] == 4:
                assert release_prediction.wait(3)
            return super().predict_action(observation, context)

    class WaitingPeer(TimelineEnvironment):

        def step(self, action):
            transition = super().step(action)
            if self.steps == 6:
                prediction = clients[1]._prediction
                result = prediction.result

                def fail_peer_during_wait():
                    monkeypatch.setattr(prediction, 'result', result)
                    assert observing.wait(3)
                    release_observation.set()
                    with pytest.raises(RuntimeError, match='peer observation'):
                        clients[0]._observations[-1].result()
                    release_prediction.set()
                    return result()

                monkeypatch.setattr(prediction, 'result',
                                    fail_peer_during_wait)
            return transition

    peers = [TimelineEnvironment(stop_at=stop_at), WaitingPeer(stop_at=9)]
    environment = VectorTimelineEnvironment(peers)
    clients = [
        PrefetchPolicyClient(FailingObservationPolicy(peers[0])),
        PrefetchPolicyClient(WaitingPolicy(peers[1]))
    ]
    try:
        for client in clients:
            client.setup()
        jobs = build_episode_jobs(environment.tasks(), 2, 7, 'r')
        with pytest.raises(RuntimeError, match='peer observation'):
            execute_assignment(
                environment,
                clients,
                EpisodeAssignment(jobs),
                14,
                6,
                True,
                async_prefetch_actions=2,
                execution_policy=ExecutionPolicy.from_environment(environment),
                on_episode_finished=on_finished)
        assert all(peer.steps == len(peer.commands) == 6 for peer in peers)
        assert not completed and all(not peer.finalized for peer in peers)
    finally:
        release_observation.set()
        release_prediction.set()
        for client in clients:
            client.close()


@pytest.mark.parametrize('capacity', [2, 3])
def test_peer_finalization_rechecks_policy_stops_before_batch_commands(
        capacity):
    released = [threading.Event() for _ in range(capacity)]
    released[-1].set()

    class StopPolicy(TimelinePolicy):

        def predict_action(self, observation, context):
            if observation['step'] == 4:
                assert released[peers.index(self.environment)].wait(3)
                return PolicyStop(status='cancelled', reason='test stop')
            return super().predict_action(observation, context)

    class FinishingPeer(TimelineEnvironment):

        def finalize_episode(self, slot, **kwargs):
            index = peers.index(self)
            if index:
                released[index - 1].set()
                assert isinstance(clients[index - 1]._prediction.result(),
                                  PolicyStop)
            return super().finalize_episode(slot, **kwargs)

    class ReadyStopClient(PrefetchPolicyClient):

        def peek_prediction(self):
            if peers[-1].steps == 4 and self.prediction_pending:
                self._prediction.result()
            return super().peek_prediction()

    peers = [FinishingPeer() for _ in range(capacity)]
    environment = VectorTimelineEnvironment(peers)
    clients = [PrefetchPolicyClient(StopPolicy(peer)) for peer in peers[:-1]]
    clients.append(ReadyStopClient(StopPolicy(peers[-1])))
    try:
        for client in clients:
            client.setup()
        jobs = build_episode_jobs(environment.tasks(), capacity, 7, 'r')
        results = execute_assignment(
            environment,
            clients,
            EpisodeAssignment(jobs),
            14,
            6,
            True,
            async_prefetch_actions=2,
            execution_policy=ExecutionPolicy.from_environment(environment))
        assert all(peer.steps == len(peer.commands) == 4 for peer in peers)
        assert all(result.steps == 4 for result in results)
        assert all(result.termination_reason == 'policy_cancelled'
                   for result in results)
    finally:
        for event in released:
            event.set()
        for client in clients:
            client.close()


@pytest.mark.parametrize('complete_during_interrupt', [False, True])
def test_interrupted_wait_keeps_request_guard_until_completion(
        monkeypatch, complete_during_interrupt):
    started, released = threading.Event(), threading.Event()

    class BlockedPolicy(MockPolicyClient):

        def predict_action(self, observation, context):
            started.set()
            assert released.wait(3)
            return super().predict_action(observation, context)

    client = PrefetchPolicyClient(BlockedPolicy(action_dim=1))
    client.setup()
    try:
        client.submit_prediction({}, {})
        assert started.wait(3)
        prediction = client._prediction
        original_result = prediction.result

        def interrupt_once():
            monkeypatch.setattr(prediction, 'result', original_result)
            if complete_during_interrupt:
                released.set()
                original_result()
            raise KeyboardInterrupt

        monkeypatch.setattr(prediction, 'result', interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            client.take_prediction()
        assert client.prediction_pending
        assert prediction.done() is complete_during_interrupt
        with pytest.raises(RuntimeError, match='Only one'):
            client.submit_prediction({}, {})
        with pytest.raises(RuntimeError, match='before reset'):
            client.reset(TaskSpec('a'), 1, 0)
        released.set()
        assert client.take_prediction().actions.shape == (4, 1)
        assert not client.prediction_pending
        client.reset(TaskSpec('a'), 1, 0)
    finally:
        released.set()
        client.close()


def test_interrupted_close_still_closes_client_on_owner_thread(monkeypatch):
    started, released, closed = (threading.Event() for _ in range(3))
    owner_threads = []

    class Policy(MockPolicyClient):

        def predict_action(self, observation, context):
            owner_threads.append(threading.get_ident())
            started.set()
            assert released.wait(3)
            return super().predict_action(observation, context)

        def close(self):
            owner_threads.append(threading.get_ident())
            closed.set()

    policy = Policy(action_dim=1)
    client = PrefetchPolicyClient(policy)
    client.setup()
    submit = client._submit
    shutdown = client._executor.shutdown

    def interrupt_close(method, *args):
        future = submit(method, *args)
        if method == policy.close:

            def interrupt():
                raise KeyboardInterrupt

            monkeypatch.setattr(future, 'result', interrupt)
        return future

    def release_on_shutdown(*, wait=True, cancel_futures=False):
        shutdown(wait=False, cancel_futures=cancel_futures)
        released.set()
        shutdown(wait=wait, cancel_futures=cancel_futures)

    try:
        client.submit_prediction({}, {})
        assert started.wait(3)
        monkeypatch.setattr(client, '_submit', interrupt_close)
        monkeypatch.setattr(client._executor, 'shutdown', release_on_shutdown)
        with pytest.raises(KeyboardInterrupt):
            client.close()
        assert closed.is_set()
        assert len(owner_threads) == 2 and len(set(owner_threads)) == 1
        assert owner_threads[0] != threading.get_ident()
        assert not client.prediction_pending
        client.close()
    finally:
        released.set()
        client.close()


@pytest.mark.parametrize(
    ('method', 'complete_during_interrupt'), [('flush_observations', False),
                                              ('flush_observations', True),
                                              ('check_errors', True)])
def test_interrupted_observation_flush_retains_errors_before_reset(
        monkeypatch, method, complete_during_interrupt):
    started, released = threading.Event(), threading.Event()
    resets = []

    class Policy(MockPolicyClient):

        def reset(self, task, episode_index, policy_seed):
            resets.append(episode_index)
            super().reset(task, episode_index, policy_seed)

        def observe(self, observation):
            started.set()
            assert released.wait(3)
            raise RuntimeError('observation failed before reset')

    client = PrefetchPolicyClient(Policy())
    client.setup()
    client.reset(TaskSpec('a'), 0, 7)
    try:
        client.observe({})
        assert started.wait(3)
        future = client._observations[0]
        result = future.result
        if method == 'check_errors':
            released.set()
            with pytest.raises(RuntimeError, match='observation failed'):
                result()

        def interrupt_once():
            monkeypatch.setattr(future, 'result', result)
            if complete_during_interrupt:
                released.set()
                with pytest.raises(RuntimeError, match='observation failed'):
                    result()
            raise KeyboardInterrupt

        monkeypatch.setattr(future, 'result', interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            getattr(client, method)()
        assert list(client._observations) == [future]
        assert future.done() is complete_during_interrupt
        released.set()
        with pytest.raises(RuntimeError, match='observation failed'):
            client.reset(TaskSpec('a'), 1, 7)
        assert resets == [0]
        client.reset(TaskSpec('a'), 2, 7)
        assert resets == [0, 2]
    finally:
        released.set()
        client.close()


@pytest.mark.parametrize('outcome', ['active', 'success', 'failure'])
def test_snapshot_failure_respects_terminal_outcome(outcome):
    published = []
    terminal = outcome != 'active'
    successful = outcome == 'success'

    class UnavailableObservation(Mapping):

        def __iter__(self):
            return iter(('step', ))

        def __len__(self):
            return 1

        def __getitem__(self, key):
            raise RuntimeError('observation snapshot unavailable')

    class Environment(TimelineEnvironment):

        def step(self, action):
            transition = super().step(action)
            if self.steps == 5:
                return replace(
                    transition,
                    observation=UnavailableObservation(),
                    success=successful,
                    terminated=terminal)
            return transition

    environment = Environment(stop_at=5 if terminal else 9)
    environment.await_overlap = True
    client = PrefetchPolicyClient(TimelinePolicy(environment, block=True))
    client.setup()

    def run():
        return execute(
            environment,
            client,
            async_prefetch_actions=2,
            on_episode_finished=lambda job, result: published.append(
                asdict(result)))

    try:
        if terminal:
            result = run()
            assert result.success is successful and result.steps == 5
            assert published[0]['success'] is successful
            assert 'action_prefetch_cleanup_errors' not in published[0]['info']
            assert result.info['action_prefetch_cleanup_errors'][0] == dict(
                type='RuntimeError',
                message='observation snapshot unavailable')
            reason = 'success' if successful else 'terminated'
            assert environment.finalized == [(5, successful, reason)]
            assert not client.prediction_pending
        else:
            with pytest.raises(RuntimeError, match='snapshot unavailable'):
                run()
            assert environment.steps == 5 and not published
            assert not environment.finalized
    finally:
        environment.release_model.set()
        client.close()


def test_interrupted_cleanup_retains_metadata_and_can_retry(monkeypatch):
    environment = TimelineEnvironment(stop_at=5)
    released = threading.Event()

    class BlockedTail(TimelinePolicy):

        def predict_action(self, observation, context):
            if observation['step'] == 4:
                self.environment.model_started.set()
                assert released.wait(3)
            return super().predict_action(observation, context)

    client = PrefetchPolicyClient(BlockedTail(environment))
    client.setup()
    job = build_episode_jobs(environment.tasks(), 1, 7, 'r')[0]
    client.reset(job.task, 0, 7)
    client.set_episode_id(job.episode_id)
    state = _EpisodeState(
        job, client, {'step': 0}, {}, async_prefetch_actions=2)
    try:
        for _ in range(5):
            state.advance(environment.step(state.next_action(6)), 14, True)
        assert environment.model_started.wait(3)
        environment.finalize_episode(
            0, success=True, termination_reason='success')
        state.discard_prefetch(wait=False)
        result = state.finish()
        prediction = client._prediction
        original_result = prediction.result

        def interrupt_once():
            monkeypatch.setattr(prediction, 'result', original_result)
            raise KeyboardInterrupt

        monkeypatch.setattr(prediction, 'result', interrupt_once)
        with pytest.raises(KeyboardInterrupt):
            state.discard_prefetch()
        assert client.prediction_pending
        assert state.prefetch_observation_step == 4
        assert result.prediction_metadata[-1]['action_prefetch']['pending']
        released.set()
        state.discard_prefetch()
        assert not client.prediction_pending
        assert state.prefetch_observation_step is None
        assert result.model_calls == 2
        metadata = result.prediction_metadata[-1]['action_prefetch']
        assert metadata['discarded'] and metadata['skipped_actions'] == 1
        assert 'pending' not in metadata
    finally:
        released.set()
        client.close()


def test_prediction_failure_prevents_consuming_another_queued_target():

    class FailedPolicy(TimelinePolicy):

        def predict_action(self, observation, context):
            if observation['step'] == 4:
                raise RuntimeError('prediction failed')
            return super().predict_action(observation, context)

    environment = TimelineEnvironment()
    client = PrefetchPolicyClient(FailedPolicy(environment))
    client.setup()
    job = build_episode_jobs([TaskSpec('a')], 1, 0, 'r')[0]
    client.reset(job.task, 0, 0)
    client.set_episode_id(job.episode_id)
    state = _EpisodeState(
        job, client, {'step': 0}, {}, async_prefetch_actions=2)
    try:
        for _ in range(4):
            state.advance(environment.step(state.next_action(6)), 14, True)
        deadline = time.monotonic() + 3
        while not client.prediction_done and time.monotonic() < deadline:
            time.sleep(.001)
        with pytest.raises(RuntimeError, match='prediction failed'):
            state.next_action(6)
        assert len(environment.commands) == 4
        assert len(state.actions) == 2
    finally:
        client.close()


def test_known_prefetched_policy_stop_stops_remaining_actions():

    class StopPolicy(TimelinePolicy):

        def predict_action(self, observation, context):
            if observation['step'] == 4:
                return PolicyStop(status='cancelled', reason='test stop')
            return super().predict_action(observation, context)

    environment = TimelineEnvironment()
    client = PrefetchPolicyClient(StopPolicy(environment))
    client.setup()
    job = build_episode_jobs([TaskSpec('a')], 1, 0, 'r')[0]
    client.reset(job.task, 0, 0)
    client.set_episode_id(job.episode_id)
    state = _EpisodeState(
        job, client, {'step': 0}, {}, async_prefetch_actions=2)
    try:
        for _ in range(4):
            state.advance(environment.step(state.next_action(6)), 14, True)
        deadline = time.monotonic() + 3
        while not client.prediction_done and time.monotonic() < deadline:
            time.sleep(.001)
        assert state.next_action(6) is None
        assert state.termination_reason == 'policy_cancelled'
        assert len(environment.commands) == 4
    finally:
        client.close()


def test_blend_preserves_discrete_targets_and_does_not_mutate_inputs():
    actions = np.full((10, 3), 100., dtype=np.float32)
    tail = np.zeros((6, 3), dtype=np.float32)
    saved = actions.copy()
    result = align_action_chunk(actions, 2, tail, 4, (2, ))
    np.testing.assert_array_equal(result[:4, 0], [25, 50, 75, 100])
    np.testing.assert_array_equal(result[:, 2], 100.)
    np.testing.assert_array_equal(actions, saved)
    assert result.shape == (8, 3)


@pytest.mark.parametrize('options', [
    {
        'async_prefetch_actions': True
    },
    {
        'async_prefetch_actions': -1
    },
    {
        'async_prefetch_actions': 6
    },
    {
        'async_blend_steps': 1
    },
    {
        'async_prefetch_actions': 2,
        'async_discrete_indices': [True]
    },
    {
        'async_prefetch_actions': 2,
        'async_discrete_indices': [1, 1]
    },
])
def test_invalid_options_fail_before_execution(options):
    with pytest.raises((TypeError, ValueError)):
        EvaluationSettings(execute_horizon=6, **options)


def test_short_predictions_and_unwrapped_clients_fail_before_actions():
    environment = TimelineEnvironment()
    policy = MockPolicyClient(action_dim=1, chunk_size=6)
    with pytest.raises(TypeError, match='before setup'):
        execute(environment, policy, async_prefetch_actions=2)
    client = PrefetchPolicyClient(policy)
    client.setup()
    try:
        with pytest.raises(ValueError, match='Prediction horizon'):
            execute(environment, client, async_prefetch_actions=2)
        assert not environment.commands
    finally:
        client.close()


@pytest.mark.parametrize('prediction_rows', [24, 28, 50])
def test_blending_requires_tail_for_every_transition(prediction_rows):
    environment = TimelineEnvironment()

    class AlternatingPolicy(MockPolicyClient):

        def predict_action(self, observation, context):
            self.call_count += 1
            return ActionChunk(
                np.full((prediction_rows, 1), (self.call_count - 1) * 100,
                        dtype=np.float32))

    client = PrefetchPolicyClient(AlternatingPolicy(action_dim=1))
    client.setup()
    jobs = build_episode_jobs(environment.tasks(), 1, 7, 'r')

    def run():
        return execute_assignment(
            environment, [client],
            EpisodeAssignment(jobs),
            60,
            20,
            False,
            async_prefetch_actions=4,
            async_blend_steps=4,
            execution_policy=ExecutionPolicy.from_environment(environment))

    try:
        if prediction_rows == 24:
            with pytest.raises(ValueError, match='blending'):
                run()
            assert not environment.commands
        else:
            result = run()[0]
            assert result.steps == 60 and result.model_calls == 3
            commands = np.asarray(environment.commands)[:, 0]
            np.testing.assert_array_equal(commands[20:24], [25, 50, 75, 100])
            np.testing.assert_array_equal(commands[40:44],
                                          [125, 150, 175, 200])
    finally:
        client.close()


def test_stateful_and_history_clients_do_not_opt_in():
    transport = dict(image_keys=['image'], state_keys=['state'])
    ordinary = FluxVLAPolicyClient(transport)
    assert ordinary.supports_async_prefetch
    for client in (FluxVLAPolicyClient(transport, history={}),
                   FluxVLAPolicyClient(transport, send_policy_context=True)):
        with pytest.raises(ValueError, match='does not support'):
            PrefetchPolicyClient(client)


def test_exception_does_not_wait_for_inflight_prediction():

    class InterruptedEnvironment(TimelineEnvironment):

        def step(self, action):
            if self.steps == 4:
                assert self.model_started.wait(3)
                raise RuntimeError('environment interrupted')
            return super().step(action)

    environment = InterruptedEnvironment()
    policy = TimelinePolicy(environment, block=True)
    client = PrefetchPolicyClient(policy)
    client.setup()
    try:
        with pytest.raises(RuntimeError, match='environment interrupted'):
            execute(environment, client, async_prefetch_actions=2)
        assert client.prediction_pending
        assert not environment.release_model.is_set()
        assert len(environment.commands) == 4
    finally:
        environment.release_model.set()
        client.close()


def test_resume_accepts_old_disabled_runs_and_checks_prefetch_settings():
    from fluxthemis.engines.runners.evaluation import _validate_resume_settings
    start = dict(
        base_seed=7,
        episodes_per_task=1,
        max_episode_steps=14,
        execute_horizon=6,
        stop_on_success=True,
        strict_worker_assignment=False,
        task_ids=['a'],
        episodes_per_task_by_task={'a': 1})
    disabled = EvaluationSettings(max_episode_steps=14, execute_horizon=6)
    _validate_resume_settings(disabled, start)
    enabled = EvaluationSettings(
        max_episode_steps=14,
        execute_horizon=6,
        async_prefetch_actions=2,
        async_blend_steps=2,
        async_discrete_indices=[0])
    with pytest.raises(ValueError, match='differ'):
        _validate_resume_settings(enabled, start)
    start.update(
        async_prefetch_actions=2,
        async_blend_steps=2,
        async_discrete_indices=[0])
    _validate_resume_settings(enabled, start)
    with pytest.raises(ValueError, match='differ'):
        _validate_resume_settings(disabled, start)


def test_real_zmq_prefetch_preserves_wire_requests_and_socket_owner():
    import zmq
    ready, stopped = queue.Queue(), threading.Event()
    errors, requests = [], []

    class ImageEnvironment(TimelineEnvironment):

        def observation(self):
            return dict(
                step=self.steps,
                task_description='synthetic task',
                state=np.array([self.steps], dtype=np.float32),
                image=np.full((2, 2, 3), self.steps, dtype=np.uint8))

        def reset(self, *args, **kwargs):
            super().reset(*args, **kwargs)
            return self.observation(), {}

        def step(self, action):
            result = super().step(action)
            result.observation = self.observation()
            return result

    environment = ImageEnvironment()
    environment.await_overlap = True

    def serve():
        try:
            with zmq.Context() as context, context.socket(zmq.REP) as socket:
                ready.put(socket.bind_to_random_port('tcp://127.0.0.1'))
                while not stopped.is_set():
                    if not socket.poll(10):
                        continue
                    header, payload = socket.recv_multipart()
                    header, payload = decode_header(header), decode_frame(
                        payload)
                    if header['type'] == 'status':
                        body = dict(
                            status='ready',
                            deployment_id='mock',
                            server_mode='stateless',
                            workers_ready=1,
                            workers_expected=1)
                        response_type = 'status_response'
                    else:
                        requests.append(header)
                        source = int(payload['state'][0])
                        np.testing.assert_array_equal(payload['image'], source)
                        if source == 4:
                            environment.model_started.set()
                            assert environment.release_model.wait(3)
                        body = {
                            'actions':
                            (source + np.arange(1, 13, dtype=np.float32))[:,
                                                                          None]
                        }
                        response_type = 'predict_response'
                    socket.send_multipart([
                        encode_header(
                            response_type,
                            request_id=header['request_id'],
                            ok=True,
                            inference_time_s=.001),
                        encode_frame(body)
                    ])
        except BaseException as error:
            errors.append(error)

    server = threading.Thread(target=serve)
    server.start()
    policy = FluxVLAPolicyClient(
        dict(
            endpoint=f'tcp://127.0.0.1:{ready.get(timeout=3)}',
            image_keys=['image'],
            state_keys=['state'],
            connect_timeout_s=1,
            request_timeout_s=1))
    owner_threads = []
    request = policy.transport.request

    def record_request(*args, **kwargs):
        owner_threads.append(threading.get_ident())
        return request(*args, **kwargs)

    policy.transport.request = record_request
    client = PrefetchPolicyClient(policy)
    try:
        client.setup()
        result = execute(environment, client, async_prefetch_actions=2)
        assert result.steps == 14 and result.model_calls == 3
        assert [r['sequence'] for r in requests] == [1, 2, 3]
        assert {r['episode_id'] for r in requests} == {'r:1'}
        assert len(set(owner_threads)) == 1
        assert owner_threads[0] != threading.get_ident()
        np.testing.assert_array_equal(
            np.asarray(environment.commands)[:, 0], np.arange(1, 15))
    finally:
        environment.release_model.set()
        client.close()
        stopped.set()
        server.join(timeout=3)
    assert not server.is_alive()
    assert not errors


def test_prefetch_slots_finish_independently_and_stop_issuing_commands():
    environment = VectorTimelineEnvironment(
        [TimelineEnvironment(stop_at=n) for n in (5, 9, 14)])
    clients = [
        PrefetchPolicyClient(TimelinePolicy(peer))
        for peer in environment.peers
    ]
    try:
        for client in clients:
            client.setup()
        jobs = build_episode_jobs(environment.tasks(), 3, 7, 'r')
        results = execute_assignment(
            environment,
            clients,
            EpisodeAssignment(jobs),
            14,
            6,
            True,
            async_prefetch_actions=2,
            execution_policy=ExecutionPolicy.from_environment(environment))
        assert [r.steps for r in results] == [5, 9, 14]
        assert all(r.success for r in results)
        assert all(not c.prediction_pending for c in clients)
        for peer in environment.peers:
            np.testing.assert_array_equal(
                np.asarray(peer.commands)[:, 0],
                np.arange(1, peer.stop_at + 1))
    finally:
        for client in clients:
            client.close()


@pytest.mark.parametrize('interruption', [False, True])
def test_finished_slot_never_drains_before_active_peer_continues(interruption):
    continued = threading.Event()
    timed_out = threading.Event()

    class ActivePeer(TimelineEnvironment):

        def step(self, action):
            result = super().step(action)
            if self.steps == 6:
                continued.set()
            return result

    class WaitingTail(TimelinePolicy):

        def predict_action(self, observation, context):
            if observation['step'] == 4:
                self.environment.model_started.set()
                if not continued.wait(3):
                    timed_out.set()
            return super().predict_action(observation, context)

    finished = TimelineEnvironment(stop_at=5, interruption=interruption)
    finished.await_overlap = True
    environment = VectorTimelineEnvironment([finished, ActivePeer(stop_at=9)])
    clients = [
        PrefetchPolicyClient(WaitingTail(finished)),
        PrefetchPolicyClient(TimelinePolicy(environment.peers[1]))
    ]
    try:
        for client in clients:
            client.setup()
        jobs = build_episode_jobs(environment.tasks(), 2, 7, 'r')
        results = execute_assignment(
            environment,
            clients,
            EpisodeAssignment(jobs),
            14,
            6,
            True,
            async_prefetch_actions=2,
            execution_policy=ExecutionPolicy.from_environment(environment))
        assert continued.is_set() and not timed_out.is_set()
        assert (results[0] is None) == interruption
        if not interruption:
            assert results[0].success and results[0].model_calls == 2
        assert results[1].success and results[1].steps == 9
        assert all(not client.prediction_pending for client in clients)
    finally:
        continued.set()
        for client in clients:
            client.close()
