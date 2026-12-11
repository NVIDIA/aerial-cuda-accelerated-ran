# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bounded post-commit pipeline independent of numerical execution owners."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from queue import Queue
from threading import Thread
from time import perf_counter
from typing import Callable, Mapping, Protocol

from .completion import CompletionToken, ResultStorageDescriptor
from .telemetry import RuntimeTelemetry
from .test_configuration import ObservationKind, ObservationSpec


@dataclass(frozen=True, slots=True)
class AcceptedObservation:
    sequence: int
    identity: object | None
    result: object | None
    host_snapshot: object | None
    storage: ResultStorageDescriptor
    completion: CompletionToken


class ObservationConsumer(Protocol):
    name: str
    kind: ObservationKind

    def consume(self, observation: AcceptedObservation) -> object: ...


@dataclass(frozen=True, slots=True)
class CallableObservationConsumer:
    name: str
    kind: ObservationKind
    callback: Callable[[AcceptedObservation], object]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("observation consumer name must not be empty")

    def consume(self, observation: AcceptedObservation) -> object:
        return self.callback(observation)


@dataclass(frozen=True, slots=True)
class ObserverFailure:
    consumer: str
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class ObservationReceipt:
    sequence: int
    values: tuple[tuple[str, object], ...]
    failures: tuple[ObserverFailure, ...]
    queue_seconds: float
    observer_seconds: float

    @property
    def succeeded(self) -> bool:
        return not self.failures


@dataclass(slots=True)
class _PipelineItem:
    observation: AcceptedObservation
    selected: tuple[ObservationConsumer, ...]
    receipt: Future[ObservationReceipt]
    submitted_at: float


_STOP = object()


class AcceptedResultPipeline:
    """Backpressured queue with persistent role-specific observer pools."""

    def __init__(
        self,
        spec: ObservationSpec,
        consumers: tuple[ObservationConsumer, ...],
        *,
        telemetry: RuntimeTelemetry | None = None,
        role_workers: Mapping[ObservationKind, int] | None = None,
    ) -> None:
        if not isinstance(spec, ObservationSpec):
            raise TypeError("accepted-result pipeline requires ObservationSpec")
        names = tuple(value.name for value in consumers)
        if len(names) != len(set(names)):
            raise ValueError("observation consumer names must be unique")
        available = set(spec.kinds)
        selected = tuple(value for value in consumers if value.kind in available)
        workers = {
            ObservationKind.TEST_VECTOR: 2,
            ObservationKind.COMPLIANCE: 1,
            ObservationKind.PERFORMANCE: 1,
            ObservationKind.LOG: 1,
        }
        if role_workers is not None:
            workers.update({key: int(value) for key, value in role_workers.items()})
        if any(value < 1 for value in workers.values()):
            raise ValueError("observation role worker counts must be positive")
        self.spec = spec
        self.consumers = selected
        self.telemetry = telemetry or RuntimeTelemetry()
        self._queue: Queue[_PipelineItem | object] = Queue(spec.queue_capacity)
        self._pools = {
            kind: ThreadPoolExecutor(
                max_workers=workers[kind],
                thread_name_prefix=f"aerial_lls-{kind.value}",
            )
            for kind in set(spec.kinds)
        }
        dispatch_workers = max(
            1,
            min(
                spec.queue_capacity,
                sum(workers[kind] for kind in set(spec.kinds)),
            ),
        )
        self._next_sequence = 0
        self._closed = False
        self._dispatchers = tuple(
            Thread(
                target=self._dispatch,
                name=f"aerial_lls-observation-dispatch-{index}",
                daemon=True,
            )
            for index in range(dispatch_workers)
        )
        for dispatcher in self._dispatchers:
            dispatcher.start()

    def submit(
        self,
        result: object,
        *,
        completion: CompletionToken,
        storage: ResultStorageDescriptor,
        host_snapshot_factory: Callable[[object], object] | None = None,
        identity: object | None = None,
        consumers: tuple[ObservationConsumer, ...] | None = None,
    ) -> Future[ObservationReceipt]:
        """Stabilize selected data, then enqueue independent Block-3 work."""

        if self._closed:
            raise RuntimeError("accepted-result pipeline is closed")
        selected = self._selected_consumers(consumers)
        if self.spec.host_materialize:
            if host_snapshot_factory is None:
                raise ValueError(
                    "host-materialized observation requires a snapshot factory"
                )
            completion.wait()
            started = perf_counter()
            snapshot = host_snapshot_factory(result)
            self.telemetry.add_time(
                "observation_materialization_seconds", perf_counter() - started
            )
            observation = AcceptedObservation(
                sequence=self._next_sequence,
                identity=identity,
                result=None,
                host_snapshot=snapshot,
                storage=ResultStorageDescriptor(
                    kind="host_snapshot",
                    owner="accepted-result-pipeline",
                    valid_until="observer_acknowledgement",
                    device="cpu",
                ),
                completion=completion,
            )
        else:
            if storage.kind in {
                "workspace_view",
                "double_buffered_workspace_view",
            }:
                raise ValueError(
                    "borrowed workspace results cannot cross Block 2 asynchronously"
                )
            observation = AcceptedObservation(
                sequence=self._next_sequence,
                identity=identity,
                result=result,
                host_snapshot=None,
                storage=storage,
                completion=completion,
            )
        return self._enqueue(observation, selected)

    def submit_host_snapshot(
        self,
        host_snapshot: object,
        *,
        identity: object | None = None,
        consumers: tuple[ObservationConsumer, ...] | None = None,
    ) -> Future[ObservationReceipt]:
        """Queue an immutable host result from a worker/campaign boundary."""

        if self._closed:
            raise RuntimeError("accepted-result pipeline is closed")
        selected = self._selected_consumers(consumers)
        completion = CompletionToken.completed_for_device("cpu", self.telemetry)
        observation = AcceptedObservation(
            sequence=self._next_sequence,
            identity=identity,
            result=None,
            host_snapshot=host_snapshot,
            storage=ResultStorageDescriptor(
                kind="host_snapshot",
                owner="accepted-result-pipeline",
                valid_until="observer_acknowledgement",
                device="cpu",
            ),
            completion=completion,
        )
        return self._enqueue(observation, selected)

    def _enqueue(
        self,
        observation: AcceptedObservation,
        selected: tuple[ObservationConsumer, ...],
    ) -> Future[ObservationReceipt]:
        self._next_sequence += 1
        receipt: Future[ObservationReceipt] = Future()
        item = _PipelineItem(
            observation=observation,
            selected=selected,
            receipt=receipt,
            submitted_at=perf_counter(),
        )
        started = perf_counter()
        self._queue.put(item)
        blocked = perf_counter() - started
        self.telemetry.add_time("observation_enqueue_seconds", blocked)
        if blocked > 0:
            self.telemetry.increment("observation_backpressure_check_count")
        self.telemetry.increment("observation_submit_count")
        return receipt

    def _selected_consumers(
        self, consumers: tuple[ObservationConsumer, ...] | None
    ) -> tuple[ObservationConsumer, ...]:
        selected = self.consumers if consumers is None else tuple(consumers)
        names = tuple(value.name for value in selected)
        if len(names) != len(set(names)):
            raise ValueError("observation consumer names must be unique")
        unavailable = tuple(
            value.name for value in selected if value.kind not in self.spec.kinds
        )
        if unavailable:
            raise ValueError(
                "observation consumer kind is not selected: " + unavailable[0]
            )
        return selected

    def _dispatch(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                assert isinstance(item, _PipelineItem)
                # Mark the receipt running before work starts. A receipt that
                # was cancelled while queued is discarded without changing
                # the persistent dispatcher thread's lifecycle.
                if not item.receipt.set_running_or_notify_cancel():
                    self.telemetry.increment("observation_cancelled_count")
                    continue
                try:
                    receipt = self._dispatch_item(item)
                except BaseException as error:
                    # Contain even an unforeseen adapter/pool failure. One bad
                    # observation must never strand later receipts.
                    queue_seconds = perf_counter() - item.submitted_at
                    receipt = ObservationReceipt(
                        sequence=item.observation.sequence,
                        values=(),
                        failures=(self._failure("dispatcher", error),),
                        queue_seconds=queue_seconds,
                        observer_seconds=0.0,
                    )
                    self.telemetry.increment("observation_failure_count")
                    self.telemetry.increment("observation_dispatch_failure_count")
                item.receipt.set_result(receipt)
            finally:
                self._queue.task_done()

    def _dispatch_item(self, item: _PipelineItem) -> ObservationReceipt:
        queue_seconds = perf_counter() - item.submitted_at
        started = perf_counter()
        # A host observer cannot inspect device-backed state until its producer
        # stream completes. Host snapshots have already crossed this boundary,
        # so this is a no-op for that mode.
        values: list[tuple[str, object]] = []
        failures: list[ObserverFailure] = []
        try:
            item.observation.completion.wait()
        except BaseException as error:
            failures.append(self._failure("completion", error))
        futures: list[tuple[ObservationConsumer, Future[object]]] = []
        if not failures:
            for consumer in item.selected:
                try:
                    future = self._pools[consumer.kind].submit(
                        self._consume_timed, consumer, item.observation
                    )
                except BaseException as error:
                    failures.append(self._failure(consumer.name, error))
                else:
                    futures.append((consumer, future))
        for consumer, future in futures:
            try:
                values.append((consumer.name, future.result()))
            except BaseException as error:
                failures.append(self._failure(consumer.name, error))
        elapsed = perf_counter() - started
        self.telemetry.add_time("observation_queue_seconds", queue_seconds)
        self.telemetry.add_time("observation_consumer_seconds", elapsed)
        self.telemetry.increment("observation_acknowledgement_count")
        if failures:
            self.telemetry.increment("observation_failure_count", len(failures))
        return ObservationReceipt(
            sequence=item.observation.sequence,
            values=tuple(values),
            failures=tuple(failures),
            queue_seconds=queue_seconds,
            observer_seconds=elapsed,
        )

    @staticmethod
    def _failure(consumer: str, error: BaseException) -> ObserverFailure:
        return ObserverFailure(consumer, type(error).__name__, str(error))

    def _consume_timed(
        self,
        consumer: ObservationConsumer,
        observation: AcceptedObservation,
    ) -> object:
        started = perf_counter()
        try:
            return consumer.consume(observation)
        finally:
            self.telemetry.add_time(
                f"observation_{consumer.kind.value}_seconds",
                perf_counter() - started,
            )

    def flush(self) -> None:
        self._queue.join()

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        for _dispatcher in self._dispatchers:
            self._queue.put(_STOP)
        for dispatcher in self._dispatchers:
            dispatcher.join()
        for pool in self._pools.values():
            pool.shutdown(wait=True)
        self._closed = True

    def __enter__(self) -> AcceptedResultPipeline:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = [
    "AcceptedObservation",
    "AcceptedResultPipeline",
    "CallableObservationConsumer",
    "ObservationConsumer",
    "ObservationReceipt",
    "ObserverFailure",
]
