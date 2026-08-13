"""Low-overhead Supabase query instrumentation for request latency traces.

The application uses synchronous supabase-py clients.  Wrapping the query
builder at the client boundary lets us measure every ``execute()`` call,
including calls made by healthcare tools and RAG, without logging query
payloads that could contain member or verification data.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import time
from typing import Any, Iterator


@dataclass(frozen=True)
class DbQueryContext:
    """Semantic context attached to the next Supabase query execution.

    The flags are deliberately nullable.  A query that has not been classified
    by its caller is different from a query that was proven to be non-critical;
    keeping that distinction prevents the latency report from silently treating
    unknown work as safe background work.
    """

    stage: str = "unclassified"
    blocking_first_audio: bool | None = None
    result_needed_by_next_stage: bool | None = None
    critical_path: bool | None = None


@dataclass
class DbMetrics:
    """Mutable metrics for one request/turn."""

    started_at: float = field(default_factory=time.perf_counter)
    query_count: int = 0
    total_ms: float = 0.0
    queries: list[dict[str, Any]] = field(default_factory=list)
    state_write_skipped: bool | None = None
    state_dirty_fields: list[str] = field(default_factory=list)

    def record_state_write_decision(
        self,
        *,
        skipped: bool,
        dirty_fields: list[str],
    ) -> None:
        self.state_write_skipped = bool(skipped)
        self.state_dirty_fields = list(dirty_fields)

    def record(
        self,
        resource: str,
        operation: str,
        duration_ms: float,
        *,
        started_at: float | None = None,
        ended_at: float | None = None,
        context: DbQueryContext | None = None,
    ) -> None:
        raw_duration = float(duration_ms)
        duration = round(raw_duration, 2)
        end_time = ended_at if ended_at is not None else time.perf_counter()
        start_time = (
            started_at
            if started_at is not None
            else end_time - max(0.0, raw_duration) / 1000.0
        )
        query_context = context or get_db_query_context()
        self.query_count += 1
        self.total_ms += raw_duration
        self.queries.append(
            {
                "resource": resource,
                "operation": operation,
                "duration_ms": duration,
                "start_ms": round(max(0.0, (start_time - self.started_at) * 1000.0), 2),
                "end_ms": round(max(0.0, (end_time - self.started_at) * 1000.0), 2),
                "stage": query_context.stage,
                "blocking_first_audio": query_context.blocking_first_audio,
                "result_needed_by_next_stage": query_context.result_needed_by_next_stage,
                "critical_path": query_context.critical_path,
            }
        )

    def snapshot(self) -> dict[str, Any]:
        classified = [
            query for query in self.queries if query.get("duration_ms") is not None
        ]
        retrieval_queries = [
            query for query in classified if query.get("stage") == "retrieval"
        ]
        retrieval_start = min(
            (float(query.get("start_ms", 0.0)) for query in retrieval_queries),
            default=None,
        )
        retrieval_end = max(
            (float(query.get("end_ms", 0.0)) for query in retrieval_queries),
            default=None,
        )

        def is_required_before_retrieval(query: dict[str, Any]) -> bool:
            if query.get("critical_path") is not True:
                return False
            if retrieval_start is None:
                return True
            return float(query.get("end_ms", 0.0)) <= retrieval_start

        def is_required_after_retrieval(query: dict[str, Any]) -> bool:
            if query.get("critical_path") is not True or retrieval_end is None:
                return False
            return float(query.get("start_ms", 0.0)) >= retrieval_end

        critical_path_ms = sum(
            float(query["duration_ms"])
            for query in classified
            if query.get("critical_path") is True
        )
        required_before_retrieval_ms = sum(
            float(query["duration_ms"])
            for query in classified
            if is_required_before_retrieval(query)
        )
        retrieval_ms = sum(
            float(query["duration_ms"])
            for query in classified
            if query.get("stage") == "retrieval"
        )
        required_after_retrieval_ms = sum(
            float(query["duration_ms"])
            for query in classified
            if is_required_after_retrieval(query)
        )
        noncritical_ms = sum(
            float(query["duration_ms"])
            for query in classified
            if query.get("critical_path") is False
        )
        state_persist_ms = sum(
            float(query["duration_ms"])
            for query in classified
            if query.get("stage") in {
                "state_persist",
                "state_persist_required",
                "state_persist_deferred",
            }
        )

        def stage_total(*stages: str) -> float:
            return sum(
                float(query["duration_ms"])
                for query in classified
                if query.get("stage") in stages
            )

        return {
            "db_query_count": int(self.query_count),
            "db_total_ms": round(float(self.total_ms), 2),
            # Keep the historical db_* names for existing callers while
            # exposing the Supabase-specific names used by latency reports.
            "supabase_call_count": int(self.query_count),
            "supabase_total_ms": round(float(self.total_ms), 2),
            "db_queries": [dict(query) for query in self.queries],
            "required_db_before_retrieval_ms": round(required_before_retrieval_ms, 2),
            "retrieval_rpc_ms": round(retrieval_ms, 2),
            "required_db_after_retrieval_ms": round(required_after_retrieval_ms, 2),
            "noncritical_db_ms": round(noncritical_ms, 2),
            "session_db_ms": round(stage_total("session_resolution"), 2),
            "member_db_ms": round(stage_total("member_resolution"), 2),
            "plan_db_ms": round(stage_total("plan_resolution"), 2),
            "state_read_ms": round(stage_total("state_hydration"), 2),
            "state_persist_ms": round(state_persist_ms, 2),
            "structured_tool_db_ms": round(stage_total("tool"), 2),
            "transcript_db_ms": round(
                stage_total("transcript_hydration", "transcript_persist"), 2
            ),
            "analytics_db_ms": round(stage_total("analytics"), 2),
            "supabase_critical_path_ms": round(critical_path_ms, 2),
            "state_write_skipped": self.state_write_skipped,
            "state_dirty_fields": list(self.state_dirty_fields),
        }


_current_metrics: ContextVar[DbMetrics | None] = ContextVar(
    "current_db_metrics",
    default=None,
)

_current_query_context: ContextVar[DbQueryContext] = ContextVar(
    "current_db_query_context",
    default=DbQueryContext(),
)


def start_db_metrics() -> tuple[Any, DbMetrics]:
    """Start a request-scoped database trace and return its reset token."""
    metrics = DbMetrics()
    return _current_metrics.set(metrics), metrics


def stop_db_metrics(token: Any) -> None:
    """Restore the parent database trace (if a request was nested)."""
    _current_metrics.reset(token)


def get_db_metrics() -> DbMetrics | None:
    return _current_metrics.get()


def get_db_query_context() -> DbQueryContext:
    return _current_query_context.get()


def _effective_query_context() -> DbQueryContext:
    context = get_db_query_context()
    if context.stage != "unclassified":
        return context
    # Be conservative for callers that use record_db_query directly: a query
    # observed inside an active request is assumed to be answer-critical until
    # its caller explicitly classifies it.
    return DbQueryContext(
        stage="tool",
        blocking_first_audio=True,
        result_needed_by_next_stage=True,
        critical_path=True,
    )


@contextmanager
def db_query_context(
    *,
    stage: str,
    blocking_first_audio: bool | None = None,
    result_needed_by_next_stage: bool | None = None,
    critical_path: bool | None = None,
) -> Iterator[None]:
    """Classify Supabase calls made inside a small, explicit code region."""
    token = _current_query_context.set(
        DbQueryContext(
            stage=stage,
            blocking_first_audio=blocking_first_audio,
            result_needed_by_next_stage=result_needed_by_next_stage,
            critical_path=critical_path,
        )
    )
    try:
        yield
    finally:
        _current_query_context.reset(token)


def bind_db_metrics(metrics: DbMetrics) -> Any:
    """Bind an existing metrics object in a worker thread/context."""
    return _current_metrics.set(metrics)


def db_metrics_snapshot() -> dict[str, Any]:
    metrics = get_db_metrics()
    return metrics.snapshot() if metrics is not None else DbMetrics().snapshot()


def record_db_query(resource: str, operation: str, duration_ms: float) -> None:
    """Record a query for callers that use a non-wrapped test client."""
    metrics = get_db_metrics()
    if metrics is not None:
        ended_at = time.perf_counter()
        metrics.record(
            resource,
            operation,
            duration_ms,
            ended_at=ended_at,
            context=_effective_query_context(),
        )


def record_state_write_decision(*, skipped: bool, dirty_fields: list[str]) -> None:
    metrics = get_db_metrics()
    if metrics is not None:
        metrics.record_state_write_decision(
            skipped=skipped,
            dirty_fields=dirty_fields,
        )


class _InstrumentedQuery:
    """Proxy a supabase-py query builder and time its terminal execute call."""

    _MUTATING_OPERATIONS = {"insert", "update", "upsert", "delete"}
    _READ_OPERATION = "select"

    def __init__(
        self,
        delegate: Any,
        resource: str,
        operation: str = "unknown",
    ) -> None:
        self._delegate = delegate
        self._resource = resource
        self._operation = operation

    def _wrapped_result(self, result: Any) -> Any:
        if result is self._delegate:
            return self
        if hasattr(result, "execute"):
            return _InstrumentedQuery(
                result,
                self._resource,
                self._operation,
            )
        return result

    def __getattr__(self, name: str) -> Any:
        if name == "execute":
            execute = getattr(self._delegate, name)

            def timed_execute(*args: Any, **kwargs: Any) -> Any:
                started = time.perf_counter()
                try:
                    return execute(*args, **kwargs)
                finally:
                    ended = time.perf_counter()
                    metrics = get_db_metrics()
                    if metrics is not None:
                        metrics.record(
                            self._resource,
                            self._operation,
                            (ended - started) * 1000.0,
                            started_at=started,
                            ended_at=ended,
                            context=_effective_query_context(),
                        )

            return timed_execute

        attribute = getattr(self._delegate, name)
        if not callable(attribute):
            return attribute

        def call(*args: Any, **kwargs: Any) -> Any:
            # ``insert(...).select(...)`` and ``update(...).select(...)`` are
            # still POST/PATCH requests.  Keep the mutating operation in the
            # trace instead of incorrectly labelling them as reads.
            if name in self._MUTATING_OPERATIONS:
                self._operation = name
            elif name == self._READ_OPERATION and self._operation == "unknown":
                self._operation = name
            result = attribute(*args, **kwargs)
            return self._wrapped_result(result)

        return call


class InstrumentedSupabaseClient:
    """Delegate all client behavior while instrumenting table/RPC queries."""

    def __init__(self, delegate: Any) -> None:
        self._delegate = delegate

    def table(self, table_name: str) -> _InstrumentedQuery:
        return _InstrumentedQuery(
            self._delegate.table(table_name),
            str(table_name),
        )

    def rpc(self, function_name: str, *args: Any, **kwargs: Any) -> _InstrumentedQuery:
        return _InstrumentedQuery(
            self._delegate.rpc(function_name, *args, **kwargs),
            f"rpc:{function_name}",
            "rpc",
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


def instrument_supabase_client(client: Any) -> InstrumentedSupabaseClient:
    if isinstance(client, InstrumentedSupabaseClient):
        return client
    return InstrumentedSupabaseClient(client)
