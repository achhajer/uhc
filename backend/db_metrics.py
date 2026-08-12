"""Low-overhead Supabase query instrumentation for request latency traces.

The application uses synchronous supabase-py clients.  Wrapping the query
builder at the client boundary lets us measure every ``execute()`` call,
including calls made by healthcare tools and RAG, without logging query
payloads that could contain member or verification data.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
import time
from typing import Any


@dataclass
class DbMetrics:
    """Mutable metrics for one request/turn."""

    query_count: int = 0
    total_ms: float = 0.0
    queries: list[dict[str, Any]] = field(default_factory=list)

    def record(self, resource: str, operation: str, duration_ms: float) -> None:
        raw_duration = float(duration_ms)
        duration = round(raw_duration, 2)
        self.query_count += 1
        self.total_ms += raw_duration
        self.queries.append(
            {
                "resource": resource,
                "operation": operation,
                "duration_ms": duration,
            }
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "db_query_count": int(self.query_count),
            "db_total_ms": round(float(self.total_ms), 2),
            "db_queries": [dict(query) for query in self.queries],
        }


_current_metrics: ContextVar[DbMetrics | None] = ContextVar(
    "current_db_metrics",
    default=None,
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
        metrics.record(resource, operation, duration_ms)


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
                    record_db_query(
                        self._resource,
                        self._operation,
                        (time.perf_counter() - started) * 1000.0,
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
