"""Optional Langfuse tracing.

Tracing is on only when ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are set and
``ESS_TRACING`` is not false. Otherwise every object here is a no-op, so the service runs without
a Langfuse account.

Observations are created explicitly (parent -> child) rather than through context-local decorators,
because streamed responses are consumed by the web server across threads, where implicit context
propagation is unreliable.
"""

from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger(__name__)


def _enabled() -> bool:
    if os.getenv("ESS_TRACING", "true").lower() in {"0", "false", "no"}:
        return False
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


class Observation:
    """A no-op observation. ``LangfuseObservation`` overrides it when tracing is enabled."""

    trace_id: str | None = None

    def child(self, name: str, as_type: str = "span", **fields: Any) -> Observation:
        return self

    def update(self, **fields: Any) -> None:
        return None

    def end(self, **fields: Any) -> None:
        return None


class LangfuseObservation(Observation):
    def __init__(self, obs: Any) -> None:
        self._obs = obs
        self.trace_id = getattr(obs, "trace_id", None)

    def child(self, name: str, as_type: str = "span", **fields: Any) -> Observation:
        try:
            return LangfuseObservation(self._obs.start_observation(name=name, as_type=as_type, **fields))
        except Exception as exc:  # tracing must never break a request
            log.debug("Langfuse child observation failed: %s", exc)
            return Observation()

    def update(self, **fields: Any) -> None:
        try:
            self._obs.update(**fields)
        except Exception as exc:
            log.debug("Langfuse update failed: %s", exc)

    def end(self, **fields: Any) -> None:
        if fields:
            self.update(**fields)
        try:
            self._obs.end()
        except Exception as exc:
            log.debug("Langfuse end failed: %s", exc)


class Tracer:
    def __init__(self) -> None:
        self._client = None
        if _enabled():
            try:
                from langfuse import get_client

                self._client = get_client()
                log.info("Langfuse tracing enabled")
            except Exception as exc:
                log.warning("Langfuse unavailable, tracing disabled: %s", exc)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def trace(self, name: str, **fields: Any) -> Observation:
        if self._client is None:
            return Observation()
        try:
            return LangfuseObservation(self._client.start_observation(name=name, as_type="span", **fields))
        except Exception as exc:
            log.debug("Langfuse trace failed: %s", exc)
            return Observation()

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()


tracer = Tracer()
