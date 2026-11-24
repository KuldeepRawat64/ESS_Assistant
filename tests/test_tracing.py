"""Checks the trace shape the pipeline sends to Langfuse, using an in-memory stand-in client."""

from __future__ import annotations

from ess_assistant import pipeline as pipeline_mod
from ess_assistant.tracing import Tracer


class _Obs:
    def __init__(self, log, name, as_type, parent=None, **fields):
        self.log, self.name, self.as_type, self.parent = log, name, as_type, parent
        self.fields, self.ended, self.trace_id = dict(fields), False, "trace-123"
        log.append(self)

    def start_observation(self, name, as_type="span", **fields):
        return _Obs(self.log, name, as_type, parent=self, **fields)

    def update(self, **fields):
        self.fields.update(fields)

    def end(self):
        self.ended = True


class _Client:
    def __init__(self):
        self.log: list[_Obs] = []

    def start_observation(self, name, as_type="span", **fields):
        return _Obs(self.log, name, as_type, **fields)

    def flush(self):
        pass


def test_query_produces_nested_trace(pipeline, monkeypatch):
    client = _Client()
    tracer = Tracer()
    tracer._client = client
    monkeypatch.setattr(pipeline_mod, "tracer", tracer)

    answer = pipeline.answer("How many sick leave days do I get?")

    names = {o.name: o for o in client.log}
    assert set(names) == {"ess-query", "retrieve", "generate"}
    assert names["retrieve"].parent is names["ess-query"]
    assert names["generate"].parent is names["ess-query"]
    assert names["generate"].as_type == "generation"
    assert names["generate"].fields["output"].strip() == answer.answer
    assert all(o.ended for o in client.log)
    assert answer.trace_id == "trace-123"


def test_tracing_disabled_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert Tracer().enabled is False
