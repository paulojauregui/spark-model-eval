"""Contract tests for ``scripts/spark_trial_worker.py`` (Pass 2, permanent red).

Scope: invalid-input rejection, exact boundary behaviour for sampling mutation and token
splitting, loopback proxy integration against a real ephemeral ``aiohttp`` upstream, and the
end-to-end ``execute_trial`` plus subprocess ``main()`` CLI JSON envelope. Every async scenario is
driven from a plain synchronous ``test_*`` function through ``asyncio.run``.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, cast

import aiohttp
import pytest
from aiohttp import web

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import spark_trial_worker as worker  # noqa: E402

TRACE_ID: str = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
SPAN_ID: str = "010203040506070a"
TRACEPARENT: str = f"00-{TRACE_ID}-{SPAN_ID}-01"
WORKER_PATH: Path = _HERE / "spark_trial_worker.py"
BRIDGE_KEYS: tuple[str, ...] = (
    "status", "failure_code", "summary", "wall_clock_sec", "input_tokens", "reasoning_tokens",
    "output_code_tokens", "total_output_tokens", "reasoning_overhead_ratio", "turns",
)


def _profile(
    temperature: float = 0.3,
    top_p: float = 0.9,
    top_k: int = 40,
    reasoning_effort: str = "high",
) -> worker.ModelProfile:
    """Build a sampling profile with every field populated.

    Pre-conditions: Arguments are JSON scalars; the defaults are all non-zero so mutation exercises
    each injection branch.
    Post-conditions: Returns an immutable :class:`worker.ModelProfile` carrying those exact values.
    """
    return worker.ModelProfile(
        id="qwen-tp", model_id="qwen3-32b", temperature=temperature, top_p=top_p,
        top_k=top_k, reasoning_effort=reasoning_effort,
    )


def _completion_request(stream: bool, content: str = "hello") -> dict[str, Any]:
    """Build a minimal ``POST /v1/chat/completions`` client payload.

    Pre-conditions: ``stream`` selects streaming versus unary mode; ``content`` is the user text.
    Post-conditions: Returns a fresh dict carrying only ``model``, ``messages`` and ``stream`` so
    every proxy-side injected sampling key stays observable.
    """
    return {"model": "qwen3-32b", "messages": [{"role": "user", "content": content}], "stream": stream}


def _message_completion(
    reasoning_key: str,
    reasoning: str,
    content: str,
    tool_name: str,
    tool_arguments: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, Any]:
    """Build a non-streaming completion body with reasoning, content, a tool call and usage.

    Pre-conditions: ``reasoning_key`` is ``"reasoning"`` or ``"reasoning_content"``; token counts
    are positive; the text arguments are the exact characters the proxy must tally.
    Post-conditions: Returns a single-choice completion body whose message holds the reasoning text
    under ``reasoning_key``, plus ``content``, one ``tool_calls[*].function`` pair, and usage.
    """
    message: dict[str, Any] = {
        "role": "assistant", "content": content, reasoning_key: reasoning,
        "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": tool_name, "arguments": tool_arguments}}],
    }
    return {
        "id": "cmpl-1", "object": "chat.completion", "model": "qwen3-32b",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }


def _delta_chunk(delta: dict[str, Any], usage: dict[str, int] | None = None) -> dict[str, Any]:
    """Build one SSE chat-completion chunk object.

    Pre-conditions: ``delta`` holds the incremental fields; ``usage`` is ``None`` or a full usage
    mapping for the terminal chunk.
    Post-conditions: Returns a chunk object with ``choices[0].delta`` and usage when supplied.
    """
    chunk: dict[str, Any] = {
        "id": "cmpl-s", "object": "chat.completion.chunk", "model": "qwen3-32b",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def _sse(obj: Any) -> str:
    """Encode one SSE data line.

    Pre-conditions: ``obj`` is JSON-serialisable.
    Post-conditions: Returns ``'data: <json>\\n\\n'`` exactly.
    """
    return "data: " + json.dumps(obj) + "\n\n"


def _split_write(unit: str) -> list[str]:
    """Split one complete SSE line into two wire writes.

    Pre-conditions: ``unit`` holds at least two characters.
    Post-conditions: Returns two non-empty strings whose concatenation equals ``unit``, so one SSE
    line reaches the proxy across two ``write()`` calls.
    """
    mid = max(1, len(unit) // 2)
    return [unit[:mid], unit[mid:]]


async def _post(session: aiohttp.ClientSession, url: str, payload: dict[str, Any]) -> tuple[int, str]:
    """POST one completion request and read the whole response body.

    Pre-conditions: ``url`` is a live ``/chat/completions`` endpoint and the caller already owns a
    running event loop; ``payload`` is JSON encodable.
    Post-conditions: Returns ``(status, body_text)`` without asserting on the status code.
    """
    async with session.post(url, json=payload) as response:
        return int(response.status), await response.text()


@dataclass
class _RecordedRequest:
    """One request captured by the mock upstream.

    Pre-conditions: Populated only by the mock handler after the full request body was read.
    Post-conditions: ``headers`` keys are lower-cased; ``payload`` is the parsed JSON body or
    ``None`` when the body was empty.
    """

    headers: dict[str, str]
    payload: dict[str, Any] | None


def _site_port(site: web.TCPSite) -> int:
    """Read the ephemeral port a started ``TCPSite`` bound to.

    Pre-conditions: ``site.start()`` completed successfully.
    Post-conditions: Returns the integer port, raising ``RuntimeError`` when no bound socket is
    discoverable through the supported aiohttp internals.
    """
    server = getattr(site, "_server", None)
    for sock in getattr(server, "sockets", None) or []:
        return int(sock.getsockname()[1])
    for address in getattr(site, "addresses", None) or []:
        return int(address[1])
    raise RuntimeError("mock upstream failed to bind an ephemeral loopback port")


@dataclass
class _MockUpstream:
    """Ephemeral OpenAI-compatible upstream bound to ``127.0.0.1:0``.

    Pre-conditions: ``responses`` holds one entry per expected request, each either a JSON
    completion dict or an ordered list of raw SSE write units.
    Post-conditions: After :meth:`start`, ``base_url`` serves and ``requests`` accumulates every
    received request in arrival order; after :meth:`stop` the port is released.
    """

    responses: list[Any]
    requests: list[_RecordedRequest] = field(default_factory=list)
    base_url: str = ""
    _runner: Any = None

    async def start(self) -> None:
        """Bind the app runner to an ephemeral loopback port.

        Pre-conditions: Called once from inside a running event loop before any request is sent.
        Post-conditions: ``base_url`` is ``http://127.0.0.1:<port>/v1`` and accepting requests.
        """
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.base_url = f"http://127.0.0.1:{_site_port(site)}/v1"

    async def stop(self) -> None:
        """Shut down the runner and release the bound port.

        Pre-conditions: :meth:`start` completed; safe to call twice.
        Post-conditions: The listener is closed and ``_runner`` is cleared.
        """
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        """Record the request and replay its configured response.

        Pre-conditions: ``request`` targets ``POST /v1/chat/completions`` with a JSON body.
        Post-conditions: Appends a :class:`_RecordedRequest`; streams configured write units as
        ``text/event-stream`` or returns the configured JSON completion.
        """
        raw = await request.text()
        self.requests.append(
            _RecordedRequest(
                headers={key.lower(): value for key, value in request.headers.items()},
                payload=json.loads(raw) if raw.strip() else None,
            )
        )
        spec = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        if isinstance(spec, list):
            response = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await response.prepare(request)
            for unit in spec:
                await response.write(unit.encode("utf-8"))
            await response.write_eof()
            return response
        return web.json_response(spec)


@asynccontextmanager
async def _mock_upstream(responses: list[Any]) -> AsyncIterator[_MockUpstream]:
    """Serve a mock upstream for the duration of one test scenario.

    Pre-conditions: ``responses`` is non-empty; the body runs inside ``asyncio.run``.
    Post-conditions: Yields a started :class:`_MockUpstream` and always stops it on exit.
    """
    upstream = _MockUpstream(responses=list(responses))
    await upstream.start()
    try:
        yield upstream
    finally:
        await upstream.stop()


def _assert_split(accounting: worker.ProxyAccounting, total_output_tokens: int) -> tuple[int, int, float]:
    """Assert an accounting split that is consistent and character-proportional.

    Pre-conditions: ``accounting`` is quiescent, ``total_output_tokens`` equals
    ``accounting.total_output_tokens``, and both character counters are positive.
    Post-conditions: Returns ``(reasoning_tokens, output_code_tokens, ratio)`` after asserting the
    two ints sum to the total, each tracks its char share within one token, and the ratio sits
    within 0.02 of the observed reasoning char fraction.
    """
    reasoning, code, ratio = accounting.split_output_tokens()
    assert reasoning + code == total_output_tokens
    chars = accounting.reasoning_chars + accounting.output_code_chars
    assert chars > 0
    expected = round(total_output_tokens * accounting.reasoning_chars / chars)
    assert abs(reasoning - expected) <= 1
    assert abs(ratio - accounting.reasoning_chars / chars) <= 0.02
    return reasoning, code, ratio


def test_parse_trial_request_rejects_malformed_json_and_non_object() -> None:
    for raw in ("{not json", "", json.dumps([{"trial_id": "t"}]), '"just a string"', "null"):
        with pytest.raises(ValueError):
            worker.parse_trial_request(raw)


def test_parse_trial_request_rejects_blank_required_fields() -> None:
    base: dict[str, Any] = {
        "trial_id": "T-1", "trace_id": TRACE_ID, "span_id": SPAN_ID, "seed": 3,
        "worktree_path": "/tmp/wt", "profile": {"id": "p", "model_id": "m"},
        "task": {"id": "S05", "spec_markdown": "# spec"},
    }
    mutations = (
        {"trial_id": ""}, {"trial_id": "   "}, {"worktree_path": ""}, {"worktree_path": " "},
        {"profile": {"id": "p", "model_id": "  "}}, {"profile": {"id": "p"}},
        {"task": {"id": "S05", "spec_markdown": ""}}, {"task": {"id": "S05"}},
    )
    for mutation in mutations:
        raw = dict(base)
        raw.update(mutation)
        with pytest.raises(ValueError):
            worker.parse_trial_request(json.dumps(raw))


def test_parse_trial_request_ignores_unknown_go_fields() -> None:
    raw = json.dumps({
        "trial_id": "T-9", "trace_id": TRACE_ID, "span_id": SPAN_ID, "seed": 11,
        "worktree_path": "/tmp/wt-9", "unknown_root": {"a": 1}, "max_output_tokens": 16384,
        "profile": {"id": "p", "model_id": "m", "temperature": 0.7, "top_p": 0.5, "top_k": 20,
                    "reasoning_effort": "medium", "max_tokens": 4096, "provider": "vllm"},
        "task": {"id": "S05", "target_files": ["scripts/a.py"], "spec_markdown": "# spec",
                 "verification_command": "pytest -q", "timeout_sec": 42, "language": "python"},
    })
    request = worker.parse_trial_request(raw)
    assert request.trial_id == "T-9" and request.seed == 11
    assert request.worktree_path == "/tmp/wt-9"
    assert request.profile.model_id == "m" and request.profile.temperature == 0.7
    assert list(request.task.target_files) == ["scripts/a.py"]
    assert request.task.verification_command == "pytest -q"
    assert request.task.timeout_sec == 42


def test_resolve_traceparent_rejects_invalid_ids_and_env() -> None:
    bad_pairs: list[tuple[str, str]] = [
        (TRACE_ID.upper(), SPAN_ID), (TRACE_ID, SPAN_ID.upper()),
        (TRACE_ID[:-1], SPAN_ID), (TRACE_ID, SPAN_ID + "0"),
        ("0" * 32, SPAN_ID), (TRACE_ID, "0" * 16),
        (TRACE_ID, ""), ("", SPAN_ID),
        ("z" * 32, SPAN_ID), (TRACE_ID, "g" * 16),
    ]
    for trace_id, span_id in bad_pairs:
        with pytest.raises(ValueError):
            worker.resolve_traceparent(trace_id, span_id)
    for env in (None, "", "00-xyz-01", f"00-{TRACE_ID.upper()}-{SPAN_ID}-01", f"01-{TRACE_ID}-{SPAN_ID}-00"):
        with pytest.raises(ValueError):
            worker.resolve_traceparent("", "", env)


def test_resolve_traceparent_accepts_valid_ids_and_env_fallback() -> None:
    assert worker.resolve_traceparent(TRACE_ID, SPAN_ID) == TRACEPARENT
    env_parent = f"00-{'f' * 32}-{'e' * 16}-01"
    assert worker.resolve_traceparent(TRACE_ID, SPAN_ID, env_parent) == TRACEPARENT
    assert worker.resolve_traceparent("", "", env_parent) == env_parent


def test_load_and_salt_spec_reads_files_inline_and_rejects_blank() -> None:
    marker = "<!-- spark-eval-trial: T-5 seed: 99 -->\n"
    with tempfile.TemporaryDirectory() as tmp:
        worktree = Path(tmp)
        (worktree / "SPEC.md").write_text("# Task\nCreate demo.py\n", encoding="utf-8")
        assert worker.load_and_salt_spec(str(worktree / "SPEC.md"), "T-5", 99) == marker + "# Task\nCreate demo.py\n"
        assert worker.load_and_salt_spec("SPEC.md", "T-5", 99, worktree) == marker + "# Task\nCreate demo.py\n"
    inline = "\n".join(f"line {index} of the long specification body" for index in range(30))
    assert len(inline) > 500
    assert worker.load_and_salt_spec(inline, "T-5", 99) == marker + inline
    for blank in ("", "   ", "\n\t \n "):
        with pytest.raises(ValueError):
            worker.load_and_salt_spec(blank, "T-5", 99)


def test_mutate_payload_injects_sampling_without_mutating_input() -> None:
    payload = _completion_request(stream=True)
    payload["chat_template_kwargs"] = {"add_generation_prompt": True}
    payload["stream_options"] = {"continuous_usage_stats": True}
    frozen = json.dumps(payload, sort_keys=True)
    mutated = worker.mutate_chat_completion_payload(payload, _profile(), 17)
    assert json.dumps(payload, sort_keys=True) == frozen
    assert mutated is not payload
    assert mutated["temperature"] == 0.3 and mutated["top_p"] == 0.9 and mutated["top_k"] == 40
    assert mutated["seed"] == 17
    assert mutated["chat_template_kwargs"] == {"add_generation_prompt": True, "reasoning_effort": "high"}
    assert mutated["stream_options"] == {"continuous_usage_stats": True, "include_usage": True}
    assert mutated["messages"] == payload["messages"] and mutated["model"] == "qwen3-32b"


def test_mutate_payload_omits_zero_blank_and_non_streaming_keys() -> None:
    mutated = worker.mutate_chat_completion_payload(
        _completion_request(stream=False),
        worker.ModelProfile(id="p", model_id="m", temperature=0.0, top_p=0.0, top_k=0, reasoning_effort=""),
        0,
    )
    for key in ("temperature", "top_p", "top_k", "chat_template_kwargs", "stream_options"):
        assert key not in mutated, key
    assert mutated["seed"] == 0 and mutated["model"] == "qwen3-32b"


def test_split_output_tokens_boundaries() -> None:
    assert worker.ProxyAccounting(total_output_tokens=0).split_output_tokens() == (0, 0, 0.0)
    assert worker.ProxyAccounting(total_output_tokens=100).split_output_tokens() == (0, 100, 0.0)
    all_reasoning = worker.ProxyAccounting(total_output_tokens=100, reasoning_chars=500).split_output_tokens()
    assert all_reasoning == (100, 0, 1.0)
    mixed = worker.ProxyAccounting(
        total_output_tokens=100, reasoning_chars=25, output_code_chars=75
    ).split_output_tokens()
    assert mixed[0] == 25 and mixed[1] == 75 and mixed[2] == pytest.approx(0.25)
    assert mixed[0] + mixed[1] == 100


def test_tally_completion_chunk_counts_reasoning_content_tools_and_usage() -> None:
    accounting = worker.ProxyAccounting()
    message_chunk = {
        "choices": [{"message": {"role": "assistant", "reasoning": "why" * 3, "content": "def f():",
                                 "tool_calls": [{"function": {"name": "write", "arguments": "{\"a\":1}"}}]}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 6},
    }
    assert worker.tally_completion_chunk(message_chunk, accounting) == (9, 6)
    delta_chunk = {
        "choices": [{"delta": {"reasoning_content": "abc", "content": "x = 1",
                               "tool_calls": [{"function": {"name": "read", "arguments": "{\"p\":\"a\"}"}}]}}],
    }
    assert worker.tally_completion_chunk(delta_chunk, accounting) == (None, None)
    assert worker.tally_completion_chunk({"choices": []}, accounting) == (None, None)
    assert accounting.reasoning_chars == len("whywhywhy") + len("abc")
    assert accounting.output_code_chars == (
        len("def f():") + len("write") + len('{"a":1}') + len("x = 1") + len("read") + len('{"p":"a"}')
    )


def test_proxy_forwards_unary_request_and_tallies_usage() -> None:
    completion = _message_completion("reasoning", "R" * 40, "C" * 60, "edit_file", '{"path":"a.py"}', 17, 50)

    async def scenario() -> tuple[worker.ProxyAccounting, list[_RecordedRequest]]:
        async with _mock_upstream([completion]) as upstream:
            async with worker.run_trial_loopback_proxy(upstream.base_url, TRACEPARENT, _profile(), 7) as (base, accounting):
                async with aiohttp.ClientSession() as session:
                    status, body = await _post(session, f"{base}/chat/completions", _completion_request(False))
                assert status == 200, body
                assert json.loads(body)["choices"][0]["message"]["content"] == "C" * 60
            return accounting, list(upstream.requests)

    accounting, recorded = asyncio.run(scenario())
    assert len(recorded) == 1
    headers, sent = recorded[0].headers, recorded[0].payload or {}
    assert headers.get("traceparent") == TRACEPARENT
    assert sent["temperature"] == 0.3 and sent["top_p"] == 0.9 and sent["top_k"] == 40 and sent["seed"] == 7
    assert sent["chat_template_kwargs"]["reasoning_effort"] == "high"
    assert "stream_options" not in sent
    assert accounting.turns == 1 and accounting.input_tokens == 17 and accounting.total_output_tokens == 50
    _assert_split(accounting, 50)


def test_proxy_forwards_streaming_sse_across_two_turns() -> None:
    usage_one = {"prompt_tokens": 11, "completion_tokens": 50, "total_tokens": 61}
    usage_two = {"prompt_tokens": 23, "completion_tokens": 50, "total_tokens": 73}
    tool_one = {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                               "function": {"name": "exec", "arguments": "{\"a\":1}"}}]}
    tool_two = {"tool_calls": [{"index": 0, "id": "c2", "type": "function",
                               "function": {"name": "add", "arguments": "{\"b\":2}"}}]}
    turn_one = [
        _sse(_delta_chunk({"role": "assistant", "reasoning": "R" * 32})),
        _sse(_delta_chunk({"content": "C" * 64})),
        _sse(_delta_chunk(tool_one)),
        *_split_write(_sse(_delta_chunk({}, usage_one))),
        "data: [DONE]\n\n",
    ]
    turn_two = [
        _sse(_delta_chunk({"reasoning_content": "r" * 8})),
        _sse(_delta_chunk({"content": "c" * 40})),
        _sse(_delta_chunk(tool_two)),
        _sse(_delta_chunk({}, usage_two)),
        "data: [DONE]\n\n",
    ]

    async def scenario() -> tuple[worker.ProxyAccounting, list[_RecordedRequest], list[str]]:
        async with _mock_upstream([turn_one, turn_two]) as upstream:
            bodies: list[str] = []
            async with worker.run_trial_loopback_proxy(upstream.base_url, TRACEPARENT, _profile(), 5) as (base, accounting):
                async with aiohttp.ClientSession() as session:
                    for _ in range(2):
                        status, body = await _post(session, f"{base}/chat/completions", _completion_request(True))
                        assert status == 200, body
                        bodies.append(body)
            return accounting, list(upstream.requests), bodies

    accounting, recorded, bodies = asyncio.run(scenario())
    assert len(recorded) == 2
    for entry in recorded:
        assert entry.headers.get("traceparent") == TRACEPARENT
        assert entry.payload is not None and entry.payload["stream"] is True
        assert entry.payload["stream_options"] == {"include_usage": True}
    assert all("[DONE]" in body for body in bodies)
    assert accounting.turns == 2 and accounting.input_tokens == 34 and accounting.total_output_tokens == 100
    _assert_split(accounting, 100)


def test_proxy_tallies_concurrent_requests_without_lost_updates() -> None:
    completion = _message_completion("reasoning", "R" * 10, "C" * 10, "add", '{"b":2}', 7, 9)

    async def scenario() -> tuple[worker.ProxyAccounting, int]:
        async with _mock_upstream([completion, completion]) as upstream:
            async with worker.run_trial_loopback_proxy(upstream.base_url, TRACEPARENT, _profile(), 2) as (base, accounting):
                async with aiohttp.ClientSession() as session:
                    results = await asyncio.gather(
                        *[_post(session, f"{base}/chat/completions", _completion_request(False)) for _ in range(2)]
                    )
            return accounting, sum(status for status, _ in results)

    accounting, status_sum = asyncio.run(scenario())
    assert status_sum == 400
    assert accounting.turns == 2 and accounting.input_tokens == 14 and accounting.total_output_tokens == 18
    _assert_split(accounting, 18)


def _cli_request(worktree: str) -> dict[str, Any]:
    """Build a ``bridge.TrialRequest`` mapping for the CLI contract test.

    Pre-conditions: ``worktree`` is an existing directory usable as the trial workspace.
    Post-conditions: Returns a JSON-ready dict with non-blank required fields and inline spec text.
    """
    return {
        "trial_id": "T-CLI", "trace_id": TRACE_ID, "span_id": SPAN_ID, "seed": 512,
        "worktree_path": worktree,
        "profile": {"id": "p", "model_id": "m", "temperature": 0.2, "top_p": 0.8, "top_k": 30,
                    "reasoning_effort": "high"},
        "task": {"id": "S05", "spec_markdown": "Inline specification body for the CLI contract.",
                 "verification_command": "", "timeout_sec": 60},
    }


def test_execute_trial_mock_openai_only_end_to_end() -> None:
    spec_text = "Create scripts/demo.py exposing `run()` returning 42.\n"
    completion = _message_completion("reasoning", "R" * 30, "C" * 56, "write", '{"p":"x"}', 12, 40)

    async def scenario() -> tuple[worker.TrialExecution, list[_RecordedRequest]]:
        with tempfile.TemporaryDirectory() as tmp:
            worktree = Path(tmp)
            (worktree / "SPEC.md").write_text(spec_text, encoding="utf-8")
            request = worker.TrialRequest(
                trial_id="T-77", trace_id=TRACE_ID, span_id=SPAN_ID, seed=4242,
                worktree_path=str(worktree), profile=_profile(),
                task=worker.BenchmarkTask(id="S05", target_files=("scripts/demo.py",),
                                          spec_markdown="SPEC.md", verification_command="", timeout_sec=90),
            )
            async with _mock_upstream([completion]) as upstream:
                execution = await worker.execute_trial(
                    request, upstream_url=upstream.base_url, env_traceparent=None, mock_openai_only=True
                )
            return execution, list(upstream.requests)

    execution, recorded = asyncio.run(scenario())
    assert len(recorded) >= 1
    blob = json.dumps([entry.payload for entry in recorded])
    assert "<!-- spark-eval-trial: T-77 seed: 4242 -->" in blob
    assert "Create scripts/demo.py exposing" in blob
    assert execution.status == "ok" and execution.failure_code == "NONE"
    assert execution.wall_clock_sec >= 0.0 and execution.turns == 1
    assert execution.input_tokens == 12 and execution.total_output_tokens == 40
    assert execution.reasoning_tokens + execution.output_code_tokens == 40
    assert execution.reasoning_tokens == pytest.approx(12, abs=1)
    assert execution.reasoning_overhead_ratio == pytest.approx(30 / 100, abs=0.02)


def test_main_cli_subprocess_emits_single_clean_json_object() -> None:
    completion = _message_completion("reasoning", "R" * 20, "C" * 20, "read", '{"p":"a"}', 8, 30)

    async def scenario() -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            payload = _cli_request(tmp)
            env = dict(os.environ)
            env.update({"SPARK_TRIAL_MOCK_OPENAI_ONLY": "1", "TRACEPARENT": TRACEPARENT})
            async with _mock_upstream([completion]) as upstream:
                env["SPARK_UPSTREAM_URL"] = upstream.base_url
                process = await asyncio.create_subprocess_exec(
                    sys.executable, str(WORKER_PATH), env=env, cwd=tmp,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(json.dumps(payload).encode("utf-8")), timeout=120
                )
            return int(process.returncode or 0), stdout.decode("utf-8"), stderr.decode("utf-8")

    code, stdout, stderr = asyncio.run(scenario())
    assert code == 0, f"worker exited {code}: stdout={stdout!r} stderr={stderr!r}"
    parsed = json.loads(stdout)
    assert isinstance(parsed, dict)
    assert set(parsed) == set(BRIDGE_KEYS)
    assert parsed["status"] == "ok" and parsed["failure_code"] == "NONE"
    assert parsed["turns"] == 1 and parsed["total_output_tokens"] == 30
    assert parsed["reasoning_tokens"] + parsed["output_code_tokens"] == 30


def test_default_max_output_tokens_matches_production_bridge() -> None:
    """Pin the worker default to the production bridge budget.

    Pre-conditions: ``worker.DEFAULT_MAX_OUTPUT_TOKENS`` is the module-level fallback used when no
    override is configured.
    Post-conditions: Asserts the constant equals the agreed production value of 28000 tokens.
    """
    assert worker.DEFAULT_MAX_OUTPUT_TOKENS == 28000


def test_resolve_max_output_tokens_defaults_and_valid_overrides() -> None:
    """Accept absent, blank and in-range override values.

    Pre-conditions: ``worker.resolve_max_output_tokens`` accepts ``None``, blank or whitespace-only
    strings and decimal strings at or above the minimum budget.
    Post-conditions: Asserts the defaults resolve to 28000 and valid overrides return their parsed
    integer value, including surrounding whitespace tolerance.
    """
    assert worker.resolve_max_output_tokens(None) == 28000
    assert worker.resolve_max_output_tokens("") == 28000
    assert worker.resolve_max_output_tokens("   ") == 28000
    assert worker.resolve_max_output_tokens("1000") == 1000
    assert worker.resolve_max_output_tokens(" 32768 ") == 32768
    assert worker.resolve_max_output_tokens("32768") == 32768


def test_resolve_max_output_tokens_rejects_invalid_and_below_minimum() -> None:
    """Reject non-integer, boolean and under-minimum overrides.

    Pre-conditions: ``worker.resolve_max_output_tokens`` validates before use and never silently
    coerces garbage input.
    Post-conditions: Asserts a ``ValueError`` for every malformed, boolean or sub-minimum value so
    misconfiguration fails fast instead of silently throttling the trial budget.
    """
    for raw in ("999", "0", "-10", "not-an-int", "true", "false", "12.5"):
        with pytest.raises(ValueError):
            worker.resolve_max_output_tokens(raw)
    for raw_bool in (True, False):
        with pytest.raises(ValueError):
            worker.resolve_max_output_tokens(cast(Any, raw_bool))


def test_execute_trial_wires_resolved_max_output_tokens_into_budget_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thread the resolved override from the environment into the agent budget config.

    Pre-conditions: ``worker.execute_trial`` reads ``SPARK_TRIAL_MAX_OUTPUT_TOKENS`` and injects the
    resolved value into ``LocalOpenAIAgentConfig``'s ``budget_config``. ``Agent`` is replaced by a
    stub that streams a single chunk and never touches the network.
    Post-conditions: Asserts both runs report ``ok``/``NONE`` and that the two captured budget
    configs carry 28000 (default) and 32768 (override) respectively.
    """
    captured_budgets: list[Any] = []

    class _FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured_budgets.append(kwargs["budget_config"])

        def lightweight(self) -> _FakeConfig:
            return self

    class _FakeAgent:
        def __init__(self, config: Any) -> None:
            self._config = config

        async def __aenter__(self) -> _FakeAgent:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def chat(self, prompt: str) -> AsyncIterator[str]:
            _ = prompt

            async def _stream() -> AsyncIterator[str]:
                yield "ok"

            return _stream()

    monkeypatch.setattr(worker, "LocalOpenAIAgentConfig", _FakeConfig)
    monkeypatch.setattr(worker, "Agent", _FakeAgent)

    async def run_once(env_value: str | None) -> worker.TrialExecution:
        if env_value is None:
            monkeypatch.delenv("SPARK_TRIAL_MAX_OUTPUT_TOKENS", raising=False)
        else:
            monkeypatch.setenv("SPARK_TRIAL_MAX_OUTPUT_TOKENS", env_value)
        with tempfile.TemporaryDirectory() as tmp:
            request = worker.TrialRequest(
                trial_id="T-BUDGET",
                trace_id=TRACE_ID,
                span_id=SPAN_ID,
                seed=7,
                worktree_path=tmp,
                profile=_profile(),
                task=worker.BenchmarkTask(
                    id="B01",
                    target_files=("scripts/demo.py",),
                    spec_markdown="Inline spec.",
                    verification_command="",
                    timeout_sec=30,
                ),
            )
            return await worker.execute_trial(
                request,
                upstream_url="http://127.0.0.1:9/v1",
                env_traceparent=None,
                mock_openai_only=False,
            )

    default_exec = asyncio.run(run_once(None))
    override_exec = asyncio.run(run_once("32768"))
    assert default_exec.status == "ok" and default_exec.failure_code == "NONE"
    assert override_exec.status == "ok" and override_exec.failure_code == "NONE"
    assert len(captured_budgets) == 2
    assert captured_budgets[0].max_output_tokens == 28000
    assert captured_budgets[1].max_output_tokens == 32768
