"""Loopback OpenAI proxy trial worker for spark-eval model benchmarking.

Runs one benchmark trial end to end: an ``aiohttp`` loopback proxy bound to
``127.0.0.1:0`` forwards OpenAI-compatible traffic to the configured upstream while injecting the
trial ``traceparent``, profile sampling and usage accounting; the local Antigravity agent (or, in
mock mode, a single synthetic completion request) then drives that proxy inside a wall-clock budget.
Exactly one ``bridge.TrialExecution`` JSON object is printed to ``stdout`` for the Go bridge, and
every diagnostic is routed to ``stderr``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from google.antigravity import Agent, LocalOpenAIAgentConfig
from google.antigravity.types import AntigravityExecutionError, BudgetConfig
from spark_agent_bridge.executor import (
    _build_write_lock_policies,
    _snapshot_readonly_test_files,
    _verify_and_restore_readonly_tests,
    build_execution_prompt,
)

DEFAULT_UPSTREAM_URL: str = "http://happy.tail749110.ts.net:8000/v1"
DEFAULT_TIMEOUT_SEC: int = 600
DEFAULT_MAX_MODEL_CALLS: int = 25
DEFAULT_MAX_TOOL_CALLS: int = 60
DEFAULT_MAX_OUTPUT_TOKENS: int = 28000

_HEX_LOWER: frozenset[str] = frozenset("0123456789abcdef")

_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset({
    "connection", "content-length", "host", "keep-alive",
    "proxy-authenticate", "proxy-authorization", "te",
    "trailers", "transfer-encoding", "upgrade",
})


def _configure_stderr_logging() -> None:
    """Route all worker logging to ``sys.stderr`` only.

    Pre-conditions: Safe to call repeatedly from ``main`` before any request handling; ``sys.stderr``
    is an open text stream.
    Post-conditions: The root logger, ``aiohttp``, ``aiohttp.access`` and ``spark_agent_bridge`` each carry
    a single ``StreamHandler`` bound to ``sys.stderr`` (never ``sys.stdout``), so ``stdout`` stays a clean
    JSON channel, and ``aiohttp.access`` is silenced to ``logging.WARNING`` so per-request lines stay quiet.
    """
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    for name in ("", "aiohttp", "aiohttp.access", "spark_agent_bridge"):
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout:
                handler.close()
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logging.getLogger("").setLevel(logging.INFO)
    logging.getLogger("aiohttp").setLevel(logging.INFO)
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    logging.getLogger("spark_agent_bridge").setLevel(logging.INFO)


def _is_valid_w3c_hex(value: str, expected_len: int) -> bool:
    """Return whether ``value`` is an all-lowercase-hex string of ``expected_len`` that is not all zeros.

    Pre-conditions: ``expected_len`` is a positive length.
    Post-conditions: Returns ``True`` only when every char is in ``[0-9a-f]``, the length matches, and at least one
    char is non-zero, matching the W3C non-all-zero ID rule.
    """
    return len(value) == expected_len and all(ch in _HEX_LOWER for ch in value) and any(ch != "0" for ch in value)


@dataclass(frozen=True)
class ModelProfile:
    """Sampling profile mirroring ``bridge.TrialRequest.profile`` JSON.

    Pre-conditions: JSON-decoded values; ``id`` and ``model_id`` are expected non-blank by :func:`parse_trial_request`.
    Post-conditions: Immutable hashable holder; zero-valued sampling fields mean "unspecified" and are dropped upstream.
    """

    id: str
    model_id: str
    temperature: float = 0.0
    top_p: float = 0.0
    top_k: int = 0
    reasoning_effort: str = ""


@dataclass(frozen=True)
class BenchmarkTask:
    """Task payload mirroring ``bridge.TrialRequest.task`` JSON.

    Pre-conditions: ``target_files`` holds workspace-relative POSIX paths; ``spec_markdown`` is inline markdown or a
    path resolvable by :func:`load_and_salt_spec`; ``verification_command`` may be blank.
    Post-conditions: Immutable value object; ``timeout_sec`` falls back to :data:`DEFAULT_TIMEOUT_SEC` when absent.
    """

    id: str
    target_files: tuple[str, ...] = ()
    spec_markdown: str = ""
    verification_command: str = ""
    timeout_sec: int = DEFAULT_TIMEOUT_SEC


@dataclass(frozen=True)
class TrialRequest:
    """Decoded ``bridge.TrialRequest`` JSON document.

    Pre-conditions: Produced by :func:`parse_trial_request`, guaranteeing non-blank ``trial_id``, ``worktree_path``,
    ``profile.model_id`` and ``task.spec_markdown``.
    Post-conditions: Immutable value object shareable across coroutines; holds no filesystem or network handles.
    """

    trial_id: str
    trace_id: str
    span_id: str
    seed: int
    worktree_path: str
    profile: ModelProfile
    task: BenchmarkTask


@dataclass
class ProxyAccounting:
    """Mutable accumulator for wire-level loopback proxy telemetry.

    Pre-conditions: Mutated only from the proxy event loop via :func:`tally_completion_chunk`, so increments are
    single-threaded and the counters only ever grow.
    Post-conditions: ``turns`` counts intercepted completion calls, ``input_tokens`` and ``total_output_tokens`` hold
    summed reported usage, and the character counters hold cumulative reasoning versus code output.
    """

    turns: int = 0
    input_tokens: int = 0
    total_output_tokens: int = 0
    reasoning_chars: int = 0
    output_code_chars: int = 0

    def split_output_tokens(self) -> tuple[int, int, float]:
        """Split ``total_output_tokens`` between reasoning and code output.

        Pre-conditions: Counters are quiescent; both character counters may be zero, read as an unknown split, not an error.
        Post-conditions: Returns ``(reasoning_tokens, output_code_tokens, reasoning_overhead_ratio)`` where the ints are
        non-negative and sum exactly to ``total_output_tokens`` and the ratio lies in ``[0.0, 1.0]``, apportioned by
        ``reasoning_chars`` versus ``output_code_chars``.
        """
        if self.total_output_tokens <= 0:
            return (0, 0, 0.0)

        r_chars = max(0, self.reasoning_chars)
        c_chars = max(0, self.output_code_chars)
        total_chars = r_chars + c_chars
        if total_chars <= 0:
            return (0, self.total_output_tokens, 0.0)

        reasoning_tokens = min(self.total_output_tokens, max(0, round(self.total_output_tokens * (r_chars / total_chars))))
        output_code_tokens = self.total_output_tokens - reasoning_tokens
        ratio = min(1.0, max(0.0, reasoning_tokens / self.total_output_tokens))
        return (reasoning_tokens, output_code_tokens, ratio)


@dataclass(frozen=True)
class TrialExecution:
    """Result record mirroring Go ``bridge.TrialExecution`` JSON tags verbatim.

    Pre-conditions: Built only after a trial attempt finished; ``status`` is a lowercase machine token,
    ``failure_code`` is blank on success, and token counters are non-negative.
    Post-conditions: Immutable JSON-serialisable holder whose field names are the exact wire keys the Go bridge reads.
    """

    status: str
    failure_code: str
    summary: str
    wall_clock_sec: float
    input_tokens: int
    reasoning_tokens: int
    output_code_tokens: int
    total_output_tokens: int
    reasoning_overhead_ratio: float
    turns: int

    def to_dict(self) -> dict[str, Any]:
        """Serialise the record to a JSON-ready mapping.

        Pre-conditions: All fields hold JSON-native scalars, enforced by the dataclass annotations.
        Post-conditions: Returns a fresh ``dict`` keyed by the Go JSON tag names, aliasing no mutable state.
        """
        return asdict(self)


def parse_trial_request(raw_json: str) -> TrialRequest:
    """Parse and validate a ``bridge.TrialRequest`` JSON document.

    Pre-conditions: ``raw_json`` is complete JSON text; unknown keys are ignored rather than rejected.
    Post-conditions: Returns a populated :class:`TrialRequest`. Raises ``ValueError`` on malformed JSON, a non-object
    payload, or a missing/blank ``trial_id``, ``worktree_path``, ``profile.model_id``, ``task.spec_markdown``.
    """
    try:
        data: Any = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Trial request payload must be a JSON object.")

    trial_id = data.get("trial_id")
    if not isinstance(trial_id, str) or not trial_id.strip():
        raise ValueError("Missing or blank 'trial_id'.")
    worktree_path = data.get("worktree_path")
    if not isinstance(worktree_path, str) or not worktree_path.strip():
        raise ValueError("Missing or blank 'worktree_path'.")

    profile_raw = data.get("profile")
    if not isinstance(profile_raw, dict):
        raise ValueError("Missing or invalid 'profile' object.")
    model_id = profile_raw.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Missing or blank 'profile.model_id'.")

    task_raw = data.get("task")
    if not isinstance(task_raw, dict):
        raise ValueError("Missing or invalid 'task' object.")
    spec_markdown = task_raw.get("spec_markdown")
    if not isinstance(spec_markdown, str) or not spec_markdown.strip():
        raise ValueError("Missing or blank 'task.spec_markdown'.")

    trace_id = str(data.get("trace_id") or "")
    span_id = str(data.get("span_id") or "")

    seed = 0
    if "seed" in data and data["seed"] is not None:
        raw_seed = data["seed"]
        if not isinstance(raw_seed, int) or isinstance(raw_seed, bool):
            raise ValueError("'seed' must be an integer.")
        seed = raw_seed

    p: dict[str, Any] = profile_raw
    profile = ModelProfile(
        id=str(p.get("id") or ""),
        model_id=model_id.strip(),
        temperature=float(p.get("temperature") or 0.0),
        top_p=float(p.get("top_p") or 0.0),
        top_k=int(p.get("top_k") or 0),
        reasoning_effort=str(p.get("reasoning_effort") or ""),
    )

    t: dict[str, Any] = task_raw
    raw_target_files = t.get("target_files")
    if raw_target_files is None:
        target_files: tuple[str, ...] = ()
    elif isinstance(raw_target_files, (list, tuple)):
        target_files = tuple(str(x) for x in raw_target_files)
    else:
        raise ValueError("'task.target_files' must be a list.")

    raw_timeout = t.get("timeout_sec")
    timeout_sec = (
        int(raw_timeout)
        if isinstance(raw_timeout, int) and not isinstance(raw_timeout, bool) and raw_timeout > 0
        else DEFAULT_TIMEOUT_SEC
    )

    task = BenchmarkTask(
        id=str(t.get("id") or ""),
        target_files=target_files,
        spec_markdown=spec_markdown,
        verification_command=str(t.get("verification_command") or ""),
        timeout_sec=timeout_sec,
    )

    return TrialRequest(
        trial_id=trial_id.strip(),
        trace_id=trace_id,
        span_id=span_id,
        seed=seed,
        worktree_path=worktree_path.strip(),
        profile=profile,
        task=task,
    )


def resolve_max_output_tokens(raw: str | None) -> int:
    """Resolve the cumulative output token budget from an optional override string.

    Pre-conditions: ``raw`` is ``None`` or a string (such as the value of ``SPARK_TRIAL_MAX_OUTPUT_TOKENS``).
    Post-conditions: Returns ``DEFAULT_MAX_OUTPUT_TOKENS`` (``28000``) when ``raw`` is ``None`` or
    whitespace-only; otherwise parses ``raw.strip()`` as a base-10 integer and returns it when ``>= 1000``.
    Raises ``ValueError`` for non-integers, booleans, or values ``< 1000``.
    """
    if raw is None:
        return DEFAULT_MAX_OUTPUT_TOKENS
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError("SPARK_TRIAL_MAX_OUTPUT_TOKENS must be a base-10 integer string >= 1000.")
    cleaned = raw.strip()
    if not cleaned:
        return DEFAULT_MAX_OUTPUT_TOKENS
    try:
        value = int(cleaned, 10)
    except ValueError as exc:
        raise ValueError(f"Invalid SPARK_TRIAL_MAX_OUTPUT_TOKENS value: {raw!r}") from exc
    if value < 1000:
        raise ValueError(f"SPARK_TRIAL_MAX_OUTPUT_TOKENS must be >= 1000, got {value}.")
    return value


def resolve_traceparent(trace_id: str, span_id: str, env_traceparent: str | None = None) -> str:
    """Build a W3C ``traceparent`` header value for the trial.

    Pre-conditions: ``trace_id``/``span_id`` are both empty or 32 and 16 lowercase non-zero hex chars;
    ``env_traceparent`` is optional and validated the same way.
    Post-conditions: Returns ``'00-<trace_id>-<span_id>-01'``. Raises ``ValueError`` on invalid IDs, a half-populated
    pair, or an empty pair with absent or malformed ``env_traceparent``.
    """
    if trace_id or span_id:
        if _is_valid_w3c_hex(trace_id, 32) and _is_valid_w3c_hex(span_id, 16):
            return f"00-{trace_id}-{span_id}-01"
        raise ValueError("Invalid W3C trace_id or span_id.")

    if not env_traceparent or not env_traceparent.strip():
        raise ValueError("Missing W3C traceparent.")

    cleaned = env_traceparent.strip()
    parts = cleaned.split("-")
    if (
        len(parts) == 4
        and parts[0] == "00"
        and _is_valid_w3c_hex(parts[1], 32)
        and _is_valid_w3c_hex(parts[2], 16)
        and len(parts[3]) == 2
        and all(ch in _HEX_LOWER for ch in parts[3])
    ):
        return cleaned

    raise ValueError("Malformed W3C traceparent.")


def load_and_salt_spec(
    spec_markdown: str,
    trial_id: str,
    seed: int,
    worktree_path: Path | None = None,
) -> str:
    """Load a spec from disk or accept it inline, then salt it for tracing.

    Pre-conditions: ``trial_id`` is non-blank; ``spec_markdown`` is inline markdown or a path read as UTF-8 when it
    resolves to a file, probed safely against OS path-length errors and also relative to ``worktree_path`` if set.
    Post-conditions: Returns text beginning with ``'<!-- spark-eval-trial: <trial_id> seed: <seed> -->\\n'`` plus the
    spec body. Raises ``ValueError`` when the resolved spec is empty or whitespace only.
    """
    if not trial_id or not trial_id.strip():
        raise ValueError("trial_id must be non-blank.")

    resolved_text = spec_markdown
    if spec_markdown and "\n" not in spec_markdown and "\r" not in spec_markdown and len(spec_markdown) <= 4096:
        try:
            candidate = Path(spec_markdown)
            if candidate.is_file():
                resolved_text = candidate.read_text(encoding="utf-8")
            elif worktree_path is not None and not candidate.is_absolute():
                rel = worktree_path / candidate
                if rel.is_file():
                    resolved_text = rel.read_text(encoding="utf-8")
        except OSError:
            resolved_text = spec_markdown

    if not resolved_text or not resolved_text.strip():
        raise ValueError("Specification text must be non-empty.")

    return f"<!-- spark-eval-trial: {trial_id} seed: {seed} -->\n{resolved_text}"


def mutate_chat_completion_payload(payload: dict[str, Any], profile: ModelProfile, seed: int) -> dict[str, Any]:
    """Inject profile sampling and usage options into a completion payload.

    Pre-conditions: ``payload`` is a decoded ``POST /v1/chat/completions`` JSON object that may already carry
    ``chat_template_kwargs``/``stream_options`` and that must not be mutated.
    Post-conditions: Returns a shallow copy with ``temperature``, ``top_p``, ``top_k`` set only when > 0, ``seed``
    always set, ``chat_template_kwargs={'reasoning_effort': ...}`` merged when the effort is non-empty, and
    ``stream_options={'include_usage': True}`` merged when ``stream is True``.
    """
    mutated: dict[str, Any] = dict(payload)

    if profile.temperature > 0:
        mutated["temperature"] = profile.temperature
    if profile.top_p > 0:
        mutated["top_p"] = profile.top_p
    if profile.top_k > 0:
        mutated["top_k"] = profile.top_k
    mutated["seed"] = seed

    effort = profile.reasoning_effort.strip()
    if effort:
        existing_kwargs = mutated.get("chat_template_kwargs")
        merged_kwargs = dict(existing_kwargs) if isinstance(existing_kwargs, dict) else {}
        merged_kwargs["reasoning_effort"] = effort
        mutated["chat_template_kwargs"] = merged_kwargs

    if mutated.get("stream") is True:
        existing_opts = mutated.get("stream_options")
        merged_opts = dict(existing_opts) if isinstance(existing_opts, dict) else {}
        merged_opts["include_usage"] = True
        mutated["stream_options"] = merged_opts

    return mutated


def tally_completion_chunk(obj: dict[str, Any], accounting: ProxyAccounting) -> tuple[int | None, int | None]:
    """Fold one completion response or SSE chunk into ``accounting``.

    Pre-conditions: ``obj`` is a parsed JSON object from a completion response or one SSE data chunk; absent or
    wrongly typed members are ignored and it is called at most once per wire chunk.
    Post-conditions: Increments ``accounting.reasoning_chars`` from ``reasoning`` and ``reasoning_content`` on
    ``choices[*].message``/``choices[*].delta``, and ``accounting.output_code_chars`` from ``content`` and
    ``tool_calls[*].function.{name,arguments}``. Returns ``(prompt_tokens, completion_tokens)`` from
    ``obj.get("usage")`` when present, else ``(None, None)``.
    """
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            for key in ("message", "delta"):
                container = choice.get(key)
                if not isinstance(container, dict):
                    continue

                reasoning = container.get("reasoning")
                reasoning_content = container.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    accounting.reasoning_chars += len(reasoning)
                elif isinstance(reasoning_content, str) and reasoning_content:
                    accounting.reasoning_chars += len(reasoning_content)

                content = container.get("content")
                if isinstance(content, str):
                    accounting.output_code_chars += len(content)

                tool_calls = container.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            fn_name = fn.get("name")
                            if isinstance(fn_name, str):
                                accounting.output_code_chars += len(fn_name)
                            fn_args = fn.get("arguments")
                            if isinstance(fn_args, str):
                                accounting.output_code_chars += len(fn_args)

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    usage = obj.get("usage")
    if isinstance(usage, dict):
        pt = usage.get("prompt_tokens")
        if isinstance(pt, int) and not isinstance(pt, bool):
            prompt_tokens = pt
        ct = usage.get("completion_tokens")
        if isinstance(ct, int) and not isinstance(ct, bool):
            completion_tokens = ct

    return (prompt_tokens, completion_tokens)


@asynccontextmanager
async def run_trial_loopback_proxy(
    upstream_base_url: str,
    traceparent: str,
    profile: ModelProfile,
    seed: int,
) -> AsyncIterator[tuple[str, ProxyAccounting]]:
    """Serve a loopback OpenAI proxy bound to ``127.0.0.1:0``.

    Pre-conditions: ``upstream_base_url`` is an absolute http(s) URL exposing an OpenAI-compatible root,
    ``traceparent`` is a valid W3C value, and the caller runs inside a running event loop.
    Post-conditions: Yields ``(f"http://127.0.0.1:{port}/v1", accounting)`` while an ``aiohttp.web`` server forwards to
    ``upstream_base_url``, injecting ``traceparent``, mutating ``POST .../chat/completions`` bodies via
    :func:`mutate_chat_completion_payload`, and intercepting streaming SSE and non-streaming JSON responses to tally
    turns, tokens and reasoning/code chars into ``accounting``. On exit the server is closed and its port released.
    """
    accounting = ProxyAccounting()
    upstream_root = upstream_base_url.rstrip("/").removesuffix("/v1")
    client_session = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, connect=10.0, sock_connect=10.0),
        auto_decompress=True,
    )

    async def _proxy_handler(request: web.Request) -> web.StreamResponse:
        target_url = f"{upstream_root}{request.rel_url}"
        outbound_headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in _HOP_BY_HOP_HEADERS and key.lower() != "accept-encoding"
        }
        outbound_headers["traceparent"] = traceparent

        body: bytes = await request.read()
        is_chat_completions = request.method.upper() == "POST" and request.path.rstrip("/").endswith("/chat/completions")
        if is_chat_completions:
            accounting.turns += 1
            if body:
                try:
                    parsed: Any = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed = None
                if isinstance(parsed, dict):
                    mutated = mutate_chat_completion_payload(parsed, profile, seed)
                    body = json.dumps(mutated).encode("utf-8")
                    outbound_headers["content-type"] = "application/json"

        async with client_session.request(
            method=request.method,
            url=target_url,
            headers=outbound_headers,
            data=body if body else None,
            allow_redirects=False,
        ) as upstream_resp:
            response_headers = {
                key: value
                for key, value in upstream_resp.headers.items()
                if key.lower() not in _HOP_BY_HOP_HEADERS and key.lower() != "content-encoding"
            }
            content_type = upstream_resp.headers.get("content-type", "").lower()

            if "text/event-stream" in content_type:
                stream_response = web.StreamResponse(
                    status=upstream_resp.status, reason=upstream_resp.reason, headers=response_headers
                )
                await stream_response.prepare(request)

                line_buf = ""
                turn_prompt: int | None = None
                turn_completion: int | None = None

                def _process_sse_line(raw_line: str) -> None:
                    nonlocal turn_prompt, turn_completion
                    line = raw_line.rstrip("\r")
                    if not line.startswith("data:"):
                        return
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        return
                    try:
                        obj: Any = json.loads(data_str)
                    except json.JSONDecodeError:
                        return
                    if not isinstance(obj, dict):
                        return
                    prompt_tokens, completion_tokens = tally_completion_chunk(obj, accounting)
                    if prompt_tokens is not None:
                        turn_prompt = prompt_tokens
                    if completion_tokens is not None:
                        turn_completion = completion_tokens

                async for chunk in upstream_resp.content.iter_any():
                    if not chunk:
                        continue
                    await stream_response.write(chunk)
                    if is_chat_completions:
                        line_buf += chunk.decode("utf-8", errors="replace")
                        while "\n" in line_buf:
                            line, line_buf = line_buf.split("\n", 1)
                            _process_sse_line(line)

                if is_chat_completions and line_buf.strip():
                    _process_sse_line(line_buf)
                if is_chat_completions:
                    if turn_prompt is not None:
                        accounting.input_tokens += turn_prompt
                    if turn_completion is not None:
                        accounting.total_output_tokens += turn_completion

                await stream_response.write_eof()
                return stream_response

            resp_bytes = await upstream_resp.read()
            if is_chat_completions and upstream_resp.status < 400 and resp_bytes:
                try:
                    obj = json.loads(resp_bytes.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    prompt_tokens, completion_tokens = tally_completion_chunk(obj, accounting)
                    if prompt_tokens is not None:
                        accounting.input_tokens += prompt_tokens
                    if completion_tokens is not None:
                        accounting.total_output_tokens += completion_tokens

            return web.Response(
                status=upstream_resp.status,
                reason=upstream_resp.reason,
                headers=response_headers,
                body=resp_bytes,
            )

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", _proxy_handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host="127.0.0.1", port=0)
    await site.start()
    try:
        bound_port = int(runner.addresses[0][1])
        yield f"http://127.0.0.1:{bound_port}/v1", accounting
    finally:
        await runner.cleanup()
        await client_session.close()


async def execute_trial(
    request: TrialRequest,
    upstream_url: str = DEFAULT_UPSTREAM_URL,
    env_traceparent: str | None = None,
    mock_openai_only: bool = False,
) -> TrialExecution:
    """Run one end-to-end trial and report a :class:`TrialExecution`.

    Pre-conditions: ``request`` passed :func:`parse_trial_request` and ``worktree_path`` is an existing harness-owned
    directory; ``upstream_url`` is reachable and the bridge contracts ``build_execution_prompt``,
    ``_build_write_lock_policies``, ``_snapshot_readonly_test_files``, ``_verify_and_restore_readonly_tests`` are
    importable.
    Post-conditions: Returns a terminal ``TrialExecution`` with measured ``wall_clock_sec``, accounting-derived token
    fields, and snapshot-restored read-only tests reported in ``summary``. Raises ``AntigravityExecutionError`` or
    ``ValueError`` for unrecoverable failures, after cleanup.
    """
    resolved_worktree = Path(request.worktree_path).expanduser().resolve()
    if not resolved_worktree.exists() or not resolved_worktree.is_dir():
        raise ValueError(f"Worktree path does not exist or is not a directory: {resolved_worktree}")

    traceparent = resolve_traceparent(request.trace_id, request.span_id, env_traceparent)
    salted_spec = load_and_salt_spec(request.task.spec_markdown, request.trial_id, request.seed, resolved_worktree)
    prompt = build_execution_prompt(
        spec_markdown=salted_spec,
        target_files=request.task.target_files,
        verification_command=request.task.verification_command or None,
    )
    policies = _build_write_lock_policies(
        resolved_workspace=resolved_worktree,
        target_files=request.task.target_files,
        enforce_target_lock=True,
    )
    readonly_snapshots = _snapshot_readonly_test_files(
        resolved_workspace=resolved_worktree,
        target_files=request.task.target_files,
        enforce_target_lock=True,
    )
    timeout_sec = request.task.timeout_sec if request.task.timeout_sec > 0 else DEFAULT_TIMEOUT_SEC

    start_ts = time.perf_counter()
    status = "ok"
    failure_code = "NONE"
    summary = ""

    async with run_trial_loopback_proxy(upstream_url, traceparent, request.profile, request.seed) as (
        loopback_url,
        accounting,
    ):
        try:
            async with asyncio.timeout(timeout_sec):
                if mock_openai_only:
                    async with aiohttp.ClientSession() as session:
                        async with session.post(
                            f"{loopback_url}/chat/completions",
                            json={
                                "model": request.profile.model_id,
                                "messages": [{"role": "user", "content": prompt}],
                                "stream": False,
                            },
                        ) as resp:
                            resp_text = await resp.text()
                            if resp.status >= 400:
                                status = "execution_error"
                                failure_code = "MOCK_UPSTREAM_ERROR"
                                summary = f"Upstream HTTP {resp.status}: {resp_text[:300]}"
                            else:
                                try:
                                    payload: Any = json.loads(resp_text)
                                    summary = str(payload["choices"][0]["message"]["content"])
                                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                                    summary = resp_text.strip() or "Mock OpenAI trial completed."
                else:
                    agent_config = LocalOpenAIAgentConfig(
                        model=request.profile.model_id,
                        base_url=loopback_url,
                        workspaces=[str(resolved_worktree)],
                        policies=policies,
                        budget_config=BudgetConfig(
                            max_model_calls=DEFAULT_MAX_MODEL_CALLS,
                            max_tool_calls=DEFAULT_MAX_TOOL_CALLS,
                            max_output_tokens=resolve_max_output_tokens(
                                os.environ.get("SPARK_TRIAL_MAX_OUTPUT_TOKENS")
                            ),
                        ),
                    ).lightweight()
                    collected: list[str] = []
                    async with Agent(agent_config) as local_agent:
                        response_stream = await local_agent.chat(prompt)
                        async for token in response_stream:
                            collected.append(str(token))
                    summary = "".join(collected).strip() or "Execution completed with empty response."
        except TimeoutError:
            status = "execution_timeout"
            failure_code = "EXECUTION_TIMEOUT"
            summary = f"Trial timed out after {timeout_sec}s."
        except AntigravityExecutionError as exc:
            status = "execution_error"
            failure_code = "BUDGET_EXCEEDED" if "budget" in str(exc).lower() else "AGENT_EXECUTION_ERROR"
            summary = f"Agent execution error: {exc}"
        except Exception as exc:
            status = "execution_error"
            failure_code = "UNEXPECTED_EXECUTION_ERROR"
            summary = f"Unexpected trial execution error: {exc}"

    violated = _verify_and_restore_readonly_tests(resolved_workspace=resolved_worktree, snapshots=readonly_snapshots)
    if violated:
        status = "execution_error"
        failure_code = "READONLY_TEST_MUTATION"
        summary = f"Restored mutated read-only test file(s): {', '.join(violated)}"

    wall_clock_sec = round(max(0.0, time.perf_counter() - start_ts), 6)
    reasoning_tokens, output_code_tokens, ratio = accounting.split_output_tokens()

    return TrialExecution(
        status=status,
        failure_code=failure_code,
        summary=summary,
        wall_clock_sec=wall_clock_sec,
        input_tokens=accounting.input_tokens,
        reasoning_tokens=reasoning_tokens,
        output_code_tokens=output_code_tokens,
        total_output_tokens=accounting.total_output_tokens,
        reasoning_overhead_ratio=ratio,
        turns=accounting.turns,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: read a request on stdin, emit JSON on stdout.

    Pre-conditions: ``sys.stdin`` holds exactly one ``bridge.TrialRequest`` JSON document; ``TRACEPARENT``,
    ``SPARK_UPSTREAM_URL``, ``SPARK_TRIAL_MOCK_OPENAI_ONLY`` are read from ``os.environ`` when set; ``argv`` is
    ``None`` or arguments excluding argv[0].
    Post-conditions: Prints exactly one clean JSON object to ``sys.stdout`` and returns ``0``; diagnostics go to
    ``stderr`` so stdout stays parseable by the Go bridge. Non-zero codes signal worker-level failures.
    """
    _ = argv
    _configure_stderr_logging()
    try:
        request = parse_trial_request(sys.stdin.read())
        upstream_url = (os.environ.get("SPARK_UPSTREAM_URL") or DEFAULT_UPSTREAM_URL).strip() or DEFAULT_UPSTREAM_URL
        env_traceparent = os.environ.get("TRACEPARENT")
        mock_openai_only = os.environ.get("SPARK_TRIAL_MOCK_OPENAI_ONLY") == "1"
        execution = asyncio.run(
            execute_trial(
                request=request,
                upstream_url=upstream_url,
                env_traceparent=env_traceparent,
                mock_openai_only=mock_openai_only,
            )
        )
        sys.stdout.write(json.dumps(execution.to_dict()) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stderr.write(f"spark_trial_worker error: {exc}\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
