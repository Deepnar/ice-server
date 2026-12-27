"""ICE FastAPI Middleware.

Intercepts OpenAI-compatible chat requests, classifies the prompt,
forwards to Ollama, streams the response back, and safely stores records
without blocking the event loop or triggering race conditions.
"""

import asyncio
import hashlib
import json
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Union

import httpx
import structlog
from fastapi import BackgroundTasks, Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api import agent_sessions, client_chat, look_again, stopping
from src.api.answers import about_the_search, collect, only_the_answer, used_memories
from src.api.chat_commands import command_sse_stream, is_command, try_handle
from src.api.config import settings
from src.api.context_ledger import effective_memory_budget
from src.api.core import ICECore, create_core
from src.api.db import SessionLocal, get_db
from src.api.foreground_transport import (
    UpstreamGenerationError,
    build_generation_request,
    load_ahead,
    stream_generation_response,
)
from src.api.memory_decision import (
    decide_memory_retrieval,
    derive_total_budget,
    estimate_recent_window_tokens,
)
from src.api.memory_preparation import prepare_memory_context
from src.api.prompt_assembler import bookmarked_turn_texts, memory_text
from src.api.pictures import blind, prepare_files, sees
from src.api.routers import app as app_router
from src.api.routers import chats, commands, facts, graph, memory_slots, projects, user_control
from src.api.routers import providers as providers_router
from src.api.routers import topics as topics_router
from src.api.routers.adapter import service_errors
from src.classifier.classifier import PyTorchClassifier
from src.mcp import agents
from src.memory.branches import said_in
from src.memory.conversation_stats import conversation_pressure
from src.memory.models import Conversation, EpisodicMemory, MemorySlot
from src.memory.session import resolve_session_id
from src.memory.source import chat_provenance, exchange_text
from src.memory.tokens import count_messages as count_tokens_messages
from src.memory.usage import evidence_after_eviction, record_graph_access
from src.model_registry.registry import (
    find_best_model,
    get_fallback_model,
    get_model_context_window,
    load_registry,
)
from src.model_registry.runtime_probe import log_window_truth, serving_window, where_it_runs
from src.retrieval.timescope import detect_timescope, to_scope_dict
from src.services import attachments, chat_memory, providers
from src.services.scoping import resolve_retrieval_scope

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
logger = structlog.get_logger("ice.api")
classifier: Optional[PyTorchClassifier] = None
core: Optional[ICECore] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager – the maintenance core (C7) + its classifier."""
    global classifier, core
    logger.info("Loading classifier...")
    core = create_core()
    # E0/G13: the classifier lives on the core (one process, one model load —
    # retrieval_svc reaches it via get_core()); touch it eagerly so the load
    # still happens at boot, not on the first request.
    classifier = core.classifier
    logger.info("Classifier loaded. ICE Proxy ready.")
    async with agents.doors_open():
        yield
    await core.stop()


app = FastAPI(
    title="ICE Proxy",
    description="Infinite Context Engine — OpenAI-compatible memory middleware",
    version="1.0.0",
    lifespan=lifespan,
)



@app.middleware("http")
async def only_this_computer(request: Request, call_next):
    """No other website may use this server through the person's own browser: neither under a name of its own, nor from its pages."""
    host = request.headers.get("host", "")
    names = {n.strip() for n in settings.allowed_hosts.split(",")}
    origin = request.headers.get("origin")
    if "*" not in names and re.sub(r":\d+$", "", host) not in names:
        return JSONResponse({"error": "ICE does not answer to this address (allowed_hosts)."}, status_code=403)
    if origin and origin.split("://", 1)[-1] != host:
        return JSONResponse({"error": "ICE does not take requests from other websites."}, status_code=403)
    return await call_next(request)


app.include_router(app_router.router)
app.include_router(chats.router)
app.include_router(commands.router)
app.include_router(facts.router)
app.include_router(graph.router)
app.include_router(memory_slots.router)
app.include_router(projects.router)
app.include_router(providers_router.router)
app.include_router(topics_router.router)
app.include_router(user_control.router)
app.router.routes.extend(agents.routes)          # /mcp, for coding agents


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/doctor")
def doctor():
    """What works and what is missing, each with what to do about it."""
    from src.services.doctor import check
    return check()


@app.get("/v1/models")
def models(db: Session = Depends(get_db)):
    listed = client_chat.model_list(load_registry()["models"], settings.default_fallback_model)
    listed["data"] += providers.model_entries(db)
    return listed


@app.get("/", include_in_schema=False)
def page():
    """The plain chat page. It uses only the addresses any app can use."""
    return FileResponse(PAGE)


def _salvage_content(line: str) -> Optional[str]:
    """Recover `delta.content` from an SSE line whose JSON object never closed.

    G5. The realistic truncation is a stream cut mid-write: the object is
    missing its closing braces but the content STRING is intact. `json.loads`
    rejects the whole line and the token is lost; `raw_decode` starting at the
    opening quote reads that string and stops, ignoring the missing tail.

    Returns None when the string itself is cut — that content genuinely is not
    recoverable, and the caller counts it rather than inventing a value.
    """
    i = line.find('"content"')
    if i == -1:
        return None
    j = line.find(":", i + len('"content"'))
    if j == -1:
        return None
    k = j + 1
    while k < len(line) and line[k] in " \t":
        k += 1
    if k >= len(line) or line[k] != '"':
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(line[k:])
    except ValueError:
        return None
    return value if isinstance(value, str) else None


def _parse_sse_text(full_raw_stream: str) -> tuple[str, dict]:
    """Assistant text out of an SSE stream, plus what it cost to get there.

    G5. This loop used to end in a bare `except (...): continue`, so a line
    that failed to parse vanished with no log, no counter, and a short
    `raw_text` that looked exactly like a short answer. Every dropped line is
    now counted and reported to the caller, which logs at WARNING — a fallback
    that cannot be observed is an outage wearing resilience as a costume.
    """
    fragments: list[str] = []
    stats = {"lines": 0, "parsed": 0, "no_content": 0, "salvaged": 0,
             "dropped": 0}

    for line in full_raw_stream.split("\n"):
        line = line.strip()
        if not line or not line.startswith("data:"):
            continue
        if line == "data: [DONE]":
            continue
        stats["lines"] += 1
        payload = line[5:].strip()

        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            # Only a line that will not PARSE is damage. Try to rescue it.
            salvaged = _salvage_content(payload)
            if salvaged is not None:
                fragments.append(salvaged)
                stats["salvaged"] += 1
            else:
                stats["dropped"] += 1
            continue

        # It parsed. Absence of a content delta is normal, NOT damage: the
        # terminal usage chunk carries `"choices": []`, and role-only and
        # finish_reason chunks carry no text either. Counting those as damage
        # made the warning fire on every healthy stream — measured on a live
        # 14-line qwen3:4b turn, 13 parsed and 1 "dropped", the usage chunk.
        # A warning that fires 100% of the time trains everyone to ignore it,
        # which is the failure this logging exists to prevent.
        try:
            content = data["choices"][0]["delta"].get("content", "")
        except (KeyError, IndexError, TypeError):
            content = ""
        if content:
            fragments.append(content)
            stats["parsed"] += 1
        else:
            stats["no_content"] += 1

    return "".join(fragments), stats


def _extract_usage(full_raw_stream: str) -> Optional[dict]:
    """Pull the trailing usage chunk out of an SSE stream, if the server sent
    one. Returns None when it did not — which is itself worth logging, because
    a serving stack that ignores `stream_options` leaves the prediction
    unverifiable and the safety margin is all that stands behind it."""
    for line in reversed(full_raw_stream.split("\n")):
        line = line.strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        try:
            data = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            continue
        if isinstance(data.get("usage"), dict):
            return data["usage"]
    return None


async def store_turn_async(
    correlation_id: str,
    user_message: str,
    conversation_id: uuid.UUID,
    topic_tags: list,
    intent_tags: list,
    context_reliance: str,
    raw_stream_segments: list[list[str]],
    model_used: str = "",
    is_private: bool = False,
    predicted_prompt_tokens: int = 0,
    generation_state: Optional[dict] = None,
    memories: Optional[list] = None,
    files: Optional[list] = None,
):
    """Async post-flight task.

    Assembles streaming fragments, parses clean SSE text, calculates embeddings
    via thread pool offloading, and commits write-once transactions.
    """
    log = logger.bind(correlation_id=correlation_id)
    if generation_state is not None:
        model_used = generation_state.get("model_used", model_used)
        predicted_prompt_tokens = generation_state.get("prompt_tokens", predicted_prompt_tokens)
    stopped = generation_state is not None and generation_state.get("stopped")
    if generation_state is not None and not generation_state.get("complete") and not stopped:
        log.warning("turn_not_stored_incomplete_generation", model=model_used)
        return

    # 1. Join raw fragments FIRST to repair broken line boundaries from socket
    #    splits — but only WITHIN one upstream stream. G5: a turn can involve
    #    two of them (primary, then the fallback model after a timeout), and
    #    they used to share one flat chunk list. The primary almost always dies
    #    mid-line, so its trailing partial got concatenated onto the fallback's
    #    first line, producing ONE corrupt line that the parser then dropped in
    #    silence — losing content from both models that the user had already
    #    watched appear on screen. Joining segments with a newline keeps a
    #    truncated tail on its own line, where it can hurt only itself.
    full_raw_stream = "\n".join("".join(seg) for seg in raw_stream_segments)

    # C16: reconcile the prediction against the server's own count. This is
    # the only place ICE can learn whether its ruler is right — the embedder's
    # tokenizer is not the generation model's, and the whole token-efficiency
    # claim rests on the difference being small. Logged, never enforced.
    usage = _extract_usage(full_raw_stream)
    if predicted_prompt_tokens and usage and usage.get("prompt_tokens"):
        actual = usage["prompt_tokens"]
        log.info("token_prediction_reconciled",
                 predicted=predicted_prompt_tokens, actual=actual,
                 ratio=round(predicted_prompt_tokens / max(1, actual), 4),
                 model=model_used)
        # Ollama 0.32.13 cuts an oversized prompt silently on BOTH doors
        # (measured 2026-10-15; G32's typed 400 was a 0.30.7 result). The
        # answer has already streamed, so this cannot refuse — it must say so.
        if actual < predicted_prompt_tokens * 0.7:
            log.warning("foreground_input_truncated", predicted=predicted_prompt_tokens,
                        actual=actual, model=model_used,
                        reason="the server read far less prompt than was sent")
    elif predicted_prompt_tokens and settings.token_usage_reconciliation:
        # A serving stack that ignores stream_options leaves the prediction
        # unverifiable — say so rather than assuming it was fine.
        log.info("token_usage_unavailable", predicted=predicted_prompt_tokens,
                 model=model_used)

    full_assistant_text, sse_stats = _parse_sse_text(full_raw_stream)
    if not full_assistant_text.strip():
        log.warning("turn_not_stored_empty_generation", model=model_used, stopped=bool(stopped))
        return
    if stopped:
        log.info("stopped_answer_kept", model=model_used, characters=len(full_assistant_text))

    # G5: say so, every time. A dropped line means `raw_text` is short by
    # however much the model had already generated, and every triplet, summary
    # and embedding derived from it is degraded with nothing else marking it.
    if sse_stats["dropped"] or sse_stats["salvaged"]:
        log.warning("sse_stream_damaged",
                    reason="unparseable SSE lines in the completed stream",
                    segments=len(raw_stream_segments), model=model_used,
                    **sse_stats)
    if len(raw_stream_segments) > 1:
        # The user saw both models' output, so both are stored — but a turn
        # whose answer is spliced from a timed-out model plus its replacement
        # is not a clean training/extraction signal, and nothing downstream
        # can tell from the text alone.
        log.warning("turn_spans_multiple_models", segments=len(raw_stream_segments),
                    final_model=model_used)

    await store_exchange(correlation_id, user_message, full_assistant_text, conversation_id, topic_tags, intent_tags, context_reliance,
                         model_used, is_private, memories, files)


def exchange_key(correlation_id: str, user_message: str) -> str:
    return hashlib.sha256(f"{correlation_id}:{user_message}".encode("utf-8")).hexdigest()


def exchange_id(key: str) -> uuid.UUID:
    """The id an exchange will have, known before it is kept: an app gets it with the answer, to rate it or bookmark it."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"ice-exchange:{key}")


async def store_exchange(correlation_id: str, user_message: str, full_assistant_text: str, conversation_id: uuid.UUID, topic_tags: list,
                         intent_tags: list, context_reliance: str, model_used: str = "", is_private: bool = False,
                         memories: Optional[list] = None, files: Optional[list] = None) -> Optional[str]:
    """Keep one finished exchange and queue what is learned from it. Its id, or None when it could not be kept (said in the log)."""
    log = logger.bind(correlation_id=correlation_id)

    # What its files show is written into it now when that is known already, and otherwise before anything is learned from it (attachments.learn).
    files = files or []
    seen = attachments.as_text([f for f in files if f.says or f.kind == "document"])

    # 2. Offload CPU-heavy tensor tasks to avoid event loop starvation
    embedding = await asyncio.to_thread(
        classifier.embedder.encode, "\n".join(filter(None, [user_message, seen])), convert_to_tensor=False
    )
    embedding_list = (
        embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
    )

    # 3. Establish deterministic idempotency boundaries
    idempotency_key = exchange_key(correlation_id, user_message)

    write_db = SessionLocal()

    def keep():
        # C6: session identity — same sitting while the silence stays within
        # session_gap_minutes; a longer gap opens a new session.
        now = datetime.now(timezone.utc)
        session_id, session_started, gap_seconds = resolve_session_id(
            write_db, conversation_id, now, settings.session_gap_minutes
        )
        if session_started:
            log.info("session_started", session_id=str(session_id),
                     conversation_id=str(conversation_id))

        turn = EpisodicMemory(
            conversation_id=conversation_id,
            batch_id=uuid.uuid4(),
            session_id=session_id,
            is_private=is_private,
            timestamp=now,
            topic_tags=topic_tags,
            intent_tags=intent_tags,
            context_reliance=context_reliance,
            entropy_score=None,          # set by Post‑Flight Evaluator
            lossless_flag=None,          # NULL = not yet evaluated
            raw_text=exchange_text(user_message, full_assistant_text, seen),
            source_spans=chat_provenance(user_message, full_assistant_text, seen),
            memories_used=memories or None,
            summary_text=None,
            embedding=embedding_list,
            decay_score=1.0,
            idempotency_key=idempotency_key,
            id=exchange_id(idempotency_key),
        )
        write_db.add(turn)
        attachments.keep(write_db, turn, files)
        write_db.commit()
        log.info("turn_stored", episodic_id=str(turn.id), session_id=str(session_id))
        return str(turn.id), str(turn.batch_id), session_started, gap_seconds

    try:
        message_id, batch_id, session_started, gap_seconds = await asyncio.to_thread(keep)

        # C7: in-process dispatch (the celery .delay + jsonl-buffer fallback
        # and the redis publish died with the broker — an in-process enqueue's
        # only failure mode is the app being down, in which case the turn
        # wasn't stored either; idempotency keys remain the at-least-once
        # guard). E7: runtime may be absent (create_core(start_runtime=False)
        # in tests) — a lease-deferred core still has a standby runtime that
        # runs this process's event jobs.
        if core is not None and core.runtime is not None:
            core.runtime.enqueue(
                "post_flight",
                batch_id=batch_id,
                prompt=user_message,
                response=full_assistant_text,
                conversation_id=str(conversation_id),
                model_used=model_used,
            )
            core.runtime.enqueue("said_not_true", message_id=message_id)
            if session_started:
                # The "new sitting" work-unit: cluster freshening + an
                # immediate overdue pass (decay catch-up rides the ledger).
                core.runtime.notify_work_unit(
                    "session_gap",
                    conversation_id=str(conversation_id),
                    gap_seconds=gap_seconds,
                )
        else:
            # Only reachable when store_turn_async is driven outside the app
            # lifespan (standalone tests) — surface it, never swallow it.
            log.error("maintenance_core_not_started_post_flight_skipped",
                      batch_id=batch_id)
        return message_id

    except Exception as exc:
        await asyncio.to_thread(write_db.rollback)
        # SQL/provider exception text can include raw prompt parameters.
        log.error("failed_to_store_turn", error_type=type(exc).__name__)
        return None
    finally:
        write_db.close()


_writing = 0                                       # answers now being written by this computer's own Ollama
_loading: set = set()


def sse_event(event_type: str, data: dict) -> str:
    """Build a properly formatted SSE event string."""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    return await chat_turn(request, background_tasks, db)


async def chat_turn(request, background_tasks, db, only_memory: bool = False):
    """One message: what ICE remembers for it, then the answer. *only_memory*: the memory alone, found in exactly the same way, for an
    app whose own agent answers (`POST /memory/recall`). From its arrival on, background work leaves the graphics card to it."""
    runtime = core.runtime if core is not None else None
    if runtime is None:
        return await _chat_turn(request, background_tasks, db, only_memory)
    runtime.message_arrived()
    try:
        return await _chat_turn(request, background_tasks, db, only_memory)
    finally:
        runtime.message_prepared()


async def _chat_turn(request, background_tasks, db, only_memory):
    body = await request.json()
    asked = client_chat.read(body.get("messages"))
    messages, user_message = asked.messages, asked.message
    model_name = body.get("model", "default")
    streamed = body.get("stream", False) is True
    with_events = request.headers.get("X-ICE-Events") == "1"

    correlation_id = str(uuid.uuid4())
    log = logger.bind(correlation_id=correlation_id)

    if not user_message:
        log.warning("No user message found in request")
        return JSONResponse(
            status_code=400,
            content={"error": "No user message found in the request."},
        )

    if not only_memory and client_chat.is_apps_own_job(request.headers, asked):
        log.info("apps_own_job", stored=False)
        return await pass_through(db, messages, model_name, streamed)

    with service_errors():
        files = await asyncio.to_thread(attachments.opened, asked.content)

    named = lambda value: value if isinstance(value, list) else [value] if value else []
    look_in, topics = named(body.get("look_in")), named(body.get("topics"))      # chats and topics the person named for this message
    with service_errors():
        look_in = await asyncio.to_thread(chat_memory.readable_chats, db, look_in) if look_in else []
        topics = await asyncio.to_thread(chat_memory.topics_named, db, topics) if topics else []

    # G26: conversation + scope must resolve BEFORE classification —
    # classify() reads conversation_id for its CL7 context prefix.
    becomes = exchange_id(exchange_key(correlation_id, user_message))
    with service_errors():
        conversation_id = await asyncio.to_thread(lambda: client_chat.resolve(db, request.headers, asked, None if only_memory else becomes, body.get("instead_of")).id)
    stop_asked = None if only_memory else stopping.answering(conversation_id)

    # ── Scope from conversation metadata ──
    # C6: built by the shared resolver (services/scoping.py), which the MCP
    # pull path uses too — this block and retrieval_svc's copy had already
    # drifted apart. Modes, precedence and the exclusion sets are documented
    # there; "auto" resolves to an empty dict → retrieval searches globally,
    # private turns excluded by the legs' is_private = FALSE invariant.
    conv_row = await asyncio.to_thread(db.query(Conversation).filter_by(id=conversation_id).first)
    scope = await asyncio.to_thread(resolve_retrieval_scope, db, conv_row, look_in, topics=topics)
    is_private_conversation = bool(conv_row and conv_row.memory_scope_type == "none")
    if (model_name == "ice-proxy" or "model" not in body) and settings.answer_model:
        model_name = settings.answer_model
    other = await asyncio.to_thread(providers.find, db, model_name)      # a model on another server, or None
    this_chat_only = is_private_conversation or (other is not None and not other.memories)
    if this_chat_only and not is_private_conversation and not (look_in or topics):
        scope = await asyncio.to_thread(resolve_retrieval_scope, db, conv_row, only_this_chat=True)

    # C11: deterministic slash commands — parsed AFTER conversation/scope
    # resolution (they need the conv row) and BEFORE classification (a
    # command must never burn pre-flight latency or reach the model as a
    # prompt; unknown /x gets a help hint, never silent fallthrough). Handled
    # commands stream a normal SSE completion and skip storage/post-flight
    # entirely — the chat_command journal is the record.
    if not only_memory and is_command(user_message):
        cmd_result = await asyncio.to_thread(
            try_handle, db,
            core.runtime if core is not None else None,
            conv_row, user_message, scope,
        )
        if cmd_result is not None and cmd_result["outcome"] == "send":       # /deeper: a question after all, to be looked for further
            user_message, body["deeper"] = cmd_result["send"], True
            await asyncio.to_thread(client_chat.becomes, db, conversation_id, asked, exchange_id(exchange_key(correlation_id, user_message)))
        elif cmd_result is not None:
            told = sse_event("command", {k: cmd_result[k] for k in ("command", "outcome", "ask", "opens")})
            return await respond([told, *command_sse_stream(cmd_result["text"])], "ice-commands", streamed, conversation_id, with_events)

    # CL7: classifier will fetch & truncate the last 3 turns internally
    result = await asyncio.to_thread(classifier.classify, user_message, conversation_id=str(conversation_id))

    # T2: deterministic temporal-intent detection (joint-gated on the
    # classification signals). A non-current TimeScope rides inside the scope
    # dict; every retrieval leg reads it from there.
    tscope = detect_timescope(
        user_message,
        p_ltm=getattr(result, "p_ltm", 0.0),
        p_temporal=getattr(result, "p_temporal", 0.0),
    )
    if tscope.mode != "current":
        log.info(
            "timescope_detected",
            mode=tscope.mode,
            axis=tscope.axis,
            t0=tscope.t0.isoformat() if tscope.t0 else None,
            t1=tscope.t1.isoformat() if tscope.t1 else None,
            matched=tscope.matched_text,
        )
    ts_dict = to_scope_dict(tscope)
    if ts_dict:
        scope["timescope"] = ts_dict
    # ── Session stickiness: prevent model switching on a single off-topic turn ──
    # C7 D9 (G8): state lives on the conversation row (sticky_model /
    # consecutive_shifts), not an in-memory dict; the previous turn's tags for
    # the shift-overlap check come from the latest episodic row (written
    # post-stream, so a rapid-fire message may compare against the turn
    # before — same fallback as a fresh dict entry had).
    prev_tags = await asyncio.to_thread(lambda: db.query(
        EpisodicMemory.topic_tags, EpisodicMemory.intent_tags,
        EpisodicMemory.timestamp,
    ).filter(said_in(db, conversation_id)).order_by(EpisodicMemory.timestamp.desc()).first())

    topic_overlap = set(result.topic_tags) & set(prev_tags.topic_tags or [] if prev_tags else [])
    intent_overlap = set(result.intent_tags) & set(prev_tags.intent_tags or [] if prev_tags else [])
    if topic_overlap or intent_overlap:
        conv_row.consecutive_shifts = 0
    else:
        conv_row.consecutive_shifts = (conv_row.consecutive_shifts or 0) + 1
    log.info(
        "classified",
        topic_tags=result.topic_tags,
        intent_tags=result.intent_tags,
        context_reliance=result.context_reliance,
        max_confidence=result.max_confidence,
    )

    if result.max_confidence < settings.confidence_fallback_threshold:
        log.info(
            "low_confidence_fallback",
            max_confidence=result.max_confidence,
            threshold=settings.confidence_fallback_threshold,
        )

    # ── Model selection via registry (with stickiness) ──
    # C16: selection happens BEFORE budgeting/retrieval so the context budget
    # can derive from the routed model's actual context window (the old design
    # assembled first and selected after — with two duplicated selection blocks,
    # the first silently overwritten, and a stray ollama_url override that
    # killed registry base_url routing entirely; all removed, G20).
    if other is not None:
        generation_base_url, local_ollama = other.url, other.native
    elif model_name == "ice-proxy":
        if conv_row.sticky_model and conv_row.consecutive_shifts < 3:
            model_name = conv_row.sticky_model
            model_base_url = None
            log.info("mini_moe_sticky", model=model_name, shifts=conv_row.consecutive_shifts)
        else:
            model_name, model_base_url = find_best_model(result.topic_tags, result.intent_tags)
            conv_row.sticky_model = model_name
            conv_row.consecutive_shifts = 0
            log.info("mini_moe_routing", selected_model=model_name,
                     topic_tags=result.topic_tags, intent_tags=result.intent_tags)
        generation_base_url = model_base_url or settings.ollama_base_url
        local_ollama = (model_base_url is None or
                        model_base_url.rstrip("/") == settings.ollama_base_url.rstrip("/"))
    else:
        if model_name == "default" and "model" not in body:
            model_name = get_fallback_model()
        generation_base_url = settings.ollama_base_url
        local_ollama = True
    await asyncio.to_thread(db.commit)  # persist the stickiness state (shift counter + sticky model)

    # Files: a picture goes to the model itself when it can see; everything else, and that picture for one that cannot, goes to it in words.
    pictures = [f for f in files if f.kind == "picture"]
    can_see = await asyncio.to_thread(sees, model_name, other) if pictures else None
    if files:
        with service_errors():
            told = "\n\n".join(filter(None, [user_message, await prepare_files(db, core, conversation_id, files, can_see)]))
    else:
        told = user_message
    shown = pictures if can_see is not False else []
    picture_room = sum(p.tokens for p in shown)

    # C16: total context budget from the window the SERVER actually allocated,
    # falling back to the registry's claim. Those two disagreed by 2x on a live
    # model — the registry said 64,000, the runner had allocated 32,768, and
    # the derived budget was 40,000, i.e. already over the real window before
    # a single token of answer. log_window_truth emits all four every request.
    registry_window = other.window if other else get_model_context_window(model_name)
    effective_window = registry_window
    if settings.context_use_serving_window and other is None:
        effective_window = await asyncio.to_thread(serving_window, model_name, registry_window)
    total_budget = derive_total_budget(effective_window, settings)
    if other is None:
        await asyncio.to_thread(log_window_truth, log, model_name, registry_window, total_budget)
        if local_ollama and not only_memory:
            loading = asyncio.create_task(load_ahead(model_name, effective_window))
            _loading.add(loading)                  # asyncio itself keeps no hold of a task
            loading.add_done_callback(_loading.discard)

    # C16: the user's own message is part of the arithmetic now. It never was:
    # on the turn where someone pastes 10,000 words, ICE added its full memory
    # allowance ON TOP, which is precisely the case where stopping matters most.
    memory_budget = effective_memory_budget(
        total_budget, told,
        generation_reserve=settings.context_generation_reserve + picture_room,
        floor=settings.context_budget_floor)
    if memory_budget < total_budget:
        log.info("budget_after_question", total=total_budget,
                 memory=memory_budget,
                 question_tokens=total_budget - memory_budget
                 - settings.context_generation_reserve - picture_room, picture_tokens=picture_room)
    total_budget = min(memory_budget, body["memory_tokens"]) if body.get("memory_tokens") else memory_budget

    # ── Retrieval & prompt assembly ──
    result.prompt = user_message
    memory_slots_list = []
    bookmarked_texts = []

    # B2: one principled, classifier-trusting decision replaces the old hard
    # overrides (turn_count>10 / conf<0.95 / creative / referential). Prefers
    # memory, never forces it. Weights are settings (re-tuned after B1).
    turn_count, total_tokens = await asyncio.to_thread(conversation_pressure, db, conversation_id)

    mem_decision = decide_memory_retrieval(
        result, turn_count=turn_count, total_tokens=total_tokens, settings=settings,
        recent_window_tokens=estimate_recent_window_tokens(turn_count, total_budget),
        timescope_mode=tscope.mode,
        coding_scope=bool(scope.get("project_id")),
    )
    if look_in or topics:                          # asked for by name: not the classifier's to refuse
        mem_decision.retrieve = True
    log.info("memory_decision", retrieve=mem_decision.retrieve, **mem_decision.breakdown)
    # ── Persistent memory + assembly run on EVERY turn ──
    # Memory slots (standing user memory) and bookmarks are user-level context,
    # not retrieval results — they must be injected even when B2 decides a
    # confident standalone turn needs no long-term retrieval. Only the retrieval
    # `fragments` are conditional (empty here when we didn't retrieve).
    bookmarked_texts = await asyncio.to_thread(
        bookmarked_turn_texts, db, conversation_id)

    memory_slots_list = await asyncio.to_thread(
        lambda: db.query(MemorySlot).filter_by(is_active=True).all()
    )
    if this_chat_only:                             # told nothing about the person but what is said in it
        memory_slots_list = [s for s in memory_slots_list if s.scope_tier == "conversation"]

    # E4 (D6): coding-scoped conversations get the project session-start
    # block, rendered only when this turn OPENS a sitting (rev 8: the latest
    # stored turn is older than the session gap, or absent).
    session_start_text = None
    constraints_text = None
    if scope.get("project_id"):
        from src.services import projects as projects_svc
        await asyncio.to_thread(projects_svc.documents_now, db, scope["project_id"])
        constraints_text = await asyncio.to_thread(
            lambda: projects_svc.chat_rules(db, scope["project_id"], classifier.embedder.encode(user_message, convert_to_tensor=False)))
        last_ts = prev_tags.timestamp if prev_tags else None
        new_sitting = last_ts is None or (
            datetime.now(timezone.utc) - last_ts
            > timedelta(minutes=settings.session_gap_minutes))
        if new_sitting:
            session_start_text = await asyncio.to_thread(
                projects_svc.chat_session_start, db, scope["project_id"],
                include_constraints=False, but_not=conversation_id)
            log.info("project_session_start",
                     project_id=scope["project_id"],
                     rendered=bool(session_start_text))

    def remember(session, slots, again=None):
        return prepare_memory_context(
            db=session, classifier=classifier, classification=result,
            conversation_id=conversation_id, user_message=told, scope=scope,
            turn_count=turn_count, total_tokens=total_tokens, total_budget=total_budget,
            serving_window=max(1, effective_window - picture_room) if effective_window else effective_window, base_retrieve=mem_decision.retrieve,
            memory_slots=slots, bookmarked_texts=bookmarked_texts,
            session_start_text=session_start_text, constraints_text=constraints_text, again=again)

    deeper = body.get("deeper")                    # the person or their agent asks for the wide search at once, maybe with words of its own
    deeper = None if not deeper else [] if deeper is True else [w for w in ([deeper] if isinstance(deeper, str) else deeper) if isinstance(w, str) and w.strip()][:look_again.SEARCHES]
    memory = await asyncio.to_thread(remember, db, memory_slots_list, deeper)
    prepared, fragments = memory.prepared, memory.fragments
    mem_decision.retrieve = memory.retrieve
    messages, ledger, plan = prepared.messages, prepared.ledger, prepared.removed
    prompt_tokens = count_tokens_messages(messages)
    if plan:
        log.warning("context_evicted", plan=plan, remaining_tokens=prompt_tokens,
                    window=effective_window)
    if not ledger.fits():
        log.warning("context_required_blocks_exceed_window", prompt_tokens=prompt_tokens,
                    window=effective_window)
        return JSONResponse(status_code=400, content={"error": {
            "message": "The current question and required context exceed the model context window.",
            "type": "invalid_request_error", "code": "context_length_exceeded"}})
    ledger.log(log)
    fragments = evidence_after_eviction(fragments, plan)
    episodic_frags = [f for f in fragments if f.source_type == "episodic"]
    procedural_frags = [f for f in fragments if f.source_type == "procedural"]
    await asyncio.to_thread(record_graph_access, db, fragments, stage="prompt_prepared")
    memories = await asyncio.to_thread(used_memories, db, fragments, user_message)
    search = about_the_search(memory, fragments)

    log.info("prompt_measured", prompt_tokens=prompt_tokens,
             total_budget=total_budget, model=model_name,
             fragments=len(fragments),
             episodic=len(episodic_frags), procedural=len(procedural_frags))

    log.info(
        "context_injection_complete",
        retrieved=mem_decision.retrieve,
        injected_fragments=len(fragments),
        active_slots=prepared.item_counts["slots"],
        bookmarked_count=prepared.item_counts["bookmarks"],
    )

    # The model may ask for one more look, unless this was it already, or the chat uses nothing but itself.
    may_look = settings.look_again_enabled and deeper is None and not this_chat_only
    to_send = messages if deeper is None else look_again.with_note(messages, look_again.looked(deeper))
    if only_memory:
        return JSONResponse({"conversation_id": str(conversation_id), "text": memory_text(messages, bool(fragments)), "memories": memories, "search": search,
                             "private": is_private_conversation})

    # (Model selection happens above, before budgeting/retrieval — C16.)

    # ── Streaming generation with fallback model ──
    # G5: ONE LIST PER UPSTREAM STREAM, never a single flat list. See the
    # joining note in store_turn_async — a shared list lets the primary's
    # truncated tail splice onto the fallback's first line.
    raw_stream_segments: list[list[str]] = []
    model_to_use = model_name
    generation_state = {"complete": False, "model_used": model_to_use}

    answers_where = other.where if other else await asyncio.to_thread(where_it_runs, model_name, generation_base_url)

    def with_earlier(given: list, tokens: int) -> list:
        """The pictures of this message, after those from before that belong to it. A model that cannot see gets none: it has them in words."""
        room = (effective_window or 16_000) - int(tokens * settings.token_count_safety_margin) - settings.context_generation_reserve - picture_room
        with SessionLocal() as session:
            before = attachments.earlier(session, conversation_id, given, room, this_chat_only) if can_see is not False else []
        return [*before, *pictures] if (before or pictures) and sees(model_name, other) is not False else []

    shown = await asyncio.to_thread(with_earlier, memories, prompt_tokens)

    this = {"conversation_id": str(conversation_id), "message_id": str(exchange_id(exchange_key(correlation_id, user_message)))}

    def look_wider(words: list) -> tuple:
        with SessionLocal() as session:            # the request's own session may be closed while an answer streams
            slots = session.query(MemorySlot).filter_by(is_active=True).all()
            found = remember(session, [s for s in slots if not this_chat_only or s.scope_tier == "conversation"], words)
            pieces = evidence_after_eviction(found.fragments, found.prepared.removed)
            record_graph_access(session, pieces, stage="prompt_prepared")
            return found.prepared.messages, used_memories(session, pieces, " ".join([user_message, *words])), about_the_search(found, pieces)

    think = body.get("think", False if body.get("reasoning_effort") == "none" else None)

    async def generate():
        global _writing
        nonlocal model_to_use, to_send, shown, told, messages, can_see

        async def forward(model: str, base_url: str, native: bool,
                          window: int | None, segment: list[str]):
            sent = other if other is not None and model == other.name else None
            request_spec = build_generation_request(
                sent.model if sent else model, attachments.with_pictures(to_send, shown), count_tokens_messages(to_send) + sum(p.tokens for p in shown), window, base_url, native,
                providers.headers(sent.key) if sent else None, sent is not None, think)
            generation_state["prompt_tokens"] = count_tokens_messages(to_send)
            timeout = httpx.Timeout(settings.foreground_read_timeout_seconds,
                                    connect=10.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", request_spec.url,
                                         json=request_spec.body,
                                         headers=request_spec.headers) as response:
                    async for chunk in stream_generation_response(
                            response, request_spec, generation_state):
                        segment.append(chunk)
                        yield chunk

        # SSE: classified
        yield sse_event("classified", {
            "topic_tags": result.topic_tags,
            "intent_tags": result.intent_tags,
            "context_reliance": result.context_reliance,
            "max_confidence": result.max_confidence,
        })

        # SSE: retrieval
        yield sse_event("retrieval", {
            "active_legs": list({f.source_type for f in fragments}),
            "tokens_injected": sum(f.token_count for f in fragments),
        })

        # SSE: context_ready
        yield sse_event("context_ready", {
            "fragments_count": len(fragments),
            "sources": {
                "codex": sum(1 for f in fragments if f.source_type == "codex"),
                "episodic": sum(1 for f in fragments if f.source_type == "episodic"),
                "procedural": sum(1 for f in fragments if f.source_type == "procedural"),
                "rag": sum(1 for f in fragments if f.source_type == "rag"),
            },
            "total_tokens": sum(f.token_count for f in fragments),
        })

        # SSE: the memories themselves, as the prompt holds them
        yield sse_event("memories", {**this, "memories": memories, "search": search})

        # SSE: generating
        yield sse_event("generating", {"model": model_to_use, "where": answers_where, "server": other.server if other else None})

        if local_ollama and _writing:              # Ollama writes one answer at a time unless it was told to write more
            yield sse_event("waiting", {"answers": _writing})

        # The outer try/finally guarantees
        # generation_finished fires even on a client disconnect mid-stream.
        # No yield may separate setting this flag from the protected try:
        # a disconnect during the initial status events has no generation.
        here = other is None or providers.where(other.url) == providers.HERE
        if core is not None and core.runtime is not None:
            core.runtime.generation_started(here)
        _writing += local_ollama
        try:
            try:
                primary_segment: list[str] = []
                raw_stream_segments.append(primary_segment)
                def answering():
                    return stopping.until_stopped(forward(model_to_use, generation_base_url, local_ollama, effective_window, primary_segment), stop_asked)

                async def asking():
                    nonlocal to_send, shown
                    wish = []
                    if may_look:
                        to_send = look_again.offered(messages)
                    async for chunk in look_again.answer_or_wish(answering(), wish, user_message) if may_look else answering():
                        yield chunk
                    if wish and not stop_asked.is_set():
                        primary_segment.clear()        # the wish is not part of the answer
                        yield sse_event("looking_again", {"for": wish})
                        wider, found, about = await asyncio.to_thread(look_wider, wish)
                        log.info("looked_again", searches=len(wish), found=about["found"], given=about["given"])
                        memories[:] = found            # what is kept beside the answer
                        yield sse_event("memories", {**this, "memories": found, "search": {**about, "again_for": wish}})
                        shown = await asyncio.to_thread(with_earlier, found, count_tokens_messages(wider))
                        to_send = look_again.with_note(wider, look_again.looked(wish))
                        async for chunk in answering():
                            yield chunk

                try:
                    async for chunk in asking():
                        yield chunk
                except UpstreamGenerationError as e:
                    if not shown or primary_segment or (other is None or other.native) or e.status_code not in (400, 404, 415, 422, 500, 501):      # Ollama's OpenAI address says 500 to a picture
                        raise
                    log.warning("pictures_refused", model=model_to_use, status=e.status_code)
                    yield sse_event("reading_files", {"names": [p.name for p in pictures]})
                    shown, can_see = [], False
                    if pictures:
                        in_words = await prepare_files(None, core, conversation_id, pictures, False)
                        told = "\n\n".join([told, in_words])
                        messages = [*messages[:-1], {**messages[-1], "content": messages[-1]["content"] + "\n\n" + in_words}]
                    to_send = messages if deeper is None else look_again.with_note(messages, look_again.looked(deeper))
                    async for chunk in asking():
                        yield chunk
                    blind.add((other.url, other.model))      # with words it answered: that model takes no pictures there, and gets words from here on
            except (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
                if other is not None:              # the person chose it: another model does not answer in its name
                    log.warning("provider_timeout", model=model_to_use, error_type=type(e).__name__)
                    yield sse_event("degraded", {"reason": "provider_timeout", "message": providers.why(other.server, 0, "it took too long")})
                    return
                log.warning("primary_model_timeout", model=model_to_use,
                            error_type=type(e).__name__)
                yield sse_event("degraded", {"reason": "primary_model_timeout", "fallback": get_fallback_model()})
                model_to_use = get_fallback_model()
                generation_state["model_used"] = model_to_use
                to_send = messages
                if shown and not await asyncio.to_thread(sees, model_to_use, None):
                    shown = []
                    to_send = look_again.with_note(messages, "\n\nA picture came with this message that you cannot see. Say so, and answer what you can without it.")
                yield sse_event("generating", {"model": model_to_use})
                fallback_segment: list[str] = []
                raw_stream_segments.append(fallback_segment)
                try:
                    fallback_window = await asyncio.to_thread(
                        serving_window, model_to_use,
                        get_model_context_window(model_to_use))
                    async for chunk in stopping.until_stopped(
                            forward(model_to_use, settings.ollama_base_url, True,
                                    fallback_window, fallback_segment), stop_asked):
                        yield chunk
                except Exception as fallback_error:
                    log.error("fallback_streaming_failed", model=model_to_use,
                              error_type=type(fallback_error).__name__)
                    yield sse_event("degraded", {"reason": "fallback_streaming_error"})
            except UpstreamGenerationError as e:
                log.error("upstream_generation_failed", model=model_to_use,
                          reason=e.reason, status=e.status_code,
                          prompt_tokens=e.prompt_tokens,
                          context_tokens=e.context_tokens)
                yield sse_event("degraded", {
                    "reason": e.reason, "status": e.status_code,
                    **({"message": providers.why(other.server, e.status_code, e.reason)} if other else {}),
                    "prompt_tokens": e.prompt_tokens,
                    "context_tokens": e.context_tokens,
                })
            except Exception as e:
                # G5: this told the CLIENT and not the logs, so a generation
                # that died server-side left a short turn in the store and no
                # record of why.
                log.error("streaming_failed", model=model_to_use,
                          error_type=type(e).__name__)
                yield sse_event("degraded", {"reason": "streaming_error",
                                             **({"message": providers.why(other.server, 0, "it cannot be reached")} if other else {})})
            if stop_asked.is_set() and not generation_state["complete"]:
                generation_state["stopped"] = True
                yield "data: [DONE]\n\n"
            if generation_state["complete"]:       # before the app sees the end: its own jobs about this exchange come next
                client_chat.ended(asked.message, _parse_sse_text("\n".join("".join(x) for x in raw_stream_segments))[0])
        except (asyncio.CancelledError, GeneratorExit):        # the app closed the connection
            generation_state["stopped"] = not generation_state["complete"]
            raise
        finally:
            _writing -= local_ollama
            stopping.finished(conversation_id, stop_asked)
            if core is not None and core.runtime is not None:
                core.runtime.generation_finished(here)

    # Enqueue post‑flight storage (via BackgroundTasks, which runs after response)
    background_tasks.add_task(
        store_turn_async,
        correlation_id=correlation_id,
        user_message=user_message,
        conversation_id=conversation_id,
        topic_tags=result.topic_tags,
        intent_tags=result.intent_tags,
        context_reliance=result.context_reliance,
        raw_stream_segments=raw_stream_segments,
        model_used=model_to_use,
        is_private=is_private_conversation,
        predicted_prompt_tokens=prompt_tokens,
        generation_state=generation_state,
        memories=memories,
        files=files,
    )
    return await respond(generate(), model_to_use, streamed, conversation_id, with_events)


class ForMessage(BaseModel):
    conversation_id: str = Field(min_length=1)
    message: str = Field(min_length=1, pattern=r"\S")
    model: Optional[str] = None                         # the model that will answer, when ICE knows it: it sets how much fits
    memory_tokens: Optional[int] = Field(None, ge=500)  # at most this much, when it is another model
    deeper: Union[bool, list[str]] = False              # look wider than usual, with these further searches if any: for when the first memory did not hold it
    look_in: Optional[list[str]] = None                 # chats the person named for this message: only those, and this one, are searched
    topics: Optional[list[str]] = None                  # topics named for it, the same way; with chats named too, what is in either


class Finished(BaseModel):
    conversation_id: str = Field(min_length=1)
    id: str = Field(min_length=1)                       # the app's own id of this exchange: sent again, it is kept once
    message: str = Field(min_length=1, pattern=r"\S")
    answer: str = Field(min_length=1, pattern=r"\S")
    model: str = ""
    files: list[dict] = []                              # pictures and sound the person sent with it, as parts of a chat message ({"type": "image", "name", "mimeType", "data"})
    memories: Optional[list[dict]] = None               # as /memory/recall gave them, to show beside the answer later


class _Message:
    """One message as the chat address receives it."""

    def __init__(self, asked: ForMessage):
        self.headers = {"X-ICE-Conversation-ID": asked.conversation_id}
        self.body = {"model": asked.model or settings.answer_model or get_fallback_model(), "memory_tokens": asked.memory_tokens, "look_in": asked.look_in, "topics": asked.topics, "deeper": asked.deeper,
                     "messages": [{"role": "user", "content": asked.message}]}

    async def json(self):
        return self.body


@app.post("/memory/recall")
async def recall_for_message(asked: ForMessage, db: Session = Depends(get_db)):
    """What ICE would give its own answer for this message, for an app whose own agent answers. The chat's own last messages are not in it:
    the agent has them. No exchange is kept until /memory/keep."""
    return await chat_turn(_Message(asked), None, db, only_memory=True)


@app.post("/memory/keep")
async def keep_exchange(done: Finished, db: Session = Depends(get_db)):
    """Keep an exchange another agent answered: what the person wrote and the final answer. What its tools read is not sent here, and so
    never becomes something the person said."""
    if core is not None and core.runtime is not None:
        core.runtime.note_user_activity()
    asked = client_chat.read([{"role": "user", "content": done.message}])

    def chat():
        found = client_chat.resolve(db, {"X-ICE-Conversation-ID": done.conversation_id}, asked)
        return found.id, found.memory_scope_type == "none"
    chat_id, private = await asyncio.to_thread(chat)
    own_id = f"{chat_id}:{done.id}"
    kept = await asyncio.to_thread(db.query(EpisodicMemory.id).filter_by(idempotency_key=exchange_key(own_id, asked.message)).first)
    if kept:
        return {"id": str(kept.id), "already_kept": True}
    with service_errors():
        files = [f for f in await asyncio.to_thread(attachments.opened, done.files) if f.kind != "document"]
    result = await asyncio.to_thread(classifier.classify, asked.message, conversation_id=str(chat_id))
    stored = await store_exchange(own_id, asked.message, done.answer.strip(), chat_id, result.topic_tags, result.intent_tags, result.context_reliance,
                                  done.model, private, done.memories, files)
    if stored is None:
        return JSONResponse({"error": "The exchange could not be kept; send it again."}, status_code=503)
    client_chat.ended(asked.message, done.answer)
    return {"id": stored, "already_kept": False}


class AgentEvent(BaseModel):
    """What Claude Code and Codex hand to a hook, and ICE's extensions in OpenCode and Pi send in the same form, as far as ICE needs it."""
    hook_event_name: str
    session_id: str = Field(min_length=1)
    prompt: str = ""
    last_assistant_message: Optional[str] = None
    turn_id: str = ""                                   # Codex's name for one exchange
    prompt_id: str = ""                                 # Claude Code's
    model: Union[str, dict, None] = None


@app.post("/agents/event")
async def agent_event(event: AgentEvent, request: Request, after: BackgroundTasks):
    """A coding agent's own hook (`ice connect` sets it up): the person's message is remembered until the agent has finished, then the exchange is kept.
    Answered at once and with nothing: the agent never waits for ICE, and nothing of ICE's gets into its work."""
    if event.hook_event_name == "UserPromptSubmit":
        agent_sessions.said(event.session_id, event.prompt)
    elif event.hook_event_name == "Stop" and (answer := (event.last_assistant_message or "").strip()):
        if message := agent_sessions.answered(event.session_id):
            after.add_task(_keep_session, event, message, answer, agent_sessions.repository_of(request.headers.get("X-ICE-Repository", "")))
    return {}


async def _keep_session(event: AgentEvent, message: str, answer: str, repository: str):
    own_id = event.turn_id or event.prompt_id or hashlib.sha256(f"{message}\0{answer}".encode()).hexdigest()[:32]

    def place():
        with SessionLocal() as db:
            return agent_sessions.place(db, event.session_id, repository) is not None
    if not await asyncio.to_thread(place):
        return
    with SessionLocal() as db:
        kept = await keep_exchange(Finished(conversation_id=event.session_id, id=own_id, message=message, answer=answer,
                                            model=event.model if isinstance(event.model, str) else ""), db)
    if isinstance(kept, JSONResponse):
        logger.warning("agent_exchange_not_kept", session=event.session_id)


async def respond(chunks, model: str, streamed: bool, conversation_id=None, with_events: bool = False):
    """The answer as the app asked for it: a stream, or one JSON object. ICE's own events go only to an app that asks for them."""
    headers = {} if conversation_id is None else {"X-ICE-Conversation-ID": str(conversation_id)}
    if not streamed:
        answer = await collect(chunks, model)
        return JSONResponse(answer, status_code=502 if "error" in answer else 200, headers=headers)
    return StreamingResponse(chunks if with_events else only_the_answer(chunks), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "Connection": "keep-alive", **headers})


async def pass_through(db: Session, messages: list, model: str, streamed: bool):
    """An app's own small job, straight to the model: no memory in, nothing stored."""
    if model in ("ice-proxy", "default"):
        model = settings.answer_model or get_fallback_model()
    other = await asyncio.to_thread(providers.find, db, model)
    window = other.window if other else await asyncio.to_thread(serving_window, model, get_model_context_window(model))

    async def chunks():
        spec = build_generation_request(other.model if other else model, messages, count_tokens_messages(messages), window,
                                        other.url if other else settings.ollama_base_url, other is None or other.native,
                                        providers.headers(other.key) if other else None, other is not None)
        timeout = httpx.Timeout(settings.foreground_read_timeout_seconds, connect=10.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client, client.stream("POST", spec.url, json=spec.body, headers=spec.headers) as response:
                async for chunk in stream_generation_response(response, spec, {}):
                    yield chunk
        except (httpx.HTTPError, UpstreamGenerationError) as e:
            logger.error("apps_own_job_failed", model=model, error_type=type(e).__name__)
            yield sse_event("degraded", {"reason": getattr(e, "reason", "model_unreachable")})
    return await respond(chunks(), model, streamed)
