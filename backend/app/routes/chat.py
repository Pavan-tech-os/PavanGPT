"""Chat and raw-generation endpoints (with Server-Sent-Events streaming)."""
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.responses import StreamingResponse

from ai_model.inference.chat_format import STOP_SEQUENCES, ReplyCleaner, build_prompt_ids
from ai_model.inference.engine import GenerationParams
from app.schemas.chat import (SESSION_ID_PATTERN, ChatRequest, ChatResponse, GenerateRequest,
                              GenerateResponse)
from app.services.model_service import ModelBusyError

logger = logging.getLogger("pavangpt.chat")
router = APIRouter(prefix="/api")

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def client_key(request: Request) -> str:
    if request.app.state.settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request) -> None:
    allowed, retry_after = request.app.state.rate_limiter.check(client_key(request))
    if not allowed:
        raise HTTPException(429, "Too many requests. Please slow down.",
                            headers={"Retry-After": str(retry_after)})


def require_model(request: Request):
    service = request.app.state.model_service
    if not service.loaded:
        raise HTTPException(503, service.error or "The model is not loaded.")
    return service


def resolve_params(opts, settings) -> GenerationParams:
    """Merge request options with server defaults and enforce the server-side token limit."""
    pick = lambda value, default: default if value is None else value  # noqa: E731
    return GenerationParams(
        max_new_tokens=min(pick(opts.max_new_tokens, settings.default_max_new_tokens),
                           settings.max_new_tokens_limit),
        temperature=pick(opts.temperature, settings.default_temperature),
        top_k=pick(opts.top_k, settings.default_top_k),
        top_p=pick(opts.top_p, settings.default_top_p),
        repetition_penalty=pick(opts.repetition_penalty, settings.default_repetition_penalty),
    )


def prompt_budget(block_size: int, max_new_tokens: int) -> int:
    """Tokens available for the prompt; always leaves at least half the window for the prompt."""
    return max(block_size // 2, block_size - max_new_tokens)


@router.post("/chat")
def chat(req: ChatRequest, request: Request, _: None = Depends(rate_limit)):
    settings = request.app.state.settings
    store = request.app.state.sessions
    service = require_model(request)

    history = store.get(req.session_id)
    if not history and req.history:  # restore a session the server has forgotten
        history = [(t.role, t.content) for t in req.history][-settings.max_history_turns:]

    if req.regenerate:
        if history and history[-1][0] == "assistant":
            history.pop()
        if not history or history[-1][0] != "user":
            raise HTTPException(400, "There is no message to regenerate a reply for.")
        user_message = history.pop()[1]
    else:
        user_message = req.message.strip()
        if not user_message:
            raise HTTPException(400, "Message must not be empty.")
    if len(user_message) > settings.max_input_chars:
        raise HTTPException(413, f"Message is too long (maximum {settings.max_input_chars} characters).")

    params = resolve_params(req, settings)
    if settings.provider == "gemini":
        source = lambda: service.stream_chat(history, user_message, params)  # noqa: E731
    else:
        engine = service.engine
        prompt_ids = build_prompt_ids(engine.tokenizer, history, user_message,
                                      prompt_budget(engine.block_size, params.max_new_tokens))
        source = lambda: service.stream(prompt_ids, params, STOP_SEQUENCES)  # noqa: E731

    def run():
        """Yield (token_text, finish_reason, new_tokens) and persist the exchange when done."""
        cleaner, reply, reason, count = ReplyCleaner(), "", "error", 0
        try:
            for chunk in source():
                text = cleaner.feed(chunk.text)
                reply += text
                if chunk.finish_reason:
                    reason, count = chunk.finish_reason, chunk.new_tokens
                yield text, reason if chunk.finish_reason else None, count
        finally:
            # Always remember the user's message (and any partial reply, e.g. after Stop or an
            # error) so that "regenerate" later works on the right message.
            store.set(req.session_id, history + [("user", user_message), ("assistant", reply)])

    if req.stream:
        def events():
            full = ""
            try:
                for text, reason, count in run():
                    if text:
                        full += text
                        yield sse({"token": text})
                    if reason:
                        yield sse({"done": True, "reply": full, "finish_reason": reason, "new_tokens": count})
            except ModelBusyError as exc:
                yield sse({"error": str(exc)})
            except Exception:
                logger.exception("Streaming generation failed")
                yield sse({"error": "Generation failed. Please try again."})

        return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)

    reply, reason, count = "", "error", 0
    try:
        for text, finish, n in run():
            reply += text
            if finish:
                reason, count = finish, n
    except ModelBusyError as exc:
        raise HTTPException(503, str(exc), headers={"Retry-After": "5"})
    return ChatResponse(session_id=req.session_id, reply=reply, finish_reason=reason, new_tokens=count)


@router.post("/generate")
def generate(req: GenerateRequest, request: Request, _: None = Depends(rate_limit)):
    """Raw text continuation of a prompt (no chat template, no session)."""
    settings = request.app.state.settings
    service = require_model(request)
    if len(req.prompt) > settings.max_input_chars:
        raise HTTPException(413, f"Prompt is too long (maximum {settings.max_input_chars} characters).")
    params = resolve_params(req, settings)
    if settings.provider == "gemini":
        source = lambda: service.stream_chat([], req.prompt, params)  # noqa: E731
    else:
        engine = service.engine
        prompt_ids = engine.tokenizer.encode(req.prompt)[-prompt_budget(engine.block_size, params.max_new_tokens):]
        source = lambda: service.stream(prompt_ids, params)  # noqa: E731

    if req.stream:
        def events():
            try:
                for chunk in source():
                    if chunk.text:
                        yield sse({"token": chunk.text})
                    if chunk.finish_reason:
                        yield sse({"done": True, "finish_reason": chunk.finish_reason,
                                   "new_tokens": chunk.new_tokens})
            except ModelBusyError as exc:
                yield sse({"error": str(exc)})
            except Exception:
                logger.exception("Streaming generation failed")
                yield sse({"error": "Generation failed. Please try again."})

        return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)

    text, reason, count = "", "error", 0
    try:
        for chunk in source():
            text += chunk.text
            if chunk.finish_reason:
                reason, count = chunk.finish_reason, chunk.new_tokens
    except ModelBusyError as exc:
        raise HTTPException(503, str(exc), headers={"Retry-After": "5"})
    return GenerateResponse(text=text, finish_reason=reason, new_tokens=count)


@router.delete("/sessions/{session_id}")
def delete_session(request: Request, session_id: str = Path(pattern=SESSION_ID_PATTERN)):
    """Forget the server-side history of one conversation (used by Clear / Delete in the UI)."""
    removed = request.app.state.sessions.clear(session_id)
    return {"cleared": removed}
