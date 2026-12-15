from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from groq import AsyncGroq
from pydantic import BaseModel

from app.config import settings
from app.rag import build_system_prompt, load_index, retrieve_chunks

app = FastAPI(
    title="Azka Portfolio RAG API",
    description="Hybrid-search RAG backend for Mohammad Azka's portfolio assistant.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_rate_buckets: dict[str, deque[float]] = {}
_rate_lock = threading.Lock()


def _check_rate_limit(client_id: str) -> bool:
    now = time.monotonic()
    window = settings.rate_limit_window_seconds

    with _rate_lock:
        bucket = _rate_buckets.setdefault(client_id, deque())
        while bucket and now - bucket[0] > window:
            bucket.popleft()
        if len(bucket) >= settings.rate_limit_requests:
            return False
        bucket.append(now)
        return True


def _client_id(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class HealthResponse(BaseModel):
    status: str
    chunks: int
    index_ready: bool


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    try:
        bundle = load_index()
        return HealthResponse(
            status="ok",
            chunks=bundle.chunk_count,
            index_ready=True,
        )
    except Exception:
        return HealthResponse(status="degraded", chunks=0, index_ready=False)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "name": "Azka Portfolio RAG API",
        "health": "/api/health",
        "chat": "POST /api/chat",
    }


@app.post("/api/chat")
async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    if not _check_rate_limit(_client_id(request)):
        raise HTTPException(
            status_code=429,
            detail="Too many messages. Please wait a moment and try again.",
        )

    if not payload.messages:
        raise HTTPException(status_code=422, detail="At least one message is required.")

    messages = payload.messages[-settings.max_history_messages :]

    cleaned: list[ChatMessage] = []
    for message in messages:
        content = message.content.strip()
        if not content:
            raise HTTPException(
                status_code=422, detail="Messages cannot be empty."
            )
        if message.role == "user" and len(content) > settings.max_message_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Each message must be at most {settings.max_message_chars} characters.",
            )
        # Assistant replies can legitimately be longer than a user question.
        # Trim older assistant turns before they are replayed to the model so a
        # long answer never blocks the next question.
        if message.role == "assistant" and len(content) > settings.max_message_chars:
            content = content[: settings.max_message_chars].rstrip()
        cleaned.append(ChatMessage(role=message.role, content=content))

    if sum(len(message.content) for message in cleaned) > settings.max_request_chars:
        raise HTTPException(
            status_code=422,
            detail="Conversation is too long. Please reset the chat and try again.",
        )

    if cleaned[-1].role != "user":
        raise HTTPException(
            status_code=422, detail="The last message must be from the user."
        )

    if not settings.groq_api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured on the backend.",
        )

    query = cleaned[-1].content
    try:
        chunks = await asyncio.to_thread(retrieve_chunks, query)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Portfolio knowledge base is unavailable: {exc}",
        ) from exc

    system_prompt = build_system_prompt(chunks)

    async def generate() -> AsyncIterator[str]:
        client = AsyncGroq(api_key=settings.groq_api_key)
        chat_messages = [
            {"role": "system", "content": system_prompt},
            *[
                {"role": message.role, "content": message.content}
                for message in cleaned
            ],
        ]

        try:
            stream = await client.chat.completions.create(
                model=settings.groq_model,
                messages=chat_messages,  # type: ignore[arg-type]
                temperature=0.4,
                reasoning_effort="low",
                stream=True,
            )

            async for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except asyncio.CancelledError:
            raise
        except Exception:
            yield (
                "\n\nSorry, I ran into an issue generating a response. "
                "Please try again or contact Azka directly at "
                "mohammadazkakhairurrahman@gmail.com."
            )
        finally:
            await client.close()

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
