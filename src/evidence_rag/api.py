from __future__ import annotations

import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .rag import Answer, answer_question, clean_heading

logger = logging.getLogger("evidence_rag")
state: dict[str, Any] = {}
CITATION_MARK = re.compile(r"\u3010(\d+)[^\u3011]*\u3011")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: Literal["naive", "agent"] = "agent"


class Source(BaseModel):
    source: str
    heading: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    mode: str
    sources: list[Source]
    trace: list[str]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int


def display_text(text: str) -> str:
    """Normalise citations to [1] and replace odd Unicode spaces and hyphens."""
    return CITATION_MARK.sub(r"[\1]", text).replace("\u202f", " ").replace("\u2011", "-")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from .agent import build_agent
    from .embedder import Embedder
    from .index import VectorIndex
    from .llm import DEFAULT_MODEL, CachedLLM, GroqLLM

    index = VectorIndex.load(Path(os.environ.get("EVIDENCE_RAG_INDEX", "data/index")))
    encoder = Embedder(index.model_name)
    llm = CachedLLM(GroqLLM())
    answer_model = os.environ.get("EVIDENCE_RAG_MODEL", DEFAULT_MODEL)
    grader_model = os.environ.get("EVIDENCE_RAG_GRADER_MODEL", "openai/gpt-oss-20b")
    state["naive"] = lambda q: answer_question(q, index, encoder, llm, answer_model)
    state["agent"] = build_agent(index, encoder, llm, answer_model, grader_model)
    state["chunks"] = len(index.chunks)
    yield
    state.clear()


app = FastAPI(title="evidence-rag", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "chunks": state.get("chunks", 0)}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    ask_fn = state.get(request.mode)
    if ask_fn is None:
        raise HTTPException(status_code=503, detail="models are not loaded")
    try:
        answer: Answer = ask_fn(request.question)
    except RuntimeError as error:
        logger.warning("LLM provider error: %s", error)
        raise HTTPException(status_code=502, detail="LLM provider error") from error
    sources: list[Source] = []
    for chunk in answer.cited:
        item = Source(source=chunk.source, heading=clean_heading(chunk.heading))
        if item not in sources:
            sources.append(item)
    return AskResponse(
        answer=display_text(answer.text),
        refused=answer.refused,
        mode=request.mode,
        sources=sources,
        trace=answer.trace,
        llm_calls=answer.llm_calls,
        prompt_tokens=answer.usage.prompt_tokens,
        completion_tokens=answer.usage.completion_tokens,
    )
