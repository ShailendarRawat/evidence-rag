import operator
from dataclasses import replace
from typing import Annotated, TypedDict

from .chunker import Chunk
from .index import VectorIndex
from .llm import LLM, LLMResult
from .rag import REFUSAL, SYSTEM, Answer, QueryEncoder, build_prompt, make_answer

Hit = tuple[Chunk, float]

MIN_SCORE = 0.5  # below this on the first search, the question is out of scope
POOL_LIMIT = 6

GRADER_SYSTEM = (
    "You judge whether numbered documentation passages contain enough information to fully "
    "answer a question about FastAPI. Reply with exactly one line: SUFFICIENT, or "
    "INSUFFICIENT: <the specific information that is missing, in a few words>. "
    "Judge only from the passages."
)
REWRITE_SYSTEM = (
    "You write search queries for a documentation search engine. Given a question and what "
    "is missing from the current results, reply with ONE short search query (under 12 words) "
    "that would find the missing information. Reply with the query only."
)


class State(TypedDict, total=False):
    question: str
    query: str
    pool: list[Hit]
    sufficient: bool
    missing: str
    rewrites: int
    answer: Answer
    trace: Annotated[list[str], operator.add]
    calls: Annotated[list[LLMResult], operator.add]


def parse_grade(text: str) -> tuple[bool, str]:
    """Fail open: anything that is not a clear INSUFFICIENT counts as sufficient."""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if first.upper().startswith("INSUFFICIENT"):
        return False, first.split(":", 1)[1].strip() if ":" in first else ""
    return True, ""


def merge_pool(pool: list[Hit], hits: list[Hit], limit: int) -> list[Hit]:
    best: dict[str, Hit] = {}
    for chunk, score in [*pool, *hits]:
        if chunk.id not in best or score > best[chunk.id][1]:
            best[chunk.id] = (chunk, score)
    return sorted(best.values(), key=lambda hit: hit[1], reverse=True)[:limit]


def build_agent(
    index: VectorIndex,
    encoder: QueryEncoder,
    llm: LLM,
    answer_model: str,
    grader_model: str,
    k: int = 4,
    max_rewrites: int = 2,
):
    from langgraph.graph import END, START, StateGraph

    def retrieve(state: State) -> dict:
        hits = index.search(encoder.encode_query(state["query"]), k=k)
        best = hits[0][1] if hits else 0.0
        return {
            "pool": merge_pool(state.get("pool", []), hits, POOL_LIMIT),
            "trace": [f"retrieve {state['query']!r}: best score {best:.2f}"],
        }

    def after_retrieve(state: State) -> str:
        best = state["pool"][0][1] if state["pool"] else 0.0
        if state.get("rewrites", 0) == 0 and best < MIN_SCORE:
            return "refuse"
        return "grade"

    def grade(state: State) -> dict:
        prompt = build_prompt(state["question"], state["pool"])
        result = llm.complete(GRADER_SYSTEM, prompt, grader_model)
        sufficient, missing = parse_grade(result.text)
        verdict = "sufficient" if sufficient else f"insufficient ({missing})"
        return {
            "sufficient": sufficient,
            "missing": missing,
            "calls": [result],
            "trace": [f"grade: {verdict}"],
        }

    def after_grade(state: State) -> str:
        if state["sufficient"] or state.get("rewrites", 0) >= max_rewrites:
            return "generate"
        return "rewrite"

    def rewrite(state: State) -> dict:
        prompt = (
            f"Question: {state['question']}\nPrevious query: {state['query']}\n"
            f"Missing information: {state.get('missing') or 'unclear'}"
        )
        result = llm.complete(REWRITE_SYSTEM, prompt, grader_model)
        lines = [line.strip().strip('"') for line in result.text.splitlines() if line.strip()]
        query = lines[0][:200] if lines else state["question"]
        return {
            "query": query,
            "rewrites": state.get("rewrites", 0) + 1,
            "calls": [result],
            "trace": [f"rewrite -> {query!r}"],
        }

    def generate(state: State) -> dict:
        result = llm.complete(SYSTEM, build_prompt(state["question"], state["pool"]), answer_model)
        return {"answer": make_answer(state["question"], state["pool"], result), "calls": [result]}

    def refuse(state: State) -> dict:
        answer = make_answer(state["question"], state["pool"], LLMResult(text=REFUSAL))
        return {"answer": answer, "trace": ["refuse: nothing relevant in the docs"]}

    graph = StateGraph(State)
    for name, node in [
        ("retrieve", retrieve),
        ("grade", grade),
        ("rewrite", rewrite),
        ("generate", generate),
        ("refuse", refuse),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, {"grade": "grade", "refuse": "refuse"})
    graph.add_conditional_edges(
        "grade", after_grade, {"generate": "generate", "rewrite": "rewrite"}
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)
    app = graph.compile()

    def ask(question: str) -> Answer:
        final = app.invoke(
            {"question": question, "query": question, "pool": [], "rewrites": 0,
             "trace": [], "calls": []}
        )
        calls: list[LLMResult] = final["calls"]
        answer: Answer = final["answer"]
        usage = LLMResult(
            text=answer.text,
            prompt_tokens=sum(c.prompt_tokens for c in calls),
            completion_tokens=sum(c.completion_tokens for c in calls),
            cached=bool(calls) and all(c.cached for c in calls),
        )
        return replace(answer, usage=usage, trace=final["trace"], llm_calls=len(calls))

    return ask
