# evidence-rag

![CI](https://github.com/ShailendarRawat/evidence-rag/actions/workflows/ci.yml/badge.svg)

Cited question answering over the FastAPI documentation, built to answer one
question honestly: **does an agentic loop actually beat plain RAG, and what does it cost?**

It contains a naive RAG baseline, a LangGraph agent (grade the evidence, rewrite the
query, retry, refuse when nothing relevant exists), a hand-written evaluation set, and
measured results for both systems. It runs on free tiers: local embeddings and the Groq
free plan.

## Results

28 hand-written questions: 22 answerable, 6 unanswerable (the correct behaviour is to refuse).

| | naive RAG | agent |
|---|---|---|
| **Correct answers** | 20 / 28 (71%) | **23 / 28 (82%)** |
| Right docs page retrieved | 77% | 86% |
| Correct citations | 64% | 82% |
| Answerable questions wrongly refused | 32% (7) | **9% (2)** |
| Unanswerable questions refused | 6 / 6 | 6 / 6 |
| LLM calls | 28 | 116 (4.1x) |
| Tokens | 31K | 115K (3.7x) |
| Latency per question (approx.) | ~4 s | ~11 s |

How to read this: the sample is small, so a difference of one or two questions is noise.
The clearest effect is fewer wrongful refusals (7 down to 2): when the first search misses,
the agent's rewrite-and-retry often recovers. It costs about four times the calls.
Neither system answered an out-of-scope question.

Latency comes from the first uncached run of the first 12 questions; later runs hit the
response cache.

### How answers are scored

Automatically, with no LLM judge. An answerable question is correct only if the answer is
not a refusal, cites the expected docs page (every expected page for multi-page questions),
and contains a required keyword (for example `BackgroundTasks`). An unanswerable question
is correct only if the system refuses. Questions live in `eval/questions.jsonl`;
full per-question results with agent traces are in `eval/results/`.

## How it works

    docs (markdown) -> chunk by heading (code blocks kept whole)
                    -> local embeddings (bge-small) -> exact cosine index (numpy)

    naive:  question -> top 4 chunks -> LLM answers with [n] citations

    agent:  question -> retrieve
                 |-- best score < 0.5 on the first try -> refuse (no LLM call)
                 v
               grade   (gpt-oss-20b: is this enough to answer?)
                 |-- insufficient, retries left -> rewrite query -> retrieve again
                 |                                 (merged into one evidence pool)
                 v
               generate (gpt-oss-120b: cited answer, or refuse)

Citation numbers are checked against the passages that were shown; invented numbers are
flagged. Every LLM response is cached on disk, which is what makes evaluation runs
repeatable on a free tier.

## Run it

    pip install -e ".[embed,agent,serve,dev]"
    export GROQ_API_KEY=...            # free key from console.groq.com
    python -m evidence_rag.ask "How do I declare an optional query parameter?"

Evaluate (uses LLM calls; the Groq free plan allows 100 requests per day per model):

    python -m evidence_rag.eval --check        # validate the question set, no API calls
    python -m evidence_rag.retrieval_eval      # retrieval only, no API calls
    python -m evidence_rag.eval naive
    python -m evidence_rag.eval agent

Serve:

    python -m uvicorn evidence_rag.api:app --port 8000
    curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
      -d '{"question": "How do I run a task in the background?", "mode": "agent"}'

Docker:

    docker build -t evidence-rag .
    docker run --rm -p 8000:8000 -e GROQ_API_KEY evidence-rag

The built index is committed (`data/index`), so nothing needs downloading. To rebuild it
from the docs, see `data/CORPUS.md`, then run `python -m evidence_rag.ingest <fastapi repo>`
and `python -m evidence_rag.build_index`.

## What went wrong along the way

- **The model's citation format broke my parser, twice.** It wrote `【2】` and later
  `【1†L1-L9】` instead of `[2]`. Correct, well-grounded answers were scored as uncited,
  which understated both systems until I read the raw outputs. Now parsed and tested.
- **The first question set was too easy.** Both systems scored 10 of 12, which showed
  nothing. I added 16 harder questions: paraphrases, vague questions, multi-page questions
  and near-miss unanswerable ones.
- **Two questions had bad ground truth.** After the first full run I found q19 required a
  background page and q22 had two valid answer pages. I corrected both once, left a `note`
  in `questions.jsonl`, and re-scored both systems under the same rules.
- **A bigger embedding model did not help.** bge-base reached 82% top-4 retrieval against
  77% for bge-small, a one-question difference with a lower MRR, and it missed the same
  hard questions. I kept bge-small.

## Limitations

- 28 questions and one corpus: no confidence intervals, and results are directional.
- Scoring is page and keyword based, so a valid answer can be marked wrong and the reverse.
- Two questions are never retrieved (q15 "run code on startup and shutdown" and q17 "hide
  an endpoint from the docs"). The question and the docs use different vocabulary, and
  neither the rewrite loop nor the larger embedding model bridged it.
- The grader is too lenient on multi-part questions (q09 was judged sufficient with half
  the evidence).
- The agent costs about four times the calls and tokens of the baseline.
- Free-tier models change and answers vary; results depend on the pinned model IDs
  (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) and on the cached responses.
- Developed locally on Python 3.14; CI and the Docker image use Python 3.12.

## License and credits

Code: MIT (see `LICENSE`). The documentation text in `data/` comes from the FastAPI
project, which is MIT licensed (`data/FASTAPI_LICENSE`).
