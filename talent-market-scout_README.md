# Talent Market Scout

A human-in-the-loop market research agent built with LangGraph, LangChain, Pydantic, and Streamlit. It turns a hiring request into a JSON and Markdown brief grounded in live job postings.

## Run locally

Requires Python 3.11+ and an OpenAI API key (or compatible endpoint).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
# Add your model API key to .env
streamlit run app.py
```

The jobs integration uses Arbeitnow's public Job Board API, so no jobs-data API key is needed. The API is globally oriented and its coverage varies by location. Model access is needed for clarification, tool selection, and structured extraction.

## Graph and state

`scout/graph.py` declares a typed `ScoutState` and a `StateGraph` with these stages:

1. `intake` uses structured output to decide whether to pause for clarification.
2. `clarify` pauses with `interrupt()`; Streamlit resumes the same `MemorySaver` thread using `Command(resume=...)`.
3. `resolve` normalizes the request and captures assumptions; `plan_search` creates title variants, location, freshness window, and target.
4. `search_decision` binds the `@tool` jobs API to the model. The `enough_postings` conditional routes to `broaden_search` and fetch again at most twice after the initial search.
5. `analyse` processes batches of at most four postings, trims descriptions while preserving salary-related excerpts, and recursively splits any batch rejected by the model. Failed single postings are excluded from skill/pay evidence and noted without exposing provider error details.
6. `build_brief` computes counts and output confidence from evidence, and emits a validated `MarketBrief` that the UI renders as Markdown and JSON.

The state keeps the original request, questions and answers, normalized request and assumptions, plan, de-duplicated postings, search-round count, tool messages, per-posting analyses, and final brief. Search and model errors are recorded as limitations; missing salary data is never imputed. Demand confidence uses relevant posting count (Low <10, Medium 10–29, High 30+); skill confidence uses only postings successfully analysed with the same thresholds.

## Notes and limitations

- The API provides broad public listings rather than complete local-market coverage. Results require all role terms in the posting title or its title/tags and a location match (remote listings are included), then are de-duplicated by source ID.
- Salary is counted only where the model can extract an explicit value and clear currency/period. Hourly and monthly pay is annualized with stated standard assumptions; the displayed band and median use one posting-level midpoint per comparable posting. Sparse or mixed-currency data is called out rather than guessed.
- Outlook is a demand-side heuristic: fewer than 10 matching postings is Favourable, while 10+ is Competitive. High employer demand does not establish talent scarcity; this source cannot support a Hard to fill conclusion without candidate-supply evidence.
- `MemorySaver` is process-local. A pause can resume on the same thread while the app process remains alive; use a persistent LangGraph checkpointer for multi-process or restart-safe deployments.
- For deployments, configure an OpenAI-compatible provider and replace the in-memory checkpointer with a persistent backend.