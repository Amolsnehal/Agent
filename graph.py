from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from scout.jobs import search_jobs
from scout.models import (
    ClarificationResult,
    HiringRequest,
    HiringOutlook,
    Insight,
    JobPosting,
    MarketBrief,
    PostingAnalysis,
    PostingBatchAnalysis,
    Recommendation,
    ResolvedRequest,
    RunNotes,
    SearchPlan,
)

load_dotenv()


class ScoutState(TypedDict, total=False):
    # Original, typed user intake; preserved separately from LLM normalization.
    request: dict[str, Any]
    # Clarification questions and answers, retained for auditability in the brief.
    questions: list[str]
    answers: dict[str, str]
    # Normalized request, explicit search plan, and assumptions made by the agent.
    resolved: dict[str, Any]
    plan: dict[str, Any]
    current_title_variant: str
    # Raw normalized API records, de-duplicated by their stable source ID.
    postings: list[dict[str, Any]]
    # Each LLM-directed API round is bounded to the initial search plus two retries.
    search_attempts: int
    search_error: str
    search_errors: list[str]
    messages: Annotated[list[BaseMessage], add_messages]
    # One analysis result per posting, aligned to the de-duplicated posting list.
    analyses: list[dict[str, Any]]
    analysis_errors: list[str]
    brief: dict[str, Any]


def _model() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        timeout=45,
        max_retries=2,
    )


def _json_text(content: Any) -> str:
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def _request(state: ScoutState) -> HiringRequest:
    return HiringRequest.model_validate(state["request"])


def intake(state: ScoutState) -> dict[str, Any]:
    request = _request(state)
    model = _model().with_structured_output(ClarificationResult)
    result = model.invoke(
        [
            SystemMessage(
                content=(
                    "Decide whether the hiring request is ambiguous enough to materially change "
                    "a job-market search. Ask at most three short, targeted questions. A clear "
                    "specific role and geographic location need no clarification. Do not ask for "
                    "optional details unless they are essential."
                )
            ),
            HumanMessage(content=request.model_dump_json()),
        ]
    )
    questions = result.questions[:3] if result.needs_clarification else []
    return {"questions": questions, "answers": {}}


def route_clarification(state: ScoutState) -> str:
    return "clarify" if state.get("questions") else "resolve"


def clarify(state: ScoutState) -> dict[str, Any]:
    payload = interrupt({"questions": state["questions"]})
    answers = payload.get("answers", {}) if isinstance(payload, dict) else {}
    return {"answers": {str(k): str(v) for k, v in answers.items()}}


def resolve(state: ScoutState) -> dict[str, Any]:
    request = _request(state)
    model = _model().with_structured_output(ResolvedRequest)
    result = model.invoke(
        [
            SystemMessage(
                content=(
                    "Normalize this hiring request using the answers if present. Do not invent "
                    "specificity. Keep the original role/location when answers do not resolve "
                    "ambiguity, and record any assumptions explicitly."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {"request": request.model_dump(), "questions": state.get("questions", []),
                     "answers": state.get("answers", {})},
                    ensure_ascii=False,
                )
            ),
        ]
    )
    return {"resolved": result.model_dump()}


def plan_search(state: ScoutState) -> dict[str, Any]:
    model = _model().with_structured_output(SearchPlan)
    plan = model.invoke(
        [
            SystemMessage(
                content=(
                    "Create a practical job-search plan. Provide concise role title variants, "
                    "provide at least three meaningfully broader title variants, keep the "
                    "requested location, use a 30-day freshness window, and target 50 postings or fewer."
                )
            ),
            HumanMessage(content=_json_text(state["resolved"])),
        ]
    )
    return {
        "plan": plan.model_dump(), "current_title_variant": plan.title_variants[0],
        "search_attempts": 0, "postings": [],
        "search_error": "", "search_errors": [], "analysis_errors": [],
    }


def broaden_search(state: ScoutState) -> dict[str, Any]:
    variants = state["plan"]["title_variants"]
    retry_index = min(state.get("search_attempts", 1), len(variants) - 1)
    return {"current_title_variant": variants[retry_index]}


def search_decision(state: ScoutState) -> dict[str, Any]:
    plan = state["plan"]
    attempt = state.get("search_attempts", 0)
    variant = state["current_title_variant"]
    previous_count = len(state.get("postings", []))
    prompt = {
        "role_and_location": state["resolved"],
        "search_plan": plan,
        "current_title_variant": variant,
        "search_round": attempt + 1,
        "unique_postings_so_far": previous_count,
        "instruction": (
            "Call search_jobs for this round. Use pages 1-3 when gathering enough evidence. "
            "On later rounds broaden title terms while keeping the location as close as possible. "
            "Do not call any other tool."
        ),
    }
    bound = _model().bind_tools([search_jobs], tool_choice="search_jobs")
    response = bound.invoke(
        [
            SystemMessage(
                content=(
                    "You are a job-search agent. You must use the provided real jobs API tool. "
                    "Make concise calls; tool output may be empty or contain an API error."
                )
            ),
            HumanMessage(content=json.dumps(prompt, ensure_ascii=False)),
        ]
    )
    return {"messages": [response]}


def route_tool_calls(state: ScoutState) -> str:
    last = state["messages"][-1]
    return "execute_search" if isinstance(last, AIMessage) and last.tool_calls else "collect_search"


def collect_search(state: ScoutState) -> dict[str, Any]:
    existing = {str(item.get("id")): item for item in state.get("postings", [])}
    errors = list(state.get("search_errors", []))
    messages = state.get("messages", [])
    latest_ai = next((message for message in reversed(messages) if isinstance(message, AIMessage)), None)
    if latest_ai and latest_ai.tool_calls:
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.tool_calls:
                break
            if getattr(message, "type", "") == "tool":
                content = message.content
                try:
                    result = json.loads(content if isinstance(content, str) else json.dumps(content))
                except (TypeError, ValueError):
                    errors.append("Jobs API returned unreadable data.")
                    continue
                if result.get("error"):
                    errors.append(str(result["error"]))
                for item in result.get("jobs", []):
                    try:
                        job = JobPosting.model_validate(item)
                    except (TypeError, ValueError):
                        continue
                    existing.setdefault(job.id, job.model_dump())
    else:
        errors.append("Model did not issue a jobs API tool call for this search round.")
    plan = state.get("plan", {})
    cutoff_days = int(plan.get("date_range_days", 30))
    now = datetime.now(timezone.utc)
    filtered = []
    for job in existing.values():
        posted_at = job.get("posted_at")
        if posted_at:
            try:
                age = (now - datetime.fromisoformat(posted_at.replace("Z", "+00:00"))).days
                if age > cutoff_days:
                    continue
            except (TypeError, ValueError):
                pass
        filtered.append(job)
    return {
        "postings": filtered,
        "search_attempts": state.get("search_attempts", 0) + 1,
        "search_error": errors[-1] if errors else "",
        "search_errors": errors,
    }


def enough_postings(state: ScoutState) -> str:
    # A niche role still proceeds after three total rounds; the brief records the limitation.
    target = min(int(state.get("plan", {}).get("target_postings", 50)), 50)
    if len(state.get("postings", [])) >= target or state.get("search_attempts", 0) >= 3:
        return "analyse"
    return "search_again"


def analyse(state: ScoutState) -> dict[str, Any]:
    jobs = [JobPosting.model_validate(item) for item in state.get("postings", [])]
    all_analyses: list[dict[str, Any]] = []
    model = _model().with_structured_output(PostingBatchAnalysis)
    errors = []
    for start in range(0, len(jobs), 20):
        batch = jobs[start:start + 20]
        try:
            result = model.invoke(
                [
                    SystemMessage(
                        content=(
                            "Analyze each posting independently and return exactly one item per input, "
                            "in input order. Extract only explicit salary values (never infer pay). "
                            "Normalize each skill to a canonical spelling (e.g. PostgreSQL, JavaScript). "
                            "Return salary currency and period only when clear. Keep the stated period "
                            "and never convert pay across periods. Ignore boilerplate."
                        )
                    ),
                    HumanMessage(
                        content=json.dumps(
                            [{"id": job.id, "title": job.title, "description": job.description[:2800],
                              "tags": job.tags, "salary_text": job.salary_text} for job in batch],
                            ensure_ascii=False,
                        )
                    ),
                ]
            )
            values = result.postings[:len(batch)]
            if len(values) != len(batch):
                raise ValueError(f"Expected {len(batch)} per-posting analyses; got {len(values)}.")
        except Exception as exc:
            errors.append(f"Could not analyse batch {start // 20 + 1}: {str(exc)[:240]}")
            values = [PostingAnalysis() for _ in batch]
        all_analyses.extend(value.model_dump() for value in values)
    return {"analyses": all_analyses, "analysis_errors": errors}


def _selected_salary_currency(analyses: list[dict[str, Any]], currency: str | None) -> str | None:
    if currency:
        return currency.upper()
    currencies = Counter(
        (item.get("salary_currency") or "").upper()
        for item in analyses
        if (item.get("salary_min") is not None or item.get("salary_max") is not None)
        and item.get("salary_period") in {"hour", "month", "year"}
        and item.get("salary_currency")
    )
    return currencies.most_common(1)[0][0] if currencies else None


def _salary_summary(analyses: list[dict[str, Any]], currency: str | None) -> str:
    observations: list[tuple[float, float, str]] = []
    chosen_currency = _selected_salary_currency(analyses, currency)
    annual_multiplier = {"hour": 2080, "month": 12, "year": 1}
    for item in analyses:
        low, high = item.get("salary_min"), item.get("salary_max")
        period = item.get("salary_period")
        if (low is None and high is None) or period not in annual_multiplier:
            continue
        item_currency = (item.get("salary_currency") or "").upper()
        if not item_currency or (chosen_currency and item_currency != chosen_currency):
            continue
        multiplier = annual_multiplier[period]
        low_value = float(low if low is not None else high) * multiplier
        high_value = float(high if high is not None else low) * multiplier
        observations.append((min(low_value, high_value), max(low_value, high_value), period))
    if not observations or not chosen_currency:
        return "Insufficient comparable disclosed annual salary data"
    midpoints = sorted((low + high) / 2 for low, high, _ in observations)

    def percentile(value: float) -> float:
        position = (len(midpoints) - 1) * value
        lower = int(position)
        upper = min(lower + 1, len(midpoints) - 1)
        return midpoints[lower] + (midpoints[upper] - midpoints[lower]) * (position - lower)

    q1, median, q3 = percentile(0.25), percentile(0.50), percentile(0.75)
    periods = {period for _, _, period in observations}
    conversion_note = " (hourly annualized at 2,080 hours; monthly at 12 months)" if periods != {"year"} else ""
    return (
        f"{chosen_currency} {q1:,.0f}-{q3:,.0f} annual (median {median:,.0f}; "
        f"{len(observations)} disclosed postings){conversion_note}"
    )


def build_brief(state: ScoutState) -> dict[str, Any]:
    resolved = ResolvedRequest.model_validate(state["resolved"])
    jobs = [JobPosting.model_validate(item) for item in state.get("postings", [])]
    analyses = state.get("analyses", [])
    skills = Counter()
    for item in analyses:
        canonical = {
            "postgres": "postgresql", "postgresql": "postgresql",
            "javascript": "javascript", "typescript": "typescript",
            "aws": "aws", "gcp": "gcp", "sql": "sql", ".net": ".net",
        }
        normalized = {
            canonical.get(skill.strip().lower(), skill.strip().lower())
            for skill in item.get("skills", []) if skill.strip()
        }
        skills.update(normalized)
    display_names = {
        "postgresql": "PostgreSQL", "javascript": "JavaScript",
        "typescript": "TypeScript", "aws": "AWS", "gcp": "GCP",
        "sql": "SQL", ".net": ".NET",
    }
    skills = Counter({display_names.get(key, key.title()): count for key, count in skills.items()})
    employers = Counter(job.company for job in jobs if job.company != "Unknown")
    now = datetime.now(timezone.utc)
    dates = []
    for job in jobs:
        if not job.posted_at:
            continue
        try:
            date = datetime.fromisoformat(job.posted_at.replace("Z", "+00:00"))
            dates.append((now - date).days)
        except (TypeError, ValueError):
            continue
    recent = sum(day <= 30 for day in dates)
    salary_currency = _selected_salary_currency(analyses, resolved.currency)
    pay_count = sum(
        bool(item.get("salary_min") is not None or item.get("salary_max") is not None)
        and (item.get("salary_currency") or "").upper() == salary_currency
        and item.get("salary_period") in {"hour", "month", "year"}
        for item in analyses
    )
    count = len(jobs)
    top_skills = skills.most_common(8)
    top_employers = ", ".join(f"{name} ({n})" for name, n in employers.most_common(5)) or "not consistently reported"
    salary = _salary_summary(analyses, resolved.currency)
    pay_share = pay_count / count * 100 if count else 0

    # Confidence is explicitly evidence-count based, with a higher bar for broad claims.
    confidence = "High" if count >= 30 else "Medium" if count >= 10 else "Low"
    insights = [
        Insight(
            finding=f"{count} unique postings were collected; {recent} of {len(dates)} dated postings are within 30 days. Top employers: {top_employers}.",
            confidence=confidence,
            postings_behind=count,
            rationale="High requires at least 30 postings; Medium 10-29; Low fewer than 10. Recency and employer counts use source records.",
        ),
        Insight(
            finding=f"Comparable disclosed annual pay: {salary}. Pay is disclosed in {pay_count}/{count} analysed postings ({pay_share:.0f}%).",
            confidence="High" if count and pay_count / count >= 0.5 and pay_count >= 20 else "Medium" if pay_count >= 5 else "Low",
            postings_behind=count,
            rationale="Pay confidence depends on the number of postings with explicit currency and period; hourly and monthly amounts are annualized using stated assumptions.",
        ),
        Insight(
            finding="Most requested skills by posting: " + (", ".join(f"{skill} ({n})" for skill, n in top_skills[:6]) or "not enough extractable skill evidence"),
            confidence="High" if count >= 30 else "Medium" if count >= 10 else "Low",
            postings_behind=count,
            rationale="Skills are counted once per analysed posting after LLM normalization; evidence thresholds use total postings.",
        ),
    ]
    if count >= 50:
        rating = "Hard to fill"
        reason = "At least 50 matching postings indicate high observed employer demand; this is a demand-side signal, not a direct measure of talent supply."
    elif count >= 10:
        rating = "Competitive"
        reason = "There is a measurable but not deep pool of postings; hiring difficulty depends on the exact seniority and offer."
    else:
        rating = "Favourable"
        reason = "Fewer than 10 matching postings suggest lower visible employer competition; limited board coverage means this does not prove talent abundance."
    brief = MarketBrief(
        role=resolved.role,
        location=resolved.location,
        summary=(
            f"The search found {count} unique postings for {resolved.role} in {resolved.location}. "
            f"{'The sample is thin, so treat findings as directional.' if count < 10 else 'Use the pay and skills findings as a current-market baseline.'}"
        ),
        insights=insights,
        recommendations=Recommendation(
            suggested_title=resolved.role,
            salary_band=salary,
            top_skills=[skill for skill, _ in top_skills[:5]],
        ),
        hiring_outlook=HiringOutlook(rating=rating, reason=reason),
        run_notes=RunNotes(
            questions_asked=state.get("questions", []),
            answers_given=state.get("answers", {}),
            postings_analysed=count,
            assumptions=resolved.assumptions + [
                f"Search window: postings from the last {int(state.get('plan', {}).get('date_range_days', 30))} days where a date was available.",
            ] + (
                ["Hourly pay is annualized at 2,080 hours; monthly pay at 12 months."]
                if any(item.get("salary_period") in {"hour", "month"} for item in analyses) else []
            ),
            limitations=(
                ["Search stopped after three rounds; fewer postings than target were found."]
                if count < min(int(state.get("plan", {}).get("target_postings", 50)), 50) else []
            ) + (
                ["Arbeitnow is a public, globally-oriented job board and may not represent the full local market."]
            ) + (
                ["Salary data is sparse or not consistently disclosed by this source."]
                if pay_count < count else []
            ) + state.get("search_errors", []) + state.get("analysis_errors", []),
        ),
    )
    return {"brief": brief.model_dump()}


def render_markdown(brief_data: dict[str, Any]) -> str:
    brief = MarketBrief.model_validate(brief_data)
    lines = [
        f"# Talent market brief: {brief.role} — {brief.location}",
        "",
        brief.summary,
        "",
        "## Insights",
    ]
    for insight in brief.insights:
        lines.append(
            f"- **{insight.confidence}** ({insight.postings_behind} postings): "
            f"{insight.finding} _{insight.rationale}_"
        )
    lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested title:** {brief.recommendations.suggested_title}",
        f"- **Salary band:** {brief.recommendations.salary_band}",
        f"- **Lead skills:** {', '.join(brief.recommendations.top_skills) or 'Insufficient evidence'}",
        "",
        f"## Hiring outlook: {brief.hiring_outlook.rating}",
        brief.hiring_outlook.reason,
        "",
        "## Run notes",
        f"- **Questions:** {json.dumps(brief.run_notes.questions_asked, ensure_ascii=False)}",
        f"- **Answers:** {json.dumps(brief.run_notes.answers_given, ensure_ascii=False)}",
        f"- **Postings analysed:** {brief.run_notes.postings_analysed}",
        f"- **Assumptions:** {'; '.join(brief.run_notes.assumptions) or 'None'}",
        f"- **Limitations:** {'; '.join(brief.run_notes.limitations) or 'None'}",
    ])
    return "\n".join(lines)


def build_graph():
    builder = StateGraph(ScoutState)
    builder.add_node("intake", intake)
    builder.add_node("clarify", clarify)
    builder.add_node("resolve", resolve)
    builder.add_node("plan_search", plan_search)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("search_decision", search_decision)
    builder.add_node("execute_search", ToolNode([search_jobs]))
    builder.add_node("collect_search", collect_search)
    builder.add_node("analyse", analyse)
    builder.add_node("build_brief", build_brief)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_clarification, {"clarify": "clarify", "resolve": "resolve"})
    builder.add_edge("clarify", "resolve")
    builder.add_edge("resolve", "plan_search")
    builder.add_edge("plan_search", "search_decision")
    builder.add_conditional_edges(
        "search_decision", route_tool_calls,
        {"execute_search": "execute_search", "collect_search": "collect_search"},
    )
    builder.add_edge("execute_search", "collect_search")
    builder.add_conditional_edges(
        "collect_search", enough_postings,
        {"search_again": "broaden_search", "analyse": "analyse"},
    )
    builder.add_edge("broaden_search", "search_decision")
    builder.add_edge("analyse", "build_brief")
    builder.add_edge("build_brief", END)
    return builder.compile(checkpointer=MemorySaver())


graph = build_graph()
