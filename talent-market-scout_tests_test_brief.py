from scout.graph import _salary_summary, build_brief, render_markdown
from scout.models import HiringRequest


def test_brief_is_structured_and_reports_sparse_evidence():
    values = {
        "request": HiringRequest(role="Data Analyst", location="Dublin").model_dump(),
        "resolved": {"role": "Data Analyst", "location": "Dublin", "assumptions": []},
        "plan": {"target_postings": 50},
        "postings": [],
        "analyses": [],
    }
    brief = build_brief(values)["brief"]
    assert brief["hiring_outlook"]["rating"] == "Favourable"
    assert brief["run_notes"]["postings_analysed"] == 0
    assert "directional" in brief["summary"]
    assert "# Talent market brief" in render_markdown(brief)


def test_salary_summary_normalizes_period_and_uses_posting_midpoints():
    salary = _salary_summary(
        [
            {"salary_min": 50, "salary_max": 50, "salary_currency": "USD", "salary_period": "hour"},
            {"salary_min": 120000, "salary_max": 120000, "salary_currency": "USD", "salary_period": "year"},
        ],
        "USD",
    )
    assert "108,000-116,000 annual" in salary
    assert "median 112,000" in salary


def test_skill_counts_are_once_per_posting_and_merge_postgres_alias():
    values = {
        "resolved": {"role": "Engineer", "location": "Remote", "assumptions": []},
        "plan": {"target_postings": 50},
        "postings": [{"id": "1", "title": "Engineer", "company": "A", "location": "Remote"}],
        "analyses": [{"skills": ["Postgres", "PostgreSQL", "aws"]}],
    }
    brief = build_brief(values)["brief"]
    skill_insight = brief["insights"][2]["finding"]
    assert "PostgreSQL (1)" in skill_insight
    assert "AWS (1)" in skill_insight