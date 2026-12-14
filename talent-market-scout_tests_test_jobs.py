import json

from scout.jobs import normalize_job, search_jobs


def test_normalize_job_handles_missing_fields_and_html():
    job = normalize_job({"title": "<b>Backend Engineer</b>", "company_name": "Acme"})
    assert job["title"] == "Backend Engineer"
    assert job["company"] == "Acme"
    assert job["location"] == "Unspecified"
    assert job["id"]
    assert job["salary_text"] is None


def test_search_jobs_filters_and_normalizes_api_rows(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "data": [
                    {"slug": "one", "title": "Engineer", "location": "Dublin",
                     "company_name": "Acme", "tags": ["Python"]},
                    {"slug": "two", "title": "Designer", "location": "Paris"},
                ]
            }

    monkeypatch.setattr("scout.jobs.httpx.get", lambda *args, **kwargs: Response())
    result = json.loads(search_jobs.invoke({"query": "Engineer", "location": "Dublin", "page": 1}))
    assert [job["id"] for job in result["jobs"]] == ["one"]
    assert result["jobs"][0]["tags"] == ["Python"]


def test_search_jobs_handles_unexpected_api_shape(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return []

    monkeypatch.setattr("scout.jobs.httpx.get", lambda *args, **kwargs: Response())
    result = json.loads(search_jobs.invoke({"query": "Engineer", "location": "Dublin"}))
    assert "error" in result