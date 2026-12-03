"""Tests for backend/main.py. Nothing here calls the real model, Ollama or the network, reads the
real data/ folder or writes outside tmp_path. The model is always a fake: sorter.ask_model and
report.ask_model are replaced, and building an Ollama client fails the test.

The comments are fictional. Each has a marker word (quokka, narwhal ...) so a leak is easy to spot.
The hand-made table, worked out by hand:

    id   video  date        group            likes  text
    c1   v1     2026-08-03  praise            10    Quokka tutorial was wonderful
    c2   v1     2026-08-04  praise             5    Bhai ekdum zabardast kaam yaar   (mixed language)
    c3   v1     2026-08-10  content request    7    Please make a rust series, narwhal style
    c9   v1     2026-08-12  other              0    Watching this at midnight, ibex
    c10  v1     2026-08-13  suggestion         1    Add chapters please, heron
    c4   v2     2026-09-07  complaint          1    The audio was awful in the pelican section
    c5   v2     2026-09-08  content request    4    Could you cover excel pivot tables next, marmot?
    c6   v2     2026-09-09  complaint          3    Intro was far too long, walrus
    c7   v2     2026-09-10  question           2    Which microphone is that, lemur?
    c8   v2     2026-09-11  spam               0    Win free stuff at http://spam.example/walrus-prizes

10 comments. praise 2 (20.0%), question 1, content request 2 (20.0%), complaint 2 (20.0%),
suggestion 1, spam 1, other 1 (10.0% each). One praise comment is mixed language.
Top requests (synthetic keywords): rust 1 comment 7 likes, then excel 1 comment 4 likes.
Video v2: 5 comments, 2 complaints, 40.0%. Video v1: 5 comments, 0 complaints, 0.0%.
By month: 2026-08-01 holds 5 comments, 2026-09-01 holds 5.
"""

import json
import sys
import threading
import time
import types
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import ai, collector, main, report, sorter
from backend.groups import GROUPS
from backend.synth import SYNTHETIC_BANNER

HOST = "http://127.0.0.1"
FRONTEND = "http://127.0.0.1:8080"
E4B, E2B = "gemma4:e4b", "gemma4:e2b"

# id, video, title, date, text, likes, username (the username column must never come back)
COMMENTS = [
    ("c1", "v1", "Studio Tour", "2026-08-03T10:00:00Z", "Quokka tutorial was wonderful", 10, "RealPerson_Zed"),
    ("c2", "v1", "Studio Tour", "2026-08-04T10:00:00Z", "Bhai ekdum zabardast kaam yaar", 5, "RealPerson_Yan"),
    ("c3", "v1", "Studio Tour", "2026-08-10T10:00:00Z", "Please make a rust series, narwhal style", 7, "RealPerson_Xia"),
    ("c4", "v2", "Audio Tests", "2026-09-07T10:00:00Z", "The audio was awful in the pelican section", 1, "RealPerson_Wes"),
    ("c5", "v2", "Audio Tests", "2026-09-08T10:00:00Z", "Could you cover excel pivot tables next, marmot?", 4, "RealPerson_Vic"),
    ("c6", "v2", "Audio Tests", "2026-09-09T10:00:00Z", "Intro was far too long, walrus", 3, "RealPerson_Uma"),
    ("c7", "v2", "Audio Tests", "2026-09-10T10:00:00Z", "Which microphone is that, lemur?", 2, "RealPerson_Tom"),
    ("c8", "v2", "Audio Tests", "2026-09-11T10:00:00Z", "Win free stuff at http://spam.example/walrus-prizes", 0, "RealPerson_Sue"),
    ("c9", "v1", "Studio Tour", "2026-08-12T10:00:00Z", "Watching this at midnight, ibex", 0, "RealPerson_Ray"),
    ("c10", "v1", "Studio Tour", "2026-08-13T10:00:00Z", "Add chapters please, heron", 1, "RealPerson_Pat"),
]
GROUP_OF = {
    "c1": "praise", "c2": "praise", "c3": "content request", "c4": "complaint", "c5": "content request",
    "c6": "complaint", "c7": "question", "c8": "spam", "c9": "other", "c10": "suggestion",
}
COMMENT_TEXTS = [row[4] for row in COMMENTS]
USERNAMES = [row[6] for row in COMMENTS]
SECRET = "SECRETTEXT"


# --- Fixtures ---------------------------------------------------------------------------------

class FakeModel:
    """Stands in for ask_model. Records calls; can fail, or wait on a gate to act like a slow model."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.reply = "praise"
        self.error: BaseException | None = None
        self.gate: threading.Event | None = None
        self.gate_on_call: int = 1          # the call number (1, 2, ...) that waits on the gate
        self.entered = threading.Event()    # set when a call reaches the gate

    def __call__(self, prompt: str, model: str | None = None) -> str:
        self.calls.append(model or "")
        if self.error is not None:
            raise self.error
        if self.gate is not None and len(self.calls) >= self.gate_on_call:
            self.entered.set()
            self.gate.wait(timeout=10)
        return self.reply


def write_comments(data_dir: Path, name: str = "comments.csv") -> None:
    frame = pd.DataFrame(COMMENTS, columns=[
        "comment_id", "video_id", "video_title", "published_at", "text", "like_count", "username",
    ])
    frame.to_csv(data_dir / name, index=False)


def write_results(data_dir: Path, rows: list[tuple[str, str, str]]) -> Path:
    """rows: (comment_id, group, model)."""
    path = data_dir / "results.csv"
    pd.DataFrame(
        [(cid, group, False, model) for cid, group, model in rows],
        columns=["comment_id", "group", "is_mixed_language", "model"],
    ).to_csv(path, index=False)
    return path


def full_results(model: str = E4B) -> list[tuple[str, str, str]]:
    return [(cid, group, model) for cid, group in GROUP_OF.items()]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """No real model, no network, one fixed model setting.

    The default sorter is logreg (open decision 4). Most tests here check the Gemma path, so they set
    FANVOICE_SORT_MODEL to gemma4:e4b; the logreg tests at the end of this file remove it.
    """
    monkeypatch.setenv(ai.MODEL_ENV_VAR, E4B)
    monkeypatch.setenv(main.SORT_MODEL_ENV_VAR, E4B)

    def no_client(*args, **kwargs):
        raise AssertionError("a test tried to build a real Ollama client")

    monkeypatch.setattr(ai.ollama, "Client", no_client)
    # The model server is "off" unless a test says otherwise (main() and /status both ask).
    monkeypatch.setattr(ai, "check_ollama", lambda: {"running": False, "installed": []})


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    write_comments(folder)
    return folder


@pytest.fixture
def settings(data_dir):
    # models_dir points at an empty folder, so the real models/ is never read.
    return main.Settings(data_dir=data_dir, comments_file="comments.csv", models_dir=data_dir.parent / "models")


@pytest.fixture
def app(settings):
    return main.create_app(settings)


@pytest.fixture
def client(app):
    return TestClient(app, base_url=HOST, raise_server_exceptions=False)


@pytest.fixture
def sorted_data(data_dir):
    """The ten comments, already sorted by gemma4:e4b."""
    write_results(data_dir, full_results())
    return data_dir


@pytest.fixture
def sort_model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(sorter, "ask_model", fake)
    yield fake
    if fake.gate is not None:
        fake.gate.set()


@pytest.fixture
def report_model(monkeypatch):
    fake = FakeModel()
    fake.reply = (
        "What your audience wants next\n- Rust is the top request: 1 comments and 7 likes.\n"
        "Complaints\n- Video v2 has 2 complaints, 40.0% of its comments.\n"
        "Questions people keep asking\n- 1 question was sorted as a question."
    )
    monkeypatch.setattr(report, "ask_model", fake)
    yield fake
    if fake.gate is not None:
        fake.gate.set()


def wait_for(check, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting")


def wait_sort_finished(client: TestClient) -> dict:
    wait_for(lambda: client.get("/sort/status").json()["state"] != "running")
    return client.get("/sort/status").json()


def assert_error(response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    return body["error"]


# --- GET /results: shape and numbers ------------------------------------------------------------

def test_results_shape_and_hand_counts(client, sorted_data):
    response = client.get("/results")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "synthetic", "banner", "model", "period", "top_n", "scope", "sort_state", "group_counts",
        "top_requests", "complaints_per_video", "most_complained", "top_complaints", "complaint_group", "trend",
        "topic_trend", "coverage", "topics_note",
    }
    assert body["complaint_group"] == GROUPS[3] == "complaint"
    assert body["scope"] == "all"
    assert body["topics_note"] is None, "synthetic comments use the plan's keywords, not discovery"
    assert (body["model"], body["period"], body["top_n"], body["sort_state"]) == (E4B, "W", 5, "idle")

    groups = {row["group"]: row for row in body["group_counts"]}
    assert [row["group"] for row in body["group_counts"]] == GROUPS
    assert {g: r["count"] for g, r in groups.items()} == {
        "praise": 2, "question": 1, "content request": 2, "complaint": 2,
        "suggestion": 1, "spam": 1, "other": 1,
    }
    assert groups["praise"]["share_pct"] == 20.0 and groups["other"]["share_pct"] == 10.0
    assert groups["praise"]["mixed"] == 1 and groups["praise"]["not_mixed"] == 1

    assert body["top_requests"] == [
        {"rank": 1, "topic": "rust", "comments": 1, "likes": 7, "mixed": 0},
        {"rank": 2, "topic": "excel", "comments": 1, "likes": 4, "mixed": 0},
    ]
    assert body["complaints_per_video"] == [
        {"video_id": "v2", "video_title": "Audio Tests", "comments": 5, "complaints": 2, "complaint_pct": 40.0},
        {"video_id": "v1", "video_title": "Studio Tour", "comments": 5, "complaints": 0, "complaint_pct": 0.0},
    ]
    assert body["most_complained"][0]["video_id"] == "v2"
    counted = {row["item"]: row["count"] for row in body["coverage"]}
    assert counted["counted"] == 10 and counted["not_sorted"] == 0


def test_results_by_month_has_plain_numbers(client, sorted_data):
    body = client.get("/results", params={"period": "M", "top_n": 1}).json()
    assert body["period"] == "M" and body["top_n"] == 1
    assert [(row["period_start"], row["total"]) for row in body["trend"]] == [
        ("2026-08-01", 5), ("2026-09-01", 5),
    ]
    assert all(isinstance(v, (int, str)) for row in body["trend"] for v in row.values())
    assert [row["topic"] for row in body["top_requests"]] == ["rust"]


def test_results_for_another_model_only_counts_that_model(client, sorted_data):
    write_results(sorted_data, full_results() + [("c1", "spam", E2B)])
    body = client.get("/results", params={"model": E2B}).json()
    counts = {row["group"]: row["count"] for row in body["group_counts"]}
    assert counts["spam"] == 1 and sum(counts.values()) == 1
    assert body["coverage"][-1]["count"] >= 0


def test_results_default_model_follows_the_setting(client, sorted_data, monkeypatch):
    write_results(sorted_data, full_results(E2B))
    monkeypatch.setenv(main.SORT_MODEL_ENV_VAR, E2B)
    assert client.get("/results").json()["model"] == E2B


def test_synthetic_flag_and_banner_by_default(client, sorted_data):
    body = client.get("/results").json()
    assert body["synthetic"] is True and body["banner"] == SYNTHETIC_BANNER
    assert client.get("/sort/status").json()["banner"] == SYNTHETIC_BANNER


def test_real_data_has_no_banner_and_unmatched_requests_are_counted(sorted_data, monkeypatch):
    monkeypatch.setattr(main.counts, "TOPIC_KEYWORDS", {})
    real = TestClient(
        main.create_app(main.Settings(data_dir=sorted_data, comments_file="comments.csv", synthetic=False)),
        base_url=HOST,
    )
    body = real.get("/results").json()
    assert body["synthetic"] is False and body["banner"] is None
    assert body["top_requests"] == []
    assert {r["item"]: r["count"] for r in body["coverage"]}["unmatched_requests"] == 2


def test_results_when_no_result_matches_the_file_is_all_zeros(client, data_dir):
    write_results(data_dir, [("zz1", "praise", E4B)])
    body = client.get("/results").json()
    assert sum(row["count"] for row in body["group_counts"]) == 0
    assert {r["item"]: r["count"] for r in body["coverage"]}["results_not_in_comments"] == 1


# --- GET /results: bad requests and bad data ----------------------------------------------------

@pytest.mark.parametrize("params", [
    {"period": "X"}, {"top_n": "0"}, {"top_n": "51"}, {"top_n": "abc"}, {"bogus": "1"},
    {"model": "gpt-4"}, {"model": ""},
])
def test_results_rejects_bad_query(client, sorted_data, params):
    error = assert_error(client.get("/results", params=params), 422, "invalid_request")
    assert "details" in error


def test_bad_query_message_names_the_choices_and_does_not_echo_input(client, sorted_data):
    error = assert_error(client.get("/results", params={"model": f"{SECRET}-model"}), 422, "invalid_request")
    assert E4B in error["message"] and E2B in error["message"]
    assert SECRET not in str(error)


def test_results_no_results_file(client):
    error = assert_error(client.get("/results"), 404, "no_results")
    assert "POST /sort" in error["message"]


def test_results_model_without_rows(client, sorted_data):
    error = assert_error(client.get("/results", params={"model": E2B}), 404, "no_results")
    assert E4B in error["message"] and "POST /sort" in error["message"]


def test_results_ml_model_without_rows_has_no_sort_hint(client, sorted_data):
    error = assert_error(client.get("/results", params={"model": "xgboost"}), 404, "no_results")
    assert "POST /sort" not in error["message"]


def test_results_logreg_without_rows_says_to_sort_with_it(client, sorted_data):
    error = assert_error(client.get("/results", params={"model": "logreg"}), 404, "no_results")
    assert "POST /sort" in error["message"]


def test_results_missing_comments_file(sorted_data):
    lonely = TestClient(main.create_app(main.Settings(data_dir=sorted_data, comments_file="missing.csv")),
                        base_url=HOST)
    error = assert_error(lonely.get("/results"), 404, "no_data_file")
    assert "missing.csv" in error["message"] and str(sorted_data) not in error["message"]


def test_results_file_with_a_made_up_group(client, data_dir):
    write_results(data_dir, [("c1", "banana", E4B)])
    assert_error(client.get("/results"), 500, "data_error")


def test_results_file_missing_a_column(client, data_dir):
    pd.DataFrame({"comment_id": ["c1"], "model": [E4B]}).to_csv(data_dir / "results.csv", index=False)
    error = assert_error(client.get("/results"), 500, "data_error")
    assert "group" in error["message"]


def test_results_file_empty(client, data_dir):
    (data_dir / "results.csv").write_text("")
    assert_error(client.get("/results"), 500, "data_error")


def test_comments_file_without_a_text_column(data_dir):
    pd.DataFrame({"comment_id": ["c1"], "likes": [1]}).to_csv(data_dir / "comments.csv", index=False)
    write_results(data_dir, full_results())
    app = main.create_app(main.Settings(data_dir=data_dir, comments_file="comments.csv"))
    error = assert_error(TestClient(app, base_url=HOST).get("/results"), 500, "data_error")
    assert "comments.csv" in error["message"] and str(data_dir) not in error["message"]


def test_results_retries_when_the_file_is_half_written(client, sorted_data, monkeypatch):
    real = main.counts.load_results
    calls = []

    def flaky(path):
        calls.append(1)
        if len(calls) == 1:
            raise pd.errors.ParserError("half a row")
        return real(path)

    monkeypatch.setattr(main.counts, "load_results", flaky)
    monkeypatch.setattr(main, "RESULTS_RETRY_SECONDS", 0)
    assert client.get("/results").status_code == 200 and len(calls) == 2


def test_results_busy_when_the_file_stays_half_written(client, sorted_data, monkeypatch):
    def broken(path):
        raise pd.errors.ParserError("half a row")

    monkeypatch.setattr(main.counts, "load_results", broken)
    monkeypatch.setattr(main, "RESULTS_RETRY_SECONDS", 0)
    assert_error(client.get("/results"), 409, "results_busy")


# --- POST /sort ---------------------------------------------------------------------------------

def test_sort_runs_in_the_background_and_saves_results(client, data_dir, sort_model):
    response = client.post("/sort", json={"model": E2B})
    assert response.status_code == 202
    started = response.json()
    assert started["state"] in {"running", "done"} and started["model"] == E2B and started["total"] == 10

    final = wait_sort_finished(client)
    assert final["state"] == "done" and final["processed"] == final["total"] == 10
    saved = pd.read_csv(data_dir / "results.csv")
    assert set(saved["model"]) == {E2B} and len(saved) == 10
    assert len(sort_model.calls) == 10 and set(sort_model.calls) == {E2B}

    body = client.get("/results", params={"model": E2B}).json()
    assert body["group_counts"][0] == {"group": "praise", "count": 10, "mixed": 1, "not_mixed": 9, "share_pct": 100.0}


def test_sorting_again_does_not_ask_the_model_again(client, data_dir, sort_model):
    client.post("/sort", json={"model": E2B})
    wait_sort_finished(client)
    first = len(sort_model.calls)
    client.post("/sort", json={"model": E2B})
    assert wait_sort_finished(client)["state"] == "done"
    assert len(sort_model.calls) == first


def test_sort_with_no_body_uses_the_model_setting(client, sorted_data, sort_model):
    response = client.post("/sort")
    assert response.status_code == 202 and response.json()["model"] == E4B
    assert wait_sort_finished(client)["state"] == "done"
    assert sort_model.calls == []          # every comment was already sorted by e4b


def test_sort_limit_sorts_only_the_first_comments(client, data_dir, sort_model):
    assert client.post("/sort", json={"model": E2B, "limit": 3}).json()["total"] == 3
    assert wait_sort_finished(client)["processed"] == 3
    assert len(sort_model.calls) == 3


@pytest.mark.parametrize("body", [
    {"model": "gpt-4"}, {"limit": 0}, {"limit": 20_001}, {"limit": "many"}, {"extra": 1}, {"model": "xgboost"},
])
def test_sort_rejects_bad_bodies(client, data_dir, sort_model, body):
    assert_error(client.post("/sort", json=body), 422, "invalid_request")
    assert client.get("/sort/status").json()["state"] == "idle"
    assert sort_model.calls == []


def test_sort_rejects_text_that_is_not_json(client, data_dir):
    response = client.post("/sort", content=b"not json", headers={"Content-Type": "application/json"})
    assert_error(response, 422, "invalid_request")


def test_sort_rejects_a_huge_body(client, data_dir, sort_model):
    big = b'{"model": "' + b"x" * 5000 + b'"}'
    assert_error(client.post("/sort", content=big, headers={"Content-Type": "application/json"}), 413, "too_large")
    assert sort_model.calls == []


def test_sort_refuses_too_many_comments_without_a_limit(client, data_dir, sort_model, monkeypatch):
    monkeypatch.setattr(main, "MAX_COMMENTS_PER_SORT", 5)
    assert_error(client.post("/sort", json={"model": E2B}), 422, "too_many_comments")
    assert client.post("/sort", json={"model": E2B, "limit": 4}).status_code == 202
    wait_sort_finished(client)


def test_sort_missing_comments_file_starts_nothing(data_dir, sort_model):
    app = main.create_app(main.Settings(data_dir=data_dir, comments_file="missing.csv"))
    lonely = TestClient(app, base_url=HOST)
    assert_error(lonely.post("/sort", json={}), 404, "no_data_file")
    assert lonely.get("/sort/status").json()["state"] == "idle"
    assert not app.state.hub.sort_lock.locked()


def test_sort_reports_the_model_being_off_and_can_be_run_again(client, data_dir, sort_model):
    sort_model.error = ai.AIError("Ollama is not running at http://127.0.0.1:11434. Start it.")
    assert client.post("/sort", json={"model": E2B}).status_code == 202
    status = wait_sort_finished(client)
    assert status["state"] == "failed" and status["error_code"] == "model_unavailable"
    assert "Ollama is not running" in status["error_message"]
    assert not (data_dir / "results.csv").exists()          # nothing saved as a made-up group

    sort_model.error = None
    assert client.post("/sort", json={"model": E2B}).status_code == 202   # the lock was released
    assert wait_sort_finished(client)["state"] == "done"


def test_sort_unexpected_error_is_generic_and_releases_the_lock(client, data_dir, sort_model):
    sort_model.error = RuntimeError(f"{SECRET} boom")
    client.post("/sort", json={"model": E2B})
    status = wait_sort_finished(client)
    assert status["state"] == "failed" and status["error_code"] == "internal_error"
    assert SECRET not in str(status)
    sort_model.error = None
    assert client.post("/sort", json={"model": E2B}).status_code == 202
    wait_sort_finished(client)


def test_sort_data_error_hides_the_local_folder(client, data_dir, sort_model):
    write_results(data_dir, [("c1", "banana", E2B)])
    client.post("/sort", json={"model": E2B})
    status = wait_sort_finished(client)
    assert status["state"] == "failed" and status["error_code"] == "data_error"
    assert str(data_dir) not in status["error_message"] and "banana" not in status["error_message"]


def test_slow_model_does_not_block_other_routes(client, sorted_data, sort_model):
    sort_model.gate = threading.Event()
    assert client.post("/sort", json={"model": E2B}).status_code == 202
    assert sort_model.entered.wait(5)

    started = time.monotonic()
    results = client.get("/results")                      # e4b results exist, so this answers now
    score = client.get("/score")
    status = client.get("/sort/status").json()
    assert results.status_code == 200 and score.status_code == 200
    assert time.monotonic() - started < 2
    assert results.json()["sort_state"] == "running"
    assert status["state"] == "running" and status["model"] == E2B

    second = assert_error(client.post("/sort", json={"model": E2B}), 409, "sort_running")
    assert second["status"]["state"] == "running"

    sort_model.gate.set()
    assert wait_sort_finished(client)["state"] == "done"


def test_sort_status_shows_progress_by_chunk(client, data_dir, sort_model, monkeypatch):
    monkeypatch.setattr(main, "SORT_CHUNK_SIZE", 2)
    sort_model.gate = threading.Event()
    sort_model.gate_on_call = 3            # the third comment waits, after one chunk of two is done
    client.post("/sort", json={"model": E2B})
    assert sort_model.entered.wait(5)
    status = client.get("/sort/status").json()
    assert (status["state"], status["processed"], status["total"]) == ("running", 2, 10)
    sort_model.gate.set()
    assert wait_sort_finished(client)["processed"] == 10


def test_sort_from_another_website_is_refused(client, data_dir, sort_model):
    error = assert_error(client.post("/sort", json={}, headers={"Origin": "http://evil.example"}),
                         403, "origin_not_allowed")
    assert "frontend" in error["message"]
    assert client.get("/sort/status").json()["state"] == "idle" and sort_model.calls == []
    assert client.post("/sort", json={"model": E2B}, headers={"Origin": FRONTEND}).status_code == 202
    wait_sort_finished(client)


def test_status_is_idle_before_any_sort(client):
    assert client.get("/sort/status").json() == {
        "synthetic": True, "banner": SYNTHETIC_BANNER, "state": "idle", "job_id": None, "model": None,
        "pick": None, "processed": 0, "total": 0, "error_code": None, "error_message": None,
    }


# --- GET /report --------------------------------------------------------------------------------

def test_report_shape_and_synthetic_label(client, sorted_data, report_model):
    response = client.get("/report")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "synthetic", "banner", "text", "model", "scope", "writer_model", "sort_state", "sources",
        "example_ids", "cached", "check_note",
    }
    assert body["scope"] == "all"
    assert body["text"].startswith(SYNTHETIC_BANNER)
    assert body["synthetic"] is True and body["banner"] == SYNTHETIC_BANNER
    assert (body["model"], body["writer_model"], body["cached"]) == (E4B, E4B, False)
    assert body["sources"] and all(set(s) == {"number", "table", "where"} for s in body["sources"])
    assert "person should read" in body["check_note"]
    assert set(body["example_ids"]) <= {f"c{i}" for i in range(1, 11)} and body["example_ids"]


def test_report_uses_the_chosen_writer_model(client, sorted_data, report_model):
    body = client.get("/report", params={"writer_model": E2B}).json()
    assert body["writer_model"] == E2B and report_model.calls == [E2B]


def test_report_is_served_from_memory_the_second_time(client, sorted_data, report_model):
    client.get("/report")
    again = client.get("/report").json()
    assert again["cached"] is True and len(report_model.calls) == 1
    client.get("/report", params={"period": "M"})
    assert len(report_model.calls) == 2          # other inputs are written afresh


def test_report_is_written_again_when_the_results_change(client, sorted_data, report_model):
    client.get("/report")
    write_results(sorted_data, full_results() + [("c1", "spam", E2B)])
    assert client.get("/report").json()["cached"] is False and len(report_model.calls) == 2


def test_report_with_a_made_up_number_is_refused(client, sorted_data, report_model):
    report_model.reply = "What your audience wants next\n- 999 comments asked for rust."
    error = assert_error(client.get("/report"), 502, "report_numbers_rejected")
    assert error["bad_numbers"] == ["999"]
    assert client.get("/sort/status").json()["state"] == "idle"


def test_report_does_not_echo_odd_tokens_from_the_model(client, sorted_data, report_model):
    report_model.reply = "- see user123 and 999"
    error = assert_error(client.get("/report"), 502, "report_numbers_rejected")
    assert "user123" not in str(error) and error["bad_numbers"] == ["999"]


def test_report_when_the_model_is_off(client, sorted_data, report_model):
    report_model.error = ai.AIError("Ollama is not running at http://127.0.0.1:11434.")
    error = assert_error(client.get("/report"), 502, "report_failed")
    assert "Ollama is not running" in error["message"]


def test_report_with_an_empty_reply(client, sorted_data, report_model):
    report_model.reply = "   "
    assert_error(client.get("/report"), 502, "report_failed")


def test_report_with_a_bad_model_setting(client, sorted_data, report_model, monkeypatch):
    monkeypatch.setenv(ai.MODEL_ENV_VAR, "gpt-4")
    assert_error(client.get("/report"), 503, "model_unavailable")


def test_report_needs_results(client, data_dir, report_model):
    assert_error(client.get("/report"), 404, "no_results")
    write_results(data_dir, [("zz1", "praise", E4B)])
    assert_error(client.get("/report"), 404, "no_results")
    assert report_model.calls == []


@pytest.mark.parametrize("params", [{"writer_model": "logreg"}, {"top_n": "0"}, {"bogus": "1"}])
def test_report_rejects_bad_query(client, sorted_data, report_model, params):
    assert_error(client.get("/report", params=params), 422, "invalid_request")


def test_two_reports_at_once_gives_a_clear_status(app, client, sorted_data, report_model):
    report_model.gate = threading.Event()
    first: list = []
    other = TestClient(app, base_url=HOST, raise_server_exceptions=False)
    worker = threading.Thread(target=lambda: first.append(other.get("/report")))
    worker.start()
    try:
        assert report_model.entered.wait(5)
        assert_error(client.get("/report", params={"period": "M"}), 409, "report_running")
        assert client.get("/results").status_code == 200       # other routes still answer
    finally:
        report_model.gate.set()
        worker.join(10)
    assert first[0].status_code == 200


# --- GET /score ---------------------------------------------------------------------------------

LABELS_NAME = "my_labels.csv"


def write_labels_file(data_dir: Path, name: str = LABELS_NAME, labels: dict[str, str] | None = None) -> Path:
    labels = GROUP_OF if labels is None else labels
    path = data_dir / name
    pd.DataFrame(
        {"comment_id": list(labels), "label_a": list(labels.values()),
         "label_b": list(labels.values()), "label": list(labels.values())}
    ).to_csv(path, index=False)
    return path


def write_oof(data_dir: Path, labels_path: Path, synthetic: bool = True, groups: dict[str, str] | None = None) -> None:
    import hashlib
    import json

    groups = GROUP_OF if groups is None else groups
    pd.DataFrame(
        [(cid, group, "logreg") for cid, group in groups.items()], columns=["comment_id", "group", "model"]
    ).to_csv(data_dir / "oof_predictions.csv", index=False)
    meta = {"labels_file_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(), "synthetic": synthetic}
    (data_dir / "oof_predictions.json").write_text(json.dumps(meta))


def score_client(data_dir: Path, labels_file: str | None = LABELS_NAME, synthetic: bool = True) -> TestClient:
    settings = main.Settings(data_dir=data_dir, comments_file="comments.csv",
                             labels_file=labels_file, synthetic=synthetic)
    return TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)


def test_score_says_not_available_without_a_labels_setting_and_invents_nothing(client, data_dir):
    response = client.get("/score")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False and body["scores"] is None and body["per_group"] is None
    assert "FANVOICE_LABELS_FILE" in body["message"] and "not available" in body["message"].lower()
    assert body["synthetic"] is True and body["banner"] == SYNTHETIC_BANNER


def test_score_says_not_available_when_the_labels_file_is_missing(data_dir):
    body = score_client(data_dir).get("/score").json()
    assert body["available"] is False and body["scores"] is None
    assert "not found" in body["message"]


def test_score_with_perfect_gemma_answers_by_hand(data_dir):
    write_results(data_dir, full_results(E4B))
    write_labels_file(data_dir)
    response = score_client(data_dir).get("/score")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True and body["synthetic"] is True and body["banner"] == SYNTHETIC_BANNER
    assert body["n_labelled"] == 10 and body["n_scored"] == 10
    by_model = {row["model"]: row for row in body["scores"]}
    assert by_model[E4B]["accuracy"] == 1.0 and by_model[E4B]["n_scored"] == 10
    assert any(name.startswith("majority baseline") for name in by_model)
    assert set(body["not_scored"]) == {E2B, "logreg", "xgboost"}
    assert body["groups"] == GROUPS
    matrix = next(t for t in body["confusion"] if t["model"] == E4B)["rows"]
    assert matrix[GROUPS.index("praise")][GROUPS.index("praise")] == 2 and sum(map(sum, matrix)) == 10
    assert body["human"]["kappa"] == 1.0 and body["human"]["n"] == 10
    assert {row["model"] for row in body["coverage"]} >= {E4B, "logreg"}


def test_score_reads_the_ml_models_only_from_the_out_of_fold_file(data_dir):
    labels_path = write_labels_file(data_dir)
    # results.csv holds a "perfect" in-sample logreg; the honest out-of-fold file says all praise.
    write_results(data_dir, full_results("logreg"))
    write_oof(data_dir, labels_path, groups={cid: "praise" for cid in GROUP_OF})
    body = score_client(data_dir).get("/score").json()
    logreg = next(row for row in body["scores"] if row["model"] == "logreg")
    assert logreg["accuracy"] == pytest.approx(0.2)
    assert any("in-sample" in text for text in body["warnings"])


def test_undefined_numbers_are_null_not_nan(data_dir):
    write_results(data_dir, full_results(E4B))
    write_labels_file(data_dir)
    response = score_client(data_dir).get("/score")
    assert "NaN" not in response.text
    groups = {(row["model"], row["group"]): row for row in response.json()["per_group"]}
    assert groups[(E4B, "other")]["support"] == 1
    assert groups[(E4B, "other")]["precision"] == 1.0


def test_out_of_fold_file_from_other_labels_gives_score_failed(data_dir):
    labels_path = write_labels_file(data_dir)
    write_oof(data_dir, labels_path)
    write_labels_file(data_dir, labels={**GROUP_OF, "c3": "other"})   # the labels changed afterwards
    error = assert_error(score_client(data_dir).get("/score"), 422, "score_failed")
    assert "different labels file" in error["message"]


def test_synthetic_and_real_are_never_mixed_up_in_score(data_dir):
    labels_path = write_labels_file(data_dir)
    write_oof(data_dir, labels_path, synthetic=True)
    assert_error(score_client(data_dir, synthetic=False).get("/score"), 422, "score_failed")


def test_score_refuses_the_answer_key_through_the_api(data_dir):
    pd.DataFrame({"comment_id": list(GROUP_OF), "intended_group": list(GROUP_OF.values())}).to_csv(
        data_dir / "intended.csv", index=False
    )
    write_results(data_dir, full_results(E4B))
    error = assert_error(score_client(data_dir, labels_file="intended.csv").get("/score"), 422, "score_failed")
    assert "intended" in error["message"]


def test_score_without_a_comment_table_still_works(data_dir):
    write_results(data_dir, full_results(E4B))
    write_labels_file(data_dir)
    (data_dir / "comments.csv").unlink()
    body = score_client(data_dir).get("/score").json()
    assert body["available"] is True
    assert any("mixed-language split is not shown" in text for text in body["warnings"])


@pytest.mark.parametrize("name", ["../labels.csv", "sub/labels.csv", "labels.txt", "", "  "])
def test_bad_labels_file_names_are_rejected_in_settings(data_dir, name):
    with pytest.raises(ValueError):
        main.Settings(data_dir=data_dir, labels_file=name)


def test_labels_file_setting_comes_from_the_environment(data_dir):
    assert main.load_settings({"FANVOICE_LABELS_FILE": "mine.csv"}).labels_file == "mine.csv"
    assert main.load_settings({}).labels_file is None
    with pytest.raises(main.SettingsError, match="labels_file"):
        main.load_settings({"FANVOICE_LABELS_FILE": "../x.csv"})


def test_score_response_holds_no_comment_text_or_username(data_dir):
    write_results(data_dir, full_results(E4B))
    write_labels_file(data_dir)
    text = score_client(data_dir).get("/score").text
    for private in [*COMMENT_TEXTS, *USERNAMES]:
        assert private not in text


def test_score_never_writes_a_file(data_dir):
    write_results(data_dir, full_results(E4B))
    labels_path = write_labels_file(data_dir)
    before = sorted((p.name, p.stat().st_mtime_ns) for p in data_dir.iterdir())
    labels_before = labels_path.read_bytes()
    score_client(data_dir).get("/score")
    assert sorted((p.name, p.stat().st_mtime_ns) for p in data_dir.iterdir()) == before
    assert labels_path.read_bytes() == labels_before


# --- Nothing private leaves ---------------------------------------------------------------------

def test_no_comment_text_or_username_in_any_response(app, client, sorted_data, sort_model, report_model):
    calls = [
        ("get", "/results", {}), ("get", "/results", {"params": {"period": "M", "top_n": 50}}),
        ("get", "/results", {"params": {"model": E2B}}), ("get", "/results", {"params": {"top_n": "x"}}),
        ("get", "/report", {}), ("get", "/report", {"params": {"period": "M"}}),
        ("get", "/score", {}), ("get", "/sort/status", {}), ("get", "/nothing", {}),
        ("post", "/results", {}), ("post", "/sort", {"json": {"model": "x"}}),
        ("post", "/sort", {"json": {"model": E2B}}), ("post", "/sort", {"json": {}}),
        ("get", "/results", {"params": {"model": "logreg"}}),
    ]
    seen = []
    for method, path, kwargs in calls:
        response = getattr(client, method)(path, **kwargs)
        seen.append(response)
        if path == "/sort" and response.status_code == 202:
            wait_sort_finished(client)
    report_model.reply = "- 999 comments"
    seen.append(client.get("/report", params={"top_n": 7}))
    sort_model.error = RuntimeError(f"{SECRET} {COMMENT_TEXTS[0]}")
    client.post("/sort", json={"model": "gemma4:e2b", "limit": 2})
    wait_sort_finished(client)
    seen.append(client.get("/sort/status"))

    assert len(seen) > 10
    complaint_texts = {row[4] for row in COMMENTS if GROUP_OF[row[0]] == "complaint"}
    for response in seen:
        body_text = response.text
        # The one allowed exception: /results quotes the most-liked complaints in top_complaints, nowhere else.
        if response.request.url.path == "/results" and response.status_code == 200:
            body = response.json()
            quotes = {row["text"] for row in body.pop("top_complaints")}
            assert quotes <= complaint_texts
            body_text = json.dumps(body)
        haystack = body_text + str(dict(response.headers))
        for secret in [*COMMENT_TEXTS, *USERNAMES, SECRET, "spam.example"]:
            assert secret not in haystack, f"{secret!r} leaked from {response.request.url}"


def test_the_collector_dropped_the_username_column(data_dir):
    table = collector.load_comments(data_dir / "comments.csv", data_dir)
    assert "username" not in table.columns


# --- Local only ---------------------------------------------------------------------------------

def test_cors_allows_the_frontend_and_nothing_else(client, sorted_data):
    ok = client.options("/results", headers={"Origin": FRONTEND, "Access-Control-Request-Method": "GET"})
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == FRONTEND
    assert "access-control-allow-credentials" not in ok.headers
    allowed = ok.headers["access-control-allow-methods"]
    assert "GET" in allowed and "POST" in allowed and "DELETE" not in allowed

    bad = client.options("/results", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers

    simple = client.get("/results", headers={"Origin": "http://evil.example"})
    assert simple.status_code == 200 and "access-control-allow-origin" not in simple.headers
    mine = client.get("/results", headers={"Origin": "http://localhost:8080"})
    assert mine.headers["access-control-allow-origin"] == "http://localhost:8080"


def test_other_host_names_are_refused(client):
    assert client.get("/score", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/score", headers={"Host": "localhost:8000"}).status_code == 200
    assert client.get("/score", headers={"Host": "127.0.0.1:8000"}).status_code == 200


def test_api_docs_pages_are_off(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert_error(client.get(path), 404, "not_found")


def test_unknown_route_and_wrong_method_use_the_error_shape(client):
    assert_error(client.get("/nope"), 404, "not_found")
    assert_error(client.post("/results"), 405, "method_not_allowed")
    assert_error(client.get("/sort"), 405, "method_not_allowed")


def test_unexpected_error_is_generic(app, client, sorted_data, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError(f"{SECRET} {COMMENT_TEXTS[0]}")

    monkeypatch.setattr(main.counts, "build_counts", explode)
    error = assert_error(client.get("/results"), 500, "internal_error")
    assert SECRET not in str(error) and COMMENT_TEXTS[0] not in str(error)


# --- Settings -----------------------------------------------------------------------------------

def test_default_settings_are_synthetic_and_local():
    settings = main.load_settings({})
    assert settings.synthetic is True and settings.comments_file == "sample_synth.csv"
    assert settings.frontend_origins == ("http://127.0.0.1:8080", "http://localhost:8080")
    assert settings.port == 8000 and settings.results_path.name == "results.csv"
    assert settings.data_dir == collector.DATA_DIR


def test_settings_from_the_environment():
    settings = main.load_settings({
        "FANVOICE_DATA_FILE": "mine.xlsx", "FANVOICE_DATA_IS_SYNTHETIC": "false",
        "FANVOICE_FRONTEND_ORIGINS": "http://localhost:5173, http://127.0.0.1:5173/", "FANVOICE_PORT": "9000",
    })
    assert settings.comments_file == "mine.xlsx" and settings.synthetic is False
    assert settings.frontend_origins == ("http://localhost:5173", "http://127.0.0.1:5173")
    assert settings.port == 9000


@pytest.mark.parametrize("env", [
    {"FANVOICE_FRONTEND_ORIGINS": "*"},
    {"FANVOICE_FRONTEND_ORIGINS": "http://example.com"},
    {"FANVOICE_FRONTEND_ORIGINS": "http://localhost:8080.evil.com"},
    {"FANVOICE_FRONTEND_ORIGINS": "https://127.0.0.1:8080"},
    {"FANVOICE_FRONTEND_ORIGINS": "http://127.0.0.1:8080,http://0.0.0.0:8080"},
    {"FANVOICE_DATA_FILE": "../secret.csv"}, {"FANVOICE_DATA_FILE": "/etc/passwd.csv"},
    {"FANVOICE_DATA_FILE": "raw/other.csv"}, {"FANVOICE_DATA_FILE": "notes.txt"},
    {"FANVOICE_DATA_IS_SYNTHETIC": "maybe"}, {"FANVOICE_PORT": "abc"}, {"FANVOICE_PORT": "80"},
])
def test_bad_settings_stop_the_app_with_a_clear_message(env):
    with pytest.raises(main.SettingsError) as info:
        main.load_settings(env)
    assert str(info.value)


# --- Starting the server ------------------------------------------------------------------------

def test_launcher_listens_on_localhost_with_one_worker(monkeypatch):
    seen = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda *a, **k: seen.append((a, k))))
    assert main.main([]) == 0
    (args, kwargs), = seen
    assert args == (main.app,)
    assert kwargs["host"] == "127.0.0.1" and kwargs["workers"] == 1
    assert kwargs["port"] == main.app.state.hub.settings.port

    seen.clear()
    main.main(["--port", "9001"])
    assert seen[0][1]["port"] == 9001 and seen[0][1]["host"] == "127.0.0.1"


@pytest.mark.parametrize("argv", [["--host", "0.0.0.0"], ["--port", "80"], ["--port", "70000"]])
def test_launcher_has_no_way_to_leave_localhost(monkeypatch, argv):
    seen = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda *a, **k: seen.append(k)))
    with pytest.raises(SystemExit):
        main.main(argv)
    assert seen == []


# --- Rules about this file ----------------------------------------------------------------------

def test_main_never_talks_to_the_model_or_reads_the_answer_key():
    source = Path(main.__file__).read_text(encoding="utf-8").lower()
    assert "ollama" not in source
    assert "ask_model" not in source
    for answer_key in ("intended.csv", "labels.csv", "labels.xlsx", "data/synth", "synth/"):
        assert answer_key not in source


def test_a_sort_never_touches_the_real_data_folder(client, data_dir, sort_model):
    real = collector.DATA_DIR / "results.csv"
    before = (real.exists(), real.stat().st_mtime_ns if real.exists() else None)
    client.post("/sort", json={"model": E2B})
    wait_sort_finished(client)
    after = (real.exists(), real.stat().st_mtime_ns if real.exists() else None)
    assert before == after


# --- Choosing which comments to sort (pick) -------------------------------------------------------

def sorted_ids(data_dir: Path) -> list[str]:
    path = data_dir / "results.csv"
    return pd.read_csv(path, dtype=str)["comment_id"].tolist() if path.exists() else []


def sort_and_wait(client, body: dict) -> dict:
    response = client.post("/sort", json=body)
    assert response.status_code == 202, response.text
    return wait_sort_finished(client)


def test_a_random_pick_needs_a_limit(client, data_dir, sort_model):
    error = assert_error(client.post("/sort", json={"pick": "random"}), 422, "limit_needed")
    assert "limit" in error["message"]
    assert sort_model.calls == []


def test_a_random_pick_takes_that_many_in_file_order_and_is_the_same_every_time(client, data_dir, sort_model):
    status = sort_and_wait(client, {"model": E4B, "pick": "random", "limit": 4})
    assert status["state"] == "done" and status["total"] == 4 and status["pick"] == "random"
    first = sorted_ids(data_dir)
    assert len(first) == 4 and len(set(first)) == 4
    file_order = [row[0] for row in COMMENTS]
    assert first == sorted(first, key=file_order.index)

    (data_dir / "results.csv").unlink()
    sort_and_wait(client, {"model": E4B, "pick": "random", "limit": 4})
    assert sorted_ids(data_dir) == first


def test_a_random_pick_is_not_just_the_first_comments(client, data_dir, sort_model):
    sort_and_wait(client, {"model": E4B, "pick": "random", "limit": 4})
    assert sorted_ids(data_dir) != ["c1", "c2", "c3", "c4"]


def test_a_random_pick_bigger_than_the_file_sorts_everything(client, data_dir, sort_model):
    status = sort_and_wait(client, {"model": E4B, "pick": "random", "limit": 500})
    assert status["total"] == 10


def test_the_default_pick_is_still_the_first_comments(client, data_dir, sort_model):
    status = sort_and_wait(client, {"model": E4B, "limit": 3})
    assert status["pick"] == "first" and sorted_ids(data_dir) == ["c1", "c2", "c3"]


def test_a_bad_pick_is_refused(client, data_dir, sort_model):
    assert_error(client.post("/sort", json={"pick": "newest"}), 422, "invalid_request")


def test_picking_the_labelled_comments_without_a_labels_file_says_why(client, data_dir, sort_model):
    error = assert_error(client.post("/sort", json={"pick": "labelled"}), 422, "no_labels")
    assert "FANVOICE_LABELS_FILE" in error["message"]
    assert sort_model.calls == []


def test_picking_the_labelled_comments_with_a_missing_labels_file_says_why(data_dir, sort_model):
    assert_error(score_client(data_dir).post("/sort", json={"pick": "labelled"}), 422, "no_labels")


def test_the_labelled_pick_sorts_only_the_comments_that_have_a_label(data_dir, sort_model):
    write_labels_file(data_dir, labels={"c2": "praise", "c5": "content request", "c9": "other", "zz": "spam"})
    client = score_client(data_dir)
    status = sort_and_wait(client, {"model": E4B, "pick": "labelled"})
    assert status["total"] == 3 and status["pick"] == "labelled"
    assert sorted_ids(data_dir) == ["c2", "c5", "c9"]


def test_the_labelled_pick_obeys_the_limit(data_dir, sort_model):
    write_labels_file(data_dir, labels={"c2": "praise", "c5": "content request", "c9": "other"})
    sort_and_wait(score_client(data_dir), {"model": E4B, "pick": "labelled", "limit": 2})
    assert sorted_ids(data_dir) == ["c2", "c5"]


def test_the_labelled_pick_with_labels_for_other_comments_only_says_so(data_dir, sort_model):
    write_labels_file(data_dir, labels={"nope1": "praise", "nope2": "spam"})
    assert_error(score_client(data_dir).post("/sort", json={"pick": "labelled"}), 422, "no_comments")


def test_the_labelled_pick_refuses_the_synthetic_answer_key(data_dir, sort_model):
    pd.DataFrame({"comment_id": list(GROUP_OF), "intended_group": list(GROUP_OF.values())}).to_csv(
        data_dir / "intended.csv", index=False)
    error = assert_error(score_client(data_dir, labels_file="intended.csv").post("/sort", json={"pick": "labelled"}),
                         422, "score_failed")
    assert "intended" in error["message"]
    assert sort_model.calls == []


def test_the_labelled_pick_never_changes_the_labels_file(data_dir, sort_model):
    path = write_labels_file(data_dir)
    before = path.read_bytes()
    sort_and_wait(score_client(data_dir), {"model": E4B, "pick": "labelled"})
    assert path.read_bytes() == before


# --- Several comments at once -----------------------------------------------------------------------

def test_sort_workers_default_to_one_and_come_from_the_environment():
    assert main.load_settings({}).sort_workers == 1
    assert main.load_settings({"FANVOICE_SORT_WORKERS": "3"}).sort_workers == 3


@pytest.mark.parametrize("value", ["0", "9", "-1", "two", "2.5"])
def test_bad_worker_settings_stop_the_app_with_a_clear_message(value):
    with pytest.raises(main.SettingsError, match="sort_workers|FANVOICE_SORT_WORKERS"):
        main.load_settings({"FANVOICE_SORT_WORKERS": value})


def test_sorting_with_workers_gives_the_same_results_file_as_one_worker(data_dir, sort_model, tmp_path):
    def run(workers: int) -> bytes:
        folder = tmp_path / f"w{workers}"
        folder.mkdir()
        write_comments(folder)
        settings = main.Settings(data_dir=folder, comments_file="comments.csv", sort_workers=workers)
        client = TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)
        assert sort_and_wait(client, {"model": E4B})["state"] == "done"
        return (folder / "results.csv").read_bytes()

    assert run(1) == run(4)


def test_workers_make_the_progress_chunks_bigger(data_dir, sort_model, monkeypatch):
    monkeypatch.setattr(main, "SORT_CHUNK_SIZE", 2)
    seen = []
    real = sorter.sort_comments

    def spy(table, **kwargs):
        seen.append((len(table), kwargs["workers"]))
        return real(table, **kwargs)

    monkeypatch.setattr(sorter, "sort_comments", spy)
    settings = main.Settings(data_dir=data_dir, comments_file="comments.csv", sort_workers=3)
    client = TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)
    sort_and_wait(client, {"model": E4B})
    assert seen == [(6, 3), (4, 3)]


# --- GET /status ---------------------------------------------------------------------------------------

def server_has(monkeypatch, installed: list[str], running: bool = True) -> None:
    monkeypatch.setattr(ai, "check_ollama", lambda: {"running": running, "installed": installed})


def test_status_says_ready_when_the_model_is_installed(client, monkeypatch):
    server_has(monkeypatch, [E4B, E2B])
    body = client.get("/status").json()
    assert body["can_sort"] is True and body["model_server_running"] is True
    assert body["default_model"] == E4B
    assert body["models"] == [
        {"name": "logreg", "installed": False}, {"name": E4B, "installed": True}, {"name": E2B, "installed": True},
    ]
    assert body["default_sort_model"] == E4B and body["brief_ready"] is True
    assert body["comments_file"] == "comments.csv" and body["comments_file_found"] is True
    assert body["labels_file_set"] is False and body["sort_workers"] == 1
    assert body["message"].startswith("Ready") and body["synthetic"] is True and body["banner"] == SYNTHETIC_BANNER


def test_status_says_what_to_do_when_the_model_server_is_off(client, monkeypatch):
    server_has(monkeypatch, [], running=False)
    body = client.get("/status").json()
    assert body["can_sort"] is False and body["model_server_running"] is False
    assert "not running" in body["message"] and "ollama serve" in body["message"]


def test_status_says_which_model_to_install(client, monkeypatch):
    server_has(monkeypatch, [E2B])
    body = client.get("/status").json()
    assert body["can_sort"] is False
    assert body["message"] == f"The model {E4B} is not installed. Run: ollama pull {E4B}"
    assert {"name": E4B, "installed": False} in body["models"]


def test_status_follows_the_model_setting(client, monkeypatch):
    server_has(monkeypatch, [E2B])
    monkeypatch.setenv(ai.MODEL_ENV_VAR, E2B)
    body = client.get("/status").json()
    assert body["can_sort"] is True and body["default_model"] == E2B


def test_status_with_a_bad_model_setting_explains_it(client, monkeypatch):
    server_has(monkeypatch, [E4B])
    monkeypatch.setenv(ai.MODEL_ENV_VAR, "gpt-4")
    body = client.get("/status").json()
    assert body["can_sort"] is False and body["default_model"] is None
    assert ai.MODEL_ENV_VAR in body["message"]


def test_status_says_when_the_comments_file_is_missing(data_dir, monkeypatch):
    server_has(monkeypatch, [E4B])
    settings = main.Settings(data_dir=data_dir, comments_file="gone.csv")
    body = TestClient(main.create_app(settings), base_url=HOST).get("/status").json()
    assert body["can_sort"] is False and body["comments_file_found"] is False
    assert body["message"].startswith("Ready") and "gone.csv was not found" in body["message"]


def test_status_shows_no_comment_text_and_no_paths(client, monkeypatch, data_dir):
    server_has(monkeypatch, [E4B])
    text = client.get("/status").text
    for secret in [*COMMENT_TEXTS, *USERNAMES, str(data_dir)]:
        assert secret not in text


# --- The page is served by the backend ------------------------------------------------------------

def test_the_page_and_its_files_are_served_from_one_address(client):
    for url, kind in [("/", "text/html"), ("/index.html", "text/html"), ("/app.js", "javascript"),
                      ("/style.css", "text/css"), ("/vendor/chart.umd.min.js", "javascript")]:
        response = client.get(url)
        assert response.status_code == 200, url
        assert kind in response.headers["content-type"], url
        assert response.headers["cache-control"] == "no-cache"
    assert client.get("/").content == (main.FRONTEND_DIR / "index.html").read_bytes()
    assert client.get("/app.js").content == (main.FRONTEND_DIR / "app.js").read_bytes()


def test_only_page_files_are_served_never_data_or_code(client, data_dir):
    for url in ["/data/results.csv", "/results.csv", "/comments.csv", "/backend/main.py", "/main.py", "/.env",
                "/../.env", "/%2e%2e/.env", "/vendor/", "/vendor", "/frontend/app.js", "/RULES.md", "/CLAUDE.md"]:
        response = client.get(url)
        assert response.status_code in (404, 405), url
        assert "SECRETTEXT" not in response.text and "narwhal" not in response.text


def test_wrong_methods_on_page_files_are_refused(client):
    assert_error(client.post("/app.js", json={}), 405, "method_not_allowed")
    assert_error(client.get("/sort"), 405, "method_not_allowed")


def test_the_page_serving_never_hides_an_api_route(client, sorted_data):
    assert client.get("/results").status_code == 200
    assert client.get("/sort/status").status_code == 200
    assert client.get("/status").status_code == 200


def test_only_frontend_page_files_are_picked_up(data_dir, tmp_path):
    folder = tmp_path / "site"
    (folder / "vendor").mkdir(parents=True)
    (folder / "index.html").write_text("<p>home</p>")
    (folder / "app.js").write_text("// js")
    (folder / "vendor" / "lib.js").write_text("// lib")
    (folder / "notes.txt").write_text("private notes")
    (folder / "data.csv").write_text("a,b")
    (folder / ".secret.js").write_text("// hidden")
    (folder / "link.js").symlink_to(data_dir / "comments.csv")
    settings = main.Settings(data_dir=data_dir, comments_file="comments.csv", frontend_dir=folder)
    site = TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)
    assert site.get("/").text == "<p>home</p>"
    assert site.get("/vendor/lib.js").status_code == 200
    for url in ["/notes.txt", "/data.csv", "/.secret.js", "/link.js"]:
        assert site.get(url).status_code == 404, url


def test_a_missing_frontend_folder_does_not_stop_the_api(data_dir, tmp_path):
    settings = main.Settings(data_dir=data_dir, comments_file="comments.csv", frontend_dir=tmp_path / "nope")
    site = TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)
    assert site.get("/sort/status").status_code == 200
    assert_error(site.get("/"), 404, "not_found")


def test_sorting_from_the_page_the_backend_serves_is_allowed(client, data_dir, sort_model):
    # The browser sends the page's own address as Origin.
    assert client.post("/sort", json={"model": E4B}, headers={"Origin": HOST}).status_code == 202
    wait_sort_finished(client)


def test_sorting_from_another_site_is_still_refused_with_a_matching_host_trick(client, data_dir, sort_model):
    for origin in ["http://evil.example", "http://127.0.0.1.evil.example", "https://127.0.0.1", "null"]:
        assert_error(client.post("/sort", json={}, headers={"Origin": origin}), 403, "origin_not_allowed")
    assert sort_model.calls == []


# --- The launcher --------------------------------------------------------------------------------------

class FakeTimer:
    started: list = []

    def __init__(self, delay, function, args=()):
        self.delay, self.function, self.args, self.daemon = delay, function, args, False

    def start(self):
        FakeTimer.started.append(self)


def run_launcher(monkeypatch, argv):
    FakeTimer.started = []
    seen = []
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace(run=lambda *a, **k: seen.append(k)))
    monkeypatch.setattr(main.threading, "Timer", FakeTimer)
    assert main.main(argv) == 0
    return seen


def test_the_launcher_says_where_the_page_is_and_whether_the_model_is_ready(monkeypatch, capsys):
    server_has(monkeypatch, [E4B])
    run_launcher(monkeypatch, ["--port", "9001"])
    out = capsys.readouterr().out
    assert "Ready" in out and "http://127.0.0.1:9001" in out
    assert FakeTimer.started == []


def test_the_launcher_tells_you_what_to_do_when_the_model_server_is_off(monkeypatch, capsys):
    server_has(monkeypatch, [], running=False)
    run_launcher(monkeypatch, [])
    assert "not running" in capsys.readouterr().out


def test_open_opens_the_page_in_the_browser_after_a_moment(monkeypatch):
    server_has(monkeypatch, [E4B])
    opened = []
    monkeypatch.setattr(main.webbrowser, "open", lambda url: opened.append(url))
    seen = run_launcher(monkeypatch, ["--open", "--port", "9002"])
    (timer,) = FakeTimer.started
    assert timer.function is main.webbrowser.open and timer.args == ("http://127.0.0.1:9002",)
    assert timer.daemon is True and timer.delay > 0
    assert opened == [] and seen[0]["host"] == "127.0.0.1"


# --- Adding your own comments: /upload, /paste, /datasets ---------------------------------------------------------

UPLOAD_ROWS = pd.DataFrame({
    "commentId": ["u1", "u2", "u3"], "author": ["Upload_Person_One", "Upload_Person_Two", "Upload_Person_Three"],
    "text": ["Please make a video about kayaks", "The intro felt long, platypus", "Lovely work, thank you"],
    "likeCount": [5, 1, 0], "publishedAt": ["2026-05-01T10:00:00Z"] * 3, "videoId": ["w1", "w1", "w2"],
})


def upload(client, content: bytes | None = None, name: str = "My Channel.csv", synthetic: str | None = "false", **extra):
    params = {"name": name, **extra}
    if synthetic is not None:
        params["synthetic"] = synthetic
    body = UPLOAD_ROWS.to_csv(index=False).encode() if content is None else content
    return client.post("/upload", params=params, content=body, headers={"Content-Type": "application/octet-stream"})


def added_id(response) -> str:
    assert response.status_code == 201, response.text
    return response.json()["dataset"]["id"]


def test_the_demo_is_the_only_set_at_first(client):
    body = client.get("/datasets").json()
    assert body["active"] == "demo" and len(body["datasets"]) == 1
    demo = body["datasets"][0]
    assert demo["id"] == "demo" and demo["kind"] == "demo" and demo["synthetic"] is True and demo["active"] is True
    assert "made up" in demo["name"]


def test_an_uploaded_file_is_added_cleaned_and_becomes_the_active_set(client, data_dir):
    response = upload(client)
    body = response.json()
    assert response.status_code == 201
    dataset = body["dataset"]
    assert dataset["name"] == "My Channel" and dataset["synthetic"] is False and dataset["kind"] == "upload"
    assert dataset["comments"] == 3 and dataset["active"] is True
    assert body["cleaning"]["kept"] == 3
    assert [d["id"] for d in body["datasets"]] == ["demo", dataset["id"]]
    assert client.get("/datasets").json()["active"] == dataset["id"]
    assert [p.name for p in (data_dir / "uploads").iterdir()] == [dataset["id"]]


def test_no_username_or_comment_text_comes_back_from_an_upload(client):
    text = upload(client).text
    for secret in ["Upload_Person_One", "Upload_Person_Two", "Lovely work", "kayaks", "platypus"]:
        assert secret not in text


def test_real_or_synthetic_must_be_said_and_must_be_a_boolean(client, data_dir):
    assert_error(upload(client, synthetic=None), 422, "invalid_request")
    assert_error(upload(client, synthetic="maybe"), 422, "invalid_request")
    assert not (data_dir / "uploads").exists()


def test_the_banner_follows_the_set_that_is_showing(client):
    assert client.get("/sort/status").json()["banner"] == SYNTHETIC_BANNER
    real = added_id(upload(client, synthetic="false"))
    status = client.get("/sort/status").json()
    assert status["synthetic"] is False and status["banner"] is None
    fake = added_id(upload(client, synthetic="true", name="demo2.csv"))
    assert client.get("/sort/status").json()["banner"] == SYNTHETIC_BANNER
    client.post(f"/datasets/{real}/activate")
    assert client.get("/sort/status").json()["banner"] is None
    client.post("/datasets/demo/activate")
    assert client.get("/sort/status").json()["banner"] == SYNTHETIC_BANNER and fake != real


@pytest.mark.parametrize("name,content,status,code", [
    ("notes.txt", b"hello", 422, "bad_file_type"),
    ("x.csv", b"", 422, "empty_file"),
    ("x.csv", b"author,likes\nx,1\n", 422, "bad_file"),
    ("x.csv", b"comment\nfine\nhas, a comma\n", 422, "bad_file"),
    ("x.xlsx", b"not a spreadsheet", 422, "bad_file"),
])
def test_bad_uploads_say_why_and_keep_nothing(client, data_dir, name, content, status, code):
    error = assert_error(upload(client, content, name=name), status, code)
    assert ".incoming" not in error["message"]
    assert not (data_dir / "uploads").exists() or list((data_dir / "uploads").iterdir()) == []
    assert client.get("/datasets").json()["active"] == "demo"


def test_a_file_over_the_size_limit_is_refused_before_it_is_read(client, data_dir, monkeypatch):
    monkeypatch.setitem(main.BODY_LIMITS, "/upload", 200)
    assert_error(upload(client, b"text\n" + b"a" * 300), 413, "too_large")
    assert not (data_dir / "uploads").exists()


def test_only_upload_and_paste_take_big_bodies(client, data_dir, sort_model):
    big = b'{"model": "' + b"x" * 5000 + b'"}'
    assert_error(client.post("/sort", content=big, headers={"Content-Type": "application/json"}), 413, "too_large")


def test_uploads_are_refused_from_another_website(client, data_dir):
    assert_error(client.post("/upload", params={"name": "x.csv", "synthetic": "false"}, content=b"text\nhi\n",
                             headers={"Origin": "http://evil.example"}), 403, "origin_not_allowed")
    assert client.post("/upload", params={"name": "x.csv", "synthetic": "false"}, content=b"text\nhello there\n",
                       headers={"Origin": HOST}).status_code == 201


def test_sorting_an_added_set_uses_its_own_results_and_leaves_the_demo_alone(client, data_dir, sort_model):
    write_results(data_dir, full_results())
    demo_before = (data_dir / "results.csv").read_bytes()
    set_id = added_id(upload(client))
    status = sort_and_wait(client, {"model": E4B})
    assert status["state"] == "done" and status["total"] == 3
    assert (data_dir / "uploads" / set_id / "results.csv").is_file()
    assert (data_dir / "results.csv").read_bytes() == demo_before
    assert pd.read_csv(data_dir / "uploads" / set_id / "results.csv", dtype=str)["comment_id"].tolist() == ["u1", "u2", "u3"]


def test_results_for_an_added_set_count_only_its_own_comments(client, data_dir, sort_model):
    sort_model.reply = "complaint"
    added_id(upload(client))
    sort_and_wait(client, {"model": E4B})
    body = client.get("/results").json()
    assert body["synthetic"] is False and body["banner"] is None
    assert sum(row["count"] for row in body["group_counts"]) == 3
    assert next(row for row in body["group_counts"] if row["group"] == "complaint")["count"] == 3
    assert {row["video_id"] for row in body["complaints_per_video"]} == {"w1", "w2"}
    client.post("/datasets/demo/activate")
    assert client.get("/results").status_code == 404            # the demo has no results in this test folder


def test_an_added_set_without_labels_says_how_to_make_them(data_dir, sort_model):
    write_labels_file(data_dir)                      # the demo has labels; the added set does not
    client = score_client(data_dir)
    set_id = added_id(upload(client))
    body = client.get("/score").json()
    assert body["available"] is False and body["scores"] is None
    assert f"backend.labelsheet --set {set_id}" in body["message"] and f"backend.labelmerge merge --set {set_id}" in body["message"]
    assert "not made-up" not in body["message"] and "No numbers are shown" in body["message"]


def test_the_labelled_pick_does_not_work_on_an_added_set(data_dir, sort_model):
    write_labels_file(data_dir)
    client = score_client(data_dir)
    added_id(upload(client))
    assert_error(client.post("/sort", json={"pick": "labelled"}), 422, "no_labels")


def test_switching_sets(client, data_dir):
    first = added_id(upload(client, name="first.csv"))
    second = added_id(upload(client, name="second.csv"))
    assert client.get("/datasets").json()["active"] == second
    body = client.post(f"/datasets/{first}/activate").json()
    assert body["active"] == first and [d["active"] for d in body["datasets"]].count(True) == 1
    assert client.post("/datasets/demo/activate").json()["active"] == "demo"
    assert_error(client.post("/datasets/abcdefabcdef/activate"), 404, "not_found")
    assert_error(client.post("/datasets/NOT-AN-ID/activate"), 422, "bad_id")


def test_deleting_a_set_removes_it_and_returns_to_the_demo(client, data_dir):
    keep = added_id(upload(client, name="keep.csv"))
    gone = added_id(upload(client, name="gone.csv"))
    body = client.delete(f"/datasets/{gone}").json()
    assert body["active"] == "demo" and [d["id"] for d in body["datasets"]] == ["demo", keep]
    assert not (data_dir / "uploads" / gone).exists() and (data_dir / "uploads" / keep).is_dir()
    assert client.delete(f"/datasets/{keep}").json()["datasets"][0]["id"] == "demo"
    assert_error(client.delete(f"/datasets/{keep}"), 404, "not_found")
    assert_error(client.delete("/datasets/demo"), 422, "bad_id")
    assert_error(client.delete("/datasets/NOT-AN-ID"), 422, "bad_id")


def test_deleting_or_switching_or_adding_is_refused_while_a_sort_runs(client, data_dir, sort_model):
    set_id = added_id(upload(client))
    sort_model.gate = threading.Event()
    client.post("/sort", json={"model": E4B})
    assert sort_model.entered.wait(5)
    try:
        assert_error(client.delete(f"/datasets/{set_id}"), 409, "sort_running")
        assert_error(client.post("/datasets/demo/activate"), 409, "sort_running")
        assert_error(upload(client), 409, "sort_running")
        assert_error(client.post("/paste", json={"text": "hello", "synthetic": False}), 409, "sort_running")
    finally:
        sort_model.gate.set()
    wait_sort_finished(client)
    assert (data_dir / "uploads" / set_id).is_dir()


def test_deleting_and_switching_from_another_website_is_refused(client, data_dir):
    set_id = added_id(upload(client))
    evil = {"Origin": "http://evil.example"}
    assert_error(client.delete(f"/datasets/{set_id}", headers=evil), 403, "origin_not_allowed")
    assert_error(client.post("/datasets/demo/activate", headers=evil), 403, "origin_not_allowed")
    assert (data_dir / "uploads" / set_id).is_dir()


def test_pasted_comments_become_a_set(client):
    response = client.post("/paste", json={"text": "Great video\nReply\n3 days ago\nPlease make one on kayaks\n",
                                           "synthetic": False, "title": "Pasted from Studio"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["dataset"]["name"] == "Pasted from Studio" and body["dataset"]["kind"] == "paste"
    assert body["dataset"]["comments"] == 2 and body["cleaning"]["skipped_page_lines"] == 2
    assert client.get("/datasets").json()["active"] == body["dataset"]["id"]


@pytest.mark.parametrize("body,status,code", [
    ({"text": "hello"}, 422, "invalid_request"),                                   # no real-or-synthetic answer
    ({"text": "hello", "synthetic": "maybe"}, 422, "invalid_request"),
    ({"text": "hello", "synthetic": False, "extra": 1}, 422, "invalid_request"),
    ({"text": "Reply\n3 days ago", "synthetic": False}, 422, "no_comments"),
    ({"text": "", "synthetic": False}, 422, "no_comments"),
])
def test_bad_pastes_are_refused(client, data_dir, body, status, code):
    assert_error(client.post("/paste", json=body), status, code)
    assert client.get("/datasets").json()["active"] == "demo"


def test_added_sets_survive_a_restart_but_the_demo_is_shown_first(client, data_dir, settings):
    set_id = added_id(upload(client))
    again = TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)
    body = again.get("/datasets").json()
    assert body["active"] == "demo" and [d["id"] for d in body["datasets"]] == ["demo", set_id]


def test_a_set_deleted_by_hand_sends_the_page_back_to_the_demo(client, data_dir):
    import shutil
    set_id = added_id(upload(client))
    shutil.rmtree(data_dir / "uploads" / set_id)
    assert client.get("/datasets").json()["active"] == "demo"
    assert client.get("/sort/status").json()["synthetic"] is True


def test_the_report_is_not_shared_between_sets(client, data_dir, sort_model, report_model):
    write_results(data_dir, full_results())
    first = client.get("/report", params={"model": E4B})
    assert first.status_code == 200 and first.json()["synthetic"] is True
    calls = len(report_model.calls)
    added_id(upload(client))
    sort_and_wait(client, {"model": E4B})
    # The same words about the demo's numbers are checked against the NEW set's tables and refused: the
    # demo's report was not handed back for the other set.
    second = client.get("/report", params={"model": E4B})
    assert_error(second, 502, "report_numbers_rejected")
    assert len(report_model.calls) == calls + 1


def test_the_status_check_follows_the_set_in_use(client, monkeypatch):
    server_has(monkeypatch, [E4B])
    assert client.get("/status").json()["comments_file"] == "comments.csv"
    added_id(upload(client))
    body = client.get("/status").json()
    assert body["comments_file_found"] is True and body["synthetic"] is False and body["can_sort"] is True


# --- Topics for comments that have no keyword list ----------------------------------------------------------

KAYAK_REQUESTS = [
    "Please make a video on kayak fishing", "Kayak fishing tutorial next please", "can you do kayak repair",
    "Please do a video on camping gear", "camping gear review please", "make one on baking bread",
    "Lovely work, thank you", "The intro felt long",
]


def kayak_upload(client, sort_model):
    rows = pd.DataFrame({"comment": KAYAK_REQUESTS})
    added_id(upload(client, rows.to_csv(index=False).encode(), name="kayaks.csv"))
    sort_model.reply = "content request"
    sort_and_wait(client, {"model": E4B})


def test_real_comments_get_topics_found_from_their_own_requests(client, data_dir, sort_model, monkeypatch):
    monkeypatch.setattr(main.counts, "TOPIC_KEYWORDS", {})
    kayak_upload(client, sort_model)
    body = client.get("/results").json()
    assert body["synthetic"] is False and body["topics_note"] == main.AUTO_TOPICS_NOTE
    assert [(row["topic"], row["comments"]) for row in body["top_requests"]] == [
        ("kayak", 3), ("camping gear", 2), ("kayak fishing", 2)]


def test_the_synthetic_plans_keywords_are_not_used_for_real_comments(client, data_dir, sort_model):
    # counts.TOPIC_KEYWORDS still holds the fictional channel's topics here (system design, react, ...).
    kayak_upload(client, sort_model)
    topics = {row["topic"] for row in client.get("/results").json()["top_requests"]}
    assert topics and not topics & {"system design", "react", "rust", "linux", "kubernetes", "flutter", "excel"}


def test_a_keyword_list_someone_wrote_for_real_comments_is_used_instead(client, data_dir, sort_model, monkeypatch):
    monkeypatch.setattr(main.counts, "TOPIC_KEYWORDS", {"boats": ["kayak"]})
    kayak_upload(client, sort_model)
    body = client.get("/results").json()
    assert [row["topic"] for row in body["top_requests"]] == ["boats"] and body["topics_note"] is None


def test_when_no_topic_is_shared_the_page_is_told_why(client, data_dir, sort_model, monkeypatch):
    monkeypatch.setattr(main.counts, "TOPIC_KEYWORDS", {})
    rows = pd.DataFrame({"comment": ["Please make a video on gardening", "do one on welding", "teach astronomy"]})
    added_id(upload(client, rows.to_csv(index=False).encode(), name="few.csv"))
    sort_model.reply = "content request"
    sort_and_wait(client, {"model": E4B})
    body = client.get("/results").json()
    assert body["top_requests"] == [] and body["topics_note"] == main.NO_TOPICS_NOTE


# --- Scoring a set you added, against its own hand labels -------------------------------------------------------

def set_dir(data_dir: Path, set_id: str) -> Path:
    return data_dir / "uploads" / set_id


def write_set_results(data_dir: Path, set_id: str, rows: list[tuple[str, str, str]]) -> None:
    pd.DataFrame([(cid, group, False, model) for cid, group, model in rows],
                 columns=["comment_id", "group", "is_mixed_language", "model"]).to_csv(set_dir(data_dir, set_id) / "results.csv", index=False)


def write_set_labels(data_dir: Path, set_id: str, labels: dict[str, str], extra: dict | None = None) -> Path:
    path = set_dir(data_dir, set_id) / "labels.csv"
    frame = pd.DataFrame({"comment_id": list(labels), "label_a": list(labels.values()),
                          "label_b": list(labels.values()), "label": list(labels.values())})
    for name, value in (extra or {}).items():
        frame[name] = value
    frame.to_csv(path, index=False)
    return path


SET_LABELS = {"u1": "content request", "u2": "complaint", "u3": "praise"}


def labelled_set(client, data_dir: Path, synthetic: str = "false") -> str:
    set_id = added_id(upload(client, synthetic=synthetic))
    write_set_labels(data_dir, set_id, SET_LABELS)
    write_set_results(data_dir, set_id, [("u1", "content request", E4B), ("u2", "praise", E4B), ("u3", "praise", E4B),
                                         ("u1", "content request", E2B), ("u2", "complaint", E2B), ("u3", "praise", E2B)])
    return set_id


def test_an_added_set_is_scored_against_its_own_labels_by_hand(data_dir):
    write_labels_file(data_dir)                                   # the demo's ten labels must not be used
    client = score_client(data_dir)
    labelled_set(client, data_dir)
    body = client.get("/score").json()
    assert body["available"] is True and body["n_labelled"] == 3 and body["n_scored"] == 3
    by_model = {row["model"]: row for row in body["scores"]}
    assert by_model[E4B]["accuracy"] == pytest.approx(2 / 3) and by_model[E2B]["accuracy"] == 1.0
    assert by_model[E4B]["n_scored"] == 3
    assert any(name.startswith("majority baseline") for name in by_model)
    assert body["human"]["n"] == 3 and body["human"]["kappa"] == 1.0
    matrix = next(t for t in body["confusion"] if t["model"] == E4B)["rows"]
    assert matrix[GROUPS.index("complaint")][GROUPS.index("praise")] == 1 and sum(map(sum, matrix)) == 3


def test_the_classical_models_are_not_scored_for_an_added_set_and_the_demos_predictions_are_not_used(data_dir):
    write_labels_file(data_dir)
    # The demo has out-of-fold predictions for logreg on ids that the set also uses: they must be ignored.
    write_oof(data_dir, data_dir / "my_labels.csv", groups={"u1": "praise", "u2": "praise", "u3": "praise"})
    client = score_client(data_dir)
    labelled_set(client, data_dir)
    body = client.get("/score").json()
    assert {row["model"] for row in body["scores"]} & {"logreg", "xgboost"} == set()
    assert set(body["not_scored"]) == {"logreg", "xgboost"}
    assert body["message"].startswith("Every model is scored on the same hand-labelled comments from this set")


def test_a_real_set_is_not_called_synthetic_and_a_made_up_set_is(data_dir):
    client = score_client(data_dir)
    labelled_set(client, data_dir, synthetic="false")
    real = client.get("/score").json()
    assert real["synthetic"] is False and real["banner"] is None and "synthetic" not in real["message"].lower()
    labelled_set(client, data_dir, synthetic="true")
    made_up = client.get("/score").json()
    assert made_up["synthetic"] is True and made_up["banner"] == SYNTHETIC_BANNER


def test_the_demo_and_an_added_set_never_share_labels_or_scores(data_dir):
    write_labels_file(data_dir)
    write_results(data_dir, full_results(E4B))
    client = score_client(data_dir)
    set_id = labelled_set(client, data_dir)
    assert client.get("/score").json()["n_labelled"] == 3
    client.post("/datasets/demo/activate")
    demo = client.get("/score").json()
    assert demo["n_labelled"] == 10 and demo["synthetic"] is True
    client.post(f"/datasets/{set_id}/activate")
    assert client.get("/score").json()["n_labelled"] == 3


def test_the_labelled_pick_works_on_a_set_that_has_labels(data_dir, sort_model):
    client = score_client(data_dir)
    set_id = added_id(upload(client))
    write_set_labels(data_dir, set_id, {"u1": "content request", "u3": "praise"})
    status = sort_and_wait(client, {"model": E4B, "pick": "labelled"})
    assert status["total"] == 2
    assert pd.read_csv(set_dir(data_dir, set_id) / "results.csv", dtype=str)["comment_id"].tolist() == ["u1", "u3"]
    assert client.get("/status").json()["labels_file_set"] is True


def test_the_demos_labels_file_is_not_the_labelled_pick_of_an_added_set(data_dir, sort_model):
    write_labels_file(data_dir)
    client = score_client(data_dir)
    added_id(upload(client))
    assert_error(client.post("/sort", json={"pick": "labelled"}), 422, "no_labels")
    assert client.get("/status").json()["labels_file_set"] is False


def test_the_answer_key_is_still_refused_as_a_sets_labels(data_dir):
    client = score_client(data_dir)
    set_id = added_id(upload(client))
    write_set_labels(data_dir, set_id, SET_LABELS, extra={"intended_group": "praise"})
    write_set_results(data_dir, set_id, [("u1", "praise", E4B)])
    assert_error(client.get("/score"), 422, "score_failed")


def test_deleting_a_set_removes_its_labels_too(data_dir):
    client = score_client(data_dir)
    set_id = labelled_set(client, data_dir)
    path = set_dir(data_dir, set_id) / "labels.csv"
    path.chmod(0o444)                                             # frozen labels are read-only
    client.delete(f"/datasets/{set_id}")
    assert not set_dir(data_dir, set_id).exists()



# --- GET /results?scope=: the same comments the sorter picks -----------------------------------------------------

BIG = 400   # more than 300, so a sample of 300 really is smaller than the whole set


def big_client(data_dir: Path, sorted_count: int = BIG, labels: dict[str, str] | None = None) -> TestClient:
    """A comments file of BIG rows; the first `sorted_count` of them sorted by gemma4:e4b."""
    rows = [(f"b{i}", "v1", "Video", "2026-06-01", f"comment {i}", i % 5, "user")
            for i in range(BIG)]
    pd.DataFrame(rows, columns=["comment_id", "video_id", "video_title", "published_at", "text",
                                "like_count", "username"]).to_csv(data_dir / "comments.csv", index=False)
    write_results(data_dir, [(f"b{i}", "praise" if i % 2 else "question", E4B) for i in range(sorted_count)])
    if labels is not None:
        write_labels_file(data_dir, labels=labels)
    settings = main.Settings(data_dir=data_dir, comments_file="comments.csv",
                             labels_file=LABELS_NAME if labels is not None else None)
    return TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)


def counted(body: dict) -> int:
    return next(row["count"] for row in body["coverage"] if row["item"] == "counted")


def test_results_cover_every_comment_unless_a_scope_is_asked_for(data_dir):
    client = big_client(data_dir)
    body = client.get("/results").json()
    assert body["scope"] == "all" and counted(body) == BIG
    assert client.get("/results", params={"scope": "all"}).json()["group_counts"] == body["group_counts"]


def test_a_scope_of_300_counts_only_those_300_comments(data_dir):
    body = big_client(data_dir).get("/results", params={"scope": "random-300"}).json()
    assert body["scope"] == "random-300"
    assert counted(body) == 300
    assert sum(row["count"] for row in body["group_counts"]) == 300
    coverage = {row["item"]: row["count"] for row in body["coverage"]}
    assert coverage["comments_in_table"] == 300 and coverage["not_sorted"] == 0
    assert coverage["results_not_in_comments"] == 0, "the results of the other comments are cut away too"


def test_a_scope_larger_than_the_set_is_just_the_whole_set(data_dir):
    body = big_client(data_dir).get("/results", params={"scope": "random-1000"}).json()
    assert counted(body) == BIG


def test_the_scope_is_the_same_sample_the_sorter_picks_and_does_not_change_between_calls(data_dir):
    big_client(data_dir)
    settings = main.Settings(data_dir=data_dir, comments_file="comments.csv")
    comments = main._load_comments(settings)
    picked = main._pick_comments(settings, comments, main.SortRequest(pick="random", limit=300))
    viewed = main._scope_comments(settings, comments, "random-300")
    again = main._scope_comments(settings, comments, "random-300")
    assert list(picked["comment_id"]) == list(viewed["comment_id"]) == list(again["comment_id"])
    assert len(viewed) == 300 and list(viewed.index) == sorted(viewed.index)


def test_the_part_of_a_scope_the_model_has_not_sorted_is_reported_as_not_sorted(data_dir):
    body = big_client(data_dir, sorted_count=50).get("/results", params={"scope": "random-300"}).json()
    coverage = {row["item"]: row["count"] for row in body["coverage"]}
    assert coverage["comments_in_table"] == 300
    assert coverage["counted"] + coverage["not_sorted"] == 300 and coverage["not_sorted"] > 0


def test_the_labelled_scope_counts_only_the_hand_labelled_comments(data_dir):
    labels = {"b1": "praise", "b2": "question", "b3": "praise", "zz": "spam"}
    body = big_client(data_dir, labels=labels).get("/results", params={"scope": "labelled"}).json()
    assert counted(body) == 3 and body["scope"] == "labelled"


def test_the_labelled_scope_says_why_when_there_are_no_labels(data_dir):
    error = assert_error(big_client(data_dir).get("/results", params={"scope": "labelled"}), 422, "no_labels")
    assert "labels" in error["message"]


def test_an_unknown_scope_is_refused(data_dir):
    response = big_client(data_dir).get("/results", params={"scope": "everything"})
    assert response.status_code == 422


def test_a_scope_for_a_model_with_no_results_is_still_no_results(data_dir):
    client = big_client(data_dir)
    assert_error(client.get("/results", params={"scope": "random-300", "model": "gemma4:e2b"}), 404, "no_results")


def test_the_scope_never_changes_the_saved_results(data_dir):
    client = big_client(data_dir)
    before = (data_dir / "results.csv").read_bytes()
    client.get("/results", params={"scope": "random-300"})
    assert (data_dir / "results.csv").read_bytes() == before


def test_the_brief_is_kept_separately_for_each_scope(client, sorted_data, report_model):
    first = client.get("/report", params={"scope": "all"}).json()
    other = client.get("/report", params={"scope": "random-300"}).json()   # the same ten comments here, but a different scope
    assert (first["scope"], first["cached"]) == ("all", False)
    assert (other["scope"], other["cached"]) == ("random-300", False)
    assert len(report_model.calls) == 2, "a brief written for one scope is never served for another"
    again = client.get("/report", params={"scope": "random-300"}).json()
    assert again["cached"] is True and len(report_model.calls) == 2


# --- logreg is the default sorter (open decision 4, 2026-11-29) ----------------------------------------
# A tiny real logreg is trained once, by backend/ml/train.py, into pytest's tmp folder. The real models/
# folder is never read. Gemma is never asked: the fake sort model must stay unused.

@pytest.fixture(scope="module")
def trained_models(tmp_path_factory):
    from tests.test_train import make_comments, run_train

    base = tmp_path_factory.mktemp("trained")
    comments, labels = make_comments()
    run_train(base, comments, labels, save_models=True, models_dir=base / "models")
    return base / "models"


@pytest.fixture
def logreg_default(monkeypatch):
    monkeypatch.delenv(main.SORT_MODEL_ENV_VAR, raising=False)


def logreg_client(data_dir, models_dir):
    settings = main.Settings(data_dir=data_dir, comments_file="comments.csv", models_dir=models_dir)
    return TestClient(main.create_app(settings), base_url=HOST, raise_server_exceptions=False)


def test_the_default_sorter_is_logreg():
    assert main.DEFAULT_SORT_MODEL == "logreg"
    assert main.SORT_MODELS[0] == "logreg"
    assert set(main.GEMMA_MODELS) == set(ai.ALLOWED_MODELS)
    assert "xgboost" not in main.SORT_MODELS and "xgboost" in main.RESULT_MODELS


def test_a_sort_with_no_model_uses_logreg_and_never_asks_gemma(logreg_default, data_dir, trained_models, sort_model):
    client = logreg_client(data_dir, trained_models)
    started = client.post("/sort", json={})
    assert started.status_code == 202 and started.json()["model"] == "logreg"
    status = wait_sort_finished(client)
    assert status["state"] == "done" and status["processed"] == 10
    assert sort_model.calls == []

    saved = pd.read_csv(data_dir / "results.csv", dtype=str)
    assert len(saved) == 10 and set(saved["model"]) == {"logreg"}
    assert set(saved["group"]) <= set(GROUPS)

    body = client.get("/results").json()
    assert body["model"] == "logreg"
    assert sum(row["count"] for row in body["group_counts"]) == 10


def test_a_second_logreg_sort_keeps_the_saved_answers(logreg_default, data_dir, trained_models, sort_model):
    client = logreg_client(data_dir, trained_models)
    client.post("/sort", json={})
    wait_sort_finished(client)
    first = (data_dir / "results.csv").read_text()
    client.post("/sort", json={})
    assert wait_sort_finished(client)["state"] == "done"
    assert (data_dir / "results.csv").read_text() == first


def test_a_logreg_sort_without_a_trained_model_fails_clearly(logreg_default, client, data_dir, sort_model):
    client.post("/sort", json={})
    status = wait_sort_finished(client)
    assert status["state"] == "failed" and status["error_code"] == "model_unavailable"
    assert "backend.ml.train" in status["error_message"]
    assert not (data_dir / "results.csv").exists()
    assert sort_model.calls == []
    assert client.post("/sort", json={"model": E2B}).status_code == 202     # the lock was released


def test_gemma_can_still_be_chosen_when_logreg_is_the_default(logreg_default, data_dir, trained_models, sort_model):
    client = logreg_client(data_dir, trained_models)
    assert client.post("/sort", json={"model": E2B, "limit": 2}).status_code == 202
    assert wait_sort_finished(client)["state"] == "done"
    assert sort_model.calls == [E2B, E2B]


def test_the_brief_counts_logregs_groups_but_gemma_writes_it(logreg_default, data_dir, report_model):
    write_results(data_dir, full_results("logreg"))
    client = TestClient(main.create_app(main.Settings(data_dir=data_dir, comments_file="comments.csv")),
                        base_url=HOST, raise_server_exceptions=False)
    body = client.get("/report").json()
    assert body["model"] == "logreg" and body["writer_model"] == E4B
    assert report_model.calls == [E4B]


def test_status_with_logreg_ready_and_the_ai_model_off(logreg_default, data_dir, trained_models, monkeypatch):
    server_has(monkeypatch, [], running=False)
    body = logreg_client(data_dir, trained_models).get("/status").json()
    assert body["can_sort"] is True and body["default_sort_model"] == "logreg"
    assert body["brief_ready"] is False
    assert {"name": "logreg", "installed": True} in body["models"]
    assert "no AI model needed" in body["message"] and "brief needs the AI model" in body["message"]


def test_status_without_a_trained_logreg_says_how_to_train(logreg_default, client, monkeypatch):
    server_has(monkeypatch, [E4B])
    body = client.get("/status").json()
    assert body["can_sort"] is False and body["brief_ready"] is True
    assert {"name": "logreg", "installed": False} in body["models"]
    assert main.TRAIN_COMMAND in body["message"]


def test_a_bad_sort_model_setting_is_refused_at_start():
    with pytest.raises(main.SettingsError, match=main.SORT_MODEL_ENV_VAR):
        main.load_settings({main.SORT_MODEL_ENV_VAR: "xgboost"})
    assert main.load_settings({main.SORT_MODEL_ENV_VAR: "gemma4:e2b"}).port == main.DEFAULT_PORT



# --- Top complaints: the only comment text the API sends -----------------------------------------------

def test_results_quote_the_most_liked_complaints(client, sorted_data):
    # Complaints: c6 has 3 likes, c4 has 1. Both are on v2 "Audio Tests".
    body = client.get("/results").json()
    assert body["top_complaints"] == [
        {"rank": 1, "video_id": "v2", "video_title": "Audio Tests", "likes": 3,
         "text": "Intro was far too long, walrus"},
        {"rank": 2, "video_id": "v2", "video_title": "Audio Tests", "likes": 1,
         "text": "The audio was awful in the pelican section"},
    ]
    assert not any(name in json.dumps(body) for name in USERNAMES)


def test_a_long_complaint_is_cut_to_the_quote_limit(data_dir):
    long_text = "Bad audio " + "really " * 80 + "END-MARKER"
    rows = [("L1", "v1", "Studio Tour", "2026-08-03T10:00:00Z", long_text, 9, "RealPerson_Long")]
    pd.DataFrame(rows, columns=["comment_id", "video_id", "video_title", "published_at", "text", "like_count",
                                "username"]).to_csv(data_dir / "long.csv", index=False)
    write_results(data_dir, [("L1", "complaint", E4B)])
    client = TestClient(main.create_app(main.Settings(data_dir=data_dir, comments_file="long.csv")),
                        base_url=HOST, raise_server_exceptions=False)
    quote = client.get("/results").json()["top_complaints"][0]["text"]
    assert len(quote) == main.MAX_QUOTE_CHARS and quote.endswith("…")
    assert quote.startswith("Bad audio really") and "END-MARKER" not in quote


def test_no_complaints_gives_an_empty_list(client, data_dir):
    write_results(data_dir, [(cid, "praise", E4B) for cid in GROUP_OF])
    assert client.get("/results").json()["top_complaints"] == []


def test_top_complaints_follow_the_scope(client, sorted_data):
    body = client.get("/results", params={"scope": "random-300"}).json()
    assert [row["likes"] for row in body["top_complaints"]] == [3, 1]     # 10 comments: the sample is all of them
