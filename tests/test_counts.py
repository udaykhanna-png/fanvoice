"""Tests for backend/counts.py. Tiny hand-made tables only; files live in tmp_path.
Nothing here reads data/, calls a model or touches the network.

The main fixture is worked out by hand below. Every expected number in the tests
comes from this table, not from running the code.

    id   video  date (UTC)   group            likes mixed  notes
    c01  v1     2026-09-07   praise            10    F     holds SECRET text
    c02  v1     2026-09-08   praise             5    T
    c03  v1     2026-09-09   content request    7    F     "Tokyo"   -> japan travel
    c04  v3     2026-09-09   complaint          1    F
    c05  v2     2026-09-10   content request    4    F     "Excel"   -> excel
    c06  v2     2026-09-21   content request    2    F     Japan + excel (both topics)
    c07  v2     2026-09-22   content request    6    T     "Japan"   -> japan travel
    c08  v2     2026-09-22   complaint          0    F
    c09  v3     2026-09-23   complaint          0    F
    c10  v3     2026-09-23   question           3    F
    c11  v3     2026-09-24   content request    9    F     "japanese" -> no topic (whole words)
    c12  v1     2026-09-24   praise             8    F     mentions Japan, but praise
    c13  v3     (no date)    suggestion         1    F
    c14  (none) 2026-09-21   spam               0    F
    c15  v2     2026-09-22   (not sorted)       0    F
    c01  v1     2026-09-25   (duplicate id, left out)

Results for gemma4:e4b: c01-c14, a second answer for c03 (ignored, first kept)
and c99 (not in the comments). gemma4:e2b has its own rows, which must be ignored.

Weeks start on Monday: 2026-09-07, 2026-09-14 (empty), 2026-09-21.
"""

import ast
from pathlib import Path

import pandas as pd
import pytest

from backend import counts
from backend.counts import (
    COMPLAINT_GROUP,
    REQUEST_GROUP,
    build_counts,
    load_results,
)
from backend.groups import GROUPS

COUNTS_FILE = Path(counts.__file__)
SECRET = "ZZQ-private-comment-text-9051"
MODEL = "gemma4:e4b"
TOPICS = {
    "japan travel": ["japan", "tokyo"],
    "excel": ["excel", "spreadsheet"],
    "editing": ["premiere"],
}

COMMENT_ROWS = [
    ("c01", "v1", "Japan vlog", "2026-09-07T10:00:00Z", f"Loved this {SECRET}", 10, False),
    ("c02", "v1", "Japan vlog", "2026-09-08T10:00:00Z", "Bhai bahut accha video", 5, True),
    ("c03", "v1", "Japan vlog", "2026-09-09T10:00:00Z", "Please make a Tokyo food tour!", 7, False),
    ("c04", "v3", "Studio tour", "2026-09-09T11:00:00Z", "Audio was terrible", 1, False),
    ("c05", "v2", "Excel basics", "2026-09-10T10:00:00Z", "Can you do Excel pivot tables next?", 4, False),
    ("c06", "v2", "Excel basics", "2026-09-21T10:00:00Z", "japan AND excel please, both!", 2, False),
    ("c07", "v2", "Excel basics", "2026-09-22T10:00:00Z", "Bhai JAPAN ka video banao", 6, True),
    ("c08", "v2", "Excel basics", "2026-09-22T11:00:00Z", "Too much clickbait", 0, False),
    ("c09", "v3", "Studio tour", "2026-09-23T10:00:00Z", "Music too loud", 0, False),
    ("c10", "v3", "Studio tour", "2026-09-23T11:00:00Z", "What camera is this?", 3, False),
    ("c11", "v3", "Studio tour", "2026-09-24T10:00:00Z", "Do a video about japanese cooking", 9, False),
    ("c12", "v1", "Japan vlog", "2026-09-24T11:00:00Z", "I went to Japan last year, beautiful", 8, False),
    ("c13", "v3", "Studio tour", None, "Add timestamps please", 1, False),
    ("c14", "", "", "2026-09-21T12:00:00Z", "Check my channel", 0, False),
    ("c15", "v2", "Excel basics", "2026-09-22T12:00:00Z", "Not sorted yet", 0, False),
    ("c01", "v1", "Japan vlog", "2026-09-25T10:00:00Z", "Repeated id", 0, False),
]

# Group names come from GROUPS by position, the same way counts.py takes them.
PRAISE, QUESTION, REQUEST, COMPLAINT, SUGGESTION, SPAM, OTHER = GROUPS

E4B_RESULTS = [
    ("c01", PRAISE), ("c02", PRAISE), ("c03", REQUEST), ("c04", COMPLAINT),
    ("c05", REQUEST), ("c06", REQUEST), ("c07", REQUEST), ("c08", COMPLAINT),
    ("c09", COMPLAINT), ("c10", QUESTION), ("c11", REQUEST), ("c12", PRAISE),
    ("c13", SUGGESTION), ("c14", SPAM),
    ("c03", PRAISE),   # second answer for c03: ignored, the first is kept
    ("c99", PRAISE),   # not in the comment table
]
E2B_RESULTS = [("c01", SPAM), ("c02", SPAM), ("c03", OTHER)]


def make_comments(rows=COMMENT_ROWS) -> pd.DataFrame:
    """A table shaped like the collector's output (dates parsed as UTC, like the collector)."""
    df = pd.DataFrame(
        rows,
        columns=["comment_id", "video_id", "video_title", "published_at",
                 "text", "like_count", "is_mixed_language"],
    )
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df["is_spam_flag"] = False
    return df


def make_results(e4b=E4B_RESULTS, e2b=E2B_RESULTS) -> pd.DataFrame:
    rows = [(cid, group, False, MODEL) for cid, group in e4b]
    rows += [(cid, group, False, "gemma4:e2b") for cid, group in e2b]
    return pd.DataFrame(rows, columns=["comment_id", "group", "is_mixed_language", "model"])


@pytest.fixture
def out() -> dict:
    return build_counts(make_comments(), make_results(), MODEL, topics=TOPICS)


def coverage(result: dict) -> dict[str, int]:
    table = result["coverage"]
    return dict(zip(table["item"], table["count"]))


# --- the groups counts.py relies on -------------------------------------------

def test_request_and_complaint_groups_point_at_the_right_names():
    assert REQUEST_GROUP == "content request"
    assert COMPLAINT_GROUP == "complaint"


# --- group counts ------------------------------------------------------------

def test_group_counts_match_hand_counts(out):
    table = out["group_counts"]
    assert list(table.columns) == ["group", "count", "mixed", "not_mixed", "share_pct"]
    assert list(table["group"]) == GROUPS
    assert list(table["count"]) == [3, 1, 5, 3, 1, 1, 0]
    assert list(table["mixed"]) == [1, 0, 1, 0, 0, 0, 0]
    assert list(table["not_mixed"]) == [2, 1, 4, 3, 1, 1, 0]
    # 3/14, 1/14, 5/14, 3/14, 1/14, 1/14, 0/14, rounded to 1 decimal
    assert list(table["share_pct"]) == [21.4, 7.1, 35.7, 21.4, 7.1, 7.1, 0.0]


def test_group_counts_add_up_to_counted_rows(out):
    assert out["group_counts"]["count"].sum() == coverage(out)["counted"] == 14


def test_only_the_chosen_model_is_counted():
    e2b = build_counts(make_comments(), make_results(), "gemma4:e2b", topics=TOPICS)
    counted = dict(zip(e2b["group_counts"]["group"], e2b["group_counts"]["count"]))
    assert counted[SPAM] == 2
    assert counted[OTHER] == 1
    assert sum(counted.values()) == 3
    assert e2b["model"] == "gemma4:e2b"


def test_mixed_language_flag_read_from_csv_text():
    comments = make_comments()
    comments["is_mixed_language"] = comments["is_mixed_language"].map(
        {True: "True", False: "False"}
    )
    result = build_counts(comments, make_results(), MODEL, topics=TOPICS)
    assert list(result["group_counts"]["mixed"]) == [1, 0, 1, 0, 0, 0, 0]


# --- coverage: nothing dropped silently ------------------------------------------

def test_coverage_counts_every_left_out_row(out):
    assert coverage(out) == {
        "comments_in_table": 16,
        "duplicate_comment_ids": 1,
        "not_sorted": 1,
        "counted": 14,
        "duplicate_results": 1,
        "results_not_in_comments": 1,
        "unmatched_requests": 1,
        "no_video_id": 1,
        "no_date_in_trend": 1,
    }


def test_coverage_rows_add_up(out):
    c = coverage(out)
    assert c["comments_in_table"] == c["duplicate_comment_ids"] + c["not_sorted"] + c["counted"]


def test_first_answer_is_kept_for_a_duplicate_result(out):
    # c03's first answer is a content request; the second (praise) is ignored.
    praise = out["group_counts"].set_index("group").loc[PRAISE, "count"]
    assert praise == 3


# --- top requests ----------------------------------------------------------------

def test_top_requests_match_hand_counts(out):
    table = out["top_requests"]
    assert list(table.columns) == ["rank", "topic", "comments", "likes", "mixed"]
    assert table.to_dict("records") == [
        {"rank": 1, "topic": "japan travel", "comments": 3, "likes": 15, "mixed": 1},
        {"rank": 2, "topic": "excel", "comments": 2, "likes": 6, "mixed": 0},
    ]


def test_topic_with_no_comments_is_not_listed(out):
    assert "editing" not in set(out["top_requests"]["topic"])


def test_whole_words_only_and_praise_is_not_a_request(out):
    # c11 says "japanese" (no match) and c12 is praise that mentions Japan:
    # japan travel stays at 3 (c03, c06, c07).
    japan = out["top_requests"].set_index("topic").loc["japan travel", "comments"]
    assert japan == 3
    assert coverage(out)["unmatched_requests"] == 1


def test_top_n_cuts_the_list():
    result = build_counts(make_comments(), make_results(), MODEL, topics=TOPICS, top_n=1)
    assert list(result["top_requests"]["topic"]) == ["japan travel"]


def test_ties_broken_by_likes_then_name():
    rows = [
        ("r1", "v1", "V", "2026-09-07T10:00:00Z", "a cats video please", 1, False),
        ("r2", "v1", "V", "2026-09-07T10:00:00Z", "a dogs video please", 5, False),
        ("r3", "v1", "V", "2026-09-07T10:00:00Z", "a birds video please", 1, False),
    ]
    results = make_results(e4b=[("r1", REQUEST), ("r2", REQUEST), ("r3", REQUEST)], e2b=[])
    topics = {"cats": ["cats"], "dogs": ["dogs"], "birds": ["birds"]}
    result = build_counts(make_comments(rows), results, MODEL, topics=topics)
    assert list(result["top_requests"]["topic"]) == ["dogs", "birds", "cats"]
    assert list(result["top_requests"]["rank"]) == [1, 2, 3]


def test_multi_word_keyword_matches():
    topics = {"pivots": ["pivot tables"]}
    result = build_counts(make_comments(), make_results(), MODEL, topics=topics)
    assert result["top_requests"].to_dict("records") == [
        {"rank": 1, "topic": "pivots", "comments": 1, "likes": 4, "mixed": 0},
    ]


def test_default_topics_are_the_plans_keywords():
    # The fixture's requests mention "excel" twice (hand-counted: 2 comments, 6 likes); the other
    # 3 requests name none of the plan's topics.
    result = build_counts(make_comments(), make_results(), MODEL)
    assert result["top_requests"].to_dict("records") == [
        {"rank": 1, "topic": "excel", "comments": 2, "likes": 6, "mixed": 0},
    ]
    assert coverage(result)["unmatched_requests"] == 3


def test_no_topics_means_every_request_is_unmatched():
    result = build_counts(make_comments(), make_results(), MODEL, topics={})
    assert result["top_requests"].empty
    assert coverage(result)["unmatched_requests"] == 5


# --- complaints per video ----------------------------------------------------------

def test_complaints_per_video_match_hand_counts(out):
    table = out["complaints_per_video"]
    assert list(table.columns) == [
        "video_id", "video_title", "comments", "complaints", "complaint_pct"
    ]
    assert table.to_dict("records") == [
        {"video_id": "v3", "video_title": "Studio tour", "comments": 5,
         "complaints": 2, "complaint_pct": 40.0},
        {"video_id": "v2", "video_title": "Excel basics", "comments": 4,
         "complaints": 1, "complaint_pct": 25.0},
        {"video_id": "v1", "video_title": "Japan vlog", "comments": 4,
         "complaints": 0, "complaint_pct": 0.0},
    ]


def test_no_empty_video_in_complaints(out):
    assert "" not in set(out["complaints_per_video"]["video_id"])


def test_most_complained_is_top_three_with_pct_breaking_ties():
    rows, results = [], []
    # video: (comments, complaints)
    plan = {"a": (2, 1), "b": (4, 1), "c": (3, 2), "d": (1, 0)}
    for video, (n, n_complaints) in plan.items():
        for i in range(n):
            cid = f"{video}{i}"
            rows.append((cid, video, video.upper(), "2026-09-07T10:00:00Z", "x", 0, False))
            results.append((cid, COMPLAINT if i < n_complaints else PRAISE))
    result = build_counts(make_comments(rows), make_results(e4b=results, e2b=[]), MODEL)
    # c has 2 complaints; a and b have 1 each, a has the higher share (50% vs 25%).
    assert list(result["complaints_per_video"]["video_id"]) == ["c", "a", "b", "d"]
    assert list(result["most_complained"]["video_id"]) == ["c", "a", "b"]


def test_comment_with_no_video_still_counts_in_groups_and_requests():
    rows = [
        ("n1", "", "", "2026-09-07T10:00:00Z", "please do a japan trip", 3, False),
        ("n2", "", "", "2026-09-07T10:00:00Z", "spam spam", 0, False),
    ]
    results = make_results(e4b=[("n1", REQUEST), ("n2", SPAM)], e2b=[])
    result = build_counts(make_comments(rows), results, MODEL, topics=TOPICS)
    assert result["group_counts"]["count"].sum() == 2
    assert list(result["top_requests"]["topic"]) == ["japan travel"]
    assert result["complaints_per_video"].empty
    assert result["most_complained"].empty
    assert coverage(result)["no_video_id"] == 2


# --- trends ----------------------------------------------------------------------

def test_weekly_trend_matches_hand_counts(out):
    table = out["trend"]
    assert list(table.columns) == ["period_start", "total", *GROUPS]
    assert list(table["period_start"]) == ["2026-09-07", "2026-09-14", "2026-09-21"]
    assert list(table["total"]) == [5, 0, 8]
    assert list(table[PRAISE]) == [2, 0, 1]
    assert list(table[QUESTION]) == [0, 0, 1]
    assert list(table[REQUEST]) == [2, 0, 3]
    assert list(table[COMPLAINT]) == [1, 0, 2]
    assert list(table[SUGGESTION]) == [0, 0, 0]   # c13 has no date
    assert list(table[SPAM]) == [0, 0, 1]
    assert list(table[OTHER]) == [0, 0, 0]


def test_trend_leaves_out_rows_with_no_date(out):
    assert out["trend"]["total"].sum() == 13
    assert coverage(out)["no_date_in_trend"] == 1


def test_week_starts_on_monday():
    rows = [
        ("s1", "v1", "V", "2026-09-13T23:00:00Z", "sunday", 0, False),
        ("s2", "v1", "V", "2026-09-14T01:00:00Z", "monday", 0, False),
    ]
    results = make_results(e4b=[("s1", PRAISE), ("s2", PRAISE)], e2b=[])
    result = build_counts(make_comments(rows), results, MODEL)
    assert list(result["trend"]["period_start"]) == ["2026-09-07", "2026-09-14"]
    assert list(result["trend"]["total"]) == [1, 1]


def test_monthly_trend():
    rows = list(COMMENT_ROWS[:3]) + [
        ("m1", "v1", "Japan vlog", "2026-11-02T10:00:00Z", "later", 0, False),
    ]
    results = make_results(
        e4b=[("c01", PRAISE), ("c02", PRAISE), ("c03", REQUEST), ("m1", PRAISE)], e2b=[]
    )
    result = build_counts(make_comments(rows), results, MODEL, period="M")
    assert list(result["trend"]["period_start"]) == ["2026-09-01", "2026-10-01", "2026-11-01"]
    assert list(result["trend"]["total"]) == [3, 0, 1]


def test_topic_trend_matches_hand_counts(out):
    table = out["topic_trend"]
    assert list(table.columns) == ["period_start", "japan travel", "excel", "editing"]
    assert list(table["japan travel"]) == [1, 0, 2]
    assert list(table["excel"]) == [1, 0, 1]
    assert list(table["editing"]) == [0, 0, 0]


def test_no_dates_at_all_gives_empty_trends():
    comments = make_comments()
    comments["published_at"] = pd.NaT
    result = build_counts(comments, make_results(), MODEL, topics=TOPICS)
    assert result["trend"].empty
    assert list(result["trend"].columns) == ["period_start", "total", *GROUPS]
    assert result["topic_trend"].empty
    assert coverage(result)["no_date_in_trend"] == 14
    assert result["group_counts"]["count"].sum() == 14


def test_dates_given_as_text_are_read():
    comments = make_comments()
    comments["published_at"] = comments["published_at"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    result = build_counts(comments, make_results(), MODEL, topics=TOPICS)
    assert list(result["trend"]["total"]) == [5, 0, 8]


# --- edge cases ------------------------------------------------------------------

def test_empty_comment_table_does_not_crash():
    comments = make_comments(rows=[])
    result = build_counts(comments, make_results(), MODEL, topics=TOPICS)
    assert list(result["group_counts"]["count"]) == [0] * len(GROUPS)
    assert list(result["group_counts"]["share_pct"]) == [0.0] * len(GROUPS)
    assert result["top_requests"].empty
    assert result["complaints_per_video"].empty
    assert result["trend"].empty
    c = coverage(result)
    assert c["counted"] == 0
    assert c["results_not_in_comments"] == 15   # 14 unique ids plus c99


def test_inputs_are_not_changed():
    comments, results = make_comments(), make_results()
    comments_before, results_before = comments.copy(), results.copy()
    build_counts(comments, results, MODEL, topics=TOPICS)
    pd.testing.assert_frame_equal(comments, comments_before)
    pd.testing.assert_frame_equal(results, results_before)


def test_no_comment_text_in_any_output(out):
    for key, value in out.items():
        if isinstance(value, pd.DataFrame):
            assert "text" not in value.columns, key
            assert SECRET not in value.to_string(), key


# --- errors ----------------------------------------------------------------------

def test_unknown_model_lists_the_models_that_exist():
    with pytest.raises(ValueError, match=r"gemma4:e2b, gemma4:e4b"):
        build_counts(make_comments(), make_results(), "logreg")


def test_empty_model_name_is_an_error():
    with pytest.raises(ValueError, match="model"):
        build_counts(make_comments(), make_results(), "  ")


def test_group_not_in_groups_is_an_error():
    results = make_results(e4b=[("c01", "made up")], e2b=[])
    with pytest.raises(ValueError, match="not one of the 7 groups"):
        build_counts(make_comments(), results, MODEL)


def test_missing_comment_column_is_named():
    comments = make_comments().drop(columns=["like_count"])
    with pytest.raises(ValueError, match="like_count"):
        build_counts(comments, make_results(), MODEL)


def test_missing_result_column_is_named():
    results = make_results().drop(columns=["group"])
    with pytest.raises(ValueError, match="group"):
        build_counts(make_comments(), results, MODEL)


@pytest.mark.parametrize("period", ["D", "week", ""])
def test_bad_period_is_an_error(period):
    with pytest.raises(ValueError, match="period"):
        build_counts(make_comments(), make_results(), MODEL, period=period)


@pytest.mark.parametrize("top_n", [0, -1, 2.5, True])
def test_bad_top_n_is_an_error(top_n):
    with pytest.raises(ValueError, match="top_n"):
        build_counts(make_comments(), make_results(), MODEL, top_n=top_n)


def test_keywords_given_as_one_string_is_an_error():
    with pytest.raises(ValueError, match="keywords"):
        build_counts(make_comments(), make_results(), MODEL, topics={"japan": "japan"})


# --- load_results ------------------------------------------------------------------

def test_load_results_reads_a_results_file(tmp_path):
    path = tmp_path / "results.csv"
    make_results().to_csv(path, index=False)
    loaded = load_results(path)
    result = build_counts(make_comments(), loaded, MODEL, topics=TOPICS)
    assert coverage(result)["counted"] == 14


def test_load_results_missing_file(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_results(tmp_path / "results.csv")


def test_load_results_empty_file(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_results(path)


def test_load_results_missing_column(tmp_path):
    path = tmp_path / "results.csv"
    make_results().drop(columns=["model"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="model"):
        load_results(path)


# --- source checks -------------------------------------------------------------------

def _imported_modules() -> set[str]:
    tree = ast.parse(COUNTS_FILE.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def test_counts_never_imports_the_model_or_the_sorter():
    for name in _imported_modules():
        assert "ollama" not in name
        for banned in ("backend.ai", "backend.sorter"):
            assert name != banned and not name.startswith(banned + "."), name


def test_counts_never_names_labels_or_intended_files():
    source = COUNTS_FILE.read_text()
    assert "labels.csv" not in source
    assert "labels.xlsx" not in source
    assert "intended" not in source


def test_counts_never_retypes_a_group_name():
    tree = ast.parse(COUNTS_FILE.read_text())
    literals = {
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert not literals & set(GROUPS)


def test_counts_never_prints():
    tree = ast.parse(COUNTS_FILE.read_text())
    calls = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "print" not in calls


# --- discover_topics: topics for comments that have no keyword list ----------------------------------------
# Hand-made content requests (the group is set by hand, as the sorter would):
#   r1 "Please make a video on kayak fishing"        r4 "Please do a video on camping gear"
#   r2 "Kayak fishing tutorial next please"          r5 "camping gear review please"
#   r3 "can you do kayak repair"                     r6 "make one on baking bread"
# and praise that mentions kayak (not a request, so not counted).
# Words that are not stop words: kayak (r1 r2 r3 = 3), fishing (r1 r2 = 2), camping (r4 r5 = 2),
# gear (r4 r5 = 2), repair, review, baking, bread (1 each). Pairs: "kayak fishing" (r1 r2 = 2),
# "camping gear" (r4 r5 = 2). "fishing" is always inside "kayak fishing", so it is dropped for the pair;
# "kayak" appears in 3 comments and the pair in 2 (2 < 0.7 x 3 is false: 2 >= 2.1 is false), so "kayak" stays.
TOPIC_ROWS = [
    ("r1", "Please make a video on kayak fishing", REQUEST_GROUP), ("r2", "Kayak fishing tutorial next please", REQUEST_GROUP),
    ("r3", "can you do kayak repair", REQUEST_GROUP), ("r4", "Please do a video on camping gear", REQUEST_GROUP),
    ("r5", "camping gear review please", REQUEST_GROUP), ("r6", "make one on baking bread", REQUEST_GROUP),
    ("p1", "Loved the kayak one, kayak kayak", "praise"), ("p2", "my kayak is great", "praise"),
]


def topic_tables(rows=TOPIC_ROWS, model: str = MODEL):
    comments = pd.DataFrame({
        "comment_id": [r[0] for r in rows], "video_id": "v1", "video_title": "t",
        "published_at": "2026-01-05", "text": [r[1] for r in rows], "like_count": 1, "is_mixed_language": False,
    })
    results = pd.DataFrame({"comment_id": [r[0] for r in rows], "group": [r[2] for r in rows], "model": model})
    return comments, results


def test_topics_are_the_words_and_pairs_several_requests_share():
    found = counts.discover_topics(*topic_tables(), MODEL)
    assert found == {"kayak": ["kayak"], "camping gear": ["camping gear"], "kayak fishing": ["kayak fishing"]}
    assert list(found) == ["kayak", "camping gear", "kayak fishing"]          # most common first, then by name


def test_praise_that_mentions_a_topic_does_not_make_it_a_topic():
    rows = [r for r in TOPIC_ROWS if r[0] in {"r6", "p1", "p2"}]
    assert counts.discover_topics(*topic_tables(rows), MODEL) == {}            # kayak is only in praise


def test_the_discovered_topics_feed_build_counts_with_hand_numbers():
    comments, results = topic_tables()
    topics = counts.discover_topics(comments, results, MODEL)
    top = counts.build_counts(comments, results, MODEL, topics=topics)["top_requests"]
    assert top["topic"].tolist() == ["kayak", "camping gear", "kayak fishing"]
    assert top["comments"].tolist() == [3, 2, 2]


def test_min_comments_and_max_topics_are_respected():
    comments, results = topic_tables()
    assert list(counts.discover_topics(comments, results, MODEL, min_comments=3)) == ["kayak"]
    assert list(counts.discover_topics(comments, results, MODEL, max_topics=1)) == ["kayak"]
    assert "baking bread" in counts.discover_topics(comments, results, MODEL, min_comments=1)


def test_only_the_chosen_models_requests_are_used():
    comments, results = topic_tables()
    other = results.assign(model="gemma4:e2b", group="praise")
    both = pd.concat([results, other])
    assert counts.discover_topics(comments, both, MODEL) == counts.discover_topics(comments, results, MODEL)
    assert counts.discover_topics(comments, both, "gemma4:e2b") == {}            # that model sorted no requests
    with pytest.raises(ValueError, match="No results for model"):
        counts.discover_topics(comments, results, "gemma4:e2b")


@pytest.mark.parametrize("text,expected", [
    ("Please make a video on kubernetes", {"kubernetes"}),
    ("bhai ek video banao kubernetes pe", {"kubernetes"}),
    ("Could you cover k8s, and C++ too?", {"k8s", "c++"}),
    ("node.js. next please", {"node.js"}),
])
def test_odd_words_hinglish_and_punctuation(text, expected):
    rows = [("a", text, REQUEST_GROUP), ("b", text, REQUEST_GROUP)]
    assert {k for k in counts.discover_topics(*topic_tables(rows), MODEL) if " " not in k} == expected


def test_words_separated_by_a_comma_are_not_a_pair():
    rows = [("a", "do kayak, fishing please", REQUEST_GROUP), ("b", "kayak, fishing next", REQUEST_GROUP)]
    assert set(counts.discover_topics(*topic_tables(rows), MODEL)) == {"kayak", "fishing"}


def test_discovery_is_the_same_every_time_and_never_returns_text_of_one_comment():
    comments, results = topic_tables()
    assert counts.discover_topics(comments, results, MODEL) == counts.discover_topics(comments, results, MODEL)
    assert all(len(keywords) == 1 and keywords[0] == topic for topic, keywords in counts.discover_topics(comments, results, MODEL).items())


@pytest.mark.parametrize("kwargs", [{"min_comments": 0}, {"min_comments": True}, {"max_topics": 0}, {"max_topics": 2.5}])
def test_discovery_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        counts.discover_topics(*topic_tables(), MODEL, **kwargs)


def test_discovery_needs_the_usual_columns():
    comments, results = topic_tables()
    with pytest.raises(ValueError, match="missing column"):
        counts.discover_topics(comments.drop(columns=["text"]), results, MODEL)


# --- top complaints: the most-liked complaint comments ---------------------------------------------

def test_top_complaints_match_hand_ranking(out):
    # c04 has 1 like; c08 and c09 have 0, so the newer one (c09, 23 Sep) comes before c08 (22 Sep).
    table = out["top_complaints"]
    assert list(table.columns) == ["rank", "comment_id", "video_id", "video_title", "likes"]
    assert table.to_dict("records") == [
        {"rank": 1, "comment_id": "c04", "video_id": "v3", "video_title": "Studio tour", "likes": 1},
        {"rank": 2, "comment_id": "c09", "video_id": "v3", "video_title": "Studio tour", "likes": 0},
        {"rank": 3, "comment_id": "c08", "video_id": "v2", "video_title": "Excel basics", "likes": 0},
    ]


def test_top_complaints_stop_at_three_and_only_hold_complaints():
    rows, results = [], []
    for i, likes in enumerate([5, 50, 7, 9, 1]):
        rows.append((f"k{i}", "v1", "V", "2026-09-07T10:00:00Z", "x", likes, False))
        results.append((f"k{i}", COMPLAINT))
    rows.append(("p0", "v1", "V", "2026-09-07T10:00:00Z", "x", 999, False))   # most likes, but praise
    results.append(("p0", PRAISE))
    result = build_counts(make_comments(rows), make_results(e4b=results, e2b=[]), MODEL)
    assert list(result["top_complaints"]["comment_id"]) == ["k1", "k3", "k2"]
    assert list(result["top_complaints"]["likes"]) == [50, 9, 7]


def test_same_likes_and_same_date_fall_back_to_the_comment_id():
    rows = [(cid, "v1", "V", "2026-09-07T10:00:00Z", "x", 2, False) for cid in ("b", "c", "a")]
    results = make_results(e4b=[("b", COMPLAINT), ("c", COMPLAINT), ("a", COMPLAINT)], e2b=[])
    result = build_counts(make_comments(rows), results, MODEL)
    assert list(result["top_complaints"]["comment_id"]) == ["a", "b", "c"]


def test_top_complaints_keep_complaints_with_no_date_or_video():
    rows = [
        ("d1", "", "", None, "x", 4, False),
        ("d2", "v1", "V", "2026-09-07T10:00:00Z", "x", 1, False),
    ]
    results = make_results(e4b=[("d1", COMPLAINT), ("d2", COMPLAINT)], e2b=[])
    result = build_counts(make_comments(rows), results, MODEL)
    assert list(result["top_complaints"]["comment_id"]) == ["d1", "d2"]


def test_no_complaints_gives_an_empty_table_with_its_columns():
    rows = [("n1", "v1", "V", "2026-09-07T10:00:00Z", "x", 3, False)]
    result = build_counts(make_comments(rows), make_results(e4b=[("n1", PRAISE)], e2b=[]), MODEL)
    assert result["top_complaints"].empty
    assert list(result["top_complaints"].columns) == ["rank", "comment_id", "video_id", "video_title", "likes"]
