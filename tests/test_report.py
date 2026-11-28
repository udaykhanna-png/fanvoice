"""Tests for backend/report.py. The model is always a mock (ai.ask_model is replaced);
nothing here calls Ollama, touches the network, reads data/ or writes any file.

Two fixtures:

1. A tiny hand-made table, worked out by hand below.

    id  video  group            likes  text
    c1  v1     praise            10    Great start
    c2  v1     praise             5    Bhai accha hai            (mixed language)
    c3  v1     content request    7    Please make a Tokyo food tour!
    c4  v2     complaint          1    Audio was terrible
    c5  v2     content request    4    Can you do Excel pivot tables next?
    c6  v2     complaint          3    The intro is far too long
    c7  v2     question           2    What mic is this?
    c8  v2     spam               0    Win free stuff http://spam.example   (spam flag)

   8 comments. Groups: praise 2 (25.0%), question 1 (12.5%), content request 2 (25.0%),
   complaint 2 (25.0%), spam 1 (12.5%), suggestion 0, other 0.
   Topics: japan travel 1 request (7 likes), excel 1 request (4 likes).
   Video v2: 5 comments, 2 complaints, 40.0%. Video v1: 3 comments, 0 complaints, 0.0%.
   One month (2026-09-01) holds all 8 comments.

2. The synthetic channel from backend/synth.py (fictional, made up), counted by month.
   The planted answers are the expected numbers: top 5 requests system design 120,
   react 95, rust 75, interview prep 60, linux 45; video v07 has 91 complaints out of
   260 (35.0%); rust requests rise 10, 20, 45 over three months. The groups in that
   fixture are the generator's intended groups, used only as input to the report code.
   Nothing is scored, so no accuracy is measured or claimed.
"""

import ast
from pathlib import Path

import pandas as pd
import pytest

from backend import report, synth
from backend.ai import AIError
from backend.counts import build_counts
from backend.report import (
    NumberCheckError,
    ReportError,
    build_prompt,
    check_numbers,
    pick_examples,
    write_report,
)

REPORT_FILE = Path(report.__file__)
MODEL = "gemma4:e4b"
SECRET = "ZZQ-private-comment-text-9051"
TOPICS = {"japan travel": ["tokyo"], "excel": ["excel"]}

# (id, video, title, text, likes, mixed, spam, group)
ROWS = [
    ("c1", "v1", "Alpha", "Great start", 10, False, False, "praise"),
    ("c2", "v1", "Alpha", "Bhai accha hai", 5, True, False, "praise"),
    ("c3", "v1", "Alpha", "Please make a Tokyo food tour!", 7, False, False, "content request"),
    ("c4", "v2", "Beta", "Audio was terrible", 1, False, False, "complaint"),
    ("c5", "v2", "Beta", "Can you do Excel pivot tables next?", 4, False, False, "content request"),
    ("c6", "v2", "Beta", "The intro is far too long", 3, False, False, "complaint"),
    ("c7", "v2", "Beta", "What mic is this?", 2, False, False, "question"),
    ("c8", "v2", "Beta", "Win free stuff http://spam.example", 0, False, True, "spam"),
]

GOOD_REPLY = """What your audience wants next
- Japan travel and excel each got 1 request.

Complaints
- Video v2 had 2 complaints out of 5 comments, which is 40.0% of its comments.

Questions people keep asking
- Only 1 comment was a question.
"""


def make_inputs(rows=ROWS):
    comments = pd.DataFrame(
        [
            {
                "comment_id": r[0], "video_id": r[1], "video_title": r[2],
                "published_at": "2026-09-10T10:00:00Z", "text": r[3], "like_count": r[4],
                "is_spam_flag": r[6], "is_mixed_language": r[5],
            }
            for r in rows
        ]
    )
    results = pd.DataFrame(
        [{"comment_id": r[0], "group": r[7], "model": MODEL} for r in rows]
    )
    return comments, results


def small_tables(rows=ROWS):
    comments, results = make_inputs(rows)
    return build_counts(comments, results, MODEL, topics=TOPICS, period="M")


@pytest.fixture(autouse=True)
def no_settings_file(monkeypatch):
    """Reading the model setting must not depend on the real .env file."""
    monkeypatch.setattr(report, "get_model_name", lambda: MODEL)


class FakeModel:
    """Stands in for ai.ask_model: records every call, returns or raises what it was given."""

    def __init__(self, reply):
        self.reply = reply
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, prompt, model=None):
        self.calls.append((prompt, model))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def mock_model(monkeypatch):
    def install(reply):
        fake = FakeModel(reply)
        monkeypatch.setattr(report, "ask_model", fake)
        return fake

    return install


@pytest.fixture(scope="module")
def synth_data():
    return synth.generate()


@pytest.fixture(scope="module")
def synth_inputs(synth_data):
    comments = synth_data.sample.merge(
        synth_data.intended[["comment_id", "is_mixed_language"]], on="comment_id"
    )
    kept = synth_data.intended[~synth_data.intended["expect_dropped"]]
    results = kept.rename(columns={"intended_group": "group"})[["comment_id", "group"]].assign(
        model=MODEL
    )
    return comments, results


@pytest.fixture(scope="module")
def synth_tables(synth_inputs):
    comments, results = synth_inputs
    return build_counts(comments, results, MODEL, topics=synth.TOPIC_KEYWORDS, period="M")


SYNTH_GOOD_REPLY = """What your audience wants next
- Top requests: system design 120, react 95, rust 75, interview prep 60 and linux 45.
- Rust requests are rising: 10 in 2026-06-01, 20 in 2026-07-01 and 45 in 2026-08-01.

Complaints
- Video v07 (Docker in 10 minutes) had 91 complaints out of 260 comments, which is 35.0%.

Questions people keep asking
- 360 comments were questions.
"""


# --- The hand-made fixture is what the hand calculation says -------------------------------------

def test_fixture_matches_the_hand_calculation():
    tables = small_tables()
    groups = tables["group_counts"].set_index("group")
    assert groups["count"].to_dict() == {
        "praise": 2, "question": 1, "content request": 2, "complaint": 2,
        "suggestion": 0, "spam": 1, "other": 0,
    }
    assert groups.loc["question", "share_pct"] == 12.5
    top = tables["top_requests"]
    assert top["topic"].tolist() == ["japan travel", "excel"]
    assert top["comments"].tolist() == [1, 1]
    video = tables["complaints_per_video"].set_index("video_id")
    assert video.loc["v2", ["comments", "complaints", "complaint_pct"]].tolist() == [5, 2, 40.0]


# --- The two required tests ----------------------------------------------------------------------

def test_correct_reply_passes_with_sources(mock_model):
    fake = mock_model(GOOD_REPLY)
    comments, results = make_inputs()
    result = write_report(small_tables(), comments, results)

    assert result.text == GOOD_REPLY.strip()
    assert result.writer_model == MODEL
    assert result.synthetic is False
    assert len(fake.calls) == 1

    by_number = {}
    for source in result.sources:
        by_number.setdefault(source.number, []).append((source.table, source.where))
    assert by_number["40.0%"] == [("complaints_per_video", "video_id=v2, column complaint_pct")]
    # Small numbers sit in several cells; every source listed must really hold that number.
    for number in ("1", "2", "5"):
        assert 1 <= len(by_number[number]) <= report.MAX_SOURCES_PER_NUMBER
    assert ("group_counts", "group=question, column count") in by_number["1"]


def test_reply_with_a_made_up_number_is_rejected(mock_model):
    mock_model(GOOD_REPLY.replace("2 complaints", "77 complaints"))
    comments, results = make_inputs()
    with pytest.raises(NumberCheckError) as caught:
        write_report(small_tables(), comments, results)
    assert caught.value.bad_numbers == ["77"]
    assert isinstance(caught.value, ReportError)


# --- Synthetic channel: the planted answers ------------------------------------------------------

def test_synthetic_planted_numbers_pass_and_are_traced(mock_model, synth_inputs, synth_tables):
    mock_model(SYNTH_GOOD_REPLY)
    comments, results = synth_inputs
    result = write_report(synth_tables, comments, results, synthetic=True)

    where = {(s.number, s.table) for s in result.sources}
    for number in ("120", "95", "75", "60", "45"):
        assert (number, "top_requests") in where
    assert ("91", "complaints_per_video") in where
    assert ("260", "complaints_per_video") in where
    assert ("35.0%", "complaints_per_video") in where
    assert ("20", "topic_trend") in where
    assert ("360", "group_counts") in where


def test_synthetic_report_carries_the_synthetic_banner(mock_model, synth_inputs, synth_tables):
    mock_model(SYNTH_GOOD_REPLY)
    comments, results = synth_inputs
    marked = write_report(synth_tables, comments, results, synthetic=True)
    assert marked.text.startswith(synth.SYNTHETIC_BANNER)
    assert marked.synthetic is True
    plain = write_report(synth_tables, comments, results)
    assert synth.SYNTHETIC_BANNER not in plain.text


def test_synthetic_made_up_number_is_rejected(mock_model, synth_inputs, synth_tables):
    mock_model(SYNTH_GOOD_REPLY.replace("91 complaints", "92 complaints"))
    comments, results = synth_inputs
    with pytest.raises(NumberCheckError) as caught:
        write_report(synth_tables, comments, results)
    assert "92" in caught.value.bad_numbers


def test_synthetic_wrong_rank_count_is_rejected(synth_tables):
    # "top 9" would need a 9th request; only five exist.
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- The top 9 requests are listed.", synth_tables)
    assert caught.value.bad_numbers == ["9"]


# --- Number rules --------------------------------------------------------------------------------

def test_percent_must_match_a_percent_column(synth_tables):
    check_numbers("- 35.0% of Docker comments", synth_tables)
    check_numbers("- 35 percent of v07's comments", synth_tables)
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- v07 had 35 complaints", synth_tables)      # 35 only exists as a percent
    assert caught.value.bad_numbers == ["35 (wrong unit)"]
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- 120% of requests", synth_tables)           # 120 only exists as a count
    assert caught.value.bad_numbers == ["120% (wrong unit)"]


def test_no_rounding_is_allowed(synth_tables):
    # complaint_pct for v02 is 5.5; "5%" is a different number, and no table holds 5.0%.
    check_numbers("- 5.5% on another video", synth_tables)
    with pytest.raises(NumberCheckError):
        check_numbers("- about 5% elsewhere", synth_tables)
    with pytest.raises(NumberCheckError):
        check_numbers("- about 5.9% elsewhere", synth_tables)


def test_thousands_separator_and_decimal_forms(synth_tables):
    check_numbers("- 1,350 comments were praise and 45.0% of the total.", synth_tables)
    check_numbers("- 1350 comments, 45% of the total", synth_tables)
    with pytest.raises(NumberCheckError):
        check_numbers("- 1,351 comments were praise", synth_tables)


def test_number_words_are_converted_and_checked(synth_tables):
    check_numbers("- forty-five requests for linux", synth_tables)
    check_numbers("- one hundred twenty requests for system design", synth_tables)
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- eighty-eight requests for linux", synth_tables)
    assert caught.value.bad_numbers == ["eighty-eight"]
    with pytest.raises(NumberCheckError):
        check_numbers("- nine hundred requests", synth_tables)


def test_the_word_one_is_checked_only_when_it_counts_something():
    def values(text):
        found, bad = report._extract(text, [])
        return [f.value for f in found], bad

    assert values("- One of the requests came from Tokyo.") == ([], [])
    assert values("- No one asked about it.") == ([], [])
    assert values("- One video had a spike.") == ([1.0], [])
    assert values("- One suggestion came in.") == ([1.0], [])
    assert values("- Twenty-one requests.") == ([21.0], [])


@pytest.mark.parametrize("word", ["half", "twice", "doubled", "tripled", "dozens", "hundreds"])
def test_vague_or_arithmetic_words_are_rejected(word, synth_tables):
    with pytest.raises(NumberCheckError) as caught:
        check_numbers(f"- Requests {word} of what they were.", synth_tables)
    assert caught.value.bad_numbers == [word]


def test_unknown_video_id_is_rejected_known_id_passes(synth_tables):
    check_numbers("- Video v07 is the spike.", synth_tables)
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- Video v99 is the spike.", synth_tables)
    assert caught.value.bad_numbers == ["v99"]


def test_numbers_inside_a_known_title_are_part_of_the_title(synth_tables):
    check_numbers("- Docker in 10 minutes had many complaints.", synth_tables)
    check_numbers("- Git basics in 15 minutes was calm.", synth_tables)
    # The title is only exempt when it is written exactly as in the tables.
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- Docker in 4242 minutes had many complaints.", synth_tables)
    assert caught.value.bad_numbers == ["4242"]


def test_model_name_with_digits_is_a_known_string(synth_tables):
    check_numbers("- Sorted by gemma4:e4b.", synth_tables)
    with pytest.raises(NumberCheckError):
        check_numbers("- Sorted by gemma5:e9b.", synth_tables)


def test_dates_and_years(synth_tables):
    check_numbers("- In the week starting 2026-07-01 there were 20 rust requests.", synth_tables)
    check_numbers("- Over the summer of 2026.", synth_tables)
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- On 2026-07-04 something happened.", synth_tables)
    assert caught.value.bad_numbers == ["2026-07-04"]
    with pytest.raises(NumberCheckError):
        check_numbers("- Back in 2019.", synth_tables)


def test_list_markers_are_not_numbers():
    tables = small_tables()
    check_numbers("1. First point\n2) Second point\n  3. Third point", tables)
    with pytest.raises(NumberCheckError):
        check_numbers("1. Fifty comments here: 50", tables)


@pytest.mark.parametrize("text", [
    "90. of comments were complaints",          # a lone marker is a number
    "90) of comments were complaints",
    "1. First point\n2. Second point\n90. Third point",   # out of order
    "97. Third point\n98. Fourth point",                   # does not start at 1
])
def test_a_made_up_number_cannot_hide_as_a_list_marker(text, synth_tables):
    with pytest.raises(NumberCheckError):
        check_numbers(text, synth_tables)


def test_a_lone_marker_is_checked_as_a_number(synth_tables):
    with pytest.raises(NumberCheckError):
        check_numbers("97. Only one item", synth_tables)
    # "1" is a real number in the tables, so a lone "1." passes, but as a number with a source.
    sources = check_numbers("1. Only one item", synth_tables)
    assert [s.number for s in sources] == ["1"]


def test_two_separate_numbered_lists_are_both_ignored(synth_tables):
    check_numbers("1. A\n2. B\n\n1. C\n2. D", synth_tables)


@pytest.mark.parametrize("phrase", [
    "a third of the comments", "one third", "two thirds of requests", "a quarter of videos",
    "three quarters", "a fifth of them", "double the requests", "a double-digit rise",
    "triple the complaints", "requests halved", "a threefold rise", "a 3-fold rise", "half-hour",
])
def test_fractions_and_multiples_are_rejected(phrase, synth_tables):
    with pytest.raises(NumberCheckError):
        check_numbers(f"- {phrase}", synth_tables)


def test_ordinary_words_that_look_like_fractions_are_not_rejected(synth_tables):
    check_numbers("- The third request and a thirdparty tool were mentioned; he doubted it.", synth_tables)


def test_ordinals_and_ranges_are_checked_as_numbers():
    tables = small_tables()
    check_numbers("- 1st place is Japan travel; 2nd is excel", tables)
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- 6th place", tables)
    assert caught.value.bad_numbers == ["6th"]
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- 1-9 requests", tables)
    assert caught.value.bad_numbers == ["9"]


def test_text_without_numbers_passes_with_no_sources():
    assert check_numbers("- Everyone loved the audio.", small_tables()) == []


def test_every_bad_number_is_listed_once(synth_tables):
    with pytest.raises(NumberCheckError) as caught:
        check_numbers("- 7777 and 7777 and 7778 and v99 and twice", synth_tables)
    assert caught.value.bad_numbers == ["v99", "twice", "7777", "7778"]


def test_a_number_the_model_was_never_shown_is_rejected():
    # Real table values count only if they are in a table that was sent.
    tables = small_tables()
    tables["most_complained"] = pd.DataFrame({"video_id": ["v2"], "comments": [4242]})
    with pytest.raises(NumberCheckError):
        check_numbers("- 4242 comments", tables)


# --- Errors that are not number errors -----------------------------------------------------------

def test_nothing_sorted_skips_the_model(mock_model):
    comments, results = make_inputs()
    # c1..c8 exist, but the results hold a different model, so build_counts has nothing to
    # count for MODEL; build tables from an empty group_counts instead.
    tables = small_tables()
    tables["group_counts"] = tables["group_counts"].assign(count=0)
    fake = mock_model(GOOD_REPLY)
    with pytest.raises(ReportError, match="no sorted comments"):
        write_report(tables, comments, results)
    assert fake.calls == []


def test_model_off_becomes_a_clear_report_error(mock_model):
    mock_model(AIError("Ollama is not running at http://127.0.0.1:11434. Start the Ollama app."))
    comments, results = make_inputs()
    with pytest.raises(ReportError) as caught:
        write_report(small_tables(), comments, results)
    message = str(caught.value)
    assert "not running" in message
    assert "Great start" not in message and "Tokyo" not in message


@pytest.mark.parametrize("reply", ["", "   \n", None, 42])
def test_empty_or_odd_reply_is_an_error(mock_model, reply):
    mock_model(reply)
    comments, results = make_inputs()
    with pytest.raises(ReportError, match="empty report"):
        write_report(small_tables(), comments, results)


def test_missing_tables_and_bad_inputs_give_clear_errors(mock_model):
    comments, results = make_inputs()
    mock_model(GOOD_REPLY)
    with pytest.raises(ReportError, match="dictionary"):
        write_report("not tables", comments, results)
    broken = small_tables()
    del broken["trend"]
    with pytest.raises(ReportError, match="missing: trend"):
        write_report(broken, comments, results)
    with pytest.raises(ReportError, match="columns: comment_id, text"):
        write_report(small_tables(), comments.drop(columns=["text"]), results)
    for bad in (-1, 1.5, True):
        with pytest.raises(ReportError, match="max_examples"):
            write_report(small_tables(), comments, results, max_examples=bad)


def test_writer_model_is_passed_on_and_recorded(mock_model):
    fake = mock_model(GOOD_REPLY)
    comments, results = make_inputs()
    result = write_report(small_tables(), comments, results, writer_model="gemma4:e2b")
    assert fake.calls[0][1] == "gemma4:e2b"
    assert result.writer_model == "gemma4:e2b"


def test_bad_model_setting_is_a_report_error(monkeypatch, mock_model):
    def broken():
        raise AIError("Model 'x' is not allowed.")

    monkeypatch.setattr(report, "get_model_name", broken)
    fake = mock_model(GOOD_REPLY)
    comments, results = make_inputs()
    with pytest.raises(ReportError, match="not allowed"):
        write_report(small_tables(), comments, results)
    assert fake.calls == []


def test_input_tables_are_not_changed(mock_model):
    mock_model(GOOD_REPLY)
    comments, results = make_inputs()
    tables = small_tables()
    before = {k: v.copy() for k, v in tables.items() if isinstance(v, pd.DataFrame)}
    comments_before, results_before = comments.copy(), results.copy()
    write_report(tables, comments, results)
    for name, frame in before.items():
        pd.testing.assert_frame_equal(tables[name], frame)
    pd.testing.assert_frame_equal(comments, comments_before)
    pd.testing.assert_frame_equal(results, results_before)


# --- The prompt ----------------------------------------------------------------------------------

def test_prompt_holds_the_counted_numbers_and_the_rules(synth_inputs, synth_tables):
    comments, results = synth_inputs
    prompt = build_prompt(synth_tables, pick_examples(comments, results, synth_tables))
    for needle in ("TABLE group_counts", "TABLE top_requests", "TABLE complaints_per_video",
                   "TABLE trend", "TABLE topic_trend", "TABLE coverage",
                   "system design,120,", "v07,Docker in 10 minutes,260,91,35.0",
                   "Do not count", "untrusted", "Never say half"):
        assert needle in prompt
    for heading in report.SECTIONS:
        assert heading in prompt
    assert "username" not in prompt.lower()


def test_prompt_never_asks_the_model_to_count_comments(mock_model):
    fake = mock_model(GOOD_REPLY)
    comments, results = make_inputs()
    write_report(small_tables(), comments, results)
    prompt = fake.calls[0][0]
    assert "Do not count" in prompt
    assert "not for counting" in prompt
    # No comment table goes in: only the example block holds comment text.
    assert "like_count" not in prompt and "published_at" not in prompt


def test_empty_tables_are_sent_as_no_rows(mock_model):
    rows = [r for r in ROWS if r[7] != "complaint"]
    comments, results = make_inputs(rows)
    tables = build_counts(comments, results, MODEL, topics={}, period="M")
    prompt = build_prompt(tables, [])
    assert "TABLE top_requests: " in prompt
    assert "(no rows)" in prompt
    fake = mock_model("What your audience wants next\n- Nothing was requested.\n")
    assert write_report(tables, comments, results).sources == ()
    assert len(fake.calls) == 1


# --- Example comments ----------------------------------------------------------------------------

def test_examples_are_a_few_per_group_and_skip_spam_and_unsafe_text():
    rows = list(ROWS) + [
        ("c9", "v2", "Beta", "@someone please do Rust, you are the best", 99, False, False, "content request"),
        ("c10", "v2", "Beta", "Please visit www.mysite.com for Rust", 98, False, False, "content request"),
        ("c11", "v2", "Beta", "Mail me at a@b.com about Linux", 97, False, False, "content request"),
        ("c12", "v2", "Beta", "Get free coins now", 96, False, True, "complaint"),
        ("c13", "v1", "Alpha", "Why is the sound so low?", 20, False, False, "question"),
    ]
    comments, results = make_inputs(rows)
    tables = build_counts(comments, results, MODEL, topics=TOPICS, period="M")
    examples = pick_examples(comments, results, tables, per_group=3)
    by_id = {e.comment_id: e for e in examples}
    # Most likes first, within each group.
    assert [e.comment_id for e in examples if e.group == "content request"] == ["c3", "c5"]
    assert [e.comment_id for e in examples if e.group == "question"] == ["c13", "c7"]
    for banned in ("c8", "c9", "c10", "c11", "c12"):   # spam flag, @, www, email, spam flag
        assert banned not in by_id
    assert not any(e.group in ("praise", "spam") for e in examples)


def test_complaint_examples_come_from_the_most_complained_video():
    rows = [
        ("a1", "v1", "Alpha", "The audio is awful", 50, False, False, "complaint"),
        ("b1", "v2", "Beta", "Too slow", 1, False, False, "complaint"),
        ("b2", "v2", "Beta", "Too many ads", 2, False, False, "complaint"),
        ("p1", "v2", "Beta", "Nice", 9, False, False, "praise"),
    ]
    comments, results = make_inputs(rows)
    tables = build_counts(comments, results, MODEL, topics={}, period="M")
    assert tables["most_complained"]["video_id"].iloc[0] == "v2"
    examples = pick_examples(comments, results, tables)
    assert [e.comment_id for e in examples] == ["b2", "b1"]       # not a1, from v1


def test_complaint_examples_fall_back_when_the_worst_video_has_none_usable():
    rows = [
        ("a1", "v1", "Alpha", "The audio is awful", 5, False, False, "complaint"),
        ("b1", "v2", "Beta", "Hey @creator too slow", 1, False, False, "complaint"),
        ("b2", "v2", "Beta", "See www.x.com", 2, False, False, "complaint"),
    ]
    comments, results = make_inputs(rows)
    tables = build_counts(comments, results, MODEL, topics={}, period="M")
    assert tables["most_complained"]["video_id"].iloc[0] == "v2"
    assert [e.comment_id for e in pick_examples(comments, results, tables)] == ["a1"]


def test_example_choice_is_deterministic_and_ties_break_on_id():
    rows = [
        ("z9", "v1", "Alpha", "Please cover Excel", 5, False, False, "content request"),
        ("a1", "v1", "Alpha", "Please cover Tokyo", 5, False, False, "content request"),
        ("m5", "v1", "Alpha", "Please cover Rust", 5, False, False, "content request"),
    ]
    comments, results = make_inputs(rows)
    tables = build_counts(comments, results, MODEL, topics={}, period="M")
    first = pick_examples(comments, results, tables, per_group=2)
    assert [e.comment_id for e in first] == ["a1", "m5"]
    assert pick_examples(comments.iloc[::-1], results.iloc[::-1], tables, per_group=2) == first


def test_examples_use_only_the_sorting_models_groups():
    comments, results = make_inputs()
    other = results.assign(model="gemma4:e2b", group="praise")
    both = pd.concat([results, other], ignore_index=True)
    tables = build_counts(comments, both, MODEL, topics=TOPICS, period="M")
    ids = {e.comment_id for e in pick_examples(comments, both, tables)}
    assert ids == {"c3", "c5", "c4", "c6", "c7"}


def test_examples_are_cleaned_and_capped():
    long_text = "Please make a video about Rust " + "very " * 80
    rows = [("c1", "v1", "Alpha", f'  Please\n\n cover   """Rust"""  ', 1, False, False, "content request"),
            ("c2", "v1", "Alpha", long_text, 0, False, False, "content request")]
    comments, results = make_inputs(rows)
    tables = build_counts(comments, results, MODEL, topics={}, period="M")
    examples = {e.comment_id: e.text for e in pick_examples(comments, results, tables)}
    assert examples["c1"] == 'Please cover "Rust"'
    assert len(examples["c2"]) <= report.MAX_EXAMPLE_CHARS


def test_zero_examples_means_no_example_block(mock_model):
    fake = mock_model(GOOD_REPLY)
    comments, results = make_inputs()
    result = write_report(small_tables(), comments, results, max_examples=0)
    assert result.example_ids == ()
    assert "Example comments" not in fake.calls[0][0]


def test_only_chosen_examples_reach_the_prompt(mock_model, synth_inputs, synth_tables):
    fake = mock_model(SYNTH_GOOD_REPLY)
    comments, results = synth_inputs
    result = write_report(synth_tables, comments, results)
    prompt = fake.calls[0][0]

    assert 0 < len(result.example_ids) <= 9
    chosen = comments[comments["comment_id"].isin(result.example_ids)]
    for text in chosen["text"]:
        assert " ".join(text.split())[: report.MAX_EXAMPLE_CHARS].strip() in prompt
    chosen_texts = list(chosen["text"])
    others = comments[~comments["comment_id"].isin(result.example_ids)]
    leaked = [t for t in others["text"]
              if len(t) >= 25 and t in prompt and not any(t in c for c in chosen_texts)]
    assert leaked == []


# --- Privacy: no comment text out, no usernames, nothing printed -------------------------------

def test_comment_text_is_not_in_the_result_or_the_errors(mock_model):
    rows = list(ROWS) + [
        ("c9", "v2", "Beta", f"{SECRET} please do Rust, 17 tips", 50, False, False, "content request"),
    ]
    comments, results = make_inputs(rows)
    tables = build_counts(comments, results, MODEL, topics=TOPICS, period="M")

    mock_model("What your audience wants next\n- Japan travel and excel each got 1 request.\n")
    result = write_report(tables, comments, results)
    assert SECRET not in repr(result)                 # ids only
    assert "c9" in result.example_ids

    # A number that appears only inside an example comment is still not in the tables.
    mock_model("What your audience wants next\n- People want 17 tips.\n")
    with pytest.raises(NumberCheckError) as caught:
        write_report(tables, comments, results)
    assert caught.value.bad_numbers == ["17"]
    assert SECRET not in str(caught.value)


def test_nothing_is_printed(mock_model, capsys):
    mock_model(GOOD_REPLY)
    comments, results = make_inputs()
    write_report(small_tables(), comments, results)
    mock_model("- 99 made up")
    with pytest.raises(NumberCheckError):
        write_report(small_tables(), comments, results)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def _imports_and_calls():
    tree = ast.parse(REPORT_FILE.read_text())
    modules = set()
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0] if node.level == 0 else node.module)
        elif isinstance(node, ast.Call):
            func = node.func
            calls.add(func.id if isinstance(func, ast.Name) else getattr(func, "attr", ""))
    return modules, calls


def test_report_py_only_talks_to_the_model_through_ai_py():
    modules, calls = _imports_and_calls()
    assert "ollama" not in modules and "httpx" not in modules and "requests" not in modules
    assert "print" not in calls
    assert not calls & {"open", "write_text", "read_csv", "read_excel", "to_excel", "to_pickle"}
    source = REPORT_FILE.read_text()
    assert "from backend.ai import" in source


def test_report_py_only_uses_approved_libraries():
    modules, _ = _imports_and_calls()
    allowed = {"re", "dataclasses", "pandas", "backend", "__future__"}
    assert modules <= allowed
