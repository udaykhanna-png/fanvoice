"""Turn the sorted comments into the small tables the report and dashboard show.

Inputs: the collector's table and the results file (data/results.csv), joined on
comment_id for one chosen model. Everything here is plain pandas: no AI, no
calls to ai.py or sorter.py, nothing printed. No output table holds comment text.

No row is dropped silently. Every row left out of a table is counted, with the
reason, in the "coverage" table.

Content requests are grouped into topics by keywords (open decision 2, settled:
keyword topics). The keyword list is data: TOPIC_KEYWORDS below, or pass your own.
For comments that have no keyword list (a real channel), discover_topics() builds one
from the words people use most in their content requests. It is plain counting, no AI.
"""

import re
from pathlib import Path

import pandas as pd

from backend.groups import GROUPS

RESULTS_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "results.csv"

COMMENT_COLUMNS: list[str] = [
    "comment_id",
    "video_id",
    "video_title",
    "published_at",
    "text",
    "like_count",
    "is_mixed_language",
]
RESULT_COLUMNS: list[str] = ["comment_id", "group", "model"]

# groups.py keeps the groups in a fixed order. Taken from there by position,
# never typed. tests/test_counts.py checks these still point at the right groups.
REQUEST_GROUP: str = GROUPS[2]
COMPLAINT_GROUP: str = GROUPS[3]

# Topic name -> keywords. Matching ignores case and uses whole words only.
# Copied from the "Topics and keywords" table in docs/synth_plan.md (DRAFT, waiting for the BBA
# partner's review). The synthetic comments use exactly these topics; for real comments the BBA
# partner should extend the list. A content request that names none of them is counted as unmatched.
# synth.TOPIC_KEYWORDS holds the other copy, and tests/test_synth.py checks the two stay equal.
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "system design": ["system design", "hld", "lld"],
    "react": ["react", "reactjs", "react.js"],
    "rust": ["rust", "rustlang"],
    "interview prep": ["interview", "interviews", "leetcode", "dsa"],
    "linux": ["linux", "ubuntu"],
    "kubernetes": ["kubernetes", "k8s"],
    "flutter": ["flutter"],
    "excel": ["excel", "spreadsheet"],
}

# Words that never name a topic: grammar, polite requests and the words around "make a video on ...".
# English, plus romanised Hindi (Hinglish). Data, so the BBA partner can extend it.
TOPIC_STOPWORDS: frozenset[str] = frozenset("""
a an the and or but if so as at by for from in into of on onto to with without about around over under after
before again also just only very really too more most much many some any all each every other another such
is are was were be been being am do does did done doing have has had having can could would should will shall may
might must need needs want wants wanted like love loved please pls plz plss kindly sir mam madam bro bhai bhaiya
brother yaar dude guys guy anyone someone everyone you your yours yourself we us our i me my mine he she they them
their it its this that these those here there what which who whom whose when where why how now then than thanks
thank thx great good nice best awesome amazing cool super wow make making made create creating cover covering
covered video videos vid vids next topic topics tutorial tutorials series part parts full complete detailed detail
explain explaining explanation explained show showing teach teaching tell make request requests suggest suggestion
channel episode episodes content one two three get got give know learn learning use using try trying let lets
ek ka ki ke ko pe par se me mein hai hain ho tha thi the kya kab kaise kyun aur bhi nahi nhi karo kro kijiye karna
banao banaiye bana banado banana dedo dijiye chahiye chahie mujhe hume humein aap tum tumhare apne iske uske isko
user next soon again ever never always still yet already maybe sometime sometimes time times day days week weeks
""".split())
MAX_DISCOVERED_TOPICS: int = 25
MIN_TOPIC_COMMENTS: int = 2
_BREAKS = re.compile(r"[,;:!?()\[\]\n]|\.(?=\s|$)")
_WORD = re.compile(r"^[a-z0-9][a-z0-9+#.\-]*$")

# "W" = weeks starting on Monday, "M" = calendar months.
PERIODS: dict[str, str] = {"W": "W-SUN", "M": "M"}
DEFAULT_TOP_N: int = 5
MOST_COMPLAINED_N: int = 3
TOP_COMPLAINTS_N: int = 3

GROUP_COUNT_COLUMNS: list[str] = ["group", "count", "mixed", "not_mixed", "share_pct"]
REQUEST_COLUMNS: list[str] = ["rank", "topic", "comments", "likes", "mixed"]
VIDEO_COLUMNS: list[str] = ["video_id", "video_title", "comments", "complaints", "complaint_pct"]
# No text column: main.py looks the text up by comment_id for these few rows only.
TOP_COMPLAINT_COLUMNS: list[str] = ["rank", "comment_id", "video_id", "video_title", "likes"]

_TRUE_WORDS: frozenset[str] = frozenset({"true", "1", "yes"})


def load_results(path: Path = RESULTS_PATH) -> pd.DataFrame:
    """Read the results file and check it has the columns counts need."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Results file {path.name} not found. Sort some comments first.")
    try:
        results = pd.read_csv(path, dtype={"comment_id": str, "group": str, "model": str})
    except pd.errors.EmptyDataError:
        raise ValueError(f"Results file {path.name} is empty.") from None
    _check_columns(results, RESULT_COLUMNS, f"Results file {path.name}")
    return results


def build_counts(comments: pd.DataFrame, results: pd.DataFrame, model: str,
                 topics: dict[str, list[str]] | None = None,
                 period: str = "W", top_n: int = DEFAULT_TOP_N) -> dict[str, object]:
    """Join comments to one model's groups and return every counted table.

    Keys: model, group_counts, top_requests, complaints_per_video,
    most_complained, top_complaints, trend, topic_trend, coverage.
    """
    topics = _check_topics(TOPIC_KEYWORDS if topics is None else topics)
    if period not in PERIODS:
        raise ValueError(f"period must be one of {', '.join(PERIODS)}. Got {period!r}.")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError(f"top_n must be a whole number of 1 or more. Got {top_n!r}.")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Choose a model name, for example gemma4:e4b.")
    model = model.strip()

    _check_columns(comments, COMMENT_COLUMNS, "The comment table")
    _check_columns(results, RESULT_COLUMNS, "The results table")

    table, coverage = _join(comments, results, model)
    matches = _topic_matches(table, topics)

    group_counts = _group_counts(table)
    top_requests, unmatched = _top_requests(table, matches, top_n)
    per_video, no_video_id = _complaints_per_video(table)
    trend, topic_trend, no_date = _trends(table, matches, PERIODS[period])

    coverage["unmatched_requests"] = unmatched
    coverage["no_video_id"] = no_video_id
    coverage["no_date_in_trend"] = no_date

    return {
        "model": model,
        "group_counts": group_counts,
        "top_requests": top_requests,
        "complaints_per_video": per_video,
        "most_complained": per_video.head(MOST_COMPLAINED_N).reset_index(drop=True),
        "top_complaints": _top_complaints(table),
        "trend": trend,
        "topic_trend": topic_trend,
        "coverage": pd.DataFrame(
            {"item": list(coverage), "count": [int(v) for v in coverage.values()]}
        ),
    }


def discover_topics(comments: pd.DataFrame, results: pd.DataFrame, model: str,
                    max_topics: int = MAX_DISCOVERED_TOPICS,
                    min_comments: int = MIN_TOPIC_COMMENTS) -> dict[str, list[str]]:
    """Topics found in the content requests themselves: the words and word pairs several people used.

    For comments with no keyword list. A word or a pair of neighbouring words counts once per comment;
    grammar and "please make a video on" style words are ignored (TOPIC_STOPWORDS); a word that is only
    ever part of a frequent pair is dropped in favour of the pair. Returns {topic: [keyword]} in the
    form build_counts takes, most common first. It is rough: a person should read it.
    """
    _check_columns(comments, COMMENT_COLUMNS, "The comment table")
    _check_columns(results, RESULT_COLUMNS, "The results table")
    if isinstance(min_comments, bool) or not isinstance(min_comments, int) or min_comments < 1:
        raise ValueError(f"min_comments must be a whole number of 1 or more. Got {min_comments!r}.")
    if isinstance(max_topics, bool) or not isinstance(max_topics, int) or max_topics < 1:
        raise ValueError(f"max_topics must be a whole number of 1 or more. Got {max_topics!r}.")
    table, _ = _join(comments, results, str(model).strip())
    requests = table.loc[table["group"] == REQUEST_GROUP, "text"]

    word_counts: dict[str, int] = {}
    pair_counts: dict[str, int] = {}
    for text in requests:
        words: set[str] = set()
        pairs: set[str] = set()
        for segment in _BREAKS.split(str(text).lower()):
            previous: str | None = None
            for raw in segment.split():
                token = raw.strip("\"'`*_-.")
                keep = (bool(_WORD.match(token)) and token not in TOPIC_STOPWORDS
                        and (len(token) >= 3 or any(ch in token for ch in "0123456789+#")))
                if not keep:
                    previous = None
                    continue
                words.add(token)
                if previous is not None:
                    pairs.add(f"{previous} {token}")
                previous = token
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        for pair in pairs:
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

    frequent_pairs = {pair: n for pair, n in pair_counts.items() if n >= min_comments}
    chosen: dict[str, int] = dict(frequent_pairs)
    for word, n in word_counts.items():
        if n < min_comments:
            continue
        inside = [pn for pair, pn in frequent_pairs.items() if word in pair.split()]
        if any(pn >= 0.7 * n for pn in inside):
            continue
        chosen[word] = n
    ranked = sorted(chosen.items(), key=lambda item: (-item[1], item[0]))[:max_topics]
    return {topic: [topic] for topic, _ in ranked}


def _check_columns(df: pd.DataFrame, needed: list[str], name: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{name} must be a pandas table.")
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing column(s): {', '.join(missing)}.")


def _check_topics(topics: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return {topic: cleaned lowercase keywords}. Topics with no keywords are kept."""
    if not isinstance(topics, dict):
        raise ValueError("topics must be a dictionary of topic name -> list of keywords.")
    cleaned: dict[str, list[str]] = {}
    for topic, keywords in topics.items():
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("Every topic needs a non-empty name.")
        if isinstance(keywords, str) or not all(isinstance(k, str) for k in keywords):
            raise ValueError(f"Topic {topic!r}: keywords must be a list of words.")
        cleaned[topic.strip()] = [k.strip().lower() for k in keywords if k.strip()]
    return cleaned


def _as_bool(values: pd.Series) -> pd.Series:
    """True/False from bools, or from text like 'True'/'false'/'1' read from a CSV."""
    if values.dtype == bool:
        return values
    return values.map(
        lambda v: v if isinstance(v, bool) else str(v).strip().lower() in _TRUE_WORDS
    ).astype(bool)


def _join(comments: pd.DataFrame, results: pd.DataFrame,
          model: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep this model's results, join them to the comments, count what is left out."""
    mine = results.loc[results["model"].astype(str).str.strip() == model,
                       ["comment_id", "group"]].copy()
    if mine.empty:
        found = sorted(results["model"].dropna().astype(str).str.strip().unique())
        names = ", ".join(found) if found else "none"
        raise ValueError(f"No results for model {model!r}. Models in the results: {names}.")

    bad = mine[~mine["group"].isin(GROUPS)]
    if not bad.empty:
        raise ValueError(
            f"The results have a group that is not one of the 7 groups "
            f"(comment_id {str(bad['comment_id'].iloc[0])!r}, model {model!r})."
        )

    mine["comment_id"] = mine["comment_id"].astype(str)
    duplicate_results = mine["comment_id"].duplicated()
    mine = mine[~duplicate_results]

    table = comments[COMMENT_COLUMNS].copy()
    table["comment_id"] = table["comment_id"].astype(str)
    duplicate_ids = table["comment_id"].duplicated()
    table = table[~duplicate_ids]

    joined = table.merge(mine, on="comment_id", how="left", validate="one_to_one")
    sorted_rows = joined["group"].notna()
    counted = joined[sorted_rows].reset_index(drop=True)

    counted["video_id"] = counted["video_id"].fillna("").astype(str).str.strip()
    counted["video_title"] = counted["video_title"].fillna("").astype(str).str.strip()
    counted["text"] = counted["text"].fillna("").astype(str)
    counted["like_count"] = (
        pd.to_numeric(counted["like_count"], errors="coerce").fillna(0).astype(int)
    )
    counted["is_mixed_language"] = _as_bool(counted["is_mixed_language"])
    counted["published_at"] = _as_dates(counted["published_at"])

    coverage = {
        "comments_in_table": len(comments),
        "duplicate_comment_ids": int(duplicate_ids.sum()),
        "not_sorted": int((~sorted_rows).sum()),
        "counted": len(counted),
        "duplicate_results": int(duplicate_results.sum()),
        "results_not_in_comments": int((~mine["comment_id"].isin(table["comment_id"])).sum()),
    }
    return counted, coverage


def _as_dates(values: pd.Series) -> pd.Series:
    """UTC dates. Missing or unreadable dates become NaT."""
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("UTC")
    return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")


def _topic_matches(table: pd.DataFrame, topics: dict[str, list[str]]) -> pd.DataFrame:
    """One True/False column per topic: does a content request name this topic?

    Only content requests can match. Whole words only, case ignored.
    """
    is_request = table["group"] == REQUEST_GROUP
    lowered = table["text"].str.lower()
    columns: dict[str, pd.Series] = {}
    for topic, keywords in topics.items():
        if not keywords:
            columns[topic] = pd.Series(False, index=table.index)
            continue
        words = "|".join(re.escape(k) for k in keywords)
        pattern = rf"(?<!\w)(?:{words})(?!\w)"
        columns[topic] = is_request & lowered.str.contains(pattern, regex=True)
    return pd.DataFrame(columns, index=table.index, dtype=bool)


def _group_counts(table: pd.DataFrame) -> pd.DataFrame:
    total = table["group"].value_counts().reindex(GROUPS, fill_value=0)
    mixed = (
        table.loc[table["is_mixed_language"], "group"]
        .value_counts()
        .reindex(GROUPS, fill_value=0)
    )
    counted = int(total.sum())
    share = (total / counted * 100).round(1) if counted else total * 0.0
    return pd.DataFrame({
        "group": GROUPS,
        "count": total.to_numpy(dtype=int),
        "mixed": mixed.to_numpy(dtype=int),
        "not_mixed": (total - mixed).to_numpy(dtype=int),
        "share_pct": share.to_numpy(dtype=float),
    })


def _top_requests(table: pd.DataFrame, matches: pd.DataFrame,
                  top_n: int) -> tuple[pd.DataFrame, int]:
    """Rank topics by comments, then likes, then name. Returns (table, unmatched)."""
    is_request = table["group"] == REQUEST_GROUP
    matched_any = matches.any(axis=1) if not matches.empty else pd.Series(False, index=table.index)
    unmatched = int((is_request & ~matched_any).sum())

    rows = [
        {
            "topic": topic,
            "comments": int(matches[topic].sum()),
            "likes": int(table.loc[matches[topic], "like_count"].sum()),
            "mixed": int(table.loc[matches[topic], "is_mixed_language"].sum()),
        }
        for topic in matches.columns
    ]
    ranked = pd.DataFrame(rows, columns=REQUEST_COLUMNS[1:])
    ranked = ranked[ranked["comments"] > 0]
    ranked = ranked.sort_values(
        ["comments", "likes", "topic"], ascending=[False, False, True]
    ).head(top_n).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked.astype({c: int for c in ["rank", "comments", "likes", "mixed"]}), unmatched


def _complaints_per_video(table: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Every video with its complaint count. Rows with no video id are left out."""
    has_video = table["video_id"] != ""
    no_video_id = int((~has_video).sum())
    videos = table[has_video]
    if videos.empty:
        return pd.DataFrame(columns=VIDEO_COLUMNS), no_video_id

    per_video = (
        videos.assign(is_complaint=videos["group"] == COMPLAINT_GROUP)
        .groupby("video_id", sort=True)
        .agg(
            video_title=("video_title", "first"),
            comments=("group", "size"),
            complaints=("is_complaint", "sum"),
        )
        .reset_index()
    )
    per_video["comments"] = per_video["comments"].astype(int)
    per_video["complaints"] = per_video["complaints"].astype(int)
    per_video["complaint_pct"] = (
        per_video["complaints"] / per_video["comments"] * 100
    ).round(1)
    per_video = per_video.sort_values(
        ["complaints", "complaint_pct", "video_id"], ascending=[False, False, True]
    ).reset_index(drop=True)
    return per_video[VIDEO_COLUMNS], no_video_id


def _top_complaints(table: pd.DataFrame, n: int = TOP_COMPLAINTS_N) -> pd.DataFrame:
    """The complaints with the most likes. Ties: the newer comment first, then the comment id.

    Every complaint can be listed, with or without a video or a date. No text column.
    """
    complaints = table[table["group"] == COMPLAINT_GROUP]
    ranked = complaints.sort_values(
        ["like_count", "published_at", "comment_id"], ascending=[False, False, True], na_position="last"
    ).head(n)   # a complaint with no date goes after dated ones with the same likes
    out = pd.DataFrame({
        "rank": range(1, len(ranked) + 1),
        "comment_id": ranked["comment_id"].astype(str).to_numpy(),
        "video_id": ranked["video_id"].to_numpy(),
        "video_title": ranked["video_title"].to_numpy(),
        "likes": ranked["like_count"].astype(int).to_numpy(),
    }, columns=TOP_COMPLAINT_COLUMNS)
    return out.astype({"rank": int, "likes": int})


def _trends(table: pd.DataFrame, matches: pd.DataFrame,
            freq: str) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Comments per period per group, and content requests per period per topic.

    Periods with no comments are filled with 0. Rows with no date are left out
    and counted. Returns (trend, topic_trend, no_date).
    """
    has_date = table["published_at"].notna()
    no_date = int((~has_date).sum())
    topics = list(matches.columns)
    if not has_date.any():
        return (
            pd.DataFrame(columns=["period_start", "total", *GROUPS]),
            pd.DataFrame(columns=["period_start", *topics]),
            no_date,
        )

    dated = table[has_date]
    periods = dated["published_at"].dt.tz_convert(None).dt.to_period(freq)
    full_range = pd.period_range(periods.min(), periods.max(), freq=freq)
    starts = full_range.start_time.strftime("%Y-%m-%d")

    by_group = (
        pd.crosstab(periods, dated["group"])
        .reindex(index=full_range, columns=GROUPS, fill_value=0)
        .astype(int)
    )
    trend = pd.DataFrame({"period_start": starts, "total": by_group.sum(axis=1).to_numpy()})
    for group in GROUPS:
        trend[group] = by_group[group].to_numpy()

    topic_trend = pd.DataFrame({"period_start": starts})
    for topic in topics:
        hits = periods[matches.loc[has_date, topic]]
        topic_trend[topic] = (
            hits.value_counts().reindex(full_range, fill_value=0).astype(int).to_numpy()
        )
    return trend, topic_trend, no_date
