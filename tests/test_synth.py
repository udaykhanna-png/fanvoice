"""Tests for backend/synth.py.

Everything is written to tmp_path, never to the real data/ folder. No model, no network.
These tests never read or touch data/labels.csv.
"""

import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest

from backend import counts, synth
from backend.collector import is_mixed_language, load_comments
from backend.groups import GROUPS

PRAISE, QUESTION, REQUEST, COMPLAINT, SUGGESTION, SPAM, OTHER = GROUPS

SAMPLE_COLUMNS = ["comment_id", "video_id", "video_title", "published_at", "text", "like_count"]
INTENDED_COLUMNS = ["comment_id", "intended_group", "topic", "is_mixed_language", "is_ambiguous",
                    "is_spike", "expect_dropped"]
GROUP_TOTALS = [1350, 360, 450, 240, 210, 180, 210]
TOP5 = [("system design", 120), ("react", 95), ("rust", 75), ("interview prep", 60), ("linux", 45)]
LONG_TAIL = {"kubernetes": 10, "flutter": 10, "excel": 10}


# --- shared, generated once ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def data() -> synth.SynthData:
    return synth.generate()


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory: pytest.TempPathFactory, data: synth.SynthData) -> Path:
    folder = tmp_path_factory.mktemp("synth_out")
    synth.write_files(data, folder)
    return folder


@pytest.fixture(scope="module")
def kept(out_dir: Path) -> pd.DataFrame:
    """What the collector makes of sample_synth.csv."""
    return load_comments(out_dir / synth.SAMPLE_NAME, data_dir=out_dir)


@pytest.fixture(scope="module")
def intended(data: synth.SynthData) -> pd.DataFrame:
    """Intended groups of the comments the collector keeps."""
    return data.intended[~data.intended["expect_dropped"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def joined(kept: pd.DataFrame, intended: pd.DataFrame) -> pd.DataFrame:
    table = kept.merge(intended, on="comment_id", validate="one_to_one", suffixes=("", "_intended"))
    table["when"] = pd.to_datetime(table["published_at"])
    return table


@pytest.fixture(scope="module")
def counted(kept: pd.DataFrame, intended: pd.DataFrame) -> dict[str, object]:
    """counts.py run with the intended groups standing in for a model."""
    results = pd.DataFrame({
        "comment_id": intended["comment_id"], "group": intended["intended_group"],
        "model": "intended",
    })
    return counts.build_counts(kept, results, "intended", topics=synth.TOPIC_KEYWORDS, top_n=20)


# --- groups and templates -----------------------------------------------------------------------
def test_group_positions_point_at_the_right_groups():
    """synth.py takes group names by position from groups.py. This guards the order."""
    assert GROUPS == ["praise", "question", "content request", "complaint", "suggestion",
                      "spam", "other"]
    assert (synth.PRAISE, synth.REQUEST, synth.COMPLAINT, synth.SPAM) == (
        PRAISE, REQUEST, COMPLAINT, SPAM)


def test_template_banks_pass_their_own_checks():
    synth.validate_templates()


def test_english_templates_have_no_hinglish_word_and_hinglish_ones_have_one():
    for (group, kind, lang), templates in synth.BANKS.items():
        for template in templates:
            bare = re.sub(r"\{\w+\}", " ", template)
            assert is_mixed_language(bare) == (lang == "hi"), (group, kind, lang)


def test_broken_banks_are_rejected_with_a_clear_message(monkeypatch):
    key = (PRAISE, "plain", "en")
    monkeypatch.setitem(synth.BANKS, key, ["bhai this is great"])
    with pytest.raises(synth.SynthError, match="Hinglish word in English template"):
        synth.validate_templates()
    monkeypatch.setitem(synth.BANKS, key, ["great video about react"])
    with pytest.raises(synth.SynthError, match="names a topic"):
        synth.validate_templates()
    monkeypatch.setitem(synth.BANKS, key, ["great {nonsense}"])
    with pytest.raises(synth.SynthError, match="unknown slot"):
        synth.validate_templates()
    monkeypatch.setitem(synth.BANKS, key, [])
    with pytest.raises(synth.SynthError, match="missing or empty"):
        synth.validate_templates()


def test_topic_keywords_match_counts_py_once_it_is_filled_in():
    if counts.TOPIC_KEYWORDS:
        assert counts.TOPIC_KEYWORDS == synth.TOPIC_KEYWORDS


# --- sizes, dates, videos -----------------------------------------------------------------------
def test_raw_and_cleaned_row_counts(data, kept):
    assert len(data.sample) == 3050
    assert len(kept) == 3000
    cleaning = kept.attrs["cleaning"]
    assert cleaning["rows_read"] == 3050
    assert cleaning["dropped_emoji_only"] == 30
    assert cleaning["dropped_duplicates"] == 20
    assert cleaning["bad_dates"] == 0 and cleaning["no_video_id"] == 0
    assert cleaning["kept"] == 3000


def test_twelve_videos_with_the_plans_sizes_and_titles(kept):
    sizes = kept["video_id"].value_counts().sort_index()
    assert list(sizes.index) == [f"v{i:02d}" for i in range(1, 13)]
    assert sizes.to_dict() == {vid: n for vid, _, _, n in synth.VIDEOS}
    assert kept["video_id"].nunique() == 12
    titles = kept.drop_duplicates("video_id").set_index("video_id")["video_title"].to_dict()
    assert titles == {vid: title for vid, _, title, _ in synth.VIDEOS}
    assert all(synth.topics_in(title) == [] for title in titles.values())


def test_dates_stay_inside_the_three_months_and_cover_13_weeks(kept):
    when = pd.to_datetime(kept["published_at"])
    assert when.min() >= pd.Timestamp("2026-06-01", tz="UTC")
    assert when.max() <= pd.Timestamp("2026-08-30 23:59:59", tz="UTC")
    weeks = when.dt.tz_convert(None).dt.to_period("W-SUN").nunique()
    assert weeks == 13
    video_start = {vid: pd.Timestamp(d, tz="UTC") for vid, d, _, _ in synth.VIDEOS}
    assert (when >= kept["video_id"].map(video_start)).all()


def test_ids_are_plain_sequence_and_unique(data):
    ids = list(data.sample["comment_id"])
    assert ids == [f"s{i:04d}" for i in range(1, 3051)]
    assert list(data.intended["comment_id"]) == ids


# --- group mix, flags, messiness ----------------------------------------------------------------
def test_group_mix_is_exact_and_uses_only_real_groups(intended):
    counts_by_group = intended["intended_group"].value_counts()
    assert set(counts_by_group.index) <= set(GROUPS)
    assert [int(counts_by_group[g]) for g in GROUPS] == GROUP_TOTALS
    assert counts_by_group[PRAISE] == counts_by_group.max()


def test_junk_rows_have_no_group_and_are_flagged(data):
    junk = data.intended[data.intended["expect_dropped"]]
    assert len(junk) == 50
    assert (junk["intended_group"] == "").all()
    assert not data.intended.loc[~data.intended["expect_dropped"], "intended_group"].eq("").any()


def test_hinglish_is_exactly_360_and_matches_the_collector(joined):
    assert int(joined["is_mixed_language"].sum()) == 360
    assert (joined["is_mixed_language"] == joined["is_mixed_language_intended"]).all()
    per_group = joined[joined["is_mixed_language"]]["intended_group"].value_counts()
    assert [int(per_group.get(g, 0)) for g in GROUPS] == [162, 43, 54, 29, 25, 22, 25]


def test_ambiguous_is_exactly_150_and_never_praise_or_other(intended):
    flagged = intended[intended["is_ambiguous"]]
    assert len(flagged) == 150
    assert set(flagged["intended_group"]) == {QUESTION, REQUEST, COMPLAINT, SUGGESTION, SPAM}


def test_spam_has_links_in_60_percent_and_the_collector_flags_only_those(joined):
    spam = joined[joined["intended_group"] == SPAM]
    assert len(spam) == 180
    assert int(spam["is_spam_flag"].sum()) == 108
    assert not joined.loc[joined["intended_group"] != SPAM, "is_spam_flag"].any()


def test_links_only_use_reserved_fictional_hosts(data):
    for text in data.sample["text"]:
        for host in re.findall(r"(?:https?://|www\.)([^\s/]+)", text):
            assert host.endswith((".example", ".invalid")), host


def test_messiness_shares(kept):
    text = kept["text"]
    emoji = text.map(lambda t: any(e in t for e in synth.EMOJI))
    assert 740 <= int(emoji.sum()) <= 760
    assert 145 <= int(text.map(str.isupper).sum()) <= 155
    one_word = text.map(lambda t: len(re.findall(r"[A-Za-z0-9']+", t)) == 1)
    assert 240 <= int(one_word.sum()) <= 270


def test_no_usernames_newlines_or_mentions_in_the_text(data):
    for text in data.sample["text"]:
        assert "@" not in text and "\n" not in text
        assert text == " ".join(text.split())


# --- planted answers ----------------------------------------------------------------------------
def test_planted_top_five_requests_are_found_in_order(counted):
    top = counted["top_requests"].head(5)
    assert list(zip(top["topic"], top["comments"])) == TOP5


def test_long_tail_vague_requests_and_one_topic_per_request(counted):
    table = counted["top_requests"].set_index("topic")["comments"].to_dict()
    assert {t: table[t] for t in LONG_TAIL} == LONG_TAIL
    assert sum(table.values()) == 425            # 395 + 30: each request names exactly one topic
    coverage = counted["coverage"].set_index("item")["count"]
    assert int(coverage["unmatched_requests"]) == 25
    assert int(counted["group_counts"].set_index("group").loc[REQUEST, "count"]) == 450


def test_group_counts_from_counts_py_match_the_plan(counted):
    table = counted["group_counts"]
    assert list(table["count"]) == GROUP_TOTALS
    assert int(table["mixed"].sum()) == 360


def test_intended_topics_match_the_text(joined):
    requests = joined[joined["intended_group"] == REQUEST]
    for _, row in requests.iterrows():
        expected = [row["topic"]] if row["topic"] else []
        assert synth.topics_in(row["text"]) == expected
    assert (joined.loc[joined["intended_group"] != REQUEST, "topic"] == "").all()


def test_topic_words_in_non_requests_are_rare(joined):
    others = joined[joined["intended_group"] != REQUEST]
    share = others["text"].map(lambda t: bool(synth.topics_in(t))).mean()
    assert 0 < share <= 0.02


def test_complaint_spike_on_v07(counted, joined):
    per_video = counted["complaints_per_video"]
    top = per_video.iloc[0]
    assert (top["video_id"], int(top["complaints"]), float(top["complaint_pct"])) == ("v07", 91, 35.0)
    assert counted["most_complained"].iloc[0]["video_id"] == "v07"
    rest = per_video[per_video["video_id"] != "v07"]
    assert int(rest["complaints"].sum()) == 149
    assert (rest["complaints"] <= 17).all()
    assert rest["complaint_pct"].between(5.0, 6.5).all()
    assert rest["complaint_pct"].max() < per_video["complaint_pct"].iloc[0]
    spike = joined[joined["is_spike"]]
    assert len(spike) == 91
    assert set(spike["video_id"]) == {"v07"} and set(spike["intended_group"]) == {COMPLAINT}


def test_rust_rises_by_month_and_week_while_other_topics_do_not(joined, counted):
    rust = joined[joined["topic"] == "rust"]
    assert rust["when"].dt.month.value_counts().sort_index().to_dict() == {6: 10, 7: 20, 8: 45}

    weekly = counted["topic_trend"].set_index("period_start")
    early, late = weekly.iloc[:4], weekly.iloc[-4:]
    assert late["rust"].mean() > 2 * early["rust"].mean()
    for topic in ("system design", "react", "interview prep", "linux"):
        assert late[topic].mean() <= 1.5 * early[topic].mean()


def test_trend_has_13_weeks_and_no_empty_week(counted):
    trend = counted["trend"]
    assert len(trend) == 13
    assert (trend["total"] > 0).all()


# --- files --------------------------------------------------------------------------------------
def test_sample_file_has_exactly_six_columns_and_no_group_column(out_dir):
    sample = pd.read_csv(out_dir / synth.SAMPLE_NAME, dtype=str, keep_default_na=False)
    assert list(sample.columns) == SAMPLE_COLUMNS
    header = (out_dir / synth.SAMPLE_NAME).read_text(encoding="utf-8").splitlines()[0]
    assert not any(word in header for word in ("group", "intended", "topic", "spike"))


def test_intended_file_has_the_plans_columns_and_valid_groups(out_dir):
    path = out_dir / "synth" / synth.INTENDED_NAME
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(table.columns) == INTENDED_COLUMNS
    assert set(table["intended_group"]) <= set(GROUPS) | {""}
    assert len(table) == 3050
    assert (table["expect_dropped"] == "True").sum() == 50


def test_the_collector_loads_the_file_without_errors(kept):
    assert list(kept.columns) == [
        "comment_id", "video_id", "video_title", "published_at", "text", "like_count",
        "is_spam_flag", "is_mixed_language"]
    assert kept["like_count"].min() >= 0
    assert kept["like_count"].max() >= 100 and (kept["like_count"] <= 5).mean() > 0.7


# --- reproducibility ----------------------------------------------------------------------------
def test_same_seed_gives_identical_tables_and_byte_identical_files(data, tmp_path):
    again = synth.generate(synth.SEED)
    pd.testing.assert_frame_equal(data.sample, again.sample)
    pd.testing.assert_frame_equal(data.intended, again.intended)
    first, second = tmp_path / "a", tmp_path / "b"
    one = synth.write_files(data, first)
    two = synth.write_files(again, second)
    for left, right in zip(one, two):
        assert left.read_bytes() == right.read_bytes()


def test_another_seed_changes_the_text_but_keeps_every_planted_count(data):
    other = synth.generate(seed=7)
    assert not other.sample["text"].equals(data.sample["text"])
    kept = other.intended[~other.intended["expect_dropped"]]
    assert [int((kept["intended_group"] == g).sum()) for g in GROUPS] == GROUP_TOTALS
    assert int(kept["is_mixed_language"].sum()) == 360
    assert int(kept["is_spike"].sum()) == 91
    assert kept["topic"].value_counts().drop("").to_dict() == {
        "system design": 120, "react": 95, "rust": 75, "interview prep": 60, "linux": 45,
        "kubernetes": 10, "flutter": 10, "excel": 10}


def test_write_files_refuses_to_overwrite_unless_asked(data, tmp_path):
    synth.write_files(data, tmp_path)
    with pytest.raises(FileExistsError, match="--overwrite"):
        synth.write_files(data, tmp_path)
    synth.write_files(data, tmp_path, overwrite=True)


# --- labelling set ------------------------------------------------------------------------------
def test_labelling_set_is_stratified_blind_and_reproducible(data, intended, joined):
    picked = synth.pick_labelling_set(data.sample, data.intended)
    assert list(picked.columns) == ["comment_id", "text"]
    assert len(picked) == 300 and picked["comment_id"].is_unique
    chosen = joined[joined["comment_id"].isin(picked["comment_id"])]
    assert len(chosen) == 300
    per_group = chosen["intended_group"].value_counts()
    assert all(int(per_group[g]) >= 10 for g in GROUPS)
    assert [int(per_group[g]) for g in GROUPS] == [135, 36, 45, 24, 21, 18, 21]
    assert 34 <= int(chosen["is_mixed_language"].sum()) <= 38
    assert 13 <= int(chosen["is_ambiguous"].sum()) <= 17
    assert list(picked["comment_id"]) != sorted(picked["comment_id"])

    again = synth.pick_labelling_set(data.sample, data.intended)
    pd.testing.assert_frame_equal(picked, again)
    as_read = synth.pick_labelling_set(
        data.sample.astype(str), data.intended.astype(str))   # booleans read back as text
    pd.testing.assert_frame_equal(picked, as_read)


def test_labelling_set_rejects_an_impossible_size(data):
    with pytest.raises(synth.SynthError):
        synth.pick_labelling_set(data.sample, data.intended, size=5000)


def test_apportion_adds_up_exactly():
    assert sum(synth._apportion(300, [1350, 360, 450, 240, 210, 180, 210])) == 300
    assert synth._apportion(0, [1.0, 2.0]) == [0, 0]
    assert synth._apportion(10, [1, 1, 1]) == [4, 3, 3]


# --- blind labelling sheet ----------------------------------------------------------------------
def test_sheet_has_three_columns_300_unique_rows_and_an_empty_label(data, tmp_path):
    path, _ = synth.write_labelling_sheet(data, tmp_path / "sheet.csv")
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(sheet.columns) == ["comment_id", "text", "label"]
    assert len(sheet) == 300 and sheet["comment_id"].is_unique
    assert (sheet["label"] == "").all()
    assert path.read_text(encoding="utf-8").splitlines()[0] == "comment_id,text,label"


def test_sheet_rows_come_from_the_sample_unchanged_and_skip_junk_rows(data, tmp_path):
    path, _ = synth.write_labelling_sheet(data, tmp_path / "sheet.csv")
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    text_of = dict(zip(data.sample["comment_id"], data.sample["text"]))
    assert set(sheet["comment_id"]) <= set(text_of)
    assert all(text_of[c] == t for c, t in zip(sheet["comment_id"], sheet["text"]))
    junk = set(data.intended.loc[data.intended["expect_dropped"], "comment_id"])
    assert not junk & set(sheet["comment_id"])


def test_sheet_never_leaks_the_intended_columns_and_stays_stratified_and_shuffled(data, tmp_path):
    path, _ = synth.write_labelling_sheet(data, tmp_path / "sheet.csv")
    raw = path.read_text(encoding="utf-8")
    header = raw.splitlines()[0]
    for column in synth.INTENDED_COLUMNS[1:]:
        assert column not in header
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert not any(t[:1] in "=+-@" for t in sheet["text"] if t)   # no spreadsheet formulas
    assert list(sheet["comment_id"]) != sorted(sheet["comment_id"])
    # the hidden groups are still the stratified mix (looked up here in the test only)
    groups = sheet.merge(data.intended, on="comment_id")["intended_group"].value_counts()
    assert [int(groups[g]) for g in GROUPS] == [135, 36, 45, 24, 21, 18, 21]


def test_sheet_is_reproducible_and_copies_hash_the_same(data, tmp_path):
    first, hash_one = synth.write_labelling_sheet(data, tmp_path / "one.csv")
    second, hash_two = synth.write_labelling_sheet(synth.generate(), tmp_path / "two.csv")
    assert first.read_bytes() == second.read_bytes() and hash_one == hash_two
    copy = tmp_path / "sheet_b.csv"
    copy.write_bytes(first.read_bytes())
    assert hashlib.sha256(copy.read_bytes()).hexdigest() == hash_one


def test_sheet_refuses_to_overwrite_and_never_replaces_a_filled_in_sheet(data, tmp_path):
    path = tmp_path / "sheet.csv"
    synth.write_labelling_sheet(data, path)
    with pytest.raises(FileExistsError, match="--overwrite"):
        synth.write_labelling_sheet(data, path)
    synth.write_labelling_sheet(data, path, overwrite=True)          # still empty: allowed
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    sheet.loc[0, "label"] = "praise"
    sheet.to_csv(path, index=False)
    before = path.read_bytes()
    with pytest.raises(synth.SynthError, match="already has labels"):
        synth.write_labelling_sheet(data, path, overwrite=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", ["labels.csv", "labels.xlsx", "Labels.CSV", "synth/sheet.csv"])
def test_sheet_refuses_the_frozen_labels_file_and_the_intended_folder(data, tmp_path, bad):
    target = tmp_path / bad
    with pytest.raises(synth.SynthError):
        synth.write_labelling_sheet(data, target, overwrite=True)
    assert not target.exists()


def test_sheet_cli_writes_only_the_sheet_and_prints_banner_and_hash_but_no_text(
        data, tmp_path, capsys):
    sheet_path = tmp_path / "labels" / "sheet.csv"
    assert synth.main(["--labelling-sheet", "--sheet-path", str(sheet_path)]) == 0
    shown = capsys.readouterr().out
    assert "SYNTHETIC DATA" in shown
    assert hashlib.sha256(sheet_path.read_bytes()).hexdigest() in shown
    for text in pd.read_csv(sheet_path, dtype=str, keep_default_na=False)["text"]:
        if len(text) > 12:
            assert text not in shown
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["sheet.csv"]
    assert synth.main(["--labelling-sheet", "--sheet-path", str(sheet_path)]) == 1
    assert "already exists" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        synth.main(["--sheet-path", str(sheet_path)])                 # needs --labelling-sheet


def test_the_default_sheet_path_is_not_the_frozen_labels_file():
    assert synth.LABELS_DIR.name == "labels" and synth.SHEET_NAME == "sheet.csv"
    assert synth.SHEET_NAME not in synth.RESERVED_LABEL_FILES


# --- command line and source rules --------------------------------------------------------------
def test_cli_prints_counts_and_the_synthetic_banner_but_no_comment_text(data, tmp_path, capsys):
    assert synth.main(["--out-dir", str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert "SYNTHETIC DATA" in shown
    assert "per_group" in shown and "hinglish" in shown
    assert (tmp_path / synth.SAMPLE_NAME).is_file()
    for text in data.sample["text"].head(60):
        if len(text) > 12:
            assert text not in shown
    assert synth.main(["--out-dir", str(tmp_path)]) == 1
    assert "already exists" in capsys.readouterr().err


def test_the_source_uses_no_model_and_no_network():
    source = Path(synth.__file__).read_text(encoding="utf-8")
    for forbidden in ("ollama", "backend.ai", "import requests", "urllib", "import socket"):
        assert forbidden not in source
