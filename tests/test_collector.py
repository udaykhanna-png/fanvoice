"""Tests for backend/collector.py. Tiny fake files in tmp_path only."""

from pathlib import Path

import pandas as pd
import pytest

from backend.collector import (
    MAX_TEXT_CHARS,
    OUTPUT_COLUMNS,
    CollectorError,
    is_mixed_language,
    is_spam,
    load_comments,
)


def make_row(comment_id: str, video_id: str, text: str, date: str = "2026-01-05",
             likes: str = "1") -> dict[str, str]:
    return {
        "comment_id": comment_id,
        "video_id": video_id,
        "video_title": f"Title {video_id}",
        "published_at": date,
        "text": text,
        "like_count": likes,
    }


BASE_ROWS = [
    make_row("c1", "v1", "Great video, thanks!", likes="3"),
    make_row("c2", "v1", "What mic do you use?", date="2026-01-06"),
    make_row("c3", "v2", "Please make a video on budgeting", date="2026-02-01", likes="10"),
]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


def write_csv(folder: Path, rows: list[dict[str, str]], name: str = "comments.csv") -> Path:
    path = folder / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_xlsx(folder: Path, rows: list[dict[str, str]], name: str = "comments.xlsx") -> Path:
    path = folder / name
    pd.DataFrame(rows).to_excel(path, index=False)
    return path


# --- file type, location and readability -------------------------------------

def test_csv_and_xlsx_give_same_output(data_dir: Path) -> None:
    from_csv = load_comments(write_csv(data_dir, BASE_ROWS), data_dir)
    from_xlsx = load_comments(write_xlsx(data_dir, BASE_ROWS), data_dir)
    pd.testing.assert_frame_equal(from_csv, from_xlsx)
    assert len(from_csv) == 3


@pytest.mark.parametrize("name", ["comments.txt", "comments.json", "comments.xls"])
def test_other_file_types_rejected(data_dir: Path, name: str) -> None:
    path = data_dir / name
    path.write_text("text,video_id,published_at\nhello,v1,2026-01-01\n")
    with pytest.raises(CollectorError, match=name):
        load_comments(path, data_dir)


def test_file_outside_data_dir_rejected(tmp_path: Path, data_dir: Path) -> None:
    outside = write_csv(tmp_path, BASE_ROWS, name="outside.csv")
    with pytest.raises(CollectorError, match="outside.csv"):
        load_comments(outside, data_dir)


def test_symlink_pointing_outside_rejected(tmp_path: Path, data_dir: Path) -> None:
    outside = write_csv(tmp_path, BASE_ROWS, name="outside.csv")
    link = data_dir / "link.csv"
    link.symlink_to(outside)
    with pytest.raises(CollectorError, match="link.csv"):
        load_comments(link, data_dir)


def test_missing_file_rejected(data_dir: Path) -> None:
    with pytest.raises(CollectorError, match="nothere.csv"):
        load_comments(data_dir / "nothere.csv", data_dir)


def test_missing_required_column_names_file_and_column(data_dir: Path) -> None:
    rows = [{k: v for k, v in row.items() if k != "text"} for row in BASE_ROWS]
    path = write_csv(data_dir, rows, name="partial.csv")
    with pytest.raises(CollectorError) as err:
        load_comments(path, data_dir)
    assert "partial.csv" in str(err.value)
    assert "text" in str(err.value)


def test_text_only_file_loads_with_blank_video_and_date(data_dir: Path) -> None:
    rows = [{"comment": "Great video"}, {"comment": "What mic?"}, {"comment": "Do one on Rust"}]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert len(df) == 3
    assert (df["video_id"] == "").all()
    assert (df["video_title"] == "").all()
    assert df["published_at"].isna().all()
    assert df.attrs["cleaning"]["no_video_id"] == 3
    assert df.attrs["cleaning"]["bad_dates"] == 3
    assert df["comment_id"].is_unique


def test_file_without_date_column_loads(data_dir: Path) -> None:
    rows = [{k: v for k, v in row.items() if k != "published_at"} for row in BASE_ROWS]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert len(df) == 3
    assert list(df["video_id"]) == ["v1", "v1", "v2"]
    assert df["published_at"].isna().all()
    assert df.attrs["cleaning"]["bad_dates"] == 3
    assert df.attrs["cleaning"]["no_video_id"] == 0


def test_file_without_video_column_loads(data_dir: Path) -> None:
    rows = [{k: v for k, v in row.items() if k not in ("video_id", "video_title")}
            for row in BASE_ROWS]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert len(df) == 3
    assert (df["video_id"] == "").all()
    assert df["published_at"].notna().all()
    assert df.attrs["cleaning"]["no_video_id"] == 3
    assert df.attrs["cleaning"]["bad_dates"] == 0


def test_blank_video_cells_are_counted(data_dir: Path) -> None:
    rows = BASE_ROWS + [make_row("c4", "", "no video here")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert df.attrs["cleaning"]["no_video_id"] == 1


def test_identical_texts_without_video_or_date_are_duplicates(data_dir: Path) -> None:
    rows = [{"comment": "nice"}, {"comment": "nice"}, {"comment": "great"}]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert list(df["text"]) == ["nice", "great"]
    assert df.attrs["cleaning"]["dropped_duplicates"] == 1


def test_two_columns_with_same_meaning_rejected(data_dir: Path) -> None:
    rows = [{**row, "comment": row["text"]} for row in BASE_ROWS]
    path = write_csv(data_dir, rows, name="double.csv")
    with pytest.raises(CollectorError) as err:
        load_comments(path, data_dir)
    message = str(err.value)
    assert "double.csv" in message and "'text'" in message and "'comment'" in message


def test_empty_csv_rejected(data_dir: Path) -> None:
    path = data_dir / "empty.csv"
    path.write_text("")
    with pytest.raises(CollectorError, match="empty.csv"):
        load_comments(path, data_dir)


def test_header_only_csv_rejected(data_dir: Path) -> None:
    path = data_dir / "header.csv"
    path.write_text("text,video_id,published_at\n")
    with pytest.raises(CollectorError, match="header.csv.*no comment rows"):
        load_comments(path, data_dir)


def test_unreadable_excel_rejected(data_dir: Path) -> None:
    path = data_dir / "broken.xlsx"
    path.write_bytes(b"this is not really an excel file")
    with pytest.raises(CollectorError, match="broken.xlsx"):
        load_comments(path, data_dir)


def test_bad_encoding_csv_rejected(data_dir: Path) -> None:
    path = data_dir / "latin.csv"
    path.write_bytes("text,video_id,published_at\nCaf\xe9 video,v1,2026-01-01\n".encode("latin-1"))
    with pytest.raises(CollectorError, match="latin.csv"):
        load_comments(path, data_dir)


def test_malformed_csv_rejected(data_dir: Path) -> None:
    path = data_dir / "quotes.csv"
    path.write_text('text,video_id,published_at\n"unclosed quote,v1,2026-01-01\n')
    with pytest.raises(CollectorError, match="quotes.csv"):
        load_comments(path, data_dir)


def test_input_file_not_modified(data_dir: Path) -> None:
    path = write_csv(data_dir, BASE_ROWS)
    before = path.read_bytes()
    load_comments(path, data_dir)
    assert path.read_bytes() == before


# --- cleaning ------------------------------------------------------------------

def test_empty_and_whitespace_text_removed(data_dir: Path) -> None:
    rows = BASE_ROWS + [make_row("c4", "v1", ""), make_row("c5", "v1", "   \n\t ")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert list(df["comment_id"]) == ["c1", "c2", "c3"]
    assert df.attrs["cleaning"]["dropped_empty"] == 2


def test_emoji_only_text_removed(data_dir: Path) -> None:
    rows = BASE_ROWS + [
        make_row("e1", "v1", "😂😂"),
        make_row("e2", "v1", "👍🏽"),
        make_row("e3", "v1", "❤️ ❤️"),
        make_row("e4", "v1", "!!!"),
        make_row("k1", "v1", "great 😂"),
        make_row("k2", "v1", "100"),
    ]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert "k1" in set(df["comment_id"]) and "k2" in set(df["comment_id"])
    assert not {"e1", "e2", "e3", "e4"} & set(df["comment_id"])
    assert df.attrs["cleaning"]["dropped_emoji_only"] == 4


def test_duplicates_removed(data_dir: Path) -> None:
    rows = BASE_ROWS + [
        BASE_ROWS[0],                                   # exact copy (same id)
        make_row("c9", "v1", "Great video, thanks!"),   # same video, text, date
        make_row("c10", "v2", "Great video, thanks!"),  # same text, other video: kept
    ]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert list(df["comment_id"]) == ["c1", "c2", "c3", "c10"]
    assert df.attrs["cleaning"]["dropped_duplicates"] == 2


def test_usernames_removed_and_columns_standard(data_dir: Path) -> None:
    rows = [{**row, "author": "Real Person", "username": "@realperson"} for row in BASE_ROWS]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert not df.astype(str).apply(lambda col: col.str.contains("realperson|Real Person")).any().any()


def test_mentions_masked(data_dir: Path) -> None:
    rows = [make_row("m1", "v1", "@john_doe99 totally agree with you")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert df.loc[0, "text"] == "@user totally agree with you"


def test_whitespace_collapsed(data_dir: Path) -> None:
    rows = [make_row("w1", "v1", "  Nice   video\n\nthanks  ")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert df.loc[0, "text"] == "Nice video thanks"


def test_very_long_text_truncated(data_dir: Path) -> None:
    rows = [make_row("l1", "v1", "word " * 4000)]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert len(df.loc[0, "text"]) == MAX_TEXT_CHARS
    assert df.attrs["cleaning"]["truncated"] == 1


def test_bad_likes_become_zero(data_dir: Path) -> None:
    rows = [
        make_row("a", "v1", "one", likes="abc"),
        make_row("b", "v1", "two", likes=""),
        make_row("c", "v1", "three", likes="-5"),
        make_row("d", "v1", "four", likes="12"),
    ]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert list(df["like_count"]) == [0, 0, 0, 12]


def test_bad_dates_become_nat_and_are_counted(data_dir: Path) -> None:
    rows = BASE_ROWS + [make_row("d1", "v1", "bad date", date="not a date"),
                        make_row("d2", "v1", "no date", date="")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert df["published_at"].isna().sum() == 2
    assert df.attrs["cleaning"]["bad_dates"] == 2


def test_column_aliases_mapped(data_dir: Path) -> None:
    rows = [{"Comment": "Love it", "Video ID": "v1", "Date": "2026-03-01", "Likes": "4",
             "Author": "Someone"}]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert list(df.columns) == OUTPUT_COLUMNS
    assert df.loc[0, "text"] == "Love it"
    assert df.loc[0, "like_count"] == 4
    assert df.loc[0, "video_title"] == "v1"


def test_generated_ids_are_stable_and_unique(data_dir: Path) -> None:
    rows = [{k: v for k, v in row.items() if k != "comment_id"} for row in BASE_ROWS]
    path = write_csv(data_dir, rows)
    first = load_comments(path, data_dir)
    second = load_comments(path, data_dir)
    assert list(first["comment_id"]) == list(second["comment_id"])
    assert first["comment_id"].is_unique
    assert all(cid.startswith("h_") for cid in first["comment_id"])


def test_cleaning_counts(data_dir: Path) -> None:
    rows = BASE_ROWS + [BASE_ROWS[0], make_row("x", "v1", ""), make_row("y", "v1", "🔥")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    assert df.attrs["cleaning"] == {
        "rows_read": 6,
        "truncated": 0,
        "dropped_empty": 1,
        "dropped_emoji_only": 1,
        "dropped_duplicates": 1,
        "bad_dates": 0,
        "no_video_id": 0,
        "kept": 3,
    }


# --- flags -----------------------------------------------------------------------

def test_spam_flagged_not_deleted(data_dir: Path) -> None:
    rows = BASE_ROWS + [make_row("s1", "v1", "Free subs at https://free-subs.example.com")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    flags = dict(zip(df["comment_id"], df["is_spam_flag"]))
    assert flags == {"c1": False, "c2": False, "c3": False, "s1": True}


@pytest.mark.parametrize("text", [
    "visit www.example.org now",
    "check bit.ly/abc123",
    "WIN!!!!!!!!!",
    "ffffffffffff",
    "http://example.net",
])
def test_spam_patterns(text: str) -> None:
    assert is_spam(text)


@pytest.mark.parametrize("text", [
    "Great video, thanks!",
    "This is sooo good",
    "Node.js tutorial please",
    "Loved the video.In the next one show more",
    "😂😂😂😂😂😂😂😂😂😂 so funny",
])
def test_not_spam(text: str) -> None:
    assert not is_spam(text)


def test_hinglish_flagged(data_dir: Path) -> None:
    rows = BASE_ROWS + [make_row("h1", "v1", "bhai next video kab aayega")]
    df = load_comments(write_csv(data_dir, rows), data_dir)
    flags = dict(zip(df["comment_id"], df["is_mixed_language"]))
    assert flags == {"c1": False, "c2": False, "c3": False, "h1": True}


@pytest.mark.parametrize("text", [
    "bhai next video kab aayega",
    "Bahut accha explained, thank you",
    "यह वीडियो बहुत अच्छा है",
    "video was अच्छा",
])
def test_mixed_language_patterns(text: str) -> None:
    assert is_mixed_language(text)


@pytest.mark.parametrize("text", [
    "The main point was clear",
    "Hi there, thanks for this",
    "I made banana bread after watching",
])
def test_english_not_mixed_language(text: str) -> None:
    assert not is_mixed_language(text)


def test_flag_columns_are_boolean(data_dir: Path) -> None:
    df = load_comments(write_csv(data_dir, BASE_ROWS), data_dir)
    assert df["is_spam_flag"].dtype == bool
    assert df["is_mixed_language"].dtype == bool
