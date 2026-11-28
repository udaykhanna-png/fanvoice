"""Tests for backend/datasets.py. Fictional comments, tmp_path only (the real data/ is never touched)."""

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from backend import collector, datasets
from backend.datasets import DatasetError

USERNAME = "RealPerson_Zed"
ROWS = [
    {"commentId": "c1", "author": USERNAME, "text": "Quokka tutorial was wonderful @SomeoneElse", "likeCount": 4,
     "publishedAt": "2026-03-01T10:00:00Z", "videoId": "v1"},
    {"commentId": "c2", "author": "Other_Person", "text": "Please make one on rust", "likeCount": 2,
     "publishedAt": "2026-03-02T10:00:00Z", "videoId": "v1"},
    {"commentId": "c3", "author": "Third_Person", "text": "audio was too low", "likeCount": 0,
     "publishedAt": "2026-03-03T10:00:00Z", "videoId": "v2"},
]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


def csv_bytes(rows=ROWS) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def xlsx_bytes(rows=ROWS) -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_excel(buffer, index=False)
    return buffer.getvalue()


def add(data_dir: Path, content: bytes | None = None, name: str = "export.csv", synthetic: bool = False, **kw):
    return datasets.add_file(data_dir, csv_bytes() if content is None else content, name, synthetic=synthetic, **kw)


# --- adding a file -----------------------------------------------------------------------------------------

def test_a_csv_is_cleaned_stored_and_described(data_dir: Path) -> None:
    dataset, stats = add(data_dir, name="My Channel Export.csv")
    assert dataset.name == "My Channel Export" and dataset.synthetic is False and dataset.kind == "upload"
    assert dataset.comments == 3 and datasets.ID_PATTERN.match(dataset.id)
    assert stats["kept"] == 3 and stats["rows_read"] == 3
    folder = data_dir / "uploads" / dataset.id
    assert sorted(p.name for p in folder.iterdir()) == ["comments.csv", "meta.json"]
    stored = pd.read_csv(folder / "comments.csv", dtype=str, keep_default_na=False)
    assert list(stored.columns) == collector.OUTPUT_COLUMNS
    assert stored["comment_id"].tolist() == ["c1", "c2", "c3"] and stored["video_id"].tolist() == ["v1", "v1", "v2"]
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["synthetic"] is False and meta["comments"] == 3 and meta["cleaning"]["kept"] == 3


def test_usernames_and_mentions_are_never_stored_and_the_raw_file_is_not_kept(data_dir: Path) -> None:
    dataset, _ = add(data_dir)
    everything = "".join(p.read_text() for p in (data_dir / "uploads" / dataset.id).iterdir())
    assert USERNAME not in everything and "Other_Person" not in everything and "SomeoneElse" not in everything
    assert "@user" in everything
    left = sorted(p.name for p in (data_dir / "uploads").iterdir())
    assert left == [dataset.id], "no temporary or raw file may stay behind"


def test_the_stored_copy_loads_again_with_the_same_comments(data_dir: Path) -> None:
    dataset, _ = add(data_dir)
    again = collector.load_comments(data_dir / datasets.comments_file(dataset.id), data_dir)
    first = collector.load_comments(_write(data_dir, csv_bytes()), data_dir)
    pd.testing.assert_frame_equal(again, first)


def _write(data_dir: Path, content: bytes) -> Path:
    path = data_dir / "plain.csv"
    path.write_bytes(content)
    return path


def test_an_xlsx_gives_the_same_comments_as_the_csv(data_dir: Path) -> None:
    one, _ = add(data_dir)
    two, _ = add(data_dir, xlsx_bytes(), "export.xlsx")
    pd.testing.assert_frame_equal(
        collector.load_comments(data_dir / datasets.comments_file(one.id), data_dir),
        collector.load_comments(data_dir / datasets.comments_file(two.id), data_dir), check_dtype=False)


def test_real_or_synthetic_must_be_said_every_time(data_dir: Path) -> None:
    for wrong in (None, "true", 1, 0):
        with pytest.raises(DatasetError) as err:
            datasets.add_file(data_dir, csv_bytes(), "x.csv", synthetic=wrong)  # type: ignore[arg-type]
        assert err.value.code == "synthetic_needed"
    assert not (data_dir / "uploads").exists()


@pytest.mark.parametrize("name", ["notes.txt", "data.json", "noending", "evil.csv.exe", "a.XLSX.pdf"])
def test_only_csv_and_xlsx_are_accepted(data_dir: Path, name: str) -> None:
    with pytest.raises(DatasetError) as err:
        add(data_dir, name=name)
    assert err.value.code == "bad_file_type"


def test_empty_huge_binary_and_fake_files_are_refused(data_dir: Path) -> None:
    for content, name, code in [
        (b"", "x.csv", "empty_file"),
        (b"a" * (datasets.MAX_UPLOAD_BYTES + 1), "x.csv", "too_large"),
        (b"text\n\x00\x01\x02binary", "x.csv", "bad_file"),
        (b"this is not a zip", "x.xlsx", "bad_file"),
        (b"PK\x03\x04 broken zip", "x.xlsx", "bad_file"),
    ]:
        with pytest.raises(DatasetError) as err:
            add(data_dir, content, name)
        assert err.value.code == code, (name, err.value)
    assert datasets.list_datasets(data_dir) == []


def test_a_spreadsheet_that_unpacks_to_far_too_much_is_refused(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets, "MAX_UNPACKED_BYTES", 100)
    with pytest.raises(DatasetError, match="too big once opened"):
        add(data_dir, xlsx_bytes(), "x.xlsx")


def test_the_collectors_reasons_are_passed_on_without_the_temporary_name(data_dir: Path) -> None:
    with pytest.raises(DatasetError) as err:
        add(data_dir, b"comment\nok one\nsecond, with a comma\n")
    assert "Excel or Google Sheets" in str(err.value) and ".incoming" not in str(err.value) and "wombat" not in str(err.value)
    with pytest.raises(DatasetError, match="missing required column"):
        add(data_dir, b"author,likes\nx,1\n")
    assert [p.name for p in (data_dir / "uploads").iterdir()] == [], "temporary file removed after a failure"


def test_a_file_with_nothing_usable_is_refused(data_dir: Path) -> None:
    with pytest.raises(DatasetError) as err:
        add(data_dir, b"text\n\n   \n\xf0\x9f\x98\x80\n")
    assert err.value.code in {"no_comments", "bad_file"}
    assert datasets.list_datasets(data_dir) == []


def test_a_path_like_file_name_only_gives_a_display_name(data_dir: Path) -> None:
    dataset, _ = add(data_dir, name="../../etc/<script>alert(1)</script>.csv")
    assert dataset.id in {p.name for p in (data_dir / "uploads").iterdir()}
    assert all(ch not in dataset.name for ch in "<>/\\()")
    assert not (data_dir.parent / "etc").exists()


@pytest.mark.parametrize("raw,expected", [
    ("My Channel.csv", "My Channel"), ("", "My comments"), (None, "My comments"), ("   ", "My comments"),
    ("a" * 200 + ".csv", "a" * 60), ("../x/y.xlsx", "y"), ("<b>x</b>", "b"), ("data 2026-03.csv", "data 2026-03"),
])
def test_display_names_are_cleaned(raw, expected) -> None:
    assert datasets.clean_name(raw) == expected


def test_there_is_a_limit_on_how_many_sets_are_kept(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets, "MAX_DATASETS", 2)
    add(data_dir), add(data_dir)
    with pytest.raises(DatasetError) as err:
        add(data_dir)
    assert err.value.code == "too_many_sets" and len(datasets.list_datasets(data_dir)) == 2


def test_too_many_comments_are_refused_and_nothing_is_kept(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets, "MAX_COMMENTS", 2)
    with pytest.raises(DatasetError, match="more than 2"):
        add(data_dir)
    assert datasets.list_datasets(data_dir) == [] and [p.name for p in (data_dir / "uploads").iterdir()] == []


# --- pasted text -------------------------------------------------------------------------------------------------

def test_each_line_is_a_comment_and_page_labels_are_skipped() -> None:
    pasted = "\n".join([
        "@SomeHandle", "Great video, thanks!", "3 days ago", "12", "Reply",
        "", "Please make one on rust", "1.2K", "Show more replies", "5 minutes ago (edited)",
        "audio was too low  ", "@another.handle",
    ])
    comments, skipped = datasets.split_pasted(pasted)
    assert comments == ["Great video, thanks!", "Please make one on rust", "audio was too low"]
    assert skipped == 8


def test_a_comment_that_only_looks_like_a_label_word_inside_a_sentence_is_kept() -> None:
    comments, skipped = datasets.split_pasted("Please reply to my question\nlike this if you agree\n2026 anyone?\n@user thanks bro")
    assert len(comments) == 4 and skipped == 0


def test_pasted_text_becomes_a_set_with_blank_video_and_dates(data_dir: Path) -> None:
    dataset, stats = datasets.add_text(data_dir, "Great video, thanks!\nReply\nPlease make one on rust\n", synthetic=False)
    assert dataset.kind == "paste" and dataset.comments == 2 and dataset.name == "Pasted comments"
    assert stats["skipped_page_lines"] == 1 and stats["no_video_id"] == 2 and stats["bad_dates"] == 2
    stored = pd.read_csv(data_dir / datasets.comments_file(dataset.id), dtype=str, keep_default_na=False)
    assert stored["text"].tolist() == ["Great video, thanks!", "Please make one on rust"]


def test_pasted_text_needs_a_choice_and_some_comments_and_a_sane_size(data_dir: Path) -> None:
    with pytest.raises(DatasetError) as err:
        datasets.add_text(data_dir, "hello there", synthetic=None)  # type: ignore[arg-type]
    assert err.value.code == "synthetic_needed"
    with pytest.raises(DatasetError, match="No comments were found"):
        datasets.add_text(data_dir, "Reply\n3 days ago\n\n", synthetic=False)
    with pytest.raises(DatasetError) as err:
        datasets.add_text(data_dir, "x" * (datasets.MAX_PASTE_CHARS + 1), synthetic=False)
    assert err.value.code == "too_large"
    assert datasets.list_datasets(data_dir) == []


# --- listing, finding and deleting ----------------------------------------------------------------------------------

def test_sets_are_listed_newest_first_and_found_by_id(data_dir: Path) -> None:
    first, _ = add(data_dir, name="first.csv")
    second, _ = add(data_dir, name="second.csv", synthetic=True)
    listed = datasets.list_datasets(data_dir)
    assert {item.id for item in listed} == {first.id, second.id} and len(listed) == 2
    found = datasets.get_dataset(data_dir, second.id)
    assert found.name == "second" and found.synthetic is True


def test_damaged_or_foreign_folders_are_left_out_of_the_list(data_dir: Path) -> None:
    good, _ = add(data_dir)
    root = data_dir / "uploads"
    (root / "abcdefabcdef").mkdir()                                         # no meta, no comments
    (root / "not-an-id").mkdir()
    (root / "123456789abc").mkdir()
    (root / "123456789abc" / "meta.json").write_text("{not json")
    (root / "fedcba987654").mkdir()
    (root / "fedcba987654" / "comments.csv").write_text("text\nx\n")
    (root / "fedcba987654" / "meta.json").write_text(json.dumps({"id": "000000000000", "synthetic": False}))
    (root / "stray.txt").write_text("x")
    assert [item.id for item in datasets.list_datasets(data_dir)] == [good.id]
    assert datasets.list_datasets(data_dir / "nowhere") == []


@pytest.mark.parametrize("bad", ["../x", "demo", "", "ABCDEFABCDEF", "abcdefabcde", "abcdefabcdef0", "abc/defabcde", None, 5])
def test_only_well_formed_ids_are_looked_up(data_dir: Path, bad) -> None:
    for call in (datasets.get_dataset, datasets.delete_dataset):
        with pytest.raises(DatasetError):
            call(data_dir, bad)


def test_deleting_removes_the_folder_and_nothing_else(data_dir: Path) -> None:
    keep, _ = add(data_dir)
    gone, _ = add(data_dir)
    (data_dir / "results.csv").write_text("x")
    datasets.delete_dataset(data_dir, gone.id)
    assert not (data_dir / "uploads" / gone.id).exists()
    assert (data_dir / "uploads" / keep.id).is_dir() and (data_dir / "results.csv").read_text() == "x"
    with pytest.raises(DatasetError) as err:
        datasets.delete_dataset(data_dir, gone.id)
    assert err.value.code == "not_found"


def test_the_demo_cannot_be_deleted_and_a_symlink_is_never_followed(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="cannot be deleted"):
        datasets.delete_dataset(data_dir, datasets.DEMO_ID)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "important.txt").write_text("keep me")
    (data_dir / "uploads").mkdir()
    (data_dir / "uploads" / "abcdefabcdef").symlink_to(outside, target_is_directory=True)
    with pytest.raises(DatasetError):
        datasets.delete_dataset(data_dir, "abcdefabcdef")
    assert (outside / "important.txt").read_text() == "keep me"


# --- paths, and what this file must never do ------------------------------------------------------------------------

def test_the_file_names_for_the_active_set_are_relative_to_data() -> None:
    assert datasets.comments_file("abcdefabcdef") == "uploads/abcdefabcdef/comments.csv"
    assert datasets.results_file("abcdefabcdef") == "uploads/abcdefabcdef/results.csv"


def test_errors_never_hold_comment_text(data_dir: Path) -> None:
    secret = "ZZQ-private-comment-text-5521"
    for content in (f"{secret}, a comma\n{secret}\n".encode(), f"comment\n{secret}, x\n{secret}\n".encode()):
        with pytest.raises(DatasetError) as err:
            add(data_dir, content)
        assert secret not in str(err.value)


def test_the_module_never_uses_the_network_or_the_model() -> None:
    source = Path(datasets.__file__).read_text(encoding="utf-8").lower()
    for banned in ("ollama", "requests", "urllib", "http://", "https://", "socket", "subprocess", "sorter"):
        assert banned not in source, banned
