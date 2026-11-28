"""Tests for backend/labelsheet.py. Fictional comments, tmp_path only."""

from pathlib import Path

import pandas as pd
import pytest
from openpyxl import load_workbook

from backend import labelsheet
from backend.groups import GROUPS
from backend.labelsheet import LabelSheetError, make_sheets, pick_sample

SECRET_HINT = "INTENDED-GROUP-HINT"


def comments(n: int = 40) -> pd.DataFrame:
    return pd.DataFrame({
        "comment_id": [f"c{i}" for i in range(n)],
        "video_id": ["v1"] * n,
        "video_title": ["Title"] * n,
        "published_at": pd.Timestamp("2026-01-01"),
        "text": [f"comment number {i}" for i in range(n)],
        "like_count": [i % 5 for i in range(n)],
        "is_spam_flag": [i % 7 == 0 for i in range(n)],
        "is_mixed_language": [i % 3 == 0 for i in range(n)],
        "intended_group": [SECRET_HINT] * n,
    })


def read_rows(path: Path) -> list[tuple]:
    sheet = load_workbook(path)["Label"]
    return list(sheet.iter_rows(min_row=2, values_only=True))


def test_two_sheets_with_the_same_comments_in_a_different_order(tmp_path: Path) -> None:
    paths = make_sheets(comments(), tmp_path / "out", synthetic=True, count=20)
    assert [p.name for p in paths] == ["labeller_A.xlsx", "labeller_B.xlsx"]
    a, b = read_rows(paths[0]), read_rows(paths[1])
    assert len(a) == len(b) == 20
    assert {row[0] for row in a} == {row[0] for row in b}
    assert [row[0] for row in a] != [row[0] for row in b]
    for rows in (a, b):
        for comment_id, text, label, notes in rows:
            assert text == f"comment number {comment_id[1:]}" and label is None and notes is None


def test_a_sheet_has_only_id_text_label_and_notes_and_no_hint_at_all(tmp_path: Path) -> None:
    path = make_sheets(comments(), tmp_path, synthetic=True, count=10)[0]
    book = load_workbook(path)
    header = [cell.value for cell in book["Label"][1]]
    assert header == ["comment_id", "text", "label", "notes"]
    everything = " ".join(str(c.value) for sheet in book for row in sheet.iter_rows() for c in row if c.value).lower()
    for hint in (SECRET_HINT.lower(), "intended", "spam_flag", "is_mixed", "like_count", "video_id", "published"):
        assert hint not in everything, hint


def test_the_label_column_has_a_dropdown_of_exactly_the_seven_groups(tmp_path: Path) -> None:
    path = make_sheets(comments(), tmp_path, synthetic=True, count=10)[0]
    validation = load_workbook(path)["Label"].data_validations.dataValidation
    assert len(validation) == 1
    rule = validation[0]
    assert rule.type == "list" and rule.showErrorMessage and rule.errorStyle == "stop"
    assert rule.formula1.strip('"').split(",") == GROUPS
    assert str(rule.sqref) == "C2:C11"


def test_the_same_seed_gives_the_same_sample_and_it_is_not_just_the_first_rows() -> None:
    first = pick_sample(comments(), 10)
    assert first.equals(pick_sample(comments(), 10))
    assert first["comment_id"].tolist() != [f"c{i}" for i in range(10)]
    assert list(first.columns) == ["comment_id", "text"]


def test_it_never_overwrites_a_sheet_that_exists(tmp_path: Path) -> None:
    paths = make_sheets(comments(), tmp_path, synthetic=True, count=10)
    before = paths[0].read_bytes()
    with pytest.raises(LabelSheetError, match="already exists"):
        make_sheets(comments(), tmp_path, synthetic=True, count=10)
    assert paths[0].read_bytes() == before


def test_too_few_comments_is_refused_before_writing_anything(tmp_path: Path) -> None:
    with pytest.raises(LabelSheetError, match="only 40"):
        make_sheets(comments(40), tmp_path / "out", synthetic=True, count=300)
    assert not (tmp_path / "out").exists()


def test_the_synthetic_note_is_in_the_sheet_only_for_synthetic_comments(tmp_path: Path) -> None:
    def guide_text(folder: str, synthetic: bool) -> str:
        path = make_sheets(comments(), tmp_path / folder, synthetic=synthetic, count=10)[0]
        return " ".join(row[0] for row in load_workbook(path)["How to label"].iter_rows(values_only=True))

    assert "SYNTHETIC" in guide_text("s", True) and "SYNTHETIC" not in guide_text("r", False)
    assert "labels/guide.md" in guide_text("g", True)


def test_the_command_line_needs_a_real_or_synthetic_choice_and_prints_no_comment_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"comment": [f"secretword number {i}" for i in range(30)]}).to_csv(data / "c.csv", index=False)
    monkeypatch.setattr(labelsheet.collector, "DATA_DIR", data)
    with pytest.raises(SystemExit):
        labelsheet.main(["--comments", "c.csv"])
    assert labelsheet.main(["--comments", "c.csv", "--synthetic", "--count", "10"]) == 0
    out = capsys.readouterr().out
    assert "labeller_A.xlsx" in out and "secretword" not in out
    assert (data / "labelling" / "labeller_B.xlsx").is_file()
    assert labelsheet.main(["--comments", "c.csv", "--synthetic", "--count", "10"]) == 1


def test_the_module_never_reads_the_labels_or_the_answer_key() -> None:
    source = Path(labelsheet.__file__).read_text(encoding="utf-8").lower()
    for banned in ("intended.csv", "results.csv\"", "score", "ollama", "labels.csv\""):
        assert banned not in source.replace("data/results.csv", "").replace("data/labels.csv", ""), banned


# --- sheets for a comment set added through the page ----------------------------------------------------------------

def a_set(data: Path, synthetic: bool, n: int = 30) -> str:
    from backend import datasets
    rows = "comment\n" + "\n".join(f"secretword number {i}" for i in range(n)) + "\n"
    dataset, _ = datasets.add_file(data, rows.encode(), "mine.csv", synthetic=synthetic)
    return dataset.id


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    monkeypatch.setattr(labelsheet.collector, "DATA_DIR", folder)
    return folder


def test_sheets_for_a_set_go_into_the_sets_own_folder_and_take_real_or_synthetic_from_the_set(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real, made_up = a_set(data_dir, False), a_set(data_dir, True)
    assert labelsheet.main(["--set", real, "--count", "10"]) == 0
    assert labelsheet.main(["--set", made_up, "--count", "10"]) == 0
    out = capsys.readouterr().out
    assert "secretword" not in out and f"uploads/{real}/labelling/labeller_A.xlsx" in out
    assert not (data_dir / "labelling").exists(), "the demo's folder is not used"

    def guide(set_id: str) -> str:
        book = load_workbook(data_dir / "uploads" / set_id / "labelling" / "labeller_A.xlsx")
        return " ".join(row[0] for row in book["How to label"].iter_rows(values_only=True))

    assert "SYNTHETIC" not in guide(real) and "SYNTHETIC" in guide(made_up)


def test_the_sets_sheets_hold_only_that_sets_comments(data_dir: Path) -> None:
    set_id = a_set(data_dir, False)
    labelsheet.main(["--set", set_id, "--count", "12"])
    sheet = load_workbook(data_dir / "uploads" / set_id / "labelling" / "labeller_B.xlsx")["Label"]
    texts = [row[1] for row in sheet.iter_rows(min_row=2, values_only=True)]
    assert len(texts) == 12 and all(t.startswith("secretword number") for t in texts)


def test_set_never_overwrites_and_refuses_a_bad_id_or_too_big_a_count(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_id = a_set(data_dir, False)
    assert labelsheet.main(["--set", set_id, "--count", "10"]) == 0
    capsys.readouterr()
    assert labelsheet.main(["--set", set_id, "--count", "10"]) == 1
    assert "already exists" in capsys.readouterr().out
    assert labelsheet.main(["--set", "abcdefabcdef", "--count", "5"]) == 1
    assert "no such comment set" in capsys.readouterr().out
    assert labelsheet.main(["--set", "../x", "--count", "5"]) == 1
    assert labelsheet.main(["--set", a_set(data_dir, False), "--count", "300"]) == 1
    assert "fewer than the 300" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["--set", "abcdefabcdef", "--comments", "x.csv"], ["--set", "abcdefabcdef", "--real"],
    ["--set", "abcdefabcdef", "--synthetic"], ["--comments", "x.csv"], [],
])
def test_set_cannot_be_mixed_with_the_other_options_and_something_must_be_given(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        labelsheet.main(argv)
