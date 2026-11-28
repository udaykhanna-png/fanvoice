"""Tests for backend/labelmerge.py. Tiny fake sheets in tmp_path; the real data/ is never touched.

Hand-worked example (ids c1..c8). Both labelled c1..c6; only A labelled c7; only B labelled c8:

    id  A                 B                 result
    c1  praise            praise            agreed
    c2  question          question          agreed
    c3  spam              spam              agreed
    c4  praise            complaint         disagreement
    c5  content request   suggestion        disagreement
    c6  other             other             agreed
    c7  praise            (blank)           left out (only A)
    c8  (blank)           praise            left out (only B)

6 used, 4 agree: agreement 4/6.
"""

import stat
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook
from sklearn.metrics import cohen_kappa_score

from backend import collector, datasets, labelmerge
from backend.groups import GROUPS
from backend.labelmerge import LabelMergeError, finish, merge, read_sheet, write_merge

TEXTS = {f"c{i}": f"fictional comment number {i} wombat" for i in range(1, 9)}
A_LABELS = ["praise", "question", "spam", "praise", "content request", "other", "praise", ""]
B_LABELS = ["praise", "question", "spam", "complaint", "suggestion", "other", "", "praise"]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    (folder / "labelling").mkdir(parents=True)
    return folder


def sheet(folder: Path, name: str, labels: list[str], *, order: list[int] | None = None, notes: dict[str, str] | None = None,
          tab: str = "Label", header: list[str] | None = None, texts: dict[str, str] | None = None) -> Path:
    path = folder / "labelling" / name
    book = Workbook()
    ws = book.active
    ws.title = tab
    ws.append(header or ["comment_id", "text", "label", "notes"])
    ids = list(TEXTS)
    for position in order or range(len(ids)):
        cid = ids[position]
        ws.append([cid, (texts or TEXTS)[cid], labels[position] or None, (notes or {}).get(cid)])
    book.save(path)
    return path


def pair(folder: Path, **kwargs) -> tuple[Path, Path]:
    return sheet(folder, "A.xlsx", A_LABELS), sheet(folder, "B.xlsx", B_LABELS, order=[7, 6, 5, 4, 3, 2, 1, 0], **kwargs)


# --- merge: the comments both people labelled -------------------------------------------------------

def test_merge_keeps_only_comments_both_labelled_and_finds_the_disagreements(data_dir: Path) -> None:
    result = merge(*pair(data_dir), data_dir)
    draft = result.draft.set_index("comment_id")
    assert list(draft.index) == ["c1", "c2", "c3", "c4", "c5", "c6"]            # A's order, c7 and c8 left out
    assert draft["label"].to_dict() == {"c1": "praise", "c2": "question", "c3": "spam", "c4": "", "c5": "", "c6": "other"}
    assert draft.loc["c4", ["label_a", "label_b"]].tolist() == ["praise", "complaint"]
    assert (result.labelled_a, result.labelled_b, result.only_a, result.only_b) == (7, 7, 1, 1)
    assert result.agreement["n"] == 6 and result.agreement["disagreements"] == 2
    assert result.agreement["agreement"] == pytest.approx(4 / 6)


def test_the_kappa_is_the_standard_one(data_dir: Path) -> None:
    result = merge(*pair(data_dir), data_dir)
    both = result.draft
    assert result.agreement["kappa"] == pytest.approx(cohen_kappa_score(both["label_a"], both["label_b"]))


def test_case_and_extra_spaces_in_a_label_do_not_matter(data_dir: Path) -> None:
    a = sheet(data_dir, "A.xlsx", ["Praise ", "QUESTION", "spam", "praise", "Content  Request", "other", "", ""])
    b = sheet(data_dir, "B.xlsx", B_LABELS)
    draft = merge(a, b, data_dir).draft.set_index("comment_id")
    assert draft.loc["c1", "label_a"] == "praise" and draft.loc["c5", "label_a"] == "content request"
    assert draft.loc["c2", "label"] == "question"


def test_notes_from_both_people_are_joined_and_labelled(data_dir: Path) -> None:
    a = sheet(data_dir, "A.xlsx", A_LABELS, notes={"c4": "ambiguous", "c1": "  "})
    b = sheet(data_dir, "B.xlsx", B_LABELS, notes={"c4": "rule 3 vs 5"})
    draft = merge(a, b, data_dir).draft.set_index("comment_id")
    assert draft.loc["c4", "notes"] == "A: ambiguous | B: rule 3 vs 5"
    assert draft.loc["c1", "notes"] == "" and draft.loc["c2", "notes"] == ""


def test_two_identical_sheets_agree_completely(data_dir: Path) -> None:
    a, b = sheet(data_dir, "A.xlsx", A_LABELS[:6] + ["", ""]), sheet(data_dir, "B.xlsx", A_LABELS[:6] + ["", ""])
    result = merge(a, b, data_dir)
    assert result.agreement["kappa"] is not None and result.agreement["disagreements"] == 0
    assert (result.draft["label"] != "").all()


# --- merge: problems stop it, by id, and never print the comment ---------------------------------------

def test_a_misspelt_label_stops_the_merge_and_names_the_comment(data_dir: Path) -> None:
    bad = A_LABELS.copy()
    bad[2] = "spamm"
    with pytest.raises(LabelMergeError) as err:
        merge(sheet(data_dir, "A.xlsx", bad), sheet(data_dir, "B.xlsx", B_LABELS), data_dir)
    assert "c3" in str(err.value) and "sheet A" in str(err.value) and "nothing was written" in str(err.value)
    assert "wombat" not in str(err.value) and "spamm" not in str(err.value)
    assert not (data_dir / "labelling" / "merged_draft.csv").exists()


def test_a_comment_whose_text_differs_between_the_sheets_is_refused(data_dir: Path) -> None:
    other = {**TEXTS, "c2": "a different comment altogether"}
    with pytest.raises(LabelMergeError, match="text differs.*c2"):
        merge(sheet(data_dir, "A.xlsx", A_LABELS), sheet(data_dir, "B.xlsx", B_LABELS, texts=other), data_dir)


def test_an_id_used_twice_or_missing_is_refused(data_dir: Path) -> None:
    path = sheet(data_dir, "A.xlsx", A_LABELS)
    book = load_workbook(path)
    book["Label"]["A3"] = "c1"                  # c2's id becomes c1: now used twice
    book["Label"]["A4"] = None                  # c3 has no id
    book.save(path)
    with pytest.raises(LabelMergeError) as err:
        merge(path, sheet(data_dir, "B.xlsx", B_LABELS), data_dir)
    assert "used twice" in str(err.value) and "c1" in str(err.value) and "without a comment_id" in str(err.value)


def test_no_overlap_is_refused(data_dir: Path) -> None:
    a = sheet(data_dir, "A.xlsx", ["praise"] * 4 + [""] * 4)
    b = sheet(data_dir, "B.xlsx", [""] * 4 + ["praise"] * 4)
    with pytest.raises(LabelMergeError, match="nothing to merge"):
        merge(a, b, data_dir)


def test_sheet_problems_are_named_plainly(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(LabelMergeError, match="no tab named 'Label'"):
        read_sheet(sheet(data_dir, "t.xlsx", A_LABELS, tab="Sheet1"), data_dir)
    with pytest.raises(LabelMergeError, match="missing the 'label' column"):
        read_sheet(sheet(data_dir, "h.xlsx", A_LABELS, header=["comment_id", "text", "grp", "notes"]), data_dir)
    with pytest.raises(LabelMergeError, match="use the .xlsx"):
        read_sheet(data_dir / "labelling" / "a.csv", data_dir)
    with pytest.raises(LabelMergeError, match="file not found"):
        read_sheet(data_dir / "labelling" / "none.xlsx", data_dir)
    (data_dir / "labelling" / "junk.xlsx").write_bytes(b"not a spreadsheet")
    with pytest.raises(LabelMergeError, match="could not be read"):
        read_sheet(data_dir / "labelling" / "junk.xlsx", data_dir)
    (tmp_path / "labelling").mkdir()
    outside = sheet(tmp_path, "out.xlsx", A_LABELS)
    with pytest.raises(LabelMergeError, match="inside the data folder"):
        read_sheet(outside, data_dir)


def test_a_sheet_with_the_generators_intended_groups_is_refused(data_dir: Path) -> None:
    path = sheet(data_dir, "A.xlsx", A_LABELS, header=["comment_id", "text", "label", "intended_group"])
    with pytest.raises(LabelMergeError, match="intended groups"):
        read_sheet(path, data_dir)


def test_blank_rows_at_the_bottom_are_ignored(data_dir: Path) -> None:
    path = sheet(data_dir, "A.xlsx", A_LABELS)
    book = load_workbook(path)
    book["Label"].append([None, None, None, None])
    book.save(path)
    assert len(read_sheet(path, data_dir)) == 8


# --- the two files it writes ----------------------------------------------------------------------------

def test_the_draft_and_the_disagreements_sheet_are_written(data_dir: Path) -> None:
    paths = write_merge(merge(*pair(data_dir), data_dir), data_dir)
    assert [p.name for p in paths] == ["merged_draft.csv", "disagreements.xlsx"]
    draft = pd.read_csv(paths[0], dtype=str, keep_default_na=False)
    assert list(draft.columns) == ["comment_id", "label_a", "label_b", "label", "notes"]
    assert "wombat" not in paths[0].read_text()                                      # no comment text in the draft
    book = load_workbook(paths[1])
    rows = list(book["Label"].iter_rows(min_row=2, values_only=True))
    assert [r[0] for r in rows] == ["c4", "c5"]
    assert rows[0][1] == TEXTS["c4"] and rows[0][2:5] == ("praise", "complaint", None)   # they need the text to decide
    rule = book["Label"].data_validations.dataValidation[0]
    assert rule.formula1.strip('"').split(",") == GROUPS and str(rule.sqref) == "E2:E3"


def test_writing_never_overwrites_what_is_there(data_dir: Path) -> None:
    result = merge(*pair(data_dir), data_dir)
    paths = write_merge(result, data_dir)
    before = [p.read_bytes() for p in paths]
    with pytest.raises(LabelMergeError, match="not overwritten"):
        write_merge(result, data_dir)
    assert [p.read_bytes() for p in paths] == before


# --- finish: data/labels.csv ----------------------------------------------------------------------------------

def fill(data_dir: Path, answers: dict[str, str | None]) -> None:
    path = data_dir / "labelling" / "disagreements.xlsx"
    book = load_workbook(path)
    for row in book["Label"].iter_rows(min_row=2):
        if row[0].value in answers:
            row[4].value = answers[row[0].value]
    book.save(path)


def prepared(data_dir: Path) -> None:
    write_merge(merge(*pair(data_dir), data_dir), data_dir)


def test_finish_writes_the_frozen_labels_file(data_dir: Path) -> None:
    prepared(data_dir)
    fill(data_dir, {"c4": "Complaint", "c5": "suggestion"})
    final = finish(data_dir)
    out = data_dir / "labels.csv"
    saved = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(saved.columns) == ["comment_id", "label_a", "label_b", "label", "notes"]
    assert saved["label"].tolist() == ["praise", "question", "spam", "complaint", "suggestion", "other"]
    assert saved.equals(final)
    assert not out.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH), "frozen: read-only"


def test_finish_with_a_disagreement_still_open_writes_nothing(data_dir: Path) -> None:
    prepared(data_dir)
    fill(data_dir, {"c4": "complaint"})
    with pytest.raises(LabelMergeError, match="still has no agreed label: c5"):
        finish(data_dir)
    assert not (data_dir / "labels.csv").exists()


@pytest.mark.parametrize("answer", ["complaintt", "other group", "7"])
def test_finish_refuses_an_agreed_label_that_is_not_a_group(data_dir: Path, answer: str) -> None:
    prepared(data_dir)
    path = data_dir / "labelling" / "disagreements.xlsx"
    book = load_workbook(path)
    book["Label"]["E2"], book["Label"]["E3"] = "praise", answer      # a typed value skips the dropdown here
    book.save(path)
    with pytest.raises(LabelMergeError, match="not one of the 7 groups: c5"):
        finish(data_dir)
    assert not (data_dir / "labels.csv").exists()


def test_finish_refuses_ids_that_were_not_disagreements(data_dir: Path) -> None:
    prepared(data_dir)
    path = data_dir / "labelling" / "disagreements.xlsx"
    book = load_workbook(path)
    book["Label"].append(["c1", "whatever", "praise", "praise", "spam", None])
    book.save(path)
    fill(data_dir, {"c4": "complaint", "c5": "suggestion"})
    with pytest.raises(LabelMergeError, match="not a disagreement: c1"):
        finish(data_dir)


def test_finish_never_overwrites_labels_that_exist(data_dir: Path) -> None:
    prepared(data_dir)
    fill(data_dir, {"c4": "complaint", "c5": "suggestion"})
    (data_dir / "labels.csv").write_text("comment_id,label\nc1,praise\n")
    with pytest.raises(LabelMergeError, match="already exists"):
        finish(data_dir)
    assert (data_dir / "labels.csv").read_text() == "comment_id,label\nc1,praise\n"


def test_finish_without_a_draft_says_to_merge_first(data_dir: Path) -> None:
    with pytest.raises(LabelMergeError, match="Run the merge step first"):
        finish(data_dir)


def test_when_the_two_people_agree_on_everything_finish_needs_no_decisions(data_dir: Path) -> None:
    a = sheet(data_dir, "A.xlsx", A_LABELS[:6] + ["", ""])
    b = sheet(data_dir, "B.xlsx", A_LABELS[:6] + ["", ""])
    write_merge(merge(a, b, data_dir), data_dir)
    assert finish(data_dir)["label"].tolist() == A_LABELS[:6]


def test_score_py_accepts_the_finished_file(data_dir: Path) -> None:
    from backend import score
    prepared(data_dir)
    fill(data_dir, {"c4": "complaint", "c5": "suggestion"})
    finish(data_dir)
    labels = score.load_labels(data_dir / "labels.csv", data_dir)
    check = score.check_labels(labels, strict=True)
    assert len(check.scoring) == 6 and check.humans is not None and len(check.humans) == 6


# --- the command line ----------------------------------------------------------------------------------------------

def test_command_line_steps_print_counts_and_no_comment_text(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(collector, "DATA_DIR", data_dir)
    pair(data_dir)
    assert labelmerge.main(["merge", "--a", "A.xlsx", "--b", "B.xlsx"]) == 0        # names inside data/labelling/ are enough
    out = capsys.readouterr().out
    assert "Labelled by both (used): 6" in out and "2 to agree on" in out and "wombat" not in out
    assert labelmerge.main(["finish"]) == 1
    assert "still has no agreed label" in capsys.readouterr().out
    fill(data_dir, {"c4": "complaint", "c5": "suggestion"})
    assert labelmerge.main(["finish"]) == 0
    out = capsys.readouterr().out
    assert "frozen" in out and "sha256:" in out and "praise 1" in out and "wombat" not in out
    assert "Fewer than 10 labels" in out
    assert labelmerge.main(["merge", "--a", "A.xlsx", "--b", "B.xlsx"]) == 1            # not overwritten


def test_the_module_never_looks_at_model_answers_or_the_answer_key() -> None:
    source = Path(labelmerge.__file__).read_text(encoding="utf-8").lower()
    for banned in ("ollama", "results.csv", "intended.csv", "sorter", "oof_predictions"):
        assert banned not in source, banned


# --- the same two steps for a comment set added through the page -----------------------------------------------------

def make_set(data_dir: Path) -> str:
    rows = "comment\n" + "\n".join(f"set comment {i} wombat" for i in range(1, 9)) + "\n"
    dataset, _ = datasets.add_file(data_dir, rows.encode(), "mine.csv", synthetic=False)
    return dataset.id


def set_sheet(data_dir: Path, set_id: str, name: str, labels: list[str]) -> Path:
    folder = data_dir / "uploads" / set_id / "labelling"
    folder.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    ws = book.active
    ws.title = "Label"
    ws.append(["comment_id", "text", "label", "notes"])
    ids = pd.read_csv(data_dir / "uploads" / set_id / "comments.csv", dtype=str)
    for cid, text, label in zip(ids["comment_id"], ids["text"], labels):
        ws.append([cid, text, label or None, None])
    path = folder / name
    book.save(path)
    return path


def test_the_two_steps_for_a_set_stay_inside_the_sets_folder(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(collector, "DATA_DIR", data_dir)
    set_id = make_set(data_dir)
    set_sheet(data_dir, set_id, "A.xlsx", A_LABELS)
    set_sheet(data_dir, set_id, "B.xlsx", ["praise", "question", "spam", "complaint", "suggestion", "other", "praise", "praise"])
    assert labelmerge.main(["merge", "--set", set_id, "--a", "A.xlsx", "--b", "B.xlsx"]) == 0   # names inside the set's folder
    out = capsys.readouterr().out
    assert "Labelled by both (used): 7" in out and "wombat" not in out
    folder = data_dir / "uploads" / set_id / "labelling"
    assert sorted(p.name for p in folder.iterdir()) == ["A.xlsx", "B.xlsx", "disagreements.xlsx", "merged_draft.csv"]
    assert list((data_dir / "labelling").iterdir()) == [], "nothing leaks into the demo's folder"

    book = load_workbook(folder / "disagreements.xlsx")
    for row in book["Label"].iter_rows(min_row=2):
        row[4].value = "complaint" if row[2].value == "praise" else row[3].value
    book.save(folder / "disagreements.xlsx")
    assert labelmerge.main(["finish", "--set", set_id]) == 0
    out = capsys.readouterr().out
    assert f"uploads/{set_id}/labels.csv" in out and "frozen" in out
    labels = data_dir / "uploads" / set_id / "labels.csv"
    assert labels.is_file() and not (data_dir / "labels.csv").exists()
    assert not labels.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_a_set_that_does_not_exist_is_refused_with_a_plain_message(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(collector, "DATA_DIR", data_dir)
    for argv in (["merge", "--set", "abcdefabcdef", "--a", "A.xlsx", "--b", "B.xlsx"], ["finish", "--set", "abcdefabcdef"],
                 ["finish", "--set", "../x"]):
        assert labelmerge.main(argv) == 1
        assert "comment set" in capsys.readouterr().out
    with pytest.raises(LabelMergeError):
        finish(data_dir, "abcdefabcdef")


def test_a_sets_labels_are_never_overwritten(data_dir: Path) -> None:
    set_id = make_set(data_dir)
    set_sheet(data_dir, set_id, "A.xlsx", A_LABELS[:6] + ["", ""])
    set_sheet(data_dir, set_id, "B.xlsx", A_LABELS[:6] + ["", ""])
    folder = data_dir / "uploads" / set_id / "labelling"
    write_merge(merge(folder / "A.xlsx", folder / "B.xlsx", data_dir), data_dir, set_id)
    finish(data_dir, set_id)
    with pytest.raises(LabelMergeError, match="already exists"):
        finish(data_dir, set_id)


def test_the_labels_of_a_set_are_accepted_by_score_py(data_dir: Path) -> None:
    from backend import score
    set_id = make_set(data_dir)
    set_sheet(data_dir, set_id, "A.xlsx", A_LABELS[:6] + ["", ""])
    set_sheet(data_dir, set_id, "B.xlsx", A_LABELS[:6] + ["", ""])
    folder = data_dir / "uploads" / set_id / "labelling"
    write_merge(merge(folder / "A.xlsx", folder / "B.xlsx", data_dir), data_dir, set_id)
    finish(data_dir, set_id)
    check = score.check_labels(score.load_labels(data_dir / "uploads" / set_id / "labels.csv", data_dir), strict=True)
    assert len(check.scoring) == 6
