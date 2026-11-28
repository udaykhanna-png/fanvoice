"""Merge the two labellers' sheets into the frozen hand labels (data/labels.csv).

Two steps, run by hand:

    merge   read both finished sheets, keep the comments BOTH labelled, check them, write
            data/labelling/merged_draft.csv and data/labelling/disagreements.xlsx (the comments
            the two people labelled differently, with an empty `label` for them to agree on)
    finish  read the draft and the filled disagreements sheet, write data/labels.csv and make it
            read-only. Nothing is written if a disagreement is still open or a label is not
            one of the 7 groups.

Run:
    .venv/bin/python -m backend.labelmerge merge --a A_done.xlsx --b B_done.xlsx
    .venv/bin/python -m backend.labelmerge finish
Add --set <id> to either step for a comment set added through the page: the files then live in that set's
own folder (data/uploads/<id>/labelling/) and the frozen labels are data/uploads/<id>/labels.csv.

What this file never does: label anything itself, look at a model's answer, read the synthetic
generator's intended groups (a sheet with that column is refused), overwrite a file that exists
(labels.csv is frozen, and the disagreements sheet may already hold the team's decisions), or
print comment text. Messages name comment ids only.
"""

import argparse
import hashlib
import stat
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils.exceptions import InvalidFileException
from openpyxl.worksheet.datavalidation import DataValidation

from backend import collector, datasets, score
from backend.groups import GROUPS

LABELLING_DIR: str = "labelling"
DRAFT_NAME: str = "merged_draft.csv"
DISAGREEMENTS_NAME: str = "disagreements.xlsx"
LABELS_NAME: str = "labels.csv"
SHEET_NAME: str = "Label"
FORBIDDEN_COLUMNS: frozenset[str] = frozenset({"intended_group", "intended"})
LABEL_COLUMNS: list[str] = ["comment_id", "label_a", "label_b", "label", "notes"]
MAX_IDS_SHOWN: int = 8
TOO_FEW: int = 10


class LabelMergeError(ValueError):
    """The merge cannot go on. The message says why, in plain words, with comment ids only."""


@dataclass
class MergeResult:
    draft: pd.DataFrame                 # comment_id, label_a, label_b, label (blank where they differ), notes
    texts: dict[str, str]               # comment_id -> text, only for the disagreements sheet
    labelled_a: int = 0
    labelled_b: int = 0
    only_a: int = 0
    only_b: int = 0
    agreement: dict[str, object] = field(default_factory=dict)


def _label(value: object) -> str:
    """A label as typed: case and spaces do not matter ('Content  Request' is 'content request')."""
    return " ".join(str(value).lower().split()) if value is not None else ""


def _cell(value: object) -> str:
    return "" if value is None else str(value).strip()


def _inside(path: Path, data_dir: Path) -> Path:
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(data_dir).resolve()):
        raise LabelMergeError(f"{resolved.name}: only files inside the data folder can be read.")
    return resolved


def read_sheet(path: Path, data_dir: Path) -> pd.DataFrame:
    """One labeller's sheet as text columns comment_id, text, label, notes (the `Label` tab)."""
    file_path = _inside(path, data_dir)
    if file_path.suffix.lower() != ".xlsx":
        raise LabelMergeError(f"{file_path.name}: use the .xlsx file (File, Export To, Excel).")
    if not file_path.is_file():
        raise LabelMergeError(f"{file_path.name}: file not found.")
    try:
        book = load_workbook(file_path, read_only=True, data_only=True)
    except (zipfile.BadZipFile, InvalidFileException, KeyError, ValueError, OSError) as error:
        raise LabelMergeError(f"{file_path.name}: could not be read ({type(error).__name__}).") from error
    if SHEET_NAME not in book.sheetnames:
        raise LabelMergeError(f"{file_path.name}: there is no tab named '{SHEET_NAME}'.")
    rows = list(book[SHEET_NAME].iter_rows(values_only=True))
    book.close()
    if not rows:
        raise LabelMergeError(f"{file_path.name}: the '{SHEET_NAME}' tab is empty.")

    header = [_label(cell) for cell in rows[0]]
    if FORBIDDEN_COLUMNS & set(header):
        raise LabelMergeError(f"{file_path.name}: this sheet has the generator's intended groups. Labellers must never see them.")
    index: dict[str, int] = {}
    for name in ("comment_id", "text", "label", "notes"):
        if name in header:
            index[name] = header.index(name)
    for needed in ("comment_id", "text", "label"):
        if needed not in index:
            raise LabelMergeError(f"{file_path.name}: missing the '{needed}' column.")

    records = []
    for row in rows[1:]:
        if all(cell in (None, "") for cell in row):
            continue
        records.append({
            "comment_id": _cell(row[index["comment_id"]]),
            "text": _cell(row[index["text"]]),
            "label": _label(row[index["label"]]),
            "notes": _cell(row[index["notes"]]) if "notes" in index and index["notes"] < len(row) else "",
        })
    return pd.DataFrame(records, columns=["comment_id", "text", "label", "notes"])


def _shown(ids: list[str]) -> str:
    head = ", ".join(ids[:MAX_IDS_SHOWN])
    return head + (f" and {len(ids) - MAX_IDS_SHOWN} more" if len(ids) > MAX_IDS_SHOWN else "")


def merge(a_path: Path, b_path: Path, data_dir: Path = collector.DATA_DIR) -> MergeResult:
    """Keep the comments both people labelled. Any problem stops the merge, listed by id."""
    sheets = {"A": read_sheet(a_path, data_dir), "B": read_sheet(b_path, data_dir)}
    problems: dict[str, list[str]] = {}
    for name, sheet in sheets.items():
        blank_id = sheet["comment_id"] == ""
        if blank_id.any():
            problems[f"rows without a comment_id in sheet {name}"] = [f"row {i + 2}" for i in sheet.index[blank_id]]
        duplicated = sheet["comment_id"].duplicated(keep=False) & ~blank_id
        if duplicated.any():
            problems[f"comment_id used twice in sheet {name}"] = sorted(set(sheet["comment_id"][duplicated]))
        typed = sheet["label"] != ""
        bad = typed & ~sheet["label"].isin(GROUPS)
        if bad.any():
            problems[f"label is not one of the 7 groups in sheet {name}"] = sorted(set(sheet["comment_id"][bad]))

    a, b = sheets["A"], sheets["B"]
    a_text = dict(zip(a["comment_id"], a["text"]))
    b_text = dict(zip(b["comment_id"], b["text"]))
    changed = sorted(i for i in a_text.keys() & b_text.keys() if a_text[i] != b_text[i])
    if changed:
        problems["the text differs between the two sheets"] = changed
    if problems:
        lines = [f"- {what}: {_shown(ids)}" for what, ids in problems.items()]
        raise LabelMergeError("Fix these in the sheets first (nothing was written):\n" + "\n".join(lines))

    done_a = a[a["label"] != ""].set_index("comment_id")
    done_b = b[b["label"] != ""].set_index("comment_id")
    both = [i for i in done_a.index if i in done_b.index]      # A's order
    rows = []
    for comment_id in both:
        label_a, label_b = done_a.at[comment_id, "label"], done_b.at[comment_id, "label"]
        notes = " | ".join(part for part in (
            f"A: {done_a.at[comment_id, 'notes']}" if done_a.at[comment_id, "notes"] else "",
            f"B: {done_b.at[comment_id, 'notes']}" if done_b.at[comment_id, "notes"] else "") if part)
        rows.append({"comment_id": comment_id, "label_a": label_a, "label_b": label_b,
                     "label": label_a if label_a == label_b else "", "notes": notes})
    draft = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    if draft.empty:
        raise LabelMergeError("No comment has a label from both people, so there is nothing to merge.")
    return MergeResult(
        draft=draft, texts={i: a_text[i] for i in draft["comment_id"]},
        labelled_a=len(done_a), labelled_b=len(done_b),
        only_a=len(done_a) - len(both), only_b=len(done_b) - len(both),
        agreement=score.human_agreement(draft[["comment_id", "label_a", "label_b"]]),
    )


def _refuse_existing(paths: list[Path]) -> None:
    existing = [path.name for path in paths if path.exists()]
    if existing:
        raise LabelMergeError(
            f"{', '.join(existing)} already exists and is not overwritten, because it may hold the team's "
            "decisions. Move or delete it yourself if you really want to start the merge again."
        )


def _where(data_dir: Path, set_id: str | None) -> tuple[Path, Path]:
    """(the folder for sheets and drafts, the path of the frozen labels file)."""
    if set_id is None:
        return Path(data_dir) / LABELLING_DIR, Path(data_dir) / LABELS_NAME
    try:
        info = datasets.get_dataset(Path(data_dir), set_id)
    except datasets.DatasetError as error:
        raise LabelMergeError(str(error)) from None
    return datasets.labelling_dir(Path(data_dir), info.id), Path(data_dir) / datasets.labels_file(info.id)


def write_merge(result: MergeResult, data_dir: Path = collector.DATA_DIR, set_id: str | None = None) -> list[Path]:
    """Write merged_draft.csv and disagreements.xlsx into data/labelling/ (or the set's labelling folder)."""
    folder, _ = _where(data_dir, set_id)
    draft_path, sheet_path = folder / DRAFT_NAME, folder / DISAGREEMENTS_NAME
    _refuse_existing([draft_path, sheet_path])
    folder.mkdir(parents=True, exist_ok=True)
    result.draft.to_csv(draft_path, index=False)

    book = Workbook()
    sheet = book.active
    sheet.title = SHEET_NAME
    sheet.append(["comment_id", "text", "label_a", "label_b", "label", "notes"])
    open_rows = result.draft[result.draft["label"] == ""]
    for _, row in open_rows.iterrows():
        sheet.append([row["comment_id"], result.texts[row["comment_id"]], row["label_a"], row["label_b"], None, row["notes"]])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBDD")
    sheet.freeze_panes = "A2"
    for column, width in zip("ABCDEF", (16, 80, 16, 16, 18, 30)):
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2, max_row=sheet.max_row, min_col=2, max_col=2):
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    if sheet.max_row > 1:
        dropdown = DataValidation(type="list", formula1='"' + ",".join(GROUPS) + '"', allow_blank=True,
                                  showErrorMessage=True, errorStyle="stop", errorTitle="Not a group",
                                  error="Choose one of the 7 groups from the list.")
        sheet.add_data_validation(dropdown)
        dropdown.add(f"E2:E{sheet.max_row}")
    book.save(sheet_path)
    return [draft_path, sheet_path]


def finish(data_dir: Path = collector.DATA_DIR, set_id: str | None = None) -> pd.DataFrame:
    """Combine the draft and the agreed disagreements into data/labels.csv (read-only)."""
    folder, out_path = _where(data_dir, set_id)
    _refuse_existing([out_path])
    draft_path = folder / DRAFT_NAME
    if not draft_path.is_file():
        raise LabelMergeError(f"{DRAFT_NAME} was not found. Run the merge step first.")
    draft = pd.read_csv(draft_path, dtype=str, keep_default_na=False)
    resolved = read_sheet(folder / DISAGREEMENTS_NAME, data_dir)

    open_ids = draft.loc[draft["label"] == "", "comment_id"].tolist()
    answers = dict(zip(resolved["comment_id"], resolved["label"]))
    problems: dict[str, list[str]] = {}
    unknown = sorted(set(answers) - set(open_ids))
    if unknown:
        problems["in the disagreements sheet but not a disagreement"] = unknown
    missing = [i for i in open_ids if answers.get(i, "") == ""]
    if missing:
        problems["still has no agreed label"] = missing
    bad = sorted(i for i in open_ids if answers.get(i, "") not in ("", *GROUPS))
    if bad:
        problems["label is not one of the 7 groups"] = bad
    if problems:
        raise LabelMergeError("Not finished (nothing was written):\n" + "\n".join(
            f"- {what}: {_shown(ids)}" for what, ids in problems.items()))

    final = draft.copy()
    final["label"] = [answers[i] if label == "" else label for i, label in zip(final["comment_id"], final["label"])]
    final.to_csv(out_path, index=False)
    out_path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)      # frozen: read-only
    return final


def _locate(name: str, data_dir: Path, set_id: str | None = None) -> Path:
    """The path as given, or else a file of that name in the labelling folder (so A_done.xlsx is enough)."""
    given = Path(name)
    if given.is_file():
        return given
    inside = _where(data_dir, set_id)[0] / name
    return inside if inside.is_file() else given


def _summary(result: MergeResult) -> list[str]:
    human = result.agreement
    kappa = "undefined" if human["kappa"] is None else f"{human['kappa']:.3f}"
    return [
        f"Labelled by A: {result.labelled_a}. Labelled by B: {result.labelled_b}. "
        f"Labelled by both (used): {len(result.draft)}. Only A: {result.only_a}. Only B: {result.only_b}.",
        f"The two of you agree on {len(result.draft) - int(human['disagreements'])} of {len(result.draft)} "
        f"(agreement {score.pct(human['agreement'])}, kappa {kappa}). {human['disagreements']} to agree on.",
    ]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.labelmerge", description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    merge_parser = steps.add_parser("merge", help="merge the two finished sheets")
    merge_parser.add_argument("--a", required=True, help="labeller A's .xlsx, a path inside data/")
    merge_parser.add_argument("--b", required=True, help="labeller B's .xlsx, a path inside data/")
    finish_parser = steps.add_parser("finish", help="write data/labels.csv once every disagreement is agreed")
    for each in (merge_parser, finish_parser):
        each.add_argument("--set", dest="set_id", help="a comment set added through the page (its id)")
    args = parser.parse_args(argv)

    data_dir = collector.DATA_DIR
    try:
        if args.step == "merge":
            _where(data_dir, args.set_id)                       # a bad set id stops here, with a plain message
            result = merge(_locate(args.a, data_dir, args.set_id), _locate(args.b, data_dir, args.set_id), data_dir)
            for line in _summary(result):
                print(line)
            for path in write_merge(result, data_dir, args.set_id):
                print(f"Wrote {path.relative_to(data_dir.parent)}")
            print("Next: agree on a label for each comment in disagreements.xlsx (column `label`), then run finish.")
        else:
            final = finish(data_dir, args.set_id)
            counts = final["label"].value_counts()
            labels_path = _where(data_dir, args.set_id)[1]
            print(f"Wrote {labels_path.relative_to(data_dir)} with {len(final)} comments, read-only. It is frozen: do not edit it.")
            print("Labels per group: " + ", ".join(f"{group} {int(counts.get(group, 0))}" for group in GROUPS))
            few = [group for group in GROUPS if int(counts.get(group, 0)) < TOO_FEW]
            if few:
                print(f"Fewer than {TOO_FEW} labels (score.py will warn): {', '.join(few)}.")
            digest = hashlib.sha256(labels_path.read_bytes()).hexdigest()
            print(f"sha256: {digest}")
    except (LabelMergeError, score.ScoreError) as error:
        print(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
