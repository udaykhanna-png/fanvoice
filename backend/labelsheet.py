"""Make the blank label sheets for the two human labellers.

Picks a fixed random sample of comments (seed 42) and writes one Excel file per labeller into
data/labelling/. Each sheet has only the comment id and the text, an empty `label` column with a
dropdown of the 7 groups, and a `notes` column. It never holds a model's answer, the synthetic
generator's intended group, the spam flag or any other hint, and the two labellers get the same
comments in a different order.

It never overwrites a sheet that exists (a labeller may already have started), never prints comment
text, and never reads the hand labels. The finished labels are merged into data/labels.csv later.

Run: .venv/bin/python -m backend.labelsheet --comments sample_synth.csv --synthetic
     .venv/bin/python -m backend.labelsheet --set <id> --count 150     (a set added through the page;
     the sheets go into that set's own folder, data/uploads/<id>/labelling/, and the set says whether
     its comments are real or synthetic)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from backend import collector, datasets
from backend.groups import GROUPS

SEED: int = 42
DEFAULT_COUNT: int = 300
LABELLERS: tuple[str, ...] = ("A", "B")
OUT_DIR_NAME: str = "labelling"
COLUMNS: list[str] = ["comment_id", "text", "label", "notes"]

# The tie-break order from labels/guide.md, for the second tab. The guide is the source of truth.
TIE_BREAKS: list[str] = [
    "1. A link or promotion: spam, whatever else the comment says.",
    "2. Asks for a future video or topic: content request, even with praise or phrased as a question.",
    "3. Names a problem with this video: complaint, even if it also gives a fix.",
    "4. Asks something: question, even with praise.",
    "5. Advice on format, length, editing or style: suggestion.",
    "6. Only praise: praise.",
    "7. Nothing fits, or you cannot tell: other.",
]


class LabelSheetError(ValueError):
    """The sheets could not be made. The message says why, in one sentence."""


def pick_sample(comments: pd.DataFrame, count: int = DEFAULT_COUNT, seed: int = SEED) -> pd.DataFrame:
    """A fixed random sample of `count` comments, as two columns: comment_id and text."""
    if count < 1:
        raise LabelSheetError("The number of comments must be at least 1.")
    if len(comments) < count:
        raise LabelSheetError(
            f"The comments file has only {len(comments)} usable comments, fewer than the {count} asked for."
        )
    chosen = comments.sample(n=count, random_state=seed).sort_index()
    return chosen[["comment_id", "text"]].astype(str).reset_index(drop=True)


def _write_sheet(path: Path, rows: pd.DataFrame, labeller: str, synthetic: bool) -> None:
    book = Workbook()
    sheet = book.active
    sheet.title = "Label"
    sheet.append(COLUMNS)
    for comment_id, text in zip(rows["comment_id"], rows["text"]):
        sheet.append([comment_id, text, None, None])

    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBDD")
    sheet.freeze_panes = "A2"
    sheet.column_dimensions["A"].width = 16
    sheet.column_dimensions["B"].width = 90
    sheet.column_dimensions["C"].width = 18
    sheet.column_dimensions["D"].width = 30
    for row in sheet.iter_rows(min_row=2, max_row=sheet.max_row, min_col=2, max_col=2):
        row[0].alignment = Alignment(wrap_text=True, vertical="top")

    # A dropdown with the 7 group names, so a label cannot be misspelt. Anything else is refused.
    dropdown = DataValidation(
        type="list", formula1='"' + ",".join(GROUPS) + '"', allow_blank=True,
        showErrorMessage=True, errorStyle="stop", errorTitle="Not a group",
        error="Choose one of the 7 groups from the list.",
    )
    sheet.add_data_validation(dropdown)
    dropdown.add(f"C2:C{sheet.max_row}")

    guide = book.create_sheet("How to label")
    lines = [
        f"Labeller {labeller}. Work alone. Do not look at any AI answer, data/results.csv or the page.",
        "Read only the comment text and pick exactly one group in the label column. Full guide: labels/guide.md.",
        "When a comment could fit two groups, the first rule that applies decides:",
        *TIE_BREAKS,
        "Sarcasm counts as what it means. Label mixed-language comments by meaning; you need not mark the language.",
        "If you cannot understand a comment, label it other and write unsure-language in notes.",
        "Do about 100 comments at a time, with breaks. Do not edit the comment_id or text columns.",
    ]
    if synthetic:
        lines.insert(1, "These comments are SYNTHETIC (made up). Not real-world data.")
    for line in lines:
        guide.append([line])
    guide.column_dimensions["A"].width = 120
    guide["A1"].font = Font(bold=True)
    book.save(path)


def make_sheets(comments: pd.DataFrame, out_dir: Path, *, synthetic: bool,
                count: int = DEFAULT_COUNT, seed: int = SEED) -> list[Path]:
    """Write one sheet per labeller into out_dir. Refuses if any of them already exists."""
    paths = [out_dir / f"labeller_{name}.xlsx" for name in LABELLERS]
    existing = [path.name for path in paths if path.exists()]
    if existing:
        raise LabelSheetError(
            f"{', '.join(existing)} already exists in {out_dir.name}/. It is not overwritten, because "
            "a labeller may have started. Move or delete it yourself if you really want new sheets."
        )
    sample = pick_sample(comments, count, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for offset, (labeller, path) in enumerate(zip(LABELLERS, paths)):
        # Same comments for both people, in a different order for each.
        order = sample if offset == 0 else sample.sample(frac=1, random_state=seed + offset)
        _write_sheet(path, order.reset_index(drop=True), labeller, synthetic)
    return paths


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.labelsheet", description=__doc__.split("\n")[0])
    parser.add_argument("--comments", help="comments file name inside data/")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--synthetic", action="store_true", help="the comments are made up")
    group.add_argument("--real", action="store_true", help="the comments are real")
    parser.add_argument("--set", dest="set_id", help="a comment set added through the page (its id)")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    args = parser.parse_args(argv)
    if args.set_id:
        if args.comments or args.synthetic or args.real:
            parser.error("--set already says which comments and whether they are real or synthetic. "
                         "Do not combine it with --comments, --synthetic or --real.")
    elif not args.comments or not (args.synthetic or args.real):
        parser.error("give --comments with --synthetic or --real, or give --set.")

    data_dir = collector.DATA_DIR
    try:
        if args.set_id:
            info = datasets.get_dataset(data_dir, args.set_id)
            comments = collector.load_comments(data_dir / datasets.comments_file(info.id), data_dir)
            out_dir, synthetic = datasets.labelling_dir(data_dir, info.id), info.synthetic
        else:
            comments = collector.load_comments(data_dir / args.comments, data_dir)
            out_dir, synthetic = data_dir / OUT_DIR_NAME, args.synthetic
        paths = make_sheets(comments, out_dir, synthetic=synthetic, count=args.count)
    except (collector.CollectorError, LabelSheetError, datasets.DatasetError) as error:
        print(f"Error: {error}")
        return 1
    for path in paths:
        print(f"Wrote {path.relative_to(data_dir.parent)}")
    print(f"{args.count} comments each. Give one file to each labeller. Do not share the other's file.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
