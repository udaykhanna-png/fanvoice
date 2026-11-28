"""The comment sets FanVoice can work on: the demo file, and files or pasted text the person adds.

An added set lives in its own folder, data/uploads/<12 hex characters>/, holding:
    comments.csv   the CLEANED comments (collector's columns; no usernames, no other columns)
    results.csv    this set's sorted answers, so comment ids never mix with another set's
    meta.json      a display name, real or synthetic, where it came from, how many comments

The raw upload is never kept: its bytes go to a temporary file inside data/uploads/, the collector
cleans it, the temporary file is deleted, and only the cleaned copy is stored.

What this file never does: take a path from the caller (a file name is only used for its ending and,
cleaned, as the display name), keep a raw file, read anything outside data/, connect to the network,
call the model, or put comment text in an error message. Whether the comments are real or synthetic
must always be said by the caller; there is no default.
"""

import io
import json
import os
import re
import shutil
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backend import collector

UPLOADS_DIR_NAME: str = "uploads"
DEMO_ID: str = "demo"
ID_PATTERN = re.compile(r"^[0-9a-f]{12}$")
META_NAME, COMMENTS_NAME, RESULTS_NAME = "meta.json", "comments.csv", "results.csv"
LABELS_NAME, OOF_NAME, LABELLING_NAME = "labels.csv", "oof_predictions.csv", "labelling"

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
MAX_UNPACKED_BYTES: int = 100 * 1024 * 1024      # an .xlsx is a zip; refuse one that unpacks to far more
MAX_PASTE_CHARS: int = 1_000_000
MAX_COMMENTS: int = 50_000
MAX_DATASETS: int = 20
MAX_NAME_CHARS: int = 60
DEFAULT_NAME: str = "My comments"

# Lines a person copies along with the comments from a web page. They are not comments.
_PAGE_WORDS = frozenset({"reply", "replies", "read more", "show more", "show less", "show more replies",
                         "hide replies", "pinned", "pinned by", "edited", "share", "report", "like", "dislike",
                         "newest first", "top comments", "sort by"})
_AGO = re.compile(r"^\(?\d+\s*(second|minute|hour|day|week|month|year)s?\s+ago\)?(\s*\(edited\))?$", re.IGNORECASE)
_COUNT = re.compile(r"^\d[\d.,]*\s*[KkMm]?$")
_HANDLE = re.compile(r"^@[\w.\-]{2,}$")
_NAME_CHARS = re.compile(r"[^A-Za-z0-9 _.\-]")


class DatasetError(ValueError):
    """The set could not be added, found or removed. The message is one plain sentence."""

    def __init__(self, message: str, code: str = "dataset_error") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    synthetic: bool
    kind: str            # "demo", "upload" or "paste"
    comments: int
    created: str = ""

    @property
    def is_demo(self) -> bool:
        return self.id == DEMO_ID


def uploads_dir(data_dir: Path) -> Path:
    return Path(data_dir) / UPLOADS_DIR_NAME


def _folder(data_dir: Path, dataset_id: str) -> Path:
    if not isinstance(dataset_id, str) or not ID_PATTERN.match(dataset_id):
        raise DatasetError("That is not a valid comment set id.", "bad_id")
    folder = uploads_dir(data_dir) / dataset_id
    root = uploads_dir(data_dir).resolve()
    if folder.is_symlink() or not folder.resolve().is_relative_to(root):
        raise DatasetError("That comment set is not inside the uploads folder.", "bad_id")
    return folder


def comments_file(dataset_id: str) -> str:
    """The comments file of an added set, relative to data/ (for the settings of the active set)."""
    return f"{UPLOADS_DIR_NAME}/{dataset_id}/{COMMENTS_NAME}"


def results_file(dataset_id: str) -> str:
    return f"{UPLOADS_DIR_NAME}/{dataset_id}/{RESULTS_NAME}"


def labels_file(dataset_id: str) -> str:
    """The frozen hand labels of an added set, relative to data/. It exists only after the labels are merged."""
    return f"{UPLOADS_DIR_NAME}/{dataset_id}/{LABELS_NAME}"


def oof_file(dataset_id: str) -> str:
    """Where out-of-fold predictions for this set would be. Nothing writes it yet, so classical models are not scored."""
    return f"{UPLOADS_DIR_NAME}/{dataset_id}/{OOF_NAME}"


def labelling_dir(data_dir: Path, dataset_id: str) -> Path:
    """The folder for this set's label sheets, draft merge and disagreements (inside the set's own folder)."""
    return _folder(data_dir, dataset_id) / LABELLING_NAME


def clean_name(raw: str | None) -> str:
    """A display name from a file name or a typed title: letters, digits, spaces, dots, dashes."""
    text = Path(str(raw or "").replace("\\", "/")).stem if raw else ""
    text = " ".join(_NAME_CHARS.sub(" ", text).split())[:MAX_NAME_CHARS].strip(" .-_")
    return text or DEFAULT_NAME


# --- Adding a set -------------------------------------------------------------------------------------

def add_file(data_dir: Path, content: bytes, filename: str, *, synthetic: bool,
             title: str | None = None) -> tuple[Dataset, dict[str, int]]:
    """Add a set from an uploaded .csv or .xlsx (its bytes). Returns the set and the cleaning counts."""
    if not isinstance(synthetic, bool):
        raise DatasetError("Say whether these comments are real or synthetic.", "synthetic_needed")
    suffix = Path(str(filename).replace("\\", "/")).suffix.lower()
    if suffix not in collector.ALLOWED_SUFFIXES:
        raise DatasetError("Only .csv and .xlsx files can be added.", "bad_file_type")
    if not content:
        raise DatasetError("The file is empty.", "empty_file")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DatasetError(f"The file is bigger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.", "too_large")
    _check_content(content, suffix)
    return _ingest(Path(data_dir), content, suffix, clean_name(title or filename), synthetic, "upload")


def add_text(data_dir: Path, text: str, *, synthetic: bool,
             title: str | None = None) -> tuple[Dataset, dict[str, int]]:
    """Add a set from pasted text: each line that is not a page label becomes one comment."""
    if not isinstance(synthetic, bool):
        raise DatasetError("Say whether these comments are real or synthetic.", "synthetic_needed")
    if not isinstance(text, str) or len(text) > MAX_PASTE_CHARS:
        raise DatasetError(f"Paste at most {MAX_PASTE_CHARS:,} characters at a time.", "too_large")
    lines, skipped = split_pasted(text)
    if not lines:
        raise DatasetError("No comments were found in the pasted text.", "no_comments")
    buffer = io.StringIO()
    pd.DataFrame({"text": lines}).to_csv(buffer, index=False)
    dataset, stats = _ingest(Path(data_dir), buffer.getvalue().encode("utf-8"), ".csv",
                             clean_name(title) if title else "Pasted comments", synthetic, "paste")
    return dataset, {**stats, "skipped_page_lines": skipped}


def split_pasted(text: str) -> tuple[list[str], int]:
    """Comments from pasted page text, and how many lines were skipped as page labels.

    One comment per line. Skipped: blank lines, 'Reply', like counts, '3 days ago', and lines that
    are only a @handle. A comment that runs over several lines becomes several comments.
    """
    comments: list[str] = []
    skipped = 0
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        if (line.lower() in _PAGE_WORDS or _AGO.match(line) or _COUNT.match(line) or _HANDLE.match(line)):
            skipped += 1
            continue
        comments.append(line)
    return comments, skipped


def _check_content(content: bytes, suffix: str) -> None:
    if suffix == ".xlsx":
        if not content.startswith(b"PK\x03\x04"):
            raise DatasetError("That is not a real .xlsx file.", "bad_file")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if sum(item.file_size for item in archive.infolist()) > MAX_UNPACKED_BYTES:
                    raise DatasetError("That spreadsheet is too big once opened.", "too_large")
        except zipfile.BadZipFile:
            raise DatasetError("That is not a real .xlsx file.", "bad_file") from None
    elif b"\x00" in content[:4096]:
        raise DatasetError("That does not look like a CSV text file. Save it as CSV UTF-8.", "bad_file")


def _ingest(data_dir: Path, content: bytes, suffix: str, name: str, synthetic: bool,
            kind: str) -> tuple[Dataset, dict[str, int]]:
    folder_root = uploads_dir(data_dir)
    folder_root.mkdir(parents=True, exist_ok=True)
    if len(list_datasets(data_dir)) >= MAX_DATASETS:
        raise DatasetError(f"There are already {MAX_DATASETS} comment sets. Delete one first.", "too_many_sets")

    temporary = folder_root / f".incoming-{os.urandom(6).hex()}{suffix}"
    try:
        temporary.write_bytes(content)
        try:
            cleaned = collector.load_comments(temporary, data_dir)
        except collector.CollectorError as error:
            # The collector names the temporary file; say what the person uploaded instead.
            raise DatasetError(str(error).replace(temporary.name, "The file", 1), "bad_file") from None
    finally:
        temporary.unlink(missing_ok=True)

    stats = {key: int(value) for key, value in cleaned.attrs.get("cleaning", {}).items()}
    if cleaned.empty:
        raise DatasetError("The file has no usable comments after cleaning.", "no_comments")
    if len(cleaned) > MAX_COMMENTS:
        raise DatasetError(f"The file has more than {MAX_COMMENTS:,} comments.", "too_many_comments")

    dataset_id = os.urandom(6).hex()
    folder = _folder(data_dir, dataset_id)
    folder.mkdir()
    try:
        stored = cleaned[collector.OUTPUT_COLUMNS].copy()
        stored["published_at"] = stored["published_at"].map(lambda value: "" if pd.isna(value) else pd.Timestamp(value).isoformat())
        stored.to_csv(folder / COMMENTS_NAME, index=False)
        dataset = Dataset(id=dataset_id, name=name, synthetic=synthetic, kind=kind, comments=len(stored),
                          created=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))
        (folder / META_NAME).write_text(json.dumps({**asdict(dataset), "cleaning": stats}), encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return dataset, stats


# --- Finding and removing sets --------------------------------------------------------------------------

def _read_meta(folder: Path) -> Dataset | None:
    try:
        raw = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
        if (not ID_PATTERN.match(str(raw["id"])) or raw["id"] != folder.name or not (folder / COMMENTS_NAME).is_file()
                or not isinstance(raw["synthetic"], bool)):
            return None
        return Dataset(id=raw["id"], name=clean_name(raw.get("name")), synthetic=raw["synthetic"],
                       kind=str(raw.get("kind", "upload")), comments=int(raw.get("comments", 0)),
                       created=str(raw.get("created", "")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def list_datasets(data_dir: Path) -> list[Dataset]:
    """The added sets, newest first. A folder that is damaged or not ours is left out."""
    root = uploads_dir(data_dir)
    if not root.is_dir():
        return []
    found = []
    for folder in root.iterdir():
        if folder.is_dir() and not folder.is_symlink() and ID_PATTERN.match(folder.name):
            dataset = _read_meta(folder)
            if dataset is not None:
                found.append(dataset)
    return sorted(found, key=lambda item: (item.created, item.id), reverse=True)


def get_dataset(data_dir: Path, dataset_id: str) -> Dataset:
    dataset = _read_meta(_folder(data_dir, dataset_id))
    if dataset is None:
        raise DatasetError("There is no such comment set.", "not_found")
    return dataset


def delete_dataset(data_dir: Path, dataset_id: str) -> None:
    """Delete one added set (its folder: cleaned comments, results, details). The demo cannot be deleted."""
    if dataset_id == DEMO_ID:
        raise DatasetError("The demo comments cannot be deleted.", "bad_id")
    folder = _folder(data_dir, dataset_id)
    if _read_meta(folder) is None:
        raise DatasetError("There is no such comment set.", "not_found")
    shutil.rmtree(folder)
