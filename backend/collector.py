"""Load comments from a CSV or Excel file in data/ and clean them.

Reads only inside data/, never writes a file, never connects to the internet,
and never prints full comment text.

Run: python -m backend.collector data/sample.csv
"""

import hashlib
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException

DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"

OUTPUT_COLUMNS: list[str] = [
    "comment_id",
    "video_id",
    "video_title",
    "published_at",
    "text",
    "like_count",
    "is_spam_flag",
    "is_mixed_language",
]
# Only the comment text is required. A missing video_id or published_at column is
# treated exactly like a column of blank cells (empty video, no date), and the
# cleaning counts report how many rows have no video (no_video_id) or no date
# (bad_dates), so later steps can say what they left out.
REQUIRED_COLUMNS: list[str] = ["text"]
ALLOWED_SUFFIXES: set[str] = {".csv", ".xlsx"}

# Header names (camelCase split, lowercased, spaces/hyphens -> underscores) that map to each standard column.
# So commentId, Comment ID and comment_id all mean comment_id.
COLUMN_ALIASES: dict[str, list[str]] = {
    "comment_id": ["comment_id", "id"],
    "video_id": ["video_id", "video"],
    "video_title": ["video_title", "title"],
    "published_at": ["published_at", "date", "timestamp", "published", "created_at", "date_posted", "posted_at"],
    "text": ["text", "comment", "comments", "comment_text", "content", "message", "text_original", "text_display"],
    "like_count": ["like_count", "likes", "like"],
}

# Some exports hold the comment twice: as plain text and as HTML. The plain one is used.
PREFERRED_TEXT_COLUMN: str = "text_original"
HTML_TEXT_COLUMN: str = "text_display"

MAX_TEXT_CHARS: int = 5000
PREVIEW_CHARS: int = 30

# Romanised Hindi words that are not also common English words. Heuristic; the
# BBA partner should review this list.
HINGLISH_WORDS: frozenset[str] = frozenset({
    "aap", "aapka", "aapki", "aayega", "aaega", "abhi", "accha", "acha", "achha",
    "aur", "bahut", "banao", "banado", "batao", "bhai", "bhaiya", "bhi", "bilkul",
    "bohot", "chahiye", "chaiye", "dhanyavad", "dikhao", "ekdum", "galat", "hai",
    "hain", "jaldi", "kaise", "kaisa", "kaisi", "karke", "karna", "karo", "kijiye",
    "kuch", "kuchh", "kya", "kyu", "kyun", "lekin", "matlab", "mein", "mera",
    "meri", "mujhe", "nahi", "nahin", "nhi", "sabse", "sahi", "samjhao", "shandar",
    "shaandaar", "shukriya", "tera", "teri", "thoda", "wala", "wali", "yaar",
    "zabardast", "jabardast",
})

URL_PATTERN = re.compile(r"https?://|www\.", re.IGNORECASE)
# Lowercase only, so "video.In the next part" is not mistaken for a link.
DOMAIN_PATTERN = re.compile(r"\b[a-z0-9-]+\.(com|net|org|io|ly|xyz|link|shop)\b")
# One letter, digit or common symbol repeated 8+ times (emoji runs are not counted).
REPEAT_PATTERN = re.compile(r"([A-Za-z0-9!?.$*#])\1{7,}")
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
MENTION_PATTERN = re.compile(r"@[\w.\-]+")
DEVANAGARI_PATTERN = re.compile(r"[ऀ-ॿ]")
WORD_PATTERN = re.compile(r"[a-z]+")


class CollectorError(ValueError):
    """A file could not be loaded. The message always names the file."""


def load_comments(path: str | Path, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load and clean one comments file. Cleaning counts are in df.attrs["cleaning"]."""
    file_path = check_path(Path(path), data_dir)
    df = map_columns(read_file(file_path), file_path)
    stats: dict[str, int] = {"rows_read": len(df)}

    df = _fill_optional_columns(df)
    df["text"] = df["text"].map(clean_text)
    stats["truncated"] = int((df["text"].str.len() > MAX_TEXT_CHARS).sum())
    df["text"] = df["text"].str.slice(0, MAX_TEXT_CHARS)

    empty = df["text"] == ""
    stats["dropped_empty"] = int(empty.sum())
    df = df[~empty]

    no_words = ~df["text"].map(has_letters_or_digits).astype(bool)
    stats["dropped_emoji_only"] = int(no_words.sum())
    df = df[~no_words].copy()

    df["like_count"] = _parse_likes(df["like_count"])
    df["published_at"] = _parse_dates(df["published_at"])

    duplicates = _find_duplicates(df)
    stats["dropped_duplicates"] = int(duplicates.sum())
    df = df[~duplicates].copy()
    stats["bad_dates"] = int(df["published_at"].isna().sum())
    stats["no_video_id"] = int((df["video_id"] == "").sum())

    df["is_spam_flag"] = df["text"].map(is_spam).astype(bool)
    df["is_mixed_language"] = df["text"].map(is_mixed_language).astype(bool)
    df["comment_id"] = _fill_comment_ids(df)

    result = df[OUTPUT_COLUMNS].reset_index(drop=True)
    stats["kept"] = len(result)
    result.attrs["cleaning"] = stats
    return result


def check_path(path: Path, data_dir: Path) -> Path:
    """Return the resolved path if it is a .csv/.xlsx file inside data_dir."""
    resolved = path.resolve()
    if not resolved.is_relative_to(data_dir.resolve()):
        raise CollectorError(f"{path.name}: only files inside the data folder can be read.")
    if resolved.suffix.lower() not in ALLOWED_SUFFIXES:
        raise CollectorError(f"{path.name}: unsupported file type. Use .csv or .xlsx.")
    if not resolved.is_file():
        raise CollectorError(f"{path.name}: file not found.")
    return resolved


def read_file(path: Path) -> pd.DataFrame:
    """Read a CSV or the first sheet of an .xlsx, every cell as text."""
    if path.suffix.lower() == ".csv":
        df = _read_csv(path)
    else:
        df = _read_excel(path)
    if df.empty:
        raise CollectorError(f"{path.name}: the file has no comment rows.")
    return df.fillna("").astype(str)


_COMMA_HELP: str = (
    "some rows do not fit the header, usually a comment with a comma that is not inside quotes, or a "
    "quote mark that is not closed. Save the file from Excel or Google Sheets as CSV, which adds the "
    "quotes for you."
)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        # Excel in some countries saves with ; or tabs between columns. Look at the header first:
        # if it is one "column" with that separator inside, read the file with it.
        header = pd.read_csv(path, nrows=0, dtype=str, encoding="utf-8-sig").columns
        separator = ","
        if len(header) == 1:
            separator = next((sep for sep in (";", "\t") if sep in str(header[0])), ",")
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", sep=separator)
        if not isinstance(df.index, pd.RangeIndex):
            # pandas found one more field in the data rows than in the header and quietly used the
            # first field as a row label, which would shift every comment into the wrong column.
            raise CollectorError(f"{path.name}: {_COMMA_HELP}")
        return df
    except pd.errors.EmptyDataError as err:
        raise CollectorError(f"{path.name}: the file is empty.") from err
    except pd.errors.ParserError as err:
        raise CollectorError(
            f"{path.name}: could not read the CSV ({type(err).__name__}). {_COMMA_HELP}"
        ) from err
    except UnicodeDecodeError as err:
        raise CollectorError(
            f"{path.name}: could not read the CSV ({type(err).__name__}). It must be UTF-8. "
            "In Excel use Save As, 'CSV UTF-8'. In Google Sheets use File, Download, CSV."
        ) from err


def _read_excel(path: Path) -> pd.DataFrame:
    try:
        return pd.read_excel(path, dtype=str, engine="openpyxl")
    except (zipfile.BadZipFile, InvalidFileException, KeyError, ValueError, OSError) as err:
        raise CollectorError(
            f"{path.name}: could not read the Excel file ({type(err).__name__})."
        ) from err


def map_columns(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Rename known header names to standard columns and drop all other columns."""
    headers = {col: _normalise_header(col) for col in df.columns}
    rename: dict[str, str] = {}
    for standard, aliases in COLUMN_ALIASES.items():
        matches = [col for col, norm in headers.items() if norm in aliases]
        if standard == "text" and len(matches) == 2 \
                and {headers[col] for col in matches} == {PREFERRED_TEXT_COLUMN, HTML_TEXT_COLUMN}:
            matches = [col for col in matches if headers[col] == PREFERRED_TEXT_COLUMN]
        if len(matches) > 1:
            raise CollectorError(
                f"{path.name}: columns {matches} all mean '{standard}'. Keep only one."
            )
        if matches:
            rename[matches[0]] = standard
    missing = [col for col in REQUIRED_COLUMNS if col not in rename.values()]
    if missing:
        raise CollectorError(
            f"{path.name}: missing required column(s): {', '.join(missing)}. "
            "The first row must be a header row. If the file is only a list of comments, "
            "type text in the first cell above them."
        )
    return df[list(rename)].rename(columns=rename)


def _normalise_header(name: object) -> str:
    split = CAMEL_BOUNDARY.sub("_", str(name).strip())
    return re.sub(r"[\s\-_]+", "_", split.lower())


def _fill_optional_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add missing optional columns (as blank cells) and strip the ID columns."""
    df = df.copy()
    for col in ["comment_id", "video_id", "video_title", "published_at", "like_count"]:
        if col not in df.columns:
            df[col] = ""
    df["comment_id"] = df["comment_id"].str.strip()
    df["video_id"] = df["video_id"].str.strip()
    df["video_title"] = df["video_title"].str.strip()
    no_title = df["video_title"] == ""
    df.loc[no_title, "video_title"] = df.loc[no_title, "video_id"]
    return df


def clean_text(text: str) -> str:
    """Trim, collapse whitespace and replace @mentions with @user."""
    collapsed = " ".join(str(text).split())
    return MENTION_PATTERN.sub("@user", collapsed)


def has_letters_or_digits(text: str) -> bool:
    """False for empty, emoji-only or punctuation-only text."""
    return any(ch.isalnum() for ch in text)


def is_spam(text: str) -> bool:
    """Obvious spam: a link, or one character repeated 8 or more times."""
    return bool(
        URL_PATTERN.search(text) or DOMAIN_PATTERN.search(text) or REPEAT_PATTERN.search(text)
    )


def is_mixed_language(text: str) -> bool:
    """Devanagari script, or at least one romanised Hindi word."""
    if DEVANAGARI_PATTERN.search(text):
        return True
    words = set(WORD_PATTERN.findall(text.lower()))
    return bool(words & HINGLISH_WORDS)


def _parse_likes(values: pd.Series) -> pd.Series:
    """Non-numeric, missing or negative like counts become 0."""
    numbers = pd.to_numeric(values, errors="coerce").fillna(0).clip(lower=0)
    return numbers.astype(int)


def _parse_dates(values: pd.Series) -> pd.Series:
    """Parse dates as UTC. Unreadable or missing dates become NaT."""
    return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")


def _find_duplicates(df: pd.DataFrame) -> pd.Series:
    """Same non-empty comment_id, or same video, text and date. Keeps the first."""
    has_id = df["comment_id"] != ""
    same_id = has_id & df["comment_id"].duplicated()
    same_content = df.duplicated(subset=["video_id", "text", "published_at"])
    return same_id | same_content


def _fill_comment_ids(df: pd.DataFrame) -> pd.Series:
    """Give rows without an ID a stable hash of video, date and text."""
    def make_id(row: pd.Series) -> str:
        if row["comment_id"]:
            return row["comment_id"]
        key = f"{row['video_id']}|{row['published_at']}|{row['text']}"
        return "h_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]

    if df.empty:
        return df["comment_id"]
    return df.apply(make_id, axis=1)


def _preview(df: pd.DataFrame) -> pd.DataFrame:
    """A copy safe to print: text cut to PREVIEW_CHARS, no titles."""
    short = df["text"].map(
        lambda t: t if len(t) <= PREVIEW_CHARS else t[:PREVIEW_CHARS] + "..."
    )
    return df.drop(columns=["video_title"]).assign(
        text=short, published_at=df["published_at"].dt.strftime("%Y-%m-%d")
    )


def main(argv: list[str]) -> int:
    """Load one file and print the cleaning counts and a short preview."""
    if len(argv) != 1:
        print("Usage: python -m backend.collector data/<file>.csv", file=sys.stderr)
        return 2
    try:
        df = load_comments(argv[0])
    except CollectorError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    print("Cleaning:", df.attrs["cleaning"])
    print(_preview(df).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
