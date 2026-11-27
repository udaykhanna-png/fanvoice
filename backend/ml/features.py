"""Turn comment text into numbers the ML models can use.

build_features() returns an unfitted scikit-learn Pipeline step. Put it first in
the model's Pipeline, so it is refitted on the training fold in every fold:

    Pipeline([("features", build_features()), ("model", LogisticRegression(...))])

The step has two stages:
1. "inputs": keeps only the `text` and `is_mixed_language` columns and cleans
   them. Every other column (video_id, video_title, dates, like counts,
   comment_id, is_spam_flag) is dropped, so it can never be a shortcut to a group.
2. "columns": joins three feature sets side by side:
   - "words": TF-IDF on words and two-word phrases.
   - "chars": TF-IDF on character pieces (helps with typos and Hinglish).
   - "simple": six features worked out from each comment on its own.

Only the two TF-IDF vectorisers learn from data. The simple features learn
nothing, so they cannot leak. Nothing here is random, so there is no seed; the
seeds live in train.py, where the folds and models are random.

Known limit: if every comment in a training fold is empty or emoji-only, the
word vectoriser has no words to learn and scikit-learn raises a ValueError
("empty vocabulary").

This file never prints comment text and never uses group names.
"""

import math
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from backend.collector import DOMAIN_PATTERN, URL_PATTERN

TEXT_COLUMN = "text"
FLAG_COLUMN = "is_mixed_language"
INPUT_COLUMNS = [TEXT_COLUMN, FLAG_COLUMN]

SIMPLE_FEATURE_NAMES = [
    "text_length",
    "has_question_mark",
    "has_link",
    "capital_share",
    "emoji_count",
    "is_mixed_language",
]

# Text values that mean True in the is_mixed_language column (e.g. read from a CSV).
TRUE_VALUES = frozenset({"true", "1", "1.0", "yes", "y"})

# Rough emoji ranges: pictographs, emoticons, flags, misc symbols, dingbats, stars.
# A combined emoji (e.g. a family) counts as several. Good enough for a feature.
EMOJI_PATTERN = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿]")

# Words of one character or more ("u", "k", "2") are kept; scikit-learn's default drops them.
WORD_TOKEN_PATTERN = r"(?u)\b\w+\b"


class FeatureError(ValueError):
    """The input table cannot be turned into features."""


def build_features(
    word_ngrams: tuple[int, int] = (1, 2),
    char_ngrams: tuple[int, int] = (2, 5),
    min_df: int = 1,
) -> Pipeline:
    """Return a new, unfitted feature step for a scikit-learn Pipeline.

    Input: a pandas DataFrame with at least `text` and `is_mixed_language`
    (the collector's table works as is). Output: a sparse matrix, one row per comment.
    The parameters exist so train.py can tune them inside the cross-validation folds.
    """
    # strip_accents is left off on purpose: it would break Devanagari text.
    words = TfidfVectorizer(
        analyzer="word",
        ngram_range=word_ngrams,
        min_df=min_df,
        lowercase=True,
        sublinear_tf=True,
        token_pattern=WORD_TOKEN_PATTERN,
    )
    chars = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=char_ngrams,
        min_df=min_df,
        lowercase=True,
        sublinear_tf=True,
    )
    simple = FunctionTransformer(simple_features, feature_names_out=simple_feature_names)
    columns = ColumnTransformer(
        [
            ("words", words, TEXT_COLUMN),
            ("chars", chars, TEXT_COLUMN),
            ("simple", simple, INPUT_COLUMNS),
        ],
        remainder="drop",
        sparse_threshold=1.0,  # always return a sparse matrix
    )
    inputs = FunctionTransformer(select_inputs, feature_names_out=input_feature_names)
    return Pipeline([("inputs", inputs), ("columns", columns)])


def select_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the text and the mixed-language flag, cleaned. Drops every other column."""
    if not isinstance(df, pd.DataFrame):
        raise FeatureError(
            f"Features need a pandas DataFrame with columns {INPUT_COLUMNS}, "
            f"got {type(df).__name__}."
        )
    missing = [name for name in INPUT_COLUMNS if name not in df.columns]
    if missing:
        raise FeatureError(f"Missing required column(s) for features: {', '.join(missing)}.")
    return pd.DataFrame(
        {
            TEXT_COLUMN: [to_text(value) for value in df[TEXT_COLUMN]],
            FLAG_COLUMN: [to_flag(value) for value in df[FLAG_COLUMN]],
        },
        index=df.index,
    )


def simple_features(df: pd.DataFrame) -> np.ndarray:
    """Six features per comment, in SIMPLE_FEATURE_NAMES order. Learns nothing."""
    rows = [
        _simple_row(text, flag)
        for text, flag in zip(df[TEXT_COLUMN], df[FLAG_COLUMN], strict=True)
    ]
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), len(SIMPLE_FEATURE_NAMES))


def _simple_row(text: str, flag: float) -> list[float]:
    return [
        math.log1p(len(text.strip())),
        float("?" in text),
        float(has_link(text)),
        capital_share(text),
        math.log1p(count_emoji(text)),
        float(flag),
    ]


def to_text(value: object) -> str:
    """Comment text as a string. Missing values (None, NaN) become ""."""
    if isinstance(value, str):
        return value
    if value is None or pd.isna(value):
        return ""
    return str(value)


def to_flag(value: object) -> float:
    """1.0 or 0.0. Reads text such as "False" correctly; missing counts as 0.0."""
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if value is None or pd.isna(value):
        return 0.0
    return float(str(value).strip().lower() in TRUE_VALUES)


def has_link(text: str) -> bool:
    """Same link test as the collector's spam flag."""
    return bool(URL_PATTERN.search(text) or DOMAIN_PATTERN.search(text))


def capital_share(text: str) -> float:
    """Capital letters divided by all letters that have a case. 0.0 if there are none.

    Scripts without capitals (e.g. Devanagari) are left out, so they do not lower the share.
    """
    cased = [ch for ch in text if ch.isupper() or ch.islower()]
    if not cased:
        return 0.0
    return sum(ch.isupper() for ch in cased) / len(cased)


def count_emoji(text: str) -> int:
    return len(EMOJI_PATTERN.findall(text))


def simple_feature_names(transformer: object, input_features: object) -> np.ndarray:
    return np.asarray(SIMPLE_FEATURE_NAMES, dtype=object)


def input_feature_names(transformer: object, input_features: object) -> np.ndarray:
    return np.asarray(INPUT_COLUMNS, dtype=object)
