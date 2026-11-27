"""Tests for backend/ml/features.py. Tiny made-up comments only; no files from data/."""

import ast
import inspect
import math
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from backend.groups import GROUPS
from backend.ml import features
from backend.ml.features import (
    SIMPLE_FEATURE_NAMES,
    FeatureError,
    build_features,
    capital_share,
    count_emoji,
    has_link,
    simple_features,
    select_inputs,
    to_flag,
)

TEXTS = [
    "Loved this video, great editing!",
    "What camera do you use?",
    "Please make a video on budget travel",
    "The audio was too quiet, could barely hear",
    "Maybe add timestamps in the description",
    "Check my channel www.example.com for free stuff",
    "first",
    "bhai kya mast video hai yaar",
    "AMAZING CONTENT 🔥🔥",
    "Next video on Goa please!!",
    "why did you skip part 2?",
    "too much clickbait lately",
    "use a better mic next time",
    "ok",
]


def make_table(texts: list[object] | None = None) -> pd.DataFrame:
    """A small table shaped like the collector's output."""
    texts = TEXTS if texts is None else texts
    n = len(texts)
    return pd.DataFrame(
        {
            "comment_id": [f"c{i}" for i in range(n)],
            "video_id": [f"v{i % 3}" for i in range(n)],
            "video_title": [f"Video {i % 3}" for i in range(n)],
            "published_at": pd.date_range("2026-01-01", periods=n, freq="D"),
            "text": texts,
            "like_count": list(range(n)),
            "is_spam_flag": [False] * n,
            "is_mixed_language": [i % 4 == 0 for i in range(n)],
        }
    )


def labels(n: int) -> list[str]:
    """Labels taken from GROUPS, never typed out."""
    return [GROUPS[i % len(GROUPS)] for i in range(n)]


def dense(matrix: object) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def vocabulary(step: Pipeline, name: str) -> dict[str, int]:
    return step.named_steps["columns"].named_transformers_[name].vocabulary_


# --- Same text gives the same features -------------------------------------------------


def test_same_text_gives_same_features_twice() -> None:
    table = make_table()
    step = build_features().fit(table)
    first = dense(step.transform(table))
    second = dense(step.transform(table))
    assert np.array_equal(first, second)


def test_two_separate_fits_give_identical_features() -> None:
    table = make_table()
    a = dense(build_features().fit_transform(table))
    b = dense(build_features().fit_transform(table))
    assert np.array_equal(a, b)


def test_identical_rows_get_identical_features() -> None:
    table = make_table(["same words here", "different text", "same words here"])
    table["is_mixed_language"] = False
    matrix = dense(build_features().fit_transform(table))
    assert np.array_equal(matrix[0], matrix[2])
    assert not np.array_equal(matrix[0], matrix[1])


def test_output_is_sparse_with_one_row_per_comment() -> None:
    table = make_table()
    matrix = build_features().fit_transform(table)
    assert sparse.issparse(matrix)
    assert matrix.shape[0] == len(table)


# --- Odd text does not crash ----------------------------------------------------------


@pytest.mark.parametrize("odd", ["", "   ", None, float("nan"), "😀😀😀", "🔥", "?!?!", "123"])
def test_odd_text_does_not_crash_in_fit_or_transform(odd: object) -> None:
    table = make_table(TEXTS + [odd])
    step = build_features().fit(table)
    matrix = step.transform(make_table([odd]))
    assert matrix.shape[0] == 1
    assert np.isfinite(dense(matrix)).all()


def test_emoji_only_text_has_emoji_count_and_no_words() -> None:
    table = make_table(TEXTS + ["😀😀😀"])
    step = build_features().fit(table)
    row = dense(step.transform(make_table(["😀😀😀"])))[0]
    names = list(step.get_feature_names_out())
    assert row[names.index("simple__emoji_count")] == pytest.approx(math.log1p(3))
    word_columns = [i for i, n in enumerate(names) if n.startswith("words__")]
    assert not row[word_columns].any()


def test_training_on_only_empty_or_emoji_text_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="empty vocabulary"):
        build_features().fit(make_table(["", "😀", "   "]))


# --- Simple features: hand-checked values ---------------------------------------------


def test_simple_feature_values_by_hand() -> None:
    table = select_inputs(make_table(["ABC def?", "see www.example.com 😀😀", ""]))
    table["is_mixed_language"] = [1.0, 0.0, 0.0]
    values = simple_features(table)
    assert values.shape == (3, len(SIMPLE_FEATURE_NAMES))
    first = dict(zip(SIMPLE_FEATURE_NAMES, values[0]))
    assert first["text_length"] == pytest.approx(math.log1p(8))
    assert first["has_question_mark"] == 1.0
    assert first["has_link"] == 0.0
    assert first["capital_share"] == pytest.approx(0.5)
    assert first["emoji_count"] == 0.0
    assert first["is_mixed_language"] == 1.0
    second = dict(zip(SIMPLE_FEATURE_NAMES, values[1]))
    assert second["has_link"] == 1.0
    assert second["emoji_count"] == pytest.approx(math.log1p(2))
    assert values[2].tolist() == [0.0] * len(SIMPLE_FEATURE_NAMES)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("watch http://x.co now", True),
        ("go to www.site.in", True),
        ("buy at foo.com", True),
        ("Great video.In the next part", False),
        ("no link here", False),
    ],
)
def test_has_link(text: str, expected: bool) -> None:
    assert has_link(text) is expected


def test_capital_share_edge_cases() -> None:
    assert capital_share("") == 0.0
    assert capital_share("123 😀") == 0.0
    assert capital_share("WOW") == 1.0
    assert capital_share("बहुत अच्छा WOW") == 1.0  # Devanagari has no capitals, so it is left out


def test_count_emoji() -> None:
    assert count_emoji("no emoji") == 0
    assert count_emoji("🔥🔥 ❤ ⭐") == 4


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, 1.0),
        (False, 0.0),
        (np.bool_(True), 1.0),
        ("True", 1.0),
        ("false", 0.0),
        ("False", 0.0),
        (1, 1.0),
        (0, 0.0),
        (None, 0.0),
        (float("nan"), 0.0),
    ],
)
def test_mixed_language_flag_is_read_correctly(value: object, expected: float) -> None:
    assert to_flag(value) == expected


# --- No leakage: vectorisers learn only from the training rows ----------------------------


def test_vectorisers_learn_nothing_from_transformed_rows() -> None:
    train = make_table()
    test = make_table(["zzqx only in the test rows", "another zzqx comment"])
    step = build_features().fit(train)
    words_before = dict(vocabulary(step, "words"))
    chars_before = dict(vocabulary(step, "chars"))
    idf_before = step.named_steps["columns"].named_transformers_["words"].idf_.copy()

    step.transform(test)

    assert "zzqx" not in vocabulary(step, "words")
    assert not any("zzq" in piece for piece in vocabulary(step, "chars"))
    assert vocabulary(step, "words") == words_before
    assert vocabulary(step, "chars") == chars_before
    assert np.array_equal(step.named_steps["columns"].named_transformers_["words"].idf_, idf_before)


def test_each_cross_validation_fold_learns_only_its_training_rows() -> None:
    # Every comment gets its own marker word, so we can see which rows each fold learned from.
    texts = [f"{text} marker{i}" for i, text in enumerate(TEXTS)]
    table = make_table(texts)
    y = labels(len(table))
    model = Pipeline(
        [
            ("features", build_features()),
            ("model", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )
    result = cross_validate(
        model,
        table,
        y,
        cv=KFold(n_splits=3, shuffle=True, random_state=0),
        return_estimator=True,
        return_indices=True,
        scoring="accuracy",
    )
    folds = zip(result["estimator"], result["indices"]["train"], result["indices"]["test"])
    for fitted, train_rows, test_rows in folds:
        vocab = vocabulary(fitted.named_steps["features"], "words")
        for i in train_rows:
            assert f"marker{i}" in vocab
        for i in test_rows:
            assert f"marker{i}" not in vocab
        # The fold's features match a fresh fit on that fold's training rows alone.
        alone = build_features().fit(table.iloc[train_rows])
        assert vocabulary(alone, "words") == vocab


# --- Forbidden columns are never used -----------------------------------------------------


def test_identifying_columns_do_not_change_features() -> None:
    table = make_table()
    scrambled = table.copy()
    scrambled["comment_id"] = [f"other{i}" for i in range(len(table))]
    scrambled["video_id"] = "v999"
    scrambled["video_title"] = "A completely different title"
    scrambled["published_at"] = pd.Timestamp("2030-06-01")
    scrambled["like_count"] = 1_000_000
    scrambled["is_spam_flag"] = True
    a = dense(build_features().fit_transform(table))
    b = dense(build_features().fit_transform(scrambled))
    assert np.array_equal(a, b)


def test_feature_names_come_only_from_text_and_flag() -> None:
    step = build_features().fit(make_table())
    names = list(step.get_feature_names_out())
    assert all(n.startswith(("words__", "chars__", "simple__")) for n in names)
    simple = [n.removeprefix("simple__") for n in names if n.startswith("simple__")]
    assert simple == SIMPLE_FEATURE_NAMES


@pytest.mark.parametrize("missing", ["text", "is_mixed_language"])
def test_missing_required_column_raises_clear_error(missing: str) -> None:
    table = make_table().drop(columns=[missing])
    with pytest.raises(FeatureError, match=missing):
        build_features().fit(table)


def test_non_dataframe_input_is_rejected() -> None:
    with pytest.raises(FeatureError, match="DataFrame"):
        build_features().fit(["just", "a", "list"])


# --- Project rules -----------------------------------------------------------------------


def test_no_group_names_typed_in_features_module() -> None:
    tree = ast.parse(inspect.getsource(features))
    strings = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert strings.isdisjoint(GROUPS)


def test_fitted_step_survives_save_and_reload() -> None:
    table = make_table()
    step = build_features().fit(table)
    reloaded = pickle.loads(pickle.dumps(step))
    assert np.array_equal(dense(step.transform(table)), dense(reloaded.transform(table)))


def test_plugs_into_pipeline_and_predicts_only_known_groups() -> None:
    table = make_table()
    model = Pipeline(
        [
            ("features", build_features()),
            ("model", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )
    model.fit(table, labels(len(table)))
    predictions = model.predict(table)
    assert len(predictions) == len(table)
    assert set(predictions) <= set(GROUPS)


def test_features_print_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    table = make_table()
    step = build_features().fit(table)
    step.transform(table)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
