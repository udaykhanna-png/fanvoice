"""Tests for backend/ml/train.py.

Tiny made-up comments only. Files are written only under pytest's tmp_path. No Ollama, no
network. Logistic regression and XGBoost are really trained, on about 84 fake comments.
"""

import ast
import hashlib
import inspect
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.groups import GROUPS
from backend.ml import train as train_module
from backend.ml.train import (
    GRIDS,
    MODELS,
    SEED,
    EncodedXGB,
    TrainError,
    build_model,
    join_labels,
    load_labels,
    make_folds,
    train,
    write_oof,
)

TEMPLATES = [
    "great video love it thanks",
    "how does this work why",
    "please make a video on next",
    "audio is bad too slow",
    "you should add timestamps",
    "check my channel www.spam.com free",
    "hmm ok",
]
FILLERS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]

# Small grids keep the tests fast. One test runs the real GRIDS.
SMALL_GRIDS = {
    "logreg": {"model__C": [1.0, 10.0]},
    "xgboost": {"model__n_estimators": [10, 20]},
}
N_SPLITS = 3


def make_comments(per_class: tuple[int, ...] = (12,) * 7, n_videos: int = 12):
    """Fake collector table and its hand labels. Every text holds a unique marker word."""
    rows, labels = [], []
    index = 0
    for k, count in enumerate(per_class):
        for i in range(count):
            filler = FILLERS[(index * 7 + i) % len(FILLERS)]
            rows.append(
                {
                    "comment_id": f"c{index:03d}",
                    "video_id": f"v{index % n_videos:02d}",
                    "text": f"{TEMPLATES[k]} {filler} mk{index:03d}",
                    "is_mixed_language": False,
                }
            )
            labels.append(GROUPS[k])
            index += 1
    return pd.DataFrame(rows), labels


def write_labels(data_dir: Path, comments: pd.DataFrame, labels: list[str], name: str = "labels.csv") -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / name
    pd.DataFrame(
        {
            "comment_id": comments["comment_id"],
            "label_a": labels,
            "label_b": labels,
            "label": labels,
            "notes": "",
        }
    ).to_csv(path, index=False)
    return path


def run_train(tmp_path: Path, comments=None, labels=None, **kwargs):
    """Write the labels file in tmp_path/data and train with small grids, saving nothing by default."""
    if comments is None:
        comments, labels = make_comments()
    data_dir = tmp_path / "data"
    labels_path = write_labels(data_dir, comments, labels)
    options = {
        "synthetic": True,
        "data_dir": data_dir,
        "n_splits": N_SPLITS,
        "grids": SMALL_GRIDS,
        "save_models": False,
    }
    options.update(kwargs)
    return train(comments, labels_path, **options)


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """One full run that saves models and records every _fit_fold call."""
    base = tmp_path_factory.mktemp("full_run")
    comments, labels = make_comments()
    calls = []
    original = train_module._fit_fold

    def spy(name, train_rows, seed=SEED, grid=None):
        fitted, info = original(name, train_rows, seed, grid)
        calls.append({"name": name, "ids": set(train_rows["comment_id"]), "fitted": fitted})
        return fitted, info

    patch = pytest.MonkeyPatch()
    patch.setattr(train_module, "_fit_fold", spy)
    try:
        result = run_train(base, comments, labels, save_models=True, models_dir=base / "models")
    finally:
        patch.undo()
    return {"result": result, "calls": calls, "comments": comments, "labels": labels, "base": base}


# --- Both models train and predict ---------------------------------------------------------


def test_both_models_give_one_out_of_fold_prediction_per_comment(full_run) -> None:
    predictions = full_run["result"].predictions
    ids = set(full_run["comments"]["comment_id"])
    assert list(predictions.columns) == ["comment_id", "group", "model"]
    assert set(predictions["model"]) == set(MODELS)
    for name in MODELS:
        own = predictions[predictions["model"] == name]
        assert len(own) == len(ids)
        assert set(own["comment_id"]) == ids


def test_every_prediction_is_one_of_the_7_groups(full_run) -> None:
    assert full_run["result"].predictions["group"].isin(GROUPS).all()


def test_models_learn_something_on_clear_fake_data(full_run) -> None:
    # A very loose sanity check, not a score: far better than chance (1 in 7).
    truth = dict(zip(full_run["comments"]["comment_id"], full_run["labels"]))
    for name in MODELS:
        own = full_run["result"].predictions.query("model == @name")
        correct = np.mean([truth[i] == g for i, g in zip(own["comment_id"], own["group"])])
        assert correct > 0.5


# --- Reproducible ---------------------------------------------------------------------------


def test_same_seed_gives_identical_predictions(tmp_path: Path) -> None:
    first = run_train(tmp_path / "a")
    second = run_train(tmp_path / "b")
    pd.testing.assert_frame_equal(first.predictions, second.predictions)
    pd.testing.assert_frame_equal(first.folds, second.folds)


def test_row_order_of_the_inputs_does_not_change_the_result(tmp_path: Path) -> None:
    comments, labels = make_comments()
    order = np.random.default_rng(1).permutation(len(comments))
    first = run_train(tmp_path / "a", comments, labels)
    second = run_train(
        tmp_path / "b",
        comments.iloc[order].reset_index(drop=True),
        [labels[i] for i in order],
    )
    pd.testing.assert_frame_equal(first.predictions, second.predictions)


def test_folds_change_with_the_seed_and_repeat_with_the_same_seed() -> None:
    comments, labels = make_comments()
    table = comments.assign(label=labels)
    same_a, same_b = make_folds(table, 3, 1), make_folds(table, 3, 1)
    other = make_folds(table, 3, 2)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(same_a.splits, same_b.splits))
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(same_a.splits, other.splits))


# --- No leakage: no comment is scored by a model that trained on it ------------------------


def test_no_comment_is_scored_by_a_model_trained_on_it(full_run) -> None:
    folds = full_run["result"].folds
    all_ids = set(folds["comment_id"])
    calls = full_run["calls"]
    fold_calls = calls[: len(MODELS) * N_SPLITS]
    assert len(calls) == len(MODELS) * N_SPLITS + len(MODELS)  # plus one final fit per model
    for position, call in enumerate(fold_calls):
        number = position % N_SPLITS + 1
        assert call["name"] == MODELS[position // N_SPLITS]
        test_ids = set(folds.loc[folds["fold"] == number, "comment_id"])
        assert call["ids"].isdisjoint(test_ids)
        assert call["ids"] | test_ids == all_ids


def test_every_comment_is_in_exactly_one_test_fold(full_run) -> None:
    folds = full_run["result"].folds
    assert folds["comment_id"].is_unique
    assert set(folds["fold"]) == set(range(1, N_SPLITS + 1))


def test_both_models_use_identical_folds(full_run) -> None:
    fold_calls = full_run["calls"][: len(MODELS) * N_SPLITS]
    first, second = fold_calls[:N_SPLITS], fold_calls[N_SPLITS:]
    for a, b in zip(first, second):
        assert a["ids"] == b["ids"]


def test_each_fold_learns_its_vocabulary_from_training_rows_only(full_run) -> None:
    folds = full_run["result"].folds
    fold_calls = full_run["calls"][: len(MODELS) * N_SPLITS]
    index = {cid: int(cid[1:]) for cid in folds["comment_id"]}
    for position, call in enumerate(fold_calls):
        number = position % N_SPLITS + 1
        columns = call["fitted"].named_steps["features"].named_steps["columns"]
        vocabulary = columns.named_transformers_["words"].vocabulary_
        test_ids = set(folds.loc[folds["fold"] == number, "comment_id"])
        for cid in call["ids"]:
            assert f"mk{index[cid]:03d}" in vocabulary
        for cid in test_ids:
            assert f"mk{index[cid]:03d}" not in vocabulary


def test_final_models_are_fitted_on_every_labelled_comment(full_run) -> None:
    finals = full_run["calls"][len(MODELS) * N_SPLITS :]
    all_ids = set(full_run["comments"]["comment_id"])
    assert [call["name"] for call in finals] == list(MODELS)
    assert all(call["ids"] == all_ids for call in finals)


# --- Folds: grouped by video, small groups, edge cases --------------------------------------


def videos_in(folds: pd.DataFrame, comments: pd.DataFrame, number: int, test: bool) -> set[str]:
    in_test = (folds["fold"] == number).to_numpy()
    chosen = in_test if test else ~in_test
    return set(comments.set_index("comment_id").loc[folds.loc[chosen, "comment_id"], "video_id"])


def test_folds_are_grouped_by_video_when_there_are_enough_videos(tmp_path: Path) -> None:
    comments, labels = make_comments(n_videos=12)
    result = run_train(tmp_path, comments, labels)
    assert result.strategy == "grouped_by_video"
    for number in range(1, N_SPLITS + 1):
        assert videos_in(result.folds, comments, number, True).isdisjoint(
            videos_in(result.folds, comments, number, False)
        )


@pytest.mark.parametrize("n_videos", [1, 3])
def test_few_videos_fall_back_to_stratified_folds_with_a_warning(tmp_path: Path, n_videos: int) -> None:
    comments, labels = make_comments(n_videos=n_videos)
    result = run_train(tmp_path, comments, labels)
    assert result.strategy == "stratified"
    assert any("not grouped by video" in note for note in result.warnings)
    assert len(result.predictions) == 2 * len(comments)


def test_missing_video_id_column_falls_back_to_stratified(tmp_path: Path) -> None:
    comments, labels = make_comments()
    result = run_train(tmp_path, comments.drop(columns="video_id"), labels)
    assert result.strategy == "stratified"


def test_comments_without_video_id_are_reported_and_still_used(tmp_path: Path) -> None:
    comments, labels = make_comments()
    comments.loc[:2, "video_id"] = ""
    result = run_train(tmp_path, comments, labels)
    assert result.strategy == "grouped_by_video"
    assert any("no video_id" in note for note in result.warnings)
    assert len(result.folds) == len(comments)


def test_a_tiny_group_is_warned_about_not_dropped(tmp_path: Path) -> None:
    per_class = (12, 12, 12, 12, 12, 12, 2)
    comments, labels = make_comments(per_class)
    result = run_train(tmp_path, comments, labels)
    last = GROUPS[-1]
    assert result.class_counts[last] == 2
    assert any(last in note and "too few examples" in note for note in result.warnings)
    assert any(last in note and "fewer than 3 folds" in note for note in result.warnings)
    assert len(result.predictions) == 2 * len(comments)


def test_a_group_with_no_labels_is_listed(tmp_path: Path) -> None:
    comments, labels = make_comments((12, 12, 12, 12, 12, 12, 0))
    result = run_train(tmp_path, comments, labels)
    assert any(GROUPS[-1] in note and "no labelled examples" in note for note in result.warnings)
    assert GROUPS[-1] not in set(result.predictions["group"])


def test_too_few_comments_for_the_folds_gives_a_clear_error() -> None:
    comments, labels = make_comments((1, 1, 0, 0, 0, 0, 0))
    with pytest.raises(TrainError, match="fewer than the 3 folds"):
        make_folds(comments.assign(label=labels), 3)


def test_a_single_group_gives_a_clear_error() -> None:
    comments, labels = make_comments((20, 0, 0, 0, 0, 0, 0))
    with pytest.raises(TrainError, match="only one group"):
        make_folds(comments.assign(label=labels), 3)


@pytest.mark.parametrize("bad", [1, 0, True, 2.5])
def test_bad_number_of_folds_is_rejected(bad: object) -> None:
    comments, labels = make_comments()
    with pytest.raises(TrainError, match="number of folds"):
        make_folds(comments.assign(label=labels), bad)  # type: ignore[arg-type]


def test_empty_and_emoji_only_text_still_trains(tmp_path: Path) -> None:
    comments, labels = make_comments()
    comments.loc[0, "text"] = ""
    comments.loc[1, "text"] = "🔥🔥"
    comments.loc[2, "text"] = None
    result = run_train(tmp_path, comments, labels)
    assert result.info["empty_text"] >= 2
    assert len(result.predictions) == 2 * len(comments)


def test_all_empty_training_text_gives_a_clear_error() -> None:
    table = pd.DataFrame(
        {
            "comment_id": [f"c{i}" for i in range(12)],
            "video_id": "v",
            "text": ["🔥"] * 12,
            "is_mixed_language": False,
            "label": [GROUPS[i % 2] for i in range(12)],
        }
    )
    with pytest.raises(TrainError, match="empty or emoji-only"):
        train_module._fit_fold("logreg", table, grid={})


def test_tuning_is_skipped_with_a_note_when_inner_folds_are_impossible() -> None:
    comments, labels = make_comments((2, 2, 0, 0, 0, 0, 0))
    table = comments.assign(label=labels)
    fitted, info = train_module._fit_fold("logreg", table, grid=SMALL_GRIDS["logreg"])
    assert info["tuned"] is False and "Tuning skipped" in info["note"]
    assert set(fitted.predict(table[["comment_id", "text", "is_mixed_language"]])) <= set(GROUPS)


# --- Tuning ----------------------------------------------------------------------------------


def test_default_grids_run_and_choose_values_from_the_grid(tmp_path: Path) -> None:
    result = run_train(tmp_path, grids=None)
    assert len(result.fold_params) == len(MODELS) * N_SPLITS
    for entry in result.fold_params:
        assert entry["tuned"] is True
        assert set(entry["params"]) == set(GRIDS[entry["model"]])
        for key, value in entry["params"].items():
            allowed = [list(v) if isinstance(v, tuple) else v for v in GRIDS[entry["model"]][key]]
            assert value in allowed


def test_the_grids_are_small() -> None:
    for grid in GRIDS.values():
        assert int(np.prod([len(values) for values in grid.values()])) <= 8


# --- Class weights and the XGBoost wrapper ---------------------------------------------------


def test_logistic_regression_uses_balanced_class_weights() -> None:
    assert build_model("logreg").named_steps["model"].class_weight == "balanced"


def test_unknown_model_name_is_rejected() -> None:
    with pytest.raises(TrainError, match="Unknown model"):
        build_model("svm")


def test_xgboost_sample_weights_are_balanced_and_use_only_the_rows_it_is_given(monkeypatch) -> None:
    seen = {}

    def fake_fit(self, X, y, sample_weight=None, **kwargs):
        seen["y"], seen["weights"] = np.asarray(y), np.asarray(sample_weight)
        return self

    monkeypatch.setattr(train_module.XGBClassifier, "fit", fake_fit)
    y = np.array([GROUPS[0]] * 9 + [GROUPS[1]] * 3)
    EncodedXGB().fit(np.zeros((12, 2)), y)
    majority = seen["weights"][seen["y"] == 0][0]
    minority = seen["weights"][seen["y"] == 1][0]
    assert minority == pytest.approx(12 / (2 * 3))
    assert majority == pytest.approx(12 / (2 * 9))
    assert minority > majority


def test_xgboost_wrapper_copes_with_a_group_missing_from_the_training_rows() -> None:
    rng = np.random.default_rng(0)
    X = rng.random((30, 4))
    y = np.array([GROUPS[0], GROUPS[2]] * 15)  # groups 1, 3.. never seen
    model = EncodedXGB(n_estimators=5).fit(X, y)
    assert list(model.classes_) == sorted([GROUPS[0], GROUPS[2]])
    assert set(model.predict(X)) <= set(model.classes_)
    assert model.predict_proba(X).shape == (30, 2)


def test_xgboost_wrapper_needs_two_groups() -> None:
    with pytest.raises(TrainError, match="at least 2 groups"):
        EncodedXGB().fit(np.zeros((4, 2)), np.array([GROUPS[0]] * 4))


# --- Labels: missing and bad labels are reported, not ignored --------------------------------


def labels_with(comments: pd.DataFrame, labels: list[str], edit) -> pd.DataFrame:
    frame = pd.DataFrame({"comment_id": comments["comment_id"], "label": labels})
    return edit(frame)


def test_a_missing_label_is_reported_by_id_not_text() -> None:
    comments, labels = make_comments()
    frame = labels_with(comments, labels, lambda f: f.assign(label=f["label"].mask(f.index == 5, "")))
    with pytest.raises(TrainError) as error:
        join_labels(comments, frame)
    message = str(error.value)
    assert "blank_label" in message and "c005" in message
    assert "mk005" not in message and TEMPLATES[0] not in message


def test_a_misspelt_label_is_reported() -> None:
    comments, labels = make_comments()
    frame = labels_with(comments, labels, lambda f: f.assign(label=f["label"].mask(f.index == 7, "Praise")))
    with pytest.raises(TrainError, match="invalid_label.*c007"):
        join_labels(comments, frame)


def test_duplicate_and_orphan_label_ids_are_reported() -> None:
    comments, labels = make_comments()
    frame = labels_with(
        comments,
        labels,
        lambda f: pd.concat(
            [f, f.iloc[[0]], pd.DataFrame({"comment_id": ["zzz"], "label": [GROUPS[0]]})],
            ignore_index=True,
        ),
    )
    with pytest.raises(TrainError) as error:
        join_labels(comments, frame)
    assert "duplicate_comment_id" in str(error.value) and "label_without_comment" in str(error.value)


def test_allow_incomplete_leaves_bad_rows_out_and_still_reports_them() -> None:
    comments, labels = make_comments()
    frame = labels_with(comments, labels, lambda f: f.assign(label=f["label"].mask(f.index == 5, "")))
    table, report = join_labels(comments, frame, allow_incomplete=True)
    assert len(table) == len(comments) - 1 and "c005" not in set(table["comment_id"])
    assert report["problems"]["blank_label"] == ["c005"]


def test_comments_without_a_label_row_are_counted_not_an_error() -> None:
    comments, labels = make_comments()
    frame = labels_with(comments, labels, lambda f: f.iloc[:60])
    table, report = join_labels(comments, frame)
    assert len(table) == 60
    assert report["comments_without_label"] == len(comments) - 60


def test_full_run_with_bad_labels_stops_by_default_and_reports_when_allowed(tmp_path: Path) -> None:
    comments, labels = make_comments()
    labels[3] = "not a group"
    with pytest.raises(TrainError, match="invalid_label"):
        run_train(tmp_path / "strict", comments, labels)
    result = run_train(tmp_path / "lenient", comments, labels, allow_incomplete=True)
    assert result.problems["invalid_label"] == ["c003"]
    assert "c003" not in set(result.predictions["comment_id"])
    assert result.info["training_comments"] == len(comments) - 1


def test_duplicate_comment_ids_in_the_comment_table_are_rejected() -> None:
    comments, labels = make_comments()
    doubled = pd.concat([comments, comments.iloc[[0]]], ignore_index=True)
    with pytest.raises(TrainError, match="duplicate comment_id"):
        join_labels(doubled, pd.DataFrame({"comment_id": comments["comment_id"], "label": labels}))


def test_comment_table_without_text_is_rejected() -> None:
    comments, labels = make_comments()
    with pytest.raises(TrainError, match="missing column"):
        join_labels(comments.drop(columns="text"), pd.DataFrame({"comment_id": [], "label": []}))


# --- Reading the labels file ----------------------------------------------------------------


def test_missing_label_column_names_the_file_and_column(tmp_path: Path) -> None:
    comments, labels = make_comments()
    path = tmp_path / "data" / "labels.csv"
    path.parent.mkdir()
    pd.DataFrame({"comment_id": comments["comment_id"], "label_a": labels}).to_csv(path, index=False)
    with pytest.raises(TrainError, match=r"labels\.csv.*'label'"):
        load_labels(path, tmp_path / "data")


def test_wrong_file_type_missing_file_and_outside_data_are_rejected(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "labels.txt").write_text("x")
    with pytest.raises(TrainError, match="unsupported file type"):
        load_labels(data / "labels.txt", data)
    with pytest.raises(TrainError, match="not found"):
        load_labels(data / "nope.csv", data)
    outside = tmp_path / "elsewhere.csv"
    outside.write_text("comment_id,label\n")
    with pytest.raises(TrainError, match="inside the data folder"):
        load_labels(outside, data)


def test_excel_labels_read_the_same_as_csv(tmp_path: Path) -> None:
    comments, labels = make_comments()
    data = tmp_path / "data"
    csv_path = write_labels(data, comments, labels)
    xlsx_path = data / "labels.xlsx"
    pd.read_csv(csv_path, dtype=str, keep_default_na=False).to_excel(xlsx_path, index=False)
    pd.testing.assert_frame_equal(load_labels(csv_path, data), load_labels(xlsx_path, data))


def test_an_empty_or_damaged_labels_file_gives_a_clear_error(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "labels.csv").write_text("")
    with pytest.raises(TrainError, match="could not be read"):
        load_labels(data / "labels.csv", data)
    (data / "labels.xlsx").write_text("not a zip file")
    with pytest.raises(TrainError, match="could not be read"):
        load_labels(data / "labels.xlsx", data)


def test_the_labels_file_is_never_changed(tmp_path: Path) -> None:
    comments, labels = make_comments()
    data = tmp_path / "data"
    path = write_labels(data, comments, labels)
    before = (path.read_bytes(), path.stat().st_mtime_ns, sorted(p.name for p in data.iterdir()))
    train(
        comments, path, synthetic=True, data_dir=data, n_splits=N_SPLITS, grids=SMALL_GRIDS,
        save_models=True, models_dir=tmp_path / "models",
    )
    after = (path.read_bytes(), path.stat().st_mtime_ns, sorted(p.name for p in data.iterdir()))
    assert before == after


# --- Never train on intended.csv ------------------------------------------------------------


def write_intended(data_dir: Path, comments: pd.DataFrame, labels: list[str], where: str) -> Path:
    path = data_dir / where
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"comment_id": comments["comment_id"], "intended_group": labels, "topic": ""}
    ).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("where", ["synth/intended.csv", "renamed_copy.csv"])
def test_intended_groups_are_refused_without_the_smoke_test_flag(tmp_path: Path, where: str) -> None:
    comments, labels = make_comments()
    data = tmp_path / "data"
    path = write_intended(data, comments, labels, where)
    with pytest.raises(TrainError, match="intended groups"):
        train(comments, path, synthetic=True, data_dir=data, n_splits=N_SPLITS, grids=SMALL_GRIDS)


def test_smoke_test_runs_is_marked_and_saves_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(train_module, "MODELS_DIR", tmp_path / "default_models")
    comments, labels = make_comments()
    data = tmp_path / "data"
    path = write_intended(data, comments, labels, "synth/intended.csv")
    result = train(
        comments, path, synthetic=True, data_dir=data, n_splits=N_SPLITS,
        grids=SMALL_GRIDS, smoke_test=True, save_models=True,
    )
    assert result.smoke_test is True
    assert result.summary().startswith("SMOKE TEST")
    assert result.saved == {}
    assert not (tmp_path / "default_models").exists()
    with pytest.raises(TrainError, match="smoke test"):
        write_oof(result, tmp_path / "oof.csv")
    assert not (tmp_path / "oof.csv").exists()


# --- Saved models and their metadata --------------------------------------------------------


def test_models_and_metadata_are_saved(full_run) -> None:
    result, base = full_run["result"], full_run["base"]
    labels_bytes = (base / "data" / "labels.csv").read_bytes()
    for name in MODELS:
        model_path, meta_path = result.saved[f"{name}_model"], result.saved[f"{name}_metadata"]
        assert model_path.parent == base / "models" and model_path.is_file() and meta_path.is_file()
        meta = json.loads(meta_path.read_text())
        assert meta["model"] == name
        assert meta["n_training_comments"] == len(full_run["comments"])
        assert meta["labels_file_sha256"] == hashlib.sha256(labels_bytes).hexdigest()
        assert meta["model_file_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
        assert len(meta["training_table_sha256"]) == 64
        assert meta["seed"] == SEED and meta["synthetic"] is True
        assert meta["grid"] == json.loads(json.dumps(SMALL_GRIDS[name]))
        assert set(meta["classes"]) <= set(GROUPS)
        assert {"python", "scikit-learn", "xgboost", "numpy", "pandas", "scipy", "joblib"} <= set(meta["versions"])
        datetime.fromisoformat(meta["trained_at"])
        assert not list((base / "models").glob("*.tmp"))


def test_metadata_holds_no_comment_text_and_no_full_paths(full_run) -> None:
    for name in MODELS:
        text = full_run["result"].saved[f"{name}_metadata"].read_text()
        assert TEMPLATES[0] not in text and "mk000" not in text
        assert str(full_run["base"]) not in text


def test_a_saved_model_reloads_and_predicts_the_same(full_run) -> None:
    table = full_run["comments"][["comment_id", "text", "is_mixed_language"]]
    finals = {call["name"]: call["fitted"] for call in full_run["calls"][len(MODELS) * N_SPLITS :]}
    for name in MODELS:
        reloaded = joblib.load(full_run["result"].saved[f"{name}_model"])
        assert list(reloaded.predict(table)) == list(finals[name].predict(table))


def test_same_data_gives_the_same_model_and_metadata(tmp_path: Path) -> None:
    comments, labels = make_comments()
    one = run_train(tmp_path / "a", comments, labels, save_models=True, models_dir=tmp_path / "a" / "m")
    two = run_train(tmp_path / "b", comments, labels, save_models=True, models_dir=tmp_path / "b" / "m")
    table = comments[["comment_id", "text", "is_mixed_language"]]
    for name in MODELS:
        meta_one = json.loads(one.saved[f"{name}_metadata"].read_text())
        meta_two = json.loads(two.saved[f"{name}_metadata"].read_text())
        for key in ("trained_at", "model_file_sha256"):
            del meta_one[key], meta_two[key]
        assert meta_one == meta_two
        a, b = joblib.load(one.saved[f"{name}_model"]), joblib.load(two.saved[f"{name}_model"])
        assert list(a.predict(table)) == list(b.predict(table))
        assert np.allclose(a.predict_proba(table), b.predict_proba(table))


def test_different_data_gives_a_different_training_hash(tmp_path: Path) -> None:
    comments, labels = make_comments()
    changed = list(labels)
    changed[0], changed[-1] = changed[-1], changed[0]
    one = run_train(tmp_path / "a", comments, labels, save_models=True, models_dir=tmp_path / "a" / "m")
    two = run_train(tmp_path / "b", comments, changed, save_models=True, models_dir=tmp_path / "b" / "m")
    key = "logreg_metadata"
    assert (
        json.loads(one.saved[key].read_text())["training_table_sha256"]
        != json.loads(two.saved[key].read_text())["training_table_sha256"]
    )


def test_default_models_folder_is_only_used_when_no_folder_is_given(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(train_module, "MODELS_DIR", tmp_path / "default_models")
    run_train(tmp_path / "a", save_models=True, models_dir=tmp_path / "a" / "m")
    assert not (tmp_path / "default_models").exists()


# --- Output file, summary, safety ------------------------------------------------------------


def test_write_oof_writes_the_three_columns(tmp_path: Path, full_run) -> None:
    path = write_oof(full_run["result"], tmp_path / "oof.csv")
    frame = pd.read_csv(path)
    assert list(frame.columns) == ["comment_id", "group", "model"]
    assert len(frame) == 2 * len(full_run["comments"])
    assert not list(tmp_path.glob("*.tmp"))


def test_write_oof_also_writes_metadata_for_score_py(tmp_path: Path, full_run) -> None:
    path = write_oof(full_run["result"], tmp_path / "oof.csv")
    meta = json.loads(path.with_suffix(".json").read_text())
    labels_bytes = (full_run["base"] / "data" / "labels.csv").read_bytes()
    assert meta["labels_file_sha256"] == hashlib.sha256(labels_bytes).hexdigest()
    assert meta["labels_file"] == "labels.csv"
    assert meta["n_comments"] == len(full_run["comments"])
    assert meta["synthetic"] is True and meta["models"] == list(MODELS)
    assert meta["n_splits"] == N_SPLITS and meta["seed"] == SEED
    assert sorted(p.name for p in tmp_path.iterdir()) == ["oof.csv", "oof.json"]


def test_summary_marks_synthetic_data_and_has_no_scores_or_text(full_run) -> None:
    summary = full_run["result"].summary()
    assert "SYNTHETIC DATA" in summary
    assert "mk000" not in summary and TEMPLATES[0] not in summary
    for word in ("accuracy", "f1", "precision"):
        assert word not in summary.lower()


def test_synthetic_must_be_stated_explicitly(tmp_path: Path) -> None:
    comments, labels = make_comments()
    path = write_labels(tmp_path / "data", comments, labels)
    with pytest.raises(TrainError, match="synthetic"):
        train(comments, path, synthetic="yes", data_dir=tmp_path / "data")  # type: ignore[arg-type]


def test_nothing_is_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_train(tmp_path)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_no_group_names_typed_in_the_module() -> None:
    tree = ast.parse(inspect.getsource(train_module))
    strings = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert strings.isdisjoint(GROUPS)


def test_command_line_errors_are_clear(capsys: pytest.CaptureFixture[str]) -> None:
    assert train_module.main(["--comments", "nope.csv", "--synthetic"]) == 1
    assert "Error" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        train_module.main(["--comments", "x.csv", "--synthetic", "--real"])
    with pytest.raises(SystemExit):
        train_module.main(["--comments", "x.csv"])
