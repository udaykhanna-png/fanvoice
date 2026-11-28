"""Tests for backend/ml/predict.py.

A tiny real model is trained once on about 84 fake comments (via backend/ml/train.py) into
pytest's tmp folder. Files are written only under tmp_path. No Ollama, no network.
"""

import ast
import inspect
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from backend import counts, sorter
from backend.groups import GROUPS
from backend.ml import predict as predict_module
from backend.ml.predict import (
    RESULT_COLUMNS,
    PredictError,
    class_probabilities,
    load_model,
    predict_comments,
)
from backend.ml.train import MODELS
from tests.test_train import TEMPLATES, make_comments, run_train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    base = tmp_path_factory.mktemp("trained")
    comments, labels = make_comments()
    run_train(base, comments, labels, save_models=True, models_dir=base / "models")
    return {"comments": comments, "models_dir": base / "models"}


@pytest.fixture
def models_copy(trained, tmp_path: Path) -> Path:
    """A private copy of the saved models that a test may damage."""
    target = tmp_path / "models"
    shutil.copytree(trained["models_dir"], target)
    return target


def edit_meta(folder: Path, name: str, **changes: object) -> None:
    path = folder / f"{name}.json"
    meta = json.loads(path.read_text())
    meta.update(changes)
    path.write_text(json.dumps(meta))


def rehash(folder: Path, name: str) -> None:
    import hashlib

    digest = hashlib.sha256((folder / f"{name}.joblib").read_bytes()).hexdigest()
    edit_meta(folder, name, model_file_sha256=digest)


def read_results(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# --- A saved model reloads and gives the same predictions -----------------------------------


@pytest.mark.parametrize("name", MODELS)
def test_saved_model_reloads_and_predicts_the_same(trained, name: str) -> None:
    table = predict_module._inputs(trained["comments"])
    first = load_model(name, trained["models_dir"])
    second = load_model(name, trained["models_dir"])
    direct = joblib.load(trained["models_dir"] / f"{name}.joblib")
    assert list(first.pipeline.predict(table)) == list(second.pipeline.predict(table))
    assert list(first.pipeline.predict(table)) == list(direct.predict(table))


@pytest.mark.parametrize("name", MODELS)
def test_predictions_are_saved_in_the_results_format(trained, tmp_path: Path, name: str) -> None:
    comments = trained["comments"]
    path = tmp_path / "results.csv"
    groups = predict_comments(comments, name, models_dir=trained["models_dir"], results_path=path)
    saved = read_results(path)
    assert list(saved.columns) == RESULT_COLUMNS
    assert len(saved) == len(comments) and saved["comment_id"].is_unique
    assert set(saved["model"]) == {name}
    assert saved["group"].isin(GROUPS).all() and groups.isin(GROUPS).all()
    assert list(groups.index) == list(comments.index)
    assert dict(zip(saved["comment_id"], saved["group"])) == dict(zip(comments["comment_id"], groups))
    assert set(saved["is_mixed_language"]) <= {"True", "False"}


def test_other_models_rows_are_not_touched(trained, tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    gemma = "comment_id,group,is_mixed_language,model\nc000,praise,False,gemma4:e4b\n"
    path.write_text(gemma)
    predict_comments(trained["comments"], "logreg", models_dir=trained["models_dir"], results_path=path)
    saved = read_results(path)
    assert path.read_text().startswith(gemma)
    assert (saved["model"] == "gemma4:e4b").sum() == 1
    assert (saved["model"] == "logreg").sum() == len(trained["comments"])


def test_both_models_can_share_one_results_file(trained, tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    for name in MODELS:
        predict_comments(trained["comments"], name, models_dir=trained["models_dir"], results_path=path)
    saved = read_results(path)
    assert saved.groupby("model").size().to_dict() == {name: len(trained["comments"]) for name in MODELS}


# --- Already predicted comments are not predicted again ------------------------------------


def spy_on_predict(loaded, monkeypatch) -> list[int]:
    sizes: list[int] = []
    original = loaded.pipeline.predict

    def spy(table):
        sizes.append(len(table))
        return original(table)

    monkeypatch.setattr(loaded.pipeline, "predict", spy)
    return sizes


def test_a_second_run_predicts_nothing_and_changes_nothing(trained, tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "results.csv"
    loaded = load_model("logreg", trained["models_dir"])
    predict_comments(trained["comments"], "logreg", results_path=path, loaded=loaded)
    before = path.read_bytes()
    sizes = spy_on_predict(loaded, monkeypatch)
    again = predict_comments(trained["comments"], "logreg", results_path=path, loaded=loaded)
    assert sizes == [] and path.read_bytes() == before
    assert again.isin(GROUPS).all()


def test_only_new_comments_are_predicted_in_one_batch(trained, tmp_path: Path, monkeypatch) -> None:
    comments = trained["comments"]
    path = tmp_path / "results.csv"
    cached = comments.iloc[:10]
    pd.DataFrame(
        {"comment_id": cached["comment_id"], "group": GROUPS[-1], "is_mixed_language": False, "model": "xgboost"}
    ).to_csv(path, index=False)
    loaded = load_model("xgboost", trained["models_dir"])
    sizes = spy_on_predict(loaded, monkeypatch)
    groups = predict_comments(comments, "xgboost", results_path=path, loaded=loaded)
    assert sizes == [len(comments) - 10]
    assert (groups.iloc[:10] == GROUPS[-1]).all()  # saved answers are kept, not recomputed
    assert len(read_results(path)) == len(comments)


def test_a_repeated_comment_id_is_predicted_once(trained, tmp_path: Path, monkeypatch) -> None:
    comments = trained["comments"].iloc[:5]
    doubled = pd.concat([comments, comments], ignore_index=True)
    path = tmp_path / "results.csv"
    loaded = load_model("logreg", trained["models_dir"])
    sizes = spy_on_predict(loaded, monkeypatch)
    groups = predict_comments(doubled, "logreg", results_path=path, loaded=loaded)
    assert sizes == [5] and len(read_results(path)) == 5
    assert list(groups.iloc[:5]) == list(groups.iloc[5:])


def test_a_comment_table_without_the_flag_column_still_works(trained, tmp_path: Path) -> None:
    table = trained["comments"][["comment_id", "text"]]
    groups = predict_comments(table, "logreg", models_dir=trained["models_dir"], results_path=tmp_path / "r.csv")
    assert groups.isin(GROUPS).all()


def test_empty_emoji_and_missing_text_get_a_group(trained, tmp_path: Path) -> None:
    table = pd.DataFrame(
        {"comment_id": ["e1", "e2", "e3"], "text": ["", "🔥🔥", None], "is_mixed_language": [False, False, False]}
    )
    groups = predict_comments(table, "xgboost", models_dir=trained["models_dir"], results_path=tmp_path / "r.csv")
    assert len(groups) == 3 and groups.isin(GROUPS).all()


def test_missing_columns_in_the_comment_table_are_rejected(trained, tmp_path: Path) -> None:
    with pytest.raises(PredictError, match="missing column"):
        predict_comments(pd.DataFrame({"text": ["x"]}), "logreg", models_dir=trained["models_dir"],
                         results_path=tmp_path / "r.csv")


# --- Missing or damaged models give clear errors ---------------------------------------------


def test_unknown_model_names_are_rejected(trained) -> None:
    for bad in ("gemma4:e4b", "../logreg", "svm", ""):
        with pytest.raises(PredictError, match="Unknown model"):
            load_model(bad, trained["models_dir"])


def test_a_missing_model_says_to_run_train(tmp_path: Path) -> None:
    with pytest.raises(PredictError, match="No saved model 'logreg'.*train"):
        load_model("logreg", tmp_path)


def test_a_missing_model_file_is_reported(models_copy: Path) -> None:
    (models_copy / "logreg.joblib").unlink()
    with pytest.raises(PredictError, match="No saved model 'logreg'"):
        load_model("logreg", models_copy)


def test_metadata_that_is_not_json_or_not_ours_is_rejected(models_copy: Path) -> None:
    (models_copy / "logreg.json").write_text("{not json")
    with pytest.raises(PredictError, match="JSON"):
        load_model("logreg", models_copy)
    edit_meta(models_copy, "xgboost", model="logreg")
    with pytest.raises(PredictError, match="not metadata saved by train.py"):
        load_model("xgboost", models_copy)
    edit_meta(models_copy, "xgboost", model="xgboost", format_version=99)
    with pytest.raises(PredictError, match="not metadata saved by train.py"):
        load_model("xgboost", models_copy)


def test_a_changed_model_file_is_not_loaded(models_copy: Path, monkeypatch) -> None:
    with (models_copy / "logreg.joblib").open("ab") as handle:
        handle.write(b"tampered")

    def never(*args, **kwargs):
        raise AssertionError("joblib.load must not be called for a file with a wrong hash")

    monkeypatch.setattr(predict_module.joblib, "load", never)
    with pytest.raises(PredictError, match="does not match its saved hash"):
        load_model("logreg", models_copy)


def test_garbage_with_a_matching_hash_is_reported_as_damaged(models_copy: Path) -> None:
    (models_copy / "logreg.joblib").write_bytes(b"this is not a pickle")
    rehash(models_copy, "logreg")
    with pytest.raises(PredictError, match="damaged"):
        load_model("logreg", models_copy)


def test_a_file_that_is_not_one_of_our_pipelines_is_rejected(models_copy: Path) -> None:
    joblib.dump({"not": "a model"}, models_copy / "logreg.joblib")
    rehash(models_copy, "logreg")
    with pytest.raises(PredictError, match="unexpected content"):
        load_model("logreg", models_copy)


def test_metadata_classes_must_match_the_model(models_copy: Path) -> None:
    edit_meta(models_copy, "logreg", classes=[GROUPS[0]])
    with pytest.raises(PredictError, match="unexpected content"):
        load_model("logreg", models_copy)


def test_a_model_saved_with_other_library_versions_is_refused(models_copy: Path) -> None:
    meta = json.loads((models_copy / "logreg.json").read_text())
    meta["versions"]["scikit-learn"] = "0.0.1"
    edit_meta(models_copy, "logreg", versions=meta["versions"])
    with pytest.raises(PredictError, match="scikit-learn 0.0.1.*Retrain"):
        load_model("logreg", models_copy)
    edit_meta(models_copy, "xgboost", versions=None)
    with pytest.raises(PredictError, match="versions are missing"):
        load_model("xgboost", models_copy)


def test_a_model_file_name_with_a_path_is_rejected(models_copy: Path, tmp_path: Path) -> None:
    shutil.copy(models_copy / "logreg.joblib", tmp_path / "outside.joblib")
    edit_meta(models_copy, "logreg", model_file="../outside.joblib")
    with pytest.raises(PredictError, match="model_file must be"):
        load_model("logreg", models_copy)


def test_a_link_pointing_outside_the_models_folder_is_rejected(models_copy: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.joblib"
    shutil.copy(models_copy / "logreg.joblib", outside)  # same bytes, so the hash would match
    (models_copy / "logreg.joblib").unlink()
    (models_copy / "logreg.joblib").symlink_to(outside)
    with pytest.raises(PredictError, match="inside the models folder"):
        load_model("logreg", models_copy)


# --- The results file ------------------------------------------------------------------------


def test_an_empty_results_file_gives_a_clear_error(trained, tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    path.write_text("")
    with pytest.raises(PredictError, match="empty"):
        predict_comments(trained["comments"], "logreg", models_dir=trained["models_dir"], results_path=path)


def test_a_results_file_with_another_header_is_not_appended_to(trained, tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    path.write_text("comment_id,group,model\nc000,praise,logreg\n")
    before = path.read_bytes()
    with pytest.raises(PredictError, match="different header"):
        predict_comments(trained["comments"], "logreg", models_dir=trained["models_dir"], results_path=path)
    assert path.read_bytes() == before


def test_a_bad_group_for_this_model_is_reported_but_other_models_are_ignored(trained, tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    path.write_text("comment_id,group,is_mixed_language,model\nc000,nonsense,False,gemma4:e4b\n")
    predict_comments(trained["comments"], "logreg", models_dir=trained["models_dir"], results_path=path)
    path.write_text("comment_id,group,is_mixed_language,model\nc000,nonsense,False,logreg\n")
    with pytest.raises(PredictError, match="not one of the 7 groups"):
        predict_comments(trained["comments"], "logreg", models_dir=trained["models_dir"], results_path=path)


def test_nothing_is_written_when_loading_fails(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    with pytest.raises(PredictError):
        predict_comments(make_comments()[0], "logreg", models_dir=tmp_path / "none", results_path=path)
    assert not path.exists()


def test_only_the_results_file_is_created(trained, tmp_path: Path) -> None:
    folder = tmp_path / "out"
    predict_comments(trained["comments"], "logreg", models_dir=trained["models_dir"], results_path=folder / "results.csv")
    assert [p.name for p in folder.iterdir()] == ["results.csv"]


def test_the_saved_results_work_with_counts(trained, tmp_path: Path) -> None:
    comments = trained["comments"].assign(
        video_title="t", published_at="2026-06-01T00:00:00Z", like_count=0
    )
    path = tmp_path / "results.csv"
    predict_comments(comments, "logreg", models_dir=trained["models_dir"], results_path=path)
    tables = counts.build_counts(comments, counts.load_results(path), "logreg")
    assert int(tables["group_counts"]["count"].sum()) == len(comments)


# --- Probabilities ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
def test_class_probabilities_have_one_column_per_group_and_sum_to_one(trained, name: str) -> None:
    probabilities = class_probabilities(trained["comments"], name, models_dir=trained["models_dir"])
    assert list(probabilities.columns) == ["comment_id", *GROUPS]
    assert len(probabilities) == len(trained["comments"])
    assert np.allclose(probabilities[GROUPS].sum(axis=1), 1.0, atol=1e-4)
    assert "text" not in probabilities.columns


def test_a_group_the_model_never_saw_gets_probability_zero(trained) -> None:
    loaded = load_model("logreg", trained["models_dir"])
    probabilities = class_probabilities(trained["comments"], "logreg", loaded=loaded)
    seen = {str(group) for group in loaded.pipeline.classes_}
    for group in GROUPS:
        if group not in seen:
            assert (probabilities[group] == 0.0).all()


# --- Command line ----------------------------------------------------------------------------


def test_cli_prints_counts_and_the_synthetic_banner_but_no_comment_text(
    trained, tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(predict_module, "load_comments", lambda path: trained["comments"])
    path = tmp_path / "results.csv"
    code = predict_module.main(
        ["--comments", "x.csv", "--models-dir", str(trained["models_dir"]), "--results", str(path)]
    )
    out = capsys.readouterr().out
    assert code == 0 and "SYNTHETIC DATA" in out and "in-sample" in out
    assert "logreg:" in out and "xgboost:" in out
    assert TEMPLATES[0] not in out and "mk000" not in out
    assert set(read_results(path)["model"]) == set(MODELS)


def test_cli_errors_are_clear(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert predict_module.main(["--comments", "nope.csv", "--model", "logreg"]) == 1
    assert "Error" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        predict_module.main(["--comments", "x.csv", "--model", "gemma"])


def test_the_api_prints_nothing(trained, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    predict_comments(trained["comments"], "logreg", models_dir=trained["models_dir"], results_path=tmp_path / "r.csv")
    class_probabilities(trained["comments"], "logreg", models_dir=trained["models_dir"])
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


# --- Source checks ---------------------------------------------------------------------------


def test_result_columns_match_the_sorters() -> None:
    assert RESULT_COLUMNS == sorter.RESULT_COLUMNS


def test_no_group_names_typed_in_the_module() -> None:
    tree = ast.parse(inspect.getsource(predict_module))
    strings = {
        node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert strings.isdisjoint(GROUPS)


def test_the_module_never_imports_the_ai_modules_or_the_network() -> None:
    tree = ast.parse(inspect.getsource(predict_module))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = {"ollama", "httpx", "requests", "urllib", "socket", "backend.ai", "backend.sorter", "backend.report"}
    assert imported.isdisjoint(forbidden)
