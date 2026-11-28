"""Tests for backend/score.py. Tiny hand-made files in tmp_path. No model, no network."""

import ast
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score

from backend import ai
from backend import score as score_module
from backend.groups import GROUPS
from backend.ml import train as train_module
from backend.score import (
    GEMMA_MODELS,
    ML_MODELS,
    ScoreError,
    check_labels,
    human_agreement,
    load_labels,
    number,
    pct,
    score_model,
    score_models,
    to_rows,
)

P, Q, R, C, S_, O = GROUPS[0], GROUPS[1], GROUPS[2], GROUPS[3], GROUPS[5], GROUPS[6]
SUGGEST = GROUPS[4]

# 12 comments. Model A gets 9 right; worked out by hand in the tests below.
TRUTH = [P, P, P, P, P, P, Q, Q, R, C, C, S_]
MODEL_A = [P, P, P, P, Q, P, Q, P, R, C, P, S_]
SECRET = "my very private comment text"


def ids(n: int) -> list[str]:
    return [f"c{i:02d}" for i in range(1, n + 1)]


def build(tmp_path: Path, truth, predictions=None, a=None, b=None, synthetic=True, sidecar=True) -> dict:
    """Write labels.csv, results.csv (Gemma), oof_predictions.csv (+ .json) into tmp_path/data."""
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    cid = ids(len(truth))
    labels_path = data / "labels.csv"
    pd.DataFrame(
        {"comment_id": cid, "label_a": a or truth, "label_b": b or truth, "label": truth}
    ).to_csv(labels_path, index=False)
    gemma, ml = [], []
    for model, groups in (predictions or {}).items():
        pairs = groups.items() if isinstance(groups, dict) else zip(cid, groups)
        (gemma if model in GEMMA_MODELS else ml).extend((i, g, model) for i, g in pairs)
    world = {"data": data, "labels": labels_path, "results": data / "results.csv", "oof": data / "oof.csv"}
    if gemma:
        frame = pd.DataFrame(gemma, columns=["comment_id", "group", "model"])
        frame.insert(2, "is_mixed_language", False)
        frame.to_csv(world["results"], index=False)
    if ml:
        pd.DataFrame(ml, columns=["comment_id", "group", "model"]).to_csv(world["oof"], index=False)
        if sidecar:
            meta = {"labels_file_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(), "synthetic": synthetic}
            (data / "oof.json").write_text(json.dumps(meta))
    return world


def run(world: dict, comments=None, synthetic=True, **kwargs):
    return score_models(
        comments, world["labels"], synthetic=synthetic, data_dir=world["data"],
        results_path=world["results"], oof_path=world["oof"], **kwargs,
    )


def row(result, model_prefix: str) -> pd.Series:
    table = result.summary
    return table[table["model"].str.startswith(model_prefix)].iloc[0]


# --- A small known file gives the known score ------------------------------------------------


def test_known_scores_by_hand(tmp_path: Path) -> None:
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A}))
    a = row(result, "gemma4:e4b")
    assert a["n_scored"] == 12 and result.n_scored == 12 and result.n_labelled == 12
    assert a["accuracy"] == pytest.approx(0.75)
    groups = result.per_group.query("model == 'gemma4:e4b'").set_index("group")
    assert groups.loc[P, "precision"] == pytest.approx(5 / 7)
    assert groups.loc[P, "recall"] == pytest.approx(5 / 6)
    assert groups.loc[P, "f1"] == pytest.approx(10 / 13)
    assert groups.loc[Q, ["precision", "recall", "f1"]].tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert groups.loc[C, ["precision", "recall", "f1"]].tolist() == pytest.approx([1.0, 0.5, 2 / 3])
    assert groups.loc[S_, "f1"] == pytest.approx(1.0)
    assert a["macro_f1"] == pytest.approx((10 / 13 + 0.5 + 1 + 2 / 3 + 1) / 5)
    assert a["kappa"] == pytest.approx(0.61702, abs=1e-5)
    assert groups.loc[P, "support"] == 6 and groups.loc[Q, "predicted"] == 2


def test_confusion_matrix_by_hand(tmp_path: Path) -> None:
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A}))
    matrix = result.confusion["gemma4:e4b"]
    assert list(matrix.index) == GROUPS and list(matrix.columns) == GROUPS
    assert matrix.loc[P, P] == 5 and matrix.loc[P, Q] == 1
    assert matrix.loc[Q, Q] == 1 and matrix.loc[Q, P] == 1
    assert matrix.loc[C, C] == 1 and matrix.loc[C, P] == 1
    assert int(matrix.to_numpy().sum()) == 12


def test_wrong_answers_are_listed_by_id_without_text(tmp_path: Path) -> None:
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A}))
    assert list(result.wrong.columns) == ["model", "comment_id", "label", "predicted"]
    assert result.wrong[["comment_id", "label", "predicted"]].values.tolist() == [
        ["c05", P, Q], ["c08", Q, P], ["c11", C, P],
    ]


def test_metrics_match_scikit_learn_on_random_data() -> None:
    rng = np.random.default_rng(0)
    index = [f"x{i}" for i in range(200)]
    truth = pd.Series(rng.choice(GROUPS, 200, p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]), index=index)
    guess = pd.Series(rng.choice(GROUPS, 200), index=index)
    metrics = score_model(truth, guess)
    union = sorted(set(truth) | set(guess))
    assert metrics.macro_f1 == pytest.approx(f1_score(truth, guess, average="macro", labels=union, zero_division=0))
    assert metrics.kappa == pytest.approx(cohen_kappa_score(truth, guess))
    assert metrics.accuracy == pytest.approx((truth == guess).mean())


# --- Labels: blank, misspelt and duplicate are reported, not ignored -------------------------


def messy_labels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "comment_id": ["a", "b", "c", "d", "d", "e", ""],
            "label": [P, "", "Praise", P, P, P, P],
            "label_a": [P, P, P, P, P, "", P],
            "label_b": [P, P, P, P, P, P, P],
        }
    )


def test_label_problems_are_reported_by_id() -> None:
    check = check_labels(messy_labels())
    assert check.problems["blank_label"] == ["b"]
    assert check.problems["invalid_label"] == ["c"]
    assert check.problems["duplicate_comment_id"] == ["d"]
    assert check.problems["blank_label_a"] == ["e"]
    assert check.problems["blank_comment_id"] == ["row 8"]
    assert sorted(check.scoring["comment_id"]) == ["a", "e"]  # b, c, d, d and the blank id are out
    assert sorted(check.humans["comment_id"]) == ["a", "b", "c"]  # a blank label_a only leaves the kappa


def test_strict_mode_raises_with_the_ids() -> None:
    with pytest.raises(ScoreError, match="blank_label.*b") as error:
        check_labels(messy_labels(), strict=True)
    assert "invalid_label" in str(error.value)


def test_a_full_run_reports_problems_and_shows_how_many_were_scored(tmp_path: Path) -> None:
    truth = list(TRUTH)
    world = build(tmp_path, truth, {"gemma4:e4b": MODEL_A})
    frame = pd.read_csv(world["labels"], dtype=str, keep_default_na=False)
    frame.loc[0, "label"] = ""
    frame.loc[1, "label"] = "Prais"
    frame.to_csv(world["labels"], index=False)
    result = run(world)
    assert result.problems["blank_label"] == ["c01"] and result.problems["invalid_label"] == ["c02"]
    assert result.n_labelled == 10 and result.n_scored == 10
    assert "Label problem 'blank_label': 1" in result.summary_text()
    with pytest.raises(ScoreError, match="blank_label"):
        run(world, strict=True)


def test_no_valid_labels_gives_a_clear_error(tmp_path: Path) -> None:
    world = build(tmp_path, [""] * 4, {"gemma4:e4b": [P] * 4})
    with pytest.raises(ScoreError, match="No comment has a valid final label"):
        run(world)


# --- Human agreement ----------------------------------------------------------------------------


def humans(a: list[str], b: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"comment_id": ids(len(a)), "label_a": a, "label_b": b})


def test_identical_label_columns_give_kappa_one() -> None:
    result = human_agreement(humans(TRUTH, TRUTH))
    assert result["kappa"] == pytest.approx(1.0) and result["agreement"] == 1.0
    assert result["n"] == 12 and result["disagreements"] == 0


def test_kappa_between_two_labellers_by_hand() -> None:
    a = [P, P, P, P, Q, Q, Q, Q, P, P]
    b = [P, P, P, Q, Q, Q, Q, P, P, P]
    result = human_agreement(humans(a, b))
    assert result["agreement"] == pytest.approx(0.8)
    assert result["kappa"] == pytest.approx(7 / 12)
    assert result["kappa"] == pytest.approx(cohen_kappa_score(a, b))
    assert result["disagreements"] == 2


def test_kappa_is_undefined_when_only_one_group_is_used() -> None:
    result = human_agreement(humans([P] * 5, [P] * 5))
    assert result["kappa"] is None and "undefined" in result["note"]


def test_missing_human_columns_are_noted(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    frame = pd.read_csv(world["labels"]).drop(columns=["label_a", "label_b"])
    frame.to_csv(world["labels"], index=False)
    result = run(world)
    assert result.human["kappa"] is None and "no label_a" in result.human["note"]


# --- Fair footing --------------------------------------------------------------------------------


def test_ml_rows_in_the_results_file_are_in_sample_and_ignored(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"logreg": [P] * 12})  # the honest out-of-fold answers: all praise
    rows = pd.read_csv(world["oof"])
    pd.DataFrame(
        {"comment_id": ids(12), "group": TRUTH, "is_mixed_language": False, "model": "logreg"}
    ).to_csv(world["results"], index=False)  # a "perfect" in-sample copy in results.csv
    result = run(world)
    assert row(result, "logreg")["accuracy"] == pytest.approx(6 / 12)  # from the OOF file, not 1.0
    assert result.notes["in_sample_rows_ignored"] == 12
    assert any("in-sample" in text for text in result.warnings)
    assert len(rows) == 12


def test_every_model_is_scored_on_the_same_comments(tmp_path: Path) -> None:
    first_eight = dict(zip(ids(8), MODEL_A[:8]))
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A, "gemma4:e2b": first_eight, "logreg": TRUTH})
    result = run(world)
    scored = result.summary[result.summary["kind"] != "baseline"]
    assert set(scored["n_scored"]) == {8} and result.n_scored == 8 and result.n_labelled == 12
    assert any("Scored on 8 of 12" in text for text in result.warnings)
    coverage = result.coverage.set_index("model")
    assert coverage.loc["gemma4:e4b", "labelled_covered"] == 12
    assert coverage.loc["gemma4:e2b", ["labelled_covered", "in_shared_set"]].tolist() == [8, 8]
    assert coverage.loc["xgboost", ["predictions_found", "in_shared_set"]].tolist() == [0, 0]


def test_a_model_without_predictions_is_not_scored_not_zero(tmp_path: Path) -> None:
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A}))
    assert set(result.not_scored) == {"gemma4:e2b", "logreg", "xgboost"}
    assert not result.summary["model"].isin(result.not_scored).any()
    assert "gemma4:e2b: not scored" in result.summary_text()


def test_with_no_predictions_at_all_only_the_baseline_is_shown(tmp_path: Path) -> None:
    result = run(build(tmp_path, TRUTH))
    assert list(result.summary["kind"]) == ["baseline"]
    assert any("No model has predictions" in text for text in result.warnings)


def test_models_that_share_no_comment_cannot_be_compared(tmp_path: Path) -> None:
    ids_a = dict(zip(ids(12)[:6], TRUTH[:6]))
    ids_b = dict(zip(ids(12)[6:], TRUTH[6:]))
    world = build(tmp_path, TRUTH, {"gemma4:e4b": ids_a, "gemma4:e2b": ids_b})
    with pytest.raises(ScoreError, match="covered by every model"):
        run(world)


def test_out_of_fold_rows_for_unlabelled_comments_are_counted_not_scored(tmp_path: Path) -> None:
    extra = dict(zip(ids(12), TRUTH)) | {"zzz": P}
    result = run(build(tmp_path, TRUTH, {"logreg": extra}))
    assert result.notes["oof_rows_for_unlabelled_comments"] == 1 and result.n_scored == 12


def test_a_repeated_prediction_uses_the_first_and_is_counted(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    with world["results"].open("a") as handle:
        handle.write("c01,question,False,gemma4:e4b\n")
    result = run(world)
    assert result.notes["duplicate_predictions"] == 1
    assert row(result, "gemma4:e4b")["accuracy"] == pytest.approx(0.75)


# --- More than accuracy ------------------------------------------------------------------------------


def test_the_baseline_shows_how_accuracy_flatters_a_big_group(tmp_path: Path) -> None:
    truth = [P] * 18 + [O] * 2
    result = run(build(tmp_path, truth, {"gemma4:e4b": truth}))
    baseline = row(result, "majority baseline")
    assert f"always '{P}'" in baseline["model"]
    assert baseline["accuracy"] == pytest.approx(0.9)
    assert baseline["macro_f1"] == pytest.approx((2 * 18 / 38 + 0.0) / 2)
    assert baseline["macro_f1"] < 0.5 < baseline["accuracy"]


def test_baseline_ties_go_to_the_first_group_in_the_fixed_order(tmp_path: Path) -> None:
    result = run(build(tmp_path, [Q, P, Q, P], {"gemma4:e4b": [Q, P, Q, P]}))
    assert f"always '{P}'" in row(result, "majority baseline")["model"]


def test_small_groups_are_flagged(tmp_path: Path) -> None:
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A}))
    notes = result.per_group.query("model == 'gemma4:e4b'").set_index("group")["note"]
    assert "too few examples" in notes[P] and "too few examples" in notes[Q]
    assert notes[SUGGEST] == "no labelled examples" and notes[O] == "no labelled examples"
    assert any(f"Group '{Q}'" in text for text in result.warnings)


def test_a_group_the_model_never_predicts_has_undefined_precision(tmp_path: Path) -> None:
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": [P] * 12}))
    groups = result.per_group.query("model == 'gemma4:e4b'").set_index("group")
    assert pd.isna(groups.loc[Q, "precision"]) and groups.loc[Q, "recall"] == 0.0 and groups.loc[Q, "f1"] == 0.0
    assert pd.isna(groups.loc[SUGGEST, "f1"])  # in neither the labels nor the predictions
    macro = row(result, "gemma4:e4b")["macro_f1"]
    # praise F1 = 2*6 / (6+12); question, request, complaint, spam all 0; suggestion and other left out.
    assert macro == pytest.approx((12 / 18) / 5)


# --- Numbers are not rounded to look better ---------------------------------------------------------


def test_printed_numbers_never_round_up_to_a_perfect_score() -> None:
    assert pct(299 / 300) == "99.7%"
    assert pct(9999 / 10000) == "99.9%"
    assert pct(0.99996) == "99.9%"
    assert pct(1.0) == "100.0%" and pct(0.0) == "0.0%" and pct(0.75) == "75.0%"
    assert pct(None) == "undefined" and number(None) == "undefined" and number(0.61702) == "0.617"


def test_stored_numbers_are_not_rounded(tmp_path: Path) -> None:
    truth = [P] * 300
    guess = [P] * 299 + [Q]
    result = run(build(tmp_path, truth, {"gemma4:e4b": guess}))
    assert row(result, "gemma4:e4b")["accuracy"] == 299 / 300
    assert "accuracy 99.7%" in result.summary_text()


# --- Mixed-language split ------------------------------------------------------------------------------


def test_mixed_language_split_by_hand(tmp_path: Path) -> None:
    flags = [i in (4, 7, 10) for i in range(12)]  # c05, c08, c11 are the wrong answers, all mixed
    comments = pd.DataFrame({"comment_id": ids(12), "is_mixed_language": flags, "text": SECRET})
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A}), comments)
    split = result.mixed.query("model == 'gemma4:e4b'").set_index("is_mixed_language")
    assert split.loc[True, "n"] == 3 and split.loc[True, "accuracy"] == pytest.approx(0.0)
    assert split.loc[False, "n"] == 9 and split.loc[False, "accuracy"] == pytest.approx(1.0)


def test_mixed_split_notes_when_the_comment_table_is_missing_or_incomplete(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    result = run(world)
    assert result.mixed.empty and any("mixed-language split is not shown" in t for t in result.warnings)
    partial = pd.DataFrame({"comment_id": ids(12)[:10], "is_mixed_language": [False] * 10})
    result = run(world, partial)
    assert any("2 scored comment(s) are not in the comment table" in t for t in result.warnings)
    with pytest.raises(ScoreError, match="missing column"):
        run(world, pd.DataFrame({"comment_id": ids(12)}))


def test_comment_text_is_never_returned_or_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    comments = pd.DataFrame({"comment_id": ids(12), "is_mixed_language": False, "text": SECRET})
    result = run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A, "logreg": MODEL_A}), comments)
    everything = [result.summary_text()]
    for frame in (result.summary, result.per_group, result.wrong, result.mixed, result.coverage, *result.confusion.values()):
        everything.append(frame.to_string())
    assert all(SECRET not in text for text in everything)
    assert capsys.readouterr().out == ""


def test_the_summary_can_be_sent_as_json(tmp_path: Path) -> None:
    rows = to_rows(run(build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})))
    text = json.dumps(rows, allow_nan=False)
    assert json.loads(text)[0]["model"] == "gemma4:e4b"


# --- Never score against intended.csv; synthetic is always said ---------------------------------


def write_intended(data: Path, where: str) -> Path:
    path = data / where
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"comment_id": ids(12), "intended_group": TRUTH, "topic": ""}).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("where", ["synth/intended.csv", "copy.csv"])
def test_intended_groups_are_refused_without_the_smoke_flag(tmp_path: Path, where: str) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    path = write_intended(world["data"], where)
    with pytest.raises(ScoreError, match="intended groups"):
        score_models(None, path, synthetic=True, data_dir=world["data"], results_path=world["results"], oof_path=world["oof"])


def test_smoke_test_is_marked(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    path = write_intended(world["data"], "synth/intended.csv")
    result = score_models(None, path, synthetic=True, data_dir=world["data"], results_path=world["results"],
                          oof_path=world["oof"], smoke_test=True)
    assert result.smoke_test and result.summary_text().startswith("SMOKE TEST")


def test_synthetic_must_be_stated_and_is_bannered(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    with pytest.raises(ScoreError, match="synthetic"):
        run(world, synthetic="yes")  # type: ignore[arg-type]
    assert "SYNTHETIC DATA" in run(world, synthetic=True).summary_text()
    assert "SYNTHETIC DATA" not in run(world, synthetic=False).summary_text()


# --- The out-of-fold file must match the labels ------------------------------------------------------


def test_out_of_fold_predictions_from_other_labels_are_refused(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"logreg": MODEL_A})
    with world["labels"].open("a") as handle:
        handle.write("c13,a,a,praise\n")  # the labels changed after training
    with pytest.raises(ScoreError, match="different labels file"):
        run(world)


def test_synthetic_and_real_are_never_mixed_up(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"logreg": MODEL_A}, synthetic=True)
    with pytest.raises(ScoreError, match="synthetic=True but you said synthetic=False"):
        run(world, synthetic=False)


def test_a_missing_or_broken_metadata_file(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"logreg": MODEL_A}, sidecar=False)
    assert any("cannot be checked" in text for text in run(world).warnings)
    (world["data"] / "oof.json").write_text("{nope")
    with pytest.raises(ScoreError, match="JSON"):
        run(world)
    (world["data"] / "oof.json").write_text("{}")
    with pytest.raises(ScoreError, match="not metadata written by train.py"):
        run(world)


def test_scores_work_with_the_real_train_output(tmp_path: Path) -> None:
    from tests.test_train import SMALL_GRIDS, make_comments, run_train, write_labels

    comments, labels = make_comments()
    trained = run_train(tmp_path, comments, labels, save_models=False)
    oof = train_module.write_oof(trained, tmp_path / "data" / "oof_predictions.csv")
    result = score_models(
        comments, tmp_path / "data" / "labels.csv", synthetic=True, data_dir=tmp_path / "data",
        results_path=tmp_path / "data" / "results.csv", oof_path=oof,
    )
    assert not any("cannot be checked" in text for text in result.warnings)
    assert result.n_scored == len(comments)
    assert set(result.summary["model"]) >= set(ML_MODELS)
    assert SMALL_GRIDS and write_labels  # imported for the helpers' side effects only


# --- Files ---------------------------------------------------------------------------------------------


def test_the_labels_file_is_never_changed_and_nothing_is_written(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A, "logreg": MODEL_A})
    state = lambda: (  # noqa: E731
        world["labels"].read_bytes(),
        world["labels"].stat().st_mtime_ns,
        sorted((p.name, p.stat().st_mtime_ns) for p in world["data"].iterdir()),
    )
    before = state()
    run(world)
    assert state() == before


def test_bad_labels_files_give_clear_errors(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "labels.txt").write_text("x")
    with pytest.raises(ScoreError, match="unsupported file type"):
        load_labels(data / "labels.txt", data)
    with pytest.raises(ScoreError, match="not found"):
        load_labels(data / "nope.csv", data)
    outside = tmp_path / "outside.csv"
    outside.write_text("comment_id,label\n")
    with pytest.raises(ScoreError, match="inside the data folder"):
        load_labels(outside, data)
    (data / "no_label.csv").write_text("comment_id,label_a\nc1,praise\n")
    with pytest.raises(ScoreError, match=r"no_label\.csv.*'label'"):
        load_labels(data / "no_label.csv", data)
    (data / "empty.csv").write_text("")
    with pytest.raises(ScoreError, match="could not be read"):
        load_labels(data / "empty.csv", data)


def test_excel_labels_read_the_same_as_csv(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH)
    xlsx = world["data"] / "labels.xlsx"
    pd.read_csv(world["labels"], dtype=str, keep_default_na=False).to_excel(xlsx, index=False)
    csv_labels, xlsx_labels = load_labels(world["labels"], world["data"]), load_labels(xlsx, world["data"])
    pd.testing.assert_frame_equal(csv_labels, xlsx_labels)


def test_bad_prediction_files_give_clear_errors(tmp_path: Path) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    world["results"].write_text("comment_id,group,is_mixed_language,model\nc01,nonsense,False,gemma4:e4b\n")
    with pytest.raises(ScoreError, match="not one of the 7 groups"):
        run(world)
    world["results"].write_text("comment_id,group\nc01,praise\n")
    with pytest.raises(ScoreError, match="missing column"):
        run(world)
    world["results"].write_text("")
    with pytest.raises(ScoreError, match="empty"):
        run(world)


# --- Source checks and the command line --------------------------------------------------------------


def test_model_name_copies_match_the_real_lists() -> None:
    assert GEMMA_MODELS == tuple(ai.ALLOWED_MODELS)
    assert ML_MODELS == tuple(train_module.MODELS)


def test_no_group_names_typed_in_the_module() -> None:
    tree = ast.parse(inspect.getsource(score_module))
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert strings.isdisjoint(GROUPS)


def test_the_module_imports_no_model_code() -> None:
    tree = ast.parse(inspect.getsource(score_module))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = {"ollama", "xgboost", "sklearn", "httpx", "requests", "urllib", "socket",
                 "backend.ai", "backend.sorter", "backend.report", "backend.ml.train", "backend.ml.predict"}
    assert imported.isdisjoint(forbidden)


def test_cli_prints_the_banner_and_numbers_but_no_comment_text(tmp_path: Path, capsys, monkeypatch) -> None:
    world = build(tmp_path, TRUTH, {"gemma4:e4b": MODEL_A})
    comments = pd.DataFrame({"comment_id": ids(12), "is_mixed_language": False, "text": SECRET})
    monkeypatch.setattr(score_module, "load_comments", lambda path: comments)
    code = score_module.main([
        "--labels", str(world["labels"]), "--comments", "x.csv", "--synthetic", "--data-dir", str(world["data"]),
        "--results", str(world["results"]), "--oof", str(world["oof"]),
    ])
    out = capsys.readouterr().out
    assert code == 0 and "SYNTHETIC DATA" in out and "accuracy 75.0%" in out and SECRET not in out


def test_cli_errors_are_clear(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert score_module.main(["--labels", str(tmp_path / "nope.csv"), "--synthetic"]) == 1
    assert "Error" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        score_module.main(["--synthetic", "--real"])
    with pytest.raises(SystemExit):
        score_module.main([])


# --- labelled_ids (used to sort only the labelled comments) -----------------------------------------


def test_labelled_ids_lists_each_labelled_comment_once_in_file_order(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    pd.DataFrame({"comment_id": ["b", " a ", "b", "", "c"], "label": ["praise"] * 5}).to_csv(path, index=False)
    assert score_module.labelled_ids(path, tmp_path) == ["b", "a", "c"]


def test_labelled_ids_refuses_the_answer_key_and_other_folders(tmp_path: Path) -> None:
    key = tmp_path / "intended.csv"
    pd.DataFrame({"comment_id": ["a"], "intended_group": ["praise"]}).to_csv(key, index=False)
    with pytest.raises(score_module.ScoreError, match="intended"):
        score_module.labelled_ids(key, tmp_path)
    with pytest.raises(score_module.ScoreError, match="inside the data folder"):
        score_module.labelled_ids(key, tmp_path / "elsewhere")


def test_labelled_ids_does_not_change_the_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    pd.DataFrame({"comment_id": ["a"], "label": ["spam"]}).to_csv(path, index=False)
    before = path.read_bytes()
    score_module.labelled_ids(path, tmp_path)
    assert path.read_bytes() == before
