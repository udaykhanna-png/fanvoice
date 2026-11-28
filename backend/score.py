"""Compare every model's groups with the frozen hand labels.

Models: Gemma e4b and e2b (rows in data/results.csv), logistic regression and XGBoost (rows in
data/oof_predictions.csv, the out-of-fold file written by backend/ml/train.py). Plain pandas and
numpy only. No AI, no model, no network. Nothing is written, the labels file is only read, and
no comment text is ever printed or returned.

Fair footing (RULES.md, ML rule 6):
- The ML models are scored ONLY on their out-of-fold predictions. Their rows in results.csv were
  made by a model fitted on all the labels, so they are in-sample; they are ignored and counted.
- Every model is scored on the same comments: the labelled comments that every model with
  predictions covers. The coverage table says how many each model covered, and the number scored
  is shown next to every score. A model with no predictions is listed as "not scored", not as 0%.

What is reported (ML rule 7): accuracy, per-group precision, recall, F1 and support, macro-F1,
Cohen's kappa against the final label, the confusion matrix, the wrong answers (ids only), the
mixed-language split, and a "always the most common group" baseline that shows how much plain
accuracy flatters a model when one group is big. A group with fewer than 10 labelled examples is
flagged. Numbers are returned unrounded; printed ones show one decimal and never round up to
100.0% unless the result is exactly 100%.

Labels (labels/guide.md): `comment_id, label_a, label_b, label`. Models are scored against
`label`; the two human labellers' agreement uses `label_a` and `label_b`. A blank, misspelt or
duplicate label is reported by comment id and left out of the affected score, never ignored
(strict=True raises instead). Never scores against data/synth/intended.csv (smoke_test=True
only checks that the code runs and marks the output). Scores on synthetic data are not
real-world scores, so `synthetic` must be stated.
"""

import argparse
import hashlib
import io
import json
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException

from backend.collector import DATA_DIR, CollectorError, load_comments
from backend.groups import GROUPS

RESULTS_PATH: Path = DATA_DIR / "results.csv"
OOF_PATH: Path = DATA_DIR / "oof_predictions.csv"

# Copies of backend/ai.ALLOWED_MODELS and backend/ml/train.MODELS, so this file imports neither
# (no Ollama, no XGBoost). tests/test_score.py checks the copies stay equal.
GEMMA_MODELS = ("gemma4:e4b", "gemma4:e2b")
ML_MODELS = ("logreg", "xgboost")
MODEL_ORDER = (*GEMMA_MODELS, *ML_MODELS)
BASELINE = "majority baseline"

TOO_FEW = 10  # a group with fewer labelled examples than this is flagged
ALLOWED_SUFFIXES = {".csv", ".xlsx"}
INTENDED_COLUMN = "intended_group"  # the column of data/synth/intended.csv
PREDICTION_COLUMNS = ["comment_id", "group", "model"]
TRUE_WORDS = frozenset({"true", "1", "1.0", "yes", "y"})
MAX_IDS_SHOWN = 10
SYNTHETIC_BANNER = "SYNTHETIC DATA - these scores are not real-world accuracy."
SMOKE_BANNER = "SMOKE TEST - not a result."


class ScoreError(ValueError):
    """Scores cannot be worked out. The message never contains comment text."""


@dataclass
class LabelCheck:
    scoring: pd.DataFrame  # comment_id, label: rows with a valid final label
    humans: pd.DataFrame | None  # comment_id, label_a, label_b: rows where both are valid
    problems: dict[str, list[str]]
    n_rows: int


@dataclass
class ModelMetrics:
    n: int
    accuracy: float | None
    macro_f1: float | None
    kappa: float | None
    per_group: pd.DataFrame
    confusion: pd.DataFrame
    wrong: pd.DataFrame
    mixed: pd.DataFrame


@dataclass
class ScoreResult:
    n_labelled: int
    n_scored: int
    summary: pd.DataFrame
    per_group: pd.DataFrame
    confusion: dict[str, pd.DataFrame]
    wrong: pd.DataFrame
    mixed: pd.DataFrame
    coverage: pd.DataFrame
    human: dict[str, object]
    not_scored: dict[str, str]
    problems: dict[str, list[str]]
    notes: dict[str, int]
    warnings: list[str]
    synthetic: bool
    smoke_test: bool
    labels_name: str = field(default="")

    def summary_text(self) -> str:
        """Plain-language lines. Numbers only: no comment text, no ids beyond counts."""
        lines = []
        if self.smoke_test:
            lines.append(SMOKE_BANNER)
        if self.synthetic:
            lines.append(SYNTHETIC_BANNER)
        lines.append(f"Labelled comments with a valid label: {self.n_labelled}")
        lines.append(f"Every model below is scored on the same {self.n_scored} comments.")
        for _, row in self.summary.iterrows():
            lines.append(
                f"{row['model']}: accuracy {pct(row['accuracy'])}, macro-F1 {pct(row['macro_f1'])}, "
                f"kappa {number(row['kappa'])} (n={int(row['n_scored'])})"
            )
        for model, reason in self.not_scored.items():
            lines.append(f"{model}: not scored ({reason})")
        human = self.human
        if human.get("kappa") is not None or human.get("note"):
            lines.append(
                f"Human labellers A vs B: agreement {pct(human['agreement'])}, "
                f"kappa {number(human['kappa'])} (n={human['n']})"
                + (f" - {human['note']}" if human.get("note") else "")
            )
        for kind, ids in self.problems.items():
            if ids:
                lines.append(f"Label problem '{kind}': {len(ids)} (left out of the affected score)")
        lines += [f"Warning: {text}" for text in self.warnings]
        return "\n".join(lines)


# --- Number formatting ------------------------------------------------------------------------


def pct(value: object) -> str:
    """A share as a percentage with one decimal. Never rounds up to 100.0% unless it is 100%."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "undefined"
    value = float(value)
    shown = f"{value * 100:.1f}"
    if shown == "100.0" and value < 1:
        shown = f"{np.floor(value * 1000) / 10:.1f}"
    return f"{shown}%"


def number(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "undefined"
    return f"{float(value):.3f}"


# --- Labels ---------------------------------------------------------------------------------


def load_labels(path: str | Path, data_dir: Path = DATA_DIR, smoke_test: bool = False) -> pd.DataFrame:
    """Read a labels file (read-only), all as text. attrs: "sha256" of the bytes, "name"."""
    file_path = Path(path).resolve()
    if not file_path.is_relative_to(Path(data_dir).resolve()):
        raise ScoreError(f"{file_path.name}: only files inside the data folder can be read.")
    if file_path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ScoreError(f"{file_path.name}: unsupported file type. Use .csv or .xlsx.")
    if not file_path.is_file():
        raise ScoreError(f"{file_path.name}: file not found.")

    raw_bytes = file_path.read_bytes()
    try:
        buffer = io.BytesIO(raw_bytes)
        if file_path.suffix.lower() == ".csv":
            raw = pd.read_csv(buffer, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        else:
            raw = pd.read_excel(buffer, dtype=str, keep_default_na=False)
    except (ValueError, zipfile.BadZipFile, InvalidFileException) as error:
        raise ScoreError(f"{file_path.name}: could not be read ({type(error).__name__}).") from error
    raw.columns = [str(name).strip().lower() for name in raw.columns]

    in_synth = file_path.is_relative_to((Path(data_dir) / "synth").resolve())
    if (in_synth or INTENDED_COLUMN in raw.columns) and not smoke_test:
        raise ScoreError(
            f"{file_path.name}: this looks like the synthetic generator's intended groups. "
            "Models are never scored against it (RULES.md ML rule 4). "
            "Use the hand labels, or smoke_test=True to check that the code runs."
        )
    if smoke_test and INTENDED_COLUMN in raw.columns:
        raw = raw.assign(label=raw[INTENDED_COLUMN])
    for needed in ("comment_id", "label"):
        if needed not in raw.columns:
            raise ScoreError(f"{file_path.name}: missing required column '{needed}'.")
    keep = [name for name in ("comment_id", "label", "label_a", "label_b") if name in raw.columns]
    labels = raw[keep].copy()
    labels.attrs["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    labels.attrs["name"] = file_path.name
    return labels


def labelled_ids(path: str | Path, data_dir: Path = DATA_DIR) -> list[str]:
    """The comment ids that have a row in the hand labels file (read-only), in file order, no repeats.

    Used to sort only the labelled comments. Same refusals as load_labels (the answer key is refused).
    """
    labels = load_labels(path, data_dir)
    seen: dict[str, None] = {}
    for comment_id in labels["comment_id"].astype(str).str.strip():
        if comment_id:
            seen.setdefault(comment_id, None)
    return list(seen)


def check_labels(labels: pd.DataFrame, strict: bool = False) -> LabelCheck:
    """Find blank, misspelt and duplicate labels. Report them by id; never drop them silently.

    A row with a bad or duplicate comment_id is left out everywhere. A bad `label` leaves the row
    out of the model scores; a bad `label_a` or `label_b` leaves it out of the human agreement.
    strict=True raises instead of reporting.
    """
    labels = labels.reset_index(drop=True)
    ids = labels["comment_id"].astype(str).str.strip()
    blank_id = ids == ""
    duplicated = ids.duplicated(keep=False) & ~blank_id
    usable = ~blank_id & ~duplicated
    problems: dict[str, list[str]] = {
        "blank_comment_id": [f"row {position + 2}" for position in labels.index[blank_id]],
        "duplicate_comment_id": sorted(set(ids[duplicated])),
    }
    valid: dict[str, pd.Series] = {}
    for column in ("label", "label_a", "label_b"):
        if column not in labels.columns:
            continue
        values = labels[column].astype(str).str.strip()
        blank = values == ""
        invalid = ~blank & ~values.isin(GROUPS)
        problems[f"blank_{column}"] = sorted(set(ids[blank & usable]))
        problems[f"invalid_{column}"] = sorted(set(ids[invalid & usable]))
        valid[column] = ~blank & ~invalid
    if strict and any(problems.values()):
        raise ScoreError(_problem_message(problems))

    scoring = pd.DataFrame(
        {"comment_id": ids[usable & valid["label"]], "label": labels["label"].str.strip()[usable & valid["label"]]}
    ).reset_index(drop=True)
    humans = None
    if "label_a" in valid and "label_b" in valid:
        rows = usable & valid["label_a"] & valid["label_b"]
        humans = pd.DataFrame(
            {
                "comment_id": ids[rows],
                "label_a": labels["label_a"].str.strip()[rows],
                "label_b": labels["label_b"].str.strip()[rows],
            }
        ).reset_index(drop=True)
    return LabelCheck(scoring=scoring, humans=humans, problems=problems, n_rows=len(labels))


def _problem_message(problems: dict[str, list[str]]) -> str:
    parts = []
    for kind, ids in problems.items():
        if ids:
            shown = ", ".join(ids[:MAX_IDS_SHOWN]) + (" ..." if len(ids) > MAX_IDS_SHOWN else "")
            parts.append(f"{kind}: {len(ids)} ({shown})")
    return "The labels file has problems: " + "; ".join(parts) + "."


def human_agreement(humans: pd.DataFrame | None) -> dict[str, object]:
    """Agreement and Cohen's kappa between labeller A and labeller B."""
    if humans is None:
        return {"n": 0, "agreement": None, "kappa": None, "disagreements": 0,
                "note": "the labels file has no label_a and label_b columns"}
    n = len(humans)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None, "disagreements": 0,
                "note": "no comment has two valid labels"}
    a, b = humans["label_a"], humans["label_b"]
    kappa = _kappa(a, b)
    return {
        "n": n,
        "agreement": float((a == b).mean()),
        "kappa": kappa,
        "disagreements": int((a != b).sum()),
        "note": "kappa is undefined because only one group was used" if kappa is None else "",
    }


def _kappa(first: pd.Series, second: pd.Series) -> float | None:
    """Cohen's kappa from the two label lists. None when chance agreement is already 100%."""
    first, second = first.reset_index(drop=True), second.reset_index(drop=True)
    if len(first) == 0:
        return None
    observed = float((first == second).mean())
    p_first = first.value_counts(normalize=True)
    p_second = second.value_counts(normalize=True)
    expected = float(sum(p_first.get(g, 0.0) * p_second.get(g, 0.0) for g in GROUPS))
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


# --- Predictions ------------------------------------------------------------------------------


def load_predictions(
    results_path: Path | None = None, oof_path: Path | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Gemma rows from results.csv plus ML rows from the out-of-fold file.

    Returns (predictions with comment_id, group, model; counts of what was ignored). ML rows
    in results.csv are in-sample and are ignored. A missing file just means no rows from it.
    """
    notes = {
        "in_sample_rows_ignored": 0,
        "other_rows_ignored": 0,
        "duplicate_predictions": 0,
        "oof_rows_for_unlabelled_comments": 0,
    }
    frames = []
    for path, wanted in ((Path(RESULTS_PATH if results_path is None else results_path), GEMMA_MODELS),
                         (Path(OOF_PATH if oof_path is None else oof_path), ML_MODELS)):
        if not path.exists():
            continue
        try:
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            raise ScoreError(f"{path.name} is empty.") from None
        missing = [name for name in PREDICTION_COLUMNS if name not in table.columns]
        if missing:
            raise ScoreError(f"{path.name} is missing column(s): {', '.join(missing)}.")
        table = table[PREDICTION_COLUMNS].apply(lambda column: column.str.strip())
        in_wanted = table["model"].isin(wanted)
        if wanted is GEMMA_MODELS:
            notes["in_sample_rows_ignored"] += int(table["model"].isin(ML_MODELS).sum())
            notes["other_rows_ignored"] += int((~table["model"].isin(MODEL_ORDER)).sum())
        else:
            notes["other_rows_ignored"] += int((~in_wanted).sum())
        kept = table[in_wanted]
        bad = kept[~kept["group"].isin(GROUPS)]
        if not bad.empty:
            raise ScoreError(
                f"{path.name} has a group that is not one of the 7 groups "
                f"(comment_id {bad['comment_id'].iloc[0]!r}, model {bad['model'].iloc[0]!r})."
            )
        frames.append(kept)
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PREDICTION_COLUMNS)
    duplicates = predictions.duplicated(["comment_id", "model"])
    notes["duplicate_predictions"] = int(duplicates.sum())
    return predictions[~duplicates].reset_index(drop=True), notes


def _check_oof_metadata(oof_path: Path, labels: pd.DataFrame, synthetic: bool, warnings_out: list[str]) -> None:
    """Refuse an out-of-fold file made from other labels or with another synthetic setting."""
    meta_path = oof_path.with_suffix(".json")
    if not meta_path.is_file():
        warnings_out.append(
            f"{meta_path.name} is missing, so the out-of-fold predictions cannot be checked against "
            "this labels file. Run backend/ml/train.py again to write it."
        )
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise ScoreError(f"{meta_path.name} could not be read as JSON.") from error
    if not isinstance(meta, dict) or "labels_file_sha256" not in meta or "synthetic" not in meta:
        raise ScoreError(f"{meta_path.name} is not metadata written by train.py.")
    if meta["labels_file_sha256"] != labels.attrs["sha256"]:
        raise ScoreError(
            f"{oof_path.name} was made from a different labels file than {labels.attrs['name']}. "
            "Run backend/ml/train.py again on these labels."
        )
    if bool(meta["synthetic"]) != synthetic:
        raise ScoreError(
            f"{oof_path.name} says synthetic={bool(meta['synthetic'])} but you said synthetic={synthetic}. "
            "Synthetic and real scores must never be mixed up."
        )


# --- Scoring one model --------------------------------------------------------------------------


def _group_table(truth: pd.Series, predicted: pd.Series) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        support = int((truth == group).sum())
        guessed = int((predicted == group).sum())
        hits = int(((truth == group) & (predicted == group)).sum())
        if support == 0 and guessed == 0:
            f1 = None
        elif hits == 0:
            f1 = 0.0
        else:
            f1 = 2 * hits / (support + guessed)  # = 2TP / (2TP + FP + FN)
        note = ""
        if support == 0:
            note = "no labelled examples"
        elif support < TOO_FEW:
            note = f"too few examples (fewer than {TOO_FEW})"
        rows.append(
            {
                "group": group,
                "precision": hits / guessed if guessed else None,
                "recall": hits / support if support else None,
                "f1": f1,
                "support": support,
                "predicted": guessed,
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def _macro(table: pd.DataFrame) -> float | None:
    values = [value for value in table["f1"] if value is not None and not pd.isna(value)]
    return float(np.mean(values)) if values else None


def score_model(truth: pd.Series, predicted: pd.Series, mixed: pd.Series | None = None) -> ModelMetrics:
    """Metrics for one model. truth and predicted are group names indexed by comment_id."""
    predicted = predicted.reindex(truth.index)
    if predicted.isna().any():
        raise ScoreError("Every scored comment needs a prediction.")
    n = len(truth)
    per_group = _group_table(truth, predicted)
    confusion = pd.crosstab(truth, predicted).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    confusion.index.name, confusion.columns.name = "true", "predicted"
    wrong_ids = truth.index[(truth != predicted).to_numpy()]
    wrong = pd.DataFrame(
        {"comment_id": wrong_ids, "label": truth[wrong_ids].to_numpy(), "predicted": predicted[wrong_ids].to_numpy()}
    )
    mixed_rows = []
    if mixed is not None:
        flags = mixed.reindex(truth.index)
        for flag in (False, True):
            part = flags == flag
            count = int(part.sum())
            if count:
                sub = _group_table(truth[part], predicted[part])
                mixed_rows.append({"is_mixed_language": flag, "n": count,
                                   "accuracy": float((truth[part] == predicted[part]).mean()),
                                   "macro_f1": _macro(sub)})
            else:
                mixed_rows.append({"is_mixed_language": flag, "n": 0, "accuracy": None, "macro_f1": None})
    return ModelMetrics(
        n=n,
        accuracy=float((truth == predicted).mean()) if n else None,
        macro_f1=_macro(per_group),
        kappa=_kappa(truth, predicted),
        per_group=per_group,
        confusion=confusion,
        wrong=wrong,
        mixed=pd.DataFrame(mixed_rows, columns=["is_mixed_language", "n", "accuracy", "macro_f1"]),
    )


# --- The whole comparison -----------------------------------------------------------------------


def score_models(
    comments: pd.DataFrame | None,
    labels_path: str | Path,
    *,
    synthetic: bool,
    data_dir: Path = DATA_DIR,
    results_path: Path | None = None,
    oof_path: Path | None = None,
    strict: bool = False,
    smoke_test: bool = False,
) -> ScoreResult:
    """Score every model with predictions against the final hand labels, on the same comments.

    `comments` (the collector's table) is only used for the mixed-language split and may be None.
    """
    if not isinstance(synthetic, bool):
        raise ScoreError("Say whether the data is synthetic: synthetic=True or synthetic=False.")
    oof = Path(OOF_PATH if oof_path is None else oof_path)
    warnings_out: list[str] = []

    labels = load_labels(labels_path, data_dir, smoke_test)
    check = check_labels(labels, strict)
    if check.scoring.empty:
        raise ScoreError("No comment has a valid final label, so nothing can be scored.")
    truth = check.scoring.set_index("comment_id")["label"]

    predictions, notes = load_predictions(results_path, oof)
    if (predictions["model"].isin(ML_MODELS)).any() and not smoke_test:
        _check_oof_metadata(oof, labels, synthetic, warnings_out)
    labelled_ids = set(truth.index)
    notes["oof_rows_for_unlabelled_comments"] = int(
        (predictions["model"].isin(ML_MODELS) & ~predictions["comment_id"].isin(labelled_ids)).sum()
    )

    by_model = {
        model: part[part["comment_id"].isin(labelled_ids)].set_index("comment_id")["group"]
        for model, part in predictions.groupby("model")
    }
    with_predictions = [m for m in MODEL_ORDER if len(by_model.get(m, [])) > 0]
    not_scored = {m: "no predictions for the labelled comments" for m in MODEL_ORDER if m not in with_predictions}
    if not with_predictions:
        warnings_out.append("No model has predictions for the labelled comments. Only the baseline is shown.")
        shared = truth.index
    else:
        shared = truth.index
        for model in with_predictions:
            shared = shared.intersection(by_model[model].index)
        if len(shared) == 0:
            raise ScoreError("No labelled comment is covered by every model, so the models cannot be compared.")
    shared = pd.Index([i for i in truth.index if i in set(shared)])  # keep the labels' order
    if len(shared) < len(truth):
        warnings_out.append(
            f"Scored on {len(shared)} of {len(truth)} labelled comments: the ones every model predicted."
        )
    shared_truth = truth[shared]

    mixed = _mixed_flags(comments, shared, warnings_out)

    metrics: dict[str, ModelMetrics] = {}
    kinds: dict[str, str] = {}
    for model in with_predictions:
        metrics[model] = score_model(shared_truth, by_model[model], mixed)
        kinds[model] = "gemma" if model in GEMMA_MODELS else "ml"
    common = shared_truth.value_counts()
    top = max(GROUPS, key=lambda g: (int(common.get(g, 0)), -GROUPS.index(g)))
    baseline_name = f"{BASELINE} (always '{top}')"
    metrics[baseline_name] = score_model(shared_truth, pd.Series(top, index=shared), mixed)
    kinds[baseline_name] = "baseline"

    summary = pd.DataFrame(
        [{"model": m, "kind": kinds[m], "n_scored": x.n, "accuracy": x.accuracy,
          "macro_f1": x.macro_f1, "kappa": x.kappa} for m, x in metrics.items()]
    )
    per_group = pd.concat(
        [x.per_group.assign(model=m) for m, x in metrics.items()], ignore_index=True
    )[["model", "group", "precision", "recall", "f1", "support", "predicted", "note"]]
    wrong_columns = ["model", "comment_id", "label", "predicted"]
    wrong_parts = [x.wrong.assign(model=m) for m, x in metrics.items() if kinds[m] != "baseline"]
    wrong = pd.concat(wrong_parts, ignore_index=True)[wrong_columns] if wrong_parts else pd.DataFrame(columns=wrong_columns)
    mixed_table = pd.concat(
        [x.mixed.assign(model=m) for m, x in metrics.items()], ignore_index=True
    )[["model", "is_mixed_language", "n", "accuracy", "macro_f1"]] if mixed is not None else pd.DataFrame(
        columns=["model", "is_mixed_language", "n", "accuracy", "macro_f1"]
    )
    coverage = pd.DataFrame(
        [{"model": m,
          "predictions_found": int((predictions["model"] == m).sum()),
          "labelled_covered": len(by_model.get(m, [])),
          "in_shared_set": int(len(shared)) if m in with_predictions else 0} for m in MODEL_ORDER]
    )

    for _, row in _group_table(shared_truth, pd.Series(top, index=shared)).iterrows():
        if row["note"]:
            warnings_out.append(f"Group '{row['group']}': {row['note']} ({row['support']} labelled).")
    if notes["in_sample_rows_ignored"]:
        warnings_out.append(
            f"{notes['in_sample_rows_ignored']} logreg/xgboost row(s) in the results file were ignored: "
            "they are in-sample. ML models are scored only on out-of-fold predictions."
        )
    if notes["duplicate_predictions"]:
        warnings_out.append(f"{notes['duplicate_predictions']} repeated prediction(s) ignored (the first was used).")
    if notes["oof_rows_for_unlabelled_comments"]:
        warnings_out.append(
            f"{notes['oof_rows_for_unlabelled_comments']} out-of-fold row(s) are for comments with no valid label "
            "and were not scored."
        )

    return ScoreResult(
        n_labelled=len(truth),
        n_scored=len(shared),
        summary=summary,
        per_group=per_group,
        confusion={m: x.confusion for m, x in metrics.items()},
        wrong=wrong.reset_index(drop=True),
        mixed=mixed_table,
        coverage=coverage,
        human=human_agreement(check.humans),
        not_scored=not_scored,
        problems=check.problems,
        notes=notes,
        warnings=warnings_out,
        synthetic=synthetic,
        smoke_test=smoke_test,
        labels_name=labels.attrs["name"],
    )


def _mixed_flags(comments: pd.DataFrame | None, ids: pd.Index, warnings_out: list[str]) -> pd.Series | None:
    if comments is None:
        warnings_out.append("No comment table was given, so the mixed-language split is not shown.")
        return None
    missing = [name for name in ("comment_id", "is_mixed_language") if name not in comments.columns]
    if missing:
        raise ScoreError(f"The comment table is missing column(s): {', '.join(missing)}.")
    table = comments[["comment_id", "is_mixed_language"]].copy()
    table["comment_id"] = table["comment_id"].astype(str).str.strip()
    table = table[~table["comment_id"].duplicated()]
    flags = pd.Series(
        [bool(v) if isinstance(v, (bool, np.bool_)) else str(v).strip().lower() in TRUE_WORDS
         for v in table["is_mixed_language"]],
        index=table["comment_id"],
    )
    found = flags.reindex(ids)
    absent = int(found.isna().sum())
    if absent:
        warnings_out.append(f"{absent} scored comment(s) are not in the comment table; the mixed split leaves them out.")
    return found


def to_rows(result: ScoreResult) -> list[dict[str, object]]:
    """The summary as a list of plain dicts (numbers or None), ready to send as JSON."""
    rows = []
    for record in result.summary.to_dict(orient="records"):
        rows.append({key: (None if (isinstance(v, float) and np.isnan(v)) else v) for key, v in record.items()})
    return rows


# --- Command line ---------------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Score every model against the hand labels.")
    parser.add_argument("--labels", default=str(DATA_DIR / "labels.csv"))
    parser.add_argument("--comments", default=None, help="comments file in data/, for the mixed-language split")
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--synthetic", action="store_true", help="the data is synthetic")
    kind.add_argument("--real", action="store_true", help="the data is real")
    parser.add_argument("--strict", action="store_true", help="stop on any label problem")
    parser.add_argument("--smoke-test", action="store_true", help="only check that the code runs")
    parser.add_argument("--results", default=None)
    parser.add_argument("--oof", default=None)
    parser.add_argument("--data-dir", default=None, help="the folder labels may be read from (default: data/)")
    args = parser.parse_args(argv)
    try:
        comments = load_comments(args.comments) if args.comments else None
        result = score_models(
            comments,
            args.labels,
            synthetic=args.synthetic,
            data_dir=Path(args.data_dir) if args.data_dir else DATA_DIR,
            results_path=Path(args.results) if args.results else None,
            oof_path=Path(args.oof) if args.oof else None,
            strict=args.strict,
            smoke_test=args.smoke_test,
        )
    except (ScoreError, CollectorError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(result.summary_text())
    print()
    print(result.per_group.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
