"""Train and cross-validate the two classical ML models on the hand-labelled comments.

Models: logistic regression and XGBoost. They are comparison baselines for the Gemma
sorter. They only predict a group; they never count and never write the report.

What train() does, in order:
1. Reads the hand labels (data/labels.csv or .xlsx, read-only) and joins them to the
   collector's table on comment_id. Missing, misspelt or duplicate labels are reported
   by id (never by text). By default they stop the run; allow_incomplete=True leaves
   those rows out and lists them.
2. Makes ONE list of folds, used by both models: stratified, and grouped by video_id when
   there are at least 2 * n_splits videos, so near-identical comments from one video
   cannot sit in both the training and the test part.
3. For every outer fold and every model: tunes a small grid (GRIDS) with an inner
   cross-validation made from the outer training rows only (nested tuning), refits the
   best settings on those rows, and predicts the held-out rows. Every comment is
   therefore predicted once per model by a model that never saw it (out-of-fold).
4. Refits each model (same tuning) on all labelled rows and saves it to models/ with
   metadata: library versions, date, number of training comments, hashes of the labels
   file and of the training table, the grid and the chosen settings.

The feature step (TF-IDF vectorisers) is the first step of every Pipeline, so it is
refitted on training rows only, in every fold. XGBoost has no class_weight, so
EncodedXGB computes balanced sample weights from the rows it is given (the training
rows only). Group names are never typed here; they come from groups.py.

Scores are NOT computed here. score.py compares the out-of-fold predictions with the
labels. The model fitted on all labels is for predict.py only; its own accuracy on the
training comments is meaningless and is never reported.

Never trains on data/synth/intended.csv (smoke_test=True only checks that the code
runs, saves nothing and is marked as such). Never edits a labels file, never prints
comment text. A file saved by joblib can run code when loaded, so only load files
this module saved.

Run: python -m backend.ml.train --comments data/sample.csv --labels data/labels.csv --synthetic
(use --real when the comments and labels are real, not synthetic).
"""

import argparse
import hashlib
import io
import json
import os
import platform
import sys
import warnings
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from backend.collector import DATA_DIR, CollectorError, load_comments
from backend.groups import GROUPS
from backend.ml.features import build_features, to_flag, to_text

MODELS_DIR: Path = DATA_DIR.parent / "models"
OOF_PATH: Path = DATA_DIR / "oof_predictions.csv"

SEED = 42
N_SPLITS = 5
INNER_SPLITS = 3
MODELS = ("logreg", "xgboost")

# A group with fewer labelled comments than this gets a "too few examples" warning (RULES.md).
TOO_FEW = 10
# Group the folds by video only when there are at least this many videos per fold.
VIDEOS_PER_FOLD = 2

ALLOWED_SUFFIXES = {".csv", ".xlsx"}
LABEL_COLUMN = "label"
INTENDED_COLUMN = "intended_group"  # the column of data/synth/intended.csv
MAX_IDS_SHOWN = 10

# The small tuning grids. Names are Pipeline parameters. Everything else is fixed.
# The first value of each list is the simplest one: ties are broken in grid order.
GRIDS: dict[str, dict[str, list[object]]] = {
    "logreg": {
        "model__C": [0.1, 1.0, 10.0],
        "features__columns__words__ngram_range": [(1, 1), (1, 2)],
    },
    "xgboost": {
        "model__max_depth": [2, 3],
        "model__n_estimators": [50, 100],
    },
}

# Macro-F1 does not let the big `praise` group hide poor results on small groups.
SCORER = make_scorer(f1_score, average="macro", zero_division=0)


class TrainError(ValueError):
    """Training cannot go ahead. The message says why and never contains comment text."""


@dataclass(frozen=True)
class FoldPlan:
    splits: list[tuple[np.ndarray, np.ndarray]]
    strategy: str  # "grouped_by_video" or "stratified"
    warnings: list[str]


@dataclass
class TrainResult:
    predictions: pd.DataFrame  # columns: comment_id, group, model (out-of-fold only)
    folds: pd.DataFrame  # columns: comment_id, fold
    fold_params: list[dict[str, object]]  # what the tuning chose in every fold
    strategy: str
    class_counts: dict[str, int]
    warnings: list[str]
    problems: dict[str, list[str]]  # label problems by kind, comment ids only
    info: dict[str, int]
    saved: dict[str, Path] = field(default_factory=dict)
    synthetic: bool = False
    smoke_test: bool = False
    labels_file: str = ""
    labels_file_sha256: str = ""

    def summary(self) -> str:
        """A few lines of counts and warnings. No scores and no comment text."""
        lines = []
        if self.smoke_test:
            lines.append("SMOKE TEST - not a result. Nothing was saved.")
        if self.synthetic:
            lines.append("SYNTHETIC DATA - these are not real-world results.")
        lines.append(f"Labelled comments used: {int(self.info['training_comments'])}")
        lines.append(f"Folds: {int(self.info['n_splits'])} ({self.strategy})")
        lines.append("Per group: " + ", ".join(f"{g}={n}" for g, n in self.class_counts.items()))
        lines.append(f"Comments without a label (not used): {self.info['comments_without_label']}")
        for kind, ids in self.problems.items():
            if ids:
                lines.append(f"Label problem '{kind}': {len(ids)} (left out)")
        lines += [f"Warning: {text}" for text in self.warnings]
        lines += [f"Saved: {path.name}" for path in self.saved.values()]
        return "\n".join(lines)


# --- Labels ---------------------------------------------------------------------------------


def load_labels(path: str | Path, data_dir: Path = DATA_DIR, smoke_test: bool = False) -> pd.DataFrame:
    """Read a labels file (read-only). Returns columns comment_id and label, all as text.

    attrs: "sha256" (hash of the file's bytes) and "name" (file name only).
    """
    file_path = Path(path).resolve()
    if not file_path.is_relative_to(Path(data_dir).resolve()):
        raise TrainError(f"{file_path.name}: only files inside the data folder can be read.")
    if file_path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise TrainError(f"{file_path.name}: unsupported file type. Use .csv or .xlsx.")
    if not file_path.is_file():
        raise TrainError(f"{file_path.name}: file not found.")

    raw_bytes = file_path.read_bytes()
    raw = _parse_labels(raw_bytes, file_path)
    raw.columns = [str(name).strip().lower() for name in raw.columns]

    in_synth = file_path.is_relative_to((Path(data_dir) / "synth").resolve())
    if (in_synth or INTENDED_COLUMN in raw.columns) and not smoke_test:
        raise TrainError(
            f"{file_path.name}: this looks like the synthetic generator's intended groups. "
            "Models are never trained or scored on it (RULES.md ML rule 4). "
            "Use the hand labels, or smoke_test=True to check that the code runs."
        )
    column = INTENDED_COLUMN if smoke_test and INTENDED_COLUMN in raw.columns else LABEL_COLUMN
    for needed in ("comment_id", column):
        if needed not in raw.columns:
            raise TrainError(f"{file_path.name}: missing required column '{needed}'.")

    labels = pd.DataFrame(
        {
            "comment_id": raw["comment_id"].astype(str).str.strip(),
            "label": raw[column].astype(str).str.strip(),
        }
    )
    labels.attrs["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    labels.attrs["name"] = file_path.name
    return labels


def _parse_labels(raw_bytes: bytes, file_path: Path) -> pd.DataFrame:
    try:
        buffer = io.BytesIO(raw_bytes)
        if file_path.suffix.lower() == ".csv":
            return pd.read_csv(buffer, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        return pd.read_excel(buffer, dtype=str, keep_default_na=False)
    except (ValueError, zipfile.BadZipFile, InvalidFileException) as error:
        # ValueError covers empty files, parse errors, bad encodings and unknown Excel formats.
        raise TrainError(f"{file_path.name}: could not be read ({type(error).__name__}).") from error


def join_labels(
    comments: pd.DataFrame, labels: pd.DataFrame, allow_incomplete: bool = False
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Join the labels to the collector's table on comment_id.

    Returns (training table, report). The table has comment_id, video_id, text,
    is_mixed_language and label, sorted by comment_id so that the order of the input
    files cannot change the folds or the models. The report has "problems" (kind -> ids),
    "comments_without_label" and "empty_text" (counts).

    A label problem raises TrainError unless allow_incomplete is True, in which case the
    affected labels are left out and still reported. A comment that simply has no row in the
    labels file is not a problem (only part of the comments get labelled); it is counted.
    """
    if not isinstance(comments, pd.DataFrame):
        raise TrainError("The comment table must be a pandas table.")
    missing = [name for name in ("comment_id", "text", "is_mixed_language") if name not in comments.columns]
    if missing:
        raise TrainError(f"The comment table is missing column(s): {', '.join(missing)}.")

    table = pd.DataFrame(
        {
            "comment_id": comments["comment_id"].astype(str).str.strip().to_numpy(),
            "video_id": (
                comments["video_id"].fillna("").astype(str).str.strip().to_numpy()
                if "video_id" in comments.columns
                else [""] * len(comments)
            ),
            "text": [to_text(value) for value in comments["text"]],
            "is_mixed_language": [to_flag(value) for value in comments["is_mixed_language"]],
        }
    )
    if table["comment_id"].duplicated().any():
        raise TrainError("The comment table has duplicate comment_id values.")

    ids = labels["comment_id"].astype(str)
    text = labels["label"].astype(str)
    duplicated = ids.duplicated(keep=False)
    flagged = {
        "blank_comment_id": ids == "",
        "blank_label": text == "",
        "invalid_label": (text != "") & ~text.isin(GROUPS),
        "duplicate_comment_id": duplicated & (ids != ""),
        "label_without_comment": (ids != "") & ~ids.isin(table["comment_id"]),
    }
    problems = {kind: sorted(set(ids[mask])) if kind != "blank_comment_id" else [""] * int(mask.sum())
                for kind, mask in flagged.items()}
    bad_rows = pd.concat(list(flagged.values()), axis=1).any(axis=1)
    if bad_rows.any() and not allow_incomplete:
        raise TrainError(_problem_message(problems, flagged))

    usable = labels[~bad_rows]
    joined = table.merge(usable, on="comment_id", how="inner", validate="one_to_one")
    joined = joined.sort_values("comment_id", kind="stable").reset_index(drop=True)
    report = {
        "problems": problems,
        "comments_without_label": int((~table["comment_id"].isin(ids)).sum()),
        "empty_text": int((joined["text"].str.strip() == "").sum()),
    }
    return joined, report


def _problem_message(problems: dict[str, list[str]], flagged: dict[str, pd.Series]) -> str:
    parts = []
    for kind, ids in problems.items():
        count = int(flagged[kind].sum())
        if count:
            shown = [i for i in ids if i][:MAX_IDS_SHOWN]
            where = f" (comment_id {', '.join(shown)}{' ...' if len(ids) > MAX_IDS_SHOWN else ''})" if shown else ""
            parts.append(f"{kind}: {count}{where}")
    return (
        "The labels file has problems: " + "; ".join(parts) + ". "
        "Fix them in a NEW labels file (the frozen file is never edited), or use "
        "allow_incomplete=True to leave those rows out and still report them."
    )


# --- Folds ----------------------------------------------------------------------------------


def make_folds(table: pd.DataFrame, n_splits: int = N_SPLITS, seed: int = SEED) -> FoldPlan:
    """Stratified folds, grouped by video_id when there are enough videos.

    Needs the columns label and (optionally) video_id. A comment with no video_id is its own
    group. Raises TrainError if the folds cannot be built.
    """
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise TrainError(f"The number of folds must be a whole number of 2 or more. Got {n_splits!r}.")
    y = table["label"].reset_index(drop=True)
    if len(y) < n_splits:
        raise TrainError(
            f"Only {len(y)} labelled comments, which is fewer than the {n_splits} folds. "
            "Label more comments or use fewer folds."
        )
    if y.nunique() < 2:
        raise TrainError("The labelled comments have only one group; at least 2 are needed.")

    video_ids = (
        table["video_id"].fillna("").astype(str).str.strip().reset_index(drop=True)
        if "video_id" in table.columns
        else pd.Series([""] * len(y))
    )
    n_videos = int(video_ids[video_ids != ""].nunique())
    notes: list[str] = []
    use_groups = n_videos >= VIDEOS_PER_FOLD * n_splits
    positions = np.arange(len(y))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if use_groups:
                strategy = "grouped_by_video"
                groups = np.where(video_ids == "", "no-video-" + pd.Series(positions).astype(str), video_ids)
                splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                splits = list(splitter.split(positions, y, groups))
                blank = int((video_ids == "").sum())
                if blank:
                    notes.append(f"{blank} comment(s) have no video_id; each is treated as its own video.")
            else:
                strategy = "stratified"
                notes.append(
                    f"Folds are not grouped by video (found {n_videos} video(s), need at least "
                    f"{VIDEOS_PER_FOLD * n_splits}). Near-identical comments from one video can sit in "
                    "both the training and the test part, so scores may be too optimistic."
                )
                splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                splits = list(splitter.split(positions, y))
        except ValueError as error:
            raise TrainError(f"The folds could not be made: {error}") from error
    notes += sorted({str(w.message) for w in caught if issubclass(w.category, UserWarning)})

    for number, (train_rows, test_rows) in enumerate(splits, start=1):
        if len(test_rows) == 0:
            raise TrainError(f"Fold {number} has no comments to test on. Use fewer folds.")
        if y.iloc[train_rows].nunique() < 2:
            raise TrainError(
                f"The training part of fold {number} has only one group. Use fewer folds or label more comments."
            )
    return FoldPlan(splits=splits, strategy=strategy, warnings=notes)


def _group_warnings(counts: dict[str, int], n_splits: int) -> list[str]:
    notes = []
    for group, count in counts.items():
        if count == 0:
            notes.append(f"Group '{group}' has no labelled examples, so the models cannot predict it.")
        elif count < TOO_FEW:
            notes.append(f"Group '{group}': too few examples ({count} labelled, fewer than {TOO_FEW}).")
        if 0 < count < n_splits:
            notes.append(
                f"Group '{group}' has {count} labelled example(s), fewer than {n_splits} folds, "
                "so it is missing from some test folds."
            )
    return notes


# --- Models ---------------------------------------------------------------------------------


class EncodedXGB(ClassifierMixin, BaseEstimator):
    """XGBoost with text labels, balanced sample weights and tolerance for missing groups.

    XGBoost wants labels 0..k-1 and has no class_weight, so this wrapper encodes the labels
    it is given, weights every row by the inverse frequency of its group (computed from the
    rows passed to fit, i.e. the training rows only) and decodes predictions back to the
    original group names. `classes_` holds the groups it saw, so a training part that lacks
    a group does not crash it.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        colsample_bytree: float = 0.5,
        random_state: int = SEED,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X: object, y: object) -> "EncodedXGB":
        encoder = LabelEncoder().fit(np.asarray(y, dtype=object))
        if len(encoder.classes_) < 2:
            raise TrainError("XGBoost needs at least 2 groups in the training rows.")
        codes = encoder.transform(np.asarray(y, dtype=object))
        self.encoder_ = encoder
        self.classes_ = encoder.classes_
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            colsample_bytree=self.colsample_bytree,
            tree_method="hist",
            n_jobs=1,
            random_state=self.random_state,
            verbosity=0,
        )
        self.model_.fit(X, codes, sample_weight=compute_sample_weight("balanced", codes))
        return self

    def predict_proba(self, X: object) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: object) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_model(name: str, seed: int = SEED) -> Pipeline:
    """A new, unfitted Pipeline: features first (fitted on training rows only), then the model."""
    if name == "logreg":
        model: BaseEstimator = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=seed
        )
    elif name == "xgboost":
        model = EncodedXGB(random_state=seed)
    else:
        raise TrainError(f"Unknown model {name!r}. Choose one of: {', '.join(MODELS)}.")
    return Pipeline([("features", build_features()), ("model", model)])


def _inputs(table: pd.DataFrame) -> pd.DataFrame:
    return table[["comment_id", "text", "is_mixed_language"]].reset_index(drop=True)


def _fit_fold(
    name: str,
    train: pd.DataFrame,
    seed: int = SEED,
    grid: dict[str, list[object]] | None = None,
) -> tuple[Pipeline, dict[str, object]]:
    """Fit one model on `train` only, tuning the grid with an inner cross-validation.

    The inner folds are made from `train` alone, so nothing outside it is used. If inner folds
    cannot be made (too few comments), tuning is skipped and the note says so.
    Returns (fitted Pipeline, {"tuned": bool, "params": {...}, "note": str}).
    """
    train = train.reset_index(drop=True)
    X, y = _inputs(train), train["label"]
    grid = GRIDS[name] if grid is None else grid
    model = build_model(name, seed)
    info: dict[str, object] = {"tuned": False, "params": {}, "note": ""}

    plan = None
    if grid:
        try:
            plan = make_folds(train, INNER_SPLITS, seed)
        except TrainError as error:
            info["note"] = f"Tuning skipped, default settings used: {error}"
    try:
        if plan is None:
            return model.fit(X, y), info
        search = GridSearchCV(model, grid, cv=plan.splits, scoring=SCORER, refit=True, n_jobs=1, error_score="raise")
        search.fit(X, y)
    except TrainError:
        raise
    except ValueError as error:
        if "empty vocabulary" in str(error):
            raise TrainError(
                "The features could not be built: every comment in the training part is empty or emoji-only."
            ) from error
        raise TrainError(f"Training {name} failed ({type(error).__name__}).") from error
    info.update(tuned=True, params=_jsonable(search.best_params_))
    return search.best_estimator_, info


def _jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# --- Out-of-fold predictions ----------------------------------------------------------------


def _out_of_fold(
    table: pd.DataFrame,
    plan: FoldPlan,
    seed: int,
    grids: dict[str, dict[str, list[object]]],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    """Predict every comment once per model, from a model trained on the other folds."""
    frames: list[pd.DataFrame] = []
    fold_params: list[dict[str, object]] = []
    fold_of = np.empty(len(table), dtype=int)
    for name in MODELS:
        for number, (train_rows, test_rows) in enumerate(plan.splits, start=1):
            fitted, info = _fit_fold(name, table.iloc[train_rows], seed, grids[name])
            predicted = fitted.predict(_inputs(table.iloc[test_rows]))
            frames.append(
                pd.DataFrame(
                    {
                        "comment_id": table["comment_id"].iloc[test_rows].to_numpy(),
                        "group": [str(group) for group in predicted],
                        "model": name,
                    }
                )
            )
            fold_of[test_rows] = number
            fold_params.append({"model": name, "fold": number, **info})
    predictions = pd.concat(frames, ignore_index=True)
    predictions["model"] = pd.Categorical(predictions["model"], categories=list(MODELS), ordered=True)
    predictions = predictions.sort_values(["model", "comment_id"], kind="stable").reset_index(drop=True)
    predictions["model"] = predictions["model"].astype(str)
    if not predictions["group"].isin(GROUPS).all():
        raise TrainError("A model returned a group that is not one of the 7 groups.")
    folds = pd.DataFrame({"comment_id": table["comment_id"].to_numpy(), "fold": fold_of})
    return predictions, folds, fold_params


# --- Saving ---------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _table_hash(table: pd.DataFrame) -> str:
    """Hash of the training table (ids, video, text, flag, label), independent of row order."""
    canonical = table[["comment_id", "video_id", "text", "is_mixed_language", "label"]]
    canonical = canonical.sort_values("comment_id", kind="stable")
    return hashlib.sha256(canonical.to_csv(index=False).encode("utf-8")).hexdigest()


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("scikit-learn", "xgboost", "numpy", "pandas", "scipy", "joblib"):
        versions[package] = metadata.version(package)
    return versions


def _save_model(
    name: str, fitted: Pipeline, info: dict[str, object], base: dict[str, object], models_dir: Path
) -> dict[str, Path]:
    """Write models/<name>.joblib and models/<name>.json (each via a temp file, then renamed)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    meta_path = models_dir / f"{name}.json"
    temp_model = models_dir / f"{name}.joblib.tmp"
    temp_meta = models_dir / f"{name}.json.tmp"

    joblib.dump(fitted, temp_model)
    meta = {
        "model": name,
        "classes": [str(group) for group in fitted.named_steps["model"].classes_],
        "grid": _jsonable(base["grids"][name]),  # type: ignore[index]
        "chosen_params": info["params"],
        "tuned": info["tuned"],
        "tuning_note": info["note"],
        **{key: value for key, value in base.items() if key != "grids"},
        "model_file": model_path.name,
        "model_file_sha256": _sha256_file(temp_model),
    }
    temp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp_model, model_path)
    os.replace(temp_meta, meta_path)
    return {f"{name}_model": model_path, f"{name}_metadata": meta_path}


def write_oof(result: TrainResult, path: Path = OOF_PATH) -> Path:
    """Write the out-of-fold predictions (comment_id, group, model). Smoke tests are refused.

    Also writes a small file next to it (same name, .json) that says which labels file the
    predictions came from (hash), whether the data is synthetic, and how many comments there
    are, so score.py can refuse predictions made from other labels. The predictions are written
    first: if the run stops in between, the old .json no longer matches and score.py refuses.
    """
    if result.smoke_test:
        raise TrainError("A smoke test writes no files.")
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    result.predictions.to_csv(temp, index=False)
    os.replace(temp, path)

    meta = {
        "format_version": 1,
        "labels_file": result.labels_file,
        "labels_file_sha256": result.labels_file_sha256,
        "n_comments": len(result.folds),
        "models": list(MODELS),
        "synthetic": result.synthetic,
        "n_splits": result.info["n_splits"],
        "seed": result.info["seed"],
        "cv_strategy": result.strategy,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path = path.with_suffix(".json")
    temp_meta = meta_path.with_name(meta_path.name + ".tmp")
    temp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp_meta, meta_path)
    return path


# --- The whole run --------------------------------------------------------------------------


def train(
    comments: pd.DataFrame,
    labels_path: str | Path,
    *,
    synthetic: bool,
    data_dir: Path = DATA_DIR,
    models_dir: Path | None = None,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
    allow_incomplete: bool = False,
    smoke_test: bool = False,
    save_models: bool = True,
    grids: dict[str, dict[str, list[object]]] | None = None,
    comments_source: str | None = None,
) -> TrainResult:
    """Cross-validate logistic regression and XGBoost on the hand labels, then save both models.

    `synthetic` must say whether the comments and labels are synthetic; it is recorded in the
    metadata and printed in the summary. See the module docstring for the steps.
    """
    if not isinstance(synthetic, bool):
        raise TrainError("Say whether the data is synthetic: synthetic=True or synthetic=False.")
    grids = GRIDS if grids is None else grids
    missing_grids = [name for name in MODELS if name not in grids]
    if missing_grids:
        raise TrainError(f"No tuning grid given for: {', '.join(missing_grids)}.")
    save_models = save_models and not smoke_test
    models_dir = MODELS_DIR if models_dir is None else Path(models_dir)

    labels = load_labels(labels_path, data_dir, smoke_test)
    table, report = join_labels(comments, labels, allow_incomplete)
    if table.empty:
        raise TrainError("No labelled comments were found. Check that the comment_ids match.")

    counts = {group: int((table["label"] == group).sum()) for group in GROUPS}
    plan = make_folds(table, n_splits, seed)
    notes = _group_warnings(counts, n_splits) + plan.warnings
    predictions, folds, fold_params = _out_of_fold(table, plan, seed, grids)

    saved: dict[str, Path] = {}
    if save_models:
        base: dict[str, object] = {
            "format_version": 1,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_training_comments": len(table),
            "class_counts": counts,
            "labels_file": labels.attrs["name"],
            "labels_file_sha256": labels.attrs["sha256"],
            "training_table_sha256": _table_hash(table),
            "comments_source": comments_source,
            "synthetic": synthetic,
            "seed": seed,
            "cv_strategy": plan.strategy,
            "n_splits": n_splits,
            "inner_splits": INNER_SPLITS,
            "versions": _library_versions(),
            "grids": grids,
            "note": "Scores come only from the out-of-fold predictions, never from this model's "
            "own training comments.",
        }
        finals = {name: _fit_fold(name, table, seed, grids[name]) for name in MODELS}
        for name, (fitted, info) in finals.items():
            saved.update(_save_model(name, fitted, info, base, models_dir))

    return TrainResult(
        predictions=predictions,
        folds=folds,
        fold_params=fold_params,
        strategy=plan.strategy,
        class_counts=counts,
        warnings=notes,
        problems=report["problems"],  # type: ignore[arg-type]
        info={
            "training_comments": len(table),
            "n_splits": n_splits,
            "comments_without_label": report["comments_without_label"],  # type: ignore[dict-item]
            "empty_text": report["empty_text"],  # type: ignore[dict-item]
            "seed": seed,
        },
        saved=saved,
        synthetic=synthetic,
        smoke_test=smoke_test,
        labels_file=labels.attrs["name"],
        labels_file_sha256=labels.attrs["sha256"],
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Train logreg and XGBoost on the hand labels.")
    parser.add_argument("--comments", required=True, help="the comments file (.csv/.xlsx) in data/")
    parser.add_argument("--labels", default=str(DATA_DIR / "labels.csv"))
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--synthetic", action="store_true", help="the data is synthetic")
    kind.add_argument("--real", action="store_true", help="the data is real")
    parser.add_argument("--folds", type=int, default=N_SPLITS)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="only check that the code runs")
    parser.add_argument("--no-save", action="store_true", help="do not save models")
    args = parser.parse_args(argv)
    try:
        comments = load_comments(args.comments)
        result = train(
            comments,
            args.labels,
            synthetic=args.synthetic,
            n_splits=args.folds,
            allow_incomplete=args.allow_incomplete,
            smoke_test=args.smoke_test,
            save_models=not args.no_save,
            comments_source=Path(args.comments).name,
        )
        print(result.summary())
        if not result.smoke_test:
            print(f"Out-of-fold predictions: {write_oof(result).name} (and its .json)")
    except (TrainError, CollectorError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
