"""Use a model saved by backend/ml/train.py to give each comment a group.

predict_comments() works like sorter.sort_comments() does for Gemma: it appends
`comment_id, group, is_mixed_language, model` rows to data/results.csv, with `model` set to
`logreg` or `xgboost`. A comment already predicted by the same model is not predicted again.
Rows from other models are never touched.

Safe loading. A file saved by joblib can run code when it is loaded, so load_model():
- loads only models/<name>.joblib for name `logreg` or `xgboost`, only inside models/;
- compares the SHA-256 of the file with the hash saved next to it BEFORE loading, and loads
  exactly the bytes it hashed;
- refuses a model saved with a different scikit-learn or xgboost version (retrain instead).
Never load a model file from anywhere else.

Read this before using the output. The model saved by train.py was fitted on ALL the labelled
comments. Its predictions for those comments are in-sample and say nothing about accuracy.
Scores come only from data/oof_predictions.csv (out-of-fold, written by train.py). Never score
from data/results.csv.

class_probabilities() returns the model's class probabilities for a review list. They are never
reported as accuracy or as a score. This file never counts, never writes a report, never prints
comment text and never talks to Gemma.

Run: python -m backend.ml.predict --comments data/sample.csv --model logreg
"""

import argparse
import hashlib
import io
import json
import sys
from dataclasses import dataclass
from importlib import metadata as library_metadata
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.collector import DATA_DIR, CollectorError, load_comments
from backend.groups import GROUPS
from backend.ml.features import to_flag, to_text

# EncodedXGB must be importable here: the saved XGBoost pipeline refers to it by name.
from backend.ml.train import MODELS, MODELS_DIR, EncodedXGB  # noqa: F401

RESULTS_PATH: Path = DATA_DIR / "results.csv"
# The same four columns sorter.py writes. tests/test_predict.py checks the two stay equal.
RESULT_COLUMNS: list[str] = ["comment_id", "group", "is_mixed_language", "model"]
METADATA_FORMAT = 1
# A pickle is only trusted when these libraries match the ones that saved it.
CHECKED_LIBRARIES = ("scikit-learn", "xgboost")


class PredictError(ValueError):
    """A model or results file cannot be used. The message never contains comment text."""


@dataclass(frozen=True)
class LoadedModel:
    name: str
    pipeline: Pipeline
    metadata: dict[str, object]


# --- Loading a model we trained ------------------------------------------------------------


def load_model(name: str, models_dir: Path | None = None) -> LoadedModel:
    """Load models/<name>.joblib after checking its metadata, location, hash and versions."""
    if name not in MODELS:
        raise PredictError(f"Unknown model {name!r}. Choose one of: {', '.join(MODELS)}.")
    folder = Path(MODELS_DIR if models_dir is None else models_dir)
    meta_path = folder / f"{name}.json"
    if not meta_path.is_file():
        raise PredictError(
            f"No saved model '{name}' (missing {meta_path.name}). Run backend/ml/train.py first."
        )
    meta = _read_metadata(meta_path, name)

    if meta.get("model_file") != f"{name}.joblib":
        raise PredictError(f"{meta_path.name}: model_file must be '{name}.joblib'.")
    model_path = folder / f"{name}.joblib"
    if not model_path.is_file():
        raise PredictError(f"No saved model '{name}' (missing {model_path.name}). Run backend/ml/train.py first.")
    resolved = model_path.resolve()
    if not resolved.is_relative_to(folder.resolve()):
        raise PredictError(f"{model_path.name}: the model file must be inside the models folder.")

    data = resolved.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta.get("model_file_sha256"):
        raise PredictError(
            f"{model_path.name} does not match its saved hash, so it was changed or damaged. "
            "It was not loaded. Retrain with backend/ml/train.py."
        )
    _check_versions(meta, meta_path.name)

    try:
        pipeline = joblib.load(io.BytesIO(data))
    except Exception as error:  # unpickling can raise almost anything
        raise PredictError(f"{model_path.name} is damaged and could not be loaded ({type(error).__name__}).") from error
    classes = [str(group) for group in getattr(pipeline, "classes_", [])]
    if (
        not isinstance(pipeline, Pipeline)
        or not classes
        or not set(classes) <= set(GROUPS)
        or classes != meta.get("classes")
    ):
        raise PredictError(f"{model_path.name} is not a model trained by train.py (unexpected content).")
    return LoadedModel(name=name, pipeline=pipeline, metadata=meta)


def _read_metadata(path: Path, name: str) -> dict[str, object]:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise PredictError(f"{path.name} could not be read as JSON.") from error
    if not isinstance(meta, dict) or meta.get("model") != name or meta.get("format_version") != METADATA_FORMAT:
        raise PredictError(f"{path.name} is not metadata saved by train.py for model '{name}'.")
    return meta


def _check_versions(meta: dict[str, object], file_name: str) -> None:
    saved = meta.get("versions")
    if not isinstance(saved, dict):
        raise PredictError(f"{file_name}: the library versions are missing.")
    for library in CHECKED_LIBRARIES:
        installed = library_metadata.version(library)
        if saved.get(library) != installed:
            raise PredictError(
                f"The model was saved with {library} {saved.get(library)} but {installed} is installed. "
                "Retrain with backend/ml/train.py."
            )


# --- Predicting -------------------------------------------------------------------------------


def predict_comments(
    table: pd.DataFrame,
    name: str,
    *,
    models_dir: Path | None = None,
    results_path: Path | None = None,
    loaded: LoadedModel | None = None,
) -> pd.Series:
    """Predict one group per row of the collector's table and save new ones to results.csv.

    Returns one group per row, same index, including answers saved earlier. A comment_id
    seen twice is predicted once (the first row's text is used).
    """
    return _predict(table, name, models_dir, results_path, loaded)[0]


def _predict(
    table: pd.DataFrame,
    name: str,
    models_dir: Path | None,
    results_path: Path | None,
    loaded: LoadedModel | None,
) -> tuple[pd.Series, int]:
    _check_table(table)
    path = Path(RESULTS_PATH if results_path is None else results_path)
    model = loaded if loaded is not None else load_model(name, models_dir)
    cache = _load_cache(path, name)

    ids = table["comment_id"].astype(str).str.strip()
    new_rows = ~ids.isin(cache) & ~ids.duplicated()
    count = int(new_rows.sum())
    if count:
        inputs = _inputs(table[new_rows.to_numpy()])
        groups = [str(group) for group in model.pipeline.predict(inputs)]
        if not set(groups) <= set(GROUPS):
            raise PredictError("The model returned a group that is not one of the 7 groups.")
        rows = pd.DataFrame(
            {
                "comment_id": inputs["comment_id"].to_numpy(),
                "group": groups,
                "is_mixed_language": inputs["is_mixed_language"].astype(bool).to_numpy(),
                "model": name,
            }
        )[RESULT_COLUMNS]
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(path, mode="a", header=not path.exists(), index=False)
        cache.update(zip(rows["comment_id"], rows["group"]))
    return pd.Series([cache[i] for i in ids], index=table.index, name="group"), count


def class_probabilities(
    table: pd.DataFrame,
    name: str,
    *,
    models_dir: Path | None = None,
    loaded: LoadedModel | None = None,
) -> pd.DataFrame:
    """comment_id plus one probability column per group (groups.py order; 0.0 if never seen).

    For a review list only. Never report these as accuracy or as a score.
    """
    _check_table(table)
    model = loaded if loaded is not None else load_model(name, models_dir)
    inputs = _inputs(table)
    chosen = model.pipeline.predict_proba(inputs)
    out = pd.DataFrame(0.0, index=range(len(inputs)), columns=list(GROUPS))
    for position, group in enumerate(model.pipeline.classes_):
        out[str(group)] = chosen[:, position]
    out.insert(0, "comment_id", inputs["comment_id"].to_numpy())
    return out


def _check_table(table: pd.DataFrame) -> None:
    if not isinstance(table, pd.DataFrame):
        raise PredictError("The comment table must be a pandas table.")
    missing = [col for col in ("comment_id", "text") if col not in table.columns]
    if missing:
        raise PredictError(f"The comment table is missing column(s): {', '.join(missing)}.")


def _inputs(table: pd.DataFrame) -> pd.DataFrame:
    flags = table["is_mixed_language"] if "is_mixed_language" in table.columns else [False] * len(table)
    return pd.DataFrame(
        {
            "comment_id": table["comment_id"].astype(str).str.strip().to_numpy(),
            "text": [to_text(value) for value in table["text"]],
            "is_mixed_language": [to_flag(value) for value in flags],
        }
    )


def _load_cache(path: Path, model: str) -> dict[str, str]:
    """{comment_id: group} for rows this model already predicted. Checks the file is usable."""
    if not path.exists():
        return {}
    try:
        saved = pd.read_csv(path, dtype={"comment_id": str, "group": str, "model": str})
    except pd.errors.EmptyDataError:
        raise PredictError(f"Results file {path.name} is empty. Delete it or restore its header.") from None
    if list(saved.columns) != RESULT_COLUMNS:
        raise PredictError(
            f"Results file {path.name} has a different header. Expected: {', '.join(RESULT_COLUMNS)}."
        )
    mine = saved[saved["model"] == model]
    bad = mine[~mine["group"].isin(GROUPS)]
    if not bad.empty:
        raise PredictError(
            f"Results file {path.name} has a group that is not one of the 7 groups "
            f"(comment_id {str(bad['comment_id'].iloc[0])!r}, model {model!r})."
        )
    cache: dict[str, str] = {}
    for comment_id, group in zip(mine["comment_id"], mine["group"]):
        cache.setdefault(comment_id, group)
    return cache


# --- Command line ------------------------------------------------------------------------------


def banner(loaded: LoadedModel) -> list[str]:
    lines = []
    if loaded.metadata.get("synthetic"):
        lines.append("SYNTHETIC DATA - this model was trained on synthetic comments, not real ones.")
    lines.append(
        "Note: predictions for comments this model trained on are in-sample. "
        "Never score from results.csv; use the out-of-fold file."
    )
    return lines


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Predict groups with a saved logreg or XGBoost model.")
    parser.add_argument("--comments", required=True, help="the comments file (.csv/.xlsx) in data/")
    parser.add_argument("--model", choices=[*MODELS, "both"], default="both")
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--results", default=None)
    args = parser.parse_args(argv)
    names = list(MODELS) if args.model == "both" else [args.model]
    try:
        comments = load_comments(args.comments)
        for name in names:
            loaded = load_model(name, args.models_dir)
            for line in banner(loaded):
                print(line)
            _, new = _predict(comments, name, args.models_dir, args.results, loaded)
            print(f"{name}: {new} new prediction(s), {len(comments) - new} already saved or repeated.")
    except (PredictError, CollectorError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
