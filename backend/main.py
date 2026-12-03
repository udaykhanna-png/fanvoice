"""The API the frontend calls. It connects the other files and does nothing else.

Routes (JSON in, JSON out, every body checked by a Pydantic model):
    POST /sort          start sorting the comments in the background (202), one sort at a time
    GET  /sort/status   how the last sort is going: idle, running, done or failed
    GET  /results       the counted tables from counts.py
    GET  /report        the written report, numbers checked by report.py
    GET  /score         every model compared with the hand labels (score.py), or "not available"
    GET  /datasets      the demo comments and the sets that were added; POST /upload, POST /paste add one
                        (always saying real or synthetic); POST /datasets/<id>/activate shows one;
                        DELETE /datasets/<id> removes one (never the demo)
    GET  /status        can sorting start? Is the trained logreg model there? Is the AI model there?
                        (ai.py checks the model server; no prompt is sent)
    GET  /              the web page itself (the files in frontend/), so one address does everything

Who sorts (open decision 4, settled 2026-11-29): the trained logreg model by default, through ml/predict.py,
with no AI model involved. The Gemma models can still sort when chosen, through sorter.py. Only Gemma writes
the report.

What this file never does:
    * talk to the AI itself. Gemma sorting goes through sorter.py, the report through report.py.
    * counting, ranking or arithmetic. That is counts.py.
    * return comment text, usernames or raw rows. Response models list their fields one by one,
      so anything else is dropped, and error messages never hold comment text. The one exception:
      GET /results quotes the few most-liked complaints (top_complaints, at most 3, cut to 280
      characters), from the collector's cleaned text, which has no usernames and @user for mentions.
    * take a file path from a request. The comments file is a setting, or a set added through datasets.py
      (the body of /upload is the file's bytes; its name is only used for the ending and a display name).
    * read the synthetic generator's answer key. It never opens the hand labels itself either:
      /score (and the "labelled" pick of /sort) pass the file named in the FANVOICE_LABELS_FILE
      setting to score.py, which refuses the answer key. Without that setting /score says
      "not available" and scores nothing.
    * serve anything but the files in frontend/ (the data folder is never served).
    * listen on any address except 127.0.0.1.

Settings come from the environment or the project's .env file (all optional):
    FANVOICE_DATA_FILE          comments file inside data/            default sample_synth.csv
    FANVOICE_DATA_IS_SYNTHETIC  true or false                          default true
    FANVOICE_LABELS_FILE        hand labels file inside data/ (for /score)  default none
    FANVOICE_SORT_WORKERS       comments sent to the model at once       default 1 (see RULES.md before raising it)
    FANVOICE_FRONTEND_ORIGINS   comma list of local frontend origins   default 127.0.0.1:8080, localhost:8080
    FANVOICE_PORT               port for `python -m backend.main`      default 8000
    FANVOICE_MODEL              the Gemma model (read by ai.py); it writes the report
    FANVOICE_SORT_MODEL         who sorts when the request names no model  default logreg

Run (one worker only, because the sort job lives in memory), then open http://127.0.0.1:8000:
    .venv/bin/python -m backend.main          add --open to open the browser for you
"""

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import webbrowser
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from dotenv import load_dotenv
from fastapi import Body, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import ai, collector, counts, datasets, report, score, sorter
from backend.groups import GROUPS
from backend.synth import SYNTHETIC_BANNER
from backend.synth import TOPIC_KEYWORDS as SYNTH_TOPIC_KEYWORDS

logger = logging.getLogger("fanvoice")

LOCAL_HOST: str = "127.0.0.1"
ALLOWED_HOSTS: list[str] = ["127.0.0.1", "localhost"]
DEFAULT_PORT: int = 8000
DEFAULT_ORIGINS: tuple[str, ...] = ("http://127.0.0.1:8080", "http://localhost:8080")
ORIGIN_PATTERN = re.compile(r"^http://(127\.0\.0\.1|localhost)(:\d{1,5})?$")

FRONTEND_DIR: Path = Path(__file__).resolve().parent.parent / "frontend"
SAMPLE_SEED: int = 42          # the random pick of /sort is the same every time
OPEN_BROWSER_AFTER_SECONDS: float = 1.5
FRONTEND_SUFFIXES: frozenset[str] = frozenset({".html", ".js", ".css", ".md"})

DEFAULT_COMMENTS_FILE: str = "sample_synth.csv"
RESULTS_FILE: str = "results.csv"
OOF_FILE: str = "oof_predictions.csv"  # out-of-fold predictions written by backend/ml/train.py

MODELS_DIR: Path = Path(__file__).resolve().parent.parent / "models"   # where ml/train.py saves its models

# Who may sort: the trained logreg model (the default, open decision 4) and the Gemma models.
# Only Gemma writes the report. xgboost only appears in the results file (ml/predict.py run by hand).
GEMMA_MODELS: tuple[str, ...] = tuple(ai.ALLOWED_MODELS)
ML_SORT_MODELS: tuple[str, ...] = ("logreg",)
SORT_MODELS: tuple[str, ...] = (*ML_SORT_MODELS, *GEMMA_MODELS)
RESULT_MODELS: tuple[str, ...] = (*SORT_MODELS, "xgboost")
DEFAULT_SORT_MODEL: str = "logreg"
SORT_MODEL_ENV_VAR: str = "FANVOICE_SORT_MODEL"
TRAIN_COMMAND: str = ".venv/bin/python -m backend.ml.train"
PERIODS: tuple[str, ...] = tuple(counts.PERIODS)

MAX_TOP_N: int = 50
MAX_BODY_BYTES: int = 4096
# Routes that take a bigger body: the uploaded file, and pasted text (up to 4 bytes per character).
BODY_LIMITS: dict[str, int] = {"/upload": datasets.MAX_UPLOAD_BYTES, "/paste": datasets.MAX_PASTE_CHARS * 4 + 4096}
MAX_COMMENTS_PER_SORT: int = 20_000
SORT_CHUNK_SIZE: int = 25
ML_CHUNK_SIZE: int = 500        # logreg answers in milliseconds, so bigger chunks mean fewer file writes
REPORT_CACHE_SIZE: int = 8
RESULTS_READ_ATTEMPTS: int = 3
RESULTS_RETRY_SECONDS: float = 0.2
MAX_MESSAGE_CHARS: int = 400
MAX_QUOTE_CHARS: int = 280      # the longest complaint quote GET /results sends

CHECK_NOTE: str = (
    "Every number in this report was found in the counted tables. That does not prove it is "
    "attached to the right fact. A person should read the report before it is used."
)
SCORE_UNAVAILABLE: str = (
    "Scores are not available yet: no hand labels file is set. Put the finished hand labels in "
    "data/ and set FANVOICE_LABELS_FILE to its name. No numbers are shown rather than made-up ones."
)
SCORE_FOR_ADDED_SET: str = (
    "This set has no hand labels yet, so it cannot be scored. To make some, run "
    "'.venv/bin/python -m backend.labelsheet --set {id} --count 150' (use a smaller number for a small set) "
    "to get two blank label sheets, have two people label them separately, then merge them with "
    "'.venv/bin/python -m backend.labelmerge merge --set {id} --a A_done.xlsx --b B_done.xlsx'. "
    "No numbers are shown rather than made-up ones."
)
SCORE_NOTE_SYNTHETIC: str = (
    "Every model is scored on the same labelled comments. Not real-world accuracy if the data is synthetic."
)
SCORE_NOTE_ADDED_SET: str = (
    "Every model is scored on the same hand-labelled comments from this set. The two classical models are "
    "not scored here: they have no predictions for this set."
)
SCORE_FILE_MISSING: str = (
    "Scores are not available yet: the hand labels file named in FANVOICE_LABELS_FILE was not "
    "found in the data folder. No numbers are shown rather than made-up ones."
)

_TRUE_WORDS = frozenset({"true", "1", "yes"})
_FALSE_WORDS = frozenset({"false", "0", "no"})
_PLAIN_NUMBER = re.compile(r"^\d[\d.,]*\s?(%|percent)?$", re.IGNORECASE)

SortState = Literal["idle", "running", "done", "failed"]
SortPick = Literal["first", "random", "labelled"]
# Which comments a results view covers. The two samples are the same fixed samples the sorter picks.
ResultScope = Literal["all", "random-300", "random-1000", "labelled"]


# --- Settings ------------------------------------------------------------------------------------

class SettingsError(ValueError):
    """A setting is wrong. The message names the setting."""


class Settings(BaseModel):
    """Where the data is and who may call the API. Checked when the app starts."""
    model_config = ConfigDict(frozen=True)

    data_dir: Path = collector.DATA_DIR
    comments_file: str = DEFAULT_COMMENTS_FILE
    results_file: str = RESULTS_FILE
    oof_file: str = OOF_FILE
    labels_file: str | None = None
    synthetic: bool = True
    sort_workers: int = Field(default=1, ge=1, le=sorter.MAX_WORKERS)
    frontend_dir: Path = FRONTEND_DIR
    models_dir: Path = MODELS_DIR
    frontend_origins: tuple[str, ...] = DEFAULT_ORIGINS
    port: int = Field(default=DEFAULT_PORT, ge=1024, le=65535)

    @field_validator("comments_file", "labels_file")
    @classmethod
    def _bare_file_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        name = value.strip()
        suffix = Path(name).suffix.lower()
        if (not name or name in {".", ".."} or "/" in name or "\\" in name
                or Path(name).name != name):
            raise ValueError("must be a file name only, not a path. The file must be inside data/.")
        if suffix not in collector.ALLOWED_SUFFIXES:
            raise ValueError("must be a .csv or .xlsx file.")
        return name

    @field_validator("frontend_origins")
    @classmethod
    def _local_origins(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(origin.strip().rstrip("/") for origin in value if origin.strip())
        if not cleaned:
            raise ValueError("needs at least one local frontend address.")
        for origin in cleaned:
            if not ORIGIN_PATTERN.match(origin):
                raise ValueError(
                    f"{origin!r} is not allowed. Only http://127.0.0.1:<port> and "
                    "http://localhost:<port> are accepted."
                )
        return cleaned

    @property
    def comments_path(self) -> Path:
        return self.data_dir / self.comments_file

    @property
    def results_path(self) -> Path:
        return self.data_dir / self.results_file

    @property
    def oof_path(self) -> Path:
        return self.data_dir / self.oof_file

    @property
    def labels_path(self) -> Path | None:
        return self.data_dir / self.labels_file if self.labels_file else None


def _parse_bool(name: str, raw: str) -> bool:
    word = raw.strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise SettingsError(f"{name} must be true or false. Got {raw!r}.")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read the settings from the environment (and .env), or from `env` when given."""
    if env is None:
        load_dotenv(ai.ENV_FILE, override=False)
        env = os.environ

    values: dict[str, object] = {}
    if env.get("FANVOICE_DATA_FILE", "").strip():
        values["comments_file"] = env["FANVOICE_DATA_FILE"]
    if env.get("FANVOICE_LABELS_FILE", "").strip():
        values["labels_file"] = env["FANVOICE_LABELS_FILE"]
    if env.get("FANVOICE_DATA_IS_SYNTHETIC", "").strip():
        values["synthetic"] = _parse_bool("FANVOICE_DATA_IS_SYNTHETIC", env["FANVOICE_DATA_IS_SYNTHETIC"])
    if env.get("FANVOICE_FRONTEND_ORIGINS", "").strip():
        values["frontend_origins"] = tuple(env["FANVOICE_FRONTEND_ORIGINS"].split(","))
    if env.get("FANVOICE_SORT_WORKERS", "").strip():
        try:
            values["sort_workers"] = int(env["FANVOICE_SORT_WORKERS"])
        except ValueError:
            raise SettingsError(
                f"FANVOICE_SORT_WORKERS must be a whole number. Got {env['FANVOICE_SORT_WORKERS']!r}."
            ) from None
    sort_model = env.get(SORT_MODEL_ENV_VAR, "").strip()
    if sort_model and sort_model not in SORT_MODELS:
        raise SettingsError(f"{SORT_MODEL_ENV_VAR} must be one of: {', '.join(SORT_MODELS)}. Got {sort_model!r}.")
    if env.get("FANVOICE_PORT", "").strip():
        try:
            values["port"] = int(env["FANVOICE_PORT"])
        except ValueError:
            raise SettingsError(f"FANVOICE_PORT must be a whole number. Got {env['FANVOICE_PORT']!r}.") from None
    try:
        return Settings(**values)
    except ValueError as err:
        problems = []
        for item in getattr(err, "errors", lambda: [])():
            where = ".".join(str(part) for part in item["loc"])
            problems.append(f"{where}: {str(item['msg']).removeprefix('Value error, ')}")
        raise SettingsError("; ".join(problems) or str(err)) from None


# --- Request and response models -----------------------------------------------------------------

class SortRequest(BaseModel):
    """Body of POST /sort. Both fields are optional."""
    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(default=None, description="Who sorts: logreg or a Gemma model. "
                                                       "Default: the FANVOICE_SORT_MODEL setting (logreg).")
    limit: int | None = Field(default=None, ge=1, le=MAX_COMMENTS_PER_SORT,
                              description="How many comments to sort (the first N, or N picked at random).")
    pick: SortPick = Field(
        default="first",
        description="Which comments: the first ones in the file, a fixed random sample (needs a limit), "
                    "or only the hand-labelled ones (needs FANVOICE_LABELS_FILE).",
    )

    @field_validator("model")
    @classmethod
    def _sort_model(cls, value: str | None) -> str | None:
        return _check_model(value, SORT_MODELS)


class ResultsQuery(BaseModel):
    """Query of GET /results."""
    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(default=None, description="Whose groups to count. "
                                                       "Default: the FANVOICE_SORT_MODEL setting (logreg).")
    period: Literal["W", "M"] = "W"
    top_n: int = Field(default=counts.DEFAULT_TOP_N, ge=1, le=MAX_TOP_N)
    scope: ResultScope = Field(
        default="all",
        description="Which comments to count: all of them (default), the fixed sample of 300 or 1,000 that "
                    "POST /sort picks, or only the hand-labelled ones.")

    @field_validator("model")
    @classmethod
    def _result_model(cls, value: str | None) -> str | None:
        return _check_model(value, RESULT_MODELS)


class ReportQuery(ResultsQuery):
    """Query of GET /report: the same, plus which Gemma model writes the text."""
    writer_model: str | None = Field(default=None, description="Gemma model that writes the report.")

    @field_validator("writer_model")
    @classmethod
    def _writer_model(cls, value: str | None) -> str | None:
        return _check_model(value, GEMMA_MODELS)


def _check_model(value: str | None, allowed: tuple[str, ...]) -> str | None:
    if value is None:
        return None
    name = value.strip()
    if name not in allowed:
        raise ValueError(f"Choose one of: {', '.join(allowed)}.")
    return name


class DataLabel(BaseModel):
    """Every data response says whether the data is synthetic (RULES.md, global rule 13)."""
    synthetic: bool
    banner: str | None = None


class GroupCountRow(BaseModel):
    group: str
    count: int
    mixed: int
    not_mixed: int
    share_pct: float


class TopRequestRow(BaseModel):
    rank: int
    topic: str
    comments: int
    likes: int
    mixed: int


class VideoRow(BaseModel):
    video_id: str
    video_title: str
    comments: int
    complaints: int
    complaint_pct: float


class TopComplaintRow(BaseModel):
    """One of the most-liked complaints. The only comment text the API sends, cut to MAX_QUOTE_CHARS."""
    rank: int
    video_id: str
    video_title: str
    likes: int
    text: str


class CoverageRow(BaseModel):
    item: str
    count: int


class ResultsResponse(DataLabel):
    model: str
    period: Literal["W", "M"]
    top_n: int
    scope: ResultScope = "all"
    sort_state: SortState
    group_counts: list[GroupCountRow]
    top_requests: list[TopRequestRow]
    complaints_per_video: list[VideoRow]
    most_complained: list[VideoRow]
    top_complaints: list[TopComplaintRow] = []
    complaint_group: str = counts.COMPLAINT_GROUP   # so the page never types a group name
    trend: list[dict[str, str | int]]
    topic_trend: list[dict[str, str | int]]
    coverage: list[CoverageRow]
    topics_note: str | None = None      # set when the topics were found automatically, or none were found


class SortStatus(DataLabel):
    state: SortState
    job_id: str | None = None
    model: str | None = None
    pick: SortPick | None = None
    processed: int = 0
    total: int = 0
    error_code: str | None = None
    error_message: str | None = None


class SourceRow(BaseModel):
    number: str
    table: str
    where: str


class ReportResponse(DataLabel):
    text: str
    model: str
    scope: ResultScope = "all"
    writer_model: str
    sort_state: SortState
    sources: list[SourceRow]
    example_ids: list[str]
    cached: bool = False
    check_note: str = CHECK_NOTE


class ScoreRow(BaseModel):
    model: str
    kind: str   # "gemma", "ml" or "baseline"
    n_scored: int
    accuracy: float | None = None
    macro_f1: float | None = None
    kappa: float | None = None


class GroupScoreRow(BaseModel):
    model: str
    group: str
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    support: int
    predicted: int
    note: str


class ScoreCoverageRow(BaseModel):
    model: str
    predictions_found: int
    labelled_covered: int
    in_shared_set: int


class ConfusionTable(BaseModel):
    model: str
    rows: list[list[int]]   # true group down, predicted group across, in the order of `groups`


class HumanAgreement(BaseModel):
    n: int
    agreement: float | None = None
    kappa: float | None = None
    disagreements: int
    note: str


class ScoreResponse(DataLabel):
    """Numbers from score.py, never comment text. Percent-like values are shares from 0 to 1."""
    available: bool = False
    message: str = SCORE_UNAVAILABLE
    n_labelled: int | None = None
    n_scored: int | None = None
    scores: list[ScoreRow] | None = None
    per_group: list[GroupScoreRow] | None = None
    groups: list[str] | None = None
    confusion: list[ConfusionTable] | None = None
    coverage: list[ScoreCoverageRow] | None = None
    human: HumanAgreement | None = None
    not_scored: dict[str, str] | None = None
    problems: dict[str, int] | None = None
    warnings: list[str] | None = None


class ModelStatus(BaseModel):
    name: str
    installed: bool


class StatusResponse(DataLabel):
    """Whether sorting can work right now, in one plain sentence. No comment text."""
    can_sort: bool
    model_server_running: bool
    default_model: str | None = None        # the Gemma model that writes the report
    default_sort_model: str = DEFAULT_SORT_MODEL
    brief_ready: bool = False               # can the Gemma model write the report right now?
    models: list[ModelStatus]
    comments_file: str
    comments_file_found: bool
    labels_file_set: bool
    sort_workers: int
    message: str


class DatasetInfo(BaseModel):
    id: str
    name: str
    synthetic: bool
    kind: str            # "demo", "upload" or "paste"
    comments: int | None = None
    created: str = ""
    active: bool = False


class DatasetsResponse(BaseModel):
    active: str
    datasets: list[DatasetInfo]


class UploadResponse(BaseModel):
    dataset: DatasetInfo
    cleaning: dict[str, int]
    datasets: list[DatasetInfo]


class PasteRequest(BaseModel):
    """Body of POST /paste. Whether the comments are real or synthetic must be said."""
    model_config = ConfigDict(extra="forbid")

    text: str = Field(max_length=datasets.MAX_PASTE_CHARS)
    synthetic: bool
    title: str | None = Field(default=None, max_length=200)


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


# --- Errors --------------------------------------------------------------------------------------

class ApiError(Exception):
    """An error to send to the caller: HTTP status, short code, one plain sentence."""

    def __init__(self, http_status: int, code: str, message: str, **extra: object) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.message = message
        self.extra = extra


def _error_response(http_status: int, code: str, message: str, **extra: object) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, **extra}}, status_code=http_status)


def _safe(message: object, data_dir: Path | None = None) -> str:
    """A message that is safe to send: local folder names shortened, length capped."""
    text = " ".join(str(message).split())
    if data_dir is not None:
        text = text.replace(str(data_dir), "data")
    text = text.replace(str(collector.DATA_DIR), "data")
    return text[:MAX_MESSAGE_CHARS]


def _log_unexpected(err: BaseException) -> None:
    """Log the exception class and where it happened. Never its message: it could hold text."""
    tb = err.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    where = f"{Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno}" if tb else "unknown"
    logger.error("Unexpected %s at %s", type(err).__name__, where)


# --- In-memory state -----------------------------------------------------------------------------

@dataclass
class SortJob:
    job_id: str
    model: str
    total: int
    pick: SortPick = "first"
    processed: int = 0
    state: SortState = "running"
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class Hub:
    """Everything that lives in memory. One per app, so tests never share state."""
    settings: Settings
    sort_lock: threading.Lock = field(default_factory=threading.Lock)
    report_lock: threading.Lock = field(default_factory=threading.Lock)
    job: SortJob | None = None
    thread: threading.Thread | None = None
    report_cache: dict[tuple, ReportResponse] = field(default_factory=dict)
    active_id: str = datasets.DEMO_ID     # which comment set the page is working on


def _hub(request: Request) -> Hub:
    return request.app.state.hub


def _active(hub: Hub) -> Settings:
    """The settings as they apply to the comment set in use: the demo file, or one that was added."""
    settings = hub.settings
    if hub.active_id == datasets.DEMO_ID:
        return settings
    try:
        info = datasets.get_dataset(settings.data_dir, hub.active_id)
    except datasets.DatasetError:
        hub.active_id = datasets.DEMO_ID          # the set was removed by hand: back to the demo
        return settings
    has_labels = (settings.data_dir / datasets.labels_file(info.id)).is_file()
    return settings.model_copy(update={
        "comments_file": datasets.comments_file(info.id), "results_file": datasets.results_file(info.id),
        "labels_file": datasets.labels_file(info.id) if has_labels else None,
        "oof_file": datasets.oof_file(info.id), "synthetic": info.synthetic,
    })


def _dataset_infos(hub: Hub) -> list[DatasetInfo]:
    settings = hub.settings
    demo = DatasetInfo(
        id=datasets.DEMO_ID, kind="demo", synthetic=settings.synthetic,
        name="Demo comments (made up)" if settings.synthetic else Path(settings.comments_file).stem,
    )
    added = [DatasetInfo(id=item.id, name=item.name, synthetic=item.synthetic, kind=item.kind,
                         comments=item.comments, created=item.created)
             for item in datasets.list_datasets(settings.data_dir)]
    found = [demo, *added]
    for item in found:
        item.active = item.id == hub.active_id
    if not any(item.active for item in found):
        hub.active_id = datasets.DEMO_ID
        demo.active = True
    return found


def _label(settings: Settings) -> dict[str, object]:
    return {"synthetic": settings.synthetic, "banner": SYNTHETIC_BANNER if settings.synthetic else None}


def _sort_status(hub: Hub) -> SortStatus:
    job = hub.job
    label = _label(_active(hub))
    if job is None:
        return SortStatus(state="idle", **label)
    return SortStatus(
        state=job.state, job_id=job.job_id, model=job.model, pick=job.pick, processed=job.processed,
        total=job.total, error_code=job.error_code, error_message=job.error_message, **label,
    )


def _sort_state(hub: Hub) -> SortState:
    return hub.job.state if hub.job is not None else "idle"


# --- Loading data --------------------------------------------------------------------------------

def _default_model() -> str:
    """The Gemma model that writes the report (and sorts when a Gemma model is asked for by name)."""
    try:
        return ai.get_model_name()
    except ai.AIError as err:
        raise ApiError(503, "model_unavailable", _safe(err)) from None


def _default_sort_model() -> str:
    """Who sorts when a request names no model. logreg unless FANVOICE_SORT_MODEL says otherwise."""
    name = os.environ.get(SORT_MODEL_ENV_VAR, "").strip() or DEFAULT_SORT_MODEL
    if name not in SORT_MODELS:
        raise ApiError(500, "bad_setting",
                       f"{SORT_MODEL_ENV_VAR} must be one of: {', '.join(SORT_MODELS)}. Got {name[:40]!r}.")
    return name


def _ml_model_ready(settings: Settings, name: str) -> bool:
    """Are the trained model and its metadata on disk? Only looks at the files; nothing is loaded."""
    return (settings.models_dir / f"{name}.joblib").is_file() and (settings.models_dir / f"{name}.json").is_file()


class _MLModelError(Exception):
    """The trained model cannot be used. The message says how to fix it and never holds comment text."""


def _ml_step(name: str, settings: Settings):  # noqa: ANN202
    """Load the trained model once and return a function that sorts one chunk with it."""
    try:
        from backend.ml import predict   # imported here so a missing ML library never stops the page
    except ImportError as err:
        raise _MLModelError(
            f"The ML code could not be loaded ({type(err).__name__}). On a Mac, XGBoost needs: brew install libomp"
        ) from None
    try:
        loaded = predict.load_model(name, settings.models_dir)
    except predict.PredictError as err:
        raise _MLModelError(f"{err} Command: {TRAIN_COMMAND}") from None

    def step(chunk: pd.DataFrame) -> None:
        predict.predict_comments(chunk, name, results_path=settings.results_path, loaded=loaded)

    return step


def _load_comments(settings: Settings) -> pd.DataFrame:
    path = settings.comments_path
    if not path.is_file():
        raise ApiError(
            404, "no_data_file",
            f"Comments file {settings.comments_file} was not found in the data folder. "
            "Set FANVOICE_DATA_FILE to a .csv or .xlsx file inside data/.",
        )
    try:
        return collector.load_comments(path, settings.data_dir)
    except collector.CollectorError as err:
        raise ApiError(500, "data_error", _safe(err, settings.data_dir)) from None


def _load_results(settings: Settings) -> pd.DataFrame:
    path = settings.results_path
    if not path.is_file():
        raise ApiError(404, "no_results", "No results yet. Sort some comments first (POST /sort).")
    for attempt in range(RESULTS_READ_ATTEMPTS):
        try:
            return counts.load_results(path)
        except pd.errors.ParserError:
            # The sorter may be adding a row right now. Try again in a moment.
            if attempt + 1 < RESULTS_READ_ATTEMPTS:
                time.sleep(RESULTS_RETRY_SECONDS)
        except ValueError as err:
            raise ApiError(500, "data_error", _safe(err, settings.data_dir)) from None
    raise ApiError(409, "results_busy",
                   "The results file is being written. Try again in a few seconds.")


AUTO_TOPICS_NOTE: str = (
    "These topics were found automatically from the words and word pairs that several people used in their "
    "content requests. They are rough: a person should read them."
)
NO_TOPICS_NOTE: str = (
    "No topic was named by at least two content requests, so there is no ranking yet. It needs more sorted comments."
)


def _topics(settings: Settings) -> dict[str, list[str]]:
    """The keyword list for these comments. Synthetic comments use the synthetic plan's keywords.

    Real comments use a keyword list only if someone replaced the synthetic one in counts.TOPIC_KEYWORDS;
    otherwise they get none here, and _build_tables finds topics from the requests themselves.
    """
    keywords = counts.TOPIC_KEYWORDS
    if settings.synthetic:
        return keywords or SYNTH_TOPIC_KEYWORDS
    return keywords if keywords and keywords != SYNTH_TOPIC_KEYWORDS else {}


def _build_tables(settings: Settings, model: str, period: str, top_n: int,
                  scope: str = "all") -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], str | None]:
    """The comments, the results, the counted tables, and a note about where the topics came from.

    With a scope other than "all", both the comments and the results are cut down to that part first, so every
    count, the coverage table and the report describe the same comments. The counting itself does not change.
    """
    comments = _load_comments(settings)
    results = _load_results(settings)
    present = {str(m).strip() for m in results["model"].dropna()}
    if model not in present:
        hint = " Sort with this model first (POST /sort)." if model in SORT_MODELS else ""
        found = ", ".join(sorted(present)) or "none"
        raise ApiError(404, "no_results",
                       f"No results for model {model!r} yet. Models in the results: {found}.{hint}")
    if scope != "all":
        comments = _scope_comments(settings, comments, scope)
        results = results[results["comment_id"].astype(str).isin(set(comments["comment_id"].astype(str)))]
    topics = _topics(settings)
    note: str | None = None
    try:
        if not topics and not settings.synthetic:
            topics = counts.discover_topics(comments, results, model)
            note = AUTO_TOPICS_NOTE if topics else NO_TOPICS_NOTE
        tables = counts.build_counts(comments, results, model, topics=topics,
                                     period=period, top_n=top_n)
    except ValueError as err:
        raise ApiError(500, "data_error", _safe(err, settings.data_dir)) from None
    return comments, results, tables, note


def _quote(text: object) -> str:
    """The comment as one line, cut to MAX_QUOTE_CHARS with an ellipsis."""
    line = " ".join(str(text).split()) if isinstance(text, str) else ""
    return line if len(line) <= MAX_QUOTE_CHARS else line[:MAX_QUOTE_CHARS - 1].rstrip() + "…"


def _top_complaints(comments: pd.DataFrame, table: pd.DataFrame) -> list[TopComplaintRow]:
    """counts.py ranked them (no text); only these rows get their text, looked up by comment_id."""
    unique = comments.drop_duplicates("comment_id")
    texts = dict(zip(unique["comment_id"].astype(str), unique["text"]))
    return [
        TopComplaintRow(rank=int(row["rank"]), video_id=str(row["video_id"]), video_title=str(row["video_title"]),
                        likes=int(row["likes"]), text=_quote(texts.get(str(row["comment_id"]))))
        for row in table.to_dict("records")
    ]


def _rows(frame: pd.DataFrame) -> list[dict[str, object]]:
    """A table as a list of plain dicts. NaN becomes null; numpy numbers become plain numbers."""
    return json.loads(frame.to_json(orient="records"))


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size)


# --- Sorting in the background ------------------------------------------------------------------

def _run_job(hub: Hub, job: SortJob, comments: pd.DataFrame, settings: Settings) -> None:
    """Sort in chunks, so progress can be shown and a failure keeps what was saved."""
    try:
        if job.model in ML_SORT_MODELS:
            step, size = _ml_step(job.model, settings), ML_CHUNK_SIZE
        else:
            size = SORT_CHUNK_SIZE * settings.sort_workers   # a bigger chunk keeps every worker busy

            def step(chunk: pd.DataFrame) -> None:
                sorter.sort_comments(chunk, model=job.model, results_path=settings.results_path,
                                     workers=settings.sort_workers)

        for start in range(0, len(comments), size):
            step(comments.iloc[start:start + size])
            job.processed = min(start + size, job.total)
        job.state = "done"
    except _MLModelError as err:
        job.error_code = "model_unavailable"
        job.error_message = _safe(err, settings.data_dir)
        job.state = "failed"
    except ai.AIError as err:
        job.error_code = "model_unavailable"
        job.error_message = _safe(err, settings.data_dir) + " Answers already saved are kept."
        job.state = "failed"
    except ValueError as err:
        job.error_code = "data_error"
        job.error_message = _safe(err, settings.data_dir)
        job.state = "failed"
    except Exception as err:  # noqa: BLE001 - last resort; the job must always end
        _log_unexpected(err)
        job.error_code = "internal_error"
        job.error_message = "Unexpected error while sorting. Answers already saved are kept."
        job.state = "failed"
    finally:
        hub.sort_lock.release()


def _check_origin(request: Request, settings: Settings) -> None:
    origin = request.headers.get("origin")
    # The page served by this backend asks from its own address, which the host check already
    # limited to 127.0.0.1 or localhost; the older 8080 page is in frontend_origins.
    own_origin = f"http://{request.headers.get('host', '')}"
    if origin is not None and origin not in settings.frontend_origins and origin != own_origin:
        raise ApiError(403, "origin_not_allowed", "Requests are accepted only from the local frontend.")


def _no_sort_running(hub: Hub) -> None:
    if hub.sort_lock.locked():
        raise ApiError(409, "sort_running", "A sort is running. Wait for it to finish, then try again.")


_DATASET_STATUS = {"too_large": 413, "not_found": 404, "too_many_sets": 409, "bad_id": 422}


def _dataset_error(err: datasets.DatasetError, data_dir: Path) -> ApiError:
    return ApiError(_DATASET_STATUS.get(err.code, 422), err.code, _safe(err, data_dir))


def _random_sample(comments: pd.DataFrame, size: int) -> pd.DataFrame:
    """The fixed random sample. The same comments every time, for sorting and for the results view."""
    return comments.sample(n=min(size, len(comments)), random_state=SAMPLE_SEED).sort_index()


def _labelled_comments(settings: Settings, comments: pd.DataFrame) -> pd.DataFrame:
    """Only the hand-labelled comments. Raises ApiError with a plain reason when it cannot."""
    labels_path = settings.labels_path
    if labels_path is None or not labels_path.is_file():
        raise ApiError(422, "no_labels",
                       "There is no hand labels file to pick from. Put the finished hand labels in data/ "
                       "and set FANVOICE_LABELS_FILE to its name.")
    try:
        wanted = set(score.labelled_ids(labels_path, settings.data_dir))
    except score.ScoreError as err:
        raise ApiError(422, "score_failed", _safe(err, settings.data_dir)) from None
    picked = comments[comments["comment_id"].astype(str).isin(wanted)]
    if picked.empty:
        raise ApiError(422, "no_comments", "None of the hand-labelled comments are in the comments file.")
    return picked


def _scope_comments(settings: Settings, comments: pd.DataFrame, scope: str) -> pd.DataFrame:
    """The comments a results view covers. "all" is every comment, as before."""
    if scope == "all":
        return comments
    if scope == "labelled":
        return _labelled_comments(settings, comments)
    return _random_sample(comments, int(scope.split("-", 1)[1]))


def _pick_comments(settings: Settings, comments: pd.DataFrame, body: SortRequest) -> pd.DataFrame:
    """The comments this sort should cover. Raises ApiError with a plain reason when it cannot."""
    if body.pick == "random":
        if body.limit is None:
            raise ApiError(422, "limit_needed", "A random sample needs a limit: say how many comments to sort.")
        return _random_sample(comments, body.limit)
    if body.pick == "labelled":
        comments = _labelled_comments(settings, comments)
    if body.limit is not None:
        return comments.head(body.limit)
    if len(comments) > MAX_COMMENTS_PER_SORT:
        raise ApiError(422, "too_many_comments",
                       f"The file has more than {MAX_COMMENTS_PER_SORT} comments. "
                       "Send a limit to sort only the first N.")
    return comments


def build_status(settings: Settings) -> StatusResponse:
    """Can sorting work now (with the default sorter)? Can the report be written? The AI model check is ai.py's."""
    ready = ai.readiness()
    sort_model = _default_sort_model()
    data_found = settings.comments_path.is_file()
    ml_ready = {name: _ml_model_ready(settings, name) for name in ML_SORT_MODELS}
    if sort_model in ML_SORT_MODELS:
        sorter_ready = ml_ready[sort_model]
        if sorter_ready:
            message = f"Ready: the trained {sort_model} model sorts, with no AI model needed."
        else:
            message = f"The trained {sort_model} model was not found in models/. Train it with: {TRAIN_COMMAND}"
        message += (f" The brief is written by {ready.default_model}." if ready.ready
                    else f" The brief needs the AI model: {ready.message}")
    else:
        sorter_ready = ready.ready
        message = ready.message
    if not data_found:
        message += f" The comments file {settings.comments_file} was not found in the data folder."
    return StatusResponse(
        can_sort=sorter_ready and data_found, model_server_running=ready.running,
        default_model=ready.default_model, default_sort_model=sort_model, brief_ready=ready.ready,
        models=[ModelStatus(name=name, installed=ml_ready[name]) for name in ML_SORT_MODELS]
        + [ModelStatus(name=name, installed=name in ready.installed) for name in GEMMA_MODELS],
        comments_file=settings.comments_file, comments_file_found=data_found,
        labels_file_set=settings.labels_file is not None, sort_workers=settings.sort_workers,
        message=message, **_label(settings),
    )


def _serve_frontend(app: FastAPI, folder: Path) -> None:
    """One GET route for each page file in frontend/ (and `/` for index.html). Nothing else is served.

    Exact routes instead of a catch-all, so a wrong method on an API route still says 405.
    """
    root = folder.resolve()
    if not root.is_dir():
        return

    def make(path: Path):  # noqa: ANN202
        def endpoint() -> FileResponse:
            return FileResponse(path, headers={"Cache-Control": "no-cache"})
        return endpoint

    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if (not path.is_file() or path.is_symlink() or path.suffix.lower() not in FRONTEND_SUFFIXES
                or any(part.startswith(".") for part in relative.parts)):
            continue
        url = "/" + relative.as_posix()
        app.add_api_route(url, make(path), methods=["GET"], include_in_schema=False)
        if url == "/index.html":
            app.add_api_route("/", make(path), methods=["GET"], include_in_schema=False)


# --- The app -------------------------------------------------------------------------------------

def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(
        title="FanVoice API",
        docs_url=None, redoc_url=None, openapi_url=None,   # the docs page loads scripts from a CDN
    )
    app.state.hub = Hub(settings=settings)

    # Added first = innermost. Order, outside to inside: host check, CORS, body size.
    @app.middleware("http")
    async def limit_body(request: Request, call_next):  # noqa: ANN001
        if request.method in {"POST", "PUT", "PATCH"}:
            length = request.headers.get("content-length", "0")
            limit = BODY_LIMITS.get(request.url.path, MAX_BODY_BYTES)
            if "transfer-encoding" in request.headers or not length.isdigit() or int(length) > limit:
                return _error_response(413, "too_large", f"The request body must be under {limit:,} bytes.")
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.frontend_origins),
        allow_methods=["GET", "POST"],   # DELETE is same-origin only: the page served by this backend
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, err: ApiError) -> JSONResponse:
        return _error_response(err.http_status, err.code, err.message, **err.extra)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, err: RequestValidationError) -> JSONResponse:
        details = []
        for item in err.errors():
            field_name = ".".join(str(p) for p in item["loc"] if p not in {"query", "body"})[:60]
            message = str(item["msg"]).removeprefix("Value error, ")[:200]
            details.append({"field": field_name or "body", "message": message})
        summary = "; ".join(f"{d['field']}: {d['message']}" for d in details)[:MAX_MESSAGE_CHARS]
        return _error_response(422, "invalid_request", f"The request is not valid. {summary}",
                               details=details)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, err: StarletteHTTPException) -> JSONResponse:
        names = {404: ("not_found", "There is no such route."),
                 405: ("method_not_allowed", "That method is not allowed on this route.")}
        code, message = names.get(err.status_code, ("http_error", "The request could not be handled."))
        return _error_response(err.status_code, code, message)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, err: Exception) -> JSONResponse:
        _log_unexpected(err)
        return _error_response(500, "internal_error", "Unexpected error. See the server log.")

    error_models = {code: {"model": ErrorResponse} for code in (404, 409, 422, 500, 502, 503)}

    @app.post("/sort", status_code=202, response_model=SortStatus, responses=error_models)
    def start_sort(request: Request,
                   body: Annotated[SortRequest | None, Body()] = None) -> SortStatus:
        """Start sorting in the background. Poll GET /sort/status. One sort at a time."""
        hub = _hub(request)
        _check_origin(request, settings)

        body = body or SortRequest()
        model = body.model or _default_sort_model()

        if not hub.sort_lock.acquire(blocking=False):
            raise ApiError(409, "sort_running", "A sort is already running. Check GET /sort/status.",
                           status=_sort_status(hub).model_dump())
        try:
            cfg = _active(hub)
            comments = _load_comments(cfg)
            if comments.empty:
                raise ApiError(422, "no_comments", "The comments file has no usable comments.")
            comments = _pick_comments(cfg, comments, body)
            comments = comments[["comment_id", "text", "is_mixed_language"]]
            job = SortJob(job_id=os.urandom(6).hex(), model=model, total=len(comments), pick=body.pick)
            hub.job = job
            hub.thread = threading.Thread(target=_run_job, args=(hub, job, comments, cfg),
                                          daemon=True, name="fanvoice-sort")
            hub.thread.start()
        except BaseException:
            hub.sort_lock.release()
            raise
        return _sort_status(hub)

    @app.get("/sort/status", response_model=SortStatus)
    def sort_status(request: Request) -> SortStatus:
        """The state of the last sort."""
        return _sort_status(_hub(request))

    @app.get("/results", response_model=ResultsResponse, responses=error_models)
    def get_results(request: Request, query: Annotated[ResultsQuery, Query()]) -> ResultsResponse:
        """The counted tables for one model's groups."""
        hub = _hub(request)
        cfg = _active(hub)
        model = query.model or _default_sort_model()
        comments, _, tables, topics_note = _build_tables(cfg, model, query.period, query.top_n, query.scope)
        return ResultsResponse(
            model=model, period=query.period, top_n=query.top_n, scope=query.scope, sort_state=_sort_state(hub),
            group_counts=_rows(tables["group_counts"]),
            top_requests=_rows(tables["top_requests"]),
            complaints_per_video=_rows(tables["complaints_per_video"]),
            most_complained=_rows(tables["most_complained"]),
            top_complaints=_top_complaints(comments, tables["top_complaints"]),
            trend=_rows(tables["trend"]),
            topic_trend=_rows(tables["topic_trend"]),
            coverage=_rows(tables["coverage"]),
            topics_note=topics_note,
            **_label(cfg),
        )

    @app.get("/report", response_model=ReportResponse, responses=error_models)
    def get_report(request: Request, query: Annotated[ReportQuery, Query()]) -> ReportResponse:
        """The written report. The model is asked at most once per set of inputs."""
        hub = _hub(request)
        cfg = _active(hub)
        model = query.model or _default_sort_model()
        writer = query.writer_model or _default_model()
        key = (hub.active_id, model, writer, query.period, query.top_n, query.scope,
               _stamp(cfg.results_path), _stamp(cfg.comments_path))
        cached = hub.report_cache.get(key)
        if cached is not None:
            return cached.model_copy(update={"cached": True, "sort_state": _sort_state(hub)})

        if not hub.report_lock.acquire(blocking=False):
            raise ApiError(409, "report_running", "A report is already being written. Try again shortly.")
        try:
            comments, results, tables, _ = _build_tables(cfg, model, query.period, query.top_n, query.scope)
            if int(tables["group_counts"]["count"].sum()) == 0:
                raise ApiError(404, "no_results",
                               "None of the saved results match the comments file, so there is nothing to report on.")
            try:
                written = report.write_report(tables, comments, results, writer_model=writer,
                                              synthetic=cfg.synthetic)
            except report.NumberCheckError as err:
                numbers = [n for n in err.bad_numbers if _PLAIN_NUMBER.match(n)]
                raise ApiError(
                    502, "report_numbers_rejected",
                    f"The model's report had {len(err.bad_numbers)} number(s) that are not in the "
                    "counted tables, so it was not used. Try again.",
                    bad_numbers=numbers,
                ) from None
            except report.ReportError as err:
                raise ApiError(502, "report_failed", _safe(err, cfg.data_dir)) from None
            except ai.AIError as err:
                raise ApiError(503, "model_unavailable", _safe(err, cfg.data_dir)) from None

            response = ReportResponse(
                text=written.text, model=model, writer_model=written.writer_model, scope=query.scope,
                sort_state=_sort_state(hub),
                sources=[{"number": s.number, "table": s.table, "where": s.where} for s in written.sources],
                example_ids=list(written.example_ids),
                **_label(cfg),
            )
            while len(hub.report_cache) >= REPORT_CACHE_SIZE:
                hub.report_cache.pop(next(iter(hub.report_cache)))
            hub.report_cache[key] = response
            return response
        finally:
            hub.report_lock.release()

    @app.get("/score", response_model=ScoreResponse, responses=error_models)
    def get_score(request: Request) -> ScoreResponse:
        """Every model compared with the hand labels, on the same comments (see score.py).

        Without a labels file this says "not available" and shows no numbers.
        """
        hub = _hub(request)
        cfg = _active(hub)
        added = hub.active_id != datasets.DEMO_ID
        labels_path = cfg.labels_path
        if labels_path is None:
            if added:
                return ScoreResponse(message=SCORE_FOR_ADDED_SET.format(id=hub.active_id), **_label(cfg))
            return ScoreResponse(**_label(cfg))
        if not labels_path.is_file():
            return ScoreResponse(message=SCORE_FILE_MISSING, **_label(cfg))
        try:
            comments = _load_comments(cfg)   # only for the mixed-language split
        except ApiError:
            comments = None
        try:
            result = score.score_models(
                comments, labels_path, synthetic=cfg.synthetic, data_dir=cfg.data_dir,
                results_path=cfg.results_path, oof_path=cfg.oof_path,
            )
        except score.ScoreError as err:
            raise ApiError(422, "score_failed", _safe(err, cfg.data_dir)) from None
        return ScoreResponse(
            available=True,
            message=SCORE_NOTE_ADDED_SET if added else SCORE_NOTE_SYNTHETIC,
            n_labelled=result.n_labelled, n_scored=result.n_scored,
            scores=_rows(result.summary),
            per_group=_rows(result.per_group),
            groups=list(GROUPS),
            confusion=[{"model": model, "rows": table.to_numpy().tolist()}
                       for model, table in result.confusion.items()],
            coverage=_rows(result.coverage),
            human=result.human,
            not_scored=result.not_scored,
            problems={kind: len(ids) for kind, ids in result.problems.items() if ids},
            warnings=result.warnings,
            **_label(cfg),
        )

    @app.get("/status", response_model=StatusResponse)
    def get_status(request: Request) -> StatusResponse:
        """Is the AI model ready to sort? One plain sentence in `message`."""
        return build_status(_active(_hub(request)))

    @app.get("/datasets", response_model=DatasetsResponse)
    def list_sets(request: Request) -> DatasetsResponse:
        """The demo comments and every set that was added, and which one the page is showing."""
        hub = _hub(request)
        found = _dataset_infos(hub)
        return DatasetsResponse(active=hub.active_id, datasets=found)

    def _added(hub: Hub, dataset: datasets.Dataset, stats: dict[str, int]) -> UploadResponse:
        hub.active_id = dataset.id
        found = _dataset_infos(hub)
        return UploadResponse(dataset=next(item for item in found if item.id == dataset.id),
                              cleaning=stats, datasets=found)

    @app.post("/upload", status_code=201, response_model=UploadResponse, responses=error_models)
    async def upload(request: Request, name: Annotated[str, Query(min_length=1, max_length=200)],
                     synthetic: bool, title: Annotated[str | None, Query(max_length=200)] = None) -> UploadResponse:
        """Add a .csv or .xlsx file (the request body is the file itself). `synthetic` must be said."""
        hub = _hub(request)
        _check_origin(request, settings)
        _no_sort_running(hub)
        content = await request.body()
        try:
            dataset, stats = await run_in_threadpool(
                datasets.add_file, settings.data_dir, content, name, synthetic=synthetic, title=title)
        except datasets.DatasetError as err:
            raise _dataset_error(err, settings.data_dir) from None
        return _added(hub, dataset, stats)

    @app.post("/paste", status_code=201, response_model=UploadResponse, responses=error_models)
    async def paste(request: Request, body: PasteRequest) -> UploadResponse:
        """Add pasted comments: one comment per line, page labels like "Reply" skipped."""
        hub = _hub(request)
        _check_origin(request, settings)
        _no_sort_running(hub)
        try:
            dataset, stats = await run_in_threadpool(
                datasets.add_text, settings.data_dir, body.text, synthetic=body.synthetic, title=body.title)
        except datasets.DatasetError as err:
            raise _dataset_error(err, settings.data_dir) from None
        return _added(hub, dataset, stats)

    @app.post("/datasets/{dataset_id}/activate", response_model=DatasetsResponse, responses=error_models)
    def activate(request: Request, dataset_id: str) -> DatasetsResponse:
        """Show another comment set. Not while a sort is running."""
        hub = _hub(request)
        _check_origin(request, settings)
        _no_sort_running(hub)
        if dataset_id != datasets.DEMO_ID:
            try:
                datasets.get_dataset(settings.data_dir, dataset_id)
            except datasets.DatasetError as err:
                raise _dataset_error(err, settings.data_dir) from None
        hub.active_id = dataset_id
        return DatasetsResponse(active=hub.active_id, datasets=_dataset_infos(hub))

    @app.delete("/datasets/{dataset_id}", response_model=DatasetsResponse, responses=error_models)
    def delete_set(request: Request, dataset_id: str) -> DatasetsResponse:
        """Delete a comment set you added (its comments and results). The demo cannot be deleted."""
        hub = _hub(request)
        _check_origin(request, settings)
        _no_sort_running(hub)
        try:
            datasets.delete_dataset(settings.data_dir, dataset_id)
        except datasets.DatasetError as err:
            raise _dataset_error(err, settings.data_dir) from None
        hub.report_cache.clear()
        if hub.active_id == dataset_id:
            hub.active_id = datasets.DEMO_ID
        return DatasetsResponse(active=hub.active_id, datasets=_dataset_infos(hub))

    _serve_frontend(app, settings.frontend_dir)

    return app


app = create_app()


# --- Starting the server -------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Run the API on 127.0.0.1 only, with one worker. There is no option to change the address."""
    parser = argparse.ArgumentParser(prog="python -m backend.main", description="Run the FanVoice API on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=None, help="port (default: FANVOICE_PORT or 8000)")
    parser.add_argument("--open", action="store_true", help="open the page in your browser once the server is up")
    args = parser.parse_args(argv)
    port = args.port if args.port is not None else app.state.hub.settings.port
    if not 1024 <= port <= 65535:
        parser.error("--port must be between 1024 and 65535.")

    import uvicorn  # imported here so the tests and imports do not need a server

    url = f"http://{LOCAL_HOST}:{port}"
    print(f"FanVoice: {build_status(app.state.hub.settings).message}")
    print(f"FanVoice: the page is at {url}  (press Ctrl+C to stop)")
    if args.open:
        timer = threading.Timer(OPEN_BROWSER_AFTER_SECONDS, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host=LOCAL_HOST, port=port, workers=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
