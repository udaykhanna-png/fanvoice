"""Give one comment one group, using the local model through ai.py.

The prompt is built from groups.py only. The model's reply is accepted only if
it is exactly one of GROUPS (after a light clean-up of case, spaces and quotes);
anything else becomes the fallback group (the last group in GROUPS).

Every answer is saved in data/results.csv with the comment id and the model
name, so a comment already sorted by the same model is never sent again.

This file never counts, never imports ollama and never prints comment text.
Error messages name the comment id only.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from backend.ai import ALLOWED_MODELS, AIError, ask_model, get_model_name
from backend.groups import DEFINITIONS, GROUPS

RESULTS_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "results.csv"
RESULT_COLUMNS: list[str] = ["comment_id", "group", "is_mixed_language", "model"]

# groups.py keeps the fallback group last, in a fixed order. Taken from there,
# never typed.
FALLBACK_GROUP: str = GROUPS[-1]

# Two fictional example comments per group, in the same order as GROUPS.
# Placeholders until labels/guide.md exists; the BBA partner should replace them
# with examples from the guide. zip(strict=True) fails at import time if the
# number of groups ever changes without this list changing too.
_EXAMPLE_PAIRS: list[tuple[str, str]] = [
    # praise
    ("Best tutorial on this channel, thank you!", "Your editing keeps getting better 🔥"),
    # question
    ("What microphone are you using here?", "Is the recipe in the description too?"),
    # content request
    ("Please make a video on budget travel in Japan!", "Can you do a full beginner guide to Excel next?"),
    # complaint
    ("The music is way louder than your voice, couldn't hear anything.", "Total clickbait, the title has nothing to do with the video."),
    # suggestion
    ("Adding timestamps would make these much easier to follow.", "Maybe zoom in on the screen when you type the code."),
    # spam
    ("Check out my channel for free giveaways!!! link in bio", "Earn $500 a day from home, DM me now"),
    # other
    ("first", "Watching this at 3am for no reason"),
]
EXAMPLES: dict[str, tuple[str, str]] = dict(zip(GROUPS, _EXAMPLE_PAIRS, strict=True))

# How many comments may be sent to the model at the same time. 1 = one after another.
MAX_WORKERS: int = 8

# Characters stripped from the ends of the model's reply before checking it.
_WRAPPERS: str = "\"'`*"


def _quote(text: str) -> str:
    """Wrap a comment in triple quotes so it cannot break out of them."""
    return '"""' + text.replace('"""', '"') + '"""'


def build_prompt(text: str) -> str:
    """Build the classifier prompt for one comment."""
    group_lines = [f"- {group}: {DEFINITIONS[group]}" for group in GROUPS]
    group_lines[-1] += f" Use {FALLBACK_GROUP} if no other group fits."

    example_lines: list[str] = []
    for group in GROUPS:
        for example in EXAMPLES[group]:
            example_lines.append(f"Comment: {_quote(example)}")
            example_lines.append(f"Group: {group}")
            example_lines.append("")

    parts = [
        "You sort one YouTube comment into exactly one group.",
        "",
        "Groups:",
        *group_lines,
        "",
        "Examples:",
        *example_lines,
        "Reply with only the group name, exactly as written above, and nothing else.",
        "",
        f"Comment: {_quote(text)}",
        "Group:",
    ]
    return "\n".join(parts)


def parse_answer(reply: str) -> str:
    """Return the group named in the reply, or the fallback group.

    Clean-up only: outer whitespace, lowercase, repeated inner spaces, one layer
    of wrapping quotes/backticks/asterisks, one trailing full stop. After that the
    reply must equal one of GROUPS exactly. No searching inside longer replies.
    """
    if not isinstance(reply, str):
        return FALLBACK_GROUP
    answer = " ".join(reply.split()).lower()
    if answer.endswith("."):
        answer = answer[:-1]
    answer = answer.strip(_WRAPPERS).strip()
    if answer.endswith("."):
        answer = answer[:-1].strip()
    return answer if answer in GROUPS else FALLBACK_GROUP


def _resolve_model(model: str | None) -> str:
    name = get_model_name() if model is None else model.strip()
    if name not in ALLOWED_MODELS:
        allowed = ", ".join(ALLOWED_MODELS)
        raise AIError(f"The sorter only runs with these models: {allowed}. Got {name!r}.")
    return name


def _is_empty(text: object) -> bool:
    if text is None:
        return True
    if not isinstance(text, str):
        # NaN from pandas, or any non-text value.
        return True
    return not text.strip()


def _load_cache(results_path: Path, model: str) -> dict[str, str]:
    """Return {comment_id: group} for rows already sorted by this model."""
    path = Path(results_path)
    if not path.exists():
        return {}
    try:
        saved = pd.read_csv(path, dtype={"comment_id": str, "group": str, "model": str})
    except pd.errors.EmptyDataError:
        raise ValueError(f"Results file {path} is empty. Delete it or restore its header.") from None

    missing = [col for col in RESULT_COLUMNS if col not in saved.columns]
    if missing:
        raise ValueError(
            f"Results file {path} is missing column(s): {', '.join(missing)}."
        )

    mine = saved[saved["model"] == model]
    bad = mine[~mine["group"].isin(GROUPS)]
    if not bad.empty:
        first_id = bad["comment_id"].iloc[0]
        raise ValueError(
            f"Results file {path} has a group that is not one of the 7 groups "
            f"(comment_id {first_id!r}, model {model!r})."
        )

    cache: dict[str, str] = {}
    for comment_id, group in zip(mine["comment_id"], mine["group"]):
        cache.setdefault(comment_id, group)
    return cache


def _save(results_path: Path, comment_id: str, group: str,
          is_mixed_language: bool, model: str) -> None:
    path = Path(results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [[comment_id, group, bool(is_mixed_language), model]], columns=RESULT_COLUMNS
    )
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def _sort_one(comment_id: str, text: object, is_mixed_language: bool, model: str,
              cache: dict[str, str], results_path: Path) -> str:
    comment_id = str(comment_id)
    if comment_id in cache:
        return cache[comment_id]

    if _is_empty(text):
        group = FALLBACK_GROUP
    else:
        # AIError is passed on unchanged and nothing is saved, so the comment
        # is tried again next time instead of being saved as the fallback group.
        group = parse_answer(ask_model(build_prompt(text), model=model))

    _save(results_path, comment_id, group, is_mixed_language, model)
    cache[comment_id] = group
    return group


def sort_comment(comment_id: str, text: str, is_mixed_language: bool = False,
                 model: str | None = None, results_path: Path = RESULTS_PATH) -> str:
    """Sort one comment into one group, using the saved answer if there is one."""
    name = _resolve_model(model)
    cache = _load_cache(results_path, name)
    return _sort_one(comment_id, text, is_mixed_language, name, cache, results_path)


def _answer(text: object, model: str) -> str:
    """The group for one comment. Asks the model only when there is text. Saves nothing."""
    if _is_empty(text):
        return FALLBACK_GROUP
    return parse_answer(ask_model(build_prompt(str(text)), model=model))


def sort_comments(table: pd.DataFrame, model: str | None = None,
                  results_path: Path = RESULTS_PATH, workers: int = 1) -> pd.Series:
    """Sort every row of the collector's table. Returns one group per row, same index.

    Reads the results file once. A comment id seen twice is sent to the model once.

    With `workers` above 1 several comments are sent to the model at the same time. Only the
    model calls run in threads: answers are saved here, one at a time, in the same order as with
    one worker, so the results file looks the same either way. If a call fails, the answers
    before it are kept and the error is raised, as with one worker.
    """
    missing = [col for col in ("comment_id", "text") if col not in table.columns]
    if missing:
        raise ValueError(f"The comment table is missing column(s): {', '.join(missing)}.")
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be a whole number from 1 to {MAX_WORKERS}.")

    name = _resolve_model(model)
    cache = _load_cache(results_path, name)
    if "is_mixed_language" in table.columns:
        mixed = table["is_mixed_language"]
    else:
        mixed = pd.Series(False, index=table.index)

    ids = [str(cid) for cid in table["comment_id"]]
    todo: list[tuple[str, object, bool]] = []
    queued: set[str] = set()
    for cid, text, flag in zip(ids, table["text"], mixed):
        if cid not in cache and cid not in queued:
            queued.add(cid)
            todo.append((cid, text, bool(flag)))

    def save(item: tuple[str, object, bool], group: str) -> None:
        _save(results_path, item[0], group, item[2], name)
        cache[item[0]] = group

    if workers == 1 or len(todo) < 2:
        for item in todo:
            save(item, _answer(item[1], name))
    else:
        ask: Callable[[tuple[str, object, bool]], str] = lambda item: _answer(item[1], name)
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fanvoice-ask")
        try:
            for item, group in zip(todo, pool.map(ask, todo)):
                save(item, group)
        finally:
            # On an error, calls not started yet are dropped; the ones running finish and are not saved.
            pool.shutdown(wait=True, cancel_futures=True)

    return pd.Series([cache[cid] for cid in ids], index=table.index, name="group")
