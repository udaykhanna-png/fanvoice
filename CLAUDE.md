# FanVoice

A tool that reads the comments on a creator's videos (from CSV or Excel files) and answers one question:
**"What does my audience want me to make next?"**

It sorts every comment into a fixed group using a local AI model, counts and ranks them in plain pandas,
and writes a short report (top requests, most common complaints, questions people keep asking).
A small web page shows the results.

## Source of truth

**Read `RULES.md` first.** It holds the global rules and the per-file rules (what each file may and may not do).
If this file and `RULES.md` ever disagree, follow `RULES.md` and tell me so I can fix this file.

## Team and roles

- **CS partner:** all backend code, the frontend, measurement scripts. Reviews every diff.
- **BBA partner:** group definitions, labelling guide (`labels/guide.md`), leads hand-labelling, checks the top
  requests, writes the case study and `docs/synth_plan.md`. Works only in `labels/` and `docs/`.

## Architecture

```
CSV/Excel file → collector → sorter (via ai.py → Ollama) ─┐
                           └→ ML models (logreg, XGBoost) ─┴→ counts → report → API (main.py) → frontend
                                  (logreg sorts by default; score.py compares all models)
```

Folders: `backend/ml/` holds the classical ML files (built before the AI part). The Gemma files (`ai.py`,
`sorter.py`, `report.py`) live directly in `backend/`, as in the table below. The `backend/ai/` folder is not used.

| File | One-line job |
|---|---|
| `backend/collector.py` | Load a CSV/.xlsx from `data/`, clean it, output a table |
| `backend/groups.py` | The 7 groups and their definitions (data only) |
| `backend/ai.py` | The only file that talks to the local model |
| `backend/sorter.py` | One comment in, one group out, cached |
| `backend/ml/features.py` | Text to numbers: TF-IDF (words and characters) plus a few simple features |
| `backend/ml/train.py` | Train and cross-validate logistic regression and XGBoost on the hand labels, save models |
| `backend/ml/predict.py` | Load our own saved model, give each comment a group, write to `data/results.csv` |
| `backend/counts.py` | Pandas counting: groups, top requests, complaints per video, the 3 most-liked complaints, trends |
| `backend/report.py` | AI writes the report from counted tables only, numbers checked |
| `backend/score.py` | Compare every model (Gemma e4b, e2b, logreg, XGBoost) with the hand labels, human agreement |
| `backend/synth.py` | Make synthetic test comments with planted answers |
| `backend/datasets.py` | Comment sets added through the page: cleaned copy only, own results file, real or synthetic always said |
| `backend/main.py` | API routes: `/sort`, `/results`, `/score`, `/report`, `/status`, `/datasets`, `/upload`, `/paste`; also serves the page |
| `frontend/` | `index.html`, `app.js`, `style.css`: show results with Chart.js, nothing else |

## Groups (fixed: do not add, rename or remove without asking)

`praise`, `question`, `content request`, `complaint`, `suggestion`, `spam`, `other`

| Group | Meaning |
|---|---|
| `praise` | Compliments the video or creator, with no request or question |
| `question` | Asks something about the video's content or the creator |
| `content request` | Asks for a future video or topic |
| `complaint` | Dislikes something: audio, pacing, errors, clickbait, etc. |
| `suggestion` | Advice on how to improve the videos, not a request for a new topic |
| `spam` | Promotion, links, bots, unrelated chatter |
| `other` | Cannot be placed in any group above |

Plus a boolean flag `is_mixed_language` for Hinglish and other mixed-language comments. Report these as their own
split in results. They are harder, so do not hide them. Full definitions, examples and tie-break rules live in
`labels/guide.md`.

## Data

**Collector output columns:**
`comment_id, video_id, video_title, published_at, text, like_count, is_spam_flag, is_mixed_language`
(no username column).

**Sorter and ML output (saved in `data/results.csv`):** `comment_id, group, is_mixed_language, model`
where `model` is `gemma4:e4b`, `gemma4:e2b`, `logreg` or `xgboost`. The `logreg` and `xgboost` rows here come from
the model fitted on all labels, so for the labelled comments they are in-sample: never score from them.

**Out-of-fold predictions (written by `ml/train.py`):** `data/oof_predictions.csv` (`comment_id, group, model`) plus
`data/oof_predictions.json` (hash of the labels file, synthetic flag, counts). `score.py` scores the ML models only
from these, and refuses them if the labels file changed or the synthetic flag differs. Both are gitignored.

**Folders:**
```
data/raw/        your own raw exports. Own laptop only. GITIGNORED.
data/sample.csv  cleaned, anonymised (or synthetic) comments
data/labels.csv  the hand labels
data/synth/      intended.csv (the generator's intended groups). Keep it away from the labellers.
data/results.csv each model's groups and which model made them
data/oof_predictions.csv/.json  out-of-fold ML predictions and what they came from (train.py). GITIGNORED.
models/          trained ML files and their metadata. Local only. GITIGNORED.
docs/            synth_plan.md, data_sources.md
labels/          guide.md
tests/           pytest tests, one file per module
```

## Tech stack

Python (pinned), pandas, numpy, openpyxl, Pydantic, FastAPI (backend API), scikit-learn and XGBoost (classical ML,
with `joblib` for saving models), Ollama with Gemma 4 (`gemma4:e4b`, or `gemma4:e2b` on the slow laptop),
Chart.js (frontend), pytest, python-dotenv. Everything free and open source, everything local. No paid or hosted AI.
Pin all versions in `requirements.txt`. Ask before adding any other library (for example an embedding library).

## Hard rules (the short version; `RULES.md` has the full list)

1. All counting, ranking and trends are plain pandas. The AI never counts.
2. The report uses only numbers from the counted tables, and every number in it is checked against them.
3. The hand labels are frozen once finished. Never edit them after seeing the AI's answers.
4. No secrets, no usernames and no raw files in git. Never print full comment text to the console.
5. Data comes only from `.csv` or `.xlsx`. No APIs, no scraping, no internet in the code.
6. Synthetic data is always labelled as synthetic. Never present its accuracy as real-world accuracy.
7. Every change has a test. Tests never call the real model or the network.
8. Plan first, wait for approval, then code. One file or module per session.
9. **ML rules (full list in `RULES.md`):** fit vectorisers on training folds only, score only out-of-fold, never train
   or score on `data/synth/intended.csv`, report per-group precision, recall and F1 and macro-F1 (not just accuracy),
   fix the random seeds, tune only inside the folds, and load only model files we trained ourselves. logreg is the
   default sorter (decision 4); ML models never count or write the report.

## Synthetic data

- Fictional channel, 10–15 fictional videos with dates over 3 months, about 3,000 comments, per `docs/synth_plan.md`.
- Plain Python assigns IDs, dates and like counts. The AI never invents numbers.
- **Planted answers:** the top 5 content requests, one video with a complaint spike, one rising topic. Tests for
  `counts.py` and `report.py` check that these are found.
- Realistic group mix (mostly praise), not an even split. Messy on purpose: typos, ALL CAPS, one-word comments, emoji,
  about 10–15% Hinglish, about 5% ambiguous.
- The intended group goes into a separate file (`data/synth/intended.csv`), never in `sample.csv`.
- Humans still label the 300 comments blind. Compare with the intended groups to test the group definitions.
- Optional later: add 300–500 real comments (with permission) and run the same pipeline.

## Classifier prompt rules (helps small models)

- Fixed group list, a one-line definition each, and 2 example comments per group.
- One comment at a time, with an explicit `other` option.
- If the answer is not exactly one of the 7 groups, the result is `other`.
- Temperature 0.

## How we work

- Build one file at a time: plan, wait for approval, code, test, run on a tiny sample, review the diff, commit.
- Use `/clear` between files. Update this file and `RULES.md` when the team decides something.
- Build a thin end-to-end slice first (about 50 comments), then widen each step.
- `main` always runs. Use `feat/<name>` branches and pull requests.

## Build order

| # | File | Done when |
|---|---|---|
| 1 | `groups.py` | 7 groups, each with a definition, tests pass |
| 2 | `collector.py` | CSV and Excel both load, bad files rejected, usernames gone, spam flagged |
| 3 | `ai.py` | Sends a prompt to Ollama, clear error if the model is off, mock test passes |
| 4 | `sorter.py` | One comment in, one valid group out, cached |
| 5 | `counts.py` | Correct counts on hand-made data |
| 6 | `synth.py` | About 3,000 comments with the planted answers (needs `docs/synth_plan.md`) |
| 7 | `ml/features.py` | Same text gives the same features, odd text does not crash, no leakage test passes |
| 8 | `ml/train.py` | Logistic regression and XGBoost train on the hand labels, out-of-fold predictions saved, reproducible |
| 9 | `ml/predict.py` | Saved model reloads and gives the same predictions, written to `results.csv` |
| 10 | `score.py` | Agreement overall and per group for every model, kappa between labellers, side-by-side table |
| 11 | `report.py` | Every number in the report is in the counted tables |
| 12 | `main.py` | Four routes work, errors are clear, localhost only |
| 13 | `frontend/` | Shows groups, top requests, complaints, trend, accuracy, and the synthetic banner |

Steps 7–9 need the hand-labelled comments. Until the 300 labels exist, test them on tiny fake data only.

## Open decisions (settle before building those parts)

1. **Settled 2026-11-28:** hand-written templates in plain Python, fixed seed. No AI writes the synthetic comments.
2. **Settled 2026-11-27:** keyword topics, plain pandas, in `counts.py` (`TOPIC_KEYWORDS`). Keywords come from
   `docs/synth_plan.md`.
3. **Settled 2026-11-28:** `gemma4:e4b` is the bigger model, `gemma4:e2b` the smaller one (`ollama list`).
4. **Settled 2026-11-29 (CS partner; BBA partner to confirm):** `logreg` is the default sorter for `/sort` and the
   page, because it scored close to `gemma4:e4b` (85.4% against 86.9%) and runs with no AI model, so the laptop does not
   lag. The Gemma models can still be chosen to sort, and only Gemma writes the brief. `FANVOICE_SORT_MODEL` changes the
   default. Its score so far is on synthetic comments only; retrain and rescore on real hand-labelled comments before
   claiming real-world accuracy.

## Setup notes

- Run the page: double-click `start.command`, or `.venv/bin/python -m backend.main --open`. The backend serves the page too,
  so one address does everything: `http://127.0.0.1:8000`. (The old way, `http.server` on 8080, still works.)
- Speed (measured 2026-11-28, 16 GB Mac): `gemma4:e4b` about 1.2 comments/s, `gemma4:e2b` about 5.5 comments/s (48-comment
  runs). More workers (`FANVOICE_SORT_WORKERS`) gave no gain here: Ollama answers one request at a time on this Mac.
  Use the page's "How many" menu (a sample of 300) for a quick look; sorting again continues where it stopped.
- XGBoost on macOS needs the OpenMP library: `brew install libomp`, or `import xgboost` fails.
- `/score` stays "not available" until `FANVOICE_LABELS_FILE` (a file name inside `data/`) is set in `.env`
  to the finished hand labels.

## Current status

- [x] Build steps 1–13 built and tested (`backend/`, `frontend/`, 933 tests). The page is checked by hand in a browser, not by JS tests.
- [x] Hand labels frozen 2026-11-29: `data/labels.csv`, 199 comments of the synthetic set labelled by two people
      (agreement 78.9%, kappa 0.70; 42 disagreements settled together). Train, predict and score have run on them
      (synthetic data, so not real-world accuracy): `gemma4:e4b` 86.9% / macro-F1 0.84, logreg 85.4% / 0.77,
      `gemma4:e2b` 79.9% / 0.74, XGBoost 73.4% / 0.56. `spam` and `other` are weak for every model. Folds are not
      grouped by video (only 8 videos), so the ML scores may be too high.

- [x] Repo, `.venv` and `requirements.txt` set up
- [ ] `docs/synth_plan.md` written (DRAFT exists 2026-11-28, waiting for BBA partner review)
- [x] `labels/guide.md` drafted (DRAFT 2026-11-28, waiting for BBA partner review, then freeze before labelling)
- [ ] Open decisions above settled (1–3 settled; 4 waits for `score.py`)
