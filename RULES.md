# FanVoice: rules and guardrails

> Sections marked **(added)** were missing from the first version. Lines marked **(changed)** replace a rule that conflicted with the project plan.

## Folder plan **(added)**

- `backend/ml/`: classical machine learning (scikit-learn and XGBoost). Rules are in the "ML" section below.
- **(changed)** The Gemma parts stay directly in `backend/`: `backend/ai.py`, `backend/sorter.py` and `backend/report.py`, as in their sections below. The `backend/ai/` folder is not used. Keep it empty or remove it, because a file and a folder with the same name are confusing.

## Global rules (apply to every file)

1. **Free and open source only.** The AI model is Gemma 4 (`gemma4:e4b`, or `gemma4:e2b` on the slow laptop), run locally with Ollama. Check the model name with `ollama list` and the licence on the model card before relying on either.
2. **No paid AI services.** Do not call any paid API (OpenAI, Anthropic, Google paid tiers, etc.) from the project code.
3. **No hosted AI.** Comments are never sent to an outside AI service. Everything runs on our laptops.
4. **Claude Code is for building only.** It is not a dependency. The project must run without it.
5. **Data comes only from CSV or Excel files.** Accepted formats are `.csv` and `.xlsx`. No live data collection, no APIs, no scraping.
6. **Check every library's licence** before adding it. Only open-source licences (MIT, Apache 2.0, BSD). Ask before adding anything. **(added)** Already approved: pandas, numpy, openpyxl, Pydantic, FastAPI, pytest, python-dotenv, `ollama`, **scikit-learn** (BSD) and **XGBoost** (Apache 2.0), plus `joblib` (comes with scikit-learn) for saving models. Anything else, for example an embedding library such as sentence-transformers, needs approval first.
7. **Pin versions** in `requirements.txt`, including the Python version. Use a project virtual environment (`.venv`).
8. **No secrets in code.** No keys in code or in the frontend. Use `.env`, and never commit it.
9. **Privacy first.** Never store or commit usernames or raw comment files.
10. **Plan before code.** Propose the plan and wait for approval before writing code.
11. **Every change has a test** in `tests/`. **(added)** Tests never call the real model, the network or Ollama. They use mocks and tiny fake data.
12. **(added) All counting, ranking and trends are plain pandas.** The AI never counts, ranks or does arithmetic.
13. **(added) Synthetic data is always labelled as synthetic** in the README, the frontend and any demo. Accuracy on synthetic data is never presented as real-world accuracy. The channel and creator are fictional.
14. **(added) Reproducible runs.** The model runs with temperature 0 and a fixed seed where Ollama allows it. Every saved result records which model name produced it.

---

## `backend/collector.py`

**Job:** Load comments from a CSV or Excel file in `data/`, and clean them.

**Allowed**
- Read `.csv` files with pandas `read_csv`.
- Read `.xlsx` files with pandas `read_excel` (uses the open-source `openpyxl` library).
- Reject any other file type with a clear error message.
- **(added)** Map each file's column names to our standard columns, and name the file and column in any error.
- **(added 2026-11-28)** Understand the header styles of common export tools: `commentId`, `Comment ID` and `comment_id` all mean the same column; `Comments`, `textOriginal` (preferred over `textDisplay` when a file has both) and `Date Posted` are accepted; `;` or tab separated files load. A file whose comments are not inside CSV quotes (a comma in a comment), or that is not UTF-8, is refused with a message that says how to save it properly, never cut or guessed. A file with no header row gets a message saying to type `text` above the comments.
- Remove usernames and any columns that are not needed (see Output).
- Remove exact duplicates and empty or emoji-only rows.
- **(changed)** Mark obvious spam (links, repeated characters) with a flag. Do not delete it, because `spam` is one of the 7 groups and its accuracy must be measured.
- **(added)** Set `is_mixed_language` for Hinglish and other mixed-language comments, so they are reported separately.

**Never**
- Read a file from outside `data/`.
- Connect to the internet or any API.
- Store usernames, channel names or any personal detail.
- Write to `data/raw/`.

**Output (changed):** a table, not a list of strings. The trends and "most complained-about video" results need more than the text. Columns: `comment_id, video_id, video_title, published_at, text, like_count, is_spam_flag, is_mixed_language`. No username column.

**Tests:**
- A `.csv` and an `.xlsx` with the same content give the same output.
- A `.txt` or `.json` file is rejected.
- Duplicates and empty rows are removed.
- Usernames are removed.
- **(added)** A missing required column gives an error that names the file and the column.
- **(added)** Spam is flagged, not deleted. Hinglish is flagged.

---

## `backend/groups.py`

**Job:** Define the 7 groups in one place.

**Allowed**
- Hold the list of group names and short definitions.

**Never**
- Add a group without approval.
- Contain logic. This file is data only.

**Output:** `GROUPS` list: `praise`, `question`, `content request`, `complaint`, `suggestion`, `spam`, `other`.

**Tests:** exactly 7 groups; every group has a definition.

---

## `backend/ai.py`

**Job:** The only file that talks to the AI model.

**Allowed**
- Send one prompt to `gemma4:e4b` (or `gemma4:e2b`) through the `ollama` package.
- Read the model name from one setting.
- Return the model's raw text reply.
- **(added)** Keep the model loaded between calls (`keep_alive`), so a pause does not mean a slow reload.
- **(added)** Ask Ollama which of the two allowed models are installed (`check_ollama`, `readiness`). This sends no prompt, and says in one plain sentence what to do if Ollama is off or a model is missing.

**Never**
- Call any paid or hosted AI service.
- Count, score or make decisions. It only sends and returns text.
- Let any other file import `ollama`.
- Print full comment text to the console.

**Output:** a string.

**Tests:** a mock test (no real model needed); a model-not-running error is caught and returns a clear message.

---

## `backend/sorter.py`

**Job:** Give one comment one group.

**Allowed**
- Build the prompt from `groups.py` and two examples per group.
- Ask `ai.py` for the answer.
- Check the answer is exactly one of the 7 groups. If not, return `other`.
- **(added)** Save each answer in a results file (`data/results.csv`) with the comment id and the model name. A comment already sorted by the same model is not sent again.
- **(added)** Send several comments to the model at the same time (`workers`, 1 to 8, default 1). Only the model calls run in threads; answers are saved one at a time, in the same order as with one worker. **Measured 2026-11-28 on the team Mac (16 GB, `gemma4:e4b`): no speed-up, because Ollama chose to answer one request at a time (`parallel=1`). In one of five parallel runs (48 comments each) one answer differed from the one-at-a-time answer, so a run with more than one worker is not guaranteed to match a run with one. Keep the default of 1 for any run whose answers will be scored.**

**Never**
- Accept a group name that is not in `groups.py`.
- Do any counting.
- Use the model's confidence as a score.

**Output:** one group name.

**Tests:** a valid answer passes; a made-up answer becomes `other`; an empty comment returns `other`; **(added)** a comment already in the results file is not sent to the model again.

---

## `backend/counts.py` **(added)**

**Job:** Turn the sorted comments into the numbers the report and dashboard show.

**Allowed**
- Count comments per group (with `is_mixed_language` shown as its own split).
- Rank the top content requests, grouping similar requests by topic keywords (open decision 2, settled).
- Count complaints per video and show the most complained-about videos.
- Weekly or monthly trends over the date range.
- Pure pandas. No AI.
- **(added)** `discover_topics`: for comments with no keyword list (a real channel), find topics from the content requests themselves: words and word pairs that at least two requests share, counted once per request, grammar and "please make a video on" words ignored (`TOPIC_STOPWORDS`, English and romanised Hindi), a word that only ever sits inside a frequent pair is dropped for the pair, most common first, at most 25. It is plain counting, and rough: the page says so. Synthetic comments keep using the plan's keyword list. Real comments use a keyword list only if someone replaced the synthetic one in `TOPIC_KEYWORDS`.

**Never**
- Call `ai.py` or `sorter.py`.
- Drop rows silently. If rows are excluded, return the count excluded.

**Output:** a dictionary of small tables (group counts, top requests, complaints per video, the 3 most-liked complaints by comment id with no text, trend).

**Tests:** a hand-made table gives hand-checked counts; with the synthetic data, the planted top requests and the planted complaint spike are found.

---

## `backend/report.py` **(added)**

**Job:** Write the short report for the creator.

**Allowed**
- Send the counted tables and a few example comments to `ai.py` and return the written report.
- Check afterwards that every number in the text appears in the counted tables.

**Never**
- Give the model raw comments to count from, or ask it to count.
- Return a report with a number that is not in the counted tables. It returns an error instead.
- Include usernames.

**Output:** report text, plus the table each number came from.

**Tests:** a mocked model reply with a made-up number is rejected; a correct reply passes.

---

## `backend/score.py`

**Job:** Compare the AI's groups with the hand labels.

**Allowed**
- Read `data/labels.csv` or `data/labels.xlsx`.
- Work out agreement overall and per group.
- Return numbers and the list of wrong answers.
- **(added)** Work out agreement between the two human labellers (Cohen's kappa), so the AI's score can be judged against it.
- **(added)** Score all models on the same labels, side by side: Gemma `e4b`, Gemma `e2b`, and the ML models `logreg` and `xgboost`. ML models are scored only on out-of-fold predictions (`data/oof_predictions.csv`, see the ML rules); their rows in `results.csv` are in-sample and are ignored.

**Never**
- Edit the labels file.
- Round numbers in a way that makes a result look better. Show at least one decimal place.
- Report a score without also reporting how many comments were scored.

**Output:** overall agreement, agreement per group, count per group, and the wrong answers.

**Tests:** a small known file gives the known score; a missing label is reported, not ignored; **(added)** two identical label columns give kappa 1.0.

---

## ML rules (`backend/ml/`) **(added)**

**Role (changed 2026-11-29, open decision 4).** **Logistic regression is the default sorter** in `POST /sort` and on the page: it scored close to Gemma `e4b` on the hand labels and needs no AI model, so sorting does not slow the laptop. The Gemma models can still be chosen to sort. XGBoost stays a **comparison model** only. Both train and run locally. Until logreg has been trained and scored on real hand-labelled comments, its accuracy is synthetic-only and is labelled so on the page.

### ML global rules

1. **Libraries:** only scikit-learn, XGBoost, `joblib`, pandas and numpy. Ask before adding anything else.
2. **Same groups, same code.** Labels come from `groups.py`, in its fixed order. Nobody re-types the group names inside `backend/ml/`.
3. **No leakage.** Anything that learns from data (the TF-IDF vectoriser, scalers, encoders) is fitted on the training part only, inside a scikit-learn `Pipeline`, in every fold.
4. **Train only on the human labels.** Never train or tune on `data/synth/intended.csv`, or report scores measured against it. It is allowed only for a smoke test that the code runs, and the output must be marked "smoke test".
5. **Only out-of-fold scores.** A comment is never scored by a model that trained on it. Use stratified cross-validation, and group by `video_id` where there are enough videos so near-identical comments from one video cannot sit in both train and test. Never report accuracy measured on the training data.
6. **Same footing for every model.** Logistic regression, XGBoost, Gemma `e4b` and Gemma `e2b` are scored on the same comments with the same folds, and the table shows how many comments were scored.
7. **Report more than accuracy.** Show per-group precision, recall and F1, macro-F1 and the confusion matrix. `praise` is the biggest group, so plain accuracy flatters the models. A group with fewer than 10 labelled examples gets a "too few examples" warning.
8. **Handle imbalance openly.** Use balanced class weights (or sample weights for XGBoost). Do not oversample or copy comments before the split.
9. **Keep it small.** The labelled set is about 300 comments. Use shallow trees and few boosting rounds. Tune only inside the cross-validation folds (nested), never on the folds used to report the score. Keep the tuning grid small and write down what was tried.
10. **Reproducible.** Fixed `random_state` everywhere. Save the library versions, the date, the number of training comments and a hash of the training file next to each saved model. The same data must give the same model.
11. **Privacy.** Features never include usernames. Never print full comment text. Models trained on real comments are not committed (see `data/`).
12. **Safe loading.** `joblib` files can run code when loaded. Only load model files that we trained ourselves. Never load a model file from anywhere else.
13. **ML never counts or writes.** It only predicts a group. Counting stays in `counts.py`, and the report comes from `report.py`.
14. **Synthetic data warning.** Scores on synthetic data are not real-world scores. Label them "synthetic" wherever they appear. A very high score on synthetic comments is expected and is not a result.

### `backend/ml/features.py`

**Job:** Turn comment text into numbers the models can use.

**Allowed**
- TF-IDF on words and on characters (character n-grams help with typos and Hinglish).
- A few simple extra features: text length, has `?`, has a link, share of capital letters, emoji count, `is_mixed_language`.

**Never**
- Use `video_id`, dates, like counts or anything that could identify a person or a video as a shortcut to the group.
- Fit anything outside the training fold.

**Output:** a scikit-learn feature `Pipeline` step.

**Tests:** the same text gives the same features; empty text and emoji-only text do not crash; a check that the vectoriser is fitted only on the training data.

### `backend/ml/train.py`

**Job:** Train and cross-validate the logistic regression and XGBoost models on the hand-labelled comments.

**Allowed**
- Read `data/labels.csv` (or `.xlsx`) joined to the collector's table.
- Train both models on identical features and identical folds.
- Save a model to `models/` with its metadata (rule 10).
- Return out-of-fold predictions for `score.py`.

**Never**
- Edit the labels file.
- Use `data/synth/intended.csv` for training or scoring (rule 4).
- Tune on the test folds.
- Save a model whose training data it cannot describe (count and hash).

**Output:** out-of-fold predictions (`comment_id`, `group`, `model`) and saved models. The CLI writes the
out-of-fold predictions to `data/oof_predictions.csv`, plus `data/oof_predictions.json` (labels-file hash, synthetic
flag, counts) so `score.py` can refuse predictions made from other labels. They are never mixed into `results.csv`.

**Tests:** on a tiny fake labelled set, both models train and predict; the same seed gives the same predictions; every prediction is one of the 7 groups; a missing label is reported, not ignored; no comment is scored by a model that trained on it.

### `backend/ml/predict.py`

**Job:** Use a saved model to give each comment a group.

**Allowed**
- Load a model we trained ourselves from `models/` (rule 12).
- Write predictions to `data/results.csv` with the `model` column set to `logreg` or `xgboost`.
- Return class probabilities for a review list. They are never reported as accuracy or as a score.

**Never**
- Load a model file from outside `models/`.
- Return a group that is not in `groups.py`.
- Do any counting.

**Output:** one group per comment.

**Tests:** a saved model reloads and gives the same predictions; a missing or damaged model file gives a clear error; a comment already predicted by the same model is not predicted again.

---

## `backend/synth.py` **(added)**

**Job:** Make the synthetic comments used for testing, until real files are available.

**Allowed**
- Follow `docs/synth_plan.md`: fictional channel, 10–15 fictional videos with dates over 3 months, about 3,000 comments.
- Plant known answers: the top 5 content requests, one complaint spike on one video, one rising topic.
- Use a realistic mix of groups (mostly praise, fewer complaints, suggestions and spam), not an even split.
- Include typos, ALL CAPS, one-word comments, emoji, about 10–15% Hinglish and about 5% ambiguous comments.
- Write the intended group for each comment into a **separate** file, `data/synth/intended.csv`.

**Never**
- Put the intended group in the same file the labellers see.
- Use a real creator's name or real comments.
- Let any model invent IDs, dates or like counts. Plain Python does that.
- Use any paid or hosted AI to write the comments (see open decision 1).

**Output:** `data/sample.csv` in the standard columns, and `data/synth/intended.csv`.

**Tests:** the right number of comments and videos; the planted results are present; `sample.csv` has no intended-group column.

---

## `backend/main.py`

**Job:** The API the frontend calls. It connects the other files.

**Allowed**
- Routes: `POST /sort`, `GET /results`, `GET /score`, **(added)** `GET /report`, **(added)** `GET /status` (can sorting start? one plain sentence; asks `ai.py`, sends no prompt).
- **(added)** `POST /sort` can pick the comments: `pick` is `first` (default), `random` (needs `limit`; same sample every time, fixed seed) or `labelled` (only comments that have a row in the hand labels file; read through `score.py`, which refuses the answer key; never changes the labels). Sorting a sample does not edit the labels and is not a "look at the AI's answers" step.
- **(added)** Serve the page: `GET /` and one exact `GET` route for each `.html`, `.js`, `.css` and `.md` file inside `frontend/` (no catch-all, no folder listing, no hidden files, no symlinks, never `data/`). The page and the API then share one address, `http://127.0.0.1:8000`; a `POST /sort` is accepted from that same address or from the old `:8080` page.
- **(added)** Setting `FANVOICE_SORT_WORKERS` (default 1, see the sorter section).
- **(added 2026-11-29)** `POST /sort` takes `model=logreg|gemma4:e4b|gemma4:e2b`. With no model it uses `FANVOICE_SORT_MODEL` (default `logreg`); `GET /results` and `GET /report` count that model's groups by default. A logreg sort loads `models/logreg.joblib` once through `ml/predict.py` (which checks it is our own file) and never calls `ai.py`; a missing or damaged model fails the sort with the command to retrain. The report is still written only by a Gemma model (`writer_model` refuses `logreg`). `GET /status` says whether the trained logreg model is there and, separately, whether the brief can be written (`brief_ready`).
- **(added)** Comment sets: `GET /datasets`, `POST /upload?name=...&synthetic=true|false` (the body is the file), `POST /paste` (JSON), `POST /datasets/<id>/activate`, `DELETE /datasets/<id>`. Everything else (`/sort`, `/results`, `/report`, `/status`, `/score`) works on the set that is active, which is the demo after every restart. Adding, switching or deleting is refused (409) while a sort runs. These routes accept a request only from the page's own address (or the old `:8080` page, except `DELETE`, which CORS does not allow). `/upload` and `/paste` take bigger bodies than the 4 KB of the other routes, each with its own limit. The old rule "never take a file from a request" is now: **never take a path**; the bytes go through `datasets.py`.
- **(added)** `GET /results` says in `topics_note` when the topics were found automatically (see `counts.py`).
- **(added)** `GET /results` and `GET /report` take `scope=all|random-300|random-1000|labelled` (default `all`). A scope cuts the comments and their results down to the same fixed sample `POST /sort` picks (or to the hand-labelled comments) before the same counting runs, so the counts, the coverage table and the brief describe the same comments. The brief cache key includes the scope. A scope never changes a saved file.
- **(added)** `python -m backend.main --open` opens the page in the browser. `start.command` (double-click on a Mac) does the same.
- `GET /results` returns the counted tables from `counts.py`: group counts, top requests, complaints per video, trend.
- Input and output checked with Pydantic models.
- Allow requests only from the local frontend address.

**Never**
- Call the AI directly. It goes through `sorter.py`, `report.py` and `ai.py`.
- Return usernames or raw data. **(changed 2026-11-29)** One exception for comment text: `GET /results` sends `top_complaints`, the text of at most 3 complaint comments (ranked by likes in `counts.py`, which itself returns no text), cut to 280 characters, from the collector's cleaned text (no usernames, @mentions as @user). No other route or field returns comment text.
- Run on any address except localhost.

**Output:** JSON.

**Tests:** each route returns the right shape; a bad request returns a clear error, not a crash; **(added)** `/sort` does not block the other routes when the model is slow, or returns a clear "still running" status.

---

## `frontend/` (`index.html`, `app.js`, `style.css`)

**Job:** Show the results. Nothing else.

**Allowed**
- Call the backend routes (including **(added)** `GET /status`, to show whether the AI model is ready, and a "How many" menu that sends `pick` and `limit` to `POST /sort`).
- **(added)** Add comments (drop a file, or paste), choose which set to work on, delete a set (after asking, and saying it cannot be undone), and download the brief as a `.md` file (with the synthetic banner when the set is synthetic, and the check note). The page sends the file as it is and never reads the comments itself. A "How do I get my comments into a file?" box says there is no official export button and what the options are; it must only say things that were checked.
- **(added)** While a sort runs, refresh the numbers every few seconds from what is saved so far. A refresh never replaces what is shown with an error.
- Show tables and charts using Chart.js, kept as a pinned copy inside `frontend/` so the page works offline.
- **(added)** Show a clear "Synthetic data" banner while synthetic data is in use.

**Never**
- Call the AI model or any AI service.
- Count, score or sort results. The backend does this.
- Contain any API key or secret.
- Load code or fonts from unknown websites.

**Output:** the page.

**Tests:** the page shows an error message when the backend is off.

---

## `backend/datasets.py` **(added)**

**Job:** Hold the comment sets a person adds through the page, next to the demo comments.

**Allowed**
- Add a set from the **bytes** of a `.csv` or `.xlsx` file (`POST /upload`), or from pasted text (`POST /paste`, one comment per line; lines that are only `Reply`, a like count, a time such as "3 days ago" or an @name are skipped and counted).
- Write the bytes to a temporary file inside `data/uploads/`, let `collector.py` clean them, delete the temporary file, and keep only the **cleaned** copy: `data/uploads/<12 hex characters>/comments.csv` (no usernames, no other columns), `results.csv` (that set's own sorted answers) and `meta.json` (display name, real or synthetic, where it came from, counts).
- List the sets, and delete one set's folder (`DELETE /datasets/<id>`). The demo comments cannot be deleted.
- Limits: 10 MB per file (an `.xlsx` may not unpack to more than 100 MB), 1,000,000 pasted characters, 50,000 comments, 20 sets.

**Never**
- Keep a raw upload, or a username.
- Take a path from the caller. A file name is only used for its ending (`.csv` or `.xlsx`) and, cleaned to letters, digits, spaces, dots and dashes, as the display name. Ids must match `^[0-9a-f]{12}$`; a symlink is never followed.
- Accept a set without being told whether it is **real or synthetic**. There is no default, and the banner follows the set that is showing (global rule 13).
- Share results between sets: each set has its own `results.csv`, so comment ids never mix. A set is scored (`GET /score`, and the labelled pick of `POST /sort`) only against **its own** frozen hand labels, `data/uploads/<id>/labels.csv`, never the demo's, and the demo is never scored against a set's. Until that file exists, `/score` says how to make it. The classical models are not scored for an added set (no out-of-fold predictions for it, and the demo's are never used), and the message says so.
- Touch the network or the model, or put comment text in an error message.
- Be committed to git: `data/uploads/` is in `.gitignore`.

- Hold the set's label sheets, draft merge and frozen labels (`labelling/` and `labels.csv` inside the set's folder, see `labelsheet.py` and `labelmerge.py` with `--set <id>`). Deleting the set deletes them too.

**Tests:** hand-made files in `tmp_path`; usernames never stored; the temporary file is gone after a success and after every failure; bad types, empty, binary, fake `.xlsx`, zip-bomb, too big, too many comments, too many sets; path-like names; real-or-synthetic required; deleting stays inside `data/uploads/`; pasted-line rules.

---

## `backend/labelsheet.py` and `backend/labelmerge.py` **(added)**

**Job:** Make the blank label sheets for the two human labellers, then merge their finished sheets into the frozen `data/labels.csv`. Run by hand, not by the API.

**Allowed**
- `labelsheet.py`: pick a fixed random sample (seed 42) of cleaned comments and write one `.xlsx` per labeller into `data/labelling/` (or, with `--set <id>`, into that comment set's own folder, taking real or synthetic from the set), with only `comment_id`, `text`, an empty `label` (dropdown of the 7 groups) and `notes`. The two sheets hold the same comments in a different order. `--synthetic` or `--real` is required, and the sheet says so.
- `labelmerge.py merge`: read both finished sheets, keep the comments **both** people labelled, check them, write `data/labelling/merged_draft.csv` and `data/labelling/disagreements.xlsx` (the comments they labelled differently, with an empty `label` for them to agree on), and print agreement and kappa.
- `labelmerge.py finish`: write `data/labels.csv` (`comment_id, label_a, label_b, label, notes`) once every disagreement has an agreed label from the 7 groups, and make it read-only.

**Never**
- Put a model answer, the synthetic generator's intended group, the spam flag or any other hint in a sheet. A sheet that has an intended-group column is refused.
- Label anything itself, or read `data/results.csv`, `data/synth/intended.csv` or any model output.
- Overwrite a sheet, the draft, the disagreements sheet or `data/labels.csv` that already exists. They may hold the team's decisions or frozen labels. To start again, move or delete the file by hand.
- Write a labels file with a blank, misspelt or unresolved label. It stops and lists the comment ids.
- Print comment text. Messages name comment ids only.
- Put `data/labelling/` in git. Only the finished `data/labels.csv` is committed. Sheets, drafts and labels of a set added through the page live in `data/uploads/<id>/`, which is never committed (the sheets hold real comment text).

**Tests:** fake sheets with hand-worked agreement and kappa; both-labelled-only rule; misspelt, duplicate, missing-id and changed-text rows stop the merge by id; nothing is overwritten; `finish` refuses an open disagreement; `score.py` accepts the finished file.

---

## `data/`

**Allowed**
- `sample.csv` or `sample.xlsx` (fake or anonymised comments).
- `labels.csv` or `labels.xlsx` (the hand labels, usernames removed).
- **(added)** `results.csv` (each model's groups and the model that gave them: `gemma4:e4b`, `gemma4:e2b`, `logreg`, `xgboost`) and `docs/data_sources.md` (where each file came from).
- **(added)** `models/` (trained ML files and their metadata). Local only. Put `models/` in `.gitignore`. A model trained on synthetic data only may be committed if we choose to.

**Never**
- Store raw comment files in GitHub. Put `data/raw/` in `.gitignore`.
- Include real names, usernames or personal details.
- **(added)** Commit `data/synth/intended.csv` to a place the labellers can see it before they finish labelling.

**Rule for the team:** raw exports stay in `data/raw/` on your own laptop. Only the cleaned, anonymised sample and the labels go into the repo.

**(changed) Frozen labels:** once the 300 labels are finished, nobody edits them after seeing the AI's answers. If the group definitions change later, make a new labelled file, keep the old one, and say so in the results.

---

## Quick checklist before every commit

- [ ] No paid or hosted AI service used
- [ ] Only `.csv` or `.xlsx` data used
- [ ] No usernames or raw files committed
- [ ] `labels` file unchanged, unless a new file was made and noted
- [ ] No counting or arithmetic done by the AI or the ML models
- [ ] ML: fitted only on training folds, scored only out-of-fold, never trained on `intended.csv`
- [ ] ML: seeds fixed, no model files from outside `models/`, `models/` not committed if real data was used
- [ ] Synthetic data still labelled as synthetic
- [ ] Tests pass (`pytest`), with no real model calls
- [ ] The change matches the approved plan

---

## Open decisions (settle before building)

1. **Who writes the synthetic comments?** **Settled 2026-11-28:** hand-written templates and phrase lists in plain Python, with a fixed seed (`docs/synth_plan.md`).
2. **How are "similar requests" grouped** for the top-5 list? **Settled 2026-11-27:** keyword topics in plain pandas (`TOPIC_KEYWORDS` in `counts.py`).
3. **Is `gemma4:e4b` the "bigger" model for the comparison?** **Settled 2026-11-28:** yes; `gemma4:e2b` is the smaller one.
4. **Does an ML model ever replace Gemma in `/sort`?** **Settled 2026-11-29 (CS partner; BBA partner to confirm):** yes, `logreg` is the default sorter; Gemma stays available and still writes the report.
