# FanVoice

**What does my audience want me to make next?**

FanVoice reads the comments on a creator's videos (from a CSV or Excel file), sorts every comment into one of seven groups, counts them with plain pandas, and writes a short, number-checked brief: the top content requests, the most common complaints, and the questions people keep asking. A small web page shows the results.

The sorting is done by a **classical machine-learning model** (logistic regression) that learned from comments people sorted by hand. Two local Gemma models and XGBoost can sort too, and every model is scored against the same hand labels, so you can see which one to trust. A local Gemma model is used only to write the brief.

Everything runs on your own computer. No comment is sent to an outside service.

> **Important: the demo data is synthetic.** The channel, the videos and the ~3,000 comments in the demo are made up by a generator in this repository. Any accuracy shown for them is **not** real-world accuracy. The page says so in a banner whenever synthetic data is showing.

![FanVoice: the "Make this next" tab, ranking what fans ask for (synthetic demo data)](assets/screenshots/1-overview.png)

<details>
<summary><b>More screenshots</b>: groups, complaints, trends, evaluation (all synthetic demo data)</summary>

**What fans write:** every comment sorted into the 7 groups, with mixed-language (Hinglish) comments shown as their own part of each bar.

![What fans write tab](assets/screenshots/2-groups.png)

**Major complaints:** complaint share per video (the planted spike on one video stands out) and the 3 most-liked complaints, without usernames.

![Major complaints tab](assets/screenshots/3-complaints.png)

**Trends:** comments per group and content requests per topic, week by week.

![Trends tab](assets/screenshots/4-trends.png)

**Evaluation:** every model scored on the same 199 hand-labelled comments, against how often the two human labellers agree (the gold line). These are scores on synthetic comments, not real-world accuracy.

![Evaluation tab](assets/screenshots/5-evaluation.png)

</details>

## What it does

- **Sorts comments** into 7 groups: `praise`, `question`, `content request`, `complaint`, `suggestion`, `spam`, `other`. Mixed-language comments (for example Hinglish) get their own flag and are reported separately, not hidden.
- **Ranks what fans ask for.** Content requests are grouped into topics and ranked by how many comments and likes they have.
- **Finds the complaint hot-spots** per video, and shows trends over time.
- **Writes a short brief** with a local Gemma model. Every number in it is checked against the counted tables, and a person should still read it.
- **Measures how good the sorting is.** Two people label a sample of comments by hand, blind. Two classical models (logistic regression, XGBoost) and two Gemma models are scored against those labels, with per-group precision, recall and F1.
- **Lets you add your own comments** by dropping a `.csv` or `.xlsx` file, or by pasting comments, and keeps each set separate from the demo data.

## How it works

```
CSV / Excel file
   |
   v
collector     cleans the file, drops usernames, flags spam and mixed-language comments
   |
   v
sorter        gives every comment one of the 7 groups
   |          (default: logistic regression. Also available: XGBoost, Gemma e4b, Gemma e2b)
   v
counts        plain pandas: group counts, top requests, complaint hot-spots, trends
   |
   v
brief + page  a local Gemma model writes the brief from the counted tables; every number is checked
```

1. **Collect.** `backend/collector.py` loads a `.csv` or `.xlsx`, removes usernames, empty and emoji-only rows and exact duplicates, flags obvious spam (links, repeated characters), and flags mixed-language comments such as Hinglish.
2. **Sort.** One comment in, one of the 7 groups out. The default sorter is a logistic-regression model trained on hand-labelled comments (explained below). It runs quickly on an ordinary laptop and needs no AI model. You can choose XGBoost or a Gemma model instead.
3. **Count.** All counting, ranking and trends are plain pandas, never a model. Content requests are grouped into topics by the words they use and ranked by how many comments and likes they have. Complaints are counted per video, and the page shows weekly trends.
4. **Write the brief.** A local Gemma model turns the counted tables into a short text. It is never given raw comments to count from, and every number in its text must appear in the counted tables, or the brief is rejected.
5. **Score.** Every model is compared with the same frozen hand labels, so the page can show how good each one really is.

Rules that hold everywhere:

- **No model counts.** Sorting is the model's job; counting, ranking and trends are plain pandas.
- **The hand labels are frozen** once they are finished and are never edited after seeing any model's answers.
- **Classical models are scored only on predictions made without having seen that comment** (out-of-fold), and never on the synthetic generator's own answer key.

The rules for every file are written down in [RULES.md](RULES.md).

## How the machine learning part works

The idea in one sentence: show a model many comments that people have already sorted, let it learn which words and patterns go with which group, then ask it to guess the group of comments it has never seen.

**1. Hand labels (the answer key).** Two people sorted 199 comments each, on their own and without seeing any model's answer, following [labels/guide.md](labels/guide.md). They agreed on 78.9% of them (Cohen's kappa 0.70). They settled the 42 disagreements together, and the final labels are frozen in `data/labels.csv`. The models learn from these labels and are scored against them.

**2. Turning text into numbers** (`backend/ml/features.py`). A model can only use numbers, so each comment becomes a long list of them:

- **Word scores (TF-IDF).** Each word or two-word phrase gets a score that is high when it appears often in this comment but rarely across all comments. So "please" and "next video" count for more than "the".
- **Character scores (TF-IDF on 2 to 5 letter pieces).** This still works when a word is misspelt ("pls", "vidoe") or written in Hinglish spelling, because most of the pieces still match.
- **Six simple signals:** comment length, has a question mark, has a link, share of capital letters, number of emoji, and the mixed-language flag.

The video, the date and the like count are deliberately left out, so a model cannot cheat by learning "comments on that video are usually complaints".

**3. Two models** (`backend/ml/train.py`).

- **Logistic regression** gives each feature a weight for each group, adds them up, and picks the group with the highest total. It is simple, fast and easy to inspect. Groups are weighted so the small ones count as much as `praise`, which is the biggest group.
- **XGBoost** builds many small decision trees one after another, each correcting the mistakes of the ones before. We keep the trees shallow (2 or 3 levels) and few (50 or 100), because 199 labelled comments is little data for a big model.

**4. Testing honestly (out-of-fold).** If a model is scored on comments it learned from, the score is meaningless: it has just seen the answers. So the 199 labelled comments are split into 5 parts. The model trains on 4 parts and predicts the 5th, and this repeats until every comment has been predicted by a model that never saw it. Those out-of-fold predictions are the only ML predictions that are scored. Three more rules keep the test fair:

- Everything that learns from data (the word and character scores) is refitted inside each fold, on the training part only, so nothing leaks from the test part.
- The small settings grid (for example how strongly logistic regression is regularised) is tuned only inside the training part of each fold (nested cross-validation), never on the part used for the score.
- Random seeds are fixed (42), so running it again gives the same predictions.

**5. The model that sorts new comments.** After testing, each model is fitted once more on all 199 labelled comments and saved in `models/` with its settings, library versions, the number of training comments and a hash of the data it was trained on. These files stay on your computer and are not committed to git. They are only loaded after a hash check, because saved model files can run code when loaded. Its predictions for the 199 labelled comments are never scored, because it has seen their answers.

**6. Scoring** (`backend/score.py`). Accuracy alone flatters a model when one group is large: `praise` is about 45% of the synthetic comments, so a model that always said "praise" would already be right 45% of the time. The score table therefore also shows per-group precision (when it says "complaint", how often is it right), recall (how many real complaints it finds) and F1 (the two combined), plus **macro-F1**, the average of the per-group F1 scores in which every group counts equally. A group with fewer than 10 labelled examples gets a warning, because its score is not reliable.

**What the ML models never do:** count, rank or write the brief.

**Where the models are weak.** `spam` and `other` are weak for every model. In the labelled set, `spam` and `suggestion` have only 10 examples each and `other` has 12, which is little to learn from. XGBoost does worst of all (macro-F1 0.56 in the table below), because boosted trees need more data than this. The folds are split evenly by group but not by video (the labelled set covers only 8 videos), so near-identical comments from one video can sit on both sides of a split and the ML scores may be too high.

## The seven groups

| Group | Meaning |
|---|---|
| `praise` | Compliments the video or creator, with no request or question |
| `question` | Asks something about the video's content or the creator |
| `content request` | Asks for a future video or topic |
| `complaint` | Dislikes something: audio, pacing, errors, clickbait |
| `suggestion` | Advice on how to improve the videos, not a request for a new topic |
| `spam` | Promotion, links, bots, unrelated chatter |
| `other` | Cannot be placed in any group above |

## Results

Every model is scored on the same 199 hand-labelled comments. The two classical models are scored out-of-fold only (see above).

| Model | Comments scored | Accuracy | Macro-F1 |
|---|---|---|---|
| gemma4:e4b | 199 | 86.9% | 0.84 |
| Logistic regression (out-of-fold) | 199 | 85.4% | 0.77 |
| gemma4:e2b | 199 | 79.9% | 0.74 |
| XGBoost (out-of-fold) | 199 | 73.4% | 0.56 |

Agreement between the two human labellers: 78.9% (Cohen's kappa 0.70). This is a useful yardstick: when two people disagree this often, a model cannot be expected to do much better against their labels.

**These numbers are measured on synthetic comments and are not real-world accuracy.**

What they show: logistic regression came close to the bigger Gemma model (85.4% against 86.9%) and runs with no AI model, which is why it is the default sorter. Retrain and rescore on real hand-labelled comments before claiming anything about real audiences.

## Run it

**You need:** Python 3.14 (the versions in `requirements.txt` are pinned to it). That is all for sorting: no AI model, no big download, no special hardware. On a Mac, also run `brew install libomp` once, because the training code loads XGBoost, which needs it.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m backend.ml.train --comments data/sample_synth.csv --labels data/labels.csv --synthetic
.venv/bin/python -m backend.main --open
```

The training step runs once. It tests logistic regression and XGBoost on the frozen hand labels (out-of-fold), writes the predictions the scores come from, and saves the models in `models/`. Those files are not committed to git, so every fresh copy of the project trains once. The demo comments are synthetic, hence `--synthetic`.

The page is at `http://127.0.0.1:8000`; the server listens on this computer only. A pill at the top tells you whether the trained model is ready. On a Mac you can also double-click `start.command` instead of the last command.

To sort a file from the command line with a saved model:

```bash
.venv/bin/python -m backend.ml.predict --comments data/sample_synth.csv --model logreg
```

### Optional: add a local AI model (Gemma)

You only need this for **the written brief**, or if you want a Gemma model to sort instead of logistic regression.

1. Install [Ollama](https://ollama.com).
2. Pull a model: `ollama pull gemma4:e2b` (about 7.5 GB), or `gemma4:e4b` (about 9.5 GB, bigger and slower).

Allow plenty of disk space and memory. The team ran both on a 16 GB Mac, which was under memory pressure with `e4b`. On that Mac `gemma4:e4b` sorted about 1.2 comments per second and `gemma4:e2b` about 5.5 (48-comment runs), so use the page's "How many" menu to sort a sample of 300 first. The classical models need no download and sort much faster.

### Settings

Settings go in a `.env` file (all optional): `FANVOICE_SORT_MODEL` (who sorts by default; `logreg` unless you change it), `FANVOICE_MODEL`, `FANVOICE_DATA_FILE`, `FANVOICE_DATA_IS_SYNTHETIC`, `FANVOICE_LABELS_FILE`, `FANVOICE_SORT_WORKERS`, `FANVOICE_PORT`. See the top of `backend/main.py`.

## Using your own comments

There is no official "export comments" button on YouTube Studio or Instagram. Ways to get a file:

1. **Copy and paste** the comments into the page's paste box (one per line). Lines that are only `Reply`, a like count, a time such as "3 days ago", or an @name are skipped. A comment that runs over several lines becomes several comments.
2. **A spreadsheet:** paste the comments into Google Sheets or Excel, one per row, type `text` in the cell above them, and download as CSV UTF-8.
3. **An export tool** you trust. These are made by other companies, so check what they collect first.

On the page, open "Add your own comments", say whether they are real or made-up, then add them. The raw upload is never kept, only a cleaned copy without usernames, saved in `data/uploads/` (which is never committed). The files in `data/uploads/` are real people's comments: do not share them.

## Tests

```bash
.venv/bin/python -m pytest
```

The tests use tiny fake data. They never call the real model or the network. The page itself is checked by hand in a browser, not by JavaScript tests.

## Project layout

| Path | Job |
|---|---|
| `backend/collector.py` | Load a CSV or `.xlsx`, clean it, flag spam and mixed language, drop usernames |
| `backend/groups.py` | The 7 groups and their definitions |
| `backend/ai.py` | The only file that talks to the local model |
| `backend/sorter.py` | One comment in, one group out, cached |
| `backend/counts.py` | All counting, ranking and trends, in plain pandas |
| `backend/report.py` | The brief, with every number checked |
| `backend/ml/features.py` | Turns comment text into numbers (word and character TF-IDF, six simple signals) |
| `backend/ml/train.py` | Trains logistic regression and XGBoost, tests them out-of-fold, saves them |
| `backend/ml/predict.py` | Loads a saved model (hash-checked) and sorts comments |
| `backend/score.py` | Scores every model against the hand labels |
| `backend/synth.py` | The synthetic comment generator, with planted answers |
| `backend/datasets.py` | Comment sets added through the page |
| `backend/labelsheet.py`, `backend/labelmerge.py` | Make the label sheets, and merge the two labellers' work |
| `backend/main.py` | The API, and it serves the page |
| `frontend/` | The page (HTML, CSS, JavaScript, a pinned copy of Chart.js) |
| `labels/guide.md` | The labelling guide |
| `RULES.md`, `CLAUDE.md` | Rules for each file, and working notes |

## Honest limits

- The demo is **synthetic**; real-world accuracy has not been measured yet.
- Topics for your own comments are found automatically from the words people use, so they are rough.
- The brief is written by a small local model. Its numbers are checked, but a person should read it before using it.
- The classical models learned from only 199 labelled comments, and three groups have about 10 examples each. More hand labels, ideally of real comments, would help most.
- Writing the brief and sorting with Gemma need a local model: a fairly large download and a computer with enough memory. Sorting with logistic regression does not.

## Team

<!-- TODO: names and roles. The project has a CS partner (backend, frontend, measurement) and a BBA partner (group definitions, labelling guide, case study). -->

## Licence

<!-- TODO: choose a licence before making the repository public. -->
