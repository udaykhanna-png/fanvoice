# FanVoice

**What does my audience want me to make next?**

FanVoice reads the comments on a creator's videos (from a CSV or Excel file), sorts every comment into one of seven groups with a local AI model, counts them with plain pandas, and writes a short, number-checked brief: the top content requests, the most common complaints, and the questions people keep asking. A small web page shows the results.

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
- **Writes a short brief** with a local model. Every number in it is checked against the counted tables, and a person should still read it.
- **Measures how good the sorting is.** Two people label a sample of comments by hand, blind. The AI models and two classical models (logistic regression, XGBoost) are scored against those labels, with per-group precision, recall and F1.
- **Lets you add your own comments** by dropping a `.csv` or `.xlsx` file, or by pasting comments, and keeps each set separate from the demo data.

## How it works

```
CSV / Excel  ->  collector  ->  sorter (Gemma through Ollama)  --+
                           \->  ML models (logreg, XGBoost)  ----+-> counts -> brief -> web page
                                (comparison baselines)
```

- The **AI never counts.** Sorting is the model's job; all counting, ranking and trends are plain pandas.
- The **brief uses only counted numbers,** and every number in it is checked against the counted tables.
- The **hand labels are frozen** once they are finished and are never edited after seeing the AI's answers.
- The classical models are scored **only on predictions made without having seen that comment** (out-of-fold), and never on the synthetic generator's own answer key.

The rules for every file are written down in [RULES.md](RULES.md).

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

<!-- TODO: fill this in once the hand labels are finished and frozen. Keep the "synthetic" label. -->

| Model | Comments scored | Accuracy | Macro-F1 |
|---|---|---|---|
| gemma4:e4b | TODO | TODO | TODO |
| gemma4:e2b | TODO | TODO | TODO |
| Logistic regression (out-of-fold) | TODO | TODO | TODO |
| XGBoost (out-of-fold) | TODO | TODO | TODO |

Agreement between the two human labellers (Cohen's kappa): TODO.
These numbers are measured on **synthetic** comments.

## Run it

You need:

- **Python 3.14** (the versions in `requirements.txt` are pinned to it).
- **[Ollama](https://ollama.com)** with one of the two Gemma models. The models are large (about 7.5 GB for `gemma4:e2b`, 9.5 GB for `gemma4:e4b`), so allow plenty of disk space and memory. The team ran both on a 16 GB Mac, which was under memory pressure with `e4b`.
- On a Mac, the OpenMP library for XGBoost: `brew install libomp`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull gemma4:e2b        # or gemma4:e4b, the bigger and slower one
```

Start it:

```bash
.venv/bin/python -m backend.main --open
```

On a Mac you can also double-click `start.command`. The page is at `http://127.0.0.1:8000`; the server listens on this computer only. A pill at the top of the page tells you whether the AI model is ready.

Settings go in a `.env` file (all optional): `FANVOICE_MODEL`, `FANVOICE_DATA_FILE`, `FANVOICE_DATA_IS_SYNTHETIC`, `FANVOICE_LABELS_FILE`, `FANVOICE_SORT_WORKERS`, `FANVOICE_PORT`. See the top of `backend/main.py`.

**Speed.** On the team's 16 GB Mac, `gemma4:e4b` sorted about 1.2 comments per second and `gemma4:e2b` about 5.5 (48-comment runs). Use the page's "How many" menu to sort a sample of 300 first.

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
| `backend/ml/` | Features, training (out-of-fold), and prediction for the classical models |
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
- Running a local model needs a fairly large download and a computer with enough memory. A lighter option (classical models only) depends on the scores above.

## Team

<!-- TODO: names and roles. The project has a CS partner (backend, frontend, measurement) and a BBA partner (group definitions, labelling guide, case study). -->

## Licence

<!-- TODO: choose a licence before making the repository public. -->
