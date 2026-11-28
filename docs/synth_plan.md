# Synthetic data plan

> **DRAFT for the BBA partner to review.** Drafted by the CS partner (with Claude Code) on 2026-11-28 so step 6
> (`backend/synth.py`) can start. The BBA partner owns this file: change anything below, then tell the CS partner,
> because `synth.py` and its tests follow this file exactly.

**Everything here is synthetic.** The channel, the creator and every comment are made up. Accuracy measured on this
data is never presented as real-world accuracy (`RULES.md`, global rule 13).

## Decisions this plan uses

- **Open decision 1 (settled 2026-11-28): hand-written templates in plain Python.** `synth.py` mixes phrase lists
  and templates with a fixed random seed. No AI writes the comments. This means fast runs, the same output every
  time, exact planted answers, and the model being tested never writes its own test data.
- **Open decision 2 (settled 2026-11-27): keyword topics.** Content requests are grouped into topics by keywords in
  `backend/counts.py` (`TOPIC_KEYWORDS`). The keyword list is in the "Topics" section below.
- Random seed: `20260601`. The same seed always gives the same files.

## The fictional channel

- **Name:** Kodekiln (fictional). It makes coding tutorials for beginners and intermediate learners.
- **Audience:** English-speaking, with a large Indian audience, so some comments are in Hinglish.
- **Creator:** called "the creator" only. No personal name is used anywhere.

## Videos (12, one a week, Mondays, 1 June – 17 August 2026)

| video_id | Published (UTC) | Title | Comments |
|---|---|---|---|
| v01 | 2026-06-01 | Git basics in 15 minutes | 300 |
| v02 | 2026-06-08 | Python list comprehensions explained | 290 |
| v03 | 2026-06-15 | My VS Code setup for 2026 | 280 |
| v04 | 2026-06-22 | SQL joins, finally explained | 270 |
| v05 | 2026-06-29 | Build a REST API with FastAPI | 260 |
| v06 | 2026-07-06 | Regex without the pain | 250 |
| v07 | 2026-07-13 | Docker in 10 minutes | 260 |
| v08 | 2026-07-20 | JavaScript promises vs async/await | 240 |
| v09 | 2026-07-27 | How I debug any bug | 230 |
| v10 | 2026-08-03 | Big-O notation for beginners | 220 |
| v11 | 2026-08-10 | Pandas in one hour | 210 |
| v12 | 2026-08-17 | Writing clean functions | 190 |
| | | **Total** | **3,000** |

- The titles do not contain any of the top 5 topic keywords below, so a title can never give a topic away.
- **Comment dates:** each comment's date is its video's date plus a delay. Most comments arrive in the first 7 days
  and a few keep arriving later. No comment is dated after **2026-08-30** (a Sunday). That gives 13 full weeks,
  Monday 1 June to Sunday 30 August, which is about 13 points on the weekly trend.
- **Plain Python sets every number** (IDs, dates, like counts) from the seed. IDs are `s0001` to `s3050` and
  `v01` to `v12`.
- **Like counts:** most comments get 0–5 likes and a few get hundreds (a long-tail draw from the seed). The planted
  answers do not depend on likes.

## Group mix (3,000 kept comments)

Realistic, not an even split. Mostly praise.

| Group | Share | Comments |
|---|---|---|
| praise | 45% | 1,350 |
| question | 12% | 360 |
| content request | 15% | 450 |
| complaint | 8% | 240 |
| suggestion | 7% | 210 |
| spam | 6% | 180 |
| other | 7% | 210 |
| **Total** | 100% | **3,000** |

Each group has at least 180 comments, so the 300-comment labelling set (see below) gets at least 10 of each group.

## Planted answers (what the tests must find)

### 1. Top 5 content requests

| Rank | Topic | Requests |
|---|---|---|
| 1 | system design | 120 |
| 2 | react | 95 |
| 3 | rust | 75 (this is also the rising topic) |
| 4 | interview prep | 60 |
| 5 | linux | 45 |

- The gaps between ranks are at least 15 requests, so the order survives a few comments the classifier gets wrong.
- **Long tail** (must stay below the top 5): kubernetes 10, flutter 10, excel 10.
- **Vague requests with no topic** ("make more videos like this", "part 2 please"): 25. These are counted as
  `unmatched_requests` in `counts.py`.
- Check: 395 (top 5) + 30 (long tail) + 25 (vague) = **450**.
- Each request names exactly one topic, never two.
- No more than 10% of a topic's requests misspell its keyword (for example "raect"). Keyword matching misses those,
  and the top 5 order must still hold.

### 2. Complaint spike: v07 "Docker in 10 minutes"

- v07 gets **91 complaints out of 260 comments (35%)**. They are about the audio: an echo, music louder than the
  voice, and the sound out of sync.
- The other 149 complaints are spread over the other 11 videos, about 5–6% each and never more than 17 per video.
- Tests check that v07 is first in `complaints_per_video` and `most_complained`, both by count and by share.

### 3. Rising topic: rust

| Month | Rust requests |
|---|---|
| June | 10 |
| July | 20 |
| August | 45 |
| **Total** | **75** |

- The other topics are spread evenly over time, in step with the comment volume.
- Tests check that rust's weekly count in `topic_trend` is clearly higher in August than in June, while the other
  top 5 topics stay roughly flat.

## Topics and keywords (copy into `TOPIC_KEYWORDS` in `backend/counts.py`)

Keywords are whole words, and upper or lower case doesn't matter.

| Topic | Keywords |
|---|---|
| system design | system design, hld, lld |
| react | react, reactjs, react.js |
| rust | rust, rustlang |
| interview prep | interview, interviews, leetcode, dsa |
| linux | linux, ubuntu |
| kubernetes | kubernetes, k8s |
| flutter | flutter |
| excel | excel, spreadsheet |

The templates use these keywords only inside content requests for that topic. Other groups may mention a topic
("react is hard lol" as `other`), because `counts.py` only matches content requests, but keep this rare: at most 2%
of non-request comments.

## Messy on purpose

Changes are applied by plain Python with the seed, and the counts are fixed:

- **Typos:** about 10% of comments (swapped letters, a missing letter, "u" for "you", "pls").
- **ALL CAPS:** about 5%.
- **One-word comments:** about 8% ("nice", "first", "helpful", "wow").
- **Emoji:** about 25% contain at least one emoji.
- **Hinglish:** **12% (360 comments)**, spread across every group in the same mix as above. Each one contains at
  least one word from the collector's `HINGLISH_WORDS` list (for example "bhai", "bahut", "accha", "banao"), so
  the collector flags it. English-only comments never use those words. About 20 of the Hinglish comments are content
  requests that keep the topic keyword in English ("bhai rust pe video banao").
- **Ambiguous:** **5% (150 comments)** that could fit two groups, for example:
  - praise plus a request ("great video, now do react!")
  - a request phrased as a question ("can you do linux next?")
  - a complaint with a fix ("audio is bad, get a better mic")

  Their intended group follows the tie-break rules in `labels/guide.md`. They are marked `is_ambiguous` in
  `intended.csv`.
- **Spam:** 60% of spam has a link (the collector flags these). The other 40% has no link (bot-like text,
  "sub4sub", self-promotion without a URL), so the model is tested on spam the flag misses.

## Rows the collector should remove

So the collector is tested on this file too, `synth.py` also writes **50 junk rows**: 30 emoji-only comments and 20
exact duplicates. That makes **3,050 raw rows**, which become **3,000** after cleaning. Junk rows are listed in
`intended.csv` with `expect_dropped = True` and no intended group.

## Output files

| File | Columns | Who may see it |
|---|---|---|
| `data/sample.csv` | `comment_id, video_id, video_title, published_at, text, like_count` | Everyone |
| `data/synth/intended.csv` | `comment_id, intended_group, topic, is_mixed_language, is_ambiguous, is_spike, expect_dropped` | **Not the labellers** until labelling is finished |

- `sample.csv` never has an intended-group column.
- `data/synth/` is gitignored.
- Write a line in `docs/data_sources.md` saying that `sample.csv` is synthetic and made by `synth.py` with seed
  `20260601`.

## Labelling set (300 comments)

- Picked from `sample.csv` with a fixed seed.
- Stratified by intended group, so each group has at least 10 comments.
- About 12% Hinglish and about 5% ambiguous, the same as the full file.
- Written as a label sheet with `comment_id` and `text` only (no video title, no intended group). The two labellers
  label it blind, following `labels/guide.md`.
- **Open item for the team:** should `synth.py` write this sheet (`data/label_sheet.csv`)? `RULES.md` lists only
  `sample.csv` and `intended.csv` as its outputs, so this needs a one-line rule change if yes.

## What the tests in `tests/test_synth.py` check

- 3,050 raw rows, 3,000 after the collector, 12 videos, every date inside 1 June – 30 August 2026.
- The group mix, Hinglish count and ambiguous count from the tables above, exactly.
- The planted top 5, the v07 spike and the rust rise are present in `intended.csv` and found by `counts.py` when
  `counts.py` is given the intended groups as a fake model.
- `sample.csv` has no intended-group column.
- The same seed gives byte-identical files.
