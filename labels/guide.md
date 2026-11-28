# Labelling guide

> **DRAFT for the BBA partner to review.** Drafted by the CS partner (with Claude Code) on 2026-11-28. The BBA
> partner owns this guide. Agree on it **before** anyone labels, because the labels are frozen once they're finished
> (`RULES.md`, "Frozen labels"). If a definition changes after labelling has started, start a new label file, keep
> the old one, and say so in the results.

## The job

Give every comment exactly **one** of the 7 groups below. Read only the comment text. Do not look at any AI answer,
`data/results.csv` or `data/synth/intended.csv` while labelling.

## The 7 groups

The names are fixed (`backend/groups.py`). Write them exactly as shown, in lower case, with the space in
`content request`.

### `praise`
Compliments the video or the creator, with no request or question.
- "This finally made git click for me, thank you"
- "Best explanation of joins on the whole internet 🙌"
- Not praise: "Great video! Can you do one on Docker?" That asks for a video, so it is `content request` (rule 1).

### `question`
Asks something about this video's content, or about the creator.
- "Why did you use a set instead of a list at 4:10?"
- "Which keyboard is that?"
- Not a question: "Can you make a video on linux?" That asks for a future video, so it is `content request` (rule 1).

### `content request`
Asks for a future video or topic.
- "Please do a full system design series"
- "bhai rust pe ek video banao"
- "Part 2 please!" counts too, even though it names no topic.

### `complaint`
Dislikes something about the video: the audio, the pacing, mistakes, clickbait, ads, and so on.
- "The music is louder than your voice, I can't hear anything"
- "Title says 10 minutes, the video is 25. Clickbait"
- "Audio is terrible, get a better mic" is still a complaint: it names a problem (rule 2).

### `suggestion`
Friendly advice on how to make the videos better, with no complaint about a problem. Not a request for a new topic.
- "Chapters in the timeline would make this easier to come back to"
- "Maybe zoom in a bit when you type"

### `spam`
Promotion, links, bots, and chatter that has nothing to do with the video.
- "Check my channel for free courses!!! link in bio"
- "sub4sub anyone?"
- "Who else is eating dinner right now"

### `other`
A comment that fits no group above, or is too short or unclear to place.
- "first"
- "hmm"
- "2026 anyone?"

> **To confirm (BBA partner):** "unrelated chatter" belongs to `spam` in the group definitions. Very short
> reactions like "first" go to `other` here, which matches the example comments already in `backend/sorter.py`.
> If you'd rather put "first" in `spam`, change this guide **and** tell the CS partner so the sorter's examples
> change too.

## Tie-break rules (use them in this order)

When a comment could fit two groups, the **first** rule that applies decides.

1. **Link or promotion → `spam`**, whatever else the comment says.
   "Nice video, check out my course at kodekiln-deals.shop" is `spam`.
2. **Asks for a future video or topic → `content request`**, even when the comment also praises, or is phrased as a
   question. "Love this! Could you do react next?" is `content request`.
3. **Names a problem with this video → `complaint`**, even if it also gives a fix.
   "Audio echoes, please fix your mic" is `complaint`.
4. **Asks something → `question`**, even with praise. "Great video, what font is that?" is `question`.
5. **Advice on format, length, editing or style → `suggestion`.** Advice about *what topic to cover next* is
   rule 2 instead.
6. **Only praise → `praise`.**
7. **Nothing above fits, or you can't tell → `other`.**

Sarcasm counts as what it means, not what it says. "Wow, 5 minutes of intro, amazing" is `complaint`.

## Hinglish and other mixed-language comments

- Label them by meaning, exactly like English comments. "Bahut accha samjhaya" is `praise`.
- You do **not** need to mark the language. The collector sets `is_mixed_language` by itself, and the results show
  these comments as their own split.
- If you can't understand a comment, label it `other` and write `unsure-language` in the notes column.

## How labelling works

1. **Two labellers, working separately.** Each person labels all 300 comments on their own, without talking about
   them. This is what makes the agreement score (Cohen's kappa) in `score.py` mean something.
2. **Blind.** Use only the label sheet (`comment_id`, `text`). Don't look at AI answers or `intended.csv`. Whoever
   wrote the synthetic templates should not be one of the two labellers.
3. **One sitting per 100 comments**, with breaks, so tiredness doesn't change the labels.
4. **Then compare.** Record both labels, then agree on a final label for each disagreement by talking it through
   with this guide open, still without looking at any AI answer.
5. **Freeze.** Save `data/labels.csv` and don't edit it again. A fix becomes a new file (for example
   `data/labels_v2.csv`), with a note saying why.

### File format: `data/labels.csv`

| Column | Meaning |
|---|---|
| `comment_id` | From the label sheet |
| `label_a` | Labeller A's group |
| `label_b` | Labeller B's group |
| `label` | The final agreed group. Models are scored against this. |
| `notes` | Optional, for example `ambiguous` or `unsure-language`. No usernames. |

Every label must be one of the 7 names exactly. A blank or misspelt label is reported by `score.py`, not ignored.

## Example comments for the AI prompt

`backend/sorter.py` uses 2 example comments per group in its prompt, and its current ones are placeholders. Once
this guide is agreed, pick 2 examples per group from the lists above and send them to the CS partner.

Don't copy these examples into the synthetic templates word for word. If you do, the model sees the test answers in
its own prompt and its score looks better than it is.
