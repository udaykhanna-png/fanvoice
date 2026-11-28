"""Make SYNTHETIC test comments for the fictional channel "Kodekiln".

Everything this file writes is synthetic: the channel, the creator and every comment are made up,
and accuracy measured on this data is never real-world accuracy (RULES.md, global rule 13).

Follows docs/synth_plan.md. Comment text comes from the hand-written template banks below plus
plain Python and a fixed random seed. No AI writes anything, nothing is sent anywhere, and plain
Python sets every ID, date and like count. The same seed gives byte-identical files.

Outputs (in the folder you choose, default data/):
    sample_synth.csv         comment_id, video_id, video_title, published_at, text, like_count
    synth/intended.csv       the generator's intended group per comment. Keep it away from the labellers.

Run: python -m backend.synth            (never prints comment text, only counts)
     python -m backend.synth --labelling-sheet
         writes only labels/sheet.csv (comment_id, text, empty label) for blind hand-labelling.
"""

import argparse
import hashlib
import random
import re
import string
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from backend.collector import DATA_DIR, HINGLISH_WORDS, is_mixed_language, is_spam
from backend.groups import GROUPS

SEED: int = 20260601
SYNTHETIC_BANNER: str = "SYNTHETIC DATA: made-up channel and comments, not real-world data."

SAMPLE_NAME: str = "sample_synth.csv"
INTENDED_NAME: str = "intended.csv"
INTENDED_DIR: str = "synth"
SAMPLE_COLUMNS: list[str] = [
    "comment_id", "video_id", "video_title", "published_at", "text", "like_count",
]
INTENDED_COLUMNS: list[str] = [
    "comment_id", "intended_group", "topic", "is_mixed_language", "is_ambiguous",
    "is_spike", "expect_dropped",
]

# --- Groups, taken from groups.py by position (tests/test_synth.py checks the positions) ---------
PRAISE, QUESTION, REQUEST, COMPLAINT, SUGGESTION, SPAM, OTHER = GROUPS[:7]


def _by_group(values: tuple[int, ...]) -> dict[str, int]:
    """Pair numbers with GROUPS in groups.py order. Fails loudly if a group was added."""
    if len(values) != len(GROUPS):
        raise RuntimeError("groups.py changed: update the group tables in synth.py.")
    return dict(zip(GROUPS, values))


# --- The plan's numbers (docs/synth_plan.md) -----------------------------------------------------
# (video_id, published date at 12:00 UTC, title, comments). Titles hold no topic keyword.
VIDEOS: list[tuple[str, datetime, str, int]] = [
    ("v01", datetime(2026, 6, 1, 12), "Git basics in 15 minutes", 300),
    ("v02", datetime(2026, 6, 8, 12), "Python list comprehensions explained", 290),
    ("v03", datetime(2026, 6, 15, 12), "My VS Code setup for 2026", 280),
    ("v04", datetime(2026, 6, 22, 12), "SQL joins, finally explained", 270),
    ("v05", datetime(2026, 6, 29, 12), "Build a REST API with FastAPI", 260),
    ("v06", datetime(2026, 7, 6, 12), "Regex without the pain", 250),
    ("v07", datetime(2026, 7, 13, 12), "Docker in 10 minutes", 260),
    ("v08", datetime(2026, 7, 20, 12), "JavaScript promises vs async/await", 240),
    ("v09", datetime(2026, 7, 27, 12), "How I debug any bug", 230),
    ("v10", datetime(2026, 8, 3, 12), "Big-O notation for beginners", 220),
    ("v11", datetime(2026, 8, 10, 12), "Pandas in one hour", 210),
    ("v12", datetime(2026, 8, 17, 12), "Writing clean functions", 190),
]
# A short noun phrase per video that templates can drop into {subject}.
SUBJECTS: dict[str, str] = {
    "v01": "git", "v02": "list comprehensions", "v03": "VS Code", "v04": "SQL joins",
    "v05": "FastAPI", "v06": "regex", "v07": "Docker", "v08": "async/await",
    "v09": "debugging", "v10": "Big-O", "v11": "pandas", "v12": "clean functions",
}
LAST_COMMENT_TIME: datetime = datetime(2026, 8, 30, 23, 59, 59)

GROUP_COUNTS: dict[str, int] = _by_group((1350, 360, 450, 240, 210, 180, 210))
HINGLISH_COUNTS: dict[str, int] = _by_group((162, 43, 54, 29, 25, 22, 25))
AMBIGUOUS_COUNTS: dict[str, int] = _by_group((0, 25, 55, 30, 25, 15, 0))
ONE_WORD_COUNTS: dict[str, int] = _by_group((150, 0, 0, 0, 0, 10, 80))
# One-word Hinglish comments exist only for these groups (no one-word Hinglish spam, say).
ONE_WORD_HINGLISH_GROUPS: tuple[str, ...] = (PRAISE, OTHER)

TOPIC_REQUESTS: dict[str, int] = {
    "system design": 120, "react": 95, "rust": 75, "interview prep": 60, "linux": 45,
    "kubernetes": 10, "flutter": 10, "excel": 10,
}
VAGUE_REQUESTS: int = 25
RUST_TOPIC: str = "rust"
RUST_BY_MONTH: dict[int, int] = {6: 10, 7: 20, 8: 45}
SPIKE_VIDEO: str = "v07"
SPIKE_COMPLAINTS: int = 91
MAX_COMPLAINTS_ELSEWHERE: int = 17

# Whole words, case ignored. A copy of the plan's table; counts.TOPIC_KEYWORDS holds the other copy.
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "system design": ["system design", "hld", "lld"],
    "react": ["react", "reactjs", "react.js"],
    "rust": ["rust", "rustlang"],
    "interview prep": ["interview", "interviews", "leetcode", "dsa"],
    "linux": ["linux", "ubuntu"],
    "kubernetes": ["kubernetes", "k8s"],
    "flutter": ["flutter"],
    "excel": ["excel", "spreadsheet"],
}

N_EMOJI: int = 750
N_CAPS: int = 150
N_TYPOS: int = 300
N_SPAM_WITH_LINK: int = 108
N_DECOYS: dict[str, int] = {OTHER: 15, QUESTION: 10}   # topic words in non-requests: 25 of 2,550
N_JUNK_EMOJI_ONLY: int = 30
N_JUNK_DUPLICATES: int = 20
LABELLING_SIZE: int = 300
LABELS_DIR: Path = DATA_DIR.parent / "labels"
SHEET_NAME: str = "sheet.csv"
SHEET_COLUMNS: list[str] = ["comment_id", "text", "label"]
# The frozen final labels live here. No code in this project may write them (RULES.md, data/).
RESERVED_LABEL_FILES: frozenset[str] = frozenset({"labels.csv", "labels.xlsx"})

EMOJI: list[str] = ["👍", "🔥", "😂", "❤️", "🙌", "👏", "😍", "💯", "🤯", "🙏", "😭", "😅", "🎉"]
JUNK_EMOJI_ONLY: list[str] = ["🔥🔥🔥", "👏👏", "😂", "❤️", "👍", "🙌🙌🙌", "😍😍", "💯", "🤩", "👌👌", "🎉", "😭😭"]


class SynthError(ValueError):
    """The generator or its template banks broke one of the plan's rules."""


# =================================================================================================
# TEMPLATE BANKS (DRAFT).
# Drafted by Claude Code for review by the CS partner and the BBA partner. Edit freely: the checks
# in validate_templates() tell you if a change breaks a rule. Rules:
#   * English templates never use a word from collector.HINGLISH_WORDS.
#   * Hinglish ("hi") templates use at least one of those words.
#   * Slots: {subject} (the video's topic phrase) and {kw} (a keyword of the requested topic).
#   * "topic" and "amb_topic" request templates hold {kw} once; no other template names a topic.
#   * Do not copy the example comments in labels/guide.md word for word.
#   * No real names, no @handles, no real links.
# Key = (group, kind, language). kind: plain | one_word | amb | audio | topic | vague |
#        amb_topic | amb_vague | decoy.
# =================================================================================================
BANKS: dict[tuple[str, str, str], list[str]] = {
    # --- praise: compliments only, no request or question -------------------------------------
    (PRAISE, "plain", "en"): [
        "{subject} finally clicked for me",
        "Nothing else on {subject} comes close to this",
        "Clear, calm and easy to follow. Thank you",
        "I have tried a lot of {subject} tutorials and this is the one that worked",
        "Subscribed after this one",
        "The pacing is perfect, nothing felt rushed",
        "You explain things better than my professor does",
        "Saved this to my playlist for later",
        "Pure gold, thank you for making this",
        "Honestly one of the best coding channels around",
        "Learned more here than in a week of reading docs",
        "Great examples, loved the live coding",
        "This is the video I wish existed when I started",
        "Such a relaxing way to learn {subject}",
    ],
    (PRAISE, "plain", "hi"): [
        "bahut accha video, samajh aa gaya",
        "{subject} ekdum clear ho gaya, shukriya",
        "bahut sahi samjhaya tumne",
        "zabardast explanation, maza aa gaya",
        "sabse accha {subject} tutorial yahi laga",
        "dhanyavad, bahut kuch seekha is video se",
        "ekdum mast video, aise hi banate raho",
        "yaar kya explanation hai, maza aa gaya",
    ],
    (PRAISE, "one_word", "en"): [
        "nice", "wow", "helpful", "great", "awesome", "thanks", "brilliant", "perfect",
        "underrated", "goated", "clean", "legend",
    ],
    (PRAISE, "one_word", "hi"): [
        "zabardast", "shandar", "shukriya", "dhanyavad", "jabardast", "accha", "bohot",
    ],
    # --- question: asks about this video or the creator ---------------------------------------
    (QUESTION, "plain", "en"): [
        "Why did you pick that approach for {subject}?",
        "What font and theme is that?",
        "What keyboard are you typing on?",
        "How long did it take you to learn {subject}?",
        "Does this still work on the latest version?",
        "Is there a repo with the code from this video?",
        "What was the shortcut you used at the start?",
        "Can someone explain the part about {subject} near the end?",
        "Is this approach okay for a big project?",
        "What mic setup do you use?",
        "How do you get your terminal to look like that?",
        "Would this work on Windows too?",
        "Is {subject} used much in real jobs?",
    ],
    (QUESTION, "plain", "hi"): [
        "{subject} kaise kaam karta hai?",
        "yeh sab kya hota hai exactly?",
        "bhai ye shortcut kaunsa tha?",
        "kya ye Windows pe bhi chalega?",
        "mujhe error aa raha hai, kya karu?",
        "aap konsa editor use karte ho?",
    ],
    (QUESTION, "amb", "en"): [
        "Loved this, which editor theme are you using?",
        "Really clear explanation! Does it work the same on Windows?",
        "Thanks for this. How long did it take you to learn {subject}?",
        "Super helpful, is there a repo with the code?",
        "Brilliant video, what laptop is that?",
    ],
    (QUESTION, "amb", "hi"): [
        "bahut accha video, ye theme kaunsi hai?",
        "bhai mast explain kiya, code kahan milega?",
        "zabardast, ye shortcut kya hai?",
    ],
    (QUESTION, "decoy", "en"): [
        "Is {kw} used a lot at work?",
        "Does this also apply to {kw}?",
        "How different is {kw} compared to what you showed here?",
    ],
    # --- content request: asks for a future video or topic ------------------------------------
    (REQUEST, "topic", "en"): [
        "Please make a video on {kw}",
        "Can you do a {kw} series next?",
        "Would love a {kw} tutorial",
        "Next video: {kw}, please!",
        "Do a full {kw} course on this channel",
        "{kw} next please",
        "Can we get a beginner guide to {kw}?",
        "Please cover {kw} soon",
        "Make a video about {kw} pls",
        "Waiting for a {kw} video from you",
        "Any plans for a {kw} video?",
        "Hope you cover {kw} one day",
    ],
    (REQUEST, "topic", "hi"): [
        "bhai {kw} pe ek video banao",
        "{kw} ka tutorial banao please",
        "{kw} pe series chahiye",
        "aap {kw} sikha do na",
        "next video {kw} pe banao bhai",
        "{kw} kab la rahe ho? jaldi banao",
    ],
    (REQUEST, "vague", "en"): [
        "Part 2 when?",
        "Make more videos like this",
        "More of this, please",
        "Please make a part 2 of this one",
        "Do a follow-up video on this",
        "Make a whole series out of this",
        "Need a second part of this one",
        "Another one like this, please",
    ],
    (REQUEST, "vague", "hi"): [
        "part 2 banao bhai",
        "aise aur videos banao",
        "ek aur part chahiye is ka",
        "isi tarah ka video phir se banao",
    ],
    (REQUEST, "amb_topic", "en"): [
        "Great stuff, now do {kw}!",
        "Loved this one, a {kw} video next would be perfect",
        "Could you cover {kw} sometime?",
        "Thanks for this! Any chance of a {kw} series?",
        "Superb. {kw} next, right?",
        "Do you plan to make a {kw} video? Asking for a friend",
        "Can you do {kw} next? Your explanations are the best",
        "This was brilliant, you should cover {kw} too",
    ],
    (REQUEST, "amb_topic", "hi"): [
        "bahut accha video, ab {kw} pe banao",
        "bhai {kw} pe bhi video laao, aap best ho",
        "mast video, {kw} kab aayega?",
    ],
    (REQUEST, "amb_vague", "en"): [
        "Loved it, part 2 please",
        "Great stuff, make more like this",
        "Awesome, please do a follow-up",
        "Really good, waiting for part 2",
    ],
    (REQUEST, "amb_vague", "hi"): [
        "accha laga, part 2 banao bhai",
        "bahut sahi, aise aur videos banao",
    ],
    # --- complaint: dislikes something about the video ----------------------------------------
    (COMPLAINT, "plain", "en"): [
        "The intro is way too long, just get to the point",
        "You made a mistake in the middle, that code will not run",
        "Title says one thing, video does another. Clickbait",
        "Too many ads in this one",
        "Font is too small, I could not read anything on my phone",
        "You skip over the hard part and rush through it",
        "The code on screen is cut off at the edge",
        "Way too fast, I had to pause every five seconds",
        "This could have been five minutes, so much filler",
        "Disappointed. The example does not work on my machine",
        "Oh sure, ten whole minutes of talking before any code, great",
        "The sponsor segment was longer than the lesson",
        "Sound quality was bad this time",
        "The background music is a bit loud",
    ],
    (COMPLAINT, "plain", "hi"): [
        "intro bahut lamba hai bhai",
        "code mein galat answer dikhaya hai",
        "title kuch aur video kuch aur, clickbait hai",
        "bahut fast hai, kuch samajh nahi aaya",
        "font bahut chhota hai, nahi dikh raha",
    ],
    (COMPLAINT, "audio", "en"): [
        "The echo in this video is unbearable",
        "Music is louder than your voice, I can't make out anything",
        "Audio is out of sync with the screen",
        "Why is there so much echo? Sounds like a bathroom",
        "Can barely hear you over the background music",
        "The voice and your lips don't match, sound is out of sync",
        "The audio cuts in and out the whole time",
        "Echo and loud music at the same time, my ears hurt",
        "Sound keeps drifting out of sync after the first minute",
        "Terrible audio quality on this one",
        "I had to turn on captions because the music covers your voice",
        "Music drowns out the explanation",
    ],
    (COMPLAINT, "audio", "hi"): [
        "bhai audio mein bahut echo hai",
        "music ki awaaz bahut zyada hai, kuch sunai nahi deta",
        "audio sync nahi hai yaar",
        "awaaz aur video match nahi kar rahe",
    ],
    (COMPLAINT, "amb", "en"): [
        "Audio echoes, time to look at the mic setup",
        "Intro is too long, cut it down next time",
        "Code is cut off on the right, zoom in more",
        "Font is too small, make it bigger",
        "Way too fast. Slow down and this would be perfect",
        "The ads are annoying, maybe put them at the end",
    ],
    (COMPLAINT, "amb", "hi"): [
        "audio mein echo hai, mic thik karo",
        "bahut fast hai, thoda slow karo",
        "font chhota hai, bada karo bhai",
    ],
    # --- suggestion: friendly advice on format, length, editing or style ----------------------
    (SUGGESTION, "plain", "en"): [
        "Chapter markers would make this easier to revisit",
        "Maybe zoom in a little while typing code",
        "A short recap at the end would be nice",
        "Consider putting the code in the description",
        "It would help to show the finished result first",
        "A darker editor theme is easier on the eyes",
        "Adding subtitles would help non-native speakers",
        "Try adding timestamps to the description",
        "Slow motion for the tricky part would help beginners",
        "A quick setup intro before the lesson might help newcomers",
        "You could pin a summary comment for people in a hurry",
        "A split screen for the terminal might work well",
    ],
    (SUGGESTION, "plain", "hi"): [
        "thoda zoom karke dikhao to aur accha hoga",
        "chapters add kar do, sabse helpful rahega",
        "code description mein daal do bhai",
        "subtitles bhi lagao, sabko samajh aayega",
    ],
    (SUGGESTION, "amb", "en"): [
        "Great video, but chapter markers would make it even better",
        "Love it. Maybe add subtitles next time",
        "Really good, a recap at the end would be perfect",
        "Nice one, try showing the finished result first",
        "Enjoyed it a lot. Timestamps in the description would help",
    ],
    (SUGGESTION, "amb", "hi"): [
        "video accha hai, lekin chapters add karo",
        "bahut sahi, bas thoda zoom aur karo",
        "mast hai bhai, subtitles bhi daalo",
    ],
    # --- spam: promotion, bots, unrelated chatter. A link, when there is one, is added later ---
    (SPAM, "plain", "en"): [
        "Check my channel for free courses, link in bio",
        "Subscribe to me and I will subscribe back",
        "I make coding videos too, come and watch mine",
        "Earn easy money from home, message me to learn how",
        "Want free followers? Send me a message",
        "Who else is having snacks while watching this",
        "Hello from the other side of the screen, drop a like if you are bored",
        "Win a free phone, comment done below",
        "Looking for study partners, see my profile",
        "Follow for follow, I always follow back",
    ],
    (SPAM, "plain", "hi"): [
        "mere channel pe free course hai, jaldi dekho",
        "sub4sub karo bhai",
        "ghar baithe paise kamao, mujhe message karo",
        "free followers chahiye? mujhe DM karo",
    ],
    (SPAM, "one_word", "en"): ["sub4sub", "subscribe", "follow4follow", "giveaway", "promo"],
    (SPAM, "amb", "en"): [
        "Nice video! My course goes deeper, come take a look",
        "Great content, I also teach coding, visit my channel",
        "Thanks for this! Subscribe to mine too",
        "Love it, my channel has free courses as well",
    ],
    (SPAM, "amb", "hi"): [
        "bahut accha video, mere channel pe bhi aao",
        "bhai mera channel bhi dekho, free course hai",
    ],
    # --- other: cannot be placed in any group above -------------------------------------------
    (OTHER, "plain", "en"): [
        "Interesting",
        "Not sure what to think about this one",
        "Came here from a friend's recommendation",
        "Rewatching this for the third time",
        "Seen something like this before",
        "Watching this with my cat on my lap",
        "My exam is tomorrow",
        "I will watch this later",
        "Whoever reads this, have a good day",
        "Still on chapter one of my course, will come back to this",
        "No comment",
        "Came for the thumbnail",
    ],
    (OTHER, "plain", "hi"): [
        "pata nahi, dekhna padega",
        "ye video kal dekhunga, abhi busy hu",
        "bhai exam hai kal",
        "dekhte hain kya hota hai",
    ],
    (OTHER, "one_word", "en"): [
        "lol", "umm", "okay", "interesting", "same", "early", "yep", "bruh", "idk", "huh",
    ],
    (OTHER, "one_word", "hi"): ["kya", "matlab", "bhai", "yaar", "hai", "nahi"],
    (OTHER, "decoy", "en"): [
        "{kw} is so hard lol",
        "my brain after {kw} tutorials",
        "everyone keeps talking about {kw} these days",
        "{kw} gang, where are you",
    ],
}

CLOSERS: dict[str, list[str]] = {
    "en": ["", "", "", "", " thanks!", " thank you", " cheers"],
    "hi": ["", "", " bhai", " yaar", " shukriya"],
}
CLOSER_GROUPS: tuple[str, ...] = (PRAISE, REQUEST, SUGGESTION)
CLOSER_KINDS: tuple[str, ...] = ("plain", "topic", "vague")

LINK_WORDS_A: list[str] = ["free", "easy", "mega", "quick", "prime", "lucky", "super", "daily"]
LINK_WORDS_B: list[str] = ["courses", "coins", "deals", "followers", "tips", "gifts", "jobs", "hub"]

# Typo helpers
_TYPO_WORDS: dict[str, str] = {
    "you": "u", "your": "ur", "please": "pls", "thanks": "thx", "because": "cuz", "really": "realy",
    "great": "grate", "would": "wud", "video": "vidoe", "explain": "explian",
}
_WORD_TOKEN = re.compile(r"([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)")
_ALL_KEYWORD_WORDS: frozenset[str] = frozenset(
    w for kws in TOPIC_KEYWORDS.values() for kw in kws for w in re.findall(r"[a-z]+", kw)
)
_SLOT = re.compile(r"\{(\w+)\}")
_KNOWN_SLOTS: frozenset[str] = frozenset({"subject", "kw"})


def _topic_pattern(keywords: list[str]) -> re.Pattern[str]:
    """Whole-word keyword matcher, the same rule counts.py uses."""
    words = "|".join(re.escape(k.lower()) for k in keywords)
    return re.compile(rf"(?<!\w)(?:{words})(?!\w)")


_TOPIC_PATTERNS: dict[str, re.Pattern[str]] = {
    topic: _topic_pattern(kws) for topic, kws in TOPIC_KEYWORDS.items()
}


def topics_in(text: str) -> list[str]:
    """Topics whose keywords appear in the text (whole words, case ignored)."""
    lowered = text.lower()
    return [t for t, pat in _TOPIC_PATTERNS.items() if pat.search(lowered)]


def _has_hinglish_word(text: str) -> bool:
    return bool(set(re.findall(r"[a-z]+", text.lower())) & HINGLISH_WORDS)


def validate_templates() -> None:
    """Check every bank against the plan's rules. Raises SynthError naming the bank."""
    needed: set[tuple[str, str, str]] = set()
    for lang in ("en", "hi"):
        for group in GROUPS:
            if group == REQUEST:
                needed |= {(REQUEST, k, lang) for k in ("topic", "vague", "amb_topic", "amb_vague")}
            elif group == COMPLAINT:
                needed |= {(COMPLAINT, k, lang) for k in ("plain", "audio", "amb")}
            else:
                needed.add((group, "plain", lang))
            if AMBIGUOUS_COUNTS[group] and group != REQUEST and group != COMPLAINT:
                needed.add((group, "amb", lang))
            if ONE_WORD_COUNTS[group] and (lang == "en" or group in ONE_WORD_HINGLISH_GROUPS):
                needed.add((group, "one_word", lang))
    for group in N_DECOYS:
        needed.add((group, "decoy", "en"))
    for key in sorted(needed):
        if not BANKS.get(key):
            raise SynthError(f"Template bank {key} is missing or empty.")

    all_keywords = [k for kws in TOPIC_KEYWORDS.values() for k in kws]
    keyword_free = _topic_pattern(all_keywords)
    for key, templates in BANKS.items():
        group, kind, lang = key
        if group not in GROUPS or lang not in ("en", "hi"):
            raise SynthError(f"Template bank {key} has an unknown group or language.")
        for template in templates:
            _check_template(key, template, kind, lang, keyword_free)
    for video_id, subject in SUBJECTS.items():
        if keyword_free.search(subject.lower()) or _has_hinglish_word(subject):
            raise SynthError(f"Subject for {video_id} holds a topic keyword or a Hinglish word.")
    for video_id, _, title, _ in VIDEOS:
        if keyword_free.search(title.lower()):
            raise SynthError(f"Title of {video_id} holds a topic keyword.")


def _check_template(key: tuple[str, str, str], template: str, kind: str, lang: str,
                    keyword_free: re.Pattern[str]) -> None:
    slots = _SLOT.findall(template)
    unknown = [s for s in slots if s not in _KNOWN_SLOTS]
    if unknown:
        raise SynthError(f"Template bank {key}: unknown slot {unknown[0]!r} in {template!r}.")
    wants_kw = kind in ("topic", "amb_topic", "decoy")
    if wants_kw and slots.count("kw") != 1:
        raise SynthError(f"Template bank {key}: needs exactly one {{kw}} in {template!r}.")
    if not wants_kw and "kw" in slots:
        raise SynthError(f"Template bank {key}: {{kw}} is only for topic and decoy banks.")
    bare = _SLOT.sub(" ", template).lower()
    if keyword_free.search(bare):
        raise SynthError(f"Template bank {key}: names a topic outside {{kw}}: {template!r}.")
    if "@" in template or "http" in bare or "www." in bare:
        raise SynthError(f"Template bank {key}: no @handles or links in templates: {template!r}.")
    if kind == "one_word" and len(template.split()) != 1:
        raise SynthError(f"Template bank {key}: one-word entries must be one word: {template!r}.")
    if lang == "hi" and not _has_hinglish_word(template):
        raise SynthError(f"Template bank {key}: no Hinglish word in {template!r}.")
    if lang == "en" and _has_hinglish_word(template):
        raise SynthError(f"Template bank {key}: Hinglish word in English template {template!r}.")
    if kind in ("topic", "amb_topic", "vague", "amb_vague") and is_spam(template):
        raise SynthError(f"Template bank {key}: looks like spam to the collector: {template!r}.")


# =================================================================================================
# Building the comments
# =================================================================================================
@dataclass
class _Row:
    """One kept comment while it is being built."""
    seq: int
    video_id: str
    ts: datetime
    likes: int
    group: str = ""
    topic: str = ""
    spike: bool = False
    hinglish: bool = False
    ambiguous: bool = False
    one_word: bool = False
    link: bool = False
    decoy: bool = False
    emoji: bool = False
    caps: bool = False
    text: str = ""


@dataclass(frozen=True)
class SynthData:
    """The two generated tables. `sample` is what everyone sees, `intended` is for testing only."""
    sample: pd.DataFrame
    intended: pd.DataFrame


def generate(seed: int = SEED) -> SynthData:
    """Build the whole synthetic data set. The same seed always gives the same tables."""
    validate_templates()
    rng = random.Random(seed)
    rows = _make_rows(rng)
    _assign_rust(rows, rng)
    _assign_complaints(rows, rng)
    _assign_pool(rows, rng)
    _assign_topics(rows, rng)
    _assign_flags(rows, rng)
    _render_all(rows, rng)
    return _build_tables(rows, rng)


def _apportion(total: int, weights: list[float]) -> list[int]:
    """Split a whole number by weights so the parts add up exactly (largest remainder)."""
    weight_sum = sum(weights)
    if total == 0:
        return [0] * len(weights)
    if total < 0 or weight_sum <= 0:
        raise SynthError("Cannot split a negative total or use all-zero weights.")
    exact = [total * w / weight_sum for w in weights]
    parts = [int(x) for x in exact]
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - parts[i]), i))
    for i in order[: total - sum(parts)]:
        parts[i] += 1
    return parts


def _like_count(rng: random.Random) -> int:
    """Most comments get 0-5 likes, a few get dozens, very few get hundreds."""
    roll = rng.random()
    if roll < 0.90:
        return rng.choice([0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5])
    if roll < 0.99:
        return rng.randint(6, 60)
    return rng.randint(100, 900)


def _delay_seconds(rng: random.Random, longest: int) -> int:
    """Seconds after the video went up: mostly the first week, a few later."""
    if rng.random() < 0.85:
        while True:
            delay = rng.expovariate(1.0 / (1.5 * 86400))
            if delay < 7 * 86400:
                return 60 + int(delay)
    return int(rng.uniform(7 * 86400, min(21 * 86400, longest)))


def _make_rows(rng: random.Random) -> list[_Row]:
    """3,000 rows with a video, a unique timestamp inside the video and a like count."""
    rows: list[_Row] = []
    for video_id, published, _, count in VIDEOS:
        longest = int((LAST_COMMENT_TIME - published).total_seconds())
        used: set[datetime] = set()
        for _ in range(count):
            while True:
                ts = published + timedelta(seconds=_delay_seconds(rng, longest))
                if ts not in used and ts <= LAST_COMMENT_TIME:
                    break
            used.add(ts)
            rows.append(_Row(seq=len(rows), video_id=video_id, ts=ts, likes=_like_count(rng)))
    return rows


def _assign_rust(rows: list[_Row], rng: random.Random) -> None:
    """Plant the rising topic first, so the monthly counts are exact by comment date."""
    for month, quota in RUST_BY_MONTH.items():
        candidates = [r for r in rows if r.ts.month == month and not r.group]
        for row in rng.sample(candidates, quota):
            row.group, row.topic = REQUEST, RUST_TOPIC


def _assign_complaints(rows: list[_Row], rng: random.Random) -> None:
    """The spike video gets 91 complaints. The rest are shared out by video size."""
    other_total = GROUP_COUNTS[COMPLAINT] - SPIKE_COMPLAINTS
    others = [(vid, n) for vid, _, _, n in VIDEOS if vid != SPIKE_VIDEO]
    quotas = dict(zip([v for v, _ in others], _apportion(other_total, [n for _, n in others])))
    quotas[SPIKE_VIDEO] = SPIKE_COMPLAINTS
    for video_id, _, _, _ in VIDEOS:
        free = [r for r in rows if r.video_id == video_id and not r.group]
        for row in rng.sample(free, quotas[video_id]):
            row.group = COMPLAINT
            row.spike = video_id == SPIKE_VIDEO


def _assign_pool(rows: list[_Row], rng: random.Random) -> None:
    """Deal one shuffled pool with exact group totals to every row that is still free."""
    pool: list[str] = []
    for group in GROUPS:
        left = GROUP_COUNTS[group]
        if group == COMPLAINT:
            left = 0
        elif group == REQUEST:
            left -= sum(RUST_BY_MONTH.values())
        pool += [group] * left
    free = [r for r in rows if not r.group]
    if len(pool) != len(free):
        raise SynthError(f"Group totals ({len(pool)}) do not match free comments ({len(free)}).")
    rng.shuffle(pool)
    for row, group in zip(free, pool):
        row.group = group


def _assign_topics(rows: list[_Row], rng: random.Random) -> None:
    """Spread the other topics and the vague requests over the remaining requests."""
    topics: list[str] = []
    for topic, count in TOPIC_REQUESTS.items():
        if topic != RUST_TOPIC:
            topics += [topic] * count
    topics += [""] * VAGUE_REQUESTS
    open_requests = [r for r in rows if r.group == REQUEST and not r.topic]
    if len(topics) != len(open_requests):
        raise SynthError("Topic totals do not match the number of content requests.")
    rng.shuffle(topics)
    for row, topic in zip(open_requests, topics):
        row.topic = topic


def _assign_flags(rows: list[_Row], rng: random.Random) -> None:
    """Hinglish, ambiguous, one-word, link, decoy, emoji and ALL CAPS, each with an exact count."""
    for group in GROUPS:
        members = [r for r in rows if r.group == group]
        for row in rng.sample(members, AMBIGUOUS_COUNTS[group]):
            row.ambiguous = True
        for row in rng.sample(members, HINGLISH_COUNTS[group]):
            row.hinglish = True
        one_word_ok = [
            r for r in members
            if not r.ambiguous and (group in ONE_WORD_HINGLISH_GROUPS or not r.hinglish)
        ]
        for row in rng.sample(one_word_ok, ONE_WORD_COUNTS[group]):
            row.one_word = True
    spam_free = [r for r in rows if r.group == SPAM and not r.one_word]
    for row in rng.sample(spam_free, N_SPAM_WITH_LINK):
        row.link = True
    for group, count in N_DECOYS.items():
        plain = [r for r in rows if r.group == group
                 and not (r.ambiguous or r.hinglish or r.one_word)]
        for row in rng.sample(plain, count):
            row.decoy = True
    for row in rng.sample(rows, N_EMOJI):
        row.emoji = True
    for row in rng.sample([r for r in rows if not r.link], N_CAPS):
        row.caps = True


def _pick_keyword(topic: str, rng: random.Random) -> str:
    keywords = TOPIC_KEYWORDS[topic]
    return keywords[0] if rng.random() < 0.6 else rng.choice(keywords)


def _bank_key(row: _Row) -> tuple[str, str, str]:
    lang = "hi" if row.hinglish else "en"
    if row.decoy:
        return (row.group, "decoy", "en")
    if row.one_word:
        return (row.group, "one_word", lang)
    if row.group == REQUEST:
        kind = "topic" if row.topic else "vague"
        return (REQUEST, ("amb_" + kind) if row.ambiguous else kind, lang)
    if row.group == COMPLAINT and row.spike and not row.ambiguous:
        return (COMPLAINT, "audio", lang)
    return (row.group, "amb" if row.ambiguous else "plain", lang)


def _make_link(rng: random.Random) -> str:
    """A link on a reserved fictional host. It never points anywhere real."""
    host = f"{rng.choice(LINK_WORDS_A)}-{rng.choice(LINK_WORDS_B)}"
    code = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(6))
    if rng.random() < 0.7:
        return f"https://{host}.example/{code}"
    return f"www.{host}.invalid"


def _core_text(row: _Row, rng: random.Random) -> str:
    key = _bank_key(row)
    template = rng.choice(BANKS[key])
    keyword = ""
    if row.decoy:
        keyword = _pick_keyword(rng.choice(list(TOPIC_KEYWORDS)), rng)
    elif row.topic:
        keyword = _pick_keyword(row.topic, rng)
    text = template.format(subject=SUBJECTS[row.video_id], kw=keyword)
    if key[1] in CLOSER_KINDS and row.group in CLOSER_GROUPS:
        text += rng.choice(CLOSERS[key[2]])
    if row.link:
        text += " " + _make_link(rng)
    return text


def _add_typo(text: str, rng: random.Random) -> str | None:
    """One typo in one word. Topic keywords, Hinglish words and links are never touched."""
    tokens = text.split(" ")
    order = list(range(len(tokens)))
    rng.shuffle(order)
    for i in order:
        match = _WORD_TOKEN.fullmatch(tokens[i])
        if not match:
            continue
        pre, word, post = match.groups()
        low = word.lower()
        if low in HINGLISH_WORDS or low in _ALL_KEYWORD_WORDS:
            continue
        if low in _TYPO_WORDS:
            new = _TYPO_WORDS[low]
            new = new.capitalize() if word[0].isupper() else new
        elif len(word) >= 5:
            pos = rng.randint(1, len(word) - 3)
            action = rng.choice(["swap", "drop", "double"])
            if action == "swap":
                new = word[:pos] + word[pos + 1] + word[pos] + word[pos + 2:]
            elif action == "drop":
                new = word[:pos] + word[pos + 1:]
            else:
                new = word[:pos] + word[pos] + word[pos:]
        else:
            continue
        if new == word:
            continue
        tokens[i] = pre + new + post
        return " ".join(tokens)
    return None


def _add_emoji(text: str, rng: random.Random, has_link: bool) -> str:
    """Put an emoji before or after the text. Never glued to a link, which would break it."""
    emoji = rng.choice(EMOJI) * (2 if rng.random() < 0.25 else 1)
    roll = rng.random()
    if roll < 0.8 or (has_link and roll >= 0.9):
        return f"{text} {emoji}"
    if roll < 0.9:
        return f"{emoji} {text}"
    return f"{text}{emoji}"


def _render_all(rows: list[_Row], rng: random.Random) -> None:
    """Write the text of every row: template, then typos, emoji and ALL CAPS."""
    for row in rows:
        row.text = " ".join(_core_text(row, rng).split())

    typo_ok = [r for r in rows if not (r.one_word or r.link)]
    rng.shuffle(typo_ok)
    done = 0
    for row in typo_ok:
        if done == N_TYPOS:
            break
        changed = _add_typo(row.text, rng)
        if changed is None or is_mixed_language(changed) != row.hinglish:
            continue
        if topics_in(changed) != topics_in(row.text):
            continue
        row.text = changed
        done += 1
    if done != N_TYPOS:
        raise SynthError(f"Could only place {done} of {N_TYPOS} typos.")

    for row in rows:
        if row.emoji:
            row.text = _add_emoji(row.text, rng, row.link)
        if row.caps:
            row.text = row.text.upper()
        row.text = " ".join(row.text.split())
        _check_row(row)


def _check_row(row: _Row) -> None:
    """The final text must agree with what was planned, as the collector will see it."""
    if is_mixed_language(row.text) != row.hinglish:
        raise SynthError(f"Hinglish flag does not match the text of comment {row.seq}.")
    if is_spam(row.text) != (row.group == SPAM and row.link):
        raise SynthError(f"Spam flag does not match the text of comment {row.seq}.")
    found = topics_in(row.text)
    if row.group == REQUEST:
        if found != ([row.topic] if row.topic else []):
            raise SynthError(f"Request {row.seq} names the wrong topic or more than one.")
    elif found and not row.decoy:
        raise SynthError(f"Comment {row.seq} names a topic but is not a request or decoy.")
    if not any(ch.isalnum() for ch in row.text) or "@" in row.text or len(row.text) > 5000:
        raise SynthError(f"Comment {row.seq} would be dropped or is not clean.")


def _build_tables(rows: list[_Row], rng: random.Random) -> SynthData:
    """Add the 50 junk rows, sort by time, give IDs and split into the two tables."""
    title_of = {vid: title for vid, _, title, _ in VIDEOS}
    records: list[dict[str, object]] = []
    for row in rows:
        records.append({
            "sort": (row.ts, row.video_id, row.seq, 0), "video_id": row.video_id, "ts": row.ts,
            "text": row.text, "likes": row.likes, "group": row.group, "topic": row.topic,
            "hinglish": row.hinglish, "ambiguous": row.ambiguous, "spike": row.spike,
            "dropped": False,
        })
    for row in rng.sample(rows, N_JUNK_DUPLICATES):
        records.append({
            "sort": (row.ts, row.video_id, row.seq, 1), "video_id": row.video_id, "ts": row.ts,
            "text": row.text, "likes": row.likes, "group": "", "topic": "", "hinglish": False,
            "ambiguous": False, "spike": False, "dropped": True,
        })
    for i in range(N_JUNK_EMOJI_ONLY):
        video_id, published, _, _ = rng.choice(VIDEOS)
        longest = int((LAST_COMMENT_TIME - published).total_seconds())
        ts = published + timedelta(seconds=_delay_seconds(rng, longest))
        records.append({
            "sort": (ts, video_id, len(rows) + i, 2), "video_id": video_id, "ts": ts,
            "text": rng.choice(JUNK_EMOJI_ONLY), "likes": _like_count(rng), "group": "",
            "topic": "", "hinglish": False, "ambiguous": False, "spike": False, "dropped": True,
        })
    records.sort(key=lambda rec: rec["sort"])  # type: ignore[arg-type, return-value]

    sample_rows, intended_rows = [], []
    for number, rec in enumerate(records, start=1):
        comment_id = f"s{number:04d}"
        ts: datetime = rec["ts"]  # type: ignore[assignment]
        sample_rows.append({
            "comment_id": comment_id, "video_id": rec["video_id"],
            "video_title": title_of[str(rec["video_id"])],
            "published_at": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "text": rec["text"],
            "like_count": rec["likes"],
        })
        intended_rows.append({
            "comment_id": comment_id, "intended_group": rec["group"], "topic": rec["topic"],
            "is_mixed_language": rec["hinglish"], "is_ambiguous": rec["ambiguous"],
            "is_spike": rec["spike"], "expect_dropped": rec["dropped"],
        })
    return SynthData(
        sample=pd.DataFrame(sample_rows, columns=SAMPLE_COLUMNS),
        intended=pd.DataFrame(intended_rows, columns=INTENDED_COLUMNS),
    )


# =================================================================================================
# Labelling set, writing and the command line
# =================================================================================================
def _as_bool(values: pd.Series) -> pd.Series:
    """True/False from real booleans or from 'True'/'False' text read back from a CSV."""
    return values.map(
        lambda v: v if isinstance(v, bool) else str(v).strip().lower() in ("true", "1")
    ).astype(bool)


def pick_labelling_set(sample: pd.DataFrame, intended: pd.DataFrame, seed: int = SEED,
                       size: int = LABELLING_SIZE) -> pd.DataFrame:
    """Pick the comments for blind hand-labelling: comment_id and text only, shuffled.

    Stratified by intended group (proportional), with the Hinglish and ambiguous shares of
    every group following the full file. The intended group never leaves this function.
    """
    info = sample[["comment_id", "text"]].merge(
        intended[["comment_id", "intended_group", "is_mixed_language", "is_ambiguous",
                  "expect_dropped"]],
        on="comment_id", validate="one_to_one",
    )
    info = info[~_as_bool(info["expect_dropped"])].sort_values("comment_id")
    if size < 1 or size > len(info):
        raise SynthError(f"Cannot pick {size} comments from {len(info)}.")
    info["hinglish"] = _as_bool(info["is_mixed_language"])
    info["ambiguous"] = _as_bool(info["is_ambiguous"])

    rng = random.Random(seed)
    sizes = [int((info["intended_group"] == g).sum()) for g in GROUPS]
    quota = _apportion(size, [float(n) for n in sizes])
    hing = [int(((info["intended_group"] == g) & info["hinglish"]).sum()) for g in GROUPS]
    amb = [int(((info["intended_group"] == g) & info["ambiguous"]).sum()) for g in GROUPS]
    total = len(info)
    hing_quota = _apportion(
        round(size * sum(hing) / total),
        [q * h / n if n else 0.0 for q, h, n in zip(quota, hing, sizes)],
    )
    amb_quota = _apportion(
        round(size * sum(amb) / total),
        [q * a / n if n else 0.0 for q, a, n in zip(quota, amb, sizes)],
    )

    chosen: list[str] = []
    for i, group in enumerate(GROUPS):
        members = info[info["intended_group"] == group]
        h_q, a_q = min(hing_quota[i], quota[i]), min(amb_quota[i], quota[i])
        both = round(h_q * a_q / quota[i]) if quota[i] else 0
        strata = [
            (members[members["hinglish"] & members["ambiguous"]], both),
            (members[members["hinglish"] & ~members["ambiguous"]], h_q - both),
            (members[~members["hinglish"] & members["ambiguous"]], a_q - both),
            (members[~members["hinglish"] & ~members["ambiguous"]], quota[i] - h_q - a_q + both),
        ]
        picked: list[str] = []
        for pool, count in strata:
            ids = list(pool["comment_id"])
            picked += rng.sample(ids, min(max(count, 0), len(ids)))
        taken = set(picked)
        spare = [c for c in members["comment_id"] if c not in taken]
        picked += rng.sample(spare, quota[i] - len(picked))
        chosen += picked
    rng.shuffle(chosen)
    shown = info.set_index("comment_id").loc[chosen, ["text"]].reset_index()
    return shown[["comment_id", "text"]]


def write_files(data: SynthData, out_dir: str | Path, overwrite: bool = False) -> tuple[Path, Path]:
    """Write sample_synth.csv and synth/intended.csv. Refuses to replace files unless asked."""
    out = Path(out_dir)
    sample_path = out / SAMPLE_NAME
    intended_path = out / INTENDED_DIR / INTENDED_NAME
    existing = [p.name for p in (sample_path, intended_path) if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{', '.join(existing)} already exists in {out}. Use --overwrite to replace it."
        )
    intended_path.parent.mkdir(parents=True, exist_ok=True)
    data.sample.to_csv(sample_path, index=False, encoding="utf-8", lineterminator="\n")
    data.intended.to_csv(intended_path, index=False, encoding="utf-8", lineterminator="\n")
    return sample_path, intended_path


def write_labelling_sheet(data: SynthData, path: str | Path,
                          overwrite: bool = False) -> tuple[Path, str]:
    """Write the blind labelling sheet: comment_id, text and an empty label column, nothing else.

    Returns the path and the SHA-256 of the file, so two labellers can check their copies match.
    Refuses the frozen labels file, any file in the synth/ folder (where intended.csv lives),
    an existing sheet unless overwrite is set, and any existing sheet that already has a label.
    """
    out = Path(path)
    if out.name.lower() in RESERVED_LABEL_FILES:
        raise SynthError(f"{out.name} is the frozen labels file. Code never writes it.")
    if INTENDED_DIR in out.resolve().parent.parts:
        raise SynthError(f"The sheet must not go in a {INTENDED_DIR}/ folder, next to intended.csv.")
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} already exists. Use --overwrite to replace it.")
        try:
            old = pd.read_csv(out, dtype=str, keep_default_na=False, encoding="utf-8")
        except (OSError, ValueError) as err:
            raise SynthError(f"Cannot check {out} for labels before replacing it: {err}") from err
        if "label" in old.columns and old["label"].str.strip().ne("").any():
            raise SynthError(f"{out} already has labels in it. Refusing to replace it, even with "
                             "--overwrite. Move it away yourself if you really mean to.")
    sheet = pick_labelling_set(data.sample, data.intended).assign(label="")
    sheet = sheet[SHEET_COLUMNS]
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    return out, hashlib.sha256(out.read_bytes()).hexdigest()


def summary_counts(data: SynthData) -> dict[str, pd.Series]:
    """Counts only (never text): kept comments per group, video, month, and the Hinglish share."""
    kept = data.intended[~data.intended["expect_dropped"]]
    joined = data.sample.merge(kept, on="comment_id")
    months = pd.to_datetime(joined["published_at"]).dt.strftime("%Y-%m")
    return {
        "per_group": kept["intended_group"].value_counts().reindex(GROUPS, fill_value=0),
        "per_video": joined["video_id"].value_counts().sort_index(),
        "per_month": months.value_counts().sort_index(),
        "hinglish": pd.Series({
            "comments": int(kept["is_mixed_language"].sum()),
            "share_pct": round(100 * float(kept["is_mixed_language"].mean()), 1),
        }),
    }


def main(argv: list[str]) -> int:
    """Generate the files and print counts only."""
    parser = argparse.ArgumentParser(prog="python -m backend.synth", description=SYNTHETIC_BANNER)
    parser.add_argument("--out-dir", default=str(DATA_DIR), help="folder to write into (default: data/)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    parser.add_argument("--labelling-sheet", action="store_true",
                        help="write only the blind labelling sheet (comment_id, text, empty label)")
    parser.add_argument("--sheet-path", default=None,
                        help=f"where the sheet goes (default: labels/{SHEET_NAME})")
    args = parser.parse_args(argv)
    if args.sheet_path is not None and not args.labelling_sheet:
        parser.error("--sheet-path only works together with --labelling-sheet")

    print(SYNTHETIC_BANNER)
    if args.labelling_sheet:
        return _main_sheet(Path(args.sheet_path or LABELS_DIR / SHEET_NAME), args.overwrite)
    try:
        data = generate()
        sample_path, intended_path = write_files(data, args.out_dir, overwrite=args.overwrite)
    except (SynthError, FileExistsError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    counts = summary_counts(data)
    print(f"Seed {SEED}. Wrote {sample_path.name} ({len(data.sample)} rows) and "
          f"{INTENDED_DIR}/{intended_path.name}.")
    print(f"Kept after cleaning: {int(counts['per_group'].sum())} comments")
    for name in ("per_group", "per_video", "per_month", "hinglish"):
        print(f"\n{name}:\n{counts[name].to_string()}")
    print("\nSYNTHETIC DATA: scores on it are not real-world scores.")
    return 0


def _main_sheet(path: Path, overwrite: bool) -> int:
    """Labelling-sheet mode. Prints the path, counts and a hash, never comment text."""
    try:
        sheet_path, digest = write_labelling_sheet(generate(), path, overwrite=overwrite)
    except (SynthError, FileExistsError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    print(f"Seed {SEED}. Wrote {sheet_path} ({LABELLING_SIZE} rows; columns: "
          f"{', '.join(SHEET_COLUMNS)}; label is empty).")
    print(f"SHA-256: {digest}")
    print("Give each labeller a byte-identical copy and compare this hash before they start.")
    print("\nSYNTHETIC DATA: scores on it are not real-world scores.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
