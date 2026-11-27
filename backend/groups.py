"""The 7 comment groups and their short definitions. Data only, no logic.

Do not add, rename, remove or reorder groups without team approval.
The order is fixed because the ML models use it as their label order.

The long definitions, examples and tie-break rules live in labels/guide.md
(BBA partner). Keep the short definitions below in sync with it by hand.
"""

GROUPS: list[str] = [
    "praise",
    "question",
    "content request",
    "complaint",
    "suggestion",
    "spam",
    "other",
]

DEFINITIONS: dict[str, str] = {
    "praise": "Compliments the video or creator, with no request or question.",
    "question": "Asks something about the video's content or the creator.",
    "content request": "Asks for a future video or topic.",
    "complaint": "Dislikes something: audio, pacing, errors, clickbait, etc.",
    "suggestion": "Advice on how to improve the videos, not a request for a new topic.",
    "spam": "Promotion, links, bots, unrelated chatter.",
    "other": "Cannot be placed in any group above.",
}
