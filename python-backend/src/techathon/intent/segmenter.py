"""Clause segmentation — split a prompt into sub-units, each likely one intent.

Pure-Python, no model dependency. Goal is "good enough" splitting for the embedding
classifier downstream. Over-segmenting is mostly benign (same domain for both halves);
under-segmenting is what hurts (multi-intent prompts get classified as one).
"""

from __future__ import annotations

import re

# --- Strong clause boundaries (try in order) ---
# Each pattern is `re.split`-compatible — it matches the separator only.
_STRONG_SPLITTERS = [
    re.compile(r"\s*;\s+"),                                              # semicolon
    re.compile(r"\s*,\s+(?:and|then|also|plus)\s+", re.IGNORECASE),       # comma + coord. conj.
    re.compile(r"\s+(?:and then|and also)\s+", re.IGNORECASE),            # multi-word conjunctions
    re.compile(r"(?<=[.!?])\s+(?=[A-Z])"),                                # sentence boundary
]

# --- Weak clause boundary: bare "and" / "then" before an imperative verb ---
# Only split here when the second half clearly starts a new action.
_IMPERATIVE_VERBS = (
    r"write|create|draft|compose|fetch|find|get|grab|show|list|display|"
    r"compute|calculate|solve|generate|build|make|send|search|"
    r"look up|summarize|summarise|debug|fix|explain|translate|"
    r"plot|graph|analyze|analyse|query|email|reply|tell|describe|extract|"
    r"pull|run|process|execute|load|save|upload|download|parse|filter|"
    r"sort|group|transform|convert|validate|deploy|scrape|crawl|ingest|"
    r"rank|score|label|tag|identify|suggest|recommend|evaluate|review|"
    r"compare|visualize|visualise|render|format|count|aggregate|join|merge|"
    r"give|open|play|share|start|stop|launch|fetch|return|check|read|write|"
    r"ask|answer|brainstorm|outline|propose|draft|edit|rewrite|paraphrase"
)
_BARE_CONJ_BEFORE_VERB = re.compile(
    rf"\s+(?:and|then)\s+(?=(?:{_IMPERATIVE_VERBS})\b)",
    re.IGNORECASE,
)

# Additional weak boundary: comma before another imperative verb.
# This catches list-like prompts such as
# "find top albums, search web reviews, and summarize them".
_COMMA_BEFORE_VERB = re.compile(
    rf"\s*,\s+(?=(?:{_IMPERATIVE_VERBS})\b)",
    re.IGNORECASE,
)

# Used by the merge step to decide whether a short fragment is "real" enough to keep.
# A 2-word clause like "analyse it" is shorter than min_words but is clearly an action.
_STARTS_WITH_IMPERATIVE = re.compile(
    rf"^(?:{_IMPERATIVE_VERBS})\b",
    re.IGNORECASE,
)


def merge_short_fragments(clauses: list[str], min_words: int) -> list[str]:
    """Merge a too-short clause into the prior clause to avoid noise.

    Exception: if the short clause starts with a recognized imperative verb,
    it's a real intent (e.g., "analyse it" is short but is clearly an action)
    and is kept as its own clause. Shared by both regex and spaCy segmenters.
    """
    result: list[str] = []
    for clause in clauses:
        starts_with_action = bool(_STARTS_WITH_IMPERATIVE.match(clause))
        if result and len(clause.split()) < min_words and not starts_with_action:
            result[-1] = f"{result[-1]} {clause}"
        else:
            result.append(clause)
    return result


def split_clauses(text: str, min_words: int = 3) -> list[str]:
    """Split a prompt into clauses, each likely to be a single intent.

    Strategy:
      1. Apply strong-boundary splitters in sequence (semicolon, sentence end, ", and ...").
      2. Apply a weaker "bare 'and' before an imperative verb" split.
      3. Merge any too-short trailing fragment back into its predecessor — UNLESS the
         fragment itself starts with an imperative verb (then it IS an intent).
      4. Always return at least the original text if nothing split cleanly.
    """
    text = text.strip()
    if not text:
        return []

    pieces = [text]
    for pattern in _STRONG_SPLITTERS:
        pieces = [p.strip() for piece in pieces for p in pattern.split(piece) if p.strip()]

    refined: list[str] = []
    for piece in pieces:
        for sub in _COMMA_BEFORE_VERB.split(piece):
            sub = sub.strip()
            if not sub:
                continue
            for sub2 in _BARE_CONJ_BEFORE_VERB.split(sub):
                sub2 = sub2.strip()
                if sub2:
                    refined.append(sub2)

    return merge_short_fragments(refined, min_words) or [text]
