"""Main intent classifier — finds 1+ intents in a prompt and scores them.

Public entry points:
    IntentClassifier().classify(prompt)               -> ClassificationResult
    await IntentClassifier().classify_async(prompt)   -> ClassificationResult (LLM hybrid)
    IntentClassifier().refine(result, user_answer)    -> ClassificationResult (sync, demotes to GENERAL)
    await IntentClassifier().refine_async(result, user_answer)
                                                       -> ClassificationResult (calls LLM judge if configured)
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Union

from techathon.instrumentation import log_classification
from techathon.intent.embedder import DEFAULT_MODEL, DomainEmbedder
from techathon.intent.segmenter import split_clauses
from techathon.schemas import ClassificationResult, Domain, DomainScore, Intent

if TYPE_CHECKING:
    from techathon.intent.judge import LowConfidenceJudge
    from techathon.intent.llm_classifier import LLMIntentClassifier
    from techathon.intent.llm_segmenter import LLMSegmenter

SegmenterLike = Union[str, Callable[[str], list[str]]]

# --- Tuning defaults ---
# Scores are now softmax-calibrated probabilities (not raw cosines), so thresholds
# are interpretable as "probability the prompt belongs to the winning domain".
# Re-tune with a real eval set; these are starting points for MiniLM at T=10.
#   confidence_threshold: top-1 probability below this -> clarification or GENERAL.
#   ambiguity_margin: if (top1_prob - top2_prob) < this, the clause is ambiguous.
#   softmax_temperature: sharpness knob. Higher -> more peaked distribution.
_DEFAULT_CONFIDENCE_THRESHOLD = 0.3
_DEFAULT_AMBIGUITY_MARGIN = 0.10
_DEFAULT_SOFTMAX_TEMPERATURE = 10.0
_DEFAULT_TOP_K_ALTERNATIVES = 3
_ANTECEDENT_STRONG_CONFIDENCE = 0.60
# Synthetic confidence for LOW-ambiguity LLM classifications (planner complexity tier).
_LLM_LOW_AMBIGUITY_CONFIDENCE = 0.85

# Context-dependent clause detection (used by refine_async).
# Short clauses with back-reference pronouns ("analyse it", "summarise this")
# can score VERY confidently on the wrong domain because the embedder sees only
# the verb. The pronoun is the giveaway that real meaning lives in the rest of
# the prompt -- force a judge consult regardless of confidence in those cases.
_BACKREF_PRONOUN_RE = re.compile(
    r"\b(it|its|them|they|this|that|these|those)\b", re.IGNORECASE
)
_CONTEXT_DEPENDENT_MAX_WORDS = 6

# Verbs that typically operate on upstream outputs (summarize/analyze patterns).
_SUMMARY_VERBS_RE = re.compile(
    r"\b(summarize|summarise|analyze|analyse|explain|describe|review|compare|"
    r"contrast|evaluate|assess|interpret)\b",
    re.IGNORECASE
)

_DOCUMENT_CUE_RE = re.compile(
    r"\b(pdf|doc|docs|document|file|upload|uploaded|attachment|appendix)\b",
    re.IGNORECASE,
)


def _is_context_dependent(clause: str) -> bool:
    """True for short clauses that lean on the rest of the prompt for meaning.

    Heuristic: <= 6 words AND contains a back-reference pronoun.
    Examples that match:  "analyse it", "summarise this", "play them again".
    False positives (e.g. "open this link" -- has "link" as antecedent) just
    cost one extra judge call, which is acceptable.
    """
    if len(clause.split()) > _CONTEXT_DEPENDENT_MAX_WORDS:
        return False
    return bool(_BACKREF_PRONOUN_RE.search(clause))


def _is_summary_style(clause: str) -> bool:
    """True if clause contains summarization/analysis style verbs."""
    return bool(_SUMMARY_VERBS_RE.search(clause))


def _has_document_cue(clause: str) -> bool:
    """True when text explicitly points to a document/file artifact."""
    return bool(_DOCUMENT_CUE_RE.search(clause))


@dataclass
class _ClauseMismatch:
    clause_text: str
    llm_domain: Domain
    embedder_domain: Domain


def _is_placeholder_agent_id(agent_id: str) -> bool:
    return agent_id.startswith("<") and agent_id.endswith(">")


def _try_wire_llm_pipeline(
    segmenter_llm: "LLMSegmenter | None",
    classifier_llm: "LLMIntentClassifier | None",
) -> tuple["LLMSegmenter | None", "LLMIntentClassifier | None"]:
    """Auto-construct Leo segmenter/classifier when env IDs are set."""
    if segmenter_llm is not None and classifier_llm is not None:
        return segmenter_llm, classifier_llm

    seg_id = os.environ.get("LEO_SEGMENTER_AGENT_ID", "<SEGMENTER_AGENT_ID>")
    cls_id = os.environ.get("LEO_CLASSIFIER_AGENT_ID", "<CLASSIFIER_AGENT_ID>")
    if _is_placeholder_agent_id(seg_id) or _is_placeholder_agent_id(cls_id):
        return segmenter_llm, classifier_llm

    if segmenter_llm is None:
        from techathon.intent.llm_segmenter import LLMSegmenter

        segmenter_llm = LLMSegmenter()
    if classifier_llm is None:
        from techathon.intent.llm_classifier import LLMIntentClassifier

        classifier_llm = LLMIntentClassifier()
    return segmenter_llm, classifier_llm


class IntentClassifier:
    """Multi-intent classifier with built-in ambiguity detection.

    Pipeline:
      1. Segment the prompt into clauses (each likely one intent).
      2. Embed each clause and score against every domain's centroid.
      3. Flag clauses with low confidence or close top-2 scores; surface ONE
         clarification question if any clause needs it.
      4. After `refine()`, even still-ambiguous clauses are demoted to GENERAL
         (no second clarification round).
    """

    def __init__(
        self,
        embedder: DomainEmbedder | None = None,
        confidence_threshold: float = _DEFAULT_CONFIDENCE_THRESHOLD,
        ambiguity_margin: float = _DEFAULT_AMBIGUITY_MARGIN,
        top_k_alternatives: int = _DEFAULT_TOP_K_ALTERNATIVES,
        softmax_temperature: float = _DEFAULT_SOFTMAX_TEMPERATURE,
        model_name: str = DEFAULT_MODEL,
        examples_path: str | Path | None = None,
        log_decisions: bool = True,
        segmenter: SegmenterLike | None = None,
        judge: "LowConfidenceJudge | None" = None,
        segmenter_llm: "LLMSegmenter | None" = None,
        classifier_llm: "LLMIntentClassifier | None" = None,
    ):
        """
        Args:
            embedder: pre-built DomainEmbedder. Created from model_name+examples_path if None.
            confidence_threshold: top-1 softmax probability below this triggers clarification / GENERAL.
            ambiguity_margin: if (top1_prob - top2_prob) < this, the clause is flagged ambiguous.
            top_k_alternatives: how many non-winner domains to include in Intent.alternatives.
            softmax_temperature: higher -> more peaked confidence distribution. Default 10.0 maps
                MiniLM cosine separations (~0.3 between right and wrong) to probability gaps of ~95/5.
            log_decisions: if True, emit a JSON log line per classification (default on for
                the rubric's observability requirement). Disable in unit tests for clean output.
            segmenter: how to split a prompt into clauses. Pass:
                - None or "regex" (default): zero-dep regex segmenter
                - "spacy": SpacySegmenter (needs `python -m spacy download en_core_web_sm`)
                - any callable matching `(str) -> list[str]` for custom logic
            judge: optional LowConfidenceJudge. Only consulted by ``refine_async()`` for
                clauses still below ``confidence_threshold`` after the user's clarification.
                Sync ``refine()`` ignores this and falls back to GENERAL as before.
            segmenter_llm: optional LLMSegmenter for Leo-hosted clause splitting.
            classifier_llm: optional LLMIntentClassifier for Leo-hosted domain labelling.
                When both are configured (or env IDs are set), ``classify_async()`` runs
                the hybrid LLM + embedder pipeline.
        """
        self.embedder = embedder or DomainEmbedder(
            model_name=model_name, examples_path=examples_path
        )
        self.confidence_threshold = confidence_threshold
        self.ambiguity_margin = ambiguity_margin
        self.top_k_alternatives = top_k_alternatives
        self.softmax_temperature = softmax_temperature
        self.log_decisions = log_decisions
        self._segmenter = self._resolve_segmenter(segmenter)
        self.judge = judge
        self._segmenter_llm, self._classifier_llm = _try_wire_llm_pipeline(
            segmenter_llm, classifier_llm
        )

    def _llm_pipeline_available(self) -> bool:
        return self._segmenter_llm is not None and self._classifier_llm is not None

    @staticmethod
    def _resolve_segmenter(segmenter: SegmenterLike | None) -> Callable[[str], list[str]]:
        if segmenter is None or segmenter == "regex":
            return split_clauses
        if segmenter == "spacy":
            # Lazy import so users on the regex path never pay the spacy cost.
            from techathon.intent.spacy_segmenter import SpacySegmenter
            return SpacySegmenter().split
        if callable(segmenter):
            return segmenter
        raise ValueError(
            f"Unsupported segmenter {segmenter!r}; pass 'regex', 'spacy', or a callable."
        )

    # -------- public API --------

    def classify(self, prompt: str) -> ClassificationResult:
        if self._llm_pipeline_available():
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self.classify_async(prompt))
            raise RuntimeError(
                "classify() cannot run the LLM pipeline inside an active event loop. "
                "Use await classify_async() instead."
            )
        return self._classify_fallback(prompt)

    async def classify_async(self, prompt: str) -> ClassificationResult:
        """Async classification using the LLM segmenter + classifier hybrid pipeline."""
        if not self._llm_pipeline_available():
            return self._classify_fallback(prompt)

        intents, mismatches = await self._classify_hybrid(prompt)
        needs_clar, question, reason = self._compute_clarification(
            intents, mismatches=mismatches, fallback_mode=False
        )
        result = ClassificationResult(
            original_prompt=prompt,
            refined_prompt=prompt,
            intents=intents,
            needs_clarification=needs_clar,
            clarification_question=question,
            clarification_reason=reason,
            used_llm_pipeline=True,
            used_fallback=False,
        )
        if self.log_decisions:
            log_classification(result, event="classify")
        return result

    def _classify_fallback(self, prompt: str) -> ClassificationResult:
        if not getattr(self, "_fallback_warned", False):
            print(
                "[classifier] FALLBACK MODE: LEO_SEGMENTER_AGENT_ID / "
                "LEO_CLASSIFIER_AGENT_ID not set; using regex segmenter + "
                "embedder-only classification.",
                file=sys.stderr,
            )
            self._fallback_warned = True

        clauses = self._segmenter(prompt)
        intents = self._classify_clauses(clauses)
        needs_clar, question, reason = self._compute_clarification(
            intents, mismatches=None, fallback_mode=True
        )
        result = ClassificationResult(
            original_prompt=prompt,
            refined_prompt=prompt,
            intents=intents,
            needs_clarification=needs_clar,
            clarification_question=question,
            clarification_reason=reason,
            used_fallback=True,
            used_llm_pipeline=False,
        )
        if self.log_decisions:
            log_classification(result, event="classify")
        return result

    def refine(self, prior: ClassificationResult, user_clarification: str) -> ClassificationResult:
        """Re-classify after the user answers the clarification question.

        Clarification is capped at ONE round — the returned result is final.
        When the LLM pipeline is configured, re-runs segmenter + classifier on the
        combined prompt (with disambiguation context). Otherwise falls back to
        regex/spaCy + embedder-only demotion.

        Sync path — does NOT call the LLM judge even if one was configured.
        Use ``refine_async()`` for the judge-enabled path.
        """
        if self._llm_pipeline_available():
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self.refine_async(prior, user_clarification))
            raise RuntimeError(
                "refine() cannot run the LLM pipeline inside an active event loop. "
                "Use await refine_async() instead."
            )

        combined = self._build_combined_prompt(prior.original_prompt, user_clarification)
        clauses = self._segmenter(combined)
        intents = [self._demote_low_confidence(i) for i in self._classify_clauses(clauses)]
        result = ClassificationResult(
            original_prompt=prior.original_prompt,
            refined_prompt=combined,
            intents=intents,
            needs_clarification=False,
            clarification_question=None,
            clarification_reason=None,
            used_fallback=True,
            used_llm_pipeline=False,
        )
        if self.log_decisions:
            log_classification(result, event="refine")
        return result

    async def refine_async(
        self, prior: ClassificationResult, user_clarification: str = ""
    ) -> ClassificationResult:
        """Async refinement after clarification or for a judge-only pass.

        **Post-clarification** (non-empty ``user_clarification``):
          1. Re-segment the combined prompt via the LLM segmenter.
          2. Re-classify via the LLM classifier (with disambiguation context).
          3. Re-run hybrid merge with ``resolve_mismatches=True`` (trust LLM on
             embedder disagreement — the user just answered).
          4. ``needs_clarification=False`` always (one round cap).
          5. Consult the judge for remaining low-confidence / context-dependent
             clauses when configured; else demote low-confidence to GENERAL.

        **Judge-only pass** (empty clarification): judge-augment ``prior.intents``
        without re-classifying. Used when ``--judge`` is on but no clarification
        was needed (e.g. confident-but-wrong "analyse it").
        """
        if user_clarification.strip():
            combined = self._build_combined_prompt(prior.original_prompt, user_clarification)
            refined_prompt = combined
            if self._llm_pipeline_available():
                print(
                    "[classifier] post-clarification: re-running LLM segmenter + classifier",
                    file=sys.stderr,
                )
                context = self._build_clarification_context(prior, user_clarification)
                raw_intents, _ = await self._classify_hybrid(
                    combined,
                    resolve_mismatches=True,
                    clarification_context=context,
                )
            else:
                clauses = self._segmenter(combined)
                raw_intents = self._classify_clauses(clauses)
            intents = await self._finalize_intents_after_reclassify(
                raw_intents, original_prompt=prior.original_prompt
            )
            used_llm = self._llm_pipeline_available()
            used_fallback = not used_llm
        else:
            raw_intents = list(prior.intents)
            refined_prompt = prior.refined_prompt
            intents = await self._finalize_intents_after_reclassify(
                raw_intents, original_prompt=prior.original_prompt
            )
            used_llm = False
            used_fallback = not self._llm_pipeline_available()

        result = ClassificationResult(
            original_prompt=prior.original_prompt,
            refined_prompt=refined_prompt,
            intents=intents,
            needs_clarification=False,
            clarification_question=None,
            clarification_reason=None,
            used_llm_pipeline=used_llm,
            used_fallback=used_fallback,
        )
        if self.log_decisions:
            log_classification(result, event="refine_async")
        return result

    async def _finalize_intents_after_reclassify(
        self,
        raw_intents: list[Intent],
        *,
        original_prompt: str,
    ) -> list[Intent]:
        """Apply judge or GENERAL demotion to intents after post-clarification."""
        if self.judge is None:
            return [self._demote_low_confidence(i) for i in raw_intents]

        intents: list[Intent] = []
        for idx, intent in enumerate(raw_intents):
            low_conf = intent.confidence < self.confidence_threshold
            context_dep = _is_context_dependent(intent.text)
            if not (low_conf or context_dep):
                intents.append(intent)
                continue

            preferred_domain: Domain | None = None
            antecedent_source: str = "unknown"
            antecedent_conf = 0.0
            if context_dep:
                antecedent_source, antecedent_conf, preferred_domain = self._infer_antecedent_source(
                    raw_intents,
                    idx,
                    intent.text,
                )

            reason = "low_confidence" if low_conf else "context_dependent"
            if context_dep and antecedent_source != "unknown":
                reason = (
                    f"context_dependent:{antecedent_source}"
                    f"(conf={antecedent_conf:.2f})"
                )
            intents.append(
                await self._consult_judge(
                    intent,
                    original_prompt=original_prompt,
                    reason=reason,
                    preferred_domain=preferred_domain,
                )
            )
        return intents

    @staticmethod
    def _build_combined_prompt(original_prompt: str, user_clarification: str) -> str:
        return f"{original_prompt}\n\n[User clarification: {user_clarification.strip()}]"

    @staticmethod
    def _build_clarification_context(
        prior: ClassificationResult, user_clarification: str
    ) -> str:
        parts = [f'User clarification: "{user_clarification.strip()}"']
        if prior.clarification_question:
            parts.append(f'Prior question: "{prior.clarification_question}"')
        if prior.clarification_reason:
            parts.append(f"Reason: {prior.clarification_reason}")
        return "\n".join(parts)

    async def _consult_judge(
        self,
        intent: Intent,
        *,
        original_prompt: str,
        reason: str = "low_confidence",
        preferred_domain: Domain | None = None,
    ) -> Intent:
        """Ask the LLM judge to relabel a flagged clause.

        ``reason`` is for the stderr log only -- the call itself is identical.
        Accepts the judge's verdict if its self-reported confidence is at or
        above ``confidence_threshold``; otherwise demotes to GENERAL.
        """
        assert self.judge is not None  # narrow for type-checker
        candidates = [intent.domain] + [a.domain for a in intent.alternatives]
        if preferred_domain is not None:
            candidates = self._bias_candidates(candidates, preferred_domain)
        if reason == "context_dependent":
            print(
                f"[judge] consulting (context-dependent, conf={intent.confidence:.2f}, "
                f"top={intent.domain.value}): {intent.text!r}",
                file=sys.stderr,
            )
        elif reason.startswith("context_dependent:"):
            print(
                f"[judge] consulting ({reason}, top={intent.domain.value}, "
                f"preferred={preferred_domain.value if preferred_domain else 'n/a'}): "
                f"{intent.text!r}",
                file=sys.stderr,
            )
        else:
            print(
                f"[judge] consulting (conf={intent.confidence:.2f} < "
                f"{self.confidence_threshold:.2f}, top={intent.domain.value}): "
                f"{intent.text!r}",
                file=sys.stderr,
            )
        try:
            verdict = await self.judge.judge(
                clause=intent.text,
                original_prompt=original_prompt,
                top_candidates=candidates,
            )
        except Exception as exc:
            # Network / parse failure -> safe fallback so a flaky judge can't
            # take down the classifier. Logged structurally via instrumentation.
            print(
                f"[judge] ERROR ({type(exc).__name__}: {exc}) -> falling back to GENERAL",
                file=sys.stderr,
            )
            return self._demote_low_confidence(intent)

        if verdict.confidence < self.confidence_threshold:
            print(
                f"[judge] verdict={verdict.domain.value} conf={verdict.confidence:.2f} "
                f"< {self.confidence_threshold:.2f} -> demoting to GENERAL",
                file=sys.stderr,
            )
            return self._demote_low_confidence(intent)
        print(
            f"[judge] verdict={verdict.domain.value} conf={verdict.confidence:.2f} "
            f"-> accepted ({verdict.rationale})",
            file=sys.stderr,
        )
        return intent.model_copy(
            update={
                "domain": verdict.domain,
                "confidence": verdict.confidence,
                "is_ambiguous": False,
                "matched_example": f"[judge] {verdict.rationale}",
            }
        )

    @staticmethod
    def _bias_candidates(candidates: list[Domain], preferred: Domain) -> list[Domain]:
        """Move preferred domain to the front while preserving unique order."""
        seen: set[Domain] = set()
        ordered: list[Domain] = []
        for d in [preferred] + candidates:
            if d not in seen:
                ordered.append(d)
                seen.add(d)
        return ordered

    def _infer_antecedent_source(
        self,
        intents: list[Intent],
        idx: int,
        clause_text: str,
    ) -> tuple[str, float, Domain | None]:
        """Infer where a context-dependent clause likely gets its referent from.

        Returns:
            (source, confidence, preferred_domain)
            source in {"document", "upstream_data", "unknown"}
        """
        if idx <= 0 or idx >= len(intents):
            return "unknown", 0.0, None

        prev = intents[idx - 1]
        if prev.domain == Domain.DOC_QA:
            return "document", prev.confidence, Domain.DOC_QA

        if prev.domain == Domain.DATA_QUERY:
            # Data-query output usually needs narrative synthesis.
            return "upstream_data", prev.confidence, Domain.CONTENT_GEN

        if prev.domain == Domain.WEB_RETRIEVAL:
            # Summaries/reviews of fetched web content -> content_gen,
            # otherwise keep retrieval-oriented follow-up.
            preferred = Domain.CONTENT_GEN if _is_summary_style(clause_text) else Domain.WEB_RETRIEVAL
            return "upstream_data", prev.confidence, preferred

        return "unknown", 0.0, None

    # -------- internals --------

    async def _classify_hybrid(
        self,
        prompt: str,
        *,
        resolve_mismatches: bool = False,
        clarification_context: str | None = None,
    ) -> tuple[list[Intent], list[_ClauseMismatch]]:
        """LLM segment → LLM classify → per-clause LOW/HIGH ambiguity handling."""
        assert self._segmenter_llm is not None and self._classifier_llm is not None

        segments = await self._segmenter_llm.segment(prompt)
        llm_output = await self._classifier_llm.classify(
            prompt, segments, clarification_context=clarification_context
        )
        llm_by_id = {item.clause_id: item for item in llm_output.intents}

        intents: list[Intent] = []
        mismatches: list[_ClauseMismatch] = []
        prior_domain: Domain | None = None
        prior_clause_text: str | None = None

        for clause in segments.clauses:
            llm_intent = llm_by_id.get(clause.clause_id)
            if llm_intent is None:
                embed_intent = self._score_single_clause(
                    clause.text,
                    prior_clause_text=prior_clause_text,
                    prior_domain=prior_domain,
                )
                intents.append(embed_intent)
                prior_domain = embed_intent.domain
                prior_clause_text = clause.text
                continue

            if llm_intent.ambiguity_level == "low":
                matched = (
                    f"[classifier] {llm_intent.rationale}"
                    if llm_intent.rationale
                    else "[classifier]"
                )
                intent = Intent(
                    text=clause.text,
                    domain=llm_intent.domain,
                    confidence=_LLM_LOW_AMBIGUITY_CONFIDENCE,
                    alternatives=[],
                    is_ambiguous=False,
                    matched_example=matched,
                )
                intents.append(intent)
                prior_domain = intent.domain
                prior_clause_text = clause.text
                continue

            embed_intent = self._score_single_clause(
                clause.text,
                prior_clause_text=prior_clause_text,
                prior_domain=prior_domain,
            )
            if llm_intent.domain == embed_intent.domain:
                intent = embed_intent.model_copy(
                    update={"text": clause.text, "is_ambiguous": True}
                )
                intents.append(intent)
            elif resolve_mismatches:
                matched = (
                    f"[classifier:post-clarification] {llm_intent.rationale}"
                    if llm_intent.rationale
                    else "[classifier:post-clarification]"
                )
                intent = Intent(
                    text=clause.text,
                    domain=llm_intent.domain,
                    confidence=_LLM_LOW_AMBIGUITY_CONFIDENCE,
                    alternatives=[],
                    is_ambiguous=True,
                    matched_example=matched,
                )
                intents.append(intent)
            else:
                mismatches.append(
                    _ClauseMismatch(
                        clause_text=clause.text,
                        llm_domain=llm_intent.domain,
                        embedder_domain=embed_intent.domain,
                    )
                )
                intent = embed_intent.model_copy(
                    update={"text": clause.text, "is_ambiguous": True}
                )
                intents.append(intent)

            prior_domain = intents[-1].domain
            prior_clause_text = clause.text

        return intents, mismatches

    def _score_single_clause(
        self,
        text: str,
        *,
        prior_clause_text: str | None = None,
        prior_domain: Domain | None = None,
    ) -> Intent:
        """Embed and score one clause (with optional prior-clause context)."""
        if prior_clause_text:
            embedding_input = f"CONTEXT: {prior_clause_text}\nCLAUSE: {text}"
        else:
            embedding_input = text

        scores = self.embedder.score_against_domains([embedding_input])[0]
        ranked = sorted(scores.items(), key=lambda kv: kv[1][0], reverse=True)
        raw_cosines = [match[0] for _, match in ranked]
        probs = _softmax(raw_cosines, self.softmax_temperature)

        top_domain, (_top_cosine, matched_example) = ranked[0]
        top_prob = probs[0]
        second_prob = probs[1] if len(probs) > 1 else 0.0
        margin = top_prob - second_prob

        alternatives = [
            DomainScore(domain=d, score=_clip01(p))
            for (d, _), p in zip(ranked[1 : 1 + self.top_k_alternatives], probs[1:])
        ]

        top_domain, remap_reason = self._apply_post_classification_rules(
            clause=text,
            current_domain=top_domain,
            prior_domain=prior_domain,
        )
        if remap_reason:
            matched_example = remap_reason

        return Intent(
            text=text,
            domain=top_domain,
            confidence=_clip01(top_prob),
            alternatives=alternatives,
            is_ambiguous=(margin < self.ambiguity_margin),
            matched_example=matched_example,
        )

    def _classify_clauses(self, clauses: list[str]) -> list[Intent]:
        if not clauses:
            return []
        intents: list[Intent] = []
        for idx, text in enumerate(clauses):
            prior_domain = intents[idx - 1].domain if idx > 0 else None
            prior_text = clauses[idx - 1] if idx > 0 else None
            intents.append(
                self._score_single_clause(
                    text,
                    prior_clause_text=prior_text,
                    prior_domain=prior_domain,
                )
            )
        return intents

    def _build_embedding_inputs(self, clauses: list[str]) -> list[str]:
        """Inject previous-clause context into embedding text for follow-up clauses."""
        contextualized: list[str] = []
        for idx, clause in enumerate(clauses):
            if idx == 0:
                contextualized.append(clause)
                continue
            contextualized.append(f"CONTEXT: {clauses[idx - 1]}\nCLAUSE: {clause}")
        return contextualized

    def _apply_post_classification_rules(
        self,
        *,
        clause: str,
        current_domain: Domain,
        prior_domain: Domain | None,
    ) -> tuple[Domain, str | None]:
        """Apply deterministic domain overrides after embedding-based scoring."""
        if (
            prior_domain in (Domain.DATA_QUERY, Domain.WEB_RETRIEVAL)
            and current_domain == Domain.DOC_QA
            and not _has_document_cue(clause)
        ):
            return (
                Domain.CONTENT_GEN,
                f"[post-rule: upstream {prior_domain.value} + no document cue -> content_gen]",
            )
        return current_domain, None

    def _compute_clarification(
        self,
        intents: list[Intent],
        *,
        mismatches: list[_ClauseMismatch] | None = None,
        fallback_mode: bool = True,
    ) -> tuple[bool, Optional[str], Optional[str]]:
        """Decide whether to ask the user a clarifying question.

        Production policy: skip clarification for context-dependent clauses that likely
        have strong antecedents from prior clauses. They will be handled by the judge
        in refine_async instead of blocking the user.
        """
        if mismatches:
            m = mismatches[0]
            reason = (
                f"LLM/embedder mismatch on clause: {m.clause_text!r} — "
                f"{m.llm_domain.value} vs {m.embedder_domain.value}"
            )
            question = (
                f'For "{m.clause_text.strip()}", I understood this as '
                f"{m.llm_domain.value} but my similarity check suggests "
                f"{m.embedder_domain.value}. Which did you mean?"
            )
            return True, question, reason

        if not intents:
            return False, None, None

        if not fallback_mode:
            return False, None, None

        low_conf: list[Intent] = []
        ambiguous: list[Intent] = []
        for idx, intent in enumerate(intents):
            context_dep = _is_context_dependent(intent.text)
            if context_dep:
                source, source_conf, _ = self._infer_antecedent_source(intents, idx, intent.text)
                # Strong antecedent -> skip user clarification, resolve internally.
                if source != "unknown" and source_conf >= _ANTECEDENT_STRONG_CONFIDENCE:
                    continue

            if intent.confidence < self.confidence_threshold:
                low_conf.append(intent)
            elif intent.is_ambiguous and intent.confidence >= self.confidence_threshold:
                ambiguous.append(intent)

        if not low_conf and not ambiguous:
            return False, None, None

        if low_conf:
            target = low_conf[0]
            reason = f"Low confidence ({target.confidence:.2f}) on clause: {target.text!r}"
            top_alts = ", ".join(a.domain.value for a in target.alternatives[:2]) or "something else"
            question = (
                f'I want to make sure I help with the right thing. For "{target.text.strip()}", '
                f"are you asking for {target.domain.value} or something more like {top_alts}? "
                f"A short clarification would help."
            )
            return True, question, reason

        target = ambiguous[0]
        alt = target.alternatives[0].domain.value if target.alternatives else "another category"
        reason = (
            f"Ambiguous clause: {target.text!r} — {target.domain.value} vs {alt} "
            f"within {self.ambiguity_margin:.2f} margin."
        )
        question = (
            f'Quick check on "{target.text.strip()}": should I treat this as '
            f"{target.domain.value} or {alt}?"
        )
        return True, question, reason

    def _demote_low_confidence(self, intent: Intent) -> Intent:
        """Replace below-threshold intents with the GENERAL fallback (used after refine)."""
        if intent.confidence < self.confidence_threshold:
            return intent.model_copy(update={"domain": Domain.GENERAL, "is_ambiguous": False})
        return intent


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _softmax(scores: list[float], temperature: float) -> list[float]:
    """Numerically stable softmax with a temperature multiplier.

    Higher temperature -> more peaked distribution (clear winner gets close to 1).
    With MiniLM cosines, T~10 turns typical (right=0.7, wrong=0.3) gaps into
    probability gaps of ~95/5, which is what users intuit as "confident".
    """
    if not scores:
        return []
    scaled = [s * temperature for s in scores]
    max_s = max(scaled)
    exp_scaled = [math.exp(s - max_s) for s in scaled]
    total = sum(exp_scaled)
    return [e / total for e in exp_scaled]
