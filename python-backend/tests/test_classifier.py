"""End-to-end tests for the intent classifier.

The first run downloads the sentence-transformers model (~80MB) under
`~/.cache/huggingface/`. Subsequent runs are fast.
"""

from __future__ import annotations

import pytest

from techathon.intent import IntentClassifier, split_clauses
from techathon.schemas import ClassificationResult, Domain, DomainScore, Intent


# ----------------- segmenter unit tests (fast, no model) -----------------


def test_segmenter_single_clause():
    assert split_clauses("write a python function to reverse a string") == [
        "write a python function to reverse a string"
    ]


def test_segmenter_splits_on_comma_and():
    clauses = split_clauses("fetch the latest news on Tesla, and write a summary email")
    assert len(clauses) == 2
    assert "fetch" in clauses[0].lower()
    assert "write" in clauses[1].lower()


def test_segmenter_splits_on_semicolon():
    clauses = split_clauses("show me top albums by sales; also draft an announcement post")
    assert len(clauses) == 2


def test_segmenter_splits_on_bare_and_before_verb():
    clauses = split_clauses("calculate the area and find the perimeter")
    assert len(clauses) == 2


def test_segmenter_splits_three_imperative_actions():
    clauses = split_clauses("find our top 3 albums, search web reviews, and summarize them")
    assert len(clauses) == 3
    assert clauses[0].lower().startswith("find")
    assert clauses[1].lower().startswith("search")
    assert clauses[2].lower().startswith("summarize")


def test_segmenter_does_not_split_noun_phrase():
    # "rock and roll" must stay as one clause — "roll" is not an imperative verb.
    clauses = split_clauses("recommend some rock and roll music for a road trip")
    assert len(clauses) == 1


def test_segmenter_keeps_short_action_clause():
    """Short action clauses (e.g., 'analyse it') must not be merged back into the prior
    clause just because they have <min_words words. The verb signal wins over word count.
    """
    clauses = split_clauses("pull data from this link and analyse it")
    assert len(clauses) == 2, clauses
    assert clauses[0].lower().startswith("pull")
    assert clauses[1].lower().startswith("analyse")


def test_segmenter_empty_input():
    assert split_clauses("") == []
    assert split_clauses("   ") == []


# ----------------- end-to-end classifier tests (slow, loads model) -----------------


@pytest.fixture(scope="module")
def classifier():
    """One classifier instance per module to avoid reloading the model per test."""
    import os

    saved = {
        "LEO_SEGMENTER_AGENT_ID": os.environ.pop("LEO_SEGMENTER_AGENT_ID", None),
        "LEO_CLASSIFIER_AGENT_ID": os.environ.pop("LEO_CLASSIFIER_AGENT_ID", None),
    }
    clf = IntentClassifier(log_decisions=False)
    yield clf
    for key, val in saved.items():
        if val is not None:
            os.environ[key] = val


@pytest.mark.parametrize(
    "prompt,expected_domain",
    [
        ("write a python function to reverse a string", Domain.CODE),
        ("summarize this PDF I just uploaded", Domain.DOC_QA),
        ("what is the latest news on Tesla stock", Domain.WEB_RETRIEVAL),
        ("show me top 3 albums by total sales", Domain.DATA_QUERY),
        ("draft an email to my team about Friday's meeting", Domain.CONTENT_GEN),
        (
            "calculate compound interest on 1000 dollars at 5 percent for 10 years",
            Domain.COMPUTE_REASON,
        ),
    ],
)
def test_single_intent_routing(classifier, prompt, expected_domain):
    result = classifier.classify(prompt)
    assert result.is_single_intent, f"expected single intent, got {len(result.intents)}"
    intent = result.intents[0]
    assert intent.domain == expected_domain, (
        f"got {intent.domain} for: {prompt!r}\n"
        f"  confidence={intent.confidence:.3f}, "
        f"alts={[(a.domain.value, round(a.score, 3)) for a in intent.alternatives]}"
    )


def test_multi_intent_detection(classifier):
    result = classifier.classify(
        "fetch the latest news on Tesla, and write a summary email about it"
    )
    assert len(result.intents) == 2, [i.text for i in result.intents]
    domains = {i.domain for i in result.intents}
    assert Domain.WEB_RETRIEVAL in domains
    assert Domain.CONTENT_GEN in domains


def test_canonical_brief_example(classifier):
    """The brief's canonical multi-intent prompt — focus on the split, not exact domains.

    From PS1: *"A multi-domain prompt (e.g. 'fetch the latest NVDA price and summarise
    today's earnings call') is visibly split and both agents run."*
    """
    result = classifier.classify(
        "fetch the latest NVDA price and summarise today's earnings call"
    )
    assert len(result.intents) >= 2, (
        f"Brief example must split into >=2 intents; got "
        f"{[i.text for i in result.intents]}"
    )
    domains = {i.domain for i in result.intents}
    assert Domain.WEB_RETRIEVAL in domains, (
        f"Expected at least one clause to route to WEB_RETRIEVAL; got {domains}"
    )


def test_refine_caps_at_one_round(classifier):
    """refine() must ALWAYS return needs_clarification=False — bounded-loop guarantee
    for the LangGraph human-in-the-loop layer. We use a strict-threshold classifier
    so every clause is below threshold and refine() must still cap the loop.
    """
    strict = IntentClassifier(
        embedder=classifier.embedder,
        # Softmax(T=10) can push clear matches above 0.99; need a near-impossible threshold
        # so even confident predictions trigger the low-confidence path.
        confidence_threshold=0.9999,
        ambiguity_margin=0.9999,
        log_decisions=False,
    )
    first = strict.classify("write a python function to reverse a string")
    assert first.needs_clarification, "strict-threshold classifier must request clarification"

    refined = strict.refine(first, "yes please write the function")
    assert refined.needs_clarification is False
    assert refined.clarification_question is None
    # All still-below-threshold intents are demoted to GENERAL fallback.
    assert all(i.domain == Domain.GENERAL for i in refined.intents)


def test_serialization_roundtrip(classifier):
    """The contract must survive JSON serialization (for IPC, queues, logs)."""
    result = classifier.classify("write a python function to reverse a string")
    payload = result.model_dump_json()

    restored = ClassificationResult.model_validate_json(payload)
    assert restored.original_prompt == result.original_prompt
    assert restored.intents[0].domain == result.intents[0].domain
    assert restored.is_single_intent == result.is_single_intent


def test_context_dependent_helper():
    """Short clauses with back-reference pronouns must be detected."""
    from techathon.intent.classifier import _is_context_dependent

    # Triggers: short + pronoun
    assert _is_context_dependent("analyse it")
    assert _is_context_dependent("summarise this")
    assert _is_context_dependent("play them again")
    assert _is_context_dependent("share that with me")

    # No trigger: long clauses (have their own context)
    assert not _is_context_dependent(
        "analyse this document and tell me the conclusions in detail"
    )
    # No trigger: no pronoun
    assert not _is_context_dependent("write a function")


import asyncio  # noqa: E402  -- test-local import


def test_refine_async_consults_judge_for_context_dependent_clause(classifier):
    """A confidently-misclassified short clause like 'analyse it' must hit the
    judge even though confidence > threshold. ScriptedLLM stands in for the
    real Leo agent so the test stays network-free.
    """
    from techathon.intent.judge import LowConfidenceJudge
    from techathon.llm import ScriptedLLM

    # Judge always returns WEB_RETRIEVAL with high confidence so we can prove
    # the verdict was applied.
    scripted = ScriptedLLM(
        {"domain": Domain.WEB_RETRIEVAL.value, "confidence": 0.92, "rationale": "test"}
    )
    judge = LowConfidenceJudge(llm=scripted)
    classifier_with_judge = IntentClassifier(
        embedder=classifier.embedder,
        log_decisions=False,
        judge=judge,
    )

    first = classifier_with_judge.classify("open this link and analyse it")
    # Without the judge pass, "analyse it" is whatever the embedder picked.
    pre_judge_domains = [i.domain for i in first.intents]

    # Judge-only pass (no user clarification).
    judged = asyncio.run(classifier_with_judge.refine_async(first))

    # The judge must have been called at least once (the "analyse it" clause).
    assert scripted.calls >= 1, "judge must be invoked for context-dependent clause"

    # And the "analyse it" clause must now be WEB_RETRIEVAL (the scripted verdict).
    analyse_it = next(
        (i for i in judged.intents if "analyse it" in i.text.lower() or "analyze it" in i.text.lower()),
        None,
    )
    assert analyse_it is not None, (
        f"could not find 'analyse it' clause in {[i.text for i in judged.intents]}"
    )
    assert analyse_it.domain == Domain.WEB_RETRIEVAL, (
        f"judge verdict not applied; before={pre_judge_domains}, after={[i.domain for i in judged.intents]}"
    )


def test_routing_helpers(classifier):
    """`is_single_intent` and `is_general_fallback` are part of the public contract."""
    single = classifier.classify("write a python function to reverse a string")
    assert single.is_single_intent is True
    assert single.is_general_fallback is False
    assert single.domains == [single.intents[0].domain]

def test_source_aware_remap_data_fetch_then_summarize(classifier):
    """Context-dependent summary after data fetch should route to CONTENT_GEN, not DOC_QA.
    
    Production case: 'pull stock data and summarize it' should not invoke doc_qa
    since 'it' refers to fetched data, not an uploaded document.
    """
    result = classifier.classify("pull stock market data for today and summarize it")
    assert len(result.intents) == 2, [i.text for i in result.intents]
    
    # First clause should be DATA_QUERY or WEB_RETRIEVAL
    first = result.intents[0]
    assert first.domain in (Domain.DATA_QUERY, Domain.WEB_RETRIEVAL), (
        f"Expected first clause to be data/web fetch, got {first.domain}"
    )
    
    # Second clause should be CONTENT_GEN (remapped from DOC_QA if detected)
    second = result.intents[1]
    assert "summarize" in second.text.lower()
    # The key assertion: should NOT be DOC_QA when prior clause is data fetch
    assert second.domain != Domain.DOC_QA, (
        f"Context-dependent summary after {first.domain} should not route to DOC_QA"
    )


def test_source_aware_remap_web_then_analyze(classifier):
    """Context-dependent analysis after web retrieval should route to CONTENT_GEN."""
    result = classifier.classify("fetch latest Tesla news and analyze it")
    assert len(result.intents) == 2, [i.text for i in result.intents]
    
    first = result.intents[0]
    assert first.domain == Domain.WEB_RETRIEVAL, f"Expected WEB_RETRIEVAL, got {first.domain}"
    
    second = result.intents[1]
    assert "analyze" in second.text.lower() or "analyse" in second.text.lower()
    assert second.domain != Domain.DOC_QA, (
        "Context-dependent analysis after WEB_RETRIEVAL should not route to DOC_QA"
    )


def test_doc_qa_still_works_for_real_documents(classifier):
    """DOC_QA should still trigger for actual document-related prompts."""
    result = classifier.classify("summarize this PDF I just uploaded")
    assert result.is_single_intent
    assert result.intents[0].domain == Domain.DOC_QA, (
        "Real document summary should still route to DOC_QA"
    )


def test_clarification_skipped_for_context_dependent(classifier):
    """Strong-antecedent context-dependent clauses should not trigger clarification."""
    intents = [
        Intent(text="fetch latest Tesla news", domain=Domain.WEB_RETRIEVAL, confidence=0.88),
        Intent(text="summarize it", domain=Domain.DOC_QA, confidence=0.22, is_ambiguous=False),
    ]
    needs, _, _ = classifier._compute_clarification(intents)
    assert needs is False, "context-dependent clause should skip clarification with strong antecedent"


def test_clarification_uses_strong_antecedent_policy(classifier):
    """Context-dependent clause skips clarification only when antecedent is strong."""
    strong_intents = [
        Intent(text="fetch latest Tesla news", domain=Domain.WEB_RETRIEVAL, confidence=0.86),
        Intent(text="summarize it", domain=Domain.DOC_QA, confidence=0.20, is_ambiguous=False),
    ]
    needs, _, _ = classifier._compute_clarification(strong_intents)
    assert needs is False, "strong antecedent should suppress clarification"

    weak_intents = [
        Intent(text="fetch latest Tesla news", domain=Domain.WEB_RETRIEVAL, confidence=0.40),
        Intent(text="summarize it", domain=Domain.DOC_QA, confidence=0.20, is_ambiguous=False),
    ]
    needs, _, _ = classifier._compute_clarification(weak_intents)
    assert needs is True, "weak antecedent should allow clarification"


def test_infer_antecedent_source_prefers_content_gen_for_data(classifier):
    """DATA_QUERY antecedent should bias context-dependent summary clauses to CONTENT_GEN."""
    intents = [
        Intent(text="pull stock market data", domain=Domain.DATA_QUERY, confidence=0.91),
        Intent(text="summarize it", domain=Domain.DOC_QA, confidence=0.55),
    ]
    source, conf, preferred = classifier._infer_antecedent_source(intents, 1, "summarize it")
    assert source == "upstream_data"
    assert conf == intents[0].confidence
    assert preferred == Domain.CONTENT_GEN


def test_refine_async_biases_judge_candidates_from_antecedent(classifier):
    """Judge candidate order should be biased by antecedent source inference."""

    class _CapturingJudge:
        def __init__(self):
            self.calls: list[list[Domain]] = []

        async def judge(self, clause, *, original_prompt=None, top_candidates=None):
            self.calls.append(list(top_candidates or []))
            # Return top candidate so the test can verify the bias path is used.
            return type("_Verdict", (), {
                "domain": (top_candidates or [Domain.GENERAL])[0],
                "confidence": 0.95,
                "rationale": "biased for antecedent",
            })()

    prior = ClassificationResult(
        original_prompt="fetch latest Tesla news and check it",
        refined_prompt="fetch latest Tesla news and check it",
        intents=[
            Intent(text="fetch latest Tesla news", domain=Domain.WEB_RETRIEVAL, confidence=0.90),
            Intent(
                text="check it",
                domain=Domain.DOC_QA,
                confidence=0.55,
                alternatives=[
                    DomainScore(domain=Domain.WEB_RETRIEVAL, score=0.40),
                    DomainScore(domain=Domain.CONTENT_GEN, score=0.05),
                ],
            ),
        ],
        needs_clarification=False,
    )

    judge = _CapturingJudge()
    classifier_with_judge = IntentClassifier(
        embedder=classifier.embedder,
        log_decisions=False,
        judge=judge,
    )

    judged = asyncio.run(classifier_with_judge.refine_async(prior))

    assert judge.calls, "judge must be called for context-dependent clause"
    # For non-summary 'check it' after WEB_RETRIEVAL, preferred domain is WEB_RETRIEVAL.
    assert judge.calls[0][0] == Domain.WEB_RETRIEVAL
    assert judged.intents[1].domain == Domain.WEB_RETRIEVAL


def test_build_embedding_inputs_injects_prior_clause_context(classifier):
    clauses = [
        "fetch the latest NVDA price",
        "summarise today's earnings call",
    ]
    embedded = classifier._build_embedding_inputs(clauses)

    assert embedded[0] == clauses[0]
    assert "CONTEXT:" in embedded[1]
    assert clauses[0] in embedded[1]
    assert "CLAUSE:" in embedded[1]
    assert clauses[1] in embedded[1]


def test_post_rule_remaps_doc_qa_to_content_gen_after_web_when_no_doc_cue(classifier):
    remapped, reason = classifier._apply_post_classification_rules(
        clause="summarise today's earnings call",
        current_domain=Domain.DOC_QA,
        prior_domain=Domain.WEB_RETRIEVAL,
    )
    assert remapped == Domain.CONTENT_GEN
    assert reason is not None


def test_post_rule_keeps_doc_qa_when_document_cue_present(classifier):
    remapped, reason = classifier._apply_post_classification_rules(
        clause="summarize this uploaded PDF earnings report",
        current_domain=Domain.DOC_QA,
        prior_domain=Domain.WEB_RETRIEVAL,
    )
    assert remapped == Domain.DOC_QA
    assert reason is None

def test_matched_example_populated(classifier):
    """Every Intent should carry the canonical example it best matched (for explainability)."""
    result = classifier.classify("write a python function to reverse a string")
    assert result.intents[0].matched_example is not None
    assert isinstance(result.intents[0].matched_example, str)
    # Sanity: matched example should be related to coding
    assert "python" in result.intents[0].matched_example.lower() or \
           "code" in result.intents[0].matched_example.lower() or \
           "function" in result.intents[0].matched_example.lower()


def test_confidence_is_calibrated_probability(classifier):
    """Softmax confidences across all candidates should approximately sum to 1."""
    result = classifier.classify("write a python function to reverse a string")
    intent = result.intents[0]
    total = intent.confidence + sum(a.score for a in intent.alternatives)
    # alternatives is top-k (3 by default) — the remaining 3 domains contribute the rest.
    # So total of top-4 should be in (0.85, 1.0] for a confident prediction.
    assert 0.0 < intent.confidence <= 1.0
    assert total <= 1.0001, f"top-4 probabilities should sum to <=1, got {total}"
    assert intent.confidence > 0.5, (
        f"Clear single-intent prompt should yield high confidence; got {intent.confidence}"
    )


# ----------------- spaCy segmenter tests (require: python -m spacy download en_core_web_sm) -----------------


@pytest.fixture(scope="module")
def spacy_seg():
    """One SpacySegmenter for the whole module. Skips cleanly if the model isn't downloaded."""
    pytest.importorskip("spacy")
    from techathon.intent import SpacySegmenter

    seg = SpacySegmenter()
    try:
        _ = seg.nlp  # force load; raises RuntimeError if the model isn't present
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return seg


def test_spacy_segmenter_simple_case(spacy_seg):
    clauses = spacy_seg.split(
        "fetch the latest NVDA price and summarise today's earnings call"
    )
    assert len(clauses) == 2, clauses


def test_spacy_segmenter_oxford_comma(spacy_seg):
    """The regex segmenter only catches 2 of these; spaCy should catch all 3."""
    clauses = spacy_seg.split(
        "fetch Apple's revenue, summarize the latest 10-K, and write a markdown report"
    )
    assert len(clauses) == 3, clauses


def test_spacy_segmenter_or_disjunction(spacy_seg):
    """The regex segmenter has no `or` handler; spaCy should still split."""
    clauses = spacy_seg.split("summarize the document or list the key risks")
    assert len(clauses) == 2, clauses


def test_spacy_segmenter_three_imperative_actions(spacy_seg):
    """Comma-separated imperative lists should split into all action clauses."""
    clauses = spacy_seg.split("find our top 3 albums, search web reviews, and summarize them")
    assert len(clauses) == 3, clauses
    assert clauses[0].lower().startswith("find")
    assert clauses[1].lower().startswith("search")
    assert clauses[2].lower().startswith("summarize")


def test_classifier_with_spacy_backend(classifier, spacy_seg):
    """End-to-end: IntentClassifier(segmenter='spacy') routes a 3-item list correctly."""
    new_clf = IntentClassifier(
        embedder=classifier.embedder,   # reuse the loaded MiniLM, don't reload
        segmenter="spacy",
        log_decisions=False,
    )
    result = new_clf.classify(
        "fetch Apple's revenue, summarize the latest 10-K, and write a markdown report"
    )
    assert len(result.intents) >= 3, [i.text for i in result.intents]


def test_make_refine_async_node_invokes_judge(classifier):
    """make_refine_async_node must thread state correctly and invoke the judge
    for context-dependent clauses (network-free via ScriptedLLM).
    """
    from techathon.intent.judge import LowConfidenceJudge
    from techathon.llm import ScriptedLLM
    from techathon.graph.nodes import make_refine_async_node

    scripted = ScriptedLLM(
        {"domain": Domain.WEB_RETRIEVAL.value, "confidence": 0.92, "rationale": "test"}
    )
    clf = IntentClassifier(
        embedder=classifier.embedder,
        log_decisions=False,
        judge=LowConfidenceJudge(llm=scripted),
    )

    prior = clf.classify("open this link and analyse it")
    state = {"classification": prior, "user_clarification": ""}

    node = make_refine_async_node(clf)
    update = asyncio.run(node(state))

    assert "classification" in update
    assert update["user_clarification"] is None
    assert update["classification"].needs_clarification is False
    # Judge must have been called for the context-dependent "analyse it" clause.
    assert scripted.calls >= 1


# ----------------- LLM segmenter + hybrid classifier tests -----------------


def test_llm_segmenter_validates_clause_count():
    from pydantic import ValidationError

    from techathon.intent.llm_segmenter import SegmentClause, SegmenterOutput

    with pytest.raises(ValidationError):
        SegmenterOutput(
            clause_count=2,
            Clauses=[SegmentClause(Clause_id="c1", text="only one")],
        )


def test_fallback_mode_when_env_unset(classifier, monkeypatch):
    monkeypatch.delenv("LEO_SEGMENTER_AGENT_ID", raising=False)
    monkeypatch.delenv("LEO_CLASSIFIER_AGENT_ID", raising=False)
    clf = IntentClassifier(embedder=classifier.embedder, log_decisions=False)
    result = clf.classify("write a python function to reverse a string")
    assert result.used_fallback is True
    assert result.used_llm_pipeline is False


def _make_hybrid_classifier(classifier, seg_response, cls_response):
    from techathon.intent.llm_classifier import LLMIntentClassifier
    from techathon.intent.llm_segmenter import LLMSegmenter
    from techathon.llm import ScriptedLLM

    return IntentClassifier(
        embedder=classifier.embedder,
        segmenter_llm=LLMSegmenter(llm=ScriptedLLM(seg_response)),
        classifier_llm=LLMIntentClassifier(llm=ScriptedLLM(cls_response)),
        log_decisions=False,
    )


def test_low_ambiguity_skips_embedder(classifier):
    from unittest.mock import MagicMock

    clf = _make_hybrid_classifier(
        classifier,
        seg_response={
            "clause_count": 1,
            "Clauses": [{"Clause_id": "c1", "text": "fetch NVDA price"}],
        },
        cls_response={
            "intent_count": 1,
            "intents": [
                {
                    "Clause_id": "c1",
                    "domain": Domain.WEB_RETRIEVAL.value,
                    "ambiguity_level": "low",
                    "rationale": "live price lookup",
                }
            ],
        },
    )
    clf.embedder.score_against_domains = MagicMock(
        side_effect=clf.embedder.score_against_domains
    )
    result = asyncio.run(clf.classify_async("fetch NVDA price"))
    clf.embedder.score_against_domains.assert_not_called()
    assert result.intents[0].domain == Domain.WEB_RETRIEVAL
    assert result.intents[0].confidence == 0.85
    assert result.used_llm_pipeline is True


def test_low_ambiguity_passes_to_planner(classifier):
    clf = _make_hybrid_classifier(
        classifier,
        seg_response={
            "clause_count": 1,
            "Clauses": [{"Clause_id": "c1", "text": "write a python function"}],
        },
        cls_response={
            "intent_count": 1,
            "intents": [
                {
                    "Clause_id": "c1",
                    "domain": Domain.CODE.value,
                    "ambiguity_level": "low",
                }
            ],
        },
    )
    result = asyncio.run(clf.classify_async("write a python function"))
    assert result.needs_clarification is False
    assert result.intents[0].domain == Domain.CODE


def test_high_ambiguity_agreement_accepts_embedder_metadata(classifier):
    clf = _make_hybrid_classifier(
        classifier,
        seg_response={
            "clause_count": 1,
            "Clauses": [{"Clause_id": "c1", "text": "fetch latest NVDA price"}],
        },
        cls_response={
            "intent_count": 1,
            "intents": [
                {
                    "Clause_id": "c1",
                    "domain": Domain.WEB_RETRIEVAL.value,
                    "ambiguity_level": "high",
                }
            ],
        },
    )
    result = asyncio.run(clf.classify_async("fetch latest NVDA price"))
    assert result.needs_clarification is False
    assert result.intents[0].domain == Domain.WEB_RETRIEVAL
    assert result.intents[0].is_ambiguous is True
    assert result.intents[0].matched_example is not None
    assert not result.intents[0].matched_example.startswith("[classifier]")


def test_high_ambiguity_mismatch_triggers_clarification(classifier):
    clf = _make_hybrid_classifier(
        classifier,
        seg_response={
            "clause_count": 1,
            "Clauses": [{"Clause_id": "c1", "text": "top 3 albums by sales"}],
        },
        cls_response={
            "intent_count": 1,
            "intents": [
                {
                    "Clause_id": "c1",
                    "domain": Domain.WEB_RETRIEVAL.value,
                    "ambiguity_level": "high",
                }
            ],
        },
    )
    result = asyncio.run(clf.classify_async("top 3 albums by sales"))
    assert result.needs_clarification is True
    assert "WEB_RETRIEVAL" in (result.clarification_question or "")
    assert "DATA_QUERY" in (result.clarification_question or "")


def test_refine_async_hybrid_after_clarification(classifier):
    from techathon.intent.llm_classifier import LLMIntentClassifier
    from techathon.intent.llm_segmenter import LLMSegmenter
    from techathon.llm import ScriptedLLM

    seg_llm = ScriptedLLM(
        {
            "clause_count": 1,
            "Clauses": [{"Clause_id": "c1", "text": "top 3 albums by sales"}],
        }
    )
    cls_llm = ScriptedLLM(
        {
            "intent_count": 1,
            "intents": [
                {
                    "Clause_id": "c1",
                    "domain": Domain.WEB_RETRIEVAL.value,
                    "ambiguity_level": "high",
                }
            ],
        }
    )
    clf = IntentClassifier(
        embedder=classifier.embedder,
        segmenter_llm=LLMSegmenter(llm=seg_llm),
        classifier_llm=LLMIntentClassifier(llm=cls_llm),
        log_decisions=False,
    )
    prior = ClassificationResult(
        original_prompt="top 3 albums by sales",
        refined_prompt="top 3 albums by sales",
        intents=[],
        needs_clarification=True,
        clarification_question="Which domain?",
        used_llm_pipeline=True,
    )
    result = asyncio.run(
        clf.refine_async(prior, "I meant web retrieval for album charts")
    )
    assert result.needs_clarification is False
    assert result.used_llm_pipeline is True
    assert seg_llm.calls >= 1
    assert cls_llm.calls >= 1
    assert len(result.intents) == 1


def test_post_clarification_passes_context_to_classifier(classifier):
    from techathon.intent.llm_classifier import LLMIntentClassifier
    from techathon.intent.llm_segmenter import LLMSegmenter

    seg_response = {
        "clause_count": 1,
        "Clauses": [{"Clause_id": "c1", "text": "top 3 albums by sales"}],
    }
    cls_response = {
        "intent_count": 1,
        "intents": [
            {
                "Clause_id": "c1",
                "domain": Domain.DATA_QUERY.value,
                "ambiguity_level": "low",
            }
        ],
    }

    class _CapturingLLM:
        def __init__(self, response: dict):
            self.response = response
            self.prompts: list[str] = []
            self.calls = 0

        async def structured(self, prompt: str, schema: dict, *, system: str | None = None) -> dict:
            self.calls += 1
            self.prompts.append(prompt)
            return self.response

    seg_llm = _CapturingLLM(seg_response)
    cls_llm = _CapturingLLM(cls_response)
    clf = IntentClassifier(
        embedder=classifier.embedder,
        segmenter_llm=LLMSegmenter(llm=seg_llm),
        classifier_llm=LLMIntentClassifier(llm=cls_llm),
        log_decisions=False,
    )
    prior = ClassificationResult(
        original_prompt="top 3 albums by sales",
        refined_prompt="top 3 albums by sales",
        intents=[],
        needs_clarification=True,
        clarification_question="DATA_QUERY or WEB_RETRIEVAL?",
        clarification_reason="LLM/embedder mismatch",
        used_llm_pipeline=True,
    )
    asyncio.run(clf.refine_async(prior, "I meant DATA_QUERY for our database"))
    assert cls_llm.prompts, "classifier should be invoked after clarification"
    assert "Disambiguation context:" in cls_llm.prompts[-1]
    assert "I meant DATA_QUERY for our database" in cls_llm.prompts[-1]
    assert "DATA_QUERY or WEB_RETRIEVAL?" in cls_llm.prompts[-1]
