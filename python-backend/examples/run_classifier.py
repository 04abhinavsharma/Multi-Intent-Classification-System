"""Quick CLI to try the intent classifier.

Usage:
    python examples/run_classifier.py "fetch latest news on Tesla and write a summary"
    python examples/run_classifier.py    # interactive mode (blank line to quit)

Optional flags (place anywhere in args):
    --judge   Enable the LLM judge fallback on low-confidence and
              context-dependent clauses. Needs LEO_SUBSCRIPTION_KEY in the
              environment; the bearer token is fetched from the token-proxy
              automatically (see docs/leo-api.md).
    --spacy   Use the spaCy dependency-parser segmenter instead of regex.
              Needs: python -m spacy download en_core_web_sm
"""

from __future__ import annotations

import asyncio
import json
import sys

from techathon.intent.classifier import IntentClassifier


def _print(result) -> None:
    print(json.dumps(result.model_dump(mode="json"), indent=2))


async def _run(prompts, classifier, use_judge: bool) -> None:
    for prompt in prompts:
        if not prompt:
            continue
        if classifier._llm_pipeline_available():
            result = await classifier.classify_async(prompt)
        else:
            result = classifier.classify(prompt)
            if result.used_fallback:
                print(
                    "[classifier] FALLBACK MODE: using regex segmenter + embedder-only.",
                    file=sys.stderr,
                )
        _print(result)

        if result.needs_clarification:
            print(f"\n>>> {result.clarification_question}")
            answer = input("Your answer: ").strip()
            result = await classifier.refine_async(result, answer)
            print("\nAfter refinement:")
            _print(result)
        elif use_judge:
            # No clarification needed, but the judge may still want to relabel
            # short context-dependent clauses (e.g. "analyse it") that the
            # embedder scored confidently on the wrong domain.
            judged = await classifier.refine_async(result)
            if any(
                a.domain != b.domain or a.confidence != b.confidence
                for a, b in zip(result.intents, judged.intents)
            ):
                print("\nAfter judge pass:")
                _print(judged)
                result = judged
        print("-" * 60)


def main() -> None:
    args = sys.argv[1:]
    use_judge = "--judge" in args
    use_spacy = "--spacy" in args
    prompt_parts = [a for a in args if not a.startswith("--")]

    print("Loading sentence-transformers model... (first run downloads ~80MB)")

    judge = None
    if use_judge:
        # Imported here so users not running with --judge don't need httpx-only paths.
        from techathon.intent.judge import LowConfidenceJudge
        judge = LowConfidenceJudge()
        print("LLM judge: ENABLED (LowConfidenceJudge -> LeoAgentClient)")

    classifier = IntentClassifier(
        log_decisions=False,                  # silence per-call JSON to stderr in CLI
        segmenter="spacy" if use_spacy else None,
        judge=judge,
    )
    _ = classifier.embedder.model             # force-load now so the prompt loop is snappy
    print("Ready.\n")

    if prompt_parts:
        prompts = [" ".join(prompt_parts)]
    else:
        print("Type a prompt (blank line to quit):")
        prompts = iter(lambda: input("> ").strip(), "")

    asyncio.run(_run(prompts, classifier, use_judge))


if __name__ == "__main__":
    main()
