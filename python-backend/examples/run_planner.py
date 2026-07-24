"""CLI demo for the Classifier → Planner pipeline.

Usage:
    python examples/run_planner.py                         # mock mode (no API key)
    python examples/run_planner.py --live                  # live Leo agent
    python examples/run_planner.py "your prompt here"      # custom prompt, mock mode
    python examples/run_planner.py --live "your prompt"    # custom prompt, live mode

In mock mode a ScriptedLLM returns a pre-baked 3-node plan for multi-intent prompts
so you can see the full pipeline without spending API credits.

Live mode requires LEO_SUBSCRIPTION_KEY and LEO_PLANNER_AGENT_ID in the environment
(or .env file). Set LEO_PLANNER_AGENT_ID to the UUID of the planner agent on Leo.
In live mode this script also enables the classifier's LLM judge
(LEO_JUDGE_AGENT_ID) before planning.

Live-mode clarification policy:
    - if classify flags clarification, prompt for user input and run the full
      post-clarification hybrid pipeline (LLM re-segment + re-classify)
    - otherwise run an optional judge-only refine pass before planning
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from techathon.intent import IntentClassifier
from techathon.llm import ScriptedLLM
from techathon.planner import Planner, execution_waves

MOCK_PLAN = {
    "nodes": [
        {
            "id": "t1",
            "agent": "data_query",
            "task": "find the top 3 best-selling albums of 2024",
            "deps": [],
            "complexity": "low",
        },
        {
            "id": "t2",
            "agent": "web_retrieval",
            "task": "search for recent reviews of {{t1.output}}",
            "deps": ["t1"],
            "complexity": "medium",
        },
        {
            "id": "t3",
            "agent": "doc_qa",
            "task": "summarize the review findings: {{t2.output}}",
            "deps": ["t2"],
            "complexity": "medium",
        },
    ]
}

DEFAULT_PROMPTS = [
    "write a quicksort implementation in Python",
    "fetch the latest NVDA price and summarise today's earnings call",
    "find our top 3 albums, search web reviews, and summarize them",
    "Pull last month's revenue by region from the database and find the latest news about our top competitor",
    "Summarise the attached contract and write me a professional email declining the terms",
    "How many users signed up last week, and what does the market say about our industry this quarter?",
    "Find our top 3 customers by revenue, then search for recent news about each of them",
    "Pull the last 10 support tickets from the database, then summarise the most common complaint themes",
    "Search for the latest research papers on transformer attention mechanisms, then write a 2-paragraph summary I can share with my team"
]


def _fmt_plan(plan, waves):
    lines = [
        f"  is_trivial : {plan.is_trivial}",
        f"  node count : {len(plan.nodes)}",
        f"  waves      : {waves}",
        "  nodes:",
    ]
    for n in plan.nodes:
        lines.append(f"    [{n.id}] agent={n.agent!r:20s} deps={n.deps}  complexity={n.complexity}")
        lines.append(f"         task: {n.task[:90]}")
    return "\n".join(lines)


async def main(args: list[str]) -> None:
    live = "--live" in args
    custom_prompts = [a for a in args if not a.startswith("--")]
    prompts = custom_prompts if custom_prompts else DEFAULT_PROMPTS

    print(f"Mode: {'LIVE (Leo agent)' if live else 'MOCK (ScriptedLLM)'}\n")

    if live:
        from techathon.llm import LeoAgentClient
        from techathon.intent.judge import LowConfidenceJudge

        clf = IntentClassifier(log_decisions=False, judge=LowConfidenceJudge())
        planner_agent_id = os.environ.get("LEO_PLANNER_AGENT_ID", "<PLANNER_AGENT_ID>")
        llm = LeoAgentClient(agent_id=planner_agent_id, label="planner")
    else:
        clf = IntentClassifier(log_decisions=False)
        llm = ScriptedLLM(MOCK_PLAN, label="planner")

    planner = Planner(llm, log_decisions=False)

    for prompt in prompts:
        print(f"Prompt : {prompt!r}")
        result = await clf.classify_async(prompt)
        print(f"Intents: {[(i.domain.value, f'{i.confidence:.0%}') for i in result.intents]}")

        if result.needs_clarification:
            print(f"\n>>> {result.clarification_question}")
            answer = input("Your answer: ").strip()
            result = await clf.refine_async(result, answer)
            print("After post-clarification:")
            print(f"Intents: {[(i.domain.value, f'{i.confidence:.0%}') for i in result.intents]}")
        elif live:
            judged = await clf.refine_async(result)
            if any(
                a.domain != b.domain or a.confidence != b.confidence
                for a, b in zip(result.intents, judged.intents)
            ):
                print("After judge pass:")
                print(f"Intents: {[(i.domain.value, f'{i.confidence:.0%}') for i in judged.intents]}")
            result = judged
        elif result.used_fallback:
            print(
                "[classifier] FALLBACK MODE: using regex segmenter + embedder-only.",
                file=sys.stderr,
            )

        plan = await planner.plan(result)
        waves = execution_waves(plan)

        print(_fmt_plan(plan, waves))
        print()

    if not live:
        print(f"(ScriptedLLM called {llm.calls} time(s) — "
              f"trivial prompts hit the short-circuit path with 0 calls)")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))