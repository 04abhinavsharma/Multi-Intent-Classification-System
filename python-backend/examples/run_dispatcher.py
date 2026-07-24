"""CLI demo for the Classifier → Planner → Dispatcher pipeline.

Usage:
    python examples/run_dispatcher.py                       # mock mode (no API key)
    python examples/run_dispatcher.py "your prompt here"    # custom prompt, mock mode
    python examples/run_dispatcher.py --live "your prompt"  # live Leo agents

In mock mode every agent is stubbed with ScriptedLLM so you can see the full
three-stage pipeline (classify → plan → dispatch) without any API credentials.

Live mode requires:
  - LEO_SUBSCRIPTION_KEY
  - LEO_PLANNER_AGENT_ID
  - LEO_DATA_QUERY_AGENT_ID, LEO_DOC_QA_AGENT_ID, LEO_WEB_RETRIEVAL_AGENT_ID,
    LEO_CODE_AGENT_ID, LEO_COMPUTE_REASON_AGENT_ID, LEO_CONTENT_GEN_AGENT_ID,
    LEO_GENERAL_AGENT_ID

Set these in .env (see .env.example). Unset agent IDs remain as placeholders
and will error when that agent is actually invoked.
"""

from __future__ import annotations

import asyncio
import os
import sys

from techathon.dispatcher import Dispatcher
from techathon.intent import IntentClassifier
from techathon.llm import LeoAgentClient, ScriptedLLM
from techathon.planner import Planner, execution_waves
from techathon.schemas import DispatchResult

# ---------------------------------------------------------------------------
# Mock responses — used in mock mode so there are no API calls
# ---------------------------------------------------------------------------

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

MOCK_AGENT_OUTPUTS = {
    "data_query":    {"output": "1. Taylor Swift – TTPD  2. Beyoncé – Cowboy Carter  3. Sabrina Carpenter – Short n Sweet"},
    "web_retrieval": {"output": "TTPD: 9/10 Pitchfork. Cowboy Carter: praised for genre fusion. Carpenter: breakout pop hit."},
    "doc_qa":        {"output": "2024 pop dominated: Taylor Swift's TTPD led album sales, followed by Beyoncé's genre-bending Cowboy Carter and Sabrina Carpenter's pop debut."},
    "code":          {"output": "def quicksort(lst):\n    if len(lst) <= 1: return lst\n    pivot = lst[0]\n    return quicksort([x for x in lst[1:] if x <= pivot]) + [pivot] + quicksort([x for x in lst[1:] if x > pivot])"},
    "general":       {"output": "I've handled your request."},
}

DEFAULT_PROMPTS = [
    "write a quicksort implementation in Python",
    "fetch the latest NVDA price and summarise today's earnings call",
    "find our top 3 albums, search web reviews, and summarize them",
]


def _fmt_result(result: DispatchResult) -> str:
    lines = [f"  trace_id : {result.trace_id or '(none)'}"]
    for node_id, output in result.task_outputs.items():
        preview = output[:100] + ("..." if len(output) > 100 else "")
        lines.append(f"  [{node_id}] {preview}")
    return "\n".join(lines)


async def main(args: list[str]) -> None:
    live = "--live" in args
    custom_prompts = [a for a in args if not a.startswith("--")]
    prompts = custom_prompts if custom_prompts else DEFAULT_PROMPTS

    print(f"Mode: {'LIVE (Leo agents)' if live else 'MOCK (ScriptedLLM)'}\n")

    clf = IntentClassifier(log_decisions=False)

    if live:
        planner_agent_id = os.environ.get("LEO_PLANNER_AGENT_ID", "<PLANNER_AGENT_ID>")
        planner_llm = LeoAgentClient(agent_id=planner_agent_id, label="planner")
        dispatcher = Dispatcher(log_decisions=True)
    else:
        planner_llm = ScriptedLLM(MOCK_PLAN, label="planner")
        dispatcher = Dispatcher(
            clients={name: ScriptedLLM(resp, label=name) for name, resp in MOCK_AGENT_OUTPUTS.items()},
            log_decisions=False,
        )

    planner = Planner(planner_llm, log_decisions=False)

    for prompt in prompts:
        print(f"Prompt : {prompt!r}")
        classification = await clf.classify_async(prompt)
        print(f"Intents: {[(i.domain.value, f'{i.confidence:.0%}') for i in classification.intents]}")

        plan = await planner.plan(classification)
        waves = execution_waves(plan)
        print(f"Plan   : trivial={plan.is_trivial}, {len(plan.nodes)} node(s), waves={waves}")

        result = await dispatcher.dispatch(plan)
        print("Result :")
        print(_fmt_result(result))
        print()

    if not live:
        print("(All agents used ScriptedLLM — zero network calls made)")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
