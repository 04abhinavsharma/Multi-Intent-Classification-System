"""Merger — Phase 4 of the Intent Router.

The Merger sits at the end of the pipeline:

    Classifier  ->  Planner  ->  Dispatcher  ->  [ MERGER ]

Its job: receive a ``DispatchResult`` (all per-node agent outputs) plus the
user's original request, and synthesise them into a single coherent
``final_answer`` string via one Leo LLM call.

Short-circuit: when only one agent ran (trivial plan), the Merger returns its
output directly with zero LLM cost — parallel to the Planner's single-intent
short-circuit.

Fallback: if the synthesis LLM call fails for any reason, the Merger gracefully
degrades by concatenating all agent outputs under labelled headers and sets
``MergeResult.is_fallback = True``, so callers can detect the degraded path.

Mock mode: pass any ``ScriptedLLM({"answer": "..."})`` to the constructor.
No API credentials needed in tests.

See ``docs/leo-api.md`` for the bearer-token / rate-limit contract this client
inherits via the process-wide ``_LeoTokenManager`` and ``_LeoRateLimiter``.
"""

from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING

from pydantic import BaseModel

from techathon.llm import LLMClient, LeoAgentClient
from techathon.schemas import DispatchResult, MergeResult, Plan

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Agent ID — read from env at import time; placeholder as default.
# Set LEO_MERGER_AGENT_ID in .env when a real Leo orchestration is provisioned.
# ---------------------------------------------------------------------------

_MERGER_AGENT_ID: str = os.environ.get("LEO_MERGER_AGENT_ID", "<MERGER_AGENT_ID>")


class MergerError(Exception):
    """Raised internally when synthesis fails. Caught by ``merge()`` for fallback."""


class MergerOutput(BaseModel):
    """Internal schema every merger LLM response must satisfy.

    Configure the Leo platform agent's output schema to return
    ``{"answer": "<synthesized response text>"}``; Python re-validates so a
    misconfigured agent triggers the fallback path instead of corrupting state.
    """

    answer: str


class Merger:
    """Synthesises all dispatcher outputs into a single ``MergeResult``.

    Args:
        llm: any ``LLMClient`` — ``LeoAgentClient`` in production,
            ``ScriptedLLM({"answer": "..."})`` in tests.
        log_decisions: emit a structured JSON log line after each merge.

    Example (production)::

        merger = Merger(LeoAgentClient(agent_id=os.environ["LEO_MERGER_AGENT_ID"]))
        result = await merger.merge(dispatch_result, original_prompt, plan=plan)

    Example (mock / tests)::

        merger = Merger(ScriptedLLM({"answer": "synthesized answer"}))
        result = await merger.merge(dispatch_result, "user request")
        assert result.final_answer == "synthesized answer"
    """

    def __init__(self, llm: LLMClient, *, log_decisions: bool = True) -> None:
        self._llm = llm
        self._log = log_decisions

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def merge(
        self,
        dispatch_result: DispatchResult,
        original_prompt: str,
        *,
        plan: Plan | None = None,
    ) -> MergeResult:
        """Synthesise all agent outputs into a single final answer.

        Control flow:
          1. Guard: empty ``task_outputs`` → ``ValueError`` (programming error).
          2. Trivial: exactly one output → return directly, zero LLM calls.
          3. Synthesis: build JSON message → call LLM → validate ``MergerOutput``.
          4. Fallback: any exception in step 3 → concatenate outputs verbatim.

        Args:
            dispatch_result: output of ``Dispatcher.dispatch()``.
            original_prompt: the user's refined prompt (forwarded in the JSON message).
            plan: optional ``Plan`` — when provided, the DAG structure is included in
                the JSON message so the Leo merger agent can identify leaf nodes.

        Returns:
            ``MergeResult`` with ``final_answer``, ``is_trivial``, ``is_fallback``,
            and ``trace_id`` forwarded from ``dispatch_result``.
        """
        if not dispatch_result.task_outputs:
            raise ValueError(
                "merge() called with empty task_outputs — "
                "the Dispatcher must complete at least one node before merging."
            )

        if self._is_trivial(dispatch_result):
            result = self._trivial_merge(dispatch_result)
        else:
            payload: dict = {
                "user_request": original_prompt,
                "task_outputs": dispatch_result.task_outputs,
            }
            if plan:
                payload["dag"] = [
                    {"id": n.id, "agent": n.agent, "task": n.task, "deps": n.deps}
                    for n in plan.nodes
                ]
            message = json.dumps(payload, ensure_ascii=False)
            try:
                answer = await self._synthesize(message)
                result = MergeResult(
                    final_answer=answer,
                    is_trivial=False,
                    trace_id=dispatch_result.trace_id,
                )
            except Exception as exc:
                print(
                    f"[merger] synthesis failed ({exc!r}), using concatenation fallback",
                    file=sys.stderr,
                )
                result = MergeResult(
                    final_answer=self._fallback_answer(dispatch_result, plan),
                    is_trivial=False,
                    is_fallback=True,
                    trace_id=dispatch_result.trace_id,
                )

        if self._log:
            from techathon.instrumentation import log_merger
            log_merger(result, trace_id=dispatch_result.trace_id)

        return result

    # ------------------------------------------------------------------
    # Trivial path
    # ------------------------------------------------------------------

    @staticmethod
    def _is_trivial(dispatch_result: DispatchResult) -> bool:
        return len(dispatch_result.task_outputs) == 1

    @staticmethod
    def _trivial_merge(dispatch_result: DispatchResult) -> MergeResult:
        output = next(iter(dispatch_result.task_outputs.values()))
        return MergeResult(
            final_answer=output,
            is_trivial=True,
            trace_id=dispatch_result.trace_id,
        )

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    async def _synthesize(self, prompt: str) -> str:
        """POST to the merger LLM and return the answer string.

        Raises ``MergerError`` on validation failure so ``merge()`` can catch
        it and activate the fallback path.
        """
        try:
            raw = await self._llm.structured(prompt, MergerOutput.model_json_schema())
            return MergerOutput.model_validate(raw).answer
        except Exception as exc:
            raise MergerError(f"synthesis LLM call failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Fallback: concatenate raw outputs
    # ------------------------------------------------------------------

    @staticmethod
    def _fallback_answer(dispatch_result: DispatchResult, plan: Plan | None) -> str:
        """Last-resort: join all outputs under labelled headers."""
        node_map = {n.id: n for n in plan.nodes} if plan else {}
        parts: list[str] = []
        for node_id, output in dispatch_result.task_outputs.items():
            node = node_map.get(node_id)
            header = f"[{node_id}]" if node is None else f"[{node_id} – {node.agent}]"
            parts.append(f"{header}\n{output}")
        return "\n\n".join(parts)
