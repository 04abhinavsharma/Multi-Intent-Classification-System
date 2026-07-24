"""Dispatcher — Phase 3 of the Intent Router.

The Dispatcher sits between the Planner and the Merger:

    Classifier  ->  Planner  ->  [ DISPATCHER ]  ->  Merger

Its job: execute a validated ``Plan`` wave-by-wave, building a structured JSON
payload for each node and handing it to the matching Leo subagent.

Agent IDs are read from env vars at import time; the defaults are angle-bracket
placeholders that keep mock mode and tests working without any real credentials.
When an orchestration is provisioned on the Leo platform, set the corresponding
env var (e.g. ``LEO_DATA_QUERY_AGENT_ID=<real-uuid>``) — no code changes needed.

Mock mode: pass ``clients={"agent_name": ScriptedLLM(...), ...}`` to the
constructor to override specific (or all) agents without touching env vars.
Unknown agent names fall back to the "general" client automatically.

See ``docs/leo-api.md`` for the fan-out pattern, rate-limit contract, and
the ``AgentOutput`` schema that every Leo dispatcher agent must satisfy.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING

from pydantic import BaseModel

from techathon.graph.langgraph_scripts import LangGraphAgentClient
from techathon.llm import LLMClient
from techathon.planner import execution_waves
from techathon.schemas import DispatchResult, Plan, PlanNode

if TYPE_CHECKING:
    pass


# Canonical runtime agent slugs supported by the local LangGraph scripts.
_AGENT_NAMES: set[str] = {
    "data_query",
    "doc_qa",
    "web_retrieval",
    "code",
    "compute_reason",
    "content_gen",
    "general",
}


class DispatcherError(Exception):
    """Raised when a node fails to execute (agent error or bad response)."""


def _format_node_error(exc: BaseException) -> str:
    """Human-readable cause when ``str(exc)`` is empty (common for httpx timeouts)."""
    msg = str(exc).strip()
    if msg:
        return f"{type(exc).__name__}: {msg}"
    return type(exc).__name__


class AgentOutput(BaseModel):
    """Minimal output schema every Leo dispatcher agent must satisfy.

    The Leo platform enforces this via the agent's configured output schema.
    Python re-validates so a misconfigured agent can't silently corrupt the
    pipeline.

    ``output`` is the plain text the Merger reads. When wiring up a real Leo
    orchestration, configure its output schema to return
    ``{"output": "<agent response text>"}`` and the rest flows automatically.
    """

    output: str


class Dispatcher:
    """Executes a ``Plan`` wave-by-wave and returns a ``DispatchResult``.

    Args:
        clients: Optional dict mapping agent name → ``LLMClient``. Any name
            present here overrides the corresponding ``LeoAgentClient``. Names
            absent from this dict fall back to the "general" client. Pass
            ``ScriptedLLM`` stubs here in tests — no API credentials needed.
        log_decisions: Emit a structured JSON log line after dispatch completes.

    Example (production, no override)::

        dispatcher = Dispatcher()
        result = await dispatcher.dispatch(plan)

    Example (mock / tests)::

        dispatcher = Dispatcher(clients={
            "data_query":    ScriptedLLM({"output": "album list"}),
            "web_retrieval": ScriptedLLM({"output": "reviews text"}),
            "doc_qa":        ScriptedLLM({"output": "summary"}),
        })
        result = await dispatcher.dispatch(plan)
    """

    FALLBACK_AGENT = "general"

    def __init__(
        self,
        clients: dict[str, LLMClient] | None = None,
        *,
        log_decisions: bool = True,
    ) -> None:
        self._overrides: dict[str, LLMClient] = clients or {}
        self._local_clients: dict[str, LangGraphAgentClient] = {}  # lazily built, cached
        self._log = log_decisions

    # ------------------------------------------------------------------
    # Client resolution
    # ------------------------------------------------------------------

    def _get_client(self, agent_name: str) -> LLMClient:
        """Resolve the LLMClient for a given agent name.

        Resolution order:
          1. Explicit constructor override.
          2. Cached local ``LangGraphAgentClient`` for the agent.
          3. Unknown name → recurse to "general" fallback.

        Local LangGraph clients are built lazily and remain fully offline.
        """
        if agent_name in self._overrides:
            return self._overrides[agent_name]

        if agent_name not in _AGENT_NAMES:
            return self._get_client(self.FALLBACK_AGENT)

        if agent_name not in self._local_clients:
            self._local_clients[agent_name] = LangGraphAgentClient(agent_name)
        return self._local_clients[agent_name]

    # ------------------------------------------------------------------
    # Node execution
    # ------------------------------------------------------------------

    async def _execute_node(
        self,
        node: PlanNode,
        task_outputs: dict[str, str],
    ) -> tuple[str, str]:
        """Execute one node; return ``(node_id, output_string)``.

        Builds a structured JSON payload for the Leo specialized agent:
          - ``task``: the Planner-authored instruction (unchanged, may contain
            ``{{tN.output}}`` references as semantic labels)
          - ``upstream_outputs``: resolved dep outputs keyed by node ID
            (omitted for root nodes with no deps)

        The Leo agent's system prompt is responsible for reading
        ``upstream_outputs`` and fulfilling the task with that context.

        Any exception (validation error, network error, etc.) is wrapped in
        ``DispatcherError`` so the caller sees a typed failure, not a raw
        ``httpx.HTTPStatusError`` or ``ValidationError``.
        """
        payload: dict = {"task": node.task}
        if node.deps:
            payload["upstream_outputs"] = {
                dep_id: task_outputs[dep_id]
                for dep_id in node.deps
                if dep_id in task_outputs
            }
        message = json.dumps(payload, ensure_ascii=False)
        client = self._get_client(node.agent)
        try:
            raw = await client.structured(message, {})
            agent_out = AgentOutput.model_validate(raw)
        except Exception as exc:
            cause = _format_node_error(exc)
            print(
                f"[dispatcher] node {node.id!r} agent={node.agent!r} failed: {cause}",
                file=sys.stderr,
            )
            raise DispatcherError(
                f"Node {node.id!r} (agent={node.agent!r}) failed: {cause}"
            ) from exc
        return node.id, agent_out.output

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def dispatch(self, plan: Plan) -> DispatchResult:
        """Execute the plan and return a ``DispatchResult`` with all outputs.

        Execution model:
          - ``execution_waves(plan)`` gives topologically-sorted batches.
          - Within each wave, all nodes run concurrently via ``asyncio.gather``.
          - Between waves, completed outputs are passed as ``upstream_outputs`` in
            the JSON payload sent to dependent nodes.
          - Any node failure raises ``DispatcherError`` and stops the pipeline.

        Args:
            plan: a ``Plan`` from the Planner (guaranteed acyclic + schema-valid).

        Returns:
            ``DispatchResult`` with ``task_outputs`` keyed by node id and
            ``trace_id`` forwarded from the plan.
        """
        node_map: dict[str, PlanNode] = {n.id: n for n in plan.nodes}
        task_outputs: dict[str, str] = {}

        for wave_ids in execution_waves(plan):
            wave_nodes = [node_map[nid] for nid in wave_ids]
            pairs = await asyncio.gather(
                *[self._execute_node(node, task_outputs) for node in wave_nodes]
            )
            for node_id, output in pairs:
                task_outputs[node_id] = output

        result = DispatchResult(
            task_outputs=task_outputs,
            trace_id=plan.trace_id,
        )

        if self._log:
            from techathon.instrumentation import log_dispatch
            log_dispatch(result, plan=plan, trace_id=plan.trace_id)

        return result

    async def dispatch_wave(
        self,
        plan: Plan,
        wave_index: int,
        task_outputs: dict[str, str] | None = None,
    ) -> tuple[dict[str, str], bool]:
        """Execute a single execution wave and return updated task outputs.

        Used by the frontend for live per-wave dispatch progress. ``wave_index``
        is zero-based over ``execution_waves(plan)``.
        """
        waves = execution_waves(plan)
        if wave_index < 0 or wave_index >= len(waves):
            raise DispatcherError(
                f"wave_index {wave_index} out of range (0..{len(waves) - 1})"
            )

        node_map: dict[str, PlanNode] = {n.id: n for n in plan.nodes}
        outputs = dict(task_outputs or {})
        wave_nodes = [node_map[nid] for nid in waves[wave_index]]
        results = await asyncio.gather(
            *[self._execute_node(node, outputs) for node in wave_nodes],
            return_exceptions=True,
        )
        errors: list[str] = []
        for node, result in zip(wave_nodes, results, strict=True):
            if isinstance(result, BaseException):
                errors.append(
                    f"{node.id!r} (agent={node.agent!r}): {_format_node_error(result)}"
                )
                continue
            node_id, output = result
            outputs[node_id] = output
        if errors:
            raise DispatcherError("; ".join(errors))

        done = wave_index >= len(waves) - 1
        return outputs, done
