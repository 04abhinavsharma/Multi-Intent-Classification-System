"""Abstract agent contract.

In production, the specialist "agents" are Leo orchestrations invoked by the
``Dispatcher`` through ``LeoAgentClient`` (keyed by ``agent`` name → env-var
UUID). This module provides the uniform interface any *Python-native* agent
must satisfy, plus the registry hook that powers the dynamic-registration
stretch goal (add an agent without editing the router).

The Planner never imports concrete agent classes — it only reads ``name`` and
``description`` (via ``AgentSpec`` or the registry), so a newly registered
agent is routable with zero changes to the classifier or planner.
"""

from __future__ import annotations

import abc


class Agent(abc.ABC):
    """Uniform interface every specialist agent implements.

    Subclasses set ``name`` (must match the agent identifier used in
    ``DOMAIN_TO_AGENT`` / the Dispatcher's agent-id map) and ``description``
    (one sentence, injected into the Planner's decomposition prompt).
    """

    name: str
    description: str

    @abc.abstractmethod
    async def handle(self, task: str, context: dict) -> str:
        """Execute a single self-contained subtask.

        Args:
            task: the subtask text. ``{{tN.output}}`` tokens are already
                substituted with upstream results by the Dispatcher.
            context: optional shared state (e.g. uploaded documents, db handles).

        Returns:
            A plain-text result string — the same shape the Merger consumes
            via ``DispatchResult.task_outputs``.
        """
        raise NotImplementedError
