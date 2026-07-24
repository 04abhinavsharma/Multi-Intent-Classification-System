"""Agent registry — dynamic registration without touching the router.

Stretch goal: add a new specialist agent by decorating its class with
``@register_agent``. The router/planner only ever iterate this registry's
names and descriptions, so registration alone makes the agent routable.

Example::

    from techathon.agents import Agent, register_agent

    @register_agent
    class EchoAgent(Agent):
        name = "echo"
        description = "echoes the task back verbatim"
        async def handle(self, task: str, context: dict) -> str:
            return task
"""

from __future__ import annotations

from techathon.agents.base import Agent

# Maps agent name → live instance. Populated by @register_agent.
AGENT_REGISTRY: dict[str, Agent] = {}


def register_agent(cls: type[Agent]) -> type[Agent]:
    """Class decorator: instantiate the agent and add it to ``AGENT_REGISTRY``.

    Returns the class unchanged so it can still be imported/used directly.
    Raises ``ValueError`` on a duplicate ``name`` to catch accidental clobbering.
    """
    instance = cls()
    if instance.name in AGENT_REGISTRY:
        raise ValueError(f"agent name {instance.name!r} is already registered")
    AGENT_REGISTRY[instance.name] = instance
    return cls
