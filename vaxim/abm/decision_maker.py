"""Extension points for future individual decision models.

The functions intentionally return neutral placeholder probabilities.  They
receive the live :class:`vaxim.abm.Agent`, including its demographic, mobility,
and disease attributes, so future policies can use the same stable interface.
"""
from __future__ import annotations

from .model import Agent


def shelter_in_place(agent: Agent) -> float:
    """Return this agent's placeholder probability of sheltering in place."""
    del agent
    return 0.5


def vaccinate(agent: Agent) -> float:
    """Return this agent's placeholder probability of accepting vaccination."""
    del agent
    return 0.5
