"""Shared fixtures.

Tests use the hashing embedder and the numpy store by default. Retrieval
quality is measured by the probe set in `experiments/`, not here, and making
every unit test download a transformer would trade minutes of CI time for no
extra signal. The tests that do care about real retrieval say so.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from deskgraph.agent.deps import AgentDeps
from deskgraph.agent.graph import ServiceDeskAgent
from deskgraph.agent.tool_client import InProcessToolClient
from deskgraph.config import Settings
from deskgraph.mcp_server.reliability import FaultInjector
from deskgraph.mcp_server.toolset import ToolSet
from deskgraph.ontology.graph import ServiceDeskOntology
from deskgraph.rag.embeddings import HashingEmbedder
from deskgraph.rag.index import PolicyIndex
from deskgraph.rag.store import NumpyStore
from deskgraph.types import Ticket


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="session")
def ontology() -> ServiceDeskOntology:
    return ServiceDeskOntology()


@pytest.fixture(scope="session")
def fast_index(settings: Settings) -> PolicyIndex:
    index = PolicyIndex(settings=settings, embedder=HashingEmbedder(), store=NumpyStore())
    index.build()
    return index


@pytest.fixture
def toolset(settings: Settings) -> ToolSet:
    return ToolSet(settings=settings)


@pytest.fixture
def make_agent(settings: Settings, fast_index: PolicyIndex):  # noqa: ANN201
    created: list[ServiceDeskAgent] = []

    def factory(faults: dict[str, int] | None = None) -> ServiceDeskAgent:
        tools = InProcessToolClient(
            toolset=ToolSet(settings=settings, faults=FaultInjector(fail_tools=faults or {})),
            settings=settings,
        )
        agent = ServiceDeskAgent(
            AgentDeps(settings=settings, index=fast_index, tools=tools)
        )
        created.append(agent)
        return agent

    yield factory
    for agent in created:
        agent.close()


@pytest.fixture
def ticket():  # noqa: ANN201
    def factory(
        employee_id: str, body: str, subject: str = "Request", tid: str = "T-TEST"
    ) -> Ticket:
        return Ticket(
            ticket_id=tid,
            employee_id=employee_id,
            subject=subject,
            body=body,
            submitted_at=datetime(2026, 12, 1, 9, 0, 0),
        )

    return factory
