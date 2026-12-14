"""Everything a phase needs, assembled once per agent.

Written as an explicit constructor rather than a dataclass with `None`
defaults: the attributes are not optional once construction finishes, and
typing them as optional would push a `None` check into every node for a state
that cannot occur.
"""

from __future__ import annotations

from datetime import date

from deskgraph.agent.policy_engine import PolicyEngine
from deskgraph.agent.scaffold import ArchetypeRegistry
from deskgraph.agent.tool_client import InProcessToolClient, ToolClient
from deskgraph.config import EVAL_ASOF, Settings
from deskgraph.llm.base import LLMBackend
from deskgraph.llm.registry import get_backend
from deskgraph.ontology.graph import ServiceDeskOntology, load_ontology
from deskgraph.rag.index import PolicyIndex


class AgentDeps:
    """Collaborators shared by every phase of one agent."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm: LLMBackend | None = None,
        tools: ToolClient | None = None,
        index: PolicyIndex | None = None,
        ontology: ServiceDeskOntology | None = None,
        engine: PolicyEngine | None = None,
        archetypes: ArchetypeRegistry | None = None,
        asof: date = EVAL_ASOF,
    ) -> None:
        self.settings: Settings = settings or Settings()
        self.llm: LLMBackend = llm or get_backend(self.settings)
        self.tools: ToolClient = tools or InProcessToolClient(settings=self.settings)
        self.ontology: ServiceDeskOntology = ontology or load_ontology()
        self.engine: PolicyEngine = engine or PolicyEngine(self.ontology)
        self.archetypes: ArchetypeRegistry = archetypes or ArchetypeRegistry()
        self.asof: date = asof

        if index is None:
            index = PolicyIndex(settings=self.settings)
            index.build()
        self.index: PolicyIndex = index

    def close(self) -> None:
        self.tools.close()
