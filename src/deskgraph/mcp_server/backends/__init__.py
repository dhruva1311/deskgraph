"""In-memory stand-ins for the systems a real service desk would call."""

from deskgraph.mcp_server.backends.systems import (
    AssetRegistry,
    HRDirectory,
    LicenceCatalogue,
    TicketSystem,
)

__all__ = ["AssetRegistry", "HRDirectory", "LicenceCatalogue", "TicketSystem"]
