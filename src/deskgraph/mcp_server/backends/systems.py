"""Fake enterprise systems, loaded from the JSON seed files.

These stand in for an HRIS, an asset registry, a procurement catalogue and a
ticketing system. They are deliberately dumb: no retry, no auth, no error
shaping. Everything that makes a call survivable lives one layer up in
`toolset.py`, which is where a real integration would put it too, because the
system on the far side is not yours to change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deskgraph.config import DATA_DIR
from deskgraph.mcp_server.reliability import FaultInjector, NotFoundError

SEED_DIR = DATA_DIR / "seed"


def _load(name: str) -> dict[str, Any]:
    with (SEED_DIR / name).open(encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


@dataclass
class _Base:
    faults: FaultInjector = field(default_factory=FaultInjector)

    def _guard(self, tool: str) -> None:
        self.faults.maybe_fail(tool)


@dataclass
class HRDirectory(_Base):
    path: Path = SEED_DIR / "hr_directory.json"
    _rows: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._rows = {r["employee_id"]: r for r in _load(self.path.name)["employees"]}

    def get_employee(self, employee_id: str) -> dict[str, Any]:
        self._guard("hr_directory.get_employee")
        row = self._rows.get(employee_id)
        if row is None:
            raise NotFoundError(f"employee {employee_id}")
        return dict(row)

    def __len__(self) -> int:
        return len(self._rows)


@dataclass
class AssetRegistry(_Base):
    path: Path = SEED_DIR / "asset_registry.json"
    _rows: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rows = list(_load(self.path.name)["assets"])

    def get_devices(
        self, employee_id: str, *, device_class: str | None = None, include_inactive: bool = False
    ) -> list[dict[str, Any]]:
        """Assets held by one employee.

        Inactive assets are excluded by default. A retired laptop still sitting
        in the registry must not be offered up as the device a refresh request
        is about, and must not count against a peripheral cap.
        """
        self._guard("asset_registry.get_devices")
        out = [r for r in self._rows if r["owner_id"] == employee_id]
        if device_class:
            out = [r for r in out if r["device_class"] == device_class]
        if not include_inactive:
            out = [r for r in out if r["status"] == "active"]
        return [dict(r) for r in out]

    def get_device(self, asset_id: str) -> dict[str, Any]:
        self._guard("asset_registry.get_device")
        for r in self._rows:
            if r["asset_id"] == asset_id:
                return dict(r)
        raise NotFoundError(f"asset {asset_id}")

    def __len__(self) -> int:
        return len(self._rows)


@dataclass
class LicenceCatalogue(_Base):
    path: Path = SEED_DIR / "licence_catalogue.json"
    _rows: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._rows = {r["name"].lower(): r for r in _load(self.path.name)["licences"]}

    def lookup(self, name: str) -> dict[str, Any]:
        """Catalogue entry for a piece of software.

        A miss is a legitimate, meaningful answer here rather than an error:
        software outside the catalogue is referred to security, so the tool
        returns a synthetic entry flagged `approved_catalogue: false` instead
        of raising. Raising would make an ordinary business case look like an
        integration failure in the eval report.
        """
        self._guard("licence_catalogue.lookup")
        key = name.strip().lower()
        row = self._rows.get(key)
        if row is None:
            for cand, value in self._rows.items():
                if key and (key in cand or cand in key):
                    row = value
                    break
        if row is None:
            return {
                "name": name,
                "annual_cost_inr": 0,
                "security_review_required": True,
                "approved_catalogue": False,
            }
        return dict(row)

    def __len__(self) -> int:
        return len(self._rows)


@dataclass
class TicketSystem(_Base):
    _updates: list[dict[str, Any]] = field(default_factory=list)

    def update_ticket(self, ticket_id: str, status: str, note: str) -> dict[str, Any]:
        self._guard("ticket_system.update_ticket")
        record = {"ticket_id": ticket_id, "status": status, "note": note}
        self._updates.append(record)
        return {"ok": True, **record}

    @property
    def updates(self) -> list[dict[str, Any]]:
        return list(self._updates)
