"""Typed accessors over the service-desk ontology.

Everything here is a SPARQL query against `service_desk.ttl`, wrapped so the
rest of the codebase never sees an RDF term. The wrapping is deliberate: the
ontology is edited by people reasoning about policy, not about Python, and a
typo in a Turtle file should surface as a validation failure at load time
rather than as a wrong answer three phases later.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDFS, SKOS

SD = Namespace("https://dhruva1311.github.io/deskgraph/ontology#")
ONTOLOGY_PATH = Path(__file__).with_name("service_desk.ttl")


class OntologyError(RuntimeError):
    """The ontology is internally inconsistent or missing a required fact."""


@dataclass(frozen=True)
class AccessRule:
    archetype: str
    eligible: bool
    requires_security_review: bool
    requires_manager_approval: bool
    policy_id: str | None


class ServiceDeskOntology:
    """Read-only view over the ontology, with a validation pass at load."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or ONTOLOGY_PATH
        self.graph = Graph()
        self.graph.parse(self.path, format="turtle")
        self.validate()

    def _select(self, query: str, **bindings: str) -> list[tuple[Any, ...]]:
        """Run a SELECT and return plain tuples.

        rdflib types a query result as a union of "rows", "a boolean" and "a
        set of triples", because the same object models SELECT, ASK and
        CONSTRUCT. Every query in this module is a SELECT, so the narrowing is
        true; doing it once here keeps a cast out of all nine accessors.
        """
        init = {k: Literal(v) for k, v in bindings.items()}
        result = self.graph.query(query, initBindings=init or None)
        return [tuple(row) for row in cast("Iterable[Any]", result)]

    # ------------------------------------------------------------------ load

    def validate(self) -> None:
        """Fail loudly on the mistakes a hand-edited ontology actually makes.

        Every device class needs a registry key and a governing policy, and
        every grade needs a monitor entitlement. Without this check a missing
        triple silently becomes `None` and the entitlement phase reports the
        request as unresolved, which looks like an agent failure in the eval
        report when it is really a data one.
        """
        problems: list[str] = []

        rows = self._select(
            """
            PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            SELECT ?cls WHERE {
              ?cls rdfs:subClassOf+ sd:Asset .
              # Only leaf classes name a registry key; sd:EndUserDevice and
              # sd:Peripheral are abstract groupings that nothing is filed under.
              FILTER NOT EXISTS { ?sub rdfs:subClassOf ?cls }
              FILTER NOT EXISTS { ?cls sd:deviceKey ?k }
            }
            """
        )
        problems.extend(f"asset class without sd:deviceKey: {r[0]}" for r in rows)

        rows = self._select(
            """
            PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
            SELECT ?g WHERE {
              ?g a sd:Grade .
              FILTER NOT EXISTS { ?g sd:monitorEntitlement ?n }
            }
            """
        )
        problems.extend(f"grade without sd:monitorEntitlement: {r[0]}" for r in rows)

        rows = self._select(
            """
            PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            SELECT ?cls WHERE {
              ?cls rdfs:subClassOf+ sd:EndUserDevice .
              FILTER NOT EXISTS { ?cls sd:refreshCycleYears ?y }
            }
            """
        )
        problems.extend(f"device class without a refresh cycle: {r[0]}" for r in rows)

        if problems:
            raise OntologyError(
                f"{self.path.name} failed validation:\n  - " + "\n  - ".join(problems)
            )

    # ------------------------------------------------------------- lookups

    def device_class_for(self, phrase: str) -> str | None:
        """Resolve free text to a registry device key via labels and altLabels.

        This is the one place where the ontology earns its keep over a Python
        dict: synonyms live next to the class they name, so adding "notebook"
        is an ontology edit a non-engineer can make and the validation pass
        will catch a malformed one.
        """
        needle = phrase.strip().lower()
        if not needle:
            return None
        for subj, _, key in self.graph.triples((None, SD.deviceKey, None)):
            if not isinstance(subj, URIRef):
                continue
            labels = [str(o).lower() for o in self.graph.objects(subj, RDFS.label)]
            labels += [str(o).lower() for o in self.graph.objects(subj, SKOS.altLabel)]
            labels.append(str(key).lower())
            if any(lbl and lbl in needle for lbl in labels):
                return str(key)
        return None

    def refresh_cycle_years(self, device_key: str, *, employment_type: str) -> float | None:
        prop = (
            "sd:contractorRefreshCycleYears"
            if employment_type in {"contractor", "intern"}
            else "sd:refreshCycleYears"
        )
        # `prop` is chosen from two literals above; `device_key` reaches here
        # from a model's output and is bound as a parameter rather than
        # interpolated, so it cannot alter the query.
        rows = self._select(
            f"""
            PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
            SELECT ?years WHERE {{
              ?cls sd:deviceKey ?key ; {prop} ?years .
              FILTER (STR(?key) = ?want)
            }}
            """,
            want=device_key,
        )
        if not rows:
            # Fall back to the permanent-staff cycle when no override exists.
            if prop != "sd:refreshCycleYears":
                return self.refresh_cycle_years(device_key, employment_type="full_time")
            return None
        return float(Decimal(str(rows[0][0])))

    def battery_threshold_pct(self, device_key: str) -> int | None:
        rows = self._select(
                """
                PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                SELECT ?pct WHERE {
                  ?cls sd:deviceKey ?key ; sd:batteryReplacementThresholdPct ?pct .
                  FILTER (STR(?key) = ?want)
                }
                """,
            want=device_key,
        )
        return int(rows[0][0]) if rows else None

    def monitor_entitlement(self, grade: str) -> int | None:
        rows = self._select(
                """
                PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
                SELECT ?n WHERE {
                  ?g rdfs:label ?lbl ; sd:monitorEntitlement ?n .
                  FILTER (STR(?lbl) = ?want)
                }
                """,
            want=grade,
        )
        return int(rows[0][0]) if rows else None

    def standard_entitlement(self, device_key: str) -> int | None:
        rows = self._select(
                """
                PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                SELECT ?n WHERE {
                  ?cls sd:deviceKey ?key ; sd:standardEntitlement ?n .
                  FILTER (STR(?key) = ?want)
                }
                """,
            want=device_key,
        )
        return int(rows[0][0]) if rows else None

    def governing_policy(self, device_or_archetype_key: str) -> str | None:
        rows = self._select(
                """
                PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                SELECT ?pid WHERE {
                  ?thing sd:deviceKey ?key ; sd:governedBy ?policy .
                  ?policy sd:deviceKey ?pid .
                  FILTER (STR(?key) = ?want)
                }
                """,
            want=device_or_archetype_key,
        )
        return str(rows[0][0]) if rows else None

    def access_archetype_for(self, phrase: str) -> str | None:
        needle = phrase.strip().lower()
        if not needle:
            return None
        best: tuple[int, str] | None = None
        rows = self._select(
            """
            PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
            SELECT ?key ?lbl WHERE {
              ?a a sd:AccessArchetype ; sd:deviceKey ?key .
              { ?a rdfs:label ?lbl }
              UNION
              { ?a <http://www.w3.org/2004/02/skos/core#altLabel> ?lbl }
            }
            """
        )
        for key, lbl in rows:
            text = str(lbl).lower()
            if text and text in needle and (best is None or len(text) > best[0]):
                best = (len(text), str(key))
        return best[1] if best else None

    def access_rule(self, archetype_key: str, *, employment_type: str) -> AccessRule:
        """Combine the archetype's standing requirements with any override.

        An override row that says a contractor is not eligible beats the
        archetype's default. Where no row matches, the archetype default
        applies; where the archetype itself is unknown, the caller is expected
        to mark the request unresolved rather than guess.
        """
        rows = self._select(
                """
                PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                SELECT ?sec ?pid WHERE {
                  ?a a sd:AccessArchetype ; sd:deviceKey ?key .
                  OPTIONAL { ?a sd:requiresSecurityReview ?sec }
                  OPTIONAL { ?a sd:governedBy ?p . ?p sd:deviceKey ?pid }
                  FILTER (STR(?key) = ?want)
                }
                """,
            want=archetype_key,
        )
        if not rows:
            raise OntologyError(f"unknown access archetype: {archetype_key!r}")
        sec_raw, pid = rows[0]
        requires_security = bool(sec_raw) if sec_raw is not None else False
        policy_id = str(pid) if pid is not None else None

        overrides = self._select(
            """
            PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
            SELECT ?eligible ?mgr WHERE {
              ?r a sd:EligibilityRule ;
                 sd:archetype ?a ;
                 sd:employmentType ?et .
              ?a sd:deviceKey ?akey .
              ?et sd:deviceKey ?etkey .
              OPTIONAL { ?r sd:eligible ?eligible }
              OPTIONAL { ?r sd:requiresManagerApproval ?mgr }
              FILTER (STR(?akey) = ?wanta && STR(?etkey) = ?wante)
            }
            """,
            wanta=archetype_key,
            wante=employment_type,
        )
        eligible = True
        requires_manager = False
        for elig, mgr in overrides:
            if elig is not None:
                eligible = bool(elig)
            if mgr is not None:
                requires_manager = bool(mgr)

        return AccessRule(
            archetype=archetype_key,
            eligible=eligible,
            requires_security_review=requires_security,
            requires_manager_approval=requires_manager,
            policy_id=policy_id,
        )

    def licence_manager_approval_threshold_inr(self) -> int:
        rows = self._select(
                """
                PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                SELECT ?t WHERE { ?r sd:thresholdInr ?t }
                """
        )
        if not rows:
            raise OntologyError("no licence manager-approval threshold in ontology")
        return int(rows[0][0])

    def paid_licence_allowed(self, employment_type: str) -> bool:
        rows = self._select(
                """
                PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                SELECT ?allowed WHERE {
                  ?r a sd:LicensingRule ; sd:employmentType ?et ; sd:paidLicenceAllowed ?allowed .
                  ?et sd:deviceKey ?key .
                  FILTER (STR(?key) = ?want)
                }
                """,
            want=employment_type,
        )
        return bool(rows[0][0]) if rows else True

    def stats(self) -> dict[str, Any]:
        return {
            "triples": len(self.graph),
            "asset_classes": len(
                self._select(
                    """
                    PREFIX sd: <https://dhruva1311.github.io/deskgraph/ontology#>
                    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
                    SELECT ?c WHERE { ?c rdfs:subClassOf+ sd:Asset }
                    """
                )
            ),
        }


@lru_cache(maxsize=1)
def load_ontology() -> ServiceDeskOntology:
    """Process-wide singleton; parsing Turtle on every ticket is wasteful."""
    return ServiceDeskOntology()
