"""Loading and parsing the policy corpus.

Policies are markdown with YAML front matter. The front matter carries the
`policy_id` that a citation must name, so parsing it is not cosmetic: a
document whose front matter is missing or malformed cannot be cited, and the
loader refuses it rather than indexing an uncitable chunk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from deskgraph.config import DATA_DIR

POLICY_DIR = DATA_DIR / "policies"
_FRONT_MATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_SECTION = re.compile(r"^##\s+(.*)$", re.MULTILINE)


class CorpusError(RuntimeError):
    """A policy document cannot be indexed."""


@dataclass(frozen=True)
class Section:
    heading: str
    body: str

    @property
    def text(self) -> str:
        return f"{self.heading}\n{self.body}".strip()


@dataclass(frozen=True)
class PolicyDocument:
    policy_id: str
    title: str
    version: str
    path: Path
    body: str
    sections: tuple[Section, ...]


def _parse(path: Path) -> PolicyDocument:
    raw = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(raw)
    if match is None:
        raise CorpusError(f"{path.name}: missing YAML front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    for key in ("policy_id", "title", "version"):
        if key not in meta:
            raise CorpusError(f"{path.name}: front matter is missing {key!r}")

    body = raw[match.end() :].strip()
    sections: list[Section] = []
    marks = list(_SECTION.finditer(body))
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        sections.append(
            Section(heading=mark.group(1).strip(), body=body[mark.end() : end].strip())
        )
    if not sections:
        raise CorpusError(f"{path.name}: no '## ' sections to cite")

    return PolicyDocument(
        policy_id=str(meta["policy_id"]),
        title=str(meta["title"]),
        version=str(meta["version"]),
        path=path,
        body=body,
        sections=tuple(sections),
    )


def load_policies(directory: Path | None = None) -> list[PolicyDocument]:
    """Parse every policy in the corpus, sorted for reproducible indexing."""
    directory = directory or POLICY_DIR
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise CorpusError(f"no policy documents under {directory}")
    docs = [_parse(p) for p in paths]

    seen: set[str] = set()
    for doc in docs:
        if doc.policy_id in seen:
            raise CorpusError(f"duplicate policy_id {doc.policy_id!r}")
        seen.add(doc.policy_id)
    return docs
