from __future__ import annotations

import pytest

from deskgraph.cli import build_parser, main


def test_validate_passes_on_the_shipped_repository(capsys) -> None:
    assert main(["validate"]) == 0
    out = capsys.readouterr().out
    assert "ontology" in out and "golden" in out


def test_graph_prints_mermaid(capsys) -> None:
    assert main(["graph"]) == 0
    out = capsys.readouterr().out
    assert "classify" in out and "respond" in out


def test_ask_answers_a_ticket(capsys) -> None:
    code = main(
        [
            "ask",
            "My ThinkPad is over five years old. Am I due a replacement?",
            "--employee",
            "E-1002",
            "--vector-store",
            "numpy",
            "--embedding-model",
            "hashing-256",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "decision" in out
    assert "approve" in out


def test_ask_can_emit_json(capsys) -> None:
    import json

    code = main(
        [
            "ask",
            "Could I get a dock for my desk?",
            "--employee",
            "E-1002",
            "--json",
            "--vector-store",
            "numpy",
            "--embedding-model",
            "hashing-256",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision"]["decision"] == "approve"
    assert payload["ticket_id"]


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
