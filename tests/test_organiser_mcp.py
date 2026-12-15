"""Tests for the organiser assistant MCP bridge and shared local runtime guardrails."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.organiser_mcp import OrganiserHub, _markdown_to_html
from setup_app.runtime import Session, SetupError


def _make_manifest(tmp_path: Path) -> Path:
    manifest = {
        "fireside_python": "python",
        "fireside_script": str(tmp_path / "fireside.py"),
        "fireside_appdata": str(tmp_path / "appdata" / "Local"),
        "bridges_python": "python",
        "bridges_venv": str(tmp_path / "bridges-venv"),
        "bridge_sources": [],
        "cli_homes": {
            "POLIS_CLI_HOME": str(tmp_path / "cli" / "polis"),
            "CONSUL_CLI_HOME": str(tmp_path / "cli" / "consul"),
            "DELIBERAIDE_CLI_HOME": str(tmp_path / "cli" / "deliberaide"),
        },
        "export_dir": str(tmp_path / "exports"),
        "audit_log": str(tmp_path / "audit.jsonl"),
        "state_file": str(tmp_path / "state.json"),
        "platforms": {
            "consul": {
                "label": "CONSUL Democracy",
                "app_dir": str(tmp_path / "consul"),
                "settings_file": "config/secrets.yml",
                "base_url": "http://127.0.0.1:53146",
                "public_url": "http://127.0.0.1:53146",
            },
            "polis": {
                "label": "Pol.is",
                "app_dir": str(tmp_path / "polis"),
                "settings_file": ".env",
                "base_url": "http://127.0.0.1:57861",
                "oidc_url": "http://127.0.0.1:57862",
                "public_url": "http://127.0.0.1:57862",
            },
            "deliberaide": {
                "label": "deliberAIde",
                "app_dir": str(tmp_path / "deliberaide"),
                "settings_file": ".env",
                "base_url": "http://127.0.0.1:57863",
                "public_url": "http://127.0.0.1:57864",
                "discussion_id": "8b0fb8d0-5825-4eb6-8a2f-000000000006",
                "artifact_id": "8b0fb8d0-5825-4eb6-8a2f-000000000099",
            },
        },
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_tool_list_uses_plain_language_without_gateway(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    listing = hub.dispatch("tools/list", {})
    names = {tool["name"] for tool in listing["tools"]}
    assert {
        "check_computer",
        "computer_details",
        "install_fireside",
        "install_bridges",
        "check_platform_support",
        "connect_platforms",
        "read_discussion",
        "open_vote",
        "read_vote_results",
        "publish_proposal",
        "undo_setup",
    }.issubset(names)
    blob = json.dumps(listing).lower()
    assert "gateway" not in blob


def test_check_computer_is_read_only_and_jargon_free(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    short = hub.check_computer(details=False)
    assert short["changes_made"] == "none"
    assert "gateway" not in json.dumps(short).lower()
    assert "on this computer" in short["where_words_stay"].lower()
    assert short["current_state"]["fireside_installed"] is False

    detailed = hub.check_computer(details=True)
    assert "system" in detailed
    assert "ram_available_gib" in detailed["system"]
    assert "disk_free_gib" in detailed["system"]


def test_check_platform_support_honest_for_unbuilt_platforms(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    decidim = hub.check_platform_support("Decidim")
    assert decidim["bridge_available"] is True
    assert decidim["connected_now"] is False

    other = hub.check_platform_support("YourPriorities")
    assert other["bridge_available"] is False
    assert "under an hour" in other["honest_answer"]
    assert "vendor" in other["honest_answer"].lower()


def test_publish_proposal_requires_source_links(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    state = hub._load_state()
    state["connected_platforms"]["consul"] = {"label": "CONSUL Democracy"}
    hub._save_state(state)
    res = hub.dispatch(
        "tools/call",
        {
            "name": "publish_proposal",
            "arguments": {
                "title": "Library hours proposal",
                "summary": "Keep evening access.",
                "body": "Reasons and minority view without any links.",
            },
        },
    )
    assert res.get("isError") is True
    assert "link back" in res["content"][0]["text"].lower()


def test_markdown_to_html_preserves_links_and_structure():
    rendered = _markdown_to_html(
        "## Reasons\n- Protect evening hours ([S2](http://127.0.0.1:57864/studio/discuss/abc#segment-2))\n\nVote: http://127.0.0.1:57862/vote/xyz"
    )
    assert "<h3>Reasons</h3>" in rendered
    assert '<a href="http://127.0.0.1:57864/studio/discuss/abc#segment-2">S2</a>' in rendered
    assert '<a href="http://127.0.0.1:57862/vote/xyz">http://127.0.0.1:57862/vote/xyz</a>' in rendered


def test_shared_backend_refuses_non_loopback(tmp_path):
    session = Session(tmp_path / "work")
    try:
        with pytest.raises(SetupError):
            session.start(port=0, backend=("http://192.168.1.50:8080/v1", "key", "fireside-local"))
    finally:
        session.close()
