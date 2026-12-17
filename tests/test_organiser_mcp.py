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
    assert "fireside democracy" not in blob
    assert "agent bridges" in blob


def test_check_computer_is_read_only_and_jargon_free(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    short = hub.check_computer(details=False)
    assert short["changes_made"] == "none"
    assert "gateway" not in json.dumps(short).lower()
    assert "fireside democracy" not in json.dumps(short).lower()
    assert "on this computer" in short["where_words_stay"].lower()
    assert short["current_state"]["fireside_installed"] is False

    detailed = hub.check_computer(details=True)
    assert "system" in detailed
    assert "ram_available_gib" in detailed["system"]
    assert "disk_free_gib" in detailed["system"]


def test_read_discussion_reads_multiple_multilingual_circles(tmp_path, monkeypatch):
    import subprocess
    mpath = _make_manifest(tmp_path)
    cfg = json.loads(mpath.read_text(encoding="utf-8"))
    cfg["platforms"]["deliberaide"]["session_id"] = "8b0fb8d0-5825-4eb6-8a2f-000000000005"
    mpath.write_text(json.dumps(cfg), encoding="utf-8")

    hub = OrganiserHub(mpath)
    state = hub._load_state()
    state["connected_platforms"]["deliberaide"] = {"label": "deliberAIde"}
    hub._save_state(state)
    monkeypatch.setattr(hub, "_bridge_exe", lambda name: name)

    c1_id = "8b0fb8d0-5825-4eb6-8a2f-000000000006"
    c2_id = "8b0fb8d0-5825-4eb6-8a2f-000000000007"

    def fake_run(args, **_kwargs):
        if "list-discussions" in args:
            body = {
                "items": [
                    {
                        "id": c1_id,
                        "title": "Bürgerrat KI",
                        "settings": {
                            "circle_index": 1,
                            "question": "What must AI never be allowed to do?",
                            "addressed_to": "Global Dialogue on AI Governance",
                            "process": "Bürgerrat KI",
                            "segments_meta": {
                                "1": {
                                    "citation": "C1-S1",
                                    "language": "German",
                                    "page_reference": "p. 14",
                                    "support_or_dissent": "support",
                                    "source_url": "https://example.org/de",
                                }
                            },
                        },
                    },
                    {
                        "id": c2_id,
                        "title": "Convention citoyenne IA",
                        "settings": {
                            "circle_index": 2,
                            "question": "What must AI never be allowed to do?",
                            "addressed_to": "Global Dialogue on AI Governance",
                            "process": "Convention citoyenne IA",
                            "segments_meta": {
                                "1": {
                                    "citation": "C2-S1",
                                    "language": "French",
                                    "page_reference": "p. 9",
                                    "support_or_dissent": "dissent",
                                    "source_url": "https://example.org/fr",
                                }
                            },
                        },
                    },
                ]
            }
            return subprocess.CompletedProcess(args, 0, json.dumps({"response": {"body": body}}), "")
        if "list-segments" in args and c1_id in args:
            body = {
                "items": [
                    {
                        "segment_index": 1,
                        "citation_index": 1,
                        "speaker_id": "C1-S1",
                        "detected_language": "de",
                        "text_anonymized": "Keine autonomen Waffensysteme.",
                        "text_anonymized_translated": "No autonomous weapons systems.",
                    }
                ]
            }
            return subprocess.CompletedProcess(args, 0, json.dumps({"response": {"body": body}}), "")
        if "list-segments" in args and c2_id in args:
            body = {
                "items": [
                    {
                        "segment_index": 1,
                        "citation_index": 1,
                        "id": "30047d3a-7172-4c68-b7ac-243c39037310",
                        "speaker_id": "C2-S1",
                        "detected_language": "fr",
                        "text_anonymized": "Position minoritaire sur les exemptions médicales.",
                        "text_anonymized_translated": "Minority view on medical exemptions.",
                    }
                ]
            }
            return subprocess.CompletedProcess(args, 0, json.dumps({"response": {"body": body}}), "")
        raise AssertionError(f"Unexpected args: {args}")

    monkeypatch.setattr(hub, "_run", fake_run)
    res = hub.read_discussion()
    assert res["circles_count"] == 2
    assert res["total_statements"] == 2
    assert res["languages"] == ["German", "French"]
    assert res["addressed_to"] == "Global Dialogue on AI Governance"
    assert res["circles"][0]["statements"][0]["original_text"] == "Keine autonomen Waffensysteme."
    assert res["circles"][0]["statements"][0]["english_working_translation"] == "No autonomous weapons systems."
    assert res["circles"][0]["statements"][0]["source_url"] == "https://example.org/de"
    assert res["circles"][1]["statements"][0]["support_or_dissent"] == "dissent"
    assert res["circles"][0]["statements"][0]["local_segment_url"].endswith(c1_id)
    assert res["circles"][1]["statements"][0]["local_segment_url"].endswith(
        f"{c2_id}#segment-30047d3a-7172-4c68-b7ac-243c39037310")


def test_check_platform_support_honest_for_unbuilt_platforms(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    decidim = hub.check_platform_support("Decidim")
    assert decidim["bridge_available"] is True
    assert decidim["connected_now"] is False

    other = hub.check_platform_support("YourPriorities")
    assert other["bridge_available"] is False
    assert "under an hour" not in other["honest_answer"]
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


def test_utf8_survives_windows_pipe(tmp_path):
    import io
    from scripts.organiser_mcp import serve
    class Echo:
        def dispatch(self, method, params):
            return params

    text = "Tübingen · l’IA · 日本語"
    msg = json.dumps(dict(id=1, jsonrpc="2.0", method="echo", params={"text": text}), ensure_ascii=False)
    output = io.StringIO()
    serve(Echo(), io.BytesIO(msg.encode("utf-8")), output)
    assert json.loads(output.getvalue())["result"]["text"] == text


def test_partial_connection_is_not_available(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    state = hub._load_state()
    state["connected_platforms"]["polis"] = {"bridge_verified": False}
    hub._save_state(state)
    assert hub.check_platform_support("Pol.is")["connected_now"] is False
    with pytest.raises(RuntimeError, match="Connect Pol.is"):
        hub.open_vote("Topic", "Test", ["First", "Second"])


def test_bridge_retry_only_uses_its_own_incomplete_folder(tmp_path, monkeypatch):
    import subprocess
    hub = OrganiserHub(_make_manifest(tmp_path))
    venv = Path(hub.cfg["bridges_venv"])
    venv.mkdir()
    with pytest.raises(RuntimeError, match="already in use"):
        hub.install_bridges()
    venv.rmdir()
    calls = []

    def fake_run(args, **kw):
        calls.append(args)
        if len(calls) == 2:
            return subprocess.CompletedProcess(args, 1, "", "invalid command 'bdist_wheel'")
        return subprocess.CompletedProcess(args, 0, "ok", "")

    monkeypatch.setattr(hub, "_run", fake_run)
    with pytest.raises(RuntimeError, match="installable package"):
        hub.install_bridges()
    assert "--no-index" in calls[1]
    assert hub.install_bridges()["installed"]
    assert not (venv / ".fireside-installing").exists()


def test_local_proposal_requires_published_and_local_sources_and_test_label(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    hub.cfg["simulated_responses"] = True
    state = hub._load_state()
    state["connected_platforms"]["consul"] = {"bridge_verified": True}
    vote = "http://127.0.0.1:57862/vote/test123"
    discussion = "http://127.0.0.1:57864/studio/discuss/abc"
    source = "https://example.org/report"
    state["vote"] = {"vote_url": vote}
    state["active_material"] = {"circles_count": 1, "sources": [
        {"source_url": source, "local_segment_url": discussion + "#segment-123"}]}
    hub._save_state(state)
    with pytest.raises(RuntimeError, match="link back"):
        hub.publish_proposal("Title", "Summary", "Simulated " + vote)
    with pytest.raises(RuntimeError, match="simulated"):
        hub.publish_proposal("Title", "Summary", f"{vote} {discussion} {source}")


def test_results_cannot_mix_unrelated_conversations(tmp_path):
    hub = OrganiserHub(_make_manifest(tmp_path))
    state = hub._load_state()
    state["vote"] = {"conversation_id": "test1"}
    hub._save_state(state)
    for other in ("test2", "../outside"):
        with pytest.raises(RuntimeError, match="local conversation"):
            hub.read_vote_results(other)


def test_undo_preserves_existing_unrelated_profile(tmp_path, monkeypatch):
    import subprocess
    hub = OrganiserHub(_make_manifest(tmp_path))
    home = Path(hub.cfg["cli_homes"]["POLIS_CLI_HOME"])
    home.mkdir(parents=True)
    profile = home / "settings.txt"
    profile.write_text("existing")
    monkeypatch.setattr(hub, "_run", lambda *a, **kw: subprocess.CompletedProcess([], 0, '{"running":false}', ''))
    assert not hub.undo_setup()["temporary_bridge_profiles_removed"]
    assert profile.read_text() == "existing"
