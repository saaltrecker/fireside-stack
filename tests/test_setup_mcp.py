from scripts.setup_mcp import Connection, serve
from io import StringIO
import json
import pytest


def test_rejected_calls_cannot_trigger_setup(tmp_path):
    c = Connection(["fireside"], tmp_path)
    c.run = lambda action: pytest.fail(action)
    out = StringIO()
    bad = [{"jsonrpc":"2.0","method":"tools/call","params":{"name":"connect"}},
           {"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"connect","arguments":{"application":"other"}}},
           {"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"undo"}},
           {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"connect","arguments":{"approve":"yes"}}}]
    serve(c,StringIO("\n".join(map(json.dumps,bad))),out)
    rows = [json.loads(row) for row in out.getvalue().splitlines()]
    assert len(rows)==3 and all(row["error"]["code"]==-32602 for row in rows)


@pytest.mark.parametrize("permit, action",[(None,"connect_local_app"),("old","connect_local_app"),("match","prepare_private_deployment")])
def test_read_only_and_stale_approval(tmp_path,permit,action):
    c=Connection(["fireside"],tmp_path,permit)
    def run(cmd):
        assert cmd=="plan"
        return dict(approval="match",action=action,secret="credential")
    c.run=run
    result=c.dispatch("tools/call",{"name":"connect"})
    assert not json.loads(result["content"][0]["text"])["changed"]
    assert "match" not in str(result) and "credential" not in str(result)


def test_connect_never_claims_application_success(tmp_path):
    c=Connection(["fireside"],tmp_path,"match",check=lambda: {"ready": True})
    calls=[]
    def run(cmd):
        calls.append(cmd)
        if cmd=="install":return dict(gateway_ready=True,client_call_observed=False,key="credential")
        return dict(approval="match",action="connect_local_app",interface="CONSUL Democracy")
    c.run=run
    result=c.connect()
    assert result["changed"] and result["local_AI_running"] and result["previous_settings_backed_up"]
    assert not result["app_request_succeeded"] and "credential" not in str(result)
    assert "fictional" not in result["next_step"]
    assert c.connect()["changed"] is False
    assert calls==["plan","install","plan"]


def test_handshake_and_invalid_input(tmp_path):
    c=Connection(["fireside"],tmp_path)
    out=StringIO()
    serve(c,StringIO('not JSON\n{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}\n'
                     '{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'),out)
    a,b,d=map(json.loads,out.getvalue().splitlines())
    assert a["error"]["code"]==-32700
    assert b["result"]["protocolVersion"]=="2025-06-18"
    assert d["result"]["tools"][0]["inputSchema"]["additionalProperties"] is False


def test_resource_recheck_blocks_install(tmp_path):
    for ready in (True,False):
        c=Connection(["fireside"],tmp_path,"match",check=lambda:{"ready":ready,"issues":[] if ready else ["Low memory"]})
        def run(action):
            assert action=="plan"
            return {"action":"connect_local_app","interface":"Test","approval":"match"}
        c.run=run
        assert c.inspect()["ready"]==ready
        if not ready:
            assert not c.connect()["changed"]


def test_short_answer_and_optional_details_do_not_recheck_the_same_files(tmp_path):
    c = Connection(["fireside"], tmp_path, check=lambda: pytest.fail("duplicate check"))
    host = dict(ready=True, issues=[], model="technical.gguf", ram_available_gib=7,
                disk_free_gib=12, download_mb=0)
    c.run = lambda action: dict(action="connect_local_app", computer=host, approval="private")
    answer = c.inspect()
    assert answer["changes_made"] == "none" and "not connected" in answer["site_status"]
    assert answer["download_mb"] == 0 and "memory" in answer["message"]
    assert "this computer" in answer["next_step"] and "restore" in answer["next_step"]
    assert not any(w in str(answer).lower() for w in ("gateway", "gguf", "ram_", "private"))
    assert c.inspect(details=True)["system"] == host


def test_server_plan_does_not_measure_a_visitors_computer(tmp_path):
    c = Connection(["fireside"], tmp_path, check=lambda: pytest.fail("wrong computer"))
    c.run = lambda action: dict(action="prepare_private_deployment")
    for details in (False, True):
        answer = c.inspect(details)
        assert not answer["ready"] and "runs the site" in answer["next_step"]


def test_low_memory_after_check_keeps_settings_intact(tmp_path):
    c = Connection(["fireside"], tmp_path, "allowed")
    host = dict(ready=True, arch="arm64", ram_total_gib=8, ram_available_gib=5,
                ram_required_gib=3.2, issues=[])
    def run(action):
        assert action == "plan"
        return dict(action="connect_local_app", computer=host, approval="allowed")
    c.run = run
    assert c.inspect()["ready"]
    host.update(ready=False, ram_available_gib=2, issues=["2 GiB RAM"])
    result = c.connect()
    assert not result["changed"] and "Save your work" in result["next_step"]
    assert "RAM" not in str(result) and "GiB" not in str(result)


def test_status_gives_one_next_action(tmp_path):
    for running, matches, expected in ((True, False, "review"), (False, True, "Start"),
                                        (True, True, "Reopen")):
        status = Connection.status(dict(gateway_ready=running, configuration_unchanged=matches))
        assert expected in status["next_step"]
        assert "gateway" not in str(status)
