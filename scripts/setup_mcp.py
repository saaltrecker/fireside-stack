"""MCP stdio bridge for one operator-selected Fireside installation.

The assistant never supplies a path, command, credential or approval. A host
must grant an exact plan separately. Without it this tool only inspects.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setup_app.preflight import guidance

SUPPORTED = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


class Connection:
    def __init__(self, executable, application, approval=None, check=None):
        self.command = [str(x) for x in executable]
        self.root = str(Path(application).resolve(strict=True))
        self.approval = approval
        self.check = check or check_host

    def inspect(self, details=False):
        state = self.run("plan")
        if "gateway_ready" in state:
            return self.status(state)
        if state.get("action") != "connect_local_app":
            return {"ready": False, "changes_made": "none",
                    "next_step": "I need access to the computer that runs the site. Ask the person who manages it to help."}
        # A current installer checks the host while planning. Older builds need a
        # separate check. Never reuse a previous conversation's measurements.
        host = state.get("computer") or self.check()
        if details:
            return dict(app=state.get("interface"), system=host)
        return dict(app=state.get("interface"), site_status="Fireside is not connected yet.", changes_made="none",
                    ready=host["ready"],
                    checks={"memory":"enough","storage":"enough","computer":"supported"}
                    if host["ready"] else {},
                    download_mb=host.get("download_mb"),
                    message=guidance(host),
                    next_step=("Fireside would process the text on this computer. It must stay on while the site uses it. "
                               "Ask once before saving the old settings and connecting the site. "
                               "The site may need to restart. You can restore the old settings with Undo.")
                    if host["ready"] else "Leave the site unchanged.")

    def run(self, action):
        args = [*self.command, action, self.root]
        if action == "install":
            args.extend(["--approve", self.approval])
        result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise ValueError("Check the installation and its current approval.")
        data = json.loads(result.stdout)
        if not isinstance(data, dict) or "error" in data:
            raise ValueError("No installer response.")
        return data

    def connect(self):
        plan = self.run("plan")
        if "gateway_ready" in plan:
            return self.status(plan)
        summary = {k: plan[k] for k in ("interface", "summary", "download_mb") if k in plan}
        if (not self.approval or self.approval != plan.get("approval")
                or plan.get("action") != "connect_local_app"):
            return dict(summary, changed=False, next_step="Ask the person who manages the site to approve this change.")
        host = plan.get("computer") or self.check()
        if not host["ready"]:
            return dict(changed=False, ready=False, next_step=guidance(host))
        result = self.run("install")  # installer independently rechecks plan under lock
        self.approval = None
        return dict(self.status(result), interface=summary.get("interface"),
                    changed=True, previous_settings_backed_up=True)

    @staticmethod
    def status(data):
        result = {key: data[key] for key in ("installed",) if key in data}
        if "gateway_ready" in data:
            result["local_AI_running"] = data["gateway_ready"]
            result["app_settings_match_installation"] = data.get("configuration_unchanged",False)
            result["app_request_succeeded"] = data.get("client_call_observed",False)
            if not result["app_settings_match_installation"]:
                result["next_step"] = "The site's settings changed. Ask the person who manages it to review them."
            elif not result["local_AI_running"]:
                result["next_step"] = "Fireside is off. Start it before trying the feature."
            elif not result["app_request_succeeded"]:
                result["next_step"] = "Reopen the site and try the feature with public information."
            else:
                result["next_step"] = "Read the result on the site to check it is correct."
        return result

    def dispatch(self, method, params):
        if method == "initialize":
            version = params.get("protocolVersion")
            return {"protocolVersion": version if version in SUPPORTED else SUPPORTED[0],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fireside-setup", "version": "0.1.0"}}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [{"name":"check_computer",
                    "description":"When asked to check, run this once. No changes. Explain whether this computer has enough memory and space, where the text would go and what would change. Ask before connecting.",
                    "inputSchema":{"type":"object","properties":{},"additionalProperties":False},
                    "annotations":{"title":"Check computer","readOnlyHint":True,"openWorldHint":False}},
                    {"name": "computer_details",
                    "description":"Only if asked for technical details, report actual available and required memory, free space, CPU, power and model. Read only.",
                    "inputSchema":{"type":"object","properties":{},"additionalProperties":False},
                    "annotations":{"title":"Computer details","readOnlyHint":True,"openWorldHint":False}},
                    {"name": "connect",
                    "description": "Use only after a computer check and permission to change the site. Save the previous settings and connect the site to Fireside on this computer. Reopen the site and check the actual result separately.",
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                    "annotations": {"title": "Connect Fireside", "readOnlyHint": False,
                                    "destructiveHint": True, "idempotentHint": True, "openWorldHint": True}}]}
        if method != "tools/call":
            raise KeyError(method)
        if params.get("name") not in ("check_computer","connect","computer_details") or params.get("arguments", {}) != {}:
            raise ValueError("Unknown tool or arguments.")
        try:
            result = self.connect() if params["name"]=="connect" else self.inspect(params["name"]=="computer_details")
            return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}
        except (ValueError, OSError, subprocess.SubprocessError):
            return {"content": [{"type": "text", "text":
                    "I couldn't confirm the site's settings. Ask the person who manages the site to check them before trying again."}],
                    "isError": True}


def check_host():
    from setup_app.preflight import check_host as preflight
    from fireside import home
    return preflight(home() / "models")


def serve(conn, reader, writer):
    for line in reader:
        request_id = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
                raise TypeError
            if "id" not in req:
                continue  # notifications cannot initiate changes
            request_id = req["id"]
            if type(request_id) not in (str, int) or not isinstance(req.get("params", {}), dict):
                raise TypeError
            response = {"result": conn.dispatch(req["method"], req.get("params", {}))}
        except json.JSONDecodeError:
            response = {"error": {"code": -32700, "message": "Parse error"}}
        except TypeError:
            response = {"error": {"code": -32600, "message": "Invalid request"}}
        except KeyError:
            response = {"error": {"code": -32601, "message": "Method not found"}}
        except ValueError:
            response = {"error": {"code": -32602, "message": "Invalid tool or arguments"}}
        writer.write(json.dumps({"jsonrpc": "2.0", "id": request_id, **response}) + "\n")
        writer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--application", required=True, type=Path)
    parser.add_argument("--installer", type=Path, help="Trusted local Fireside executable")
    args = parser.parse_args()
    command = [args.installer.resolve(strict=True)] if args.installer else [
        sys.executable, "-B", Path(__file__).resolve().parents[1] / "fireside.py"]
    serve(Connection(command, args.application, os.environ.pop("FIRESIDE_APPROVED_PLAN", None)),
          sys.stdin, sys.stdout)
