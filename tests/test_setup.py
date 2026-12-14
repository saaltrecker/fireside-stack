import io
import json
import zipfile
from types import SimpleNamespace

import pytest
import yaml

import fireside
from setup_app.bundle import export_bundle
from setup_app.plan import FIELDS, SetupError, atomic, digest, inspect_app
from setup_app.runtime import Asset, acquire
from setup_app.server.connect import overlay
from setup_app.server.install import key_files


@pytest.mark.parametrize("provider", FIELDS)
def test_independent_application(tmp_path, provider):
    url, key, model = FIELDS[provider]
    original = f"# town\r\n{url}=example\r\n{key}=secret-sample\r\n{model}=previous\r\nOTHER=100\r\n".encode()
    file = tmp_path / ".env"
    file.write_bytes(original)
    file.chmod(0o600)
    plan = inspect_app(tmp_path)
    assert plan.profile == provider
    assert "secret-sample" not in json.dumps(plan.public())
    assert file.read_bytes() == original
    update = plan.replacement("http://127.0.0.1:4122", "test-token")
    assert b"secret-sample" not in update and b"test-token" in update
    assert b"OTHER=100\r\n" in update and b"# town\r\n" in update
    atomic(file, update, original)
    with pytest.raises(SetupError):
        atomic(file, b"wrong", original)
    assert file.read_bytes() == update
    atomic(file, original, update)
    assert file.read_bytes() == original


@pytest.mark.parametrize("extra", [
    "", "OPENAI_MODEL=x\nOPENAI_MODEL=y\n", "OPENAI_MODEL=x\nOTHER='unfinished\n",
    "OPENAI_MODEL=x\nOLLAMA_HOST=test\nOLLAMA_MODEL=y\nOLLAMA_API_KEY=z\n",
])
def test_refuse_fixed_models_ambiguity_and_complex_settings(tmp_path, extra):
    file = tmp_path / ".env"
    file.write_text("OPENAI_BASE_URL=x\nOPENAI_API_KEY=y\n" + extra)
    with pytest.raises(SetupError):
        inspect_app(tmp_path)


def test_refuse_stale_approval_and_keep_later_edits(tmp_path, monkeypatch):
    folder, app = tmp_path / "private", tmp_path / "town"
    app.mkdir()
    monkeypatch.setattr(fireside, "home", lambda: folder)
    file = app / ".env"
    original = b"OPENAI_BASE_URL=x\nOPENAI_API_KEY=y\nOPENAI_MODEL=z\n"
    file.write_bytes(original)
    file.chmod(0o600)
    args = SimpleNamespace(action="plan", application=app)
    approval = fireside.command(args)["approval"]
    assert not folder.exists()
    file.write_bytes(original + b"CHANGED=1\n")
    args.action, args.approve = "install", approval
    with pytest.raises(SetupError, match="current plan"):
        fireside.command(args)
    receipt = {"file": ".env", "before": digest(original), "after": digest(b"managed")}
    (folder / "original").write_bytes(original)
    with pytest.raises(SetupError, match="edits intact"):
        fireside.restore(app, folder, receipt)
    assert file.read_bytes().endswith(b"CHANGED=1\n")


def test_docker_bundle_contains_no_credentials_and_preserves_existing_network(tmp_path):
    cfg = {"services": {"participation": {"environment": {
        "OPENAI_BASE_URL": "old", "OPENAI_API_KEY": "placeholder-for-secret",
        "OPENAI_MODEL": "old", "UNRELATED": "another-secret"}, "networks": ["existing"]}}}
    (tmp_path / "compose.yaml").write_text(json.dumps(cfg))
    plan = inspect_app(tmp_path)
    out = io.BytesIO()
    export_bundle(plan.profile, out, plan=plan)
    with zipfile.ZipFile(out) as z:
        assert {"install.py", "connect.py", "gateway/app.py", "requirements.txt"} <= set(z.namelist())
        assert not any(name.endswith((".key", ".env", ".gguf", ".log")) for name in z.namelist())
        combined = b"".join(z.read(name) for name in z.namelist())
        assert b"placeholder-for-secret" not in combined and b"another-secret" not in combined
        spec = yaml.safe_load(z.read("compose.yaml"))
        assert all("ports" not in svc for svc in spec["services"].values())
        assert all(net["internal"] for net in spec["networks"].values())
        config = json.loads(z.read("connection.json"))
        changes = overlay(config, cfg["services"], "fake-local-key")
        svc = changes["services"]["participation"]
        assert svc["networks"] == ["existing", "fireside_clients"]
        assert svc["environment"]["OPENAI_BASE_URL"] == "http://fireside:8100/v1"
        assert svc["environment"]["OPENAI_API_KEY"] == "fake-local-key"
        assert "UNRELATED" not in svc["environment"]


def test_private_server_keys_are_stable(tmp_path):
    key_files(tmp_path, "FIRESIDE_KEY")
    first = (tmp_path / "client.env").read_bytes()
    key_files(tmp_path, "FIRESIDE_KEY")
    assert first.startswith(b"FIRESIDE_KEY=") and first == (tmp_path / "client.env").read_bytes()


@pytest.mark.parametrize("provider", ["openai", "ollama", "anthropic"])
@pytest.mark.parametrize("answer,good", [("Bus.", True), ("Park", False), ("", False), ("Maybe a bus", False)])
def test_protocol_probe_rejects_nonempty_wrong_answers(provider, answer, good, monkeypatch):
    from setup_app import connectors
    import httpx

    def handle(request):
        body = {"choices": [{"message": {"content": answer}}],
                "message": {"content": answer}, "content": [{"text": answer}]}
        return httpx.Response(200, json=body)

    client = httpx.Client
    monkeypatch.setattr(connectors.httpx, "Client",
                        lambda **opts: client(transport=httpx.MockTransport(handle), **opts))
    session = SimpleNamespace(base="http://127.0.0.1:1234", key="test")
    if good:
        assert connectors.check(session, connectors.PROFILES[provider]) == answer
    else:
        with pytest.raises(SetupError, match="transport question"):
            connectors.check(session, connectors.PROFILES[provider])


def test_refuse_unverified_download(tmp_path, monkeypatch):
    asset = Asset("https://example.invalid/runtime.zip", 4, digest(b"good"))
    response = io.BytesIO(b"evil")
    response.url = asset.url
    monkeypatch.setattr("setup_app.runtime.urlopen", lambda *a, **k: response)
    with pytest.raises(SetupError, match="Checksum"):
        acquire(tmp_path, asset, True, lambda _: None, SimpleNamespace(is_set=lambda: False))
    assert not list(tmp_path.iterdir())


def test_consul_source_alone_is_not_an_installation(tmp_path):
    (tmp_path / "app/lib/llm").mkdir(parents=True)
    (tmp_path / "app/lib/llm/config.rb").touch()
    (tmp_path / "config").mkdir()
    (tmp_path / "config/llm_prompts.yml").touch()
    (tmp_path / "docker-compose.yml").write_text("services:\n  app:\n    image: test\n")
    with pytest.raises(SetupError, match="checkout"):
        inspect_app(tmp_path)
    (tmp_path / "config/secrets.yml").write_text("llm: &llm\n  other: preserved\n")
    plan = inspect_app(tmp_path)
    assert plan.profile == "consul"
    result = plan.replacement("http://fireside:8100", "never-inline")
    assert b"FIRESIDE_KEY" in result and b"never-inline" not in result and b"other: preserved" in result
