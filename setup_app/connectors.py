"""Wire protocol checks and server deployment instructions."""
from __future__ import annotations

from dataclasses import dataclass

import httpx

from .runtime import SetupError, headers


@dataclass(frozen=True)
class Profile:
    name: str
    api: str
    model: str
    steps: str

    def endpoint(self, base):
        return base + ("/v1" if self.api == "openai" else "")

    def snippet(self, base):
        url = self.endpoint(base)
        if self is PROFILES["consul"]:
            return (f'openai_api_base: "{url}"\n'
                    'openai_api_key: <%= ENV.fetch("FIRESIDE_KEY").to_json %>')
        if self is PROFILES["polis"]:
            return f"LLM_PROVIDER=ollama\nOLLAMA_HOST={url}\nOLLAMA_MODEL={self.model}"
        return f"Base URL = {url}\nModel = {self.model}"


PROFILES = {
    "consul": Profile("CONSUL Democracy", "openai", "gpt-4o-mini",
        "Set FIRESIDE_KEY for Rails and workers. Merge these two lines under the existing llm: "
        "in config/secrets.yml. Restart both. In Admin → Settings → Global Settings → LLM Settings, "
        "choose OpenAI and gpt-4o-mini. In staging, test Translate Page on fictional proposals. "
        "Check each language, number, location and negation with a fluent reviewer before enabling it for participants."),
    "polis": Profile("Pol.is · Delphi", "ollama", "llama3.1:8b",
        "Set these variables and OLLAMA_API_KEY for the Delphi worker using the Ollama Python client. "
        "Restart it and try topic naming on a sample discussion. Skip the separate Ollama download script."),
    "openai": Profile("OpenAI-compatible app", "openai", "fireside-local",
        "In the platform’s AI provider settings, choose OpenAI compatible. Enter the base URL, key and model. "
        "Save and run a test with a fictional proposal."),
    "anthropic": Profile("Anthropic Messages", "anthropic", "claude-sonnet-4-5",
        "Set the Anthropic base URL and key on the server. Select this model alias and turn streaming off. "
        "Test a simple text message without tools."),
    "ollama": Profile("Ollama-compatible app", "ollama", "llama3.1:8b",
        "Set the Ollama host and bearer key in your app. Choose this model and turn streaming off. "
        "Use an authenticated client supporting /api/chat and /api/tags."),
}


def check(session, profile):
    """Probe the selected wire protocol with synthetic data, never platform credentials."""
    messages = [{"role": "user", "content": "Reply with one word: park or bus. Which has wheels?"}]
    body = {"model": profile.model, "messages": messages, "stream": False}
    with httpx.Client(base_url=session.base, trust_env=False, headers=headers(session.key), timeout=90) as c:
        if profile.api == "ollama":
            c.get("/api/tags").raise_for_status()
            body["options"] = {"num_predict": 24, "temperature": 0}
            data = c.post("/api/chat", json=body).raise_for_status().json()
            text = data["message"]["content"]
        elif profile.api == "anthropic":
            body.update(max_tokens=24, temperature=0)
            data = c.post("/v1/messages", json=body, headers={"x-api-key": session.key}).raise_for_status().json()
            text = data["content"][0]["text"]
        else:
            body.update(max_tokens=24, temperature=0)
            data = c.post("/v1/chat/completions", json=body).raise_for_status().json()
            text = data["choices"][0]["message"]["content"]
    if not isinstance(text, str) or text.strip().casefold().rstrip(".!") != "bus":
        raise SetupError("The local model failed a simple transport question. Try another local chat model.")
    return text.strip()
