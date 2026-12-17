<div align="center">

<img src="docs/assets/fireside-emblem.png" alt="Fireside AI Stack emblem" width="96" />

# Fireside AI Stack

**An openly licensed local AI stack under community ownership and oversight — powering and connecting civic participation platforms on ordinary hardware.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1D6B68.svg)](LICENSE)
[![Status: Working Prototype](https://img.shields.io/badge/Status-Working%20Prototype-C85A32.svg)](docs/evidence.md)
[![Offline Tests: 210 Passing](https://img.shields.io/badge/Offline%20Tests-210%20Passing-182A48.svg)](tests/README.md)
[![Vision Paper: Fireside Democracy](https://img.shields.io/badge/Vision%20Paper-Fireside%20Democracy-5B6A7A.svg)](https://fireside-democracy.com)
[![Agent Bridges](https://img.shields.io/badge/Interoperability-Civic%20Tech%20Agent%20Bridges-1D6B68.svg)](https://github.com/deliberAIde/civic-tech-agent-bridges)

[Demo Video](#demo) · [How It Works](#how-it-works) · [Prototype Status](#what-works-now-vs-whats-next) · [Quick Start](#quick-start) · [API Reference](docs/api-reference.md)

</div>

---

## Demo

<p align="center">
  <a href="https://github.com/saaltrecker/fireside-stack/releases/download/v0.1-prototype/Fireside-Demo-Web.mp4">
    <img src="docs/assets/demo-cover.png" alt="Watch the 6-minute Fireside AI Stack working prototype demo: Local AI for Democracy" width="100%" />
  </a>
</p>

> **6-minute working prototype walkthrough** ([watch / download MP4](https://github.com/saaltrecker/fireside-stack/releases/download/v0.1-prototype/Fireside-Demo-Web.mp4) · [English captions (.srt)](https://github.com/saaltrecker/fireside-stack/releases/download/v0.1-prototype/Fireside-v4.en.srt)): introduces the problem and two conditions for sovereign civic AI, shows assistant-led setup on a 32 GB laptop, locally powers **deliberAIde**, **Pol.is**, and **CONSUL Democracy**, and connects them end-to-end through permission-gated [civic tech agent bridges](https://github.com/deliberAIde/civic-tech-agent-bridges).

---

## Why Fireside?

Structured, inclusive deliberation — such as citizens' assemblies — mostly works manually for 100–200 people in a room. Keeping the human core intact is essential, yet manual processes rarely scale further. Meanwhile, where AI is used in civic participation today, it largely depends on proprietary cloud models that neither citizens nor cities control.

Fireside is built around two conditions from the [Fireside Democracy](https://fireside-democracy.com) vision:

1. **Community ownership & oversight:** No single company or cloud provider owns or controls the AI. Communities, municipalities, and civic groups run, govern, inspect, change, or suspend the stack on hardware they control.
2. **Ecological limits & ordinary hardware:** Run the smallest capable open models on ordinary laptops, workstations, or small local servers instead of hyperscale cloud infrastructure.

---

## How It Works

<p align="center">
  <img src="docs/assets/architecture.png" alt="Fireside AI Stack architecture: 01 Power platforms locally via a model-agnostic local gateway; 02 Connect separate platforms via permission-gated agent bridges" width="100%" />
</p>

Fireside combines two decoupled open layers:

- **Model-agnostic local gateway (`gateway/`):** Exposes standard HTTP and WebSocket interfaces (OpenAI Chat Completions & Responses, Anthropic Messages, Ollama Chat, Embeddings, Recorded & Live Speech, PII analysis/anonymization, and Translation) backed by clean [engine contracts](docs/engine-interfaces.md). Communities pick whichever open models fit their languages and hardware; routes never hard-code a vendor or model runtime, make zero outbound internet requests at inference time, and keep prompt text out of logs.
- **Assistant-led setup & agent bridges (`scripts/`, `skills/`, [civic-tech-agent-bridges](https://github.com/deliberAIde/civic-tech-agent-bridges)):** An organizer can install the stack, check hardware, connect local civic platforms, and carry outputs across separate platforms through permission-gated tools — with human review and approval at every step.

---

## Working Prototype in Action

<p align="center">
  <img src="docs/assets/demo-screenshots.png" alt="Working prototype screenshots: assistant-led setup with permission gates, deliberAIde local speech and Co-Pilot, Pol.is local topic naming, and CONSUL Democracy local translation and cross-platform publishing" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/prototype-proof.png" alt="Prototype measurements on a 32 GB laptop: 1 hour 7-language speech transcription with 56s lag, 26 min local contribution extraction, and 3 platforms connected end-to-end in minutes" width="100%" />
</p>

> **Honest prototype note:** The numbers above come from early single-laptop tests (a 7-language read-speech test, local extraction run, and local cross-platform rehearsal across deliberAIde, Pol.is, and CONSUL Democracy). Real-world multi-group pilots, independent multilingual accuracy benchmarks, privacy/leak testing, and energy measurements are the focus of the next phase. See [docs/evidence.md](docs/evidence.md) and [docs/browser-checks.md](docs/browser-checks.md) for exact test setups, what passed, and known failure modes.

---

## What Works Now vs. What's Next

| Layer | Current Status | Details & Evidence |
|---|---|---|
| **Local AI Gateway (Core Interfaces)** | **Implemented & tested** (`210` offline tests passing) | OpenAI Chat & Responses, Anthropic Messages, Ollama Chat, model aliasing, strict offline JSON-Schema & tool-call validation, bearer auth, metadata-only call logs, no request-time network calls. [API Reference](docs/api-reference.md) |
| **Local Chat Upstream** | **Working locally** | Forwards chat/responses/Anthropic/Ollama routes to local `llama-server` or LM Studio (`FS_CHAT_ENGINE=upstream`), verified across deliberAIde, Pol.is topic naming, and CONSUL Democracy translation. [Browser Checks](docs/browser-checks.md) |
| **Assistant-Led Setup & Organiser MCP Hub** | **Working preview** | Hardware preflight, cached local model verification, desktop installer preview (Windows ARM64 & Ubuntu ARM64/WSL), reversible config undo, permission-gated MCP hub. [Desktop Checks](docs/desktop-checks.md) |
| **Optional Local CPU Adapters** | **Experimental in source build** | `faster-whisper` + `sherpa-onnx` speaker clustering (`FS_TRANSCRIPTION_ENGINE=whisper`), local `sentence-transformers` embeddings (`FS_EMBEDDINGS_ENGINE=local`), local `GLiNER` PII detection (`FS_PII_ENGINE=gliner`). Disabled by default; require local weights. |
| **Live Streaming Speech & Dedicated Translation** | **Protocol implemented; engine integration in progress** | Full WebSocket live speech protocol ([docs/live-protocol.md](docs/live-protocol.md)) and LibreTranslate-compatible translation guards implemented; production streaming (`sherpa-onnx` / `NeMo-Speech.cpp`) and dedicated translation runtimes are next. |
| **Broad Multilingual, Privacy & Energy Benchmarks** | **Planned next** | Systematic error, data-leak, and energy benchmarks across laptops, workstations, and small servers + live multi-group cross-platform pilots. |

---

## Quick Start

### For organizers (assistant-led setup)

Start with [docs/assistant-install.md](docs/assistant-install.md) or give an AI assistant with host access the [Fireside setup skill](skills/fireside-setup/SKILL.md):

> *"Set up Fireside for our participation site and check that it works."*

The assistant checks hardware and local files first, asks permission before changing settings, backs up existing configs so changes can be undone byte-for-byte, and verifies local inference before connecting a site.

### For developers — try a five-person multilingual discussion (zero downloads)

A town proposes turning a station car park into a garden. Five synthetic participant turns — in **German, Spanish, English, Arabic, and Turkish** — include three supporters, one conditional accessibility need, and one night-shift worker objecting because there is no bus home. The checker verifies that the local AI preserves every source ID and flags omitted objections.

Requires **Python 3.10+** (tested on Python 3.11 / 3.12):

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m examples.table
python -m pytest -q
```

Look for five preserved source IDs and an empty `errors` list. Run the negative control to simulate an AI dropping the sole objection — the gateway still gets valid JSON, but the checker fails loudly with `missing S5 (oppose)` and exit code `1`:

```bash
python -m examples.table --drop-objection
```

### Try your own model

Start any local OpenAI-compatible model server (such as `llama-server` or LM Studio) on loopback `127.0.0.1` and point the example at it:

```bash
python -m examples.table --model YOUR_MODEL_ID --port 8080
```

There is no fallback to scripted answers — a missing, duplicated, or misclassified turn fails the check, and a server error exits with code `2`. See [docs/evidence.md](docs/evidence.md) for how to record local model results.

### Run the gateway directly

```bash
# Development mode with deterministic fake engines (no weights needed)
FS_ENGINES=fake uvicorn gateway.app:app --host 127.0.0.1 --port 8100 --no-access-log --log-level warning

# Forward chat routes to a local llama-server while keeping fake engines for other slots
FS_ENGINES=fake FS_CHAT_ENGINE=upstream FS_LLM_BASE=http://127.0.0.1:8080/v1 \
  uvicorn gateway.app:app --host 127.0.0.1 --port 8100 --no-access-log --log-level warning
```

---

## Documentation

| Document | What's inside |
|---|---|
| [API & Configuration Reference](docs/api-reference.md) | All 11 HTTP/WebSocket routes, request/response examples, security & offline guarantees, parameter adaptations, and `FS_*` env vars |
| [Engine Interfaces](docs/engine-interfaces.md) | Decoupled model runtime contracts (`ChatEngine`, `EmbeddingEngine`, `TranscriptionEngine`, `RealtimeTranscriptionEngine`, `PIIEngine`, `TranslationEngine`) |
| [Live Speech WebSocket Protocol](docs/live-protocol.md) | `/v1/realtime/transcription` PCM format, session lifecycle, back-pressure policies, and event envelopes |
| [Test Evidence & Limits](docs/evidence.md) | Recorded verification results, platform checks, and explicit prototype limits |
| [Browser Workflow Checks](docs/browser-checks.md) | End-to-end browser checks across CONSUL Democracy, Pol.is, and deliberAIde (including factual failures found) |
| [Desktop Installer Checks](docs/desktop-checks.md) | Packaged executable smoke tests on Windows ARM64 and Ubuntu ARM64 (WSL 2) |
| [Platform Integration Test Plan](docs/platform-ai-tests.md) | Low-memory integration guide for upstream CONSUL Democracy (`2.6.1`) and Pol.is (`edge`) |
| [Assistant-Led Installation](docs/assistant-install.md) | Using an AI assistant with [skills/fireside-setup/SKILL.md](skills/fireside-setup/SKILL.md) |
| [Offline Test Suite](tests/README.md) | What the 210 offline tests cover and what requires live engine validation |

---

## Related Projects & License

- **Vision paper:** [Fireside Democracy](https://fireside-democracy.com) — the broader argument for sovereign, ecological, democratically governed deliberative AI
- **Interoperability toolkit:** [civic-tech-agent-bridges](https://github.com/deliberAIde/civic-tech-agent-bridges) — open agent bridges for CONSUL Democracy, Decidim, Pol.is, and deliberAIde
- **Deliberative platform:** [deliberAIde](https://deliberaide.com) — public-interest deliberative AI platform (incorporating in steward ownership)

Licensed under the **[Apache License 2.0](LICENSE)**.
