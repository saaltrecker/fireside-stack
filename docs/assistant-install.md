# Ask your assistant to set up Fireside

> Set up Fireside local AI for our participation site. Try a fictional proposal in the app, check the result, and tell me how to undo it.

Give an assistant with computer or server access the [setup instructions](../skills/fireside-setup/SKILL.md) and this release. It can identify a supported app's connection, select the appropriate runtime and explain the proposed changes. It may ask which site you mean or request access to the machine that runs it. Keep passwords and keys out of chat. If an assistant only has access to a web page, it cannot install software on the server.

You can also open the Windows executable and choose the installed app's folder. The first run downloads roughly 650–665 MB. The small test model can make mistakes. Use invented examples until you have tested your actual features.

## What the assistant can do today

- For one local app that reads a supported provider, key and model from a private file, it can install the starter, verify a response, back up settings, connect the app and restore its previous settings. The app must reload the configuration. An assistant with appropriate access can do that too.
- For a supported server deployment it can prepare an installation package with a private network, a server-side key generator and a change tailored to the affected services. It must run that package on the application host. The server flow is experimental. It has passed configuration checks, pending a live deployment.
- Some platforms require enabling a feature in their administration screen. Platforms that lock the provider address, run their AI only in a vendor cloud, or use an unsupported interface need an integration. There is no account with a central Fireside service and no requirement to use one particular assistant.

## What stays on the machine

The Windows installer stores its verified model and runtime downloads under `%LOCALAPPDATA%/Fireside/models`. Each app has its own loopback port, random access key, original settings backup and metadata log under `Fireside/apps`. Treat that directory like a password store. The backup can contain existing credentials. Undo restores the original file if it is unchanged since setup, stops the owned process and removes the managed backup and key. Cached weights and metadata logs remain. After undoing all connections, you can remove the Fireside data directory.

The local starter fetches [Qwen3 0.6B Q8](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) and [llama.cpp b12858](https://github.com/ggml-org/llama.cpp/releases/tag/b12858) over HTTPS. Both files must pass pinned size and SHA-256 checks before use. The model runs offline. The installer does not submit settings to an AI service. Your existing assistant and civic platform have separate privacy settings. Review those before processing participant data.

## For the person maintaining the installation

The portable Windows executable is a prototype without a signing certificate. To build it locally, use a fresh Python 3.11 environment with `requirements.txt` and PyInstaller 6.22.3, then run `python build_windows.py`. The output is `build/dist/Fireside.exe`. The source launcher also selects pinned macOS and Ubuntu binaries on Intel and ARM. Those operating systems still need hardware tests. The Docker path needs a Linux host with Python 3.10+ and Docker Compose v2.

The installer handles declared OpenAI-compatible, Anthropic Messages and Ollama connections. See [recognized settings](../setup_app/plan.py). The workflow uses a read-only plan, explicit application, a live model check and a separate subsequent client-call indicator. The identifier returned by a plan is a stale-plan check. It conveys no authority. The assistant must have the operator's permission before making changes.

Use `start` after reboot. To switch to a larger model or an existing inference service, use the [gateway configuration](../README.md#current-implementation-status) directly. Check that the selected backend performs local inference.

For a reproducible local exercise, use an empty disposable directory containing a private `.env` with `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `OPENAI_MODEL` set to fictional values. Run the [assistant workflow](../skills/fireside-setup/SKILL.md), reload those settings in an independent client, use a fictional request, check the output, then undo and compare the file byte for byte. Never use a production site as a test fixture.
