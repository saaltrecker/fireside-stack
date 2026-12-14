# Verify a desktop preview

An operator can give the [setup request](assistant-install.md) to their assistant. These checks are for maintainers with a disposable test host. Use a fresh Python 3.11 or 3.12 environment with Tk, install `requirements.txt` and PyInstaller 6.22.3, and build on the target operating system with `python build_desktop.py`.

| Host | Expected runtime file | Evidence from the development laptop |
| --- | --- | --- |
| Windows ARM64 | `llama-b12858-bin-win-cpu-arm64.zip` | Packaged x64 launcher and native ARM64 inference tested |
| Windows x64 | `llama-b12858-bin-win-cpu-x64.zip` | Selection tested only |
| Ubuntu 24.04 ARM64 | `llama-b12858-bin-ubuntu-arm64.tar.gz` | Packaged command and inference tested inside WSL 2 |
| Ubuntu x64 | `llama-b12858-bin-ubuntu-x64.tar.gz` | Selection tested only |
| macOS Apple Silicon | `llama-b12858-bin-macos-arm64.tar.gz` | Selection and archive inspected, native test pending |
| macOS Intel | `llama-b12858-bin-macos-x64.tar.gz` | Selection and archive inspected, native test pending |

Linux runtime compatibility beyond the tested distribution needs separate verification. The Mac build includes a command-line executable and a Finder bundle. The previews have no publisher signature or notarization.

Run the following checks, substituting the runtime filename from the table and appending `.exe` on Windows.

```sh
python scripts/smoke_desktop.py --source fireside.py --expect-runtime RUNTIME_FILE
python scripts/smoke_desktop.py --executable build/dist/Fireside --expect-runtime RUNTIME_FILE
```

The first command checks detection and rejection of outdated approval in a disposable home. It needs no model. The second runs the packaged program, downloads the pinned assets, checks the generated connection from an independent client, rejects missing and invalid credentials and verifies six proposal labels and a parks question. It stops and restarts the service, asks the parks and bus questions again and confirms byte-for-byte restoration after undo. Use `--cache DIRECTORY` to reuse verified downloads instead. This also checks that the plan recognizes the cached files. A clean run on a new host still needs network access to the model and runtime repositories.

For the desktop fallback, open the executable with no arguments, or open the app bundle on macOS. Select the disposable application, inspect the proposed download, connect, use the app to test a fictional proposal, and undo. Record any operating system trust or permissions warning. Do not bypass these protections.

The [optional native workflow](../.github/workflows/desktop-smoke.yml) uses standard GitHub runners. Before enabling jobs, check included runner time and artifact storage. The private prototype branch can request full builds with the exact marker `[test-desktops]` in a push commit message. Manual dispatch is available when the workflow exists on the default branch. The default manual check only verifies planning. Explicitly enable real smoke tests for the full check. Artifacts expire after seven days. The routine offline suite runs separately on each push.

A passing fixture establishes that the local connection works for that task. Test the actual feature and inspect its output separately before connecting any community data.
