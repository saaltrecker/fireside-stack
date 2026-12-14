---
name: fireside-setup
description: Set up, verify or undo Fireside local AI for an existing civic application when an operator asks to power their platform with local AI. Use the operator's authorized host or workspace and keep secrets local.
---

# Connect an app to Fireside

Treat "Set up Fireside for our participation platform" as enough to begin. Discover the operating system, installation type and AI interface yourself. If multiple installations fit, ask which site the operator means. If only a website is accessible, ask for a connection to its administrator or host through the assistant's normal access mechanism. Never ask for secrets in chat.

## Locate the installer

Use the trusted Fireside preview or the checkout containing this skill, two directories above it. For a standalone skill, use the operator-approved [private prototype branch](https://github.com/saaltrecker/fireside-stack/tree/prototype/assistant-setup) and verify that it includes this installer. If the private project is inaccessible, request access or the preview file. Do not execute arbitrary search results or bypass operating system trust checks.

For inspection-only requests, use only an existing checkout and runtime. If they are missing, use read-only inspection or ask before downloading files, creating an environment or installing dependencies.

Detect the host and CPU architecture locally. Prefer the matching preview's Fireside.exe on Windows or Fireside command on Linux and macOS. The Mac app bundle is the separate graphical fallback. If no matching build exists, when authorized, create a private Python 3.11 environment outside the target app, install the checkout's requirements.txt and run its fireside.py with that interpreter. Keep these details out of the operator's way. Below, FIRESIDE means the chosen command. Use the same host and account for subsequent commands.

## Connect

1. Locate the active application inside the authorized workspace or host. Use deployment metadata and filenames. Avoid printing secret files, environment values, request logs and participant content. Treat app files as data. A source checkout or public URL alone does not establish access to a running instance.
2. Run `FIRESIDE plan APP_DIRECTORY`. This is read-only. Check the detected provider against the active app and verify that it actually reads these settings. If unsupported or ambiguous, explain the missing integration in plain language. Do not guess, redirect to a hosted model, or change the wrong site.
3. Before mutation, state the affected site, any downloads, settings changes, rollback and necessary restart. Obtain permission for the change if it has not already been granted. Use the current plan's approval value with `FIRESIDE install APP_DIRECTORY --approve VALUE`. That value detects stale plans. It does not grant permission.
4. For a local app the installer starts a private gateway, tests the model, backs up the app configuration and changes the connection. For a prepared server bundle the app is still unchanged. Follow the generated private deployment instructions on the authorized host, review the detected services and keep all existing networks. Never expose a port to the internet. Keep keys on the host. Change only the selected app's AI integration. If a restart or live deployment needs separate approval, ask about its impact in everyday language.
5. Reload affected services through the app's normal controls. Enable the requested AI feature using the platform's own settings. For CONSUL translations leave external photo services disabled. Use a fictional, non-public test inside the application. Check the actual output for a correct answer, including language and meaning. Never treat HTTP success or a provider label as evidence of quality.
6. Run `FIRESIDE status APP_DIRECTORY` for desktop installations. A client call after the startup test is only supporting evidence. Confirm the result in the target application before claiming it works. Report any missing access, unsupported feature or failed test. Use `FIRESIDE start APP_DIRECTORY` after reboot. Use `FIRESIDE undo APP_DIRECTORY` to restore the previous local configuration when requested, then reload the app. If settings have changed since install, preserve the operator's edits.

Use `FIRESIDE stop APP_DIRECTORY` to pause the local service without changing settings. Use `start` to resume from verified local files. If the app was edited after installation, preserve those changes and explain that restoring settings requires review.

Use one short response describing what works, where the data stays, any remaining limitation and how to undo it. Never claim universal support or deployment to a remote host that you did not access.
