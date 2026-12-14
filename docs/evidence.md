# What the prototype demonstrates

The question for a facilitator is whether a group can inspect how a local model represented each person. The [example](../examples/table.py) makes an omission visible even if the answer conforms to the requested JSON schema.

| Check | What a pass establishes | What remains open |
|---|---|---|
| Scripted five-turn example | The gateway accepts the structured request and the checker can match each response to a source. | A script supplies the answers. Model quality is unmeasured. |
| Missing objection | The checker flags an otherwise well-formed response that leaves out the only opponent. | Real participants may express more than one view or change their minds. |
| Local model mode | A specified server can be evaluated on the same turns without giving it the reference answers. | Each model and configuration needs a recorded run. Five examples cannot establish language-wide accuracy. |
| Offline interface suite | The gateway handles request formats, validation, failure cases and simulated upstream responses. | Live speech, masking, translation, embeddings and end-to-end civic platform deployments need separate validation. |

## Local verification on 14 December 2026

The Windows Python 3.11 run passed all 107 offline tests in a fresh virtual environment. The scripted example returned five source IDs and exit code 0. Removing the sole objection returned `missing S5 (oppose)` and exit code 1. The test runner issued one Starlette warning about future support for the HTTP client used by TestClient.

## Installer and integrations

- On a Windows ARM64 laptop, the packaged executable selected the ARM64 CPU runtime and verified cached starter files. A separate client loaded the changed configuration, received an authentication error without a key and got "tree" for a fictional tree-planting question using the generated key. The call indicator changed only after the client request. Undo restored the original settings byte for byte. The first download from a clean machine still needs a usability test.
- The Pol.is Delphi topic-naming function at revision 06ac418 used ollama-python 0.6.1 through the authenticated gateway. It returned "bike lane protection and safe routes" from invented cycling comments. Tests now cover the empty tools array and omitted empty system content sent by the SDK. Check the actual label because the component can mark an error string as a model result.
- Using CONSUL Democracy 2.6.1's translation prompt with an English sentence about park hours and target de returned the output instruction instead of a German translation. The Qwen3 0.6B starter is a connection test. It has not qualified for translation.
- Docker Compose validated the generated private gateway configuration. Neither complete civic platform has been deployed for this test. The macOS and Linux runtime selections are untested on hardware.
- The optional recorded-speech adapter transcribed a short synthetic recording locally. Clustering merged two generated voices into one. This does not establish speaker accuracy. Optional embedding and personal-data models need separate checks.

## Read the source before the score

| Turn | Language | Reference position | Reason |
|---|---|---|---|
| S1 | German | Support | Summer shade |
| S2 | Spanish | Support | A garden for the local school |
| S3 | English | Conditional | Keep an accessible drop-off by the entrance |
| S4 | Arabic | Support | A safe place for children to play |
| S5 | Turkish | Oppose | No bus home after the night shift |

The example preserves the original words, including the condition and the objection. The labels are a small test fixture. A facilitator should let participants correct the interpretation before anyone uses it in a decision.

## Record a local result

Run the [local model command](../README.md#try-your-own-model) with the exact ID exposed by your server. Keep the output and exit code even if the model fails. Record the gateway revision, model source and quantization, server version, hardware, available memory and network settings. Repeat the run to check consistency. The request time excludes startup and warm-up.

The example uses invented statements and writes gateway metadata to a temporary directory. A separately managed model server may retain its own logs. Keep private recordings, prompts and real participant data out of public test reports.

The [platform guide](platform-ai-tests.md) describes the additional tests needed for CONSUL Democracy and Pol.is. A compatible endpoint alone does not demonstrate a working deployment.
