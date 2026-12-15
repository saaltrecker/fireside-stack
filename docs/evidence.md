# What the prototype demonstrates

The [browser checks](browser-checks.md) cover a CONSUL translation, Pol.is moderator report and deliberAIde discussion summary. They identify the real components, test substitutes and factual failures for each workflow.

The question for a facilitator is whether a group can inspect how a local model represented each person. The [example](../examples/table.py) makes an omission visible even if the answer conforms to the requested JSON schema.

| Check | What a pass establishes | What remains open |
|---|---|---|
| Scripted five-turn example | The gateway accepts the structured request and the checker can match each response to a source. | A script supplies the answers. Model quality is unmeasured. |
| Missing objection | The checker flags an otherwise well-formed response that leaves out the only opponent. | Real participants may express more than one view or change their minds. |
| Local model mode | A specified server can be evaluated on the same turns without giving it the reference answers. | Each model and configuration needs a recorded run. Five examples cannot establish language-wide accuracy. |
| Offline interface suite | The gateway handles request formats, validation, failure cases and simulated upstream responses. | Live speech, masking, translation, embeddings and end-to-end civic platform deployments need separate validation. |

## Local verification on 14 December 2026

The Windows Python 3.11 run passed 159 offline tests and skipped two Unix-specific checks. The scripted example returned five source IDs and exit code 0. Removing the sole objection returned `missing S5 (oppose)` and exit code 1. The test runner issued one Starlette warning about future support for the HTTP client used by TestClient.

## Installer and integrations

The revised preview passed the [packaged tests](desktop-checks.md) on Windows ARM64 and Ubuntu 24.04 ARM64 in WSL 2. Both used pinned, cached assets. The new starter correctly classified all six fictional examples. The earlier, smaller model misclassified both transport proposals. The examples informed model selection. An independent test set is still needed. The Linux Python 3.12 environment also passed all 161 offline tests.

- On a Windows ARM64 laptop, the packaged executable selected the ARM64 CPU runtime and verified cached starter files. A separate client loaded the changed configuration, received an authentication error without a key and got "tree" for a fictional tree-planting question using the generated key. The call indicator changed only after the client request. Undo restored the original settings byte for byte. The first download from a clean machine still needs a usability test.
- The Pol.is Delphi topic-naming function at revision 06ac418 used ollama-python 0.6.1 through the authenticated gateway. It returned "bike lane protection and safe routes" from invented cycling comments. Tests now cover the empty tools array and omitted empty system content sent by the SDK. Check the actual label because the component can mark an error string as a model result.
- An independent town app reloaded its own settings and classified a fictional Saturday bus route. The previous Qwen3 0.6B starter returned Parks twice. Qwen3.5 2B Q4_K_M returned Transport before and after restart. The app reported no service during the stop. Undo restored the exact original bytes and closed the gateway. The assistant used a local fixture with cached files. No running city site was involved.
- The previous model failed six tests using the original CONSUL Democracy 2.6.1 translation prompt. The replacement model still mistranslated “library” as “package” with that prompt. The [translation adapter](../gateway/consul_translation.py) separates content from instructions. With the new starter, all 12 fictional inputs reached the requested language and the library example kept its negation and subject. Two results need review. The proposed trees moved from near the school to in front of it. A reference to bus fares became a less precise reference to bus prices. This was an HTTP test of the upstream prompt, without a Rails deployment or independent linguistic review.
- Docker Compose validated the private gateway configuration. Neither complete civic platform has been deployed for this test. See the [desktop checks](desktop-checks.md) for what ran on each operating system.
- The recorded-speech engine originally merged two generated voices. A second check over whole speech regions separated the tree proposal from the bus objection through local Whisper and sherpa-onnx. The original fixture and eight additional arrangements of two synthetic voices passed checks at the midpoint of each turn, including two single-voice controls. They informed the tuning. No independent accuracy result on real meetings is available. The additional check is limited to short, separated turns with repeated voices. Optional embedding and personal-data models need separate checks.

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
