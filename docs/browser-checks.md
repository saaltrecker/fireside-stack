# Testing Fireside from a civic platform

A working connection answers one question. Does the model return something that a person can safely use? We tested both by operating three web interfaces against fictional data on a Windows ARM64 laptop. All three reached local Qwen3.5 2B Q4_K_M. Two produced substantive errors.

```mermaid
flowchart LR
    subgraph Local["Test computer"]
        direction LR
        B["Browser"]
        B --> C["CONSUL proposal"]
        B --> P["Pol.is moderator and topic map"]
        B --> D["deliberAIde Studio"]
        C -->|"RubyLLM / Chat Completions"| F["Fireside gateway"]
        P -->|"Delphi / Ollama chat"| F
        D -->|"Azure SDK / deployment chat"| F
        F -->|"Local HTTP"| L["llama.cpp and local weights"]
    end
```

The test servers listened on loopback. Only server processes received the gateway key. The browser displayed fictional material and talked to the test applications. The model weights were already cached. This test did not audit every network connection on the host. A site with remote analytics, speech services or other providers needs its own network review.

## CONSUL Democracy

Open an English library proposal in Spanish, select **Traducir página**, wait for the pending message and reload. Switch to English and back to Spanish.

- Four requests reached the gateway through RubyLLM. The visible Spanish proposal kept the distinction between 3 and 30 Saturday sessions and the instruction to keep the library open on Sundays. Both language switches worked.
- An early test returned a Spanish browser title above an English proposal. We corrected fragment cache invalidation on the in-memory test record. Comparing the visible heading and body with the source caught the problem.
- The Rails fixture used the 2.6.1 proposal view, translation button, controller, caller, sanitizer and RubyLLM client. It supplied simplified surrounding navigation, storage and job execution. It did not exercise a complete municipal deployment. Other translation probes still showed errors in the meaning of “branches” and the day of the week.

## Pol.is

In **Reports**, choose **Include only moderator accepted comments**, select **Create report url**, expand the report and open its topic map. Select **All 3 together**, then **2 topics** and open individual comments. Switch between the keyword and model runs.

- The new report triggered three successful local Delphi naming calls for 12 invented comments. The fine topics described evening buses and Sunday library access. Selecting the library point displayed the corresponding comment from a working family.
- The combined label covered only library access and lost the transport issue. Another run included both. At a narrow viewport the map clipped labels. A human should check the underlying comments before publishing a report.
- The admin and topic map screens came from upstream revision `06ac418`. The test supplied a fictional moderator, report API, fixed clusters and map coordinates. A local test handler ran upstream cluster characterization and naming on report creation. Production scheduling, authentication, voting, clustering and storage remain unverified.

## deliberAIde

In **Studio**, open the five final transcript segments in German, Spanish, English and French. Select **Generate AI summary**, expand **Overview**, then use **Refresh**. Check the source text alongside the result and reload to check persistence.

- The browser used the Studio discussion page and API client. The application used its real discussion endpoints, summary service, PostgreSQL, authenticated Studio WebSocket and original Azure SDK in the final run. The local deployment returned a completion and the saved summary matched the database. An unconfirmed transcript segment stayed out of the model input.
- The stock prompt with the initial SDK adapter reversed a decision to keep a bridge open. A revised prompt and the native client still produced errors, including a claim of unanimity alongside a 17–8 tally. One response changed two buses per hour into a two-hour limit. These outputs fail the factual check.
- The original page could leave stale text on screen until reload. A separate experimental web patch invalidated the active discussion queries. A repeat **Refresh** then displayed the new result without manual navigation. This patch is outside the gateway.
- The web bundle used a test router and seeded session. Optional services including Co-Pilot, speech recognition and live recording were outside this test. The fixture used a local model alias. Full installation, accounting and end-to-end meeting capture remain open.

## Connecting an Azure-configurable chat client

Use the local gateway root as the Azure endpoint, the locally configured deployment name and the local gateway key. Keep cloud credentials out of this configuration. The client must allow a custom endpoint. An assistant should stop if the application has a fixed remote host or an unverified fallback.

```text
POST /openai/deployments/{deployment}/chat/completions?api-version=2024-10-01-preview
api-key: <local gateway key>
```

A deployment must exist in `FS_LLM_MODEL_ALIASES`. For example, `fireside-local=*` selects the local default in a manually configured instance. A specific target must resolve exactly. The desktop runtime already defines `fireside-local`. If a request includes a body model, it must match the path. This route also accepts `2024-10-21` and supports streaming. The existing bearer rules on `/v1` remain in force. This is a chat compatibility route only.

## Release criterion

Repeat each flow with the platform's real queue and storage in a disposable deployment. Test more than one generation and include negative cases. Review vote counts, negations, decisions, amounts, languages and minority positions against the source. Stop publication when a result changes meaning. Keep outputs in draft until a person checks them.
