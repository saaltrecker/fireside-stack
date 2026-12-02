# Low-Memory Local AI Integration Test Plan: Consul Democracy and Pol.is

This runbook describes how to verify that the built-in AI features of **Consul Democracy** (upstream tag `2.6.1`) and **Pol.is** (upstream branch `edge`) run against a local language model served through the `fireside-stack` gateway on a memory-constrained laptop, using configuration changes only wherever possible.

## 1. Verification boundary (what is verified vs. pending)

- **Verified by running offline tests:** Gateway model-name aliasing (`FS_LLM_MODEL_ALIASES`), requested-model call logging (`requested_model`, `aliased`), `POST /v1/chat/completions`, `GET /v1/models`, `POST /v1/messages` (Anthropic Messages subset), `POST /api/chat`, and `GET /api/tags` (Ollama subset) were tested against a scripted fake upstream server via `pytest` (`89 passed`, including `tests/test_aliases.py`, `tests/test_anthropic.py`, and `tests/test_ollama.py`).
- **Verified by reading upstream source code and pinned SDKs:** Every route, environment variable, secret key, model name, wire payload, and container definition referenced below was verified directly in:
  - Consul Democracy `2.6.1` (`0f268cbe6c1253fc13f4f2fc0613f032e8a502a5`, cloned at `$HOME/dev/consul-upstream`) and its pinned `ruby_llm` `1.9.2` (`bf218bd9`) and `pexels` `0.5.0`.
  - Pol.is `edge` (`06ac418fba9a9a6e3752bce70d11e53405c32ec2`, cloned at `$HOME/dev/polis-upstream`) and its pinned `openai` `4.104.0`, `@anthropic-ai/sdk` `0.110.0`, `ollama` `0.6.1`, and Rust crate `queue-rs/polis-topic-names`.
- **Not yet run (the purpose of this plan):** Neither Docker stack, nor the live gateway, nor a real local model server (`llama-server` / LM Studio) has been booted end-to-end yet. Expected RAM figures and build times below are **estimates** (except Consul's ~16-minute initial Docker build time, noted from an earlier build on this machine).

---

## 2. Memory discipline and execution order

Run **one platform stack at a time** so the local LLM runtime and containers never compete for RAM:

1. Start the local model server (`llama-server` or LM Studio) on the host with a single modest quantised model (for example a 4B–8B Q4 model, ~3–6 GiB RAM/VRAM) and disable just-in-time model loading / idle eviction.
2. Start the `fireside-stack` gateway on the host (port `8100`, ~60–100 MiB RAM).
3. Run **Suite A (Consul Democracy `2.6.1`)** -> capture evidence -> stop Consul (`docker compose down`).
4. Run **Suite B (Pol.is `edge`)** in two memory-bounded phases -> capture evidence -> stop Pol.is (`docker compose down`).

Do **not** start unused Pol.is services (`ollama`, `delphi-shadow*`, `delphi-derived-worker`, `polis-api*`, `coordinator-idle`, `localstack`, `import-worker`, `dynamodb-admin`, `ses-local`, `client-participation-alpha`, `db-backup`).

---

## 3. Step 0: Start the local model server and gateway (host)

### 3.1 Local model server

Run either `llama-server` (default `http://127.0.0.1:8080/v1`) or LM Studio's local server (default `http://127.0.0.1:1234/v1`) with one chat model already loaded. Verify it answers `GET /v1/models` and note the exact model ID string (called `<LOCAL_MODEL_ID>` below).

### 3.2 `fireside-stack` gateway

Docker containers reach the host gateway via `http://host.docker.internal:8100`. Because containers connect from the Docker virtual bridge rather than host `127.0.0.1`, `uvicorn` must bind `0.0.0.0` (or the Docker bridge IP). **Set `FS_API_KEY` whenever binding `0.0.0.0`** so the port is not left unauthenticated on your LAN, and configure the same token as the platform's dummy API key (`openai_api_key`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).

> **Note for Pol.is Ollama topic naming (`POST /api/chat`, `GET /api/tags`):** `delphi/umap_narrative/llm_factory_constructor/model_provider.py` calls `ollama.Client(host=...)` without an `Authorization` header. During Suite B Phase 2 (`delphi`), either leave `FS_API_KEY` unset while firewalling port `8100` to host + Docker bridge only, or bind `--host` strictly to the Docker host-gateway interface rather than a LAN interface.

**PowerShell (Windows host, from `$HOME/dev/fireside-stack`):**

```powershell
$env:FS_CHAT_ENGINE = "upstream"
$env:FS_LLM_BASE = "http://127.0.0.1:8080/v1"          # or http://127.0.0.1:1234/v1 for LM Studio
$env:FS_LLM_MODEL = "<LOCAL_MODEL_ID>"
$env:FS_LLM_MODEL_ALIASES = "gpt-4o=*,gpt-4o-mini=*,claude-opus-4-8=*,claude-sonnet-5=*,claude-haiku-5-5=*,llama3.1:8b=*,llama3=*"
$env:FS_API_KEY = "local-test-key"                    # omit only for Suite B2 Ollama if bound to Docker bridge
$env:FS_LOG_PATH = ".\data\platform-tests-calls.jsonl"
$env:FS_CHAT_DEADLINE_S = "180"

python -m uvicorn gateway.app:app `
  --host 0.0.0.0 --port 8100 --no-access-log --log-level warning
```

**Bash (Linux / WSL / macOS host):**

```bash
FS_CHAT_ENGINE=upstream \
FS_LLM_BASE=http://127.0.0.1:8080/v1 \
FS_LLM_MODEL="<LOCAL_MODEL_ID>" \
FS_LLM_MODEL_ALIASES='gpt-4o=*,gpt-4o-mini=*,claude-opus-4-8=*,claude-sonnet-5=*,claude-haiku-5-5=*,llama3.1:8b=*,llama3=*' \
FS_API_KEY=local-test-key \
FS_LOG_PATH=./data/platform-tests-calls.jsonl \
FS_CHAT_DEADLINE_S=180 \
uvicorn gateway.app:app --host 0.0.0.0 --port 8100 --no-access-log --log-level warning
```

### 3.3 Gateway readiness smoke check

```powershell
Invoke-RestMethod http://127.0.0.1:8100/healthz
Invoke-RestMethod -Headers @{ Authorization = "Bearer local-test-key" } http://127.0.0.1:8100/status
Invoke-RestMethod -Headers @{ Authorization = "Bearer local-test-key" } http://127.0.0.1:8100/v1/models
Invoke-RestMethod -Headers @{ Authorization = "Bearer local-test-key" } http://127.0.0.1:8100/api/tags
```

Expected: `status: "ok"`, `jobs.chat.available: true`, `jobs.chat.engine: "openai-compatible upstream"`, and both `/v1/models` and `/api/tags` include `<LOCAL_MODEL_ID>` plus the configured aliases.

---

## 4. Suite A: Upstream Consul Democracy `2.6.1`

Repository: `$HOME/dev/consul-upstream` (tag `2.6.1`, commit `0f268cbe`).

### 4.1 Containers, estimated RAM, and build time

- **Containers (2 total, from stock `docker-compose.yml`):**
  1. `database` (`postgres:14.19-trixie`)
  2. `app` (Rails 7.2 / Ruby `3.4.11-trixie` development server on port `3000`)
  - No separate worker container is needed in `development`: `config/initializers/delayed_job_config.rb` sets `Delayed::Worker.delay_jobs = false` whenever `Rails.env.local?`, so `RemoteTranslation` runs synchronously inside the web request.
- **Estimated RAM:** ~1.0–1.5 GiB combined (PostgreSQL ~150–250 MiB, Rails dev server ~800 MiB–1.2 GiB).
- **Estimated initial build time:** ~15–20 minutes (~16 minutes observed on an earlier build). `Dockerfile` installs Debian packages, Chromium + `chromium-driver` (for E2E tests), Node via `node-build`, all Ruby gems (`bundle install`), and `npm install`. Leave `Dockerfile` unmodified to keep the test strictly zero-code-change.

### 4.2 Why OpenAI + `openai_api_base` instead of Ollama

Verified in `consul-upstream` + `ruby_llm` `1.9.2`:
- `app/components/admin/settings/llm_configuration_tab_component.rb:18-25` populates the Admin UI **Model** dropdown from `RubyLLM.models.by_provider(provider.downcase.to_sym)` without ever calling `RubyLLM.models.refresh!`.
- In `ruby_llm` `1.9.2`'s bundled `lib/ruby_llm/models.json`, `openai` lists **120** models (including `gpt-4o` and `gpt-4o-mini`), whereas `ollama` lists **0** models (`[]`). Choosing `Ollama` in Admin leaves the Model dropdown empty.
- Using provider `OpenAI` with `openai_api_base: "http://host.docker.internal:8100/v1"` and selecting `gpt-4o` (or `gpt-4o-mini`) in Admin works **100% settings-only through the stock UI** via `FS_LLM_MODEL_ALIASES`.

### 4.3 Configuration (settings files only, no code changes)

In `$HOME/dev/consul-upstream`:

1. Copy `config/database.yml.example` -> `config/database.yml` (if not already present).
2. Copy `config/secrets.yml.example` -> `config/secrets.yml`.
3. Edit `config/secrets.yml`:
   - Under `llm: &llm` (top of file), add:
     ```yaml
     llm: &llm
       openai_api_key: "local-test-key"
       openai_api_base: "http://host.docker.internal:8100/v1"
     ```
   - Under `apis: &apis`, set `pexels_access_key`:
     - **Option 1 (full end-to-end UI for AI Image Suggestions):** paste a free Pexels API key (requires outbound HTTPS to `api.pexels.com` for stock photo search; the LLM query-generation step still runs locally).
     - **Option 2 (fully offline proof of the LLM step only):** set `pexels_access_key: "dummy-offline-key"`. This unlocks the Admin toggle (`llm_configuration_tab_component.rb:42-44`). When triggered, the local LLM call executes first (`image_suggestions/llm/client.rb:19`) and succeeds in `calls.jsonl`, before `Pexels.search` (`line 22`) fails with a Pexels API error.
   - **Important gotcha in `config/secrets.yml.example`:** The stock `development:` block (lines 29–44) includes `<<: *maps` but omits `<<: *apis` (only `staging`, `preproduction`, and `production` include it). Add `<<: *apis` under `development:`:
     ```yaml
     development:
       ...
       <<: *maps
       <<: *apis
     ```
   - Note: `http_basic_auth` is not included under `development:` by default, so browser HTTP Basic Auth will not prompt unless you merge `<<: *http_basic_auth`.
4. **Linux Docker Engine note (not needed on Windows Docker Desktop):** `consul-upstream/docker-compose.yml` does not set `extra_hosts: ["host.docker.internal:host-gateway"]`. Windows/macOS Docker Desktop resolves `host.docker.internal` automatically; on native Linux Docker Engine, pass a compose override adding `extra_hosts: ["host.docker.internal:host-gateway"]` to `app`.

### 4.4 Start, seed, and configure Admin settings

```powershell
cd $HOME/dev/consul-upstream
$env:POSTGRES_PASSWORD = "consul-dev-password"

docker compose build
docker compose up -d database
docker compose run --rm app bundle exec rails db:create db:migrate
docker compose run --rm app bundle exec rails db:dev_seed
docker compose up -d app
```

Verify Consul is serving on `http://localhost:3000`:
1. Sign in as the seeded admin: `admin@consul.dev` / `12345678` (verified in `db/dev_seeds/users.rb:3,23`).
2. Open **Admin -> Settings -> Global Settings -> LLM Settings** (or `/admin/settings#tab-llm-configuration`).
3. Set:
   - **Provider:** `OpenAI`
   - **Model:** `gpt-4o` (or `gpt-4o-mini`)
   - Enable **Use LLM for translations** (`llm.use_llm_for_translations`).
   - Enable **Use AI image suggestions** (`llm.use_ai_image_suggestions`).
   - Save.
4. Ensure at least two languages are enabled under **Admin -> Settings -> Global Settings** (for example `en` and `es` or `de`; `db:dev_seed` enables multiple locales).

### 4.5 Feature tests, evidence, and pass/fail criteria

#### Test A1: LLM Content Translation
- **Trigger:**
  1. Open any seeded Debate or Proposal created in English (for example `/proposals`).
  2. Switch the site language selector in the header to another enabled locale (for example `Español` or `Deutsch`) that lacks a translation for that item.
  3. Click **Translate page** (`POST /remote_translations`). Because `Delayed::Worker.delay_jobs = false` in development, the page refreshes after the synchronous translation calls complete.
- **Evidence to capture:**
  - Matching entries in `FS_LOG_PATH` (`platform-tests-calls.jsonl`) showing `job: "chat"`, `requested_model: "gpt-4o"` (or `"gpt-4o-mini"`), `model: "<LOCAL_MODEL_ID>"`, `aliased: true`, `outcome: "ok"`, `status_code: 200` (multiple sequential calls per resource: title, summary, description, etc.).
  - Screenshot or saved HTML of the translated proposal/debate page in Consul.
  - Consul `docker compose logs app` excerpt showing `POST /remote_translations` without error.
- **Pass criteria:** Translated fields appear in the target language in Consul; every gateway log line has `outcome: "ok"` and `model: "<LOCAL_MODEL_ID>"`; zero outbound requests to `api.openai.com`.
- **Fail criteria:** RubyLLM error / HTTP 4xx/5xx in Rails logs; empty or raw-reasoning (`<think>...</think>`) text saved into translated fields; any attempt to contact `api.openai.com`.

#### Test A2: AI Image Suggestions (Budget Investment)
- **Trigger:**
  1. Navigate to an open Participatory Budget (`/budgets`) and click **Create a budget investment** (only Budget Investments wire the AI image-suggestion button, `app/components/budgets/investments/form_component.html.erb:41`).
  2. Fill in a concrete **Title** and **Description** (for example "Protected bike lanes on Main Street").
  3. Click **Add image**, then click **Suggest an image with AI** (`POST /image_suggestions`).
- **Evidence to capture:**
  - Matching entry in `platform-tests-calls.jsonl` with `job: "chat"`, `requested_model: "gpt-4o"` (or `"gpt-4o-mini"`), `model: "<LOCAL_MODEL_ID>"`, `aliased: true`, `outcome: "ok"`, `status_code: 200`.
  - With a real Pexels key: screenshot of returned stock photo suggestions in the Consul modal.
  - Offline (dummy Pexels key): `platform-tests-calls.jsonl` confirming the LLM search-query call succeeded (`outcome: "ok"`) + Rails log confirming the failure happened strictly after the LLM step in `ImageSuggestions::Pexels` (`Pexels::APIError`).
- **Pass criteria:** Gateway logs `outcome: "ok"` for the search-query completion; with a Pexels key, stock photo candidates render in the UI.
- **Fail criteria:** Toggle remains disabled (indicates `<<: *apis` missing under `development:` or blank `pexels_access_key`); gateway call fails or returns empty text (`empty_completion`).

### 4.6 Teardown before Pol.is

```powershell
cd $HOME/dev/consul-upstream
docker compose down
```

---

## 5. Suite B: Upstream Pol.is `edge`

Repository: `$HOME/dev/polis-upstream` (branch `edge`, commit `06ac418f`, release `v2.51.0`).

### 5.1 One-time local auth prerequisites (verified in `oidc-simulator/README.md`)

1. Install `mkcert`, run `mkcert -install`, and generate local TLS certificates in `%USERPROFILE%\.simulacrum\certs` (or `~/.simulacrum/certs`):
   ```bash
   mkdir -p ~/.simulacrum/certs
   cd ~/.simulacrum/certs
   mkcert -cert-file localhost.pem -key-file localhost-key.pem localhost 127.0.0.1 ::1 oidc-simulator host.docker.internal
   cp "$(mkcert -CAROOT)/rootCA.pem" ~/.simulacrum/certs/
   ```
2. Generate participant JWT keys (`server/keys/jwt-private.pem` and `server/keys/jwt-public.pem`):
   ```bash
   cd $HOME/dev/polis-upstream
   make generate-jwt-keys
   ```
   (Or run the OpenSSL commands directly if `make` is unavailable on Windows.)

### 5.2 Exact `.env` configuration (settings only, no code changes)

In `$HOME/dev/polis-upstream`, copy `example.env` to `.env` and set/append the following keys:

```dotenv
# Local gateway for OpenAI (narrative reports default: model=openai)
OPENAI_API_KEY=local-test-key
OPENAI_BASE_URL=http://host.docker.internal:8100/v1

# Local gateway for Anthropic (collective statements + narrative reports model=claude)
# Note: Anthropic SDK appends /v1/messages itself, so do NOT include /v1 here.
ANTHROPIC_API_KEY=local-test-key
ANTHROPIC_BASE_URL=http://host.docker.internal:8100

# Leave GEMINI_API_KEY blank so handle_GET_topics skips cleanly with []
GEMINI_API_KEY=

# Local gateway for Delphi topic naming (older Python path via Ollama endpoints)
# Note: Ollama client appends /api/tags and /api/chat, so do NOT include /v1 here.
LLM_PROVIDER=ollama
OLLAMA_HOST=http://host.docker.internal:8100
OLLAMA_MODEL=llama3.1:8b

# Local DynamoDB endpoint reachable from containers in polis-net
DYNAMODB_ENDPOINT=http://dynamodb:8000

# Lower Delphi container memory ceiling from 16g default for laptop testing
DELPHI_CONTAINER_MEMORY=4g
DELPHI_POLLER_CONTAINER_MEMORY=2g
```

Notes verified from code:
- `server` loads `.env` via `env_file: .env` (`docker-compose.yml:103-104`) and defines `extra_hosts: ["host.docker.internal:host-gateway"]` (`lines 126-127`). Both `openai@4.104.0` (`OPENAI_BASE_URL`) and `@anthropic-ai/sdk@0.110.0` (`ANTHROPIC_BASE_URL`) honour these environment variables automatically.
- `delphi` has no `env_file`, but `docker-compose.yml:168,183-185,218-219` explicitly forwards `LLM_PROVIDER`, `OLLAMA_HOST`, `OLLAMA_MODEL`, and `extra_hosts: ["host.docker.internal:host-gateway"]`.
- `oidc-simulator/rules/add-custom-claims.js:60-68` automatically attaches `https://pol.is/delphi_enabled: true` to `admin@polis.test` (`Te$tP@ssw0rd*`), satisfying `isDelphiEntitled` under default `POLIS_DELPHI_ENTITLEMENT=claim`.
- `server/src/routes/delphi/generationOwner.ts:90-103` also requires the caller to be the conversation `owner` (or listed in `ADMIN_UIDS`, e.g. `ADMIN_UIDS=[1]`).

### 5.3 Phase B1: Server-only tests (Narrative Reports + Collective Statement)

#### Containers, estimated RAM, and build time
- **Containers (4 minimal, or 6 with browser UI):**
  - Minimal API set: `postgres`, `dynamodb`, `oidc-simulator`, `server`
  - Optional browser UI: add `file-server`, `nginx-proxy`
  - **Do not start** `ollama`, `delphi`, `localstack`, `minio`, `import-worker`, `dynamodb-admin`, `ses-local`, or any `delphi-shadow*` / `polis-api*` service.
- **Estimated RAM:** ~1.5–2.5 GiB total (`postgres` ~200 MiB, `dynamodb` JVM `-Xmx1G` ~400–900 MiB, `server` ~300–500 MiB, `oidc-simulator` ~150 MiB).
- **Estimated initial build time:** ~3–5 minutes for `postgres`, `server`, and `oidc-simulator` (`dynamodb` pulls a prebuilt image).

#### Startup command (API-only minimal set)

```powershell
cd $HOME/dev/polis-upstream
docker compose --profile postgres --profile local-services `
  -f docker-compose.yml -f docker-compose.dev.yml `
  up -d --build postgres dynamodb oidc-simulator server
```

#### Create the required DynamoDB tables (important gotcha)

`delphi/create_dynamodb_tables.py` creates `Delphi_CollectiveStatement` and `Delphi_CommentHierarchicalClusterAssignments`, but it does **not** create `report_narrative_store` (documented in `server/characterization/delphi/tables.cjs:5`). Without `report_narrative_store`, `GET /api/v3/reportNarrative` returns HTTP `503` (`polis_err_report_storage_not_ready`).

Create the three needed tables directly against `http://dynamodb:8000` from inside the running `server` container (using the already-installed `@aws-sdk/client-dynamodb`, without needing the `delphi` container built yet):

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml exec server node -e "
const { DynamoDBClient, CreateTableCommand } = require('@aws-sdk/client-dynamodb');
const c = new DynamoDBClient({
  region: 'us-east-1',
  endpoint: 'http://dynamodb:8000',
  credentials: { accessKeyId: 'minioadmin', secretAccessKey: 'minioadmin' }
});
const tables = [
  {
    TableName: 'report_narrative_store',
    KeySchema: [{ AttributeName: 'rid_section_model', KeyType: 'HASH' }, { AttributeName: 'timestamp', KeyType: 'RANGE' }],
    AttributeDefinitions: [{ AttributeName: 'rid_section_model', AttributeType: 'S' }, { AttributeName: 'timestamp', AttributeType: 'S' }],
    BillingMode: 'PAY_PER_REQUEST'
  },
  {
    TableName: 'Delphi_CollectiveStatement',
    KeySchema: [{ AttributeName: 'zid_topic_jobid', KeyType: 'HASH' }],
    AttributeDefinitions: [{ AttributeName: 'zid_topic_jobid', AttributeType: 'S' }, { AttributeName: 'zid', AttributeType: 'S' }, { AttributeName: 'created_at', AttributeType: 'S' }],
    GlobalSecondaryIndexes: [{ IndexName: 'zid-created_at-index', KeySchema: [{ AttributeName: 'zid', KeyType: 'HASH' }, { AttributeName: 'created_at', KeyType: 'RANGE' }], Projection: { ProjectionType: 'ALL' } }],
    BillingMode: 'PAY_PER_REQUEST'
  },
  {
    TableName: 'Delphi_CommentHierarchicalClusterAssignments',
    KeySchema: [{ AttributeName: 'conversation_id', KeyType: 'HASH' }, { AttributeName: 'comment_id', KeyType: 'RANGE' }],
    AttributeDefinitions: [{ AttributeName: 'conversation_id', AttributeType: 'S' }, { AttributeName: 'comment_id', AttributeType: 'N' }],
    BillingMode: 'PAY_PER_REQUEST'
  }
];
Promise.all(tables.map(t => c.send(new CreateTableCommand(t)).catch(e => { if (e.name !== 'ResourceInUseException') throw e; }))).then(() => console.log('DynamoDB tables ready'));
"
```

#### Seed minimal conversation, report, and math data

To give `reportNarrative` and `collectiveStatement` realistic input without running a large live conversation:
1. Obtain a bearer access token for `admin@polis.test` (`Te$tP@ssw0rd*`) via `oidc-simulator` (`https://localhost:3000/oauth/token` or browser sign-in if `file-server` + `nginx-proxy` are up), and create a conversation + report via the API (`POST /api/v3/conversations`, `POST /api/v3/reports`) or insert a small fixture conversation (e.g., 10–15 comments, 10 participants in 2 opinion groups, votes, and one `math_main` row under `math_env = 'dev'`) in Postgres.
   - If you prefer `math-python` to compute `math_main` instead of inserting a fixture row, build `delphi` first (Phase B2) and run `math-python` briefly on the seeded conversation, then stop `math-python` immediately afterward.
2. For Test B1b (`collectiveStatement`), also insert one topic's comment assignments into `Delphi_CommentHierarchicalClusterAssignments` (or let Phase B2's `run_delphi.py` populate it first, then run Test B1b).

#### Test B1a: Narrative Report (`GET /api/v3/reportNarrative`)
- **Trigger (OpenAI default path):**
  ```bash
  curl -i -H "Authorization: Bearer <ADMIN_JWT>" \
    "http://localhost:5000/api/v3/reportNarrative?report_id=<REPORT_ID>&model=openai&noCache=true"
  ```
- **Trigger (Anthropic optional path):**
  ```bash
  curl -i -H "Authorization: Bearer <ADMIN_JWT>" \
    "http://localhost:5000/api/v3/reportNarrative?report_id=<REPORT_ID>&model=claude&noCache=true"
  ```
- **What happens:** Pol.is streams progress pings (`POLIS-PING: ...`) followed by `|||`-delimited JSON blocks for four sections: `group_informed_consensus`, `uncertainty_narrative`, `participant_groups` (all 3 hit the local gateway), and `topics` (`handle_GET_topics`, which catches `polis_err_gemini_api_key_not_set` and returns `[]` without failing the report).
- **Evidence to capture:**
  - `platform-tests-calls.jsonl`: 3 entries per run:
    - For `model=openai`: `job: "chat"`, `requested_model: "gpt-4o"`, `model: "<LOCAL_MODEL_ID>"`, `aliased: true`, `outcome: "ok"`.
    - For `model=claude`: `job: "anthropic_messages"`, `requested_model: "claude-sonnet-5"`, `model: "<LOCAL_MODEL_ID>"`, `aliased: true`, `outcome: "ok"`.
  - Saved HTTP response body showing populated narrative sections for `group_informed_consensus`, `uncertainty_narrative`, and `participant_groups`.
- **Pass criteria:** HTTP `200`, all 3 LLM-backed sections return narrative text without error, and 3 matching `outcome: "ok"` lines appear in `platform-tests-calls.jsonl` with zero outbound cloud API traffic.
- **Fail criteria:** HTTP `401`/`403` (entitlement or ownership), HTTP `503` `polis_err_report_storage_not_ready` (`report_narrative_store` missing), HTTP `500` / timeout (`FS_CHAT_DEADLINE_S` too low for prompt size), or invalid model output breaking section parsing.

#### Test B1b: Collective Statement (`POST /api/v3/collectiveStatement`)
- **Trigger:**
  ```bash
  curl -i -X POST \
    -H "Authorization: Bearer <ADMIN_JWT>" \
    -H "Content-Type: application/json" \
    -d '{
      "report_id": "<REPORT_ID>",
      "topic_key": "<TOPIC_KEY>",
      "topic_name": "<TOPIC_NAME>",
      "qualifying_tids": [0, 1, 2],
      "group_consensus": {"0": 0.92, "1": 0.88, "2": 0.85}
    }' \
    "http://localhost:5000/api/v3/collectiveStatement"
  ```
  (Use 3+ comment IDs that exist in Postgres `comments`/`votes` and in DynamoDB `Delphi_CommentHierarchicalClusterAssignments` under `conversation_id = "<ZID>"` and matching `topic_key`.)
- **Evidence to capture:**
  - `platform-tests-calls.jsonl`: entry with `job: "anthropic_messages"`, `requested_model: "claude-opus-4-8"`, `model: "<LOCAL_MODEL_ID>"`, `aliased: true`, `outcome: "ok"`, `status_code: 200`.
  - Saved HTTP JSON response containing `status: "success"`, `collective_statement`, and `statement_key`.
- **Pass criteria:** HTTP `200` with `status: "success"` and valid parsed `collective_statement` JSON (no fence-parsing failure), persisted in `Delphi_CollectiveStatement`, and logged at the gateway as `requested_model: "claude-opus-4-8"` -> `model: "<LOCAL_MODEL_ID>"`.
- **Fail criteria:** `status: "error"` due to non-JSON output from the local model (`JSON.parse` failure in `collectiveStatement.ts:177-196`), HTTP `401`/`403`, or missing topic assignments.

### 5.4 Phase B2: Delphi Topic Naming (older Python path via Ollama endpoints)

Stop `server` and `oidc-simulator` first if RAM is tight (keep only `postgres` and `dynamodb`, or stop all other containers if running the targeted Python invocation below).

#### Build options, estimated RAM, and build time
- **Build with CPU-only PyTorch** (`USE_CPU_TORCH=true` in `delphi/Dockerfile:66,102-110`) to avoid pulling multi-gigabyte CUDA wheels:
  ```powershell
  cd $HOME/dev/polis-upstream
  docker compose -f docker-compose.yml -f docker-compose.dev.yml build --build-arg USE_CPU_TORCH=true delphi
  ```
- **Estimated initial build time:** ~10–20 minutes. `delphi/Dockerfile` compiles four Rust binaries in `queue-rs`, installs CPU PyTorch + scientific Python packages via `uv`, and downloads the pinned ~627 MB local embedding model `ibm-granite/granite-embedding-311m-multilingual-r2` into the image.
- **Estimated runtime RAM:**
  - Full `run_delphi.py` run (granite embeddings + UMAP + EVoC + topic naming): ~2.0–3.5 GiB peak (bounded by `DELPHI_CONTAINER_MEMORY=4g`).
  - Targeted `topic_naming.py` one-shot call (skipping embeddings/UMAP): ~250–400 MiB.
- **Note on `FS_API_KEY`:** Remember Section 3.2 — `ollama.Client` in `model_provider.py` does not send an `Authorization` header. Ensure the gateway allows local Docker-bridge access to `/api/tags` and `/api/chat` for this phase.
- **Do NOT start the `ollama` container.** `delphi` talks directly to `http://host.docker.internal:8100`.

#### Test B2a (full pipeline, lowest container count — no MinIO needed)
Run `run_delphi.py` as a one-shot container with `DELPHI_SKIP_DATAMAPPLOT=1` (skips S3/MinIO uploads, `run_delphi.py:16-20`) after creating all DynamoDB tables via `create_dynamodb_tables.py`:

```powershell
docker compose --profile postgres --profile local-services `
  -f docker-compose.yml -f docker-compose.dev.yml `
  run --rm --no-deps --entrypoint "" `
  -e DELPHI_SKIP_DATAMAPPLOT=1 `
  -e DELPHI_LOCAL_OUTPUT_CLEANUP=1 `
  delphi bash -c "
    python create_dynamodb_tables.py --endpoint-url http://dynamodb:8000 --region us-east-1 &&
    ./scripts/setup_ollama.sh &&
    ./run_delphi.py --zid=<ZID> --verbose
  "
```

#### Test B2b (ultra-low-RAM isolation of `topic_naming.py` + `setup_ollama.sh`)
If even 3 GiB for the embedding/UMAP stages is tight, verify the exact upstream `setup_ollama.sh` + `OllamaProvider` + `generate_cluster_topic_labels` code path directly inside the `delphi` container (~300 MiB RAM, no Postgres/DynamoDB needed):

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml `
  run --rm --no-deps --entrypoint "" delphi bash -c "
    ./scripts/setup_ollama.sh &&
    python -c \"
from umap_narrative.topic_naming import generate_cluster_topic_labels
origins = {}
labels = generate_cluster_topic_labels(
    cluster_characteristics={0: {'top_words': ['bike', 'lanes', 'safety'], 'sample_comments': ['Build protected bike lanes on Main Street.']}},
    comment_texts=['Build protected bike lanes on Main Street.', 'Safe cycling routes encourage commuting.'],
    layer=[0, 0],
    layer_idx=0,
    conversation_name='City Mobility',
    name_topics=True,
    origins=origins,
)
print('LABELS:', labels)
print('ORIGINS:', origins)
\"
  "
```

- **Evidence to capture:**
  - `setup_ollama.sh` stdout confirming it detected `"name":"llama3.1:8b"` from `GET /api/tags` and skipped `/api/pull`.
  - `platform-tests-calls.jsonl`:
    - `job: "ollama"`, `outcome: "ok"`, `status_code: 200`, `sizes.models >= 1` (from `GET /api/tags`, called by `setup_ollama.sh` and `OllamaProvider._validate_connection`).
    - `job: "ollama"`, `requested_model: "llama3.1:8b"`, `model: "<LOCAL_MODEL_ID>"`, `aliased: true`, `outcome: "ok"`, `status_code: 200` (from `POST /api/chat`).
  - Printed `LABELS` and `ORIGINS` showing `origins[0] == "model"` (not `"fallback"`).
- **Pass criteria:** `setup_ollama.sh` exits `0` without calling `/api/pull`; `origins` reports `"model"` (not keyword `"fallback"`); every `/api/chat` and `/api/tags` call logs `outcome: "ok"` in `platform-tests-calls.jsonl`.
- **Fail criteria:** `setup_ollama.sh` tries to pull from `/api/pull` (404); `OllamaProvider` raises connection/auth error; `origins` reports `"fallback"`.

### 5.5 Optional standalone contract check B3: `polis-topic-names` Rust binary (not settings-only in integrated runs)

The new Rust topic namer (`/usr/local/bin/polis-topic-names` inside the `delphi` image) cannot be redirected in integrated Pol.is runs without changing Rust code (Section 6). However, it exposes a test-only CLI flag `--api-base` (`queue-rs/polis-topic-names/src/main.rs:17,54`). Once the `delphi` image is built, you can optionally verify that our `POST /v1/messages` `output_config.format` JSON-schema path satisfies the real binary by running:

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml `
  run --rm --no-deps --entrypoint "" `
  -e DELPHI_NAMING_ANTHROPIC_API_KEY=local-test-key `
  delphi /usr/local/bin/polis-topic-names name `
    --in /path/to/hierarchy.json `
    --out /tmp/names.json `
    --namer '{"provider":"anthropic","model":"claude-haiku-5-5","prompt":"polis-topic-names/1","thinking":"off"}' `
    --api-base http://host.docker.internal:8100/v1
```

Record any such run explicitly as a **standalone CLI flag check, not a settings-only Pol.is integration**.

### 5.6 Teardown

```powershell
cd $HOME/dev/polis-upstream
docker compose --profile postgres --profile local-services `
  -f docker-compose.yml -f docker-compose.dev.yml down
```

---

## 6. Features that cannot run settings-only (code changes required)

| Platform & feature | Why settings-only fails (verified in source) | Smallest change needed |
|---|---|---|
| **Consul Democracy `2.6.1` — AI Image Suggestions (photo search offline)** | `ImageSuggestions::Pexels` (`app/lib/image_suggestions/pexels.rb:9-19`, `pexels` `0.5.0`) hardcodes `https://api.pexels.com` with no base-URL setting. The LLM query-generation step runs locally settings-only, but stock-photo retrieval still contacts Pexels unless swapped out. | Add a configurable stock-photo base URL or local photo adapter in `app/lib/image_suggestions/pexels.rb`. |
| **Consul Democracy `2.6.1` — Choosing `Ollama` in Admin UI** | `app/components/admin/settings/llm_configuration_tab_component.rb:18-25` populates the Model dropdown via `RubyLLM.models.by_provider(:ollama)`, which returns `[]` in `ruby_llm` `1.9.2` because Consul never calls `RubyLLM.models.refresh!`. (Not a blocker overall because `OpenAI` + `openai_api_base` works settings-only.) | Call `RubyLLM.models.refresh!` or allow free-text model input for local providers in `llm_configuration_tab_component.rb`. |
| **Pol.is `edge` — Narrative Report 4th section (`getTopicsFromRID`)** | `server/src/report_experimental/topics-example/index.ts:56-97` hardcodes `GoogleAIModel(config.geminiApiKey, "gemini-exp-1206")` and `"gemini-1.5-flash-8b"` via `@tevko/sensemaking-tools` with no base-URL override. Leaving `GEMINI_API_KEY` unset causes `handle_GET_topics` to return `[]` cleanly while the other 3 sections succeed. | Replace `GoogleAIModel` with an OpenAI-compatible client (honouring `OPENAI_BASE_URL`) or a configurable base URL in `topics-example/index.ts`. |
| **Pol.is `edge` — Batch Narrative Reports (`POST /api/v3/delphi/batchReports`)** | `delphi/umap_narrative/801_narrative_report_batch.py:886,1027` and `803_check_batch_status.py:63,92,137` use Anthropic's asynchronous Message Batches API (`/v1/messages/batches`) rather than `/v1/messages`, and `docker-compose.yml:163-200` does not forward `ANTHROPIC_BASE_URL` into the `delphi` container. | Forward `ANTHROPIC_BASE_URL` to `delphi` in `docker-compose.yml` and either implement minimal `/v1/messages/batches` endpoints in the gateway or add a synchronous local-client mode in `801_narrative_report_batch.py`. |
| **Pol.is `edge` — New Rust Topic Namer (`queue-rs/polis-topic-names`) in integrated runs** | `namer.rs:12-37,89-96` restricts provider to `Anthropic` or `Bedrock` and model to `claude-haiku-5-5` / `claude-sonnet-5-5`; `client.rs:33,48-50` hardcodes `https://api.anthropic.com/v1`; `main.rs:17,54,125-127` reads `--api-base` only from CLI args (never an env var), and `delphi/umap_narrative/topic_namer.py:374` never passes `--api-base`. Also enforces a USD cost cap (`DELPHI_NAMING_RUN_MAX_USD`) and `anthropic-version: 2026-10-21`. | Read an optional `DELPHI_NAMING_API_BASE` (or `ANTHROPIC_BASE_URL`) env var in `queue-rs/polis-topic-names/src/main.rs:110-127` and forward it to `delphi` / `delphi-shadow` in `docker-compose.yml` (~5 lines of Rust, reusing `claude-haiku-5-5` via gateway alias). For arbitrary local model IDs without USD caps, add a local provider variant in `namer.rs`, `client.rs`, `prompt.rs`, `topic_namer.py`, and `queue-rs/src/shadow/plan.rs`. |
