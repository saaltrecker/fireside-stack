"""Local gateway: serves, on one machine, the interfaces an application normally gets from cloud AI services.

It speaks the same HTTP shapes as the hosted services (Azure OpenAI chat and embeddings, Azure AI Language PII,
Azure Translator, Azure Speech batch transcription), so an application can be pointed at it by changing endpoints,
without code changes. Behind each interface runs an open model on local hardware.

Status per interface is reported at GET /status. Nothing here calls out to the internet at request time.
Run: uvicorn app:app --port 8100   (settings via environment, see Settings)
"""
import os, time, json, uuid, asyncio
from typing import Any
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse


class Settings:
    llm_base = os.environ.get('FS_LLM_BASE', 'http://127.0.0.1:1234/v1')        # any OpenAI-compatible local server (LM Studio, llama.cpp, vLLM)
    llm_model = os.environ.get('FS_LLM_MODEL', '')                                # empty: first model the server lists
    embed_model = os.environ.get('FS_EMBED_MODEL', 'intfloat/multilingual-e5-large')
    stt_model = os.environ.get('FS_STT_MODEL', 'small')
    log = os.environ.get('FS_LOG', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calls.jsonl'))


S = Settings()
app = FastAPI(title='fireside-stack gateway')
_state: dict[str, Any] = {}


def log(kind: str, **kw):
    """One line per call: what was asked for, how long it took. No request content is stored."""
    with open(S.log, 'a', encoding='utf8') as f:
        f.write(json.dumps(dict(t=round(time.time(), 2), kind=kind, **kw)) + '\n')


async def llm_model() -> str:
    if S.llm_model:
        return S.llm_model
    if 'llm_model' not in _state:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(S.llm_base + '/models')
            _state['llm_model'] = r.json()['data'][0]['id']
    return _state['llm_model']


# ---------------------------------------------------------------- language model (chat completions)
DROP = ('reasoning_effort', 'reasoning', 'store', 'metadata', 'service_tier', 'prompt_cache_key', 'safety_identifier', 'user')


def adapt_chat(body: dict) -> dict:
    """Hosted reasoning models take parameters a local server does not know. Translate what has an equivalent, drop the rest."""
    b = {k: v for k, v in body.items() if k not in DROP}
    if 'max_completion_tokens' in b:
        b['max_tokens'] = b.pop('max_completion_tokens')
    for m in b.get('messages', []):
        if m.get('role') == 'developer':
            m['role'] = 'system'
    return b


async def chat(body: dict, deployment: str):
    b = adapt_chat(body)
    asked = b.get('model') or deployment
    b['model'] = await llm_model()
    t0 = time.time()
    if b.get('stream'):
        async def gen():
            async with httpx.AsyncClient(timeout=None) as c:
                async with c.stream('POST', S.llm_base + '/chat/completions', json=b) as r:
                    async for chunk in r.aiter_bytes():
                        yield chunk
            log('chat', asked=asked, model=b['model'], stream=True, s=round(time.time() - t0, 2))
        return StreamingResponse(gen(), media_type='text/event-stream')
    async with httpx.AsyncClient(timeout=900) as c:
        r = await c.post(S.llm_base + '/chat/completions', json=b)
    j = r.json()
    u = j.get('usage') or {}
    log('chat', asked=asked, model=b['model'], s=round(time.time() - t0, 2), tokens_in=u.get('prompt_tokens'), tokens_out=u.get('completion_tokens'),
        schema=bool(body.get('response_format')), tools=len(body.get('tools') or []), status=r.status_code)
    if r.status_code == 200:
        j['model'] = asked            # callers check the name they asked for
    return JSONResponse(j, status_code=r.status_code)


@app.post('/openai/deployments/{deployment}/chat/completions')      # Azure OpenAI shape
async def azure_chat(deployment: str, req: Request):
    return await chat(await req.json(), deployment)


@app.post('/openai/v1/chat/completions')                            # Azure v1 and plain OpenAI shape
@app.post('/v1/chat/completions')
async def openai_chat(req: Request):
    return await chat(await req.json(), '')


# ---------------------------------------------------------------- embeddings
def embedder():
    if 'embed' not in _state:
        from sentence_transformers import SentenceTransformer
        _state['embed'] = SentenceTransformer(S.embed_model, device='cpu')
    return _state['embed']


def fit_dims(vec, dims):
    """Callers may ask for a fixed size (deliberAIde's database columns hold 1536 numbers). A shorter local vector is padded with zeros,
    which leaves cosine similarity between two local vectors unchanged; a longer one is cut and re-normalised."""
    import numpy as np
    v = np.asarray(vec, dtype='float32')
    if dims and len(v) < dims:
        v = np.concatenate([v, np.zeros(dims - len(v), dtype='float32')])
    elif dims and len(v) > dims:
        v = v[:dims]; v = v / (np.linalg.norm(v) or 1.0)
    return v.tolist()


async def embeddings(body: dict, deployment: str):
    inp = body.get('input')
    texts = [inp] if isinstance(inp, str) else list(inp)
    t0 = time.time()
    vecs = await asyncio.to_thread(lambda: embedder().encode(['query: ' + t for t in texts], normalize_embeddings=True))
    dims = body.get('dimensions')
    data = [dict(object='embedding', index=i, embedding=fit_dims(v, dims)) for i, v in enumerate(vecs)]
    log('embeddings', asked=body.get('model') or deployment, model=S.embed_model, n=len(texts), dims=dims, s=round(time.time() - t0, 2))
    return dict(object='list', data=data, model=body.get('model') or deployment, usage=dict(prompt_tokens=0, total_tokens=0))


@app.post('/openai/deployments/{deployment}/embeddings')
async def azure_embeddings(deployment: str, req: Request):
    return await embeddings(await req.json(), deployment)


@app.post('/openai/v1/embeddings')
@app.post('/v1/embeddings')
async def openai_embeddings(req: Request):
    return await embeddings(await req.json(), '')


# ---------------------------------------------------------------- status
@app.get('/status')
async def status():
    out = dict(chat='not reachable', embeddings=S.embed_model + (' (loaded)' if 'embed' in _state else ' (loads on first call)'),
               speech_to_text='not built yet', speaker_separation='not built yet', anonymisation='not built yet', translation='not built yet',
               image_generation='not built yet')
    try:
        out['chat'] = await llm_model() + ' via ' + S.llm_base
    except Exception as e:
        out['chat'] = 'not reachable at %s (%s)' % (S.llm_base, type(e).__name__)
    return out
