"""Shared by all gateway modules: settings from the environment, the call log, and the handle on the local language model."""
import os, time, json
from typing import Any
import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class Settings:
    llm_base = os.environ.get('FS_LLM_BASE', 'http://127.0.0.1:1234/v1')        # any OpenAI-compatible local server (LM Studio, llama.cpp, vLLM)
    llm_model = os.environ.get('FS_LLM_MODEL', '')                                # empty: first model the server lists
    embed_model = os.environ.get('FS_EMBED_MODEL', 'intfloat/multilingual-e5-large')
    log = os.environ.get('FS_LOG', os.path.join(HERE, 'calls.jsonl'))
    data = os.environ.get('FS_DATA', os.path.join(ROOT, 'data'))
    models = os.environ.get('FS_MODELS', os.path.join(ROOT, 'models'))
    # speech to text
    stt_model = os.environ.get('FS_STT_MODEL', 'small')                           # any faster-whisper model name, e.g. large-v3-turbo
    stt_threads = int(os.environ.get('FS_STT_THREADS', os.cpu_count() or 4))
    stt_beam = int(os.environ.get('FS_STT_BEAM', '1'))                            # 1 is fastest; 5 is the whisper default and a little more accurate
    # speaker separation (sherpa-onnx: pyannote segmentation 3.0 + speaker embedding, both ONNX on CPU)
    diar_embed = os.environ.get('FS_DIAR_EMBED', 'nemo_en_titanet_small.onnx')
    diar_threshold = float(os.environ.get('FS_DIAR_THRESHOLD', '0.5'))            # higher: fewer speakers
    diar_threads = int(os.environ.get('FS_DIAR_THREADS', '4'))                    # 4 was fastest on the Snapdragon X Elite under x64 emulation
    # anonymisation
    pii_model = os.environ.get('FS_PII_MODEL', 'urchade/gliner_multi_pii-v1')
    pii_min_score = float(os.environ.get('FS_PII_MIN_SCORE', '0.5'))              # the model's own score an entity needs to be reported
    pii_rescale = os.environ.get('FS_PII_RESCALE', '1') == '1'                    # see pii.py: report accepted entities with confidence 0.8 to 1.0
    # translation
    translate_parallel = int(os.environ.get('FS_TRANSLATE_PARALLEL', '2'))


S = Settings()
state: dict[str, Any] = {}


def log(kind: str, **kw):
    """One line per call: what was asked for, how long it took. No request content is stored."""
    with open(S.log, 'a', encoding='utf8') as f:
        f.write(json.dumps(dict(t=round(time.time(), 2), kind=kind, **kw)) + '\n')


async def llm_model() -> str:
    """Name of the model on the local server. Raises if the server is not reachable."""
    if S.llm_model:
        return S.llm_model
    if 'llm_model' not in state:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(S.llm_base + '/models')
            state['llm_model'] = r.json()['data'][0]['id']
    return state['llm_model']


def detect_language(text: str) -> tuple[str, float]:
    """Language of a text as (ISO 639-1 code, score 0..1), by the langdetect library (character n-grams, runs offline).
    Unreliable for texts of a few words."""
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0
    try:
        best = detect_langs(text)[0]
        return best.lang.split('-')[0], round(float(best.prob), 2)
    except Exception:
        return 'en', 0.0
