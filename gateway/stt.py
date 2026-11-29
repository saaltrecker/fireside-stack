"""Speech to text with speaker separation.

Engine: faster-whisper (model from FS_STT_MODEL, word timestamps) for the words, and sherpa-onnx speaker diarisation
(pyannote segmentation 3.0 + a speaker embedding model, both ONNX, CPU) for who spoke when. Each word gets the speaker
whose turn it falls into; consecutive words of one speaker inside one whisper segment form a phrase.

Two interfaces on the same engine:
  Azure Speech batch transcription, REST v3.2 (also answers under v3.1)
    POST   /speechtotext/v3.2/transcriptions                 create job (contentUrls: http(s) URL, file:// URL or local path)
    GET    /speechtotext/v3.2/transcriptions/{id}            status: NotStarted | Running | Succeeded | Failed
    GET    /speechtotext/v3.2/transcriptions/{id}/files      result files; kind "Transcription" has links.contentUrl
    GET    /speechtotext/v3.2/transcriptions/{id}/files/{n}/content     the result JSON (recognizedPhrases ...)
    DELETE /speechtotext/v3.2/transcriptions/{id}
  OpenAI shape
    POST   /v1/audio/transcriptions                          multipart: file, language?, diarize? (default true),
                                                             response_format? (json | verbose_json | text)
Jobs run one at a time in a background thread. State is kept in memory and under data/transcriptions/<id>/.
"""
import os, re, json, time, uuid, shutil, queue, threading, subprocess, asyncio
from datetime import datetime, timezone
import httpx
import numpy as np
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from core import S, state, log

router = APIRouter()
JOBS_DIR = os.path.join(S.data, 'transcriptions')
SEG_MODEL = os.path.join(S.models, 'diar', 'sherpa-onnx-pyannote-segmentation-3-0', 'model.onnx')
_engine_lock = threading.Lock()          # one transcription at a time; the CPU is the bottleneck
_jobs: dict[str, dict] = {}
_queue: 'queue.Queue[str]' = queue.Queue()


# ---------------------------------------------------------------- engine
def whisper():
    if 'whisper' not in state:
        from faster_whisper import WhisperModel
        state['whisper'] = WhisperModel(S.stt_model, device='cpu', compute_type='int8', cpu_threads=S.stt_threads)
    return state['whisper']


def diarizer():
    if 'diar' not in state:
        import sherpa_onnx
        emb = S.diar_embed if os.path.isabs(S.diar_embed) else os.path.join(S.models, 'diar', S.diar_embed)
        for p in (SEG_MODEL, emb):
            if not os.path.exists(p):
                raise RuntimeError('speaker separation model missing: %s (run: python gateway/fetch_models.py)' % p)
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=SEG_MODEL), num_threads=S.diar_threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb, num_threads=S.diar_threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=S.diar_threshold),
            min_duration_on=0.3, min_duration_off=0.5)
        state['diar'] = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    return state['diar']


def decode(path: str) -> np.ndarray:
    """Any audio or video file to 16 kHz mono samples, by ffmpeg."""
    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'], capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError('ffmpeg could not read the audio: ' + p.stderr.decode('utf8', 'replace')[-300:])
    return np.frombuffer(p.stdout, np.float32)


def pick_language(audio: np.ndarray, candidates: list[str]) -> str | None:
    """Among the candidate languages, the one whisper finds most likely in the first 30 seconds. One language per file."""
    langs = list(dict.fromkeys(c.split('-')[0].lower() for c in candidates))
    if len(langs) == 1:
        return langs[0]
    _, _, probs = whisper().detect_language(audio[:30 * 16000])
    ranked = [l for l, _ in probs if l in langs]
    return ranked[0] if ranked else None


def lexical(word: str) -> str:
    return re.sub(r'^\W+|\W+$', '', word.strip()).lower()


def speaker_of(start: float, end: float, turns: list[tuple[float, float, int]]) -> int:
    best, best_ov, near, near_d = None, 0.0, turns[0][2], 1e9
    mid = (start + end) / 2
    for a, b, spk in turns:
        ov = min(end, b) - max(start, a)
        if ov > best_ov:
            best, best_ov = spk, ov
        d = 0 if a <= mid <= b else min(abs(mid - a), abs(mid - b))
        if d < near_d:
            near, near_d = spk, d
    return best if best is not None else near


def transcribe(audio: np.ndarray, language: str | None = None, diarize: bool = True) -> dict:
    """Returns dict(language, duration, phrases=[dict(start, end, text, speaker, confidence, words=[dict(word, start, end, confidence)])], timings).
    speaker is 1, 2, ... in order of first appearance, or None without speaker separation."""
    with _engine_lock:
        t0 = time.time()
        segs, info = whisper().transcribe(audio, language=language, beam_size=S.stt_beam, vad_filter=True, word_timestamps=True)
        segs = list(segs)
        t_stt = time.time() - t0
        turns, t_diar = [], 0.0
        if diarize and segs:
            t0 = time.time()
            turns = [(r.start, r.end, r.speaker) for r in diarizer().process(audio).sort_by_start_time()]
            t_diar = time.time() - t0
    phrases, numbering = [], {}
    for seg in segs:
        words = [dict(word=w.word, start=float(w.start), end=float(w.end), confidence=round(float(w.probability), 3)) for w in (seg.words or [])]
        if not words:
            continue
        spk = [speaker_of(w['start'], w['end'], turns) if turns else None for w in words]
        runs = []                                    # consecutive words of one speaker
        for w, s in zip(words, spk):
            if runs and runs[-1][0] == s:
                runs[-1][1].append(w)
            else:
                runs.append([s, [w]])
        merged = []                                  # a single stray word at a turn boundary joins its neighbour
        for s, ws in runs:
            if merged and len(ws) < 2:
                merged[-1][1].extend(ws)
            elif merged and len(merged[-1][1]) < 2:
                merged[-1][1].extend(ws); merged[-1][0] = s
            else:
                merged.append([s, ws])
        for s, ws in merged:
            if s is not None and s not in numbering:
                numbering[s] = len(numbering) + 1
            phrases.append(dict(start=ws[0]['start'], end=ws[-1]['end'], text=''.join(w['word'] for w in ws).strip(), speaker=numbering.get(s),
                                confidence=round(sum(w['confidence'] for w in ws) / len(ws), 3), words=ws))
    return dict(language=info.language, duration=len(audio) / 16000, phrases=phrases, speakers=len(numbering),
                timings=dict(stt_s=round(t_stt, 1), diar_s=round(t_diar, 1)))


# ---------------------------------------------------------------- Azure batch transcription shape
def now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def ticks(sec: float) -> int:
    return int(round(sec * 10_000_000))


def iso(sec: float) -> str:
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return 'PT' + ('%dH' % h if h else '') + ('%dM' % m if m else '') + ('%.2fS' % s).replace('.00S', 'S')


def azure_result(r: dict, source: str, locale: str, with_words: bool) -> dict:
    phrases = []
    for p in r['phrases']:
        lex = ' '.join(filter(None, (lexical(w['word']) for w in p['words'])))
        best = dict(confidence=p['confidence'], lexical=lex, itn=lex, maskedITN=lex, display=p['text'])
        if with_words:
            best['words'] = [dict(word=lexical(w['word']), offset=iso(w['start']), duration=iso(w['end'] - w['start']), offsetInTicks=ticks(w['start']),
                                  durationInTicks=ticks(w['end'] - w['start']), confidence=w['confidence']) for w in p['words'] if lexical(w['word'])]
        ph = dict(recognitionStatus='Success', channel=0, offset=iso(p['start']), duration=iso(p['end'] - p['start']), offsetInTicks=ticks(p['start']),
                  durationInTicks=ticks(p['end'] - p['start']), locale=locale, nBest=[best])
        if p['speaker'] is not None:
            ph['speaker'] = p['speaker']
        phrases.append(ph)
    full = ' '.join(p['text'] for p in r['phrases'])
    full_lex = ' '.join(p['nBest'][0]['lexical'] for p in phrases)
    return dict(source=source, timestamp=now(), durationInTicks=ticks(r['duration']), duration=iso(r['duration']),
                combinedRecognizedPhrases=[dict(channel=0, lexical=full_lex, itn=full_lex, maskedITN=full_lex, display=full)],
                recognizedPhrases=phrases)


def to_locale(lang: str, wanted: list[str]) -> str:
    for c in wanted:
        if c.split('-')[0].lower() == lang:
            return c
    return lang


def fetch(src: str, workdir: str) -> str:
    """A content URL to a local file. Local paths and file:// URLs are read in place."""
    if re.match(r'^https?://', src, re.I):
        dst = os.path.join(workdir, 'source.bin')
        with httpx.stream('GET', src, timeout=300, follow_redirects=True) as r:
            if r.status_code != 200:
                raise RuntimeError('could not download the audio: HTTP %d' % r.status_code)
            with open(dst, 'wb') as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        return dst
    path = re.sub(r'^file:/+(?=[A-Za-z]:)|^file://', '', src)
    if not os.path.isfile(path):
        raise RuntimeError('audio file not found')
    return path


def save(job: dict):
    with open(os.path.join(JOBS_DIR, job['id'], 'job.json'), 'w', encoding='utf8') as f:
        json.dump(job, f)


def load_jobs():
    """Jobs from earlier runs. A job that was still running when the gateway stopped is marked failed."""
    if state.get('stt_jobs_loaded'):
        return
    state['stt_jobs_loaded'] = True
    os.makedirs(JOBS_DIR, exist_ok=True)
    for d in os.listdir(JOBS_DIR):
        p = os.path.join(JOBS_DIR, d, 'job.json')
        if os.path.isfile(p) and d not in _jobs:
            job = json.load(open(p, encoding='utf8'))
            if job['status'] in ('NotStarted', 'Running'):
                job.update(status='Failed', error=dict(code='Interrupted', message='the gateway was restarted while this job was running'), lastActionDateTime=now())
                save(job)
            _jobs[d] = job


def run_job(job: dict):
    workdir = os.path.join(JOBS_DIR, job['id'])
    props = job.get('properties') or {}
    t0 = time.time()
    job.update(status='Running', lastActionDateTime=now()); save(job)
    info = dict(model=S.stt_model, files=len(job['contentUrls']))
    try:
        speakers = ((props.get('diarization') or {}).get('speakers') or {})
        diarize = bool(props.get('diarizationEnabled') or props.get('diarization')) and speakers.get('maxCount', 2) != 1
        candidates = ((props.get('languageIdentification') or {}).get('candidateLocales')) or [job['locale']]
        audio_s = stt_s = diar_s = 0.0
        files = []
        for n, src in enumerate(job['contentUrls']):
            path = fetch(src, workdir)
            audio = decode(path)
            if path.startswith(workdir):
                os.remove(path)                       # the downloaded copy is not kept
            with _engine_lock:
                lang = pick_language(audio, candidates)
            r = transcribe(audio, lang, diarize)
            res = azure_result(r, src, to_locale(r['language'], candidates), props.get('wordLevelTimestampsEnabled', False))
            name = 'contenturl_%d.json' % n
            with open(os.path.join(workdir, name), 'w', encoding='utf8') as f:
                json.dump(res, f, ensure_ascii=False)
            files.append(dict(name=name, kind='Transcription', size=os.path.getsize(os.path.join(workdir, name))))
            audio_s += r['duration']; stt_s += r['timings']['stt_s']; diar_s += r['timings']['diar_s']
            info.update(speakers=r['speakers'], lang=r['language'])
        job.update(status='Succeeded', files=files, durationInTicks=ticks(audio_s))
        info.update(audio_s=round(audio_s, 1), stt_s=round(stt_s, 1), diar_s=round(diar_s, 1), diarize=diarize)
    except Exception as e:
        job.update(status='Failed', error=dict(code=type(e).__name__, message=str(e)[:500]))
        info.update(error=type(e).__name__)
    job['lastActionDateTime'] = now()
    if os.path.isdir(workdir):                        # the job may have been deleted while it ran
        save(job)
    wall = time.time() - t0
    log('stt_batch', status=job['status'], s=round(wall, 1), rtf=round(wall / info['audio_s'], 2) if info.get('audio_s') else None, **info)


def worker():
    while True:
        job = _jobs.get(_queue.get())
        if job and job['status'] == 'NotStarted':
            run_job(job)


def base(req: Request, ver: str) -> str:
    return str(req.base_url).rstrip('/') + '/speechtotext/' + ver


def public(job: dict, req: Request, ver: str) -> dict:
    me = base(req, ver) + '/transcriptions/' + job['id']
    props = dict(job.get('properties') or {})
    if job.get('durationInTicks') is not None:
        props['durationInTicks'] = job['durationInTicks']
    if job.get('error'):
        props['error'] = job['error']
    out = {'self': me, 'model': {'self': 'local:faster-whisper/' + S.stt_model}, 'links': {'files': me + '/files'}, 'properties': props,
           'lastActionDateTime': job['lastActionDateTime'], 'status': job['status'], 'createdDateTime': job['createdDateTime'], 'locale': job['locale'],
           'displayName': job.get('displayName', '')}
    if job.get('error'):
        out['error'] = job['error']                    # Azure nests this under properties; deliberAIde reads it at the top level
    return out


def get_job(job_id: str) -> dict:
    load_jobs()
    if job_id not in _jobs:
        raise HTTPException(404, detail=dict(code='NotFound', message='transcription not found'))
    return _jobs[job_id]


@router.post('/speechtotext/{ver}/transcriptions', status_code=201)
async def create(ver: str, req: Request):
    body = await req.json()
    urls = body.get('contentUrls') or []
    if not urls or not body.get('locale'):
        raise HTTPException(400, detail=dict(code='InvalidPayload', message='contentUrls and locale are required'))
    load_jobs()
    job = dict(id=str(uuid.uuid4()), status='NotStarted', createdDateTime=now(), lastActionDateTime=now(), displayName=body.get('displayName', ''),
               locale=body['locale'], properties=body.get('properties') or {}, contentUrls=urls)
    os.makedirs(os.path.join(JOBS_DIR, job['id']), exist_ok=True)
    _jobs[job['id']] = job
    save(job)
    if 'stt_worker' not in state:
        state['stt_worker'] = threading.Thread(target=worker, daemon=True)
        state['stt_worker'].start()
    _queue.put(job['id'])
    out = public(job, req, ver)
    return JSONResponse(out, status_code=201, headers={'Location': out['self']})


@router.get('/speechtotext/{ver}/transcriptions')
async def list_jobs(ver: str, req: Request):
    load_jobs()
    return dict(values=[public(j, req, ver) for j in _jobs.values()])


@router.get('/speechtotext/{ver}/transcriptions/{job_id}')
async def status(ver: str, job_id: str, req: Request):
    return public(get_job(job_id), req, ver)


@router.get('/speechtotext/{ver}/transcriptions/{job_id}/files')
async def files(ver: str, job_id: str, req: Request):
    job = get_job(job_id)
    me = base(req, ver) + '/transcriptions/' + job_id + '/files/'
    return dict(values=[{'self': me + str(n), 'name': f['name'], 'kind': f['kind'], 'properties': {'size': f['size']}, 'createdDateTime': job['lastActionDateTime'],
                         'links': {'contentUrl': me + str(n) + '/content'}} for n, f in enumerate(job.get('files') or [])])


@router.get('/speechtotext/{ver}/transcriptions/{job_id}/files/{n}/content')
async def file_content(ver: str, job_id: str, n: int):
    job = get_job(job_id)
    fl = job.get('files') or []
    if not 0 <= n < len(fl):
        raise HTTPException(404, detail=dict(code='NotFound', message='file not found'))
    with open(os.path.join(JOBS_DIR, job_id, fl[n]['name']), 'rb') as f:
        return Response(f.read(), media_type='application/json')


@router.delete('/speechtotext/{ver}/transcriptions/{job_id}', status_code=204)
async def delete(ver: str, job_id: str):
    get_job(job_id)
    _jobs.pop(job_id, None)
    shutil.rmtree(os.path.join(JOBS_DIR, job_id), ignore_errors=True)
    return Response(status_code=204)


# ---------------------------------------------------------------- OpenAI shape
@router.post('/v1/audio/transcriptions')
@router.post('/openai/v1/audio/transcriptions')
async def openai_transcriptions(req: Request):
    form = await req.form()
    up = form.get('file')
    if up is None or not hasattr(up, 'read'):
        raise HTTPException(400, detail='multipart field "file" is required')
    language = (form.get('language') or '').split('-')[0].lower() or None
    diarize = str(form.get('diarize', 'true')).lower() not in ('false', '0', 'no')
    fmt = form.get('response_format') or 'json'
    with_words = 'word' in form.getlist('timestamp_granularities[]')
    tmp = os.path.join(S.data, 'transcriptions', 'upload_' + uuid.uuid4().hex)
    t0 = time.time()
    try:
        with open(tmp, 'wb') as f:
            f.write(await up.read())
        audio = await asyncio.to_thread(decode, tmp)
    except RuntimeError as e:
        raise HTTPException(400, detail=str(e))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    r = await asyncio.to_thread(transcribe, audio, language, diarize)
    wall = time.time() - t0
    log('stt', model=S.stt_model, audio_s=round(r['duration'], 1), s=round(wall, 1), rtf=round(wall / max(r['duration'], 0.1), 2), diarize=diarize,
        speakers=r['speakers'], lang=r['language'], **r['timings'])
    text = ' '.join(p['text'] for p in r['phrases'])
    if fmt == 'text':
        return PlainTextResponse(text)
    segments = [dict(id=i, start=round(p['start'], 2), end=round(p['end'], 2), text=p['text'], speaker=('speaker_%d' % p['speaker']) if p['speaker'] else None)
                for i, p in enumerate(r['phrases'])]
    out = dict(text=text, language=r['language'], duration=round(r['duration'], 2), segments=segments)
    if with_words:
        out['words'] = [dict(word=w['word'].strip(), start=round(w['start'], 2), end=round(w['end'], 2)) for p in r['phrases'] for w in p['words']]
    return out


def status_lines() -> dict:
    load_jobs()
    running = sum(1 for j in _jobs.values() if j['status'] in ('NotStarted', 'Running'))
    diar_ready = os.path.exists(SEG_MODEL)
    return dict(
        speech_to_text='faster-whisper %s, int8, CPU (%s); Azure batch transcription v3.2 and /v1/audio/transcriptions; %d job(s) waiting or running, %d stored'
                       % (S.stt_model, 'loaded' if 'whisper' in state else 'loads on first call', running, len(_jobs)),
        speaker_separation='sherpa-onnx: pyannote segmentation 3.0 + %s, CPU (%s)'
                           % (S.diar_embed, 'loaded' if 'diar' in state else 'loads on first call' if diar_ready else 'MODEL FILES MISSING, run gateway/fetch_models.py'))
