"""Speed of local speech-to-text on this machine. python stt_bench.py <audio> <seconds> <model> [<model> ...]
Prints audio seconds, wall seconds and the real-time factor per model, and the first words of the transcript."""
import subprocess, sys, time, json, os
import numpy as np
from faster_whisper import WhisperModel

src, secs, models = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
pcm = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '60', '-t', str(secs), '-i', src, '-f', 'f32le', '-ac', '1', '-ar', '16000', '-'], capture_output=True, check=True).stdout
audio = np.frombuffer(pcm, np.float32)
out = []
for name in models:
    t0 = time.time()
    m = WhisperModel(name, device='cpu', compute_type='int8', cpu_threads=os.cpu_count())
    load = time.time() - t0
    t0 = time.time()
    segs, info = m.transcribe(audio, beam_size=1, vad_filter=True)
    text = ' '.join(s.text.strip() for s in segs)
    wall = time.time() - t0
    r = dict(model=name, audio_s=round(len(audio) / 16000, 1), load_s=round(load, 1), wall_s=round(wall, 1), rtf=round(wall / (len(audio) / 16000), 2), lang=info.language, text=text[:160])
    print(json.dumps(r, ensure_ascii=False), flush=True)
    out.append(r)
    del m
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stt_bench_result.json'), 'w', encoding='utf8'), ensure_ascii=False, indent=1)
