"""Speed and output of local speaker separation. python diar_bench.py <wav 16 kHz mono> [threshold] [embedding.onnx ...]
Prints wall seconds, real-time factor and the speaker turns per embedding model."""
import os, sys, time, json
import soundfile as sf
import sherpa_onnx

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'diar')
wav = sys.argv[1]
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
embs = sys.argv[3:] or ['nemo_en_titanet_small.onnx', 'wespeaker_en_voxceleb_resnet34_LM.onnx']
audio, sr = sf.read(wav, dtype='float32')
assert sr == 16000 and audio.ndim == 1
for emb in embs:
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=os.path.join(ROOT, 'sherpa-onnx-pyannote-segmentation-3-0', 'model.onnx')),
            num_threads=int(os.environ.get("FS_THREADS", os.cpu_count()))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=os.path.join(ROOT, emb), num_threads=int(os.environ.get("FS_THREADS", os.cpu_count()))),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=thr),
        min_duration_on=0.3, min_duration_off=0.5)
    t0 = time.time()
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    load = time.time() - t0
    t0 = time.time()
    res = sd.process(audio).sort_by_start_time()
    wall = time.time() - t0
    turns = [(round(r.start, 1), round(r.end, 1), r.speaker) for r in res]
    print(json.dumps(dict(emb=emb, thr=thr, audio_s=round(len(audio) / sr, 1), load_s=round(load, 1), wall_s=round(wall, 1), rtf=round(wall / (len(audio) / sr), 3),
                          speakers=len({t[2] for t in turns}), turns=turns)), flush=True)
