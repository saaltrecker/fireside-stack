"""Download the open speaker-separation models (no licence gate) into fireside-stack/models/diar.
Run once: python gateway/fetch_models.py
- pyannote segmentation 3.0, exported to ONNX by the sherpa-onnx project (MIT)
- a speaker embedding model in ONNX (default: NeMo TitaNet small, CC-BY-4.0)
The speech model (faster-whisper) and the PII model (GLiNER) download themselves from Hugging Face on first use."""
import os, sys, tarfile, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'diar')
REL = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/'
FILES = {
    'sherpa-onnx-pyannote-segmentation-3-0.tar.bz2': REL + 'speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2',
    'nemo_en_titanet_small.onnx': REL + 'speaker-recongition-models/nemo_en_titanet_small.onnx',
    'wespeaker_en_voxceleb_resnet34_LM.onnx': REL + 'speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx',
}


def main(names):
    os.makedirs(ROOT, exist_ok=True)
    for name, url in FILES.items():
        if names and name not in names:
            continue
        dst = os.path.join(ROOT, name)
        if not os.path.exists(dst):
            print('downloading', name, flush=True)
            urllib.request.urlretrieve(url, dst + '.part')
            os.replace(dst + '.part', dst)
        if name.endswith('.tar.bz2') and not os.path.exists(os.path.join(ROOT, name[:-8], 'model.onnx')):
            with tarfile.open(dst) as t:
                t.extractall(ROOT, filter='data')
        print('ok', name, os.path.getsize(dst), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
