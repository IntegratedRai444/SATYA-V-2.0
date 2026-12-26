"""Expand audio eval set: more TTS voices + pitch/time-shifted fakes."""
import os, sys, glob
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), 'datasets', 'eval_tmp', 'audio')
OUT_TTS = os.path.join(BASE, 'tts')
OUT_HARD = os.path.join(BASE, 'hardfake')
os.makedirs(OUT_TTS, exist_ok=True)
os.makedirs(OUT_HARD, exist_ok=True)
SR = 16000

try:
    import soundfile as sf
except ImportError:
    sf = None
try:
    import librosa
except ImportError:
    librosa = None

TEXTS = [
    "The quarterly results exceeded all analyst expectations this year.",
    "Please verify your account details before the payment is processed.",
    "Scientists discovered a new species in the deep ocean trench.",
    "The meeting has been rescheduled to next Thursday afternoon.",
    "Local authorities issued a warning about the approaching storm.",
]

# --- 1. More TTS voices via facebook/mms-tts ---
def gen_tts():
    try:
        from transformers import VitsModel, AutoTokenizer
    except Exception as e:
        print("transformers unavailable:", e); return
    voices = [
        ("facebook/mms-tts-eng", "en_0"),
        ("facebook/mms-tts-spa", "es_0"),
        ("facebook/mms-tts-fra", "fr_0"),
        ("facebook/mms-tts-deu", "de_0"),
        ("facebook/mms-tts-ita", "it_0"),
        ("facebook/mms-tts-por", "pt_0"),
    ]
    n = 0
    for repo, vname in voices:
        try:
            tok = AutoTokenizer.from_pretrained(repo)
            model = VitsModel.from_pretrained(repo)
            model.eval()
            for i, txt in enumerate(TEXTS[:2]):
                inputs = tok(txt, return_tensors="pt")
                with __import__('torch').no_grad():
                    out = model(**inputs).waveform[0].numpy()
                out = out / (np.abs(out).max() + 1e-8)
                # resample to 16k if needed (VITS outputs 16k or 22k)
                target_len = int(len(out) * SR / 22050) if len(out) > 0 else 0
                if sf:
                    sf.write(os.path.join(OUT_TTS, f"tts_{vname}_{i}.wav"), out, 22050)
                n += 1
            del model
        except Exception as e:
            print(f"TTS {repo} failed: {e}")
    print(f"TTS files generated: {n}")

# --- 2. Hard fakes: pitch shift, time stretch, resample tricks on real audio ---
def gen_hard():
    if librosa is None or sf is None:
        print("librosa/soundfile missing - skipping hard fakes"); return
    reals = sorted(glob.glob(os.path.join(BASE, 'tts', 'real_*.wav')))[:4]
    if not reals:
        reals = sorted(glob.glob(os.path.join(BASE, 'asvspoof', 'real_*.wav')))[:4]
    n = 0
    for f in reals:
        y, sr = librosa.load(f, sr=SR)
        name = os.path.splitext(os.path.basename(f))[0]
        variants = {
            'pitch_up': librosa.effects.pitch_shift(y, sr=sr, n_steps=3),
            'pitch_down': librosa.effects.pitch_shift(y, sr=sr, n_steps=-3),
            'speed_1.2': librosa.effects.time_stretch(y, rate=1.2),
            'speed_0.85': librosa.effects.time_stretch(y, rate=0.85),
        }
        for tag, sig in variants.items():
            sf.write(os.path.join(OUT_HARD, f"{name}_{tag}.wav"), sig, SR)
            n += 1
    print(f"Hard-fake variants generated: {n}")

if __name__ == '__main__':
    gen_tts()
    gen_hard()
