"""End-to-end smoke: every detector engine produces a real verdict."""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, json

BASE = 'datasets/eval_tmp'

def img_path():
    return sorted(glob.glob(f'{BASE}/image_multi/insightface/*.jpg'))[0]

def vid_path():
    return sorted(glob.glob(f'{BASE}/video_fp/fake/*.mp4'))[0]

def aud_path():
    fs = glob.glob(f'{BASE}/audio/**/*', recursive=True)
    fs = [f for f in fs if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg'))]
    return fs[0] if fs else None

def txt():
    return "The quick brown fox jumps over the lazy dog. " * 30

from detectors.image_detector import ImageDetector
from detectors.video_detector import VideoDetector
from detectors.audio_detector import AudioDetector
from detectors.text_nlp_detector import TextNLPDetector

img = cv2.cvtColor(cv2.imread(img_path()), cv2.COLOR_BGR2RGB)

print('== IMAGE ==')
d = ImageDetector()
r = d.analyze(img, detect_faces=False, analyze_forensics=False)
print(' pred:', r.get('authenticity') or r.get('prediction'),
      '| model:', (r.get('ml_analysis') or {}).get('model_used'))

print('== VIDEO ==')
v = VideoDetector()
rv = v.detect(vid_path())
print(' pred:', rv.get('prediction'), '| conf:', rv.get('confidence'),
      '| model:', rv.get('model_used'), '| temporal:', bool(rv.get('temporal_model')))

print('== AUDIO ==')
a = AudioDetector()
ap = aud_path()
if ap:
    ra = a.detect(ap)
    print(' pred:', ra.get('prediction') or ra.get('label'),
          '| model:', ra.get('model_used'))
else:
    print(' no audio sample found')

print('== TEXT ==')
t = TextNLPDetector()
rt = t.detect(txt())
print(' pred:', rt.get('prediction') or rt.get('label'),
      '| model:', rt.get('model_used'))
print('SMOKE DONE')
