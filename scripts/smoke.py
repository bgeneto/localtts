#!/usr/bin/env python3
"""Run against a real deployed model; no third-party Python dependencies."""
import argparse
import io
import json
import os
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--url",default="http://127.0.0.1:8008")
p.add_argument("--model",default="tts-1")
p.add_argument("--language",default="pt")
p.add_argument("--voice",default="alloy")
p.add_argument("--output",default="smoke.wav")
args = p.parse_args()
base = args.url.rstrip("/")
env = Path(__file__).resolve().parent.parent/".env"
key = os.environ.get("TTS_API_KEY") or next(l.split("=",1)[1].strip() for l in env.read_text().splitlines() if l.startswith("TTS_API_KEY="))
headers = {"Authorization":"Bearer "+key}
text = {"pt":"Olá! São quinze horas e trinta minutos. O total é de vinte e cinco reais.", "en":"Hello! This is a local speech synthesis test."}.get(args.language,"Olá!")
def req(path,body=None,auth=True):
    h = headers.copy() if auth else {}
    if body is not None: h["Content-Type"]="application/json"
    return urllib.request.urlopen(urllib.request.Request(base+path,headers=h,data=None if body is None else json.dumps(body).encode()),timeout=180)
with req("/health/ready",auth=False) as r: assert r.status == 200
try:
    req("/v1/models",auth=False)
    raise RuntimeError("Auth disabled unexpectedly")
except urllib.error.HTTPError as e:
    assert e.code == 401
with req("/v1/models") as r: print("Models:",r.read().decode())
with req("/v1/voices") as r: print("Voices:",r.read().decode())
body = dict(model=args.model,input=text,voice=args.voice,language=args.language,response_format="wav")
start=time.perf_counter()
with req("/v1/audio/speech",body) as r:
    audio=r.read()
elapsed=time.perf_counter()-start
with wave.open(io.BytesIO(audio)) as w:
    assert w.getnframes()>0 and w.getframerate()==24000 and w.getnchannels()==1
    length=w.getnframes()/w.getframerate()
Path(args.output).write_bytes(audio)
print(f"WAV: {length:.2f}s, wall={elapsed:.3f}s, RTF={elapsed/length:.3f}, saved {args.output}")
body["response_format"]="pcm"
start=time.perf_counter()
with req("/v1/audio/speech",body) as r:
    first=r.read(2)
    first_ms=(time.perf_counter()-start)*1000
    pcm=first+r.read()
assert len(pcm)>0 and len(pcm)%2==0
print(f"PCM first sample: {first_ms:.1f}ms; bytes={len(pcm)}")
