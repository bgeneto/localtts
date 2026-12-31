import io
import os
import subprocess
import unittest
import wave
from unittest import mock
import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Config
from app.backends import Backend

KEY = "sk-" + "a"*40
AUTH = {"Authorization":"Bearer "+KEY}

def tone(seconds): return (.2*np.sin(2*np.pi*220*np.arange(int(seconds*24000))/24000)).astype(np.float32)

class Model:
    def __init__(self, *chunks): self.chunks = chunks
    def generate(self, text, *, language, voice): return np.concatenate(self.chunks)
    def generate_stream(self, text, *, language, voice): yield from self.chunks
    def infer_stream(self, text, *, language, speaker, sentences=False): yield from self.chunks

class Recorder:
    """Keeps the body messages: TestClient joins them."""
    def __init__(self, app): self.app, self.chunks = app, []
    async def __call__(self, scope, receive, send):
        async def record(message):
            if message.get("body"): self.chunks.append(message["body"])
            await send(message)
        await self.app(scope,receive,record)

def app(model, backend="kitten", max_seconds=600, **kwargs):
    class Loaded(Backend):
        def load(self): self.model = model
    cfg = Config(backend,KEY,"pt",("pt","en"),2,4096,32768,max_seconds,"int4",**kwargs)
    return create_app(Loaded,lambda:cfg)

def post(c, fmt="wav", **kwargs):
    return c.post("/v1/audio/speech",headers=AUTH,
                  json={"model":"tts-1","input":"Olá.","voice":"alloy","response_format":fmt,**kwargs})

class Speed(unittest.TestCase):
    def frames(self, c, **kwargs):
        r = post(c,**kwargs)
        self.assertEqual(r.status_code,200,r.text)
        with wave.open(io.BytesIO(r.content)) as w:
            return w.getnframes()

    def close_to(self, actual, expected):
        self.assertAlmostEqual(actual,expected,delta=.03*expected)

    def test_portuguese_default(self):
        with TestClient(app(Model(tone(2)),pt_speed=1.2)) as c:
            plain = self.frames(c,speed=1)
            self.assertEqual(plain,48000)  # Explicit 1 is not overridden.
            default = self.frames(c)
            self.close_to(default,plain/1.2)
            self.assertEqual(self.frames(c,speed=None),default)
            self.close_to(self.frames(c,speed=2),plain/2)

    def test_default_is_1_elsewhere(self):
        for backend,kwargs,settings in [("kitten",{"language":"en"},{"pt_speed":1.2}), ("neutts",{},{"pt_speed":1.2}), ("kitten",{},{})]:
            with self.subTest(backend=backend,settings=settings,**kwargs), TestClient(app(Model(tone(2)),backend,**settings)) as c:
                self.assertEqual(self.frames(c,**kwargs),48000)
                r = post(c,"pcm",**kwargs)
                self.assertEqual(len(r.content),96000)

    def test_stretched_stream(self):
        recorder = Recorder(app(Model(tone(1),tone(1)),pt_speed=1.2))
        with TestClient(recorder) as c:
            plain = post(c,"pcm",speed=1)
            recorder.chunks.clear()
            with mock.patch("app.audio.subprocess.run",wraps=subprocess.run) as run:
                r = post(c,"pcm")
        self.assertEqual((plain.status_code,r.status_code),(200,200),r.content[:200])
        chunks = recorder.chunks
        self.assertEqual(len(chunks),2)  # The pause comes with the chunk after it.
        self.assertEqual(run.call_count,2)
        self.assertFalse(np.frombuffer(chunks[1],np.int16)[:int(3000/1.2)].any())
        self.assertEqual(b"".join(chunks),r.content)
        self.assertEqual({len(x)%2 for x in chunks},{0})
        self.close_to(len(r.content),len(plain.content)/1.2)

    def test_neutts_stretched_pcm_is_buffered(self):
        recorder = Recorder(app(Model(tone(1),tone(1)),"neutts"))
        with TestClient(recorder) as c:
            r = post(c,"pcm",speed=1.2)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(len(recorder.chunks),1)
        self.close_to(len(r.content),96000/1.2)

    def test_limit_counts_unstretched_audio(self):
        # 1.1 s of audio is under the 1 s limit once sped up, and 0.8 s is over it once slowed down.
        with TestClient(app(Model(tone(1.1)),max_seconds=1,pt_speed=1.2)) as c:
            for fmt in ["wav","pcm"]:
                with self.subTest(format=fmt):
                    self.assertEqual(post(c,fmt).status_code,400)
        with TestClient(app(Model(tone(.8)),max_seconds=1)) as c:
            for fmt in ["wav","pcm"]:
                with self.subTest(format=fmt):
                    self.assertEqual(post(c,fmt,speed=.5).status_code,200)
        # Over the limit only after the headers: 0.5 + 0.15 pause + 0.45 s.
        recorder = Recorder(app(Model(tone(.5),tone(.45)),max_seconds=1,pt_speed=1.2))
        with TestClient(recorder) as c:
            with self.assertRaises(ValueError):
                post(c,"pcm")
        self.assertEqual(len(recorder.chunks),1)

class Load(unittest.TestCase):
    def load(self, **env):
        with mock.patch.dict(os.environ,{"TTS_API_KEY":KEY,**env},clear=True):
            return Config.load()

    def test_pt_speed(self):
        self.assertEqual(self.load().pt_speed,1)
        for value in ["0.25","1","1.5","4"]:
            with self.subTest(value=value): self.assertEqual(self.load(TTS_PT_SPEED=value).pt_speed,float(value))
        for value in ["0.2","4.1","-1","nan","inf"]:
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                self.load(TTS_PT_SPEED=value)

if __name__=="__main__": unittest.main()
