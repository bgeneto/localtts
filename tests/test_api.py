import io
import threading
import unittest
import wave
import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Config
from app.backends import Backend

KEY = "sk-" + "a"*40
AUTH = {"Authorization":"Bearer "+KEY}

class Fake(Backend):
    def load(self): pass
    def infer(self, text, lang, voice): return np.linspace(-.2,.2,4800,dtype=np.float32)
    def stream(self, text, lang, voice):
        yield self.infer(text,lang,voice)[:2400]
        yield self.infer(text,lang,voice)[2400:]

def payload(**kwargs):
    return {"model":"tts-1","input":"Olá, mundo!","voice":"alloy","response_format":"wav",**kwargs}

class API(unittest.TestCase):
    def test_contract(self):
        for backend in ["neutts","kitten"]:
            cfg = Config(backend,KEY,"pt",("pt","en"),2,128,1024,10,"int4")
            with self.subTest(backend=backend), TestClient(create_app(Fake,lambda:cfg)) as c:
                self.assertEqual(c.get("/health/ready").status_code,200)
                self.assertEqual(c.get("/v1/models").status_code,401)
                self.assertEqual(c.get("/v1/models",headers=AUTH).status_code,200)
                self.assertEqual(c.post("/v1/audio/speech",json=payload()).status_code,401)
                r=c.post("/v1/audio/speech",headers=AUTH,json=payload(speed=1))
                self.assertEqual(r.status_code,200,r.text)
                self.assertIn(r.headers["x-tts-voice"],["sofia","Juliana"])
                with wave.open(io.BytesIO(r.content)) as w:
                    self.assertEqual((w.getframerate(),w.getnchannels(),w.getnframes()),(24000,1,4800))
                self.assertEqual(c.get("/v1/voices",headers=AUTH).json()["default_language"],"pt")
                for speed in [0.25,4.0]:
                    r=c.post("/v1/audio/speech",headers=AUTH,json=payload(speed=speed))
                    self.assertEqual(r.status_code,200,r.text)
                    with wave.open(io.BytesIO(r.content)) as w:
                        self.assertEqual(w.getframerate(),24000)
                for fmt in ["pcm","mp3","flac","aac","opus","wav"]:
                    with self.subTest(format=fmt):
                        r=c.post("/v1/audio/speech",headers=AUTH,json=payload(response_format=fmt,speed=1.1 if fmt=="wav" else 1))
                        self.assertEqual(r.status_code,200,r.text)
                        self.assertGreater(len(r.content),0)
                        if fmt=="pcm": self.assertEqual(len(r.content),9600)
                for kw,status in [({"input":"x"*300},400),({"voice":"unknown"},400),({"model":"bad"},404),
                    ({"speed":5},400),({"stream_format":"sse"},400),({"instructions":"whisper"},400),
                    ({"language":"fr"},400),({"input":" "},400),({"input":"x"*2000},413)]:
                    with self.subTest(params=kw):
                        r=c.post("/v1/audio/speech",headers=AUTH,json=payload(**kw))
                        self.assertEqual(r.status_code,status)
                        self.assertIn("error",r.json())

    def test_concurrency(self):
        started, release = threading.Event(), threading.Event()
        class Slow(Fake):
            def infer(self,*args):
                started.set()
                if not release.wait(5): raise RuntimeError("test timeout")
                return super().infer(*args)
        cfg=Config("neutts",KEY,"pt",("pt",),2,128,1024,10,"int4",queue=0)
        with TestClient(create_app(Slow,lambda:cfg)) as c:
            responses=[]
            t=threading.Thread(target=lambda:responses.append(c.post("/v1/audio/speech",headers=AUTH,json=payload())))
            t.start()
            try:
                self.assertTrue(started.wait(3))
                r=c.post("/v1/audio/speech",headers=AUTH,json=payload())
                self.assertEqual(r.status_code,429)
                self.assertEqual(r.headers["retry-after"],"1")
            finally:
                release.set()
                t.join(6)
            self.assertEqual(responses[0].status_code,200)

if __name__=="__main__": unittest.main()
