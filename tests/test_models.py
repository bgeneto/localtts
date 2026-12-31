import os
import sys
import types
import unittest
from unittest import mock
import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Config
from app.backends import Backend, ALIASES, FEMALE, KITTEN, KITTEN_MINI, NEUTTS

KEY = "sk-" + "a"*40
AUTH = {"Authorization":"Bearer "+KEY}
MINI_MALES = {"en":"Otis","de":"Jonas","es":"Javier","it":"Marco","pt":"Thiago","ru":"Dmitri","hi":"Arjun",
              "da":"Mads","fi":"Eero","fr":"Louis","ko":"Minjun","nl":"Daan","sv":"Oskar","sw":"Baraka","tr":"Elif"}

def config(languages=("pt","en"), backend="kitten", language="pt", **kwargs):
    return Config(backend,KEY,language,languages,2,4096,32768,600,"int8",**kwargs)

def mini(languages=("pt","en"), **kwargs):
    return Backend(config(languages,kitten_model="mini",**kwargs))

class Load(unittest.TestCase):
    def load(self, **env):
        with mock.patch.dict(os.environ,{"TTS_API_KEY":KEY,**env},clear=True):
            return Config.load()

    def test_defaults(self):
        cfg = self.load()
        self.assertEqual((cfg.queue,self.load(TTS_QUEUE="0").queue,self.load(TTS_QUEUE="1000").queue),(128,0,1000))
        for value in ["-1","1001"]:
            with self.assertRaises(RuntimeError): self.load(TTS_QUEUE=value)
        self.assertEqual((cfg.kitten_model,cfg.device,cfg.kitten_weights),("nano","cpu","int8"))
        self.assertEqual(self.load(TTS_BACKEND="neutts").device,"cpu")

    def test_valid(self):
        for model in ["nano","mini"]:
            for device in ["cpu","gpu"]:
                cfg = self.load(TTS_KITTEN_MODEL=model,TTS_DEVICE=device)
                self.assertEqual((cfg.kitten_model,cfg.device),(model,device))
        self.assertEqual(self.load(TTS_KITTEN_WEIGHTS="int4").kitten_weights,"int4")

    def test_gpu_forces_int8(self):
        for weights in ["int4","int8"]:
            self.assertEqual(self.load(TTS_DEVICE="gpu",TTS_KITTEN_WEIGHTS=weights).kitten_weights,"int8")

    def test_invalid(self):
        for env in [{"TTS_KITTEN_MODEL":"pico"},{"TTS_KITTEN_MODEL":""},{"TTS_DEVICE":"cuda"},
                    {"TTS_DEVICE":"gpu","TTS_KITTEN_WEIGHTS":"fp32"}]:
            with self.subTest(env=env), self.assertRaises(RuntimeError):
                self.load(**env)
        with self.assertRaisesRegex(RuntimeError,"only the Kitten backend supports the GPU"):
            self.load(TTS_BACKEND="neutts",TTS_DEVICE="gpu")

    def test_idle_unload(self):
        self.assertEqual((self.load().idle_unload,self.load(TTS_IDLE_UNLOAD="300").idle_unload),(0,300))
        self.assertEqual(self.load(TTS_BACKEND="neutts",TTS_IDLE_UNLOAD="0").idle_unload,0)
        for env in [{"TTS_IDLE_UNLOAD":"-1"},{"TTS_IDLE_UNLOAD":"300","TTS_BACKEND":"neutts"}]:
            with self.subTest(env=env), self.assertRaisesRegex(RuntimeError,"TTS_IDLE_UNLOAD"):
                self.load(**env)

class Voices(unittest.TestCase):
    def test_aliases_in_every_language(self):
        for table,voices,extra in [("neutts",NEUTTS,{"backend":"neutts"}),("nano",KITTEN,{}),
                                   ("mini",KITTEN_MINI,{"kitten_model":"mini"})]:
            engine = Backend(config(tuple(voices),**extra))
            for lang in voices:
                for alias in ALIASES:
                    with self.subTest(table=table,lang=lang,alias=alias):
                        got_lang, voice = engine.resolve(alias,lang)
                        self.assertEqual(got_lang,lang)
                        self.assertIn(voice,voices[lang])
                        if table == "mini":
                            expected = voices[lang][0] if alias in FEMALE else MINI_MALES[lang]
                            self.assertEqual(voice,expected)

    def test_mini_table(self):
        self.assertEqual(set(KITTEN_MINI),set(MINI_MALES))
        for lang,names in KITTEN_MINI.items():
            self.assertEqual(len(names),len(set(names)),lang)
        for table in [NEUTTS,KITTEN,KITTEN_MINI]:  # One language per voice.
            names = [name.lower() for voices in table.values() for name in voices]
            self.assertEqual(len(names),len(set(names)))

    def test_mini_routing(self):
        engine = mini()
        self.assertEqual(engine.resolve("coral",None),("pt","Beatriz"))
        self.assertEqual(engine.resolve("alloy","pt"),("pt","Beatriz"))
        self.assertEqual(engine.resolve("onyx",None),("pt","Thiago"))
        self.assertEqual(engine.resolve("eleanor",None),("en","Eleanor"))
        self.assertEqual(engine.resolve("eleanor","en"),("en","Eleanor"))
        self.assertEqual(engine.resolve("max",None),("en","Max"))
        # An English voice asked for another language: its default of the same gender.
        engine = mini(("da","en","de"),language="da")
        self.assertEqual(engine.resolve("eleanor",None),("en","Eleanor"))
        self.assertEqual(engine.resolve("eleanor","de"),("de","Lena"))
        with self.assertRaises(ValueError): mini(("pt",)).resolve("eleanor",None)

    def test_nano_unchanged(self):
        engine = Backend(config())
        self.assertEqual(engine.resolve("Eleanor",None),("en","Eleanor"))
        self.assertEqual(engine.resolve("coral",None),("pt","Juliana"))
        self.assertEqual(engine.resolve("onyx",None),("pt","Gustavo"))
        with self.assertRaises(ValueError): engine.resolve("Beatriz",None)

    def test_unsupported_language(self):
        for languages,extra in [(("pt","ja"),{"kitten_model":"mini"}),(("pt","da"),{})]:
            with self.subTest(languages=languages), self.assertRaises(RuntimeError):
                Backend(config(languages,**extra))

    def test_portuguese_rules_apply_to_both(self):
        for model in ["nano","mini"]:
            engine = Backend(config(pt_speed=1.2,kitten_model=model))
            self.assertEqual((engine.default_speed("pt"),engine.default_speed("en")),(1.2,1))
            self.assertEqual(engine._written("R$ 1","pt"),"1 real")

    def test_catalog_labels_the_native_language(self):
        names = mini().catalog()
        self.assertEqual(list(names)[:4],["Beatriz","Camila","Thiago","Rafael"])
        self.assertEqual((names["Rafael"],names["Eleanor"],names["Max"]),("Rafael (pt-BR)","Eleanor (en)","Max (en)"))
        self.assertNotIn("Eleanor",mini(("pt",)).catalog())  # English voices need en enabled.
        self.assertEqual(Backend(config()).catalog()["Juliana"],"Juliana (pt-BR)")
        self.assertEqual(Backend(config(backend="neutts")).catalog()["sofia"],"sofia (pt)")
        for engine in [mini(tuple(KITTEN_MINI)),Backend(config(tuple(KITTEN))),Backend(config(tuple(NEUTTS),"neutts"))]:
            for voice in engine.catalog():  # Every id offered must be accepted.
                engine.resolve(voice,None)

class API(unittest.TestCase):
    def test_model_id(self):
        class Fake(Backend):
            def load(self): pass
            def stream(self, text, lang, voice): yield np.zeros(2400,np.float32)
        for name,other in [("nano","mini"),("mini","nano")]:
            cfg = config(kitten_model=name)
            with self.subTest(model=name), TestClient(create_app(Fake,lambda:cfg)) as c:
                model = f"kitten-tts-2-{name}"
                self.assertEqual(c.get("/v1/models",headers=AUTH).json()["data"][0]["id"],model)
                self.assertEqual(c.get("/v1/voices",headers=AUTH).json()["model"],model)
                self.assertEqual(c.get("/v1/audio/voices").status_code,401)
                first = {"nano":"Juliana","mini":"Beatriz"}[name]
                self.assertEqual(c.get("/v1/audio/voices",headers=AUTH).json()["voices"][0],{"id":first,"name":f"{first} (pt-BR)"})
                self.assertEqual(c.get("/v1/audio/models",headers=AUTH).json()["models"][0],{"id":model})
                body = {"model":model,"input":"Olá.","voice":"alloy","response_format":"wav"}
                r = c.post("/v1/audio/speech",headers=AUTH,json=body)
                self.assertEqual((r.status_code,r.headers["x-tts-model"]),(200,model),r.text)
                r = c.post("/v1/audio/speech",headers=AUTH,json={**body,"model":f"kitten-tts-2-{other}"})
                self.assertEqual(r.status_code,404)

def stubs():
    """kittenml and onnxruntime aren't installed here."""
    names = ["kittenml","kittenml.kittentts2_tiny","kittenml.kittentts2_tiny.model",
             "kittenml.kittentts2_tiny.frontend","kittenml.kittentts2_tiny.frontend.english",
             "kittenml.kittentts2_tiny.frontend.espeak","onnxruntime"]
    modules = {name: types.ModuleType(name) for name in names}
    for name,module in modules.items():
        parent,_,child = name.rpartition(".")
        if parent:
            setattr(modules[parent],child,module)
    modules["kittenml"].KittenTTS = mock.Mock()
    modules["kittenml"].KittenTTS.return_value.vocab = {}
    modules["kittenml.kittentts2_tiny.model"].KittenTTS2Tiny = type("KittenTTS2Tiny",(),{})
    modules["kittenml.kittentts2_tiny.frontend.english"].Fallback = object
    modules["kittenml.kittentts2_tiny.frontend.espeak"].EspeakFallback = object
    modules["onnxruntime"].preload_dlls = mock.Mock()
    return modules

class Device(unittest.TestCase):
    def load(self, device, providers):
        modules = stubs()
        tts = modules["kittenml"].KittenTTS.return_value
        tts._session.return_value.get_providers.return_value = providers
        with mock.patch.dict(sys.modules,modules):
            sys.modules.pop("app.kitten",None)
            from app.kitten import load_model
            loaded = load_model("mini","int8",device,3)
        self.assertIs(loaded,tts)
        self.assertEqual(loaded.threads,3)
        modules["kittenml"].KittenTTS.assert_called_once_with("KittenML/kitten-tts-2-mini",backend="onnx",
            device="cuda" if device == "gpu" else "cpu",weights="int8")
        self.assertEqual(modules["onnxruntime"].preload_dlls.call_count,int(device == "gpu"))
        return loaded

    def test_cpu_fallback_refused(self):
        tts = self.load("gpu",["CPUExecutionProvider"])
        for _ in range(2):
            tts._sessions = {"pt":"on the CPU"}
            with self.assertRaisesRegex(RuntimeError,"could not start CUDA"):
                tts._session("pt")
            self.assertEqual(tts._sessions,{})  # Not kept, so that the next request tries the GPU again.

    def test_gpu(self):
        tts = self.load("gpu",["CUDAExecutionProvider","CPUExecutionProvider"])
        self.assertEqual(tts._session("pt").get_providers()[0],"CUDAExecutionProvider")

    def test_unload_and_files_looked_up_once(self):
        tts = self.load("cpu",["CPUExecutionProvider"])
        engine = mini()
        engine.model, tts._sessions = tts, {"pt":"weights"}
        self.assertTrue(engine.loaded)
        engine.unload()
        self.assertEqual((engine.loaded,tts._sessions),(False,{}))
        lookup = tts._fetch.__wrapped__
        for _ in range(2): tts._fetch("model.onnx")
        lookup.assert_called_once_with("model.onnx")

    def test_cpu_is_not_checked(self):
        tts = self.load("cpu",["CPUExecutionProvider"])
        self.assertEqual(tts._session("pt").get_providers(),["CPUExecutionProvider"])

    def test_notes_where_the_first_word_starts(self):
        with mock.patch.dict(sys.modules,stubs()):
            sys.modules.pop("app.kitten",None)
            from app.kitten import note_word_start
        wav = np.zeros(1000,np.float32)
        durations = np.array([[3,1,2,2,1,1]])
        for tokens, start in [([0,5,6,7,9,0],300),([0,1,2,7,9,0],600),([0,1,2,1,9,0],800)]:  # 1 and 2 are marks.
            tts = types.SimpleNamespace(vocab={" ":1,"(":2,"a":5},_run=lambda *args: (wav,durations))
            note_word_start(tts)
            with self.subTest(tokens=tokens):
                self.assertIs(tts._run("pt",tokens,None,1)[0],wav)
                self.assertEqual(tts.word_start,start)

if __name__=="__main__": unittest.main()
