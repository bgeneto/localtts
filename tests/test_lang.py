import io
import sys
import types
import unittest
import wave
from unittest import mock
import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Config
from app.backends import Backend, ALIASES, MALE, KITTEN, KITTEN_MINI, NEUTTS
from app.lang import detector

KEY = "sk-" + "a"*40
AUTH = {"Authorization":"Bearer "+KEY}
PT = "Olá, tudo bem com você? Hoje o dia está muito bonito."
EN = "The quick brown fox jumps over the lazy dog near the river."
RU = "Привет, как у тебя дела сегодня?"
TABLES = {"neutts":(NEUTTS,"neutts","nano"),"nano":(KITTEN,"kitten","nano"),"mini":(KITTEN_MINI,"kitten","mini")}

# Generated from the code before language detection, but for Kitten's en, where Iris took Eleanor's
# place, and Mini's pt, where Camila took Beatriz's: {table: {language: voices in ALIASES order}}.
SNAPSHOT = {
    "neutts": {
        "en": "nora arthur arthur nora arthur arthur nora arthur nora nora arthur nora arthur",
        "de": "lena jonas jonas lena jonas jonas lena jonas lena lena jonas lena jonas",
        "es": "valeria javier javier valeria javier javier valeria javier valeria valeria javier valeria javier",
        "fr": "camille louis louis camille louis louis camille louis camille camille louis camille louis",
        "it": "giulia luca luca giulia luca luca giulia luca giulia giulia luca giulia luca",
        "ja": "haruka ren ren haruka ren ren haruka ren haruka haruka ren haruka ren",
        "ko": "minji junho junho minji junho junho minji junho minji minji junho minji junho",
        "pt": "sofia rafael rafael sofia rafael rafael sofia rafael sofia sofia rafael sofia rafael",
        "zh": "lin wei wei lin wei wei lin wei lin lin wei lin wei",
    },
    "nano": {
        "en": "Iris Otis Otis Iris Otis Otis Iris Otis Iris Iris Otis Iris Otis",
        "de": "Anna Lukas Lukas Anna Lukas Lukas Anna Lukas Anna Anna Lukas Anna Lukas",
        "es": "Sofia Pablo Pablo Sofia Pablo Pablo Sofia Pablo Sofia Sofia Pablo Sofia Pablo",
        "it": "Francesca Alessandro Alessandro Francesca Alessandro Alessandro Francesca Alessandro Francesca Francesca Alessandro Francesca Alessandro",
        "pt": "Juliana Gustavo Gustavo Juliana Gustavo Gustavo Juliana Gustavo Juliana Juliana Gustavo Juliana Gustavo",
        "ru": "Olga Sergei Sergei Olga Sergei Sergei Olga Sergei Olga Olga Sergei Olga Sergei",
        "hi": "Priya Arjun Arjun Priya Arjun Arjun Priya Arjun Priya Priya Arjun Priya Arjun",
        "fr": "Juliette Gabriel Gabriel Juliette Gabriel Gabriel Juliette Gabriel Juliette Juliette Gabriel Juliette Gabriel",
    },
    "mini": {
        "en": "Iris Otis Otis Iris Otis Otis Iris Otis Iris Iris Otis Iris Otis",
        "de": "Lena Jonas Jonas Lena Jonas Jonas Lena Jonas Lena Lena Jonas Lena Jonas",
        "es": "Lucia Javier Javier Lucia Javier Javier Lucia Javier Lucia Lucia Javier Lucia Javier",
        "it": "Giulia Marco Marco Giulia Marco Marco Giulia Marco Giulia Giulia Marco Giulia Marco",
        "pt": "Camila Thiago Thiago Camila Thiago Thiago Camila Thiago Camila Camila Thiago Camila Thiago",
        "ru": "Anastasia Dmitri Dmitri Anastasia Dmitri Dmitri Anastasia Dmitri Anastasia Anastasia Dmitri Anastasia Dmitri",
        "hi": "Priya Arjun Arjun Priya Arjun Arjun Priya Arjun Priya Priya Arjun Priya Arjun",
        "da": "Freja Mads Mads Freja Mads Mads Freja Mads Freja Freja Mads Freja Mads",
        "fi": "Aino Eero Eero Aino Eero Eero Aino Eero Aino Aino Eero Aino Eero",
        "fr": "Camille Louis Louis Camille Louis Louis Camille Louis Camille Camille Louis Camille Louis",
        "ko": "Seoyeon Minjun Minjun Seoyeon Minjun Minjun Seoyeon Minjun Seoyeon Seoyeon Minjun Seoyeon Minjun",
        "nl": "Sanne Daan Daan Sanne Daan Daan Sanne Daan Sanne Sanne Daan Sanne Daan",
        "sv": "Astrid Oskar Oskar Astrid Oskar Oskar Astrid Oskar Astrid Astrid Oskar Astrid Oskar",
        "sw": "Zawadi Baraka Baraka Zawadi Baraka Baraka Zawadi Baraka Zawadi Zawadi Baraka Zawadi Baraka",
        "tr": "Elif Elif Elif Elif Elif Elif Elif Elif Elif Elif Elif Elif Elif",
    },
}

def config(languages=("pt","en"), backend="kitten", language="pt", model="mini", **kwargs):
    return Config(backend,KEY,language,languages,2,4096,32768,600,"int8",kitten_model=model,**kwargs)

def mini(languages=("pt","en"), **kwargs):
    return Backend(config(languages,**kwargs))

class Aliases(unittest.TestCase):
    def test_routing_is_unchanged(self):
        for table,(voices,backend,model) in TABLES.items():
            self.assertEqual(set(SNAPSHOT[table]),set(voices))
            for lang,expected in SNAPSHOT[table].items():
                engine = Backend(config(tuple(voices),backend,lang,model))
                for alias,voice in zip(ALIASES,expected.split(),strict=True):
                    with self.subTest(table=table,lang=lang,alias=alias):
                        self.assertEqual(engine.resolve(alias,lang),(lang,voice))
                        self.assertEqual(engine.resolve(alias.upper(),None),(lang,voice))

    def test_male_names_exist(self):
        names = {name.lower() for voices,_,_ in TABLES.values() for group in voices.values() for name in group}
        self.assertLessEqual(MALE,names)
        self.assertLessEqual({"wei","jun"},MALE)
        self.assertNotIn("lin",MALE)

class Rule(unittest.TestCase):
    def detect(self, text, own="pt", **values):
        import lingua
        codes = {"pt":lingua.Language.PORTUGUESE,"en":lingua.Language.ENGLISH}
        with mock.patch.object(lingua,"LanguageDetectorBuilder") as builder:
            model = builder.from_languages.return_value.with_preloaded_language_models.return_value.build.return_value
            model.compute_language_confidence_values.return_value = [
                types.SimpleNamespace(language=codes[code],value=value) for code,value in values.items()]
            return detector(("pt","en"))(text,own)

    def test_three_times_more_likely(self):
        self.assertEqual(self.detect("x"*12,en=.75,pt=.25),"en")
        self.assertEqual(self.detect("x"*12,en=.74,pt=.26),"pt")
        self.assertEqual(self.detect("x"*12,"en",en=.25,pt=.75),"pt")
        self.assertEqual(self.detect("x"*12,"en",en=.6,pt=.4),"en")

    def test_twelve_letters(self):
        self.assertEqual(self.detect("x"*11+" 123456789 ...!",en=1,pt=0),"pt")
        self.assertEqual(self.detect("x"*12,en=1,pt=0),"en")

    def test_nothing_recognized(self):
        self.assertEqual(self.detect("x"*12,en=0,pt=0),"pt")

    def test_real_texts(self):
        detect = detector(("pt","en"))
        self.assertEqual((detect(PT,"pt"),detect(PT,"en"),detect(EN,"pt"),detect(EN,"en")),("pt","pt","en","en"))
        self.assertEqual((detect(RU,"pt"),detect(RU,"en")),("pt","en"))  # Russian isn't enabled.
        self.assertEqual(detect("\ud800"+EN,"pt"),"en")  # A lone surrogate must not fail.

    def test_every_table_language_is_known(self):
        for voices,backend,model in TABLES.values():
            Backend(config(tuple(voices),backend,next(iter(voices)),model))

    def test_one_language_never_loads_lingua(self):
        with mock.patch.dict(sys.modules,{"lingua":None}):  # Importing it would now fail.
            self.assertEqual(mini(("pt",)).resolve("alloy",None,EN),("pt","Camila"))
            with self.assertRaises(ImportError): mini()

class Routing(unittest.TestCase):
    def test_same_gender_in_the_language_of_the_text(self):
        engine = mini(("pt","en","tr"))
        self.assertEqual(engine.resolve("Thiago",None,EN),("en","Otis"))
        self.assertEqual(engine.resolve("RAFAEL",None,EN),("en","Otis"))
        self.assertEqual(engine.resolve("Beatriz",None,EN),("en","Iris"))
        self.assertEqual(engine.resolve("eleanor",None,PT),("pt","Camila"))
        self.assertEqual(engine.resolve("Max",None,PT),("pt","Thiago"))
        self.assertEqual(engine.resolve("Thiago","tr"),("tr","Elif"))  # No male voice.
        self.assertEqual(engine.resolve("Rafael",None,PT),("pt","Rafael"))  # The named voice itself.
        self.assertEqual(engine.resolve("Vincent",None,EN),("en","Vincent"))
        self.assertEqual(engine.resolve("Thiago",None,"Ok, thanks!"),("pt","Thiago"))  # Too short to tell.

    def test_aliases_follow_the_text(self):
        engine = mini()
        self.assertEqual(engine.resolve("alloy",None,EN),("en","Iris"))
        self.assertEqual(engine.resolve("onyx",None,EN),("en","Otis"))
        self.assertEqual(engine.resolve("onyx",None,PT),("pt","Thiago"))

    def test_explicit_language_wins(self):
        engine = mini()
        self.assertEqual(engine.resolve("alloy","pt",EN),("pt","Camila"))
        self.assertEqual(engine.resolve("Vincent","pt",EN),("pt","Thiago"))
        for tag,lang in [("pt-br","pt"),("pt-BR","pt"),("en_US","en"),("en_us","en")]:
            with self.subTest(tag=tag):
                self.assertEqual(engine.resolve("alloy",tag,PT)[0],lang)
        for tag in ["fr","fr-FR","-","automatic"]:
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                engine.resolve("alloy",tag,EN)
        self.assertEqual(engine.resolve("alloy","auto",EN),("en","Iris"))
        with self.assertRaises(ValueError): engine.resolve("nobody",None,EN)

class Model:
    def __init__(self): self.calls = []
    word_start = 0

    def generate_stream(self, text, *, language, voice):
        self.calls.append((text,language,voice))
        yield np.full(24000,.1,np.float32)

class API(unittest.TestCase):
    def test_language_header_and_what_follows_from_it(self):
        model = Model()
        class Loaded(Backend):
            def load(self): self.model = model
        with TestClient(create_app(Loaded,lambda:config(pt_speed=1.2))) as c:
            for text,language,expected,speaker in [(EN+" R$ 1",None,"en","Otis"),(PT+" R$ 1",None,"pt","Thiago"),
                    (EN+" R$ 1","pt-BR","pt","Thiago"),(EN+" R$ 1","AUTO","en","Otis")]:
                with self.subTest(text=text,language=language):
                    r = c.post("/v1/audio/speech",headers=AUTH,json={"model":"tts-1","input":text,"voice":"Thiago",
                               "response_format":"wav","language":language})
                    self.assertEqual(r.status_code,200,r.text)
                    self.assertEqual((r.headers["x-tts-language"],r.headers["x-tts-voice"]),(expected,speaker))
                    written, spoken, voice = model.calls[-1]
                    self.assertEqual((spoken,voice),(expected,speaker))
                    self.assertEqual("1 real" in written,expected == "pt")
                    with wave.open(io.BytesIO(r.content)) as w:  # The pt default speed is 1.2.
                        self.assertEqual(w.getnframes() < 24000,expected == "pt")

if __name__=="__main__": unittest.main()
