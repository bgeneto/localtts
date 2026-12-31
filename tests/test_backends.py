import inspect
import io
import threading
import unittest
from unittest import mock
import warnings
import wave
import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Config
from app.backends import Backend, split_text, KITTEN_MINI, GAIN, NOISE_MEETS, hush
from app.audio import pcm16

KEY = "sk-" + "a"*40
AUTH = {"Authorization":"Bearer "+KEY}
TRUNCATED = "the audio stopped at the 30 s limit before the end of the text: split the text into shorter calls"
SECRET = "sentinel-7f3a-private-detail"

def config(backend, languages=("pt","en")):
    return Config(backend,KEY,"pt",languages,2,4096,32768,600,"int4")

def engine(backend, model, languages=("pt","en")):
    e = Backend(config(backend,languages))
    e.model = model
    return e

def tone(text): return np.array([(ord(c)%89+1)/200 for c in text],dtype=np.float32)
def squash(text): return "".join(text.split())

class FakeNeu:
    def __init__(self, warn=False, error=None, output=None):
        self.warn, self.error, self.output = warn, error, output
        self.calls, self.generators = [], []

    def infer_stream(self, text, *, language, speaker, sentences=False):
        limit = 100 if language in {"zh","ja","ko"} else 300
        if len(text) > limit: raise ValueError(f"piece of {len(text)} characters exceeds {limit}")
        self.calls.append((text,language,speaker,sentences))
        # Keep a reference, so only an explicit close (not garbage collection) can close it.
        self.generators.append(self._chunks(text))
        return self.generators[-1]

    def _chunks(self, text):
        if self.error: raise self.error
        if self.output is not None:
            yield from self.output
            return
        audio = tone(text)
        yield audio[:len(audio)//2]
        yield audio[len(audio)//2:]
        if self.warn: warnings.warn(TRUNCATED)

class FakeKitten:
    def __init__(self, chunks=(), error=None):
        self.chunks, self.error, self.calls = list(chunks), error, []

    def generate_stream(self, text, *, language, voice):
        self.calls.append((text,language,voice))
        if self.error: raise self.error
        yield from self.chunks

    def generate(self, text, *, language, voice):
        if self.error: raise self.error
        return np.concatenate([np.zeros(0,np.float32),*self.chunks])

class Split(unittest.TestCase):
    def check(self, text, limit):
        pieces = split_text(text,limit)
        for p in pieces:
            self.assertTrue(p)
            self.assertEqual(p,p.strip())
            self.assertLessEqual(len(p),limit)
        self.assertEqual(squash("".join(pieces)),squash(text))
        return pieces

    def test_empty_and_short(self):
        for text in ["",  " ", " \n\t ", "\u3000"]:
            with self.subTest(text=text): self.assertEqual(split_text(text,10),[])
        self.assertEqual(split_text("  Olá, mundo!\n",300),["Olá, mundo!"])

    def test_break_preference(self):
        for text,limit,expected in [
            ("Um dois. Três quatro. Cinco seis.",21,["Um dois. Três quatro.","Cinco seis."]),
            ("aaaa. bbbb cccc dddd.",16,["aaaa.","bbbb cccc dddd."]),
            ("aaaa bbbb, cccc dddd eeee",15,["aaaa bbbb,","cccc dddd eeee"]),
            ("aaaa bbbb; cccc dddd eeee",15,["aaaa bbbb;","cccc dddd eeee"]),
            ("aaaa bbbb: cccc dddd eeee",15,["aaaa bbbb:","cccc dddd eeee"]),
            ("aaaa bbbb cccc dddd",9,["aaaa bbbb","cccc dddd"]),
            ("x"*25,10,["x"*10,"x"*10,"x"*5])]:
            with self.subTest(text=text,limit=limit): self.assertEqual(self.check(text,limit),expected)

    def test_decimals(self):
        text = "O valor é 3.14 e custa 25,90 reais hoje"
        for limit in range(5,len(text)+1):
            with self.subTest(limit=limit):
                pieces = self.check(text,limit)
                for number in ["3.14","25,90"]:
                    self.assertTrue(any(number in p for p in pieces),pieces)

    def test_cjk(self):
        self.assertEqual(self.check("今天天气很好。我们去公园吧！你想来吗？",10),
                         ["今天天气很好。","我们去公园吧！","你想来吗？"])
        for mark in "、，；：":
            with self.subTest(mark=mark):
                self.assertEqual(self.check(f"一二三四五{mark}六七八九十一二",10),[f"一二三四五{mark}","六七八九十一二"])

    def test_invariants(self):
        text = ("Olá!  Tudo bem?\n\nSim, obrigado: custa R$ 25,90... " + "y"*70 +
                " fim; 今天很好。好！ “Citação.” (ok) - até logo") * 3
        for limit in [1,2,3,7,16,50,100,300,5000]:
            with self.subTest(limit=limit): self.check(text,limit)

PT = ("Olá, este é um teste longo de síntese de fala em português do Brasil. "
      "O preço subiu 3,5% e agora custa R$ 25,90; você acredita nisso? Que surpresa!\n"
      + "uma frase muito comprida sem pontuação alguma que continua e continua "*8 + ". ")
LONG = (PT*(4000//len(PT)+1))[:3990].rstrip() + " Fim."

class NeuTTS(unittest.TestCase):
    def check(self, text, lang, voice, limit, languages=("pt","en")):
        model = FakeNeu()
        e = engine("neutts",model,languages)
        chunks = list(e.stream(text,lang,voice))
        calls, model.calls = model.calls, []
        pieces = [c[0] for c in calls]
        self.assertGreater(len(pieces),1)
        self.assertEqual(pieces,split_text(text,limit))
        self.assertEqual(squash("".join(pieces)),squash(text))
        self.assertEqual({c[1:] for c in calls},{(lang,voice,True)})
        buffered = e.infer(text,lang,voice)
        self.assertEqual(model.calls,calls)
        np.testing.assert_array_equal(buffered,np.concatenate(chunks))
        np.testing.assert_array_equal(buffered,tone("".join(pieces)))

    def test_long_portuguese(self):
        self.assertAlmostEqual(len(LONG),4000,delta=100)
        self.check(LONG,"pt","sofia",300)

    def test_long_cjk(self):
        for lang,voice,text in [("zh","wei","今天天气很好，我们一起去公园散步吧。"*30),
                                ("ja","haruka","今日はいい天気ですね、一緒に散歩しましょう。"*30),
                                ("ko","minji","오늘은 날씨가 정말 좋아서 같이 산책을 가요. "*30)]:
            with self.subTest(lang=lang): self.check(text,lang,voice,100,("pt",lang))

    def test_long_over_http(self):
        with client("neutts",FakeNeu()) as c:
            wav = post(c,LONG,"wav")
            pcm = post(c,LONG,"pcm")
        self.assertEqual((wav.status_code,pcm.status_code),(200,200),wav.content[:200])
        with wave.open(io.BytesIO(wav.content)) as w:
            self.assertEqual(w.readframes(w.getnframes()),pcm.content)
        self.assertEqual(pcm.content,pcm16(tone("".join(split_text(LONG,300)))))

    def test_truncation_is_an_error(self):
        e = engine("neutts",FakeNeu(warn=True))
        runs = {"infer":lambda:e.infer("Olá.","pt","sofia"),
                "stream":lambda:list(e.stream("Olá.","pt","sofia"))}
        with warnings.catch_warnings():
            warnings.simplefilter("default")  # Python's normal once-per-location behaviour.
            for name,run in runs.items():
                for attempt in [1,2]:
                    with self.subTest(method=name,thread="main",attempt=attempt), self.assertRaises(ValueError):
                        run()
                for attempt in [1,2]:
                    with self.subTest(method=name,thread="worker",attempt=attempt):
                        caught = []
                        def work():
                            try: run()
                            except Exception as x: caught.append(x)
                        t = threading.Thread(target=work)
                        t.start()
                        t.join(5)
                        self.assertFalse(t.is_alive())
                        self.assertEqual([type(x) for x in caught],[ValueError])

    def test_close_stream_early(self):
        model = FakeNeu()
        stream = engine("neutts",model).stream(LONG,"pt","sofia")
        next(stream)
        stream.close()
        self.assertTrue(model.generators)
        self.assertEqual({inspect.getgeneratorstate(g) for g in model.generators},{inspect.GEN_CLOSED})

class Kitten(unittest.TestCase):
    def test_pause_between_chunks(self):
        a, b, d = (np.full(n,v,dtype=np.float32) for n,v in [(100,.1),(200,.2),(300,.3)])
        pause = np.zeros(int(.15*24000),dtype=np.float32)
        self.assertEqual(len(pause),3600)
        for chunks,expected in [([a],[a]),([a,b],[a,pause,b]),([a,b,d],[a,pause,b,pause,d])]:
            with self.subTest(chunks=len(chunks)):
                model = FakeKitten(chunks)
                out = list(engine("kitten",model).stream("Olá.","pt","Juliana"))
                np.testing.assert_array_equal(np.concatenate(out),np.concatenate(expected))
                self.assertEqual(model.calls,[("Olá.","pt","Juliana")])

def client(backend, model):
    class Loaded(Backend):
        def load(self): self.model = model
    return TestClient(create_app(Loaded,lambda:config(backend)))

def post(c, text, fmt):
    return c.post("/v1/audio/speech",headers=AUTH,
                  json={"model":"tts-1","input":text,"voice":"alloy","response_format":fmt})

class HTTPErrors(unittest.TestCase):
    def check(self, models, status):
        for name,backend,model in models:
            with client(backend,model) as c:
                for fmt in ["wav","pcm"]:
                    with self.subTest(model=name,format=fmt):
                        r = post(c,"...",fmt)
                        self.assertEqual(r.status_code,status,r.content[:200])
                        self.assertIn("error",r.json())
                        self.assertNotIn(SECRET,r.text)

    def test_no_audio(self):
        empty = np.zeros(0,dtype=np.float32)
        self.check([("neutts no chunks","neutts",FakeNeu(output=[])),
                    ("neutts empty chunk","neutts",FakeNeu(output=[empty])),
                    ("kitten no chunks","kitten",FakeKitten()),
                    ("kitten empty chunk","kitten",FakeKitten([empty]))],400)

    def test_value_error(self):
        self.check([("neutts","neutts",FakeNeu(error=ValueError(SECRET))),
                    ("kitten","kitten",FakeKitten(error=ValueError(SECRET)))],400)

    def test_other_error(self):
        for error in [RuntimeError(SECRET),OSError(SECRET),KeyError(SECRET)]:
            self.check([("neutts "+type(error).__name__,"neutts",FakeNeu(error=error)),
                        ("kitten "+type(error).__name__,"kitten",FakeKitten(error=error))],500)

class Hush(unittest.TestCase):
    """The noise many voices make before the first word."""
    def audio(self, speech_ms, pause=.0005):
        out = np.full(24*1000,pause,np.float32)
        out[24*225:24*500] = .2  # The noise.
        out[24*speech_ms:] = .3
        return out

    def test_silences_the_noise_and_keeps_the_speech(self):
        before = self.audio(700)
        after = hush(before,24*700)
        self.assertEqual((len(after),after.dtype,abs(after[:24*600]).max()),(len(before),before.dtype,0))
        np.testing.assert_array_equal(after[24*700:],before[24*700:])
        self.assertAlmostEqual(float(before[24*300]),.2)  # The model's own array is left alone.

    def test_keeps_a_word_that_starts_ahead_of_its_moment(self):
        before = self.audio(620)
        after = hush(before,24*700)
        self.assertEqual(abs(after[:24*600]).max(),0)
        np.testing.assert_array_equal(after[24*620:],before[24*620:])

    def test_a_dip_within_the_first_sound_is_not_a_pause(self):
        before = self.audio(620)
        before[24*650:24*670] = 0
        np.testing.assert_array_equal(hush(before,24*700)[24*620:],before[24*620:])

    def test_unchanged_without_a_quiet_moment_or_time_before_speech(self):
        loud = self.audio(700,.05)
        for samples, start in [(loud,24*700),(self.audio(700),24*250),(self.audio(700),0),
                               (self.audio(700)[:24*200],24*700),(np.zeros(0,np.float32),24*700)]:
            for meets in (False, True):
                if samples is loud and meets: continue
                self.assertIs(hush(samples,start,meets),samples)

    def test_cuts_where_the_noise_meets_the_word(self):
        before = self.audio(560,.03)  # No quiet moment: only a dip between the noise and an "s".
        before[24*200:24*225] = .03
        before[24*510:24*520] = .01
        after = hush(before,24*650,True)
        self.assertEqual(abs(after[:24*510]).max(),0)
        np.testing.assert_array_equal(after[24*520:],before[24*520:])

class Loudness(unittest.TestCase):
    def speak(self, voice, chunks, model="mini", start=0):
        engine = Backend(Config("kitten",KEY,"pt",("pt","es","fr"),2,4096,32768,600,"int8",kitten_model=model))
        engine.model = mock.Mock(word_start=start)
        engine.model.generate_stream.return_value = iter(chunks)
        return list(engine.stream("Olá.","pt",voice))

    def test_same_gain_in_every_chunk(self):
        chunks = [np.full(4800,.1,np.float32) for _ in range(3)]
        first, *others = self.speak("Rafael",chunks)
        louder = .1*10**(GAIN["Rafael"]/20)
        self.assertGreater(louder,.1)
        np.testing.assert_allclose(first,louder,rtol=1e-5)
        for chunk in others:
            self.assertEqual((chunk.dtype,abs(chunk[:3600]).max()),(np.float32,0))  # The joining pause.
            np.testing.assert_allclose(chunk[3600:],louder,rtol=1e-5)
        self.assertAlmostEqual(float(chunks[0][0]),.1)  # The model's own array is left alone.

    def test_nano_and_voices_not_measured_are_unchanged(self):
        shared = "Louis"  # A name that Nano has too.
        self.assertIn(shared,GAIN)
        for voice, model in [(shared,"nano"),("Diana","mini")]:
            chunk = Hush().audio(700) if model == "nano" else np.full(4800,.1,np.float32)
            np.testing.assert_array_equal(self.speak(voice,[chunk],model,24*700 if model == "nano" else 0)[0],chunk)

    def test_noise_is_judged_after_the_gain_and_only_in_the_first_chunk(self):
        pause = .004  # Quiet enough as it is (-48 dB), but not once Carmen is made 9 dB louder.
        chunk = Hush().audio(700,pause)
        chunk[:24*225] = pause
        first, second = self.speak("Thiago",[chunk,chunk],start=24*700)
        self.assertEqual(abs(first[:24*600]).max(),0)
        self.assertGreater(float(second[24*(150+300)]),.1)
        self.assertGreater(float(self.speak("Carmen",[chunk],start=24*700)[0][24*300]),.2)

    def test_voices_exist(self):
        voices = {v for names in KITTEN_MINI.values() for v in names}
        self.assertLessEqual(set(GAIN)|NOISE_MEETS,voices)

if __name__=="__main__": unittest.main()
