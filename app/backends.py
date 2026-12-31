import re
import warnings
import numpy as np
from .config import Config
from .lang import detector
from .pt import spell_out

NEUTTS = {
    "en": ["arthur", "nora"], "de": ["jonas", "lena"], "es": ["javier", "valeria"],
    "fr": ["camille", "louis", "elise"], "it": ["giulia", "luca"],
    "ja": ["haruka", "ren"], "ko": ["minji", "junho"],
    "pt": ["rafael", "sofia"], "zh": ["wei", "lin", "jun"],
}
KITTEN = {
    "en": ["Eleanor","Martha","Serena","Iris","Grace","Edith","Otis","Vincent","Max","Danny"],
    "de": ["Anna","Mia","Lukas","Paul"], "es": ["Sofia","Elena","Pablo","Mateo"],
    "it": ["Francesca","Alessandro","Giorgio","Davide"],
    "pt": ["Juliana","Larissa","Gustavo","Caio"], "ru": ["Olga","Tatiana","Sergei","Alexei"],
    "hi": ["Priya","Ananya","Arjun","Vikram"], "fr": ["Juliette","Gabriel","Nicolas"],
}
# One language per voice. No ja for Mini: it needs extra packages.
KITTEN_MINI = {
    "en": ["Eleanor","Martha","Serena","Iris","Grace","Edith","Diana","Otis","Vincent","Max","Danny"],
    "de": ["Lena","Greta","Jonas","Felix"], "es": ["Lucia","Carmen","Javier","Diego"],
    "it": ["Giulia","Chiara","Marco","Luca"], "pt": ["Beatriz","Camila","Thiago","Rafael"],
    "ru": ["Anastasia","Natasha","Dmitri","Ivan"], "hi": ["Priya","Ananya","Arjun","Vikram"],
    "da": ["Freja","Mads","Rasmus"], "fi": ["Aino","Helmi","Eero","Juho","Ville"],
    "fr": ["Camille","Chloe","Manon","Louis","Antoine","Julien","Mathis","Etienne"],
    "ko": ["Seoyeon","Minjun","Jihoon"], "nl": ["Sanne","Fenna","Daan","Bram","Joris"],
    "sv": ["Astrid","Elsa","Oskar"], "sw": ["Zawadi","Neema","Baraka","Juma"], "tr": ["Elif","Zeynep"],
}
# Alias voices are local substitutes, NOT imitations of OpenAI voices.
ALIASES = ["alloy","ash","ballad","coral","echo","fable","nova","onyx","sage","shimmer","verse","marin","cedar"]
FEMALE = {"alloy","coral","nova","sage","shimmer","marin"}
# Male voice names; a language's default of each gender is the first such voice in its list.
MALE = set("""arthur jonas javier louis luca ren junho rafael wei jun
    otis vincent max danny lukas paul pablo mateo alessandro giorgio davide gustavo caio sergei alexei
    arjun vikram gabriel nicolas felix diego marco thiago dmitri ivan mads rasmus eero juho ville
    antoine julien mathis etienne minjun jihoon daan bram joris oskar baraka juma""".split())

# Mini's voices differ by 15 dB. These dB bring each to -20 LUFS (median of six texts, December 2026), or as close as
# its peaks allow: Diego, Luca, Chloe and Louis stay 2 to 4 dB lower. The README tells how to measure them again.
# Voices not listed, such as those of languages nobody measured, stay as they are.
GAIN = {"Beatriz":-2.9, "Camila":-4.8, "Thiago":-2.6, "Rafael":5.6, "Lucia":-0.4, "Carmen":9.4, "Javier":-4.9, "Diego":0.9,
        "Giulia":-5.7, "Chiara":5.9, "Marco":6.2, "Luca":4.0, "Lena":-0.7, "Greta":1.1, "Jonas":4.7, "Felix":2.8,
        "Camille":7.4, "Chloe":4.9, "Manon":3.9, "Louis":2.0, "Antoine":0.8, "Julien":-2.9, "Mathis":1.1, "Etienne":7.2,
        "Eleanor":-4.2, "Martha":-2.4, "Serena":-5.4, "Iris":4.0, "Grace":-3.2, "Edith":-1.9, "Otis":-0.3, "Vincent":-2.9,
        "Max":4.4, "Danny":-0.1}

# Many Mini voices make a noise, a kind of choke, in the pause before the first word. In these it can run into the word.
NOISE_MEETS = {"Thiago","Camila","Lucia","Javier","Diego","Chiara","Luca"}
QUIET = 10**(-45/10)  # Power, after the gain: the same limit suits every voice.

def hush(samples, start, meets=False, rate=24000):
    """Silences what comes before the last quiet moment ahead of the first word, which the model puts at sample start."""
    size = rate//100  # 10 ms
    word = min(start, len(samples))//size
    first = 20  # Always silent before 200 ms.
    if word - 11 <= first:
        return samples
    power = np.mean(np.reshape(samples[:word*size],(-1,size))**2,axis=1)
    quiet = power <= QUIET
    # A sound may start 80 ms ahead of its moment. Later than that, only a longer quiet counts: the "d" of "Danke" has a dip.
    cuts = [i for i in range(first,word-2) if quiet[i] and (i < word-8 or quiet[i-2:i+1].all())]
    cut = cuts[-1] if cuts else 0
    if meets:  # The quietest moment where the noise gives way to an "s", say.
        begin = max(word-18,first)
        cut = max(cut, begin + int(power[begin:word-11].argmin()))
    if not cut:
        return samples
    out = samples.copy()
    out[:cut*size] = 0
    out[cut*size:(cut+1)*size] *= np.linspace(0,1,size,dtype=out.dtype)
    return out

# Where long text may be cut, best first. ASCII marks need a following space, so 3.14 and 25,90 stay whole.
BREAKS = [re.compile(p) for p in (r"(?<=[.!?…])(?=\s)|(?=\n)|(?<=[。！？])(?![。！？」』）”’])",
                                  r"(?<=[,;:—])(?=\s)|(?<=[、，；：])", r"(?=\s)")]

def split_text(text, limit):
    """Pieces of at most limit characters, ending at a sentence if possible, else a clause, a word, anywhere."""
    pieces, text = [], text.strip()
    while len(text) > limit:
        for pattern in BREAKS:
            cuts = [m.start() for m in pattern.finditer(text, 0, limit+1) if 0 < m.start() <= limit]
            if cuts:
                break
        cut = cuts[-1] if cuts else limit
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    return pieces + [text] if text else pieces

class Backend:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.table = "neutts" if cfg.backend == "neutts" else cfg.kitten_model
        self.voices = {"neutts":NEUTTS, "nano":KITTEN, "mini":KITTEN_MINI}[self.table]
        if any(lang not in self.voices for lang in cfg.languages):
            raise RuntimeError("TTS_LANGUAGES contains unsupported language")
        self.model_id = "neutts-mini-1" if cfg.backend == "neutts" else f"kitten-tts-2-{cfg.kitten_model}"
        self.sample_rate = 24000
        self.detect = detector(cfg.languages)

    def resolve(self, voice, language, text=""):
        """(language, voice) to speak with: the language asked for, else the one the text is written in."""
        v = voice.lower()
        # "auto" is no choice; of a regional tag such as pt-BR or en_US only the language counts.
        language = None if language in (None, "auto") else re.split("[-_]", language)[0]
        if language is not None and language not in self.cfg.languages:
            raise ValueError("Language is not enabled")
        if v in ALIASES:
            own, actual, male = self.cfg.language, None, v not in FEMALE
        else:
            matches = [(lang, name) for lang in self.cfg.languages for name in self.voices[lang] if name.lower() == v]
            if not matches:
                raise ValueError("Unknown voice; see GET /v1/voices")
            (own, actual), male = matches[0], v in MALE
        lang = language or self.detect(text, own)
        if actual is None or lang != own:
            voices = self.voices[lang]
            actual = next((name for name in voices if (name.lower() in MALE) == male), voices[0])
        return lang, actual

    def catalog(self):
        """{voice: label}, labelled with its language."""
        # NeuTTS has no Brazilian Portuguese of its own.
        names = {"pt":"pt-BR"} if self.cfg.backend == "kitten" else {}
        return {voice: f"{voice} ({names.get(lang, lang)})" for lang in self.cfg.languages for voice in self.voices[lang]}

    def default_speed(self, lang):
        # NeuTTS stays at 1: its streamed chunks are too small to stretch one by one.
        return self.cfg.pt_speed if self.cfg.backend == "kitten" and lang == "pt" else 1

    def load(self):
        # Downloads use HF_TOKEN from the environment: NeuTTS is gated, and Kitten is rate limited without it.
        if self.cfg.backend == "neutts":
            from neutts import NeuTTSMini
            self.model = NeuTTSMini(n_threads=self.cfg.threads, neural_engine="off")
        else:
            from .kitten import load_model
            self.model = load_model(self.cfg.kitten_model, self.cfg.kitten_weights, self.cfg.device, self.cfg.threads)

        for lang in self.cfg.languages:
            # Trigger lazy language weights and validate synthesis before ready.
            sample = {"pt":"Olá.", "en":"Hello.", "de":"Hallo.", "fr":"Bonjour.", "es":"Hola.",
                      "it":"Ciao.", "ru":"Привет.", "hi":"नमस्ते।", "ja":"こんにちは。", "ko":"안녕하세요.", "zh":"你好。",
                      "da":"Hej.", "fi":"Hei.", "nl":"Hallo.", "sv":"Hej.", "sw":"Habari.", "tr":"Merhaba." }[lang]
            audio = self.infer(sample, lang, self.voices[lang][0])
            if len(audio) == 0:
                raise RuntimeError("Model warmup returned no samples")

    # Kitten only. The sessions hold the weights and the GPU memory; upstream creates them again when needed.
    @property
    def loaded(self):
        return bool(self.model._sessions)

    def unload(self):
        self.model._sessions.clear()

    def infer(self, text, lang, voice):
        # The same path as requests (upstream NeuTTS infer() also stops at 30 s).
        chunks = list(self.stream(text, lang, voice))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def _written(self, text, lang):
        # Kitten hands Portuguese to espeak-ng as written; NeuTTS and other languages keep the original.
        return spell_out(text) if lang == "pt" else text

    def segments(self, text, lang, size=1000):
        """A long text, as written, in the pieces that workers take one by one."""
        return split_text(self._written(text, lang), size)

    def stream(self, text, lang, voice):
        if self.cfg.backend == "neutts":
            # NeuTTS only warns when it cuts audio off. Make that an error, with a global filter so worker
            # threads see it (catch_warnings is not thread-safe).
            warnings.filterwarnings("error", message="the audio stopped at the 30 s limit", category=UserWarning)
            try:
                # Short pieces: upstream caps the characters per call and 30 s per sentence.
                for piece in split_text(text, 100 if lang in ("zh","ja","ko") else 300):
                    yield from self.model.infer_stream(piece, language=lang, speaker=voice, sentences=True)
            except UserWarning:
                raise ValueError("Audio was cut off at the 30 s limit") from None
        else:
            # The pause generate() puts between chunks, which generate_stream() leaves out.
            gap = np.zeros(int(0.15*self.sample_rate), dtype=np.float32)
            mini = self.table == "mini"
            gain = np.float32(10**(GAIN.get(voice,0)/20) if mini else 1)
            for i, chunk in enumerate(self.model.generate_stream(self._written(text, lang), language=lang, voice=voice)):
                chunk = chunk*gain
                if i:
                    chunk = np.concatenate([gap, chunk])  # Together: one turn at the model.
                elif mini:
                    chunk = hush(chunk, self.model.word_start, voice in NOISE_MEETS)
                yield chunk
