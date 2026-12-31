"""KittenTTS with the changes it needs to run here: no torch and no Hugging Face repo listing."""
import functools
import json
import os
import re
from types import SimpleNamespace
from kittenml import KittenTTS
from kittenml.kittentts2_tiny import model
from kittenml.kittentts2_tiny.frontend import english
from kittenml.kittentts2_tiny.frontend.espeak import EspeakFallback

class Fallback(english.Fallback):
    """CMUdict as upstream, then espeak (which the model was trained with) instead of the torch BART."""
    def __init__(self, model_dir, cmu_lexicon):
        # Not calling super(): it imports torch. These are all the attributes the inherited methods read.
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            chars = json.load(f)["grapheme_chars"]
        with open(cmu_lexicon, encoding="utf-8") as f:
            self.cmu = json.load(f)
        letters = re.escape("".join(chars[4:]))  # the first four are placeholders for special tokens
        self._pieces = re.compile(rf"(\d+)|([{letters}]+)|(.)", re.S)
        self._espeak = EspeakFallback(british=False)
        self.used, self.skipped = [], []

    def _bart(self, word):
        return self._espeak(SimpleNamespace(text=word))[0] or ""

def g2p_dir(self):
    # By name: snapshot_download lists the repo, which HF rate limits (429) for anonymous callers,
    # and would fetch BART weights we don't use.
    root = self.config.get("g2p_dir", "g2p")
    self._fetch(f"{root}/g2p_bart_en_us/config.json")
    return os.path.dirname(self._fetch(f"{root}/cmu_misaki_us.json"))

english.Fallback = Fallback
model.KittenTTS2Tiny._g2p_dir = g2p_dir

def require_gpu(tts):
    """ONNX Runtime falls back to the CPU silently when CUDA can't start: refuse to serve like that."""
    create = tts._session
    def session(lang):
        s = create(lang)
        if s.get_providers()[0] != "CUDAExecutionProvider":
            tts._sessions.clear()  # Upstream keeps it: without this, no later request could try the GPU again.
            raise RuntimeError("TTS_DEVICE=gpu but ONNX Runtime could not start CUDA; "
                               "check the GPU, its driver and the CUDA libraries")
        return s
    tts._session = session

def load_model(name, weights, device, threads):
    if device == "gpu":
        import onnxruntime
        onnxruntime.preload_dlls()  # Finds the CUDA libraries installed by pip.
    tts = KittenTTS(f"KittenML/kitten-tts-2-{name}", backend="onnx",
                    device="cuda" if device == "gpu" else "cpu", weights=weights)
    # Each file is looked up at Hugging Face once: loading again after an idle unload needs no network.
    tts._fetch = functools.cache(tts._fetch)
    if device == "gpu":
        require_gpu(tts)
    # ONNX Runtime ignores OMP_NUM_THREADS; sessions are created on first use and read this.
    tts.threads = threads
    return tts
