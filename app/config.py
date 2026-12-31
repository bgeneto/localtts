import os
from dataclasses import dataclass

def secret(name: str, required: bool = False) -> str:
    value = os.getenv(name, "").strip()
    if required and (len(value) < 32 or any(c.isspace() for c in value)):
        raise RuntimeError(f"{name} must be a secret of at least 32 non-whitespace characters")
    return value

def integer(name, default, low, high):
    value = int(os.getenv(name, str(default)))
    if not low <= value <= high:
        raise RuntimeError(f"{name} out of range: {low}..{high}")
    return value

def number(name, default, low, high):
    value = float(os.getenv(name, str(default)))
    if not low <= value <= high:  # Also rejects nan.
        raise RuntimeError(f"{name} out of range: {low}..{high}")
    return value

@dataclass(frozen=True)
class Config:
    backend: str
    api_key: str
    language: str
    languages: tuple[str, ...]
    threads: int
    max_chars: int
    max_body: int
    max_audio_seconds: int
    kitten_weights: str
    pt_speed: float = 1
    kitten_model: str = "nano"
    device: str = "cpu"
    queue: int = 128  # Speech requests that may wait for the one running; 0 refuses them.
    workers: int = 0  # Worker containers for long texts; 0 turns jobs off.
    job_max_chars: int = 1_000_000
    job_queue: int = 20  # Unfinished jobs.
    job_keep_days: float = 7  # Finished jobs are deleted after this; 0 keeps them.
    jobs_dir: str = "/jobs"
    idle_unload: float = 0  # Seconds without requests until the API frees the model; 0 keeps it.

    @classmethod
    def load(cls):
        backend = os.getenv("TTS_BACKEND", "kitten")
        language = os.getenv("TTS_LANGUAGE", "pt").strip().lower()
        languages = tuple(dict.fromkeys(x.strip().lower() for x in os.getenv("TTS_LANGUAGES", "pt,en").split(",") if x.strip()))
        # int8 by default: as fast as int4 on Nano, 15-30% faster on Mini.
        weights = os.getenv("TTS_KITTEN_WEIGHTS", "int8")
        model = os.getenv("TTS_KITTEN_MODEL", "nano")
        device = os.getenv("TTS_DEVICE", "cpu")
        if backend not in {"neutts", "kitten"} or weights not in {"int4", "int8"} or language not in languages:
            raise RuntimeError("Invalid backend, weights or default language")
        if model not in {"nano", "mini"} or device not in {"cpu", "gpu"}:
            raise RuntimeError("TTS_KITTEN_MODEL must be nano or mini, TTS_DEVICE cpu or gpu")
        if device == "gpu":
            if backend == "neutts":
                raise RuntimeError("TTS_DEVICE=gpu: only the Kitten backend supports the GPU")
            weights = "int8"  # ONNX Runtime's CUDA provider can't run the int4 graphs.
        idle = integer("TTS_IDLE_UNLOAD",0,0,86400)
        if idle and backend == "neutts":
            raise RuntimeError("TTS_IDLE_UNLOAD: only the Kitten backend supports it")
        return cls(backend, secret("TTS_API_KEY", True), language, languages,
                   integer("TTS_THREADS",4,1,64), integer("TTS_MAX_CHARS",4096,1,16384),
                   integer("TTS_MAX_BODY_BYTES",32768,1024,262144),
                   integer("TTS_MAX_AUDIO_SECONDS",600,1,1800), weights,
                   number("TTS_PT_SPEED",1,0.25,4), model, device,
                   integer("TTS_QUEUE",128,0,1000), integer("TTS_WORKERS",0,0,64),
                   integer("TTS_JOB_MAX_CHARS",1_000_000,1,10_000_000), integer("TTS_JOB_QUEUE",20,1,1000),
                   number("TTS_JOB_KEEP_DAYS",7,0,3650), os.getenv("TTS_JOBS_DIR", "/jobs"), idle)
