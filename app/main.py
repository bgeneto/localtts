import asyncio
import hmac
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal
import anyio
import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers
from .config import Config
from .backends import Backend, ALIASES
from .jobs import Store, routes
from .audio import encode, stretch, MIMES

log = logging.getLogger("uvicorn.error")
ONE_CHUNK = 300  # Characters. KittenTTS cuts at 350 phonemes, so shorter texts are a single chunk.

def error(status, message, code, param=None, headers=None):
    kind = {401:"authentication_error",429:"rate_limit_error",500:"server_error",503:"server_error",507:"server_error"}.get(status,"invalid_request_error")
    return JSONResponse({"error":{"message":message,"type":kind,"param":param,"code":code}},status_code=status,headers=headers)

class Speech(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str = Field(min_length=1,max_length=80)
    input: str = Field(min_length=1,max_length=16384)
    voice: str = Field(min_length=1,max_length=80)
    response_format: Literal["mp3","opus","aac","flac","wav","pcm"] = "mp3"
    speed: float | None = Field(default=None,ge=0.25,le=4)
    language: str | None = Field(default=None,max_length=12)
    instructions: str | None = Field(default=None,max_length=4096)
    stream_format: Literal["audio","sse"] = "audio"

class Disconnected(Exception):
    """The client is gone: nothing left to synthesize for."""

class Job:
    """One request's audio generator. It runs in a worker thread, and only while holding the model."""
    def __init__(self, turn, gen, pull, keep, short):
        self.turn, self.gen, self.pull = turn, gen, pull
        # NeuTTS streams share state: keep the model until close(). Kitten takes turns chunk by chunk.
        self.keep, self.held = keep, False
        self.short = short
        self.ready = []  # Pulled and not yet handed out; None is the end.

    async def next(self, request=None):
        if self.ready and self.ready[0] is None:
            return None
        if not self.held:
            await self.turn.acquire()
            self.held = True
        try:
            # Asked only now: the wait for the model may have been long.
            if request is not None and await request.is_disconnected():
                raise Disconnected
            if not self.ready:
                self.ready.append(await anyio.to_thread.run_sync(self.pull))
            # Only another turn tells that a chunk was the last. With others queued, a short request would
            # wait behind all of them to learn that, so look now.
            if self.short and not self.keep and self.ready[-1] is not None and self.turn.statistics().tasks_waiting:
                self.ready.append(await anyio.to_thread.run_sync(self.pull))
            return self.ready.pop(0)
        finally:
            if not self.keep:
                self.release()

    async def close(self):
        try:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self.gen.close)
        finally:
            self.release()

    def release(self):
        if self.held:
            self.held = False
            self.turn.release()

class Admission:
    """Bounds the speech requests in flight, running or waiting, and so the audio held in memory."""
    def __init__(self, app, state):
        self.app, self.state = app, state
        self.count = self.size = 0  # Requests and their body bytes.

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope,receive,send)
        path = scope["path"]
        if not path.startswith("/v1/"):
            return await self.app(scope,receive,send)
        cfg = self.state.cfg
        headers = Headers(scope=scope)
        token = headers.get("authorization","").split(" ",1)
        if len(token) != 2 or token[0].lower() != "bearer" or not hmac.compare_digest(token[1].encode(),cfg.api_key.encode()):
            return await error(401,"Missing or invalid API key","invalid_api_key",headers={"WWW-Authenticate":"Bearer"})(scope,receive,send)
        if scope["method"] != "POST" or path not in ("/v1/audio/speech","/v1/audio/jobs"):
            return await self.app(scope,receive,send)
        # Creating a job doesn't use the model here: only its body is bounded (JSON may take 6 bytes per character).
        speech = path == "/v1/audio/speech"
        limit, seconds = (cfg.max_body,10) if speech else (65536+6*cfg.job_max_chars,60)
        busy = error(429,"Synthesis queue full; retry shortly","server_busy",headers={"Retry-After":"1"})
        if speech and self.count > cfg.queue:
            return await busy(scope,receive,send)
        self.count += speech
        if speech:
            self.state.used = float("inf")
        data = bytearray()
        start = time.monotonic()
        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        try:
            # Bound actual body length, not just Content-Length; deadline for slow uploads.
            length = headers.get("content-length")
            if length is not None:
                try:
                    if int(length) < 0 or int(length) > limit:
                        return await error(413,"Request body too large","body_too_large")(scope,receive,send)
                except ValueError:
                    return await error(400,"Invalid Content-Length","invalid_request")(scope,receive,send)
            if headers.get("content-encoding","identity").lower() != "identity":
                return await error(415,"Compressed request bodies are unsupported","unsupported_encoding")(scope,receive,send)
            try:
                with anyio.fail_after(seconds):
                    while True:
                        msg = await receive()
                        if msg["type"] == "http.disconnect":
                            return
                        part = msg.get("body",b"")
                        data.extend(part)
                        self.size += len(part)*speech
                        if len(data) > limit:
                            return await error(413,"Request body too large","body_too_large")(scope,receive,send)
                        if speech and self.count > 1 and self.size > 2*cfg.max_body:
                            return await busy(scope,receive,send)
                        if not msg.get("more_body",False):
                            break
            except TimeoutError:
                return await error(408,"Request body timeout","request_timeout")(scope,receive,send)
            sent = False
            async def replay():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type":"http.request","body":bytes(data),"more_body":False}
                return await receive()
            async def tagged(message):
                if message["type"] == "http.response.start":
                    message.setdefault("headers",[]).extend([(b"x-request-id",request_id.encode()),(b"cache-control",b"no-store")])
                await send(message)
            await self.app(scope,replay,tagged)
        finally:
            # A disconnect can leave a partially consumed generator, and NeuTTS still holding the model.
            close = scope["state"].get("close")
            try:
                if close:
                    await close()
            finally:
                self.count -= speech
                self.size -= len(data)*speech
                if speech and self.count == 0:
                    self.state.used = time.monotonic()
                log.info("%s request_id=%s duration_ms=%d","speech" if speech else "job",request_id,(time.monotonic()-start)*1000)

async def unload_idle(state):
    """Frees the model after a while without speech requests. The next one loads it again, in its turn."""
    idle = state.cfg.idle_unload
    while True:
        await asyncio.sleep(min(idle,1))
        if time.monotonic() - state.used >= idle and state.engine.loaded:
            async with state.turn:
                await anyio.to_thread.run_sync(state.engine.unload)
            log.info("idle: model unloaded")

def create_app(backend_factory=Backend, config_factory=Config.load):
    @asynccontextmanager
    async def lifespan(app):
        cfg = config_factory()
        app.state.cfg = cfg
        app.state.ready = False
        engine = backend_factory(cfg)
        await anyio.to_thread.run_sync(engine.load)
        app.state.engine = engine
        # Long texts: registered here, spoken by the worker containers (app/worker.py).
        app.state.jobs = Store(cfg.jobs_dir,cfg.job_keep_days) if cfg.workers else None
        app.state.turn = anyio.Semaphore(1)  # The model; first come, first served.
        app.state.used = time.monotonic()  # When the last speech request ended; infinity while there are any.
        idle = asyncio.create_task(unload_idle(app.state)) if cfg.idle_unload else None
        app.state.ready = True
        log.info("ready backend=%s languages=%s",cfg.backend,",".join(cfg.languages))
        yield
        app.state.ready = False
        if idle:
            idle.cancel()

    api = FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    api.add_middleware(Admission,state=api.state)

    @api.exception_handler(RequestValidationError)
    async def validation(request, exc):
        # Never echo submitted text or credentials.
        loc = exc.errors()[0].get("loc",()) if exc.errors() else ()
        return error(400,"Invalid request parameters","invalid_request",str(loc[-1]) if loc else None)

    @api.get("/health/live")
    async def live():
        return {"status":"ok"}

    @api.get("/health/ready")
    async def ready():
        return JSONResponse({"status":"ready" if api.state.ready else "not_ready"},status_code=200 if api.state.ready else 503)

    @api.get("/v1/models")
    async def models():
        return {"object":"list","data":[{"id":api.state.engine.model_id,"object":"model","created":0,"owned_by":"local"}]}

    @api.get("/v1/voices")
    async def voices():
        cfg, eng = api.state.cfg, api.state.engine
        return {"model":eng.model_id,"default_language":cfg.language,"voices":{lang:eng.voices[lang] for lang in cfg.languages},"aliases":ALIASES}

    # The two lists Open WebUI and its forks ask for to fill their selectors.
    @api.get("/v1/audio/voices")
    async def audio_voices():
        return {"voices":[{"id":voice,"name":name} for voice,name in api.state.engine.catalog().items()]}

    @api.get("/v1/audio/models")
    async def audio_models():
        return {"models":[{"id":api.state.engine.model_id},{"id":"tts-1"}]}

    @api.post("/v1/audio/speech")
    async def speech(req: Speech, request: Request):
        cfg, eng = api.state.cfg, api.state.engine
        if req.model not in {eng.model_id,"tts-1","tts-1-hd","gpt-4o-mini-tts"}:
            return error(404,"Model not loaded","model_not_found","model")
        if not req.input.strip() or len(req.input)>cfg.max_chars:
            return error(400,f"Input must contain 1–{cfg.max_chars} characters","invalid_input","input")
        if req.instructions and req.instructions.strip():
            return error(400,"Free-form voice instructions are unsupported","unsupported_parameter","instructions")
        if req.stream_format != "audio":
            return error(400,"Only audio streaming is supported","unsupported_parameter","stream_format")
        try:
            lang, voice = eng.resolve(req.voice,req.language.lower() if req.language else None,req.input)
        except ValueError as e:
            return error(400,str(e),"invalid_voice","voice")
        speed = eng.default_speed(lang) if req.speed is None else req.speed
        headers = {"X-TTS-Model":eng.model_id,"X-TTS-Voice":voice,"X-TTS-Language":lang,
                   "X-Audio-Sample-Rate":str(eng.sample_rate),"X-Accel-Buffering":"no"}
        # Native streaming sends each chunk as it is made; other requests collect them all, then encode.
        native = req.response_format == "pcm" and (speed == 1 or cfg.backend == "kitten")
        try:
            gen = iter(eng.stream(req.input,lang,voice))
            # The duration limit counts samples before the tempo change.
            limit, count = cfg.max_audio_seconds * eng.sample_rate, 0
            def pull():
                nonlocal count
                try:
                    for samples in gen:
                        count += np.size(samples)
                        if count > limit:
                            # A 400 before headers are sent; afterwards it terminates the stream.
                            raise ValueError
                        chunk = stretch(samples,speed,eng.sample_rate,cfg.max_audio_seconds) if native else np.ravel(samples)
                        if len(chunk):
                            return chunk
                    return None
                except Exception as e:
                    # Keep ValueError (a 400) apart, but drop upstream text: it may quote the input.
                    kind = ValueError if isinstance(e, ValueError) else RuntimeError
                    raise kind("Audio generation failed") from None
            job = Job(api.state.turn,gen,pull,keep=cfg.backend == "neutts",short=len(req.input) <= ONE_CHUNK)
            request.state.close = job.close
            if native:
                # Prefetch the first nonempty chunk before sending headers.
                first = await job.next(request)
                if first is None:
                    raise ValueError("Empty audio stream")
                async def body():
                    yield first
                    # No disconnect check here: Starlette is listening for it and cancels this.
                    while (chunk := await job.next()) is not None:
                        yield chunk
                return StreamingResponse(body(),media_type=MIMES["pcm"],headers=headers)
            chunks = []
            while (chunk := await job.next(request)) is not None:
                chunks.append(chunk)
            await job.close()  # Encoding doesn't need the model.
            def finish():
                samples = np.concatenate(chunks or [np.zeros(0,np.float32)])
                return encode(samples,req.response_format,speed,eng.sample_rate,cfg.max_audio_seconds)
            data = await anyio.to_thread.run_sync(finish)
            return Response(data,media_type=MIMES[req.response_format],headers=headers)
        except Disconnected:
            return Response(status_code=499)  # Never delivered.
        except ValueError:
            return error(400,"Audio exceeded configured limits or input could not be synthesized","invalid_input","input")
        except Exception:
            # Avoid logging upstream errors that could include user text or secrets.
            log.error("Synthesis failed request_id=%s",request.state.request_id)
            return error(500,"Speech synthesis failed","synthesis_failed")

    api.include_router(routes(error))
    return api

app = create_app()
