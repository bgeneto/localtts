"""Speaks the jobs queued for long texts: python -m app.worker. Several may run at once, each with its own model."""
import gc
import logging
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
import numpy as np
from .audio import Stopped, join, pcm16, replacing
from .backends import Backend, split_text
from .config import Config

log = logging.getLogger("tts.worker")
LEASE, POLL, IDLE = 30.0, 1.0, 60.0  # Seconds. IDLE: without work for this long, the model is dropped, unless TTS_IDLE_UNLOAD says when.
PIECE = 200  # Characters per synthesis call: what a stop or a failure costs at most.

class LoadError(Exception):
    """The model did not load; holds only the type of the error."""

@contextmanager
def heartbeat(store, task, every):
    """Renews the lease whatever the main thread is busy with. Yields an event, set once the lease is lost."""
    lost, done = threading.Event(), threading.Event()
    def beat():
        while not done.wait(every):
            try:
                if not store.renew(task):
                    return lost.set()
            except Exception as e:  # Such as a locked database: the next beat tries again.
                log.warning("renew failed job=%s error=%s",task.job,type(e).__name__)
    thread = threading.Thread(target=beat,daemon=True)
    thread.start()
    try:
        yield lost
    finally:
        done.set()
        thread.join()

class Worker:
    def __init__(self, store, engine, lease=LEASE, poll=POLL, idle=IDLE):
        self.store, self.engine = store, engine
        self.lease, self.poll, self.idle = lease, poll, idle
        self.stopping = False  # A plain flag: a signal handler must not take locks.
        self.loaded, self.loader = False, None

    def run(self):
        """Works until told to stop. Returns the exit code."""
        swept = used = float("-inf")
        while not self.stopping:
            try:
                if time.monotonic() - swept >= 3600:
                    swept = time.monotonic()  # First: a failing sweep must not keep jobs waiting.
                    self.store.expire()
                if task := self.store.claim(self.engine.model_id):
                    try:
                        self.work(task)
                    finally:
                        used = time.monotonic()
                    continue
                if self.loaded and time.monotonic() - used >= self.idle:
                    self.engine.model, self.loaded = None, False
                    gc.collect()
                    log.info("idle: model unloaded")
            except LoadError as e:
                log.error("model load failed error=%s",e)
                return 1
            except Exception as e:  # Such as a locked database or a full disk: carry on. Messages may quote text.
                log.warning("error=%s",type(e).__name__)
            time.sleep(self.poll)
        return 0

    def work(self, task):
        """One claimed segment, or the join. Left without an outcome, it is retried when the lease expires."""
        try:
            with heartbeat(self.store,task,self.lease/3) as lost:
                def stop():
                    return self.stopping or lost.is_set()
                try:
                    if task.index is None:
                        self.assemble(task,stop)
                    else:
                        self.speak(task,stop)
                except Exception:
                    if not stop():
                        raise
                    raise Stopped from None  # Ctrl-C reaches FFmpeg too: a stop, not a failure.
        except Stopped:
            log.info("dropped job=%s index=%s",task.job,task.index)
            if self.stopping:
                self.store.release(task)
        except (LoadError, OSError):
            self.store.release(task)  # The model or the disk, not the text: don't count the attempt.
            raise

    def load(self):
        """Loads the model aside, so that a signal is heeded even during a long download."""
        failure = []
        def load():
            try:
                self.engine.load()
            except BaseException as e:
                failure.append(type(e).__name__)
        started = time.monotonic()
        self.loader = threading.Thread(target=load,daemon=True)
        self.loader.start()
        while self.loader.is_alive():
            if self.stopping:
                raise Stopped
            self.loader.join(0.2)
        if failure:
            raise LoadError(failure[0])
        self.loaded = True
        log.info("model loaded duration_s=%.1f",time.monotonic()-started)

    def say(self, piece, task):
        """PCM of one piece: empty if it has nothing to pronounce, None if it fails twice."""
        for attempt in (1, 2):
            try:
                chunks = [np.ravel(c) for c in self.engine.stream(piece,task.lang,task.voice)]
                return pcm16(np.concatenate(chunks)) if chunks else b""
            except Exception as e:
                log.warning("piece failed job=%s index=%d attempt=%d error=%s",task.job,task.index,attempt,type(e).__name__)
        return None

    def speak(self, task, stop):
        if not self.loaded:
            self.load()
        started = time.monotonic()
        rate = self.engine.sample_rate
        pause = bytes(2 * int(0.15*rate))
        pieces = split_text(task.text,PIECE)
        skipped, size = [], 0
        path = self.store.segment_path(task.job,task.index)
        with replacing(path) as (f, _):
            for piece in pieces:
                if stop():
                    raise Stopped
                audio = self.say(piece,task)
                if audio is None:
                    skipped.append(piece[:80])
                elif audio:
                    size += f.write(audio) + f.write(pause)
            if stop():
                raise Stopped
        seconds = size / 2 / rate
        self.store.done(task,seconds,skipped,spoke=not pieces or len(skipped) < len(pieces))
        log.info("segment job=%s index=%d audio_s=%.1f duration_s=%.1f skipped=%d",
                 task.job,task.index,seconds,time.monotonic()-started,len(skipped))

    def assemble(self, task, stop):
        started = time.monotonic()
        paths = [self.store.segment_path(task.job,i) for i in range(task.segments)]
        out = self.store.output_path(task.job,task.format)
        try:
            seconds = join(paths,out,task.format,task.speed,self.engine.sample_rate,stop)
        except ValueError:
            self.store.failed(task,"No audio could be generated")
            return
        self.store.completed(task,seconds)
        log.info("joined job=%s audio_s=%.1f duration_s=%.1f",task.job,seconds,time.monotonic()-started)

def main(config_factory=Config.load, backend_factory=Backend, store_factory=None):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s")  # Libraries: warnings only.
    log.setLevel(logging.INFO)
    logging.getLogger("phonemizer").setLevel(logging.ERROR)  # A harmless "words count mismatch" per sentence.
    cfg = config_factory()
    if cfg.workers == 0:
        log.info("TTS_WORKERS=0: jobs are disabled")
        return 0
    if store_factory is None:
        from .jobs import Store as store_factory
    worker = Worker(store_factory(cfg.jobs_dir,keep_days=cfg.job_keep_days,lease=LEASE),backend_factory(cfg),idle=cfg.idle_unload or IDLE)
    def stop(*_):
        worker.stopping = True
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number,stop)
    log.info("worker started model=%s",worker.engine.model_id)
    status = worker.run()
    if worker.loader and worker.loader.is_alive():
        # Interpreter shutdown under a thread still in native code can abort.
        logging.shutdown()
        os._exit(status)
    return status

if __name__ == "__main__":
    sys.exit(main())
