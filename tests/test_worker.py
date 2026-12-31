import logging
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from unittest import mock
import numpy as np
from app import worker as module
from app.audio import MIMES, Stopped, join
from app.backends import split_text
from app.config import Config
from app.jobs import Store
from app.worker import Worker, main

RATE, PAUSE = 24000, 3600
ROOT = Path(__file__).resolve().parent.parent
# Sentences of 150 characters: one piece each at 200.
SENTENCES = [f"{letter * 149}." for letter in "abcdef"]
TEXT = " ".join(SENTENCES[:3])
module.log.addHandler(logging.NullHandler())
module.log.propagate = False

@dataclass(frozen=True)
class Task:
    job: str
    index: int | None
    text: str
    lang: str
    voice: str
    speed: float
    format: str
    segments: int
    token: str

class FakeStore:
    """app/jobs.py's Store, in memory."""
    def __init__(self, root, lease=30.0, clock=time.monotonic):
        self.root, self.lease, self.clock = Path(root), lease, clock
        self.lock = threading.RLock()
        self.jobs, self.log = {}, []

    def create(self, segments, speed=1, format="pcm"):
        job = f"job_{uuid.uuid4().hex}"
        self.jobs[job] = {"segments":segments,"speed":speed,"format":format,"status":"running",
                          "done":{},"held":{},"seconds":None}
        (self.root/job).mkdir(parents=True)
        return job

    def claim(self, model):
        with self.lock:
            for job, j in self.jobs.items():
                if j["status"] != "running":
                    continue
                waiting = [i for i in range(len(j["segments"])) if i not in j["done"]] or [None]
                for index in waiting:
                    if index not in j["held"] or j["held"][index][1] <= self.clock():
                        token = uuid.uuid4().hex
                        j["held"][index] = (token, self.clock() + self.lease)
                        return Task(job,index,"" if index is None else j["segments"][index],"en","v",
                                    j["speed"],j["format"],len(j["segments"]),token)

    def held(self, task):
        j = self.jobs[task.job]
        return j["status"] == "running" and j["held"].get(task.index, (None,))[0] == task.token

    def renew(self, task):
        with self.lock:
            self.log.append(("renew",task.index))
            if self.held(task):
                self.jobs[task.job]["held"][task.index] = (task.token, self.clock() + self.lease)
                return True
            return False

    def release(self, task):
        with self.lock:
            self.log.append(("release",task.index))
            if self.held(task):
                del self.jobs[task.job]["held"][task.index]

    def done(self, task, seconds, skipped=[], spoke=True):
        with self.lock:
            if not self.held(task):
                return False
            self.log.append(("done",task.index))
            self.jobs[task.job]["done"][task.index] = (seconds, list(skipped), spoke)
            del self.jobs[task.job]["held"][task.index]
            return True

    def completed(self, task, seconds):
        with self.lock:
            if not self.held(task):
                return False
            self.jobs[task.job].update(status="completed",seconds=seconds)
            for path in (self.root/task.job).glob("*.pcm"):
                if path.name != "audio.pcm":
                    path.unlink()
            return True

    def failed(self, task, message):
        with self.lock:
            if self.held(task):
                self.jobs[task.job].update(status="failed",error=message)

    def segment_path(self, job, index): return self.root/job/f"{index}.pcm"
    def output_path(self, job, format): return self.root/job/f"audio.{format}"
    def expire(self): self.log.append(("expire",None))

class Engine:
    """A Backend whose audio tells which piece it is: len(text) samples of ord(first letter)/1000."""
    model_id, sample_rate = "fake", RATE
    def __init__(self, broken=(), silent=(), flaky=()):
        self.broken, self.silent, self.flaky = set(broken), set(silent), set(flaky)
        self.calls, self.loads, self.model = [], 0, None

    def load(self):
        self.loads += 1
        self.model = object()

    def stream(self, text, lang, voice):
        assert self.model, "stream() before load()"
        self.calls.append(text)
        key = text[0]
        if key in self.broken:
            raise RuntimeError("secret " + text)
        if key in self.flaky:
            self.flaky.remove(key)
            yield np.ones(10,np.float32)  # Partial audio that must not be kept.
            raise RuntimeError("once")
        if key in self.silent:
            return
        audio = np.full(len(text), ord(key)/1000, np.float32)
        yield audio[:10]
        yield audio[10:]

def samples(path):
    return np.frombuffer(path.read_bytes(),"<i2")

def expected(*letters):
    return np.concatenate([np.concatenate([np.full(150,round(ord(x)/1000*32767),"<i2"),np.zeros(PAUSE,"<i2")])
                           for x in letters])

def drain(w):
    while task := w.store.claim("fake"):
        w.work(task)

def tone(path, seconds):
    t = np.arange(int(seconds*RATE))
    path.write_bytes((6000*np.sin(2*np.pi*220*t/RATE)).astype("<i2").tobytes())
    return path

def duration(path):
    def probe(*args):
        return float(subprocess.run(["ffprobe","-v","error",*args,"-of","csv=p=0",str(path)],
                                    capture_output=True,text=True,check=True).stdout)
    if path.suffix == ".aac":  # ADTS has no duration, only a guess from the bitrate: count its frames.
        return probe("-count_packets","-show_entries","stream=nb_read_packets") * 1024 / RATE
    return probe("-show_entries","format=duration")

def create(store, *segments):
    return store.create(list(segments),lang="en",voice="v",speed=1,format="pcm",model="fake")

def run_until(test, w, condition):
    """Runs the worker in a thread until condition() holds; returns its exit status."""
    status = []
    thread = threading.Thread(target=lambda:status.append(w.run()))
    thread.start()
    deadline = time.monotonic() + 5
    while thread.is_alive() and not condition() and time.monotonic() < deadline:
        time.sleep(.01)
    w.stopping = True
    thread.join(5)
    test.assertTrue(condition())
    return status[0]

class Temp(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def job(self, *segments, engine=None, store=None, **kwargs):
        store = store or FakeStore(self.root)
        job = store.create(list(segments),**kwargs)
        return Worker(store,engine or Engine()), job

    def names(self, job):
        return sorted(p.name for p in (self.root/job).iterdir())

class Speaking(Temp):
    def test_pieces_in_order_with_exact_samples(self):
        w, job = self.job(TEXT, SENTENCES[3])
        w.work(w.store.claim("fake"))
        self.assertEqual(w.engine.calls,split_text(TEXT,200))
        np.testing.assert_array_equal(samples(self.root/job/"0.pcm"),expected("a","b","c"))
        self.assertEqual(w.store.jobs[job]["done"][0],(3*(150+PAUSE)/RATE,[],True))
        drain(w)
        np.testing.assert_array_equal(samples(self.root/job/"audio.pcm"),expected("a","b","c","d"))
        self.assertEqual(w.store.jobs[job]["seconds"],4*(150+PAUSE)/RATE)
        self.assertEqual((w.engine.loads,self.names(job)),(1,["audio.pcm"]))

    def test_retry_then_skip_and_silent_pieces(self):
        w, job = self.job(TEXT, engine=Engine(broken="b",flaky="a",silent="c"))
        with self.assertLogs("tts.worker","WARNING") as logs:
            w.work(w.store.claim("fake"))
        self.assertNotIn("secret",str(logs.output))
        self.assertEqual([c[0] for c in w.engine.calls],["a","a","b","b","c"])
        np.testing.assert_array_equal(samples(self.root/job/"0.pcm"),expected("a"))
        self.assertEqual(w.store.jobs[job]["done"][0][1:],(["b"*80],True))

    def test_all_raise(self):
        w, job = self.job(TEXT, engine=Engine(broken="abc"))
        drain(w)
        self.assertEqual(w.store.jobs[job]["done"][0],(0,[x[:80] for x in SENTENCES[:3]],False))
        self.assertEqual((w.store.jobs[job]["status"],self.names(job)),("failed",["0.pcm"]))

    def test_only_symbols_is_spoken(self):
        w, job = self.job("...", TEXT, engine=Engine(silent="."))
        drain(w)
        self.assertEqual(w.store.jobs[job]["done"][0],(0,[],True))
        self.assertEqual(w.store.jobs[job]["status"],"completed")

    def test_join_tolerates_a_segment_without_a_file(self):
        w, job = self.job(*SENTENCES[:3])
        for _ in range(3):
            w.work(w.store.claim("fake"))
        (self.root/job/"1.pcm").unlink()
        drain(w)
        np.testing.assert_array_equal(samples(self.root/job/"audio.pcm"),expected("a","c"))

class Leases(Temp):
    def test_lost_lease_drops_the_work(self):
        class Losing(Engine):
            def stream(self, text, lang, voice):
                store.jobs[job]["held"].clear()
                time.sleep(.15)  # The heartbeat finds out.
                yield from super().stream(text,lang,voice)
        store = FakeStore(self.root,lease=.09)
        w, job = self.job(TEXT,engine=Losing(),store=store)
        w.lease = .09
        w.work(store.claim("fake"))
        self.assertEqual((len(w.engine.calls),self.names(job)),(1,[]))
        self.assertFalse([x for x in store.log if x[0] in ("done","release")])

    def test_renewed_while_the_model_loads(self):
        stolen = []
        class Slow(Engine):
            def load(self):
                time.sleep(.5)
                stolen.append(store.claim("fake"))
                super().load()
        store = FakeStore(self.root,lease=.2)
        w, job = self.job(SENTENCES[0],engine=Slow(),store=store)
        w.lease = .2
        w.work(store.claim("fake"))
        self.assertEqual(stolen,[None])
        self.assertIn(0,store.jobs[job]["done"])

    def test_crash_and_resume(self):
        class Crash(BaseException): pass
        class Dying(Engine):
            def stream(self, text, lang, voice):
                if text[0] == "e": raise Crash
                yield from super().stream(text,lang,voice)
        now = [0.0]
        store = FakeStore(self.root,clock=lambda:now[0])
        w, job = self.job(TEXT," ".join(SENTENCES[3:]),engine=Dying(),store=store)
        with self.assertRaises(Crash):
            drain(w)
        self.assertEqual(self.names(job),["0.pcm"])
        other = Worker(store,Engine())
        self.assertIsNone(store.claim("fake"))  # Still leased to the dead one.
        now[0] = 31
        drain(other)
        self.assertEqual([c[0] for c in other.engine.calls],["d","e","f"])
        np.testing.assert_array_equal(samples(self.root/job/"audio.pcm"),expected(*"abcdef"))

    def test_concurrent_workers(self):
        store = FakeStore(self.root)
        jobs = [store.create([f"{x}{i} text" for i in range(5)]) for x in "abc"]
        workers = [Worker(store,Engine(),poll=.01) for _ in range(4)]
        threads = [threading.Thread(target=w.run) for w in workers]
        for t in threads: t.start()
        deadline = time.monotonic() + 5
        while any(store.jobs[j]["status"] != "completed" for j in jobs) and time.monotonic() < deadline:
            time.sleep(.01)
        for w in workers: w.stopping = True
        for t in threads: t.join(5)
        self.assertEqual([store.jobs[j]["status"] for j in jobs],["completed"]*3)
        self.assertEqual(sorted(c for w in workers for c in w.engine.calls),
                         sorted(f"{x}{i} text" for x in "abc" for i in range(5)))

class Running(Temp):
    def test_no_model_without_work_and_idle_unload(self):
        store = FakeStore(self.root)
        w = Worker(store,Engine(),poll=.01,idle=.05)
        self.assertEqual(run_until(self,w,lambda:("expire",None) in store.log),0)
        self.assertEqual(w.engine.loads,0)
        job = store.create([SENTENCES[0]])
        w.stopping = False
        run_until(self,w,lambda:store.jobs[job]["status"] == "completed" and w.engine.model is None)
        self.assertEqual((w.engine.loads,w.loaded),(1,False))

    def test_idle_time(self):
        for setting, idle in [(0,60),(5,5)]:
            cfg = Config("kitten","k"*40,"en",("en",),1,100,1024,10,"int8",workers=1,idle_unload=setting)
            with mock.patch.object(module.logging,"basicConfig"), mock.patch.object(module.signal,"signal"), \
                 mock.patch.object(Worker,"run",autospec=True,return_value=0) as run:
                main(lambda:cfg,lambda cfg:Engine(),lambda *a,**k:FakeStore(self.root))
            self.assertEqual(run.call_args.args[0].idle,idle)

    def test_transient_errors(self):
        class Flaky(FakeStore):
            failures = {"claim","renew","expire"}
            def fail(self, name):
                if name in self.failures:
                    self.failures.remove(name)
                    raise sqlite3.OperationalError("database is locked")
            def claim(self, model): self.fail("claim"); return super().claim(model)
            def renew(self, task): self.fail("renew"); return super().renew(task)
            def expire(self): self.fail("expire")
        class Slow(Engine):
            def stream(self, text, lang, voice):
                time.sleep(.1)
                yield from super().stream(text,lang,voice)
        store = Flaky(self.root,lease=.15)
        w, job = self.job(TEXT,engine=Slow(),store=store)
        w.lease, w.poll = .15, .01
        disk, real = [OSError(28,"No space left")], module.replacing
        def replacing(path):
            if disk: raise disk.pop()
            return real(path)
        with mock.patch.object(module,"replacing",replacing), self.assertLogs("tts.worker","WARNING"):
            run_until(self,w,lambda:store.jobs[job]["status"] == "completed")
        self.assertFalse(store.failures or disk)
        self.assertIn(("release",0),store.log)  # The full disk was not counted against the segment.

    def test_model_load_failure(self):
        class Broken(Engine):
            def load(self): raise RuntimeError("secret token")
        w, job = self.job(TEXT,engine=Broken())
        with self.assertLogs("tts.worker","ERROR") as logs:
            self.assertEqual(w.run(),1)
        self.assertIn("RuntimeError",logs.output[0])
        self.assertNotIn("secret",str(logs.output))
        self.assertEqual((w.store.jobs[job]["held"],w.store.log[-1]),({},("release",0)))

    def test_jobs_disabled(self):
        cfg = Config("kitten","k"*40,"en",("en",),1,100,1024,10,"int8",workers=0)
        with mock.patch.object(module.logging,"basicConfig"):
            self.assertEqual(main(lambda:cfg,self.fail,self.fail),0)

def child(root, mode):
    """The process test_sigterm signals: main() with a slow fake model."""
    class Slow(Engine):
        def load(self):
            print(mode,flush=True) if mode == "load" else None
            time.sleep(60 if mode == "load" else 0)
            super().load()
        def stream(self, text, lang, voice):
            print("piece",flush=True)
            time.sleep(.3)
            yield from super().stream(text,lang,voice)
    class Recording(FakeStore):
        def __init__(self, root, keep_days, lease):
            super().__init__(root,lease)
            self.create([" ".join(SENTENCES)])
        def release(self, task):
            super().release(task)
            print("released",len(self.jobs[task.job]["held"]),sorted(p.name for p in (self.root/task.job).iterdir()),flush=True)
    cfg = Config("kitten","k"*40,"en",("en",),1,100,1024,10,"int8",workers=1,jobs_dir=root)
    store = (lambda root,keep_days,lease:Store(root,keep_days,lease=.5)) if mode == "real" else Recording
    sys.exit(main(lambda:cfg,lambda cfg:Slow(),store))

def spawn(test, root, mode):
    command = [sys.executable,"-c","import sys; from tests.test_worker import child; child(*sys.argv[1:])",str(root),mode]
    process = subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                               env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
    test.addCleanup(process.communicate)
    test.addCleanup(process.kill)
    return process

class Signals(Temp):
    def test_sigterm(self):
        for mode, ready in [("speak","piece"),("load","load")]:
            with self.subTest(mode):
                process = spawn(self,self.root/mode,mode)
                self.assertEqual(process.stdout.readline().strip(),ready)
                start = time.monotonic()
                process.send_signal(signal.SIGTERM)
                out, err = process.communicate(timeout=10)
                self.assertEqual(process.returncode,0,err)
                self.assertLess(time.monotonic()-start,3)
                self.assertIn("released 0 []",out,err)
                self.assertNotIn("a"*20,err)

class RealStore(Temp):
    """With app/jobs.py itself."""
    def test_concurrent_workers(self):
        store = Store(self.root)
        jobs = [create(store,*[f"{x}{i} text" for i in range(4)]) for x in "abc"]
        workers = [Worker(store,Engine(),poll=.01) for _ in range(3)]
        def finished():
            return all(store.get(j)["status"] == "completed" for j in jobs)
        others = [threading.Thread(target=w.run) for w in workers[1:]]
        for t in others: t.start()
        try:
            run_until(self,workers[0],finished)
        finally:
            for w in workers: w.stopping = True
            for t in others: t.join(5)
        self.assertEqual(sorted(c for w in workers for c in w.engine.calls),
                         sorted(f"{x}{i} text" for x in "abc" for i in range(4)))
        for job in jobs:
            self.assertEqual(self.names(job),["audio.pcm"])
            self.assertAlmostEqual(store.get(job)["audio_seconds"],4*(7+PAUSE)/RATE,places=3)

    def test_killed_worker_is_taken_over(self):
        store = Store(self.root,lease=.5)
        job = create(store,TEXT," ".join(SENTENCES[3:]))
        process = spawn(self,self.root,"real")
        for _ in range(4):  # Into the second segment.
            self.assertEqual(process.stdout.readline().strip(),"piece")
        process.kill()
        process.wait()
        self.assertEqual(store.get(job)["status"],"running")
        run_until(self,Worker(store,Engine(),lease=.5,poll=.05),lambda:store.get(job)["status"] == "completed")
        np.testing.assert_array_equal(samples(self.root/job/"audio.pcm"),expected(*"abcdef"))
        self.assertEqual(self.names(job),["audio.pcm"])

    def test_sigterm_frees_the_segment_at_once(self):
        store = Store(self.root)
        job = create(store,TEXT)
        process = spawn(self,self.root,"real")
        self.assertEqual(process.stdout.readline().strip(),"piece")
        process.send_signal(signal.SIGTERM)
        err = process.communicate(timeout=10)[1]
        self.assertEqual(process.returncode,0,err)
        self.assertEqual(self.names(job),[])
        self.assertEqual(store.claim("fake").index,0)

    def test_deleted_while_being_spoken(self):
        store = Store(self.root,lease=.09)
        job = create(store,TEXT)
        class Deleting(Engine):
            def stream(self, text, lang, voice):
                store.delete(job)
                time.sleep(.15)
                yield from super().stream(text,lang,voice)
        w = Worker(store,Deleting(),lease=.09)
        w.work(store.claim("fake"))
        self.assertEqual((len(w.engine.calls),list(self.root.glob("job_*"))),(1,[]))

class Join(Temp):
    def test_every_format_and_speed(self):
        paths = [tone(self.root/f"{i}.pcm",s) for i,s in enumerate((.5,1,1.5))]
        paths.insert(1,self.root/"missing.pcm")
        for fmt in MIMES:
            for speed in (1, 1.25, .25):
                with self.subTest(format=fmt,speed=speed):
                    out = self.root/f"audio.{fmt}"
                    self.assertAlmostEqual(join(paths,out,fmt,speed,RATE,lambda:False),3/speed)
                    seconds = out.stat().st_size/2/RATE if fmt == "pcm" else duration(out)
                    self.assertAlmostEqual(seconds,3/speed,delta=.03*3/speed+.05)
                    if fmt == "wav" and speed == 1:
                        with wave.open(str(out)) as w:
                            self.assertEqual(w.getnframes(),3*RATE)
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_an_hour_in_constant_memory(self):
        paths = [tone(self.root/"0.pcm",60)] * 60
        for fmt in ("wav","pcm"):
            tracemalloc.start()
            try:
                start = time.monotonic()
                self.assertEqual(join(paths,self.root/f"audio.{fmt}",fmt,1,RATE,lambda:False),3600)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertLess(peak,1_000_000)
            self.assertLess(time.monotonic()-start,8)
            self.assertGreaterEqual((self.root/f"audio.{fmt}").stat().st_size,3600*RATE*2)
            (self.root/f"audio.{fmt}").unlink()

    def test_stop_and_failure_leave_nothing(self):
        paths = [tone(self.root/"0.pcm",60)] * 5
        for fmt, speed in [("mp3",1),("pcm",1),("wav",1.5)]:
            for after in (0, 3):
                with self.subTest(format=fmt,after=after):
                    calls = iter(range(after))
                    with self.assertRaises(Stopped):
                        join(paths,self.root/"audio",fmt,speed,RATE,lambda:next(calls,None) is None)
        with mock.patch("app.audio._ffmpeg",return_value=["ffmpeg","-no-such-option"]):
            with self.assertRaises(subprocess.CalledProcessError):
                join(paths,self.root/"audio","mp3",1,RATE,lambda:False)
        with self.assertRaises(ValueError):
            join([self.root/"missing.pcm"],self.root/"audio","mp3",1,RATE,lambda:False)
        self.assertEqual([p.name for p in self.root.iterdir()],["0.pcm"])

if __name__ == "__main__": unittest.main()
