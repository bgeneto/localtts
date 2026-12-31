"""The job queue and its endpoints. Time is a fake clock; only the multi-process tests use real processes."""
import multiprocessing
import os
import shutil
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from app.backends import Backend, split_text
from app.config import Config
from app.jobs import Full, Store, routes
from app.main import error
from app.pt import spell_out
from tests.test_pt import CASES

KEY = "sk-" + "a"*40
VOICE = {"lang":"pt","voice":"Juliana","speed":1.0,"format":"mp3","model":"m"}

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

def temporary(case):
    path = tempfile.mkdtemp()
    case.addCleanup(shutil.rmtree, path, True)
    return Path(path)

def work(store, task, seconds=1.0, **outcome):
    """What a worker does with a task."""
    if task.index is None:
        store.output_path(task.job, task.format).write_bytes(b"0123456789")
        return store.completed(task, seconds)
    store.segment_path(task.job, task.index).write_bytes(b"\0\0")
    return store.done(task, seconds, **outcome)

class Case(unittest.TestCase):
    def setUp(self):
        self.root, self.clock = temporary(self), Clock()
        self.store = Store(self.root, clock=self.clock)

    def create(self, *segments, **kwargs):
        return self.store.create(list(segments), **{**VOICE, **kwargs})

    def claim(self):
        return self.store.claim("m")

class Queue(Case):
    def test_lifecycle(self):
        job = self.create("um.", "dois..", format="pcm")
        status = self.store.get(job)
        self.assertRegex(job, "^job_[0-9a-f]{32}$")
        self.assertEqual((status["status"], status["progress"], status["characters"], status["created_at"],
                          status["started_at"], status["eta_seconds"], status["language"], status["response_format"]),
                         ("queued", 0, 9, 1000, None, None, "pt", "pcm"))
        self.assertIsNone(self.store.claim("other"))
        self.clock.now = 1005
        first = self.claim()
        self.assertEqual((first.job, first.index, first.text, first.voice, first.segments), (job, 0, "um.", "Juliana", 2))
        self.assertEqual((self.store.get(job)["status"], self.store.get(job)["started_at"]), ("running", 1005))
        self.assertTrue(work(self.store, first, 2, skipped=["x"*300]))
        status = self.store.get(job)
        self.assertEqual((status["progress"], status["audio_seconds"], status["skipped_count"], status["skipped"]),
                         (0.3333, 2, 1, ["x"*100]))
        work(self.store, self.claim(), 3)
        self.assertEqual((self.store.get(job)["status"], self.store.get(job)["progress"]), ("finishing", .9999))
        join = self.claim()
        self.assertEqual((join.index, join.format, self.store.unfinished()), (None, "pcm", 1))
        self.clock.now = 1100
        self.assertTrue(work(self.store, join, 4.5))
        status = self.store.get(job)
        self.assertEqual((status["status"], status["progress"], status["audio_seconds"], status["finished_at"]),
                         ("completed", 1, 4.5, 1100))
        # The segments are gone; the output, also a .pcm here, stays.
        self.assertEqual([p.name for p in (self.root/job).iterdir()], ["audio.pcm"])
        self.assertEqual((self.store.unfinished(), self.claim()), (0, None))

    def test_order_and_round_robin(self):
        a = self.create("a0", "a1", "a2")
        b = self.create("b0", "b1", "b2")
        order = []
        for _ in range(4):
            order.append(self.claim().text)
        c = self.create("c0")
        order += [self.claim().text for _ in range(3)]
        self.assertEqual(order, ["a0", "b0", "a1", "b1", "c0", "a2", "b2"])
        self.assertIsNone(self.claim())
        self.assertEqual([s["id"] for s in self.store.list()], [c, b, a])

    def test_lease_expiry_and_stale_token(self):
        job = self.create("um")
        old = self.claim()
        self.clock.now += 29
        self.assertIsNone(self.claim())
        self.assertTrue(self.store.renew(old))
        self.clock.now += 29
        self.assertIsNone(self.claim())
        self.clock.now += 1
        new = self.claim()
        self.assertEqual((new.index, new.token != old.token), (0, True))
        self.assertFalse(self.store.renew(old))
        self.assertFalse(self.store.done(old, 9, spoke=False))
        self.store.release(old)
        self.store.failed(old, "no")
        self.assertIsNone(self.claim())
        self.assertTrue(work(self.store, new))
        self.assertFalse(self.store.done(new, 1))  # Once.
        old = self.claim()
        self.clock.now += 30
        new = self.claim()
        self.assertFalse(self.store.renew(old))
        self.assertFalse(self.store.completed(old, 9))
        self.store.release(old)
        self.store.failed(old, "no")
        self.assertEqual((self.store.get(job)["status"], self.claim()), ("finishing", None))
        self.assertTrue(self.store.renew(new))
        self.assertTrue(work(self.store, new))
        self.assertFalse(self.store.completed(new, 1))
        self.assertEqual(self.store.get(job)["audio_seconds"], 1)

    def test_release_is_not_an_attempt(self):
        self.create("um")
        for _ in range(10):
            task = self.claim()
            self.assertEqual(task.index, 0)
            self.store.release(task)
            self.assertFalse(self.store.renew(task))
        work(self.store, self.claim())
        for _ in range(10):
            task = self.claim()
            self.assertIsNone(task.index)
            self.store.release(task)

    def test_three_attempts(self):
        job = self.create("kills workers", "fine")
        for attempt in range(3):
            last = self.claim()
            self.assertEqual(last.index, 0)
            if not attempt:
                work(self.store, self.claim())
            self.clock.now += 30
        join = self.claim()  # The segment is recorded as skipped, and nothing else is left.
        self.assertIsNone(join.index)
        status = self.store.get(job)
        self.assertEqual((status["skipped"], status["skipped_count"]), (["kills workers"], 1))
        self.assertFalse(self.store.done(last, 1))
        for _ in range(2):
            self.clock.now += 30
            self.assertIsNone(self.claim().index)
        self.clock.now += 30
        self.assertIsNone(self.claim())
        status = self.store.get(job)
        self.assertEqual(status["status"], "failed")
        self.assertTrue(status["error"])
        self.assertEqual(list((self.root/job).iterdir()), [])

    def test_join_handed_out_once(self):
        self.create("um", "dois")
        first, second = self.claim(), self.claim()
        work(self.store, second)
        self.assertIsNone(self.claim())
        work(self.store, first)
        self.assertIsNone(self.claim().index)
        self.assertIsNone(self.claim())

    def test_failure_rule(self):
        def run(spoken):
            job = self.create(*"x"*len(spoken))
            for spoke in spoken:
                work(self.store, self.claim(), spoke=bool(spoke))
            status = self.store.get(job)["status"]
            self.store.delete(job)
            return status
        self.assertEqual(run([0, 0, 0, 0]), "finishing")  # Fewer than 5.
        self.assertEqual(run([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]), "finishing")  # Half, not more.
        self.assertEqual(run([1, 1, 1, 1, 0, 0, 0, 0, 0]), "failed")
        job = self.create(*"x"*20)
        other = None
        for i in range(5):
            task = self.claim()
            other = self.claim()
            work(self.store, task, spoke=False)
            if i < 4:
                self.store.release(other)
        self.assertEqual(self.store.get(job)["status"], "failed")
        self.assertFalse(self.store.renew(other))
        self.assertFalse(self.store.done(other, 1))
        self.assertIsNone(self.claim())

    def test_delete_while_running(self):
        job = self.create("um", "dois")
        task = self.claim()
        self.assertTrue(self.store.delete(job))
        self.assertFalse(self.store.delete(job))
        self.assertFalse((self.root/job).exists())
        (self.root/job).mkdir()  # The worker writes on.
        self.store.segment_path(job, 0).write_bytes(b"\0\0")
        self.assertFalse(self.store.renew(task))
        self.assertFalse(self.store.done(task, 1))
        self.store.release(task)
        self.store.failed(task, "gone")
        self.assertIsNone(self.store.get(job))
        self.store.expire()
        self.assertFalse((self.root/job).exists())

    def test_expire(self):
        done = self.create("um")
        work(self.store, self.claim())
        work(self.store, self.claim())
        waiting = self.create("dois")
        (self.root/"job_"f"{'0'*32}").mkdir()
        (self.root/"not-a-job").mkdir()
        self.clock.now += 7*86400 - 1
        self.store.expire()
        self.assertEqual({p.name for p in self.root.iterdir() if p.is_dir()}, {done, waiting, "not-a-job"})
        self.clock.now += 2
        forever = Store(self.root, keep_days=0, clock=self.clock)
        forever.expire()
        self.assertIsNotNone(self.store.get(done))
        self.store.expire()
        self.assertEqual((self.store.get(done), self.store.get(waiting)["status"]), (None, "queued"))
        self.assertEqual({p.name for p in self.root.iterdir() if p.is_dir()}, {waiting, "not-a-job"})

    def test_expire_waits_for_a_job_being_created(self):
        seen, make, connect = [], Path.mkdir, sqlite3.connect
        def impatient(*args, **kwargs):
            return connect(*args, **{**kwargs, "timeout":0})
        def mkdir(path, *args, **kwargs):
            make(path, *args, **kwargs)
            seen.append(path)
            # expire() must want the write lock, held right now, before it looks at directories.
            with mock.patch("app.jobs.sqlite3.connect", impatient), self.assertRaises(sqlite3.OperationalError):
                self.store.expire()
        with mock.patch.object(Path, "mkdir", mkdir):
            job = self.create("um")
        self.assertEqual(seen, [self.root/job])
        self.assertTrue((self.root/job).is_dir())

    def test_eta(self):
        job = self.create(*["x"*100]*20)
        eta = lambda: self.store.get(job)["eta_seconds"]
        task = self.claim()
        self.assertIsNone(eta())
        self.clock.now += 10
        work(self.store, task)
        self.assertEqual(eta(), 190)
        self.clock.now += 100_000  # A long stop: forgotten once enough segments are newer.
        for _ in range(8):
            task = self.claim()
            self.clock.now += 5
            work(self.store, task)
        self.assertEqual(eta(), 11*5)
        # Two workers at once: twice the pace.
        for _ in range(4):
            pair = self.claim(), self.claim()
            self.clock.now += 5
            for task in pair:
                work(self.store, task)
        self.assertEqual(eta(), 8)  # 7.5 s.
        for _ in range(3):
            work(self.store, self.claim())
        self.assertEqual((self.store.get(job)["status"], eta()), ("finishing", None))

    def test_limit(self):
        self.create("um", limit=1)
        with self.assertRaises(Full):
            self.create("dois", limit=1)
        self.assertEqual((self.store.unfinished(), len(list(self.root.glob("job_*")))), (1, 1))
        work(self.store, self.claim())
        work(self.store, self.claim())
        self.create("dois", limit=1)
        with self.assertRaises(ValueError):
            self.create()

def drain(root, barrier, results):
    """One worker process: opens the store with the others, adds a job, then works until nothing is left."""
    barrier.wait()
    store = Store(root)
    store.create([f"segment {i}" for i in range(12)], **VOICE)
    barrier.wait()
    seen = []
    while task := store.claim("m"):
        seen.append((task.job, task.index))
        time.sleep(.002)
        work(store, task)
    results.put(seen)

def die(root):
    """A worker killed while holding a segment and in the middle of a write."""
    store = Store(root)
    store.claim("m")
    with store._db(write=True) as db:
        db.execute("DELETE FROM segments")
        db.execute("DELETE FROM jobs")
        os._exit(9)

class Processes(Case):
    spawn = multiprocessing.get_context("spawn")

    def test_concurrent_claims(self):
        barrier, results = self.spawn.Barrier(4), self.spawn.Queue()
        processes = [self.spawn.Process(target=drain, args=(self.root/"new", barrier, results)) for _ in range(4)]
        for process in processes:
            process.start()
            self.addCleanup(process.kill)
        seen = [task for _ in processes for task in results.get(timeout=30)]
        for process in processes:
            process.join(10)
            self.assertEqual(process.exitcode, 0)
        jobs = Store(self.root/"new").list()
        self.assertEqual([job["status"] for job in jobs], ["completed"]*4)
        self.assertEqual(len(seen), 4*13)
        self.assertEqual(set(seen), {(job["id"], i) for job in jobs for i in [None, *range(12)]})

    def test_killed_process(self):
        job = self.create("um", "dois")
        process = self.spawn.Process(target=die, args=(self.root,))
        process.start()
        self.addCleanup(process.kill)
        process.join(30)
        self.assertEqual(process.exitcode, 9)
        store = Store(self.root, clock=lambda: time.time() + 100)
        self.assertEqual(store.get(job)["status"], "running")
        self.assertEqual(store.claim("m").index, 0)

class Fake(Backend):
    def load(self):
        pass

    def segments(self, text, lang, size=1000):
        return [] if text == "..." else super().segments(text, lang, size)

class API(unittest.TestCase):
    def client(self, store=True, **kwargs):
        root = temporary(self)
        api = FastAPI()
        api.state.cfg = Config("kitten", KEY, "pt", ("pt",), 2, 128, 1024, 10, "int8",
                               **{"workers":1, "job_max_chars":3000, "job_queue":2, **kwargs})
        api.state.engine = Fake(api.state.cfg)
        api.state.jobs = Store(root) if store else None
        api.include_router(routes(error))
        @api.exception_handler(RequestValidationError)
        async def invalid(request, exc):
            return error(400, "Invalid request parameters", "invalid_request")
        self.store = api.state.jobs
        return TestClient(api)

    def post(self, client, **kwargs):
        return client.post("/v1/audio/jobs", json={"model":"tts-1", "input":"Paguei R$ 25,90.", "voice":"alloy", **kwargs})

    def assertError(self, response, status, code):
        self.assertEqual((response.status_code, response.json()["error"]["code"]), (status, code), response.text)

    def test_endpoints(self):
        c = self.client()
        r = self.post(c)
        self.assertEqual(r.status_code, 202, r.text)
        job = r.json()
        self.assertEqual((job["object"], job["status"], job["model"], job["voice"], job["language"],
                          job["response_format"], job["characters"]),
                         ("audio.job", "queued", "kitten-tts-2-nano", "Juliana", "pt", "mp3",
                          len("Paguei 25 reais e 90 centavos.")))
        url = f"/v1/audio/jobs/{job['id']}"
        self.assertEqual(c.get(url).json(), job)
        self.assertEqual(c.get("/v1/audio/jobs").json(), {"object":"list", "data":[job]})
        self.assertError(c.get(url + "/audio"), 409, "job_not_ready")
        model = "kitten-tts-2-nano"
        work(self.store, self.store.claim(model))
        work(self.store, self.store.claim(model))
        r = c.get(url + "/audio")
        self.assertEqual((r.status_code, r.content, r.headers["content-type"]), (200, b"0123456789", "audio/mpeg"))
        self.assertIn(f'attachment; filename="{job["id"]}.mp3"', r.headers["content-disposition"])
        r = c.get(url + "/audio", headers={"Range":"bytes=2-5"})
        self.assertEqual((r.status_code, r.content, r.headers["content-range"]), (206, b"2345", "bytes 2-5/10"))
        r = c.delete(url)
        self.assertEqual((r.status_code, r.content), (204, b""))
        for response in [c.get(url), c.get(url + "/audio"), c.delete(url)]:
            self.assertError(response, 404, "job_not_found")

    def test_invalid(self):
        c = self.client()
        for kwargs, status, code in [
            ({"model":"bad"}, 404, "model_not_found"), ({"input":" \n"}, 400, "invalid_input"),
            ({"input":""}, 400, "invalid_request"), ({"input":"x"*3001}, 400, "invalid_input"),
            ({"input":"..."}, 400, "invalid_input"), ({"voice":"nobody"}, 400, "invalid_voice"),
            ({"language":"fr"}, 400, "invalid_voice"), ({"speed":5}, 400, "invalid_request"),
            ({"speed":0.1}, 400, "invalid_request"), ({"response_format":"ogg"}, 400, "invalid_request"),
            ({"stream_format":"audio"}, 400, "invalid_request")]:
            with self.subTest(kwargs=str(kwargs)[:50]):
                self.assertError(self.post(c, **kwargs), status, code)
        # A lone surrogate is valid JSON that SQLite can't store: validation refuses it, without quoting the text.
        r = c.post("/v1/audio/jobs", content=b'{"model":"tts-1","input":"secret \\ud800","voice":"alloy"}',
                   headers={"Content-Type":"application/json"})
        self.assertError(r, 400, "invalid_request")
        self.assertNotIn("secret", r.text)
        self.assertEqual(c.get("/v1/audio/jobs").json()["data"], [])

    def test_queue_full(self):
        c = self.client()
        for fmt in ["pcm", "wav"]:
            self.assertEqual(self.post(c, response_format=fmt, speed=2).status_code, 202)
        r = self.post(c)
        self.assertError(r, 429, "job_queue_full")
        self.assertIn("retry-after", r.headers)
        with mock.patch.object(self.store, "unfinished", return_value=0):  # Another request got there first.
            self.assertError(self.post(c), 429, "job_queue_full")

    def test_disabled(self):
        for c in [self.client(store=False), self.client(workers=0)]:
            url = "/v1/audio/jobs/job_" + "0"*32
            for r in [self.post(c), c.get("/v1/audio/jobs"), c.get(url), c.get(url + "/audio"), c.delete(url)]:
                self.assertError(r, 503, "jobs_disabled")

    def test_no_space(self):
        c = self.client()
        with mock.patch("app.jobs.shutil.disk_usage", return_value=SimpleNamespace(free=500_000_000)):
            self.assertError(self.post(c), 507, "insufficient_storage")
        self.assertEqual(self.store.unfinished(), 0)
        # 1400 characters: about 100 s, 4.8 MB of raw audio and 1.6 MB of mp3.
        with mock.patch("app.jobs.shutil.disk_usage", return_value=SimpleNamespace(free=510_000_000)):
            self.assertEqual(self.post(c, input="x"*1400).status_code, 202)
            # What that one still needs counts too.
            self.assertError(self.post(c, input="x"*1400), 507, "insufficient_storage")

class Text(unittest.TestCase):
    def test_million_characters(self):
        engine = Backend(Config("kitten", KEY, "pt", ("pt",), 2, 128, 1024, 10, "int8"))
        unit = "O Dr. Silva paga R$ 25,90 às 15h30 na Av. Brasil e anda 5 km. São 200 pessoas em 2 salas! "
        text = (unit * (1_000_000//len(unit) + 1))[:1_000_000]
        start = time.perf_counter()
        pieces = engine.segments(text, "pt")
        self.assertLess(time.perf_counter() - start, 1.5)
        self.assertTrue(all(0 < len(piece) <= 1000 for piece in pieces))
        self.assertEqual("".join(pieces).replace(" ", ""), spell_out(text).replace(" ", ""))
        self.assertEqual(engine.segments("R$ 2", "en"), split_text("R$ 2", 1000))

    def test_written_is_idempotent(self):
        engine = Backend(Config("kitten", KEY, "pt", ("pt",), 2, 128, 1024, 10, "int8"))
        for text, _ in CASES:
            with self.subTest(text=text):
                once = engine._written(text, "pt")
                self.assertEqual(engine._written(once, "pt"), once)

if __name__=="__main__": unittest.main()
