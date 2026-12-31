"""Real concurrency through raw ASGI calls. Tests steer the model with events, never with sleeps."""
import asyncio
import json
import threading
import time
import unittest
import numpy as np
from app.main import create_app, Admission
from app.config import Config
from app.backends import Backend

KEY = "sk-" + "a"*40
LONG = " " + "."*300  # Appended to a text so that it counts as more than one upstream chunk.

class Model:
    """The text "name*3" makes three chunks, labelled name.0 to name.2 in the log."""
    def __init__(self):
        self.log, self.closed, self.fail, self.held = [], [], set(), {}
        self.lock, self.inside, self.overlaps = threading.Lock(), 0, 0

    def block(self, label):
        """The chunk is computed only once the returned event is set."""
        self.held[label] = threading.Event()
        return self.held[label]

    def stream(self, text):
        name, _, chunks = text.split()[0].partition("*")
        try:
            for i in range(int(chunks or 1)):
                label = f"{name}.{i}"
                with self.lock:
                    self.inside += 1
                    self.overlaps += self.inside > 1
                try:
                    self.log.append(label)
                    if label in self.held and not self.held[label].wait(5):
                        raise RuntimeError("never released")
                    time.sleep(.001)  # Simulated work, so that two threads in here would be seen.
                    if label in self.fail:
                        raise RuntimeError("model failure")
                finally:
                    with self.lock:
                        self.inside -= 1
                yield np.full(240,.1,np.float32)
        finally:
            self.closed.append(name)

class Call:
    """One request. The test decides when the upload arrives, how fast it is read and when the client leaves."""
    def __init__(self, app, text, fmt="wav", uploaded=True, reading=True):
        self.body = json.dumps({"model":"tts-1","input":text,"voice":"alloy","response_format":fmt}).encode()
        self.uploaded, self.reading, self.gone = asyncio.Event(), asyncio.Event(), asyncio.Event()
        if uploaded: self.uploaded.set()
        if reading: self.reading.set()
        self.status, self.headers, self.data, self.chunks = None, {}, b"", 0
        scope = {"type":"http","asgi":{"version":"3.0","spec_version":"2.3"},"http_version":"1.1","method":"POST",
                 "scheme":"http","path":"/v1/audio/speech","raw_path":b"/v1/audio/speech","query_string":b"",
                 "root_path":"","client":("test",1),"server":("test",80),
                 "headers":[(b"authorization",b"Bearer "+KEY.encode()),(b"content-type",b"application/json")]}
        self.task = asyncio.create_task(app(scope,self.receive,self.send))

    async def receive(self):
        if self.body is not None:
            await self.uploaded.wait()
            body, self.body = self.body, None
            return {"type":"http.request","body":body,"more_body":False}
        await self.gone.wait()
        return {"type":"http.disconnect"}

    async def send(self, message):
        if message["type"] == "http.response.start":
            self.status, self.headers = message["status"], dict(message["headers"])
        elif message.get("body"):
            self.data += message["body"]
            self.chunks += 1
            await self.reading.wait()

    async def done(self):
        await asyncio.wait_for(asyncio.shield(self.task),5)
        return self.status

class Case(unittest.IsolatedAsyncioTestCase):
    async def start(self, backend="kitten", max_body=32768, **kwargs):
        model = self.model = Model()
        class Fake(Backend):
            loaded = True
            def load(self): pass
            def unload(self):
                model.log.append("unload")
                self.loaded = False
            def stream(self, text, lang, voice):
                self.loaded = True
                return model.stream(text)
        cfg = Config(backend,KEY,"pt",("pt",),2,4096,max_body,600,"int8",**kwargs)
        self.app = create_app(Fake,lambda:cfg)
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.addCleanup(lambda:self.assertEqual(model.overlaps,0,"two threads in the model"))

    def call(self, text, fmt="wav", **kwargs):
        return Call(self.app,text,fmt,**kwargs)

    async def until(self, condition):
        async with asyncio.timeout(5):
            while not condition():
                await asyncio.sleep(.001)

    async def waiting(self, n):
        """Until n requests are queued for the model."""
        await self.until(lambda:self.app.state.turn.statistics().tasks_waiting == n)

    async def settle(self):
        for _ in range(50):
            await asyncio.sleep(0)

    def assert_idle(self):
        node = self.app.middleware_stack
        while not isinstance(node,Admission):
            node = node.app
        self.assertEqual((node.count,node.size,self.app.state.turn.value),(0,0,1))

class Idle(Case):
    async def test_unloads_once_idle_and_never_during_a_request(self):
        await self.start(idle_unload=.05)
        await self.until(lambda:self.model.log == ["unload"])
        gate = self.model.block("a.0")
        call = self.call("a")
        await self.until(lambda:self.model.log[-1] == "a.0")
        await asyncio.sleep(.2)  # Well over the limit, but busy.
        self.assertEqual(self.model.log,["unload","a.0"])
        gate.set()
        self.assertEqual(await call.done(),200)
        await self.until(lambda:self.model.log == ["unload","a.0","unload"])
        await asyncio.sleep(.2)
        self.assertEqual(self.model.log.count("unload"),2)  # Nothing left to unload.
        self.assert_idle()

    async def test_off_by_default(self):
        await self.start()
        self.assertEqual(await self.call("a").done(),200)
        self.app.state.used -= 1e6
        await asyncio.sleep(.1)
        self.assertEqual(self.model.log,["a.0"])

class Order(Case):
    async def test_forty_parallel_requests_in_arrival_order(self):
        await self.start()
        gate = self.model.block("r0.0")
        calls = []
        for i in range(40):
            calls.append(self.call(f"r{i}"))
            if i: await self.waiting(i)
        gate.set()
        self.assertEqual([await c.done() for c in calls],[200]*40)
        self.assertEqual(self.model.log,[f"r{i}.0" for i in range(40)])
        self.assert_idle()

    async def two_long(self, backend, fmt):
        await self.start(backend)
        gate = self.model.block("a.0")
        a = self.call("a*3"+LONG,fmt)
        await self.until(lambda:self.model.log)
        b = self.call("b*3"+LONG,fmt)
        await self.waiting(1)
        gate.set()
        self.assertEqual((await a.done(),await b.done()),(200,200))
        self.assert_idle()
        return " ".join(self.model.log)

    async def test_kitten_takes_turns(self):
        for fmt in ["wav","pcm"]:
            with self.subTest(format=fmt):
                self.assertEqual(await self.two_long("kitten",fmt),"a.0 b.0 a.1 b.1 a.2 b.2")

    async def test_neutts_never_interleaves(self):
        for fmt in ["wav","pcm"]:
            with self.subTest(format=fmt):
                self.assertEqual(await self.two_long("neutts",fmt),"a.0 a.1 a.2 b.0 b.1 b.2")

    async def test_short_request_overtakes_a_long_one(self):
        await self.start()
        first, second = self.model.block("a.0"), self.model.block("a.1")
        a = self.call("a*5"+LONG)
        await self.until(lambda:self.model.log)
        s = self.call("s")
        await self.waiting(1)
        first.set()
        self.assertEqual(await s.done(),200)
        self.assertFalse(a.task.done())
        second.set()
        self.assertEqual(await a.done(),200)
        self.assertEqual(self.model.log[:3],["a.0","s.0","a.1"])

    async def test_short_requests_finish_without_waiting_for_the_queue(self):
        for fmt in ["wav","pcm"]:
            with self.subTest(format=fmt):
                await self.start()
                first, third = self.model.block("r0.0"), self.model.block("r2.0")
                calls = [self.call("r0",fmt)]
                await self.until(lambda:self.model.log)
                for i in range(1,6):
                    calls.append(self.call(f"r{i}",fmt))
                    await self.waiting(i)
                first.set()
                await self.until(lambda:"r2.0" in self.model.log)
                self.assertEqual([await c.done() for c in calls[:2]],[200,200])  # r2 still has the model.
                third.set()
                self.assertEqual([await c.done() for c in calls],[200]*6)
                self.assert_idle()

    async def test_slow_reader(self):
        # Kitten gives the model away between chunks; NeuTTS keeps it until its stream is sent.
        for backend in ["kitten","neutts"]:
            with self.subTest(backend=backend):
                await self.start(backend)
                a = self.call("a*2","pcm",reading=False)
                await self.until(lambda:a.chunks)
                b = self.call("b")
                if backend == "kitten":
                    self.assertEqual(await b.done(),200)
                    self.assertFalse(a.task.done())
                else:
                    await self.waiting(1)
                    self.assertNotIn("b.0",self.model.log)
                a.reading.set()
                self.assertEqual((await a.done(),await b.done()),(200,200))
                self.assert_idle()

class Limits(Case):
    async def test_no_queue(self):
        await self.start(queue=0)
        gate = self.model.block("a.0")
        a = self.call("a")
        await self.until(lambda:self.model.log)
        b = self.call("b")
        self.assertEqual(await b.done(),429)
        gate.set()
        self.assertEqual(await a.done(),200)
        self.assert_idle()

    async def test_full_queue_recovers(self):
        await self.start(queue=2)
        gate = self.model.block("a.0")
        calls = [self.call(name) for name in "abc"]
        await self.waiting(2)
        d = self.call("d")
        self.assertEqual(await d.done(),429)
        self.assertEqual(d.headers[b"retry-after"],b"1")
        self.assertIn(b"server_busy",d.data)
        gate.set()
        self.assertEqual([await c.done() for c in calls],[200]*3)
        self.assertEqual(await self.call("e").done(),200)
        self.assert_idle()

    async def test_body_bytes_are_bounded(self):
        await self.start(max_body=1024)
        big = "x"*800  # About 890 bytes of body: two fit in 2*max_body, three don't.
        gate = self.model.block(big+".0")
        a = self.call(big)
        await self.until(lambda:self.model.log)
        b = self.call(big)
        await self.waiting(1)
        self.assertEqual(await self.call(big).done(),429)
        small = self.call("s")
        await self.waiting(2)
        gate.set()
        self.assertEqual([await c.done() for c in [a,b,small]],[200]*3)
        self.assertEqual(await self.call(big).done(),200)
        self.assert_idle()

    async def test_slow_upload_blocks_nobody(self):
        await self.start()
        a = self.call("a",uploaded=False)
        self.assertEqual(await self.call("b").done(),200)
        a.uploaded.set()
        self.assertEqual(await a.done(),200)
        self.assert_idle()

class Abandoned(Case):
    async def test_waiting_request_never_reaches_the_model(self):
        for backend in ["kitten","neutts"]:
            for fmt in ["wav","pcm"]:
                with self.subTest(backend=backend,format=fmt):
                    await self.start(backend)
                    gate = self.model.block("a.0")
                    a = self.call("a")
                    await self.until(lambda:self.model.log)
                    b, c = self.call("b",fmt), self.call("c",fmt)
                    await self.waiting(2)
                    b.gone.set()
                    gate.set()
                    self.assertEqual((await a.done(),await c.done()),(200,200))
                    await b.done()
                    self.assertEqual(self.model.log,["a.0","c.0"])
                    self.assert_idle()

    async def test_between_buffered_chunks(self):
        for backend in ["kitten","neutts"]:
            with self.subTest(backend=backend):
                await self.start(backend)
                gate = self.model.block("a.0")
                a = self.call("a*5")
                await self.until(lambda:self.model.log)
                a.gone.set()
                gate.set()
                await a.done()
                self.assertEqual((self.model.log,self.model.closed),(["a.0"],["a"]))
                self.assert_idle()

    async def test_in_the_middle_of_a_stream(self):
        for backend in ["kitten","neutts"]:
            with self.subTest(backend=backend):
                await self.start(backend)
                gate = self.model.block("a.2")
                a = self.call("a*5","pcm")
                await self.until(lambda:"a.2" in self.model.log)
                b = self.call("b")
                await self.waiting(1)
                a.gone.set()
                await self.settle()
                self.assertEqual(self.model.log[-1],"a.2")  # b waits for the thread still in the model.
                gate.set()
                await a.done()
                self.assertEqual(await b.done(),200)
                self.assertEqual(self.model.log,["a.0","a.1","a.2","b.0"])
                self.assertIn("a",self.model.closed)
                self.assert_idle()

    async def test_stream_waiting_for_its_turn(self):
        await self.start()
        first, other = self.model.block("a.0"), self.model.block("b.0")
        a = self.call("a*3"+LONG,"pcm")
        await self.until(lambda:self.model.log)
        b = self.call("b*3"+LONG)
        await self.waiting(1)
        first.set()
        await self.until(lambda:"b.0" in self.model.log)
        await self.waiting(1)
        a.gone.set()
        await a.done()  # Leaves the queue at once, while b still has the model.
        other.set()
        self.assertEqual(await b.done(),200)
        self.assertNotIn("a.1",self.model.log)
        self.assert_idle()

    async def test_cancelled_while_waiting(self):
        await self.start()
        gate = self.model.block("a.0")
        a = self.call("a")
        await self.until(lambda:self.model.log)
        b, c = self.call("b"), self.call("c")
        await self.waiting(2)
        b.task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await b.task
        gate.set()
        self.assertEqual((await a.done(),await c.done()),(200,200))
        self.assertEqual(self.model.log,["a.0","c.0"])
        self.assert_idle()

class Failures(Case):
    async def test_model_error_frees_the_slot(self):
        for backend in ["kitten","neutts"]:
            for fmt in ["wav","pcm"]:
                with self.subTest(backend=backend,format=fmt):
                    await self.start(backend,queue=0)
                    self.model.fail.add("a.0")
                    self.assertEqual(await self.call("a",fmt).done(),500)
                    self.assertEqual(await self.call("b",fmt).done(),200)
                    self.assert_idle()

    async def test_error_after_the_headers(self):
        for backend in ["kitten","neutts"]:
            with self.subTest(backend=backend):
                await self.start(backend,queue=0)
                self.model.fail.add("a.1")
                with self.assertRaises(RuntimeError):
                    await self.call("a*3","pcm").done()
                self.assertEqual(await self.call("b").done(),200)
                self.assert_idle()

    async def test_mixed_load_has_one_thread_in_the_model(self):
        await self.start()
        calls = [self.call(f"r{i}*{1+i%4}"+("",LONG)[i%3==0],("wav","pcm")[i%2]) for i in range(30)]
        for c in calls[::5]:
            c.gone.set()
        for c in calls:
            await c.done()
        self.assertEqual({c.status for i,c in enumerate(calls) if i%5},{200})
        self.assert_idle()

if __name__=="__main__": unittest.main()
