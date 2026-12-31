import contextlib
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent/"scripts"/"job.py"
spec = importlib.util.spec_from_file_location("job_script",SCRIPT)
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)

KEY = "sk-" + "a"*40
ID = "job_" + "0"*32
AUDIO = bytes(range(256))*1200  # Several download blocks.

def status(state="running", progress=0.5, **extra):
    return {"id":ID,"object":"audio.job","status":state,"progress":progress,"characters":100,"created_at":1700000000,
            "started_at":None,"finished_at":None,"audio_seconds":65.0,"eta_seconds":30,"model":"kitten","voice":"onyx",
            "language":"pt","response_format":"mp3","skipped":[],"skipped_count":0,"error":None,**extra}

DONE = status("completed",1,eta_seconds=None)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass

    def send(self, code, body=b"", headers=()):
        self.send_response(code)
        for name, value in headers:
            self.send_header(name,value)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply(self, code, value):
        self.send(code,json.dumps(value).encode())

    def fail(self, code, message, slug):
        self.reply(code,{"error":{"message":message,"code":slug}})

    def allowed(self):
        self.server.seen.append((self.command,self.path,dict(self.headers)))
        if self.headers["Authorization"] == "Bearer "+KEY:
            return True
        self.fail(401,"Missing or invalid API key","invalid_api_key")

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if not self.allowed():
            return
        self.server.posted.append(json.loads(body))
        if self.server.post_error:
            return self.fail(*self.server.post_error)
        self.reply(202,status("queued",0))

    def do_GET(self):
        if not self.allowed():
            return
        fake = self.server
        if self.path == "/v1/audio/jobs":
            return self.reply(200,{"object":"list","data":fake.listed})
        if self.path.endswith("/audio"):
            return self.audio()
        step = fake.steps.pop(0) if len(fake.steps) > 1 else fake.steps[0]
        if step == "drop":
            self.close_connection = True
        elif step == "missing":
            self.fail(404,"No such job","job_not_found")
        elif isinstance(step,int):
            self.fail(step,"Restarting","server_error")
        else:
            self.reply(200,step)

    def audio(self):
        fake = self.server
        fault = fake.faults.pop(0) if fake.faults else None
        if fault == 503:
            return self.fail(503,"Restarting","server_error")
        start = 0
        wanted = self.headers["Range"]
        if wanted and fault != "ignore-range":
            start = int(wanted[len("bytes="):-1])
        rest = AUDIO[start:]
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range",f"bytes {start}-{len(AUDIO)-1}/{len(AUDIO)}")
        self.send_header("Content-Length",str(len(rest)))
        self.end_headers()
        self.wfile.write(rest[:len(rest)//2] if fault == "cut" else rest)

    def do_DELETE(self):
        if not self.allowed():
            return
        if self.path.endswith(ID):
            return self.send(204)
        self.fail(404,"No such job","job_not_found")

class Fake(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1",0),Handler,bind_and_activate=False)
        self.server_bind()  # The port is ours, but refuses connections until start().
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.thread = None
        self.seen, self.posted, self.faults, self.listed = [], [], [], []
        self.steps, self.post_error = [status(),DONE], None

    def start(self):
        self.server_activate()
        self.thread = threading.Thread(target=self.serve_forever,args=(0.01,),daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread:
            self.shutdown()
            self.thread.join()
        self.server_close()

    def ranges(self):
        return [headers.get("Range") for _, path, headers in self.seen if path.endswith("/audio")]

class Terminal(io.StringIO):
    def isatty(self): return True

class JobScript(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.addCleanup(self.fake.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.text = self.dir/"book.txt"
        self.text.write_text("Olá, ação!",encoding="utf-8")
        self.out = self.dir/"book.mp3"
        for patch in (mock.patch.object(job,"POLL",0.01), mock.patch.object(job,"ENV",self.dir/".env"),
                      mock.patch.dict(os.environ,{"TTS_API_KEY":KEY,"no_proxy":"127.0.0.1"})):
            patch.start()
            self.addCleanup(patch.stop)

    def run_job(self, *args, stdout=None):
        out, err = stdout or io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = job.main([*map(str,args),"--url",self.fake.url])
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_full_flow(self):
        self.fake.start()
        self.fake.steps = [status("queued",0),status(progress=0.11),status(progress=0.15),status(progress=0.19),
                           status("finishing",0.99),DONE]
        code, out, err = self.run_job(self.text)
        self.assertEqual((code,err),(0,""))
        self.assertEqual(self.out.read_bytes(),AUDIO)
        self.assertFalse((self.dir/"book.mp3.part").exists())
        self.assertEqual(self.fake.posted,[{"model":"tts-1","input":"Olá, ação!","voice":"onyx","response_format":"mp3"}])
        self.assertIn(f"Job {ID}",out)
        self.assertIn(f"--id {ID}",out)
        lines = [line for line in out.splitlines() if "%" in line]
        self.assertEqual([line.split("%")[0].strip() for line in lines],["0","11","99","100"])
        self.assertIn("1:05 of audio | about 0:30 left",lines[1])

    def test_terminal_line_options_and_skipped(self):
        self.fake.start()
        extra = dict(response_format="opus",skipped=["xyz\x1b[2J"],skipped_count=3)
        self.fake.steps = [status(**extra),status("completed",1,**extra)]
        output = self.dir/"other.ogg"
        code, out, _ = self.run_job(self.text,output,"--voice","Thiago","--language","pt","--speed","1.5",stdout=Terminal())
        self.assertEqual(code,0)
        self.assertEqual(self.fake.posted[0],{"model":"tts-1","input":"Olá, ação!","voice":"Thiago",
                                              "response_format":"opus","language":"pt","speed":1.5})
        self.assertIn("\r 50% | 1:05 of audio",out)
        self.assertIn("\r100% | 1:05 of audio",out)
        self.assertIn("3 sentence(s)",out)
        self.assertIn("  - xyz [2J\n",out)
        self.assertIn("and 2 more",out)

    def test_resume_by_id(self):
        self.fake.start()
        code, out, err = self.run_job("--id",ID,self.out)
        self.assertEqual((code,err),(0,""))
        self.assertEqual(self.out.read_bytes(),AUDIO)
        self.assertEqual(self.fake.posted,[])

    def test_resume_refuses_another_format(self):
        self.fake.start()
        code, _, err = self.run_job("--id",ID,self.dir/"book.wav")
        self.assertEqual(code,1)
        self.assertIn("This job makes mp3",err)

    def test_server_restarting(self):
        self.fake.start()
        self.fake.steps = [status(),"drop",503,502,"drop",DONE]
        code, out, err = self.run_job(self.text)
        self.assertEqual((code,err),(0,""))
        self.assertEqual(out.count("Waiting for the server"),1)
        self.assertEqual(self.out.read_bytes(),AUDIO)

    def test_server_refusing_connections(self):
        timer = threading.Timer(0.2,self.fake.start)
        timer.start()
        self.addCleanup(timer.join)  # Runs before stop().
        code, out, err = self.run_job("--id",ID,self.out)
        self.assertEqual((code,err),(0,""))
        self.assertIn("Waiting for the server",out)
        self.assertEqual(self.out.read_bytes(),AUDIO)

    def test_download_resumed(self):
        self.fake.start()
        self.fake.faults = ["cut",503,"cut"]
        code, _, err = self.run_job(self.text)
        self.assertEqual((code,err),(0,""))
        self.assertEqual(self.out.read_bytes(),AUDIO)
        half, more = len(AUDIO)//2, len(AUDIO)*3//4
        self.assertEqual(self.fake.ranges(),[None,f"bytes={half}-",f"bytes={half}-",f"bytes={more}-"])

    def test_download_restarts_when_range_is_ignored(self):
        self.fake.start()
        self.fake.faults = ["cut","ignore-range"]
        self.assertEqual(self.run_job(self.text)[0],0)
        self.assertEqual(self.out.read_bytes(),AUDIO)

    def test_failed_job(self):
        self.fake.start()
        self.fake.steps = [status("failed",0.3,error="Too many sentences failed",skipped=["abc"],skipped_count=1)]
        code, out, err = self.run_job(self.text)
        self.assertEqual(code,1)
        self.assertIn("The job failed: Too many sentences failed",err)
        self.assertIn("  - abc",out)
        self.assertFalse(self.out.exists())

    def test_job_gone(self):
        self.fake.start()
        self.fake.steps = [status(),"missing"]
        code, _, err = self.run_job(self.text)
        self.assertEqual(code,1)
        self.assertIn("No such job (HTTP 404)",err)

    def test_api_errors(self):
        self.fake.start()
        for error in ((400,"Unknown voice","invalid_voice"),(503,"Jobs are disabled","jobs_disabled"),
                      (507,"Not enough disk space","insufficient_storage")):
            self.fake.post_error = error
            code, _, err = self.run_job(self.text)
            self.assertEqual((code,err),(1,f"Error: {error[1]} (HTTP {error[0]})\n"))
        with mock.patch.dict(os.environ,{"TTS_API_KEY":"wrong"}):
            code, _, err = self.run_job("--list")
        self.assertEqual(code,1)
        self.assertIn("invalid API key",err)

    def test_send_without_server(self):
        code, _, err = self.run_job(self.text)
        self.assertEqual(code,1)
        self.assertIn("Cannot reach the server",err)
        self.assertIn("--list",err)

    def test_list_and_cancel(self):
        self.fake.start()
        self.assertEqual(self.run_job("--list")[1],"No jobs.\n")
        self.fake.listed = [status()]
        code, out, _ = self.run_job("--list")
        self.assertEqual(code,0)
        self.assertIn(f"{ID}  running    50%",out)
        self.assertEqual(self.run_job("--cancel",ID)[:2],(0,f"Job {ID} cancelled and deleted.\n"))
        code, _, err = self.run_job("--cancel","job_nope")
        self.assertEqual(code,1)
        self.assertIn("No such job",err)

    def test_encodings_and_stdin(self):
        self.fake.start()
        text = "Ação “citada” – fim"
        for data in (text.encode("utf-8"),text.encode("utf-8-sig"),text.encode("cp1252")):
            self.text.write_bytes(data)
            self.assertEqual(self.run_job(self.text,self.out,"--force")[0],0)
            with mock.patch.object(sys,"stdin",io.TextIOWrapper(io.BytesIO(data))):
                self.assertEqual(self.run_job("-",self.out,"--force")[0],0)
        self.assertEqual([body["input"] for body in self.fake.posted],[text]*6)

    def test_key_from_env_file(self):
        self.fake.start()
        (self.dir/".env").write_text(f"# TTS_API_KEY=no\nTTS_PORT=1\nTTS_API_KEY={KEY}\n")
        with mock.patch.dict(os.environ,{"TTS_API_KEY":""}):
            self.assertEqual(self.run_job("--list")[0],0)

    def test_overwrite_refused_before_sending(self):
        self.fake.start()
        self.out.write_bytes(b"keep me")
        for args in ((self.text,),("--id",ID,self.out)):
            code, _, err = self.run_job(*args)
            self.assertEqual(code,1)
            self.assertIn("already exists",err)
        self.assertEqual(self.out.read_bytes(),b"keep me")
        self.assertEqual(self.fake.seen,[])
        self.assertEqual(self.run_job(self.text,"--force")[0],0)
        self.assertEqual(self.out.read_bytes(),AUDIO)

    def test_bad_arguments_send_nothing(self):
        self.fake.start()
        empty = self.dir/"empty.txt"
        empty.write_bytes(b"\xef\xbb\xbf \n")
        for code, args in ((1,(self.text,self.dir/"book.m4a")),(1,(self.text,self.dir/"no"/"book.mp3")),
                           (1,(empty,)),(2,()),(2,("-",)),(2,("--id",ID))):
            self.assertEqual(self.run_job(*args)[0],code,args)
        self.assertEqual(self.fake.seen,[])

    @unittest.skipIf(os.name == "nt","needs POSIX signals")
    def test_ctrl_c_leaves_the_job_running(self):
        self.fake.start()
        self.fake.steps = [status()]
        # A test runner started in the background ignores SIGINT, and children inherit that.
        wrapper = ("import importlib.util, signal, sys\n"
                   "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
                   "sys.argv = sys.argv[1:]\n"
                   "spec = importlib.util.spec_from_file_location('job_script', sys.argv[0])\n"
                   "job = importlib.util.module_from_spec(spec)\n"
                   "spec.loader.exec_module(job)\n"
                   "job.POLL = 0.01\n"
                   "sys.exit(job.main())\n")
        child = subprocess.Popen([sys.executable,"-c",wrapper,str(SCRIPT),str(self.text),str(self.out),"--url",self.fake.url],
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                                 env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
        self.addCleanup(child.kill)
        watchdog = threading.Timer(10,child.kill)
        watchdog.start()
        self.addCleanup(watchdog.cancel)
        for line in child.stdout:
            if "%" in line:
                break
        child.send_signal(signal.SIGINT)
        out, err = child.communicate(timeout=10)
        self.assertEqual((child.returncode,err),(130,""))
        self.assertIn(f"Resume with:\n  python3 {SCRIPT} --id {ID} {self.out} --url {self.fake.url}",out)
        self.assertNotIn("DELETE",[method for method, _, _ in self.fake.seen])

if __name__ == "__main__":
    unittest.main()
