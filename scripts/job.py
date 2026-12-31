#!/usr/bin/env python3
"""Turn a long text into one audio file with the jobs API; no third-party Python dependencies.

  job.py book.txt book.mp3     send, follow and download ("-" reads the text from stdin)
  job.py --id ID book.mp3      follow a job sent before
  job.py --list | --cancel ID
"""
import argparse
import http.client
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENV = Path(__file__).resolve().parent.parent/".env"
URL = "http://127.0.0.1:8008"
JOBS = "/v1/audio/jobs"
POLL = 2.0  # Seconds between two looks at the job.
BLOCK = 1 << 16
FORMATS = {".mp3":"mp3",".wav":"wav",".flac":"flac",".opus":"opus",".ogg":"opus",".aac":"aac"}
NETWORK = (OSError, http.client.HTTPException)

class Failure(Exception):
    """Ends the script with this message, unless it is worth retrying while following a job."""
    def __init__(self, message, status=None, retry=False):
        super().__init__(message)
        self.status, self.retry = status, retry

def api_failure(e):
    try:
        detail = json.loads(e.read())["error"]
        message, code = str(detail["message"]), detail.get("code")
    except (*NETWORK, ValueError, KeyError, TypeError):
        message, code = str(e.reason), None
    after = e.headers.get("Retry-After")
    hint = f" Retry in {after} s." if e.code == 429 and after else ""
    # 5xx: the server or its proxy is restarting. Jobs turned off will not come back by waiting.
    return Failure(f"{message} (HTTP {e.code}){hint}",e.code,retry=e.code >= 500 and code != "jobs_disabled")

class Client:
    def __init__(self, url, key):
        self.url, self.key = url.rstrip("/"), key

    def open(self, path, method=None, body=None, headers=None, timeout=30):
        headers = {"Authorization":"Bearer "+self.key, **(headers or {})}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body,ensure_ascii=False).encode()
        request = urllib.request.Request(self.url+path,data=data,headers=headers,method=method)
        try:
            return urllib.request.urlopen(request,timeout=timeout)
        except urllib.error.HTTPError as e:
            raise api_failure(e) from None
        except NETWORK as e:
            raise Failure(f"Cannot reach the server: {getattr(e,'reason',e)}",retry=True) from None

    def json(self, path, **kwargs):
        with self.open(path,**kwargs) as response:
            try:
                return json.loads(response.read())
            except (*NETWORK, ValueError):
                raise Failure("Cannot read the server's answer",retry=True) from None

def job_path(job_id):
    return JOBS+"/"+urllib.parse.quote(job_id,safe="")

def clock(seconds):
    minutes, seconds = divmod(int(seconds),60)
    hours, minutes = divmod(minutes,60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"

def percent(status):
    return int(status["progress"]*100+1e-6)

def describe(status):
    parts = [f"{percent(status):3}%"]
    if status["status"] == "queued":
        parts.append("queued")
    else:
        parts.append(f"{clock(status['audio_seconds'])} of audio")
    if status["status"] == "finishing":
        parts.append("joining the file")
    elif status["status"] == "running" and status["eta_seconds"] is not None:
        parts.append(f"about {clock(status['eta_seconds'])} left")
    return " | ".join(parts)

class Screen:
    """One line that updates itself on a terminal; elsewhere, a line every 10%."""
    def __init__(self):
        self.tty = sys.stdout.isatty()
        self.width, self.step = 0, -1

    def update(self, text):
        print("\r"+text.ljust(self.width),end="",flush=True)
        self.width = len(text)

    def end(self):
        if self.width:
            print(flush=True)
            self.width = 0

    def say(self, text):
        self.end()
        print(text,flush=True)

    def note(self, text):
        (self.update if self.tty else self.say)(text)

    def progress(self, status):
        if self.tty:
            self.update(describe(status))
        elif percent(status)//10 > self.step:
            self.step = percent(status)//10
            self.say(describe(status))

def follow(client, job_id, fmt, screen):
    """Looks at the job until it ends, however long the server is away."""
    down = False
    while True:
        try:
            status = client.json(job_path(job_id))
        except Failure as e:
            if not e.retry:
                raise
            if not down:
                screen.note(f"Waiting for the server ({e})...")
            down = True
        else:
            down = False
            if status["response_format"] != fmt:
                raise Failure(f"This job makes {status['response_format']}: give the output that extension")
            screen.progress(status)
            if status["status"] in ("completed","failed"):
                return status
        time.sleep(POLL)

def download(client, job_id, part):
    """Writes the audio to part, asking only for what is missing after a dropped connection."""
    with open(part,"wb") as out:  # A file left by an earlier run may belong to another job.
        while True:
            have = out.tell()
            try:
                ranged = {"Range":f"bytes={have}-"} if have else {}
                with client.open(job_path(job_id)+"/audio",headers=ranged,timeout=60) as response:
                    if response.status == 206:
                        span = response.headers.get("Content-Range","")
                        if not span.startswith(f"bytes {have}-"):
                            raise Failure("The server resumed the download at the wrong place")
                        total = span.rpartition("/")[2]
                    else:  # The whole file, even if only the rest was asked for.
                        out.seek(0)
                        out.truncate()
                        total = response.headers.get("Content-Length")
                    total = int(total) if total and total.isdigit() else None
                    while True:
                        try:
                            block = response.read(BLOCK)
                        except NETWORK:
                            break
                        if not block:
                            # read() ends quietly on a cut connection: only the size tells.
                            if total is None or out.tell() >= total:
                                return
                            break
                        out.write(block)
            except Failure as e:
                if e.status == 416:
                    out.seek(0)
                    out.truncate()
                elif not e.retry:
                    raise
            time.sleep(POLL)

def report_skipped(status, screen):
    count = status.get("skipped_count",0)
    if not count:
        return
    screen.say(f"{count} sentence(s) could not be spoken and are missing from the audio:")
    for excerpt in status["skipped"]:
        screen.say("  - "+"".join(c if c.isprintable() else " " for c in excerpt))
    if count > len(status["skipped"]):
        screen.say(f"  ... and {count-len(status['skipped'])} more")

def api_key():
    key = os.environ.get("TTS_API_KEY")
    if not key and ENV.is_file():
        for line in ENV.read_text(encoding="utf-8-sig",errors="replace").splitlines():
            if line.startswith("TTS_API_KEY="):
                key = line.split("=",1)[1].strip().strip("\"'")
    if not key:
        raise Failure(f"No API key: set TTS_API_KEY or put it in {ENV}")
    return key

def read_text(source):
    data = sys.stdin.buffer.read() if source == "-" else Path(source).read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    for encoding in ("utf-8","cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            pass
    else:
        raise Failure("The text is neither UTF-8 nor Windows-1252")
    if not text.strip():
        raise Failure("The text is empty")
    return text

def parser():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files",nargs="*",metavar="file",help="text and output; only the output with --id")
    p.add_argument("--voice",default="onyx")
    p.add_argument("--language")
    p.add_argument("--speed",type=float)
    p.add_argument("--url",default=URL)
    p.add_argument("--force",action="store_true",help="overwrite an existing output")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--id",help="follow an existing job")
    action.add_argument("--list",action="store_true",help="list the jobs")
    action.add_argument("--cancel",metavar="ID",help="cancel a job and delete its files")
    return p

def run(p, args):
    try:
        url = urllib.parse.urlsplit(args.url)
        url.port  # Raises on a bad port.
        valid = url.scheme in ("http","https") and bool(url.hostname)
    except ValueError:
        valid = False
    if not valid:
        p.error("--url must look like http://host:port")

    if args.list or args.cancel is not None:
        if args.files:
            p.error("--list and --cancel take no files")
        client = Client(args.url,api_key())
        if args.cancel is not None:
            client.open(job_path(args.cancel),method="DELETE").close()
            print(f"Job {args.cancel} cancelled and deleted.")
            return 0
        jobs = client.json(JOBS)["data"]
        for job in jobs:
            created = time.strftime("%Y-%m-%d %H:%M",time.localtime(job["created_at"]))
            print(f"{job['id']}  {job['status']:9} {percent(job):3}%  {created}  "
                  f"{job['voice']}  {job['response_format']}  {job['characters']} characters")
        if not jobs:
            print("No jobs.")
        return 0

    if args.id is not None:
        if len(args.files) != 1:
            p.error("--id takes one file: the output")
        output = Path(args.files[0])
    else:
        if len(args.files) not in (1,2):
            p.error("give the text file and, optionally, the output")
        if len(args.files) == 1 and args.files[0] == "-":
            p.error("reading from stdin needs an output name")
        output = Path(args.files[1]) if len(args.files) == 2 else Path(args.files[0]).with_suffix(".mp3")
    # All of this before sending: finding out hours later would be too late.
    fmt = FORMATS.get(output.suffix.lower())
    if not fmt:
        raise Failure(f"The output must end in {', '.join(FORMATS)}: {output}")
    if output.is_dir() or not output.parent.is_dir():
        raise Failure(f"Cannot write a file at {output}")
    if output.exists() and not args.force:
        raise Failure(f"{output} already exists; use --force to overwrite it")
    client = Client(args.url,api_key())

    job_id = args.id
    if job_id is None:
        body = dict(model="tts-1",input=read_text(args.files[0]),voice=args.voice,response_format=fmt)
        if args.language:
            body["language"] = args.language
        if args.speed is not None:
            body["speed"] = args.speed
        try:
            job_id = client.json(JOBS,body=body,timeout=300)["id"]
        except Failure as e:
            if e.status is None:  # Sending again could make the same job twice.
                raise Failure(f"{e}. Check with --list whether the job was created before sending again.") from None
            raise
    command = ["python3",sys.argv[0],"--id",job_id,str(output)]
    command += ["--url",args.url] if args.url != URL else []
    command += ["--force"] if args.force else []
    resume = shlex.join(command)

    screen = Screen()
    try:
        screen.say(f"Job {job_id}")
        screen.say(f"To follow it again later: {resume}")
        status = follow(client,job_id,fmt,screen)
        report_skipped(status,screen)
        if status["status"] == "failed":
            raise Failure(f"The job failed: {status['error'] or 'no reason given'}")
        screen.say("Downloading...")
        part = output.with_name(output.name+".part")
        download(client,job_id,part)
        if output.exists() and not args.force:
            raise Failure(f"{output} appeared meanwhile; the audio is in {part}")
        os.replace(part,output)
        screen.say(f"Saved {output} ({clock(status['audio_seconds'])} of audio)")
        return 0
    except KeyboardInterrupt:
        screen.say(f"\nInterrupted; the job stays on the server. Resume with:\n  {resume}")
        return 130
    finally:
        screen.end()

def main(argv=None):
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,"reconfigure"):
            stream.reconfigure(errors="replace")  # A console that lacks a character of the text.
    p = parser()
    args = p.parse_args(argv)
    try:
        return run(p,args)
    except (Failure, OSError) as e:
        print(f"Error: {e}",file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. If the text was being sent, check with --list.",file=sys.stderr)
        return 130

if __name__ == "__main__":
    sys.exit(main())
