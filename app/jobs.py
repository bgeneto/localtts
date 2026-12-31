"""Jobs for texts too long to speak while the client waits: a queue in SQLite and files in a directory that
the API and the workers share."""
import json
import re
import shutil
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from .audio import MIMES

ATTEMPTS = 3  # A segment that takes down three workers would take down the next one too.
JOB = re.compile(r"job_[0-9a-f]{32}")
OPEN = "state IN ('queued','running','finishing')"
PACE_SEGMENTS = 8
RESERVE = 500_000_000  # Bytes of disk never promised to jobs.
CHARS_PER_SECOND = 14  # Of speech, to guess sizes before there is audio.
BYTES_PER_SECOND = {"mp3":16000,"opus":12000,"aac":16000,"flac":32000,"wav":48000,"pcm":48000}

# The text column is last: queries that don't need it never read past the others.
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
    id TEXT PRIMARY KEY, model TEXT NOT NULL, lang TEXT NOT NULL, voice TEXT NOT NULL, speed REAL NOT NULL,
    format TEXT NOT NULL, characters INTEGER NOT NULL, segments INTEGER NOT NULL, created REAL NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued', started REAL, finished REAL, error TEXT,
    done_segments INTEGER NOT NULL DEFAULT 0, done_characters INTEGER NOT NULL DEFAULT 0,
    unspoken INTEGER NOT NULL DEFAULT 0, seconds REAL NOT NULL DEFAULT 0,
    skipped TEXT NOT NULL DEFAULT '[]', skipped_count INTEGER NOT NULL DEFAULT 0,
    served INTEGER NOT NULL DEFAULT 0,
    token TEXT, lease REAL, attempts INTEGER NOT NULL DEFAULT 0);  -- Of the join.
CREATE TABLE IF NOT EXISTS segments(
    job TEXT NOT NULL, idx INTEGER NOT NULL, characters INTEGER NOT NULL, claimed REAL, done REAL,
    token TEXT, lease REAL, attempts INTEGER NOT NULL DEFAULT 0, text TEXT NOT NULL,
    PRIMARY KEY(job, idx));
CREATE INDEX IF NOT EXISTS pending ON segments(job, idx) WHERE done IS NULL;
CREATE INDEX IF NOT EXISTS finished ON segments(job, done) WHERE done IS NOT NULL;
"""

@dataclass(frozen=True)
class Task:
    job: str
    index: int | None  # None: join the segments into the final file.
    text: str
    lang: str
    voice: str
    speed: float
    format: str
    segments: int
    token: str

class Full(Exception):
    """As many unfinished jobs as allowed."""

def _size(characters, done, speed, fmt):
    """Bytes a job may still write: the raw audio of what is left, then the final file."""
    left, total = (characters - done) / CHARS_PER_SECOND, characters / CHARS_PER_SECOND
    return left * 48000 + total / speed * BYTES_PER_SECOND[fmt]

class Store:
    """Any thread or process may call any method: each call has its own connection and transaction."""
    def __init__(self, root, keep_days=7, lease=30.0, clock=time.time):
        self.root, self.keep_days, self.lease, self.clock = Path(root), keep_days, lease, clock
        self.root.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + 30
        while True:
            try:
                with closing(sqlite3.connect(self.root/"jobs.db", timeout=30)) as db:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.executescript(SCHEMA)
                return
            except sqlite3.OperationalError:
                # Processes starting together: the switch to WAL fails at once instead of waiting.
                if time.monotonic() > deadline:
                    raise
                time.sleep(.05)

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.root/"jobs.db", timeout=30, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.execute("COMMIT")
        finally:
            db.close()  # Rolls back what was not committed.

    def segment_path(self, job, index):
        return self.root/job/f"{index}.pcm"

    def output_path(self, job, format):
        return self.root/job/f"audio.{format}"

    def create(self, segments, *, lang, voice, speed, format, model, limit=None):
        if not segments:
            raise ValueError("Nothing to say")
        job = f"job_{uuid.uuid4().hex}"
        try:
            with self._db(write=True) as db:
                if limit is not None and self._unfinished(db) >= limit:
                    raise Full
                db.execute("INSERT INTO jobs(id,model,lang,voice,speed,format,characters,segments,created) "
                           "VALUES(?,?,?,?,?,?,?,?,?)", (job, model, lang, voice, speed, format,
                           sum(map(len, segments)), len(segments), self.clock()))
                db.executemany("INSERT INTO segments(job,idx,characters,text) VALUES(?,?,?,?)",
                               ((job, i, len(text), text) for i, text in enumerate(segments)))
                # Under the write lock, which expire() takes too: it never sees the directory without its job.
                (self.root/job).mkdir()
        except BaseException:
            shutil.rmtree(self.root/job, ignore_errors=True)
            raise
        return job

    def _unfinished(self, db):
        return db.execute(f"SELECT count(*) FROM jobs WHERE {OPEN}").fetchone()[0]

    def unfinished(self):
        with self._db() as db:
            return self._unfinished(db)

    def room(self, characters, speed, format):
        """Whether the disk holds this job on top of the unfinished ones."""
        with self._db() as db:
            rows = db.execute(f"SELECT characters,done_characters,speed,format FROM jobs WHERE {OPEN}").fetchall()
        need = RESERVE + _size(characters, 0, speed, format) + sum(_size(*row) for row in rows)
        return shutil.disk_usage(self.root).free >= need

    def get(self, id):
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone()
            return row and self._status(db, row)

    def list(self):
        with self._db() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created DESC, rowid DESC").fetchall()
            return [self._status(db, row) for row in rows]

    def _status(self, db, row):
        completed, eta = row["state"] == "completed", None
        if row["state"] == "running":
            recent = db.execute("SELECT claimed,done,characters FROM segments WHERE job=? AND done IS NOT NULL "
                                "AND claimed IS NOT NULL ORDER BY done DESC LIMIT ?",
                                (row["id"], PACE_SEGMENTS)).fetchall()
            # Wall time, so that parallel workers and jobs taking turns are accounted for.
            span = recent and recent[0]["done"] - min(r["claimed"] for r in recent)
            if recent and span > 0:
                pace = sum(r["characters"] for r in recent) / span
                eta = round((row["characters"] - row["done_characters"]) / pace)
        return {"id":row["id"],"object":"audio.job","status":row["state"],
                "progress":1.0 if completed else min(round(row["done_characters"]/row["characters"],4),.9999),
                "characters":row["characters"],"created_at":int(row["created"]),
                "started_at":None if row["started"] is None else int(row["started"]),
                "finished_at":None if row["finished"] is None else int(row["finished"]),
                "audio_seconds":round(float(row["seconds"]),3),"eta_seconds":eta,"model":row["model"],
                "voice":row["voice"],"language":row["lang"],"response_format":row["format"],
                "skipped":json.loads(row["skipped"]),"skipped_count":row["skipped_count"],"error":row["error"]}

    def delete(self, id):
        with self._db(write=True) as db:
            db.execute("DELETE FROM segments WHERE job=?", (id,))
            found = db.execute("DELETE FROM jobs WHERE id=?", (id,)).rowcount > 0
        if found:
            # A worker may be writing in there: what survives this, expire() removes.
            shutil.rmtree(self.root/id, ignore_errors=True)
        return found

    def claim(self, model):
        failed, task = [], None
        with self._db(write=True) as db:
            now = self.clock()
            # Least recently served first.
            for row in db.execute(f"SELECT id FROM jobs WHERE model=? AND {OPEN} ORDER BY served,created,rowid",
                                  (model,)).fetchall():
                if task := self._take(db, row["id"], now, failed):
                    break
        for job in failed:
            self._clean(job)
        return task

    def _take(self, db, job, now, failed):
        """A Task of this job, or None if all that is left of it is taken."""
        while True:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
            index, text = None, ""
            if row["state"] == "finishing":
                if row["lease"] is not None and row["lease"] > now:
                    return None
                if row["attempts"] >= ATTEMPTS:
                    self._fail(db, job, "The audio file could not be produced", now)
                    failed.append(job)
                    return None
            elif row["state"] == "failed":
                return None
            else:
                part = db.execute("SELECT idx,characters,attempts,text FROM segments WHERE job=? AND done IS NULL "
                                  "AND (lease IS NULL OR lease<=?) ORDER BY idx LIMIT 1", (job, now)).fetchone()
                if part is None:
                    return None
                index, text = part["idx"], part["text"]
                if part["attempts"] >= ATTEMPTS:
                    db.execute("UPDATE segments SET done=?,claimed=NULL,token=NULL,lease=NULL "
                               "WHERE job=? AND idx=?", (now, job, index))
                    if self._record(db, job, part["characters"], 0, [text], False, now):
                        failed.append(job)
                    continue
            token = uuid.uuid4().hex
            turn = "served=(SELECT max(served) FROM jobs)+1"
            if index is None:
                db.execute(f"UPDATE jobs SET token=?,lease=?,attempts=attempts+1,{turn} WHERE id=?",
                           (token, now + self.lease, job))
            else:
                db.execute("UPDATE segments SET token=?,lease=?,claimed=?,attempts=attempts+1 WHERE job=? AND idx=?",
                           (token, now + self.lease, now, job, index))
                db.execute(f"UPDATE jobs SET state='running',started=coalesce(started,?),{turn} WHERE id=?",
                           (now, job))
            return Task(job, index, text, row["lang"], row["voice"], row["speed"], row["format"],
                        row["segments"], token)

    def _held(self, db, task):
        """Whether the task's lease is still this worker's, and its outcome still wanted."""
        if task.index is None:
            row = db.execute("SELECT token FROM jobs WHERE id=? AND state='finishing'", (task.job,)).fetchone()
        else:
            row = db.execute("SELECT s.token FROM segments s JOIN jobs j ON j.id=s.job "
                             "WHERE s.job=? AND s.idx=? AND j.state='running'", (task.job, task.index)).fetchone()
        return row is not None and row["token"] == task.token

    def renew(self, task):
        with self._db(write=True) as db:
            if not self._held(db, task):
                return False
            until = self.clock() + self.lease
            if task.index is None:
                db.execute("UPDATE jobs SET lease=? WHERE id=?", (until, task.job))
            else:
                db.execute("UPDATE segments SET lease=? WHERE job=? AND idx=?", (until, task.job, task.index))
            return True

    def release(self, task):
        with self._db(write=True) as db:
            if not self._held(db, task):
                return
            free = "token=NULL,lease=NULL,attempts=attempts-1"
            if task.index is None:
                db.execute(f"UPDATE jobs SET {free} WHERE id=?", (task.job,))
            else:
                db.execute(f"UPDATE segments SET {free},claimed=NULL WHERE job=? AND idx=?", (task.job, task.index))

    def done(self, task, seconds, skipped=(), spoke=True):
        with self._db(write=True) as db:
            if task.index is None or not self._held(db, task):
                return False
            now = self.clock()
            db.execute("UPDATE segments SET done=?,token=NULL,lease=NULL WHERE job=? AND idx=?",
                       (now, task.job, task.index))
            characters = db.execute("SELECT characters FROM segments WHERE job=? AND idx=?",
                                    (task.job, task.index)).fetchone()[0]
            failed = self._record(db, task.job, characters, seconds, skipped, spoke, now)
        if failed:
            self._clean(task.job)
        return True

    def _record(self, db, job, characters, seconds, skipped, spoke, now):
        """Counts a finished segment on its job. True if that failed the job."""
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
        done, unspoken = row["done_segments"] + 1, row["unspoken"] + (not spoke)
        excerpts = json.loads(row["skipped"]) + [sentence[:100] for sentence in skipped]
        db.execute("UPDATE jobs SET done_segments=?,done_characters=done_characters+?,seconds=seconds+?,"
                   "unspoken=?,skipped=?,skipped_count=skipped_count+? WHERE id=?",
                   (done, characters, float(seconds), unspoken, json.dumps(excerpts[:20]), len(skipped), job))
        if unspoken >= 5 and 2*unspoken > done:
            self._fail(db, job, "Most of the text could not be spoken", now)
            return True
        if done == row["segments"]:
            db.execute("UPDATE jobs SET state='finishing' WHERE id=?", (job,))
        return False

    def completed(self, task, seconds):
        with self._db(write=True) as db:
            if task.index is not None or not self._held(db, task):
                return False
            db.execute("UPDATE jobs SET state='completed',seconds=?,finished=?,token=NULL,lease=NULL WHERE id=?",
                       (float(seconds), self.clock(), task.job))
        self._clean(task.job, keep=self.output_path(task.job, task.format))
        return True

    def failed(self, task, message):
        with self._db(write=True) as db:
            if not self._held(db, task):
                return
            self._fail(db, task.job, message[:500], self.clock())
        self._clean(task.job)

    def _fail(self, db, job, message, now):
        db.execute("UPDATE jobs SET state='failed',error=?,finished=?,token=NULL,lease=NULL WHERE id=?",
                   (message, now, job))

    def _clean(self, job, keep=None):
        """Removes a finished job's working files."""
        for path in (self.root/job).glob("*"):
            if path != keep:
                with suppress(OSError):
                    path.unlink()

    def expire(self):
        with self._db(write=True) as db:
            if self.keep_days:
                old = "finished < ?"  # Null, so never true, while unfinished.
                before = (self.clock() - self.keep_days*86400,)
                db.execute(f"DELETE FROM segments WHERE job IN (SELECT id FROM jobs WHERE {old})", before)
                db.execute(f"DELETE FROM jobs WHERE {old}", before)
            known = {row["id"] for row in db.execute("SELECT id FROM jobs")}
            # Expired, deleted while being written, or left by a crash. Listed under the lock: see create().
            orphans = [p for p in self.root.iterdir() if JOB.fullmatch(p.name) and p.name not in known]
        for path in orphans:
            shutil.rmtree(path, ignore_errors=True)  # Ids are never reused.

class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str = Field(min_length=1,max_length=80)
    input: str = Field(min_length=1)  # Bounded by TTS_JOB_MAX_CHARS.
    voice: str = Field(min_length=1,max_length=80)
    response_format: Literal["mp3","opus","aac","flac","wav","pcm"] = "mp3"
    speed: float | None = Field(default=None,ge=0.25,le=4)
    language: str | None = Field(default=None,max_length=12)

def routes(error):
    """The job endpoints. They are plain functions, run in threads: SQLite and long texts would block the loop."""
    api = APIRouter()

    def store(request):
        return request.app.state.jobs if request.app.state.cfg.workers else None

    def disabled():
        return error(503,"Long-text jobs are disabled","jobs_disabled")

    def missing():
        return error(404,"Job not found","job_not_found")

    @api.post("/v1/audio/jobs",status_code=202)
    def create(req: JobRequest, request: Request):
        cfg, eng, jobs = request.app.state.cfg, request.app.state.engine, store(request)
        if jobs is None:
            return disabled()
        if req.model not in {eng.model_id,"tts-1","tts-1-hd","gpt-4o-mini-tts"}:
            return error(404,"Model not loaded","model_not_found","model")
        if not req.input.strip() or len(req.input) > cfg.job_max_chars:
            return error(400,f"Input must contain 1–{cfg.job_max_chars} characters","invalid_input","input")
        try:
            lang, voice = eng.resolve(req.voice,req.language.lower() if req.language else None,req.input[:4000])
        except ValueError as e:
            return error(400,str(e),"invalid_voice","voice")
        speed = eng.default_speed(lang) if req.speed is None else req.speed
        full = error(429,"Too many unfinished jobs","job_queue_full",headers={"Retry-After":"60"})
        if jobs.unfinished() >= cfg.job_queue:  # Before the work on the text; create() decides.
            return full
        segments = eng.segments(req.input,lang)
        if not segments:
            return error(400,"Input has nothing to say","invalid_input","input")
        if not jobs.room(sum(map(len,segments)),speed,req.response_format):
            return error(507,"Not enough disk space for this job","insufficient_storage")
        try:
            id = jobs.create(segments,lang=lang,voice=voice,speed=speed,format=req.response_format,
                             model=eng.model_id,limit=cfg.job_queue)
        except Full:
            return full
        return jobs.get(id)

    @api.get("/v1/audio/jobs")
    def index(request: Request):
        jobs = store(request)
        return disabled() if jobs is None else {"object":"list","data":jobs.list()}

    @api.get("/v1/audio/jobs/{id}")
    def status(id: str, request: Request):
        jobs = store(request)
        if jobs is None:
            return disabled()
        return jobs.get(id) or missing()

    @api.get("/v1/audio/jobs/{id}/audio")
    def audio(id: str, request: Request):
        jobs = store(request)
        if jobs is None:
            return disabled()
        job = jobs.get(id)
        if not job:
            return missing()
        if job["status"] != "completed":
            return error(409,"Job is not completed","job_not_ready")
        fmt = job["response_format"]
        path = jobs.output_path(id,fmt)
        try:
            stat = path.stat()
        except OSError:  # Deleted meanwhile.
            return missing()
        return FileResponse(path,media_type=MIMES[fmt],filename=f"{id}.{fmt}",stat_result=stat)

    @api.delete("/v1/audio/jobs/{id}",status_code=204)
    def delete(id: str, request: Request):
        jobs = store(request)
        if jobs is None:
            return disabled()
        return Response(status_code=204) if jobs.delete(id) else missing()

    return api
