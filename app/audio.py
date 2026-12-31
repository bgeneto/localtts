import io
import os
import subprocess
import tempfile
import wave
from contextlib import contextmanager, suppress
from pathlib import Path
import numpy as np

MIMES = {"wav":"audio/wav","mp3":"audio/mpeg","flac":"audio/flac","opus":"audio/ogg",
         "aac":"audio/aac","pcm":"application/octet-stream"}

class Stopped(Exception):
    """The work was called off."""

def pcm16(samples):
    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    array = np.nan_to_num(array, nan=0, posinf=1, neginf=-1)
    return np.rint(np.clip(array, -1, 1) * 32767).astype("<i2").tobytes()

def stretch(samples, speed, sample_rate, max_seconds):
    """PCM bytes for one chunk of a stream. A pause is only shortened, without running FFmpeg."""
    if speed == 1 or np.size(samples) == 0:
        return pcm16(samples)
    if not np.any(samples):
        return bytes(2 * int(np.size(samples) / speed))
    return encode(samples, "pcm", speed, sample_rate, max_seconds)

def _ffmpeg(fmt, speed, sample_rate):
    """The FFmpeg command for our PCM on stdin; the caller appends the output."""
    args = ["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-threads","1",
            "-f","s16le","-ar",str(sample_rate),"-ac","1","-i","pipe:0"]
    if speed != 1:
        # Keep every stage in [0.5, 2] (older FFmpeg compatibility and quality).
        factors = []
        remaining = speed
        while remaining < 0.5:
            factors.append(0.5); remaining /= 0.5
        while remaining > 2:
            factors.append(2.0); remaining /= 2.0
        factors.append(remaining)
        args += ["-af", ",".join(f"atempo={f:.6f}" for f in factors)]
    formats = {"mp3":["-c:a","libmp3lame","-f","mp3"],"wav":["-c:a","pcm_s16le","-f","wav"],
               "flac":["-c:a","flac","-f","flac"],"opus":["-c:a","libopus","-f","ogg"],
               "aac":["-c:a","aac","-f","adts"],"pcm":["-c:a","pcm_s16le","-f","s16le"]}
    return args + formats[fmt]

def encode(samples, fmt, speed, sample_rate, max_seconds):
    if np.size(samples) > max_seconds * sample_rate:
        raise ValueError("Generated audio exceeded configured duration limit")
    raw = pcm16(samples)
    if not raw:
        raise ValueError("Empty audio")
    if fmt == "pcm" and speed == 1:
        return raw
    if fmt == "wav" and speed == 1:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(raw)
        return buf.getvalue()
    result = subprocess.run(_ffmpeg("pcm" if fmt == "wav" else fmt, speed, sample_rate) + ["pipe:1"],input=raw,capture_output=True,timeout=60,check=True)
    if fmt == "wav":
        # FFmpeg cannot backpatch sizes on pipes. Rewrap PCM using Python for valid RIFF sizes.
        raw = result.stdout
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sample_rate); w.writeframes(raw)
        return buf.getvalue()
    return result.stdout

@contextmanager
def replacing(path):
    """(file, name) of a temporary beside path, which takes its place, synced, only if the block succeeds."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+".", suffix=".tmp")
    tmp = Path(name)
    try:
        with open(fd, "wb") as f:
            yield f, tmp
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def _feed(args, blocks, stop):
    """Runs args with the blocks on its stdin; killed if stopped or anything else goes wrong."""
    process = subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        try:
            for block in blocks:
                process.stdin.write(block)
            process.stdin.close()
        except BrokenPipeError:
            pass  # It died: the exit status says so.
        while True:
            try:
                status = process.wait(0.2)
                break
            except subprocess.TimeoutExpired:
                if stop():
                    raise Stopped from None
        if status:
            raise subprocess.CalledProcessError(status, "ffmpeg")
    finally:
        process.kill()  # Nothing to kill once it has been waited for.
        process.wait()
        with suppress(BrokenPipeError):
            process.stdin.close()

def join(paths, out, fmt, speed, sample_rate, stop):
    """Encodes the s16le mono files, in order, into out and returns the seconds of audio made.
    A missing file is a segment that could not be spoken: it is left out."""
    paths = [p for p in paths if p.is_file()]  # Looked up once: one that vanishes later is an error.
    if not any(p.stat().st_size for p in paths):
        raise ValueError("Empty audio")
    size = 0
    def blocks():
        nonlocal size
        for path in paths:
            with open(path, "rb") as f:
                while block := f.read(65536):
                    if stop():
                        raise Stopped
                    size += len(block)
                    yield block
    with replacing(out) as (f, tmp):
        if fmt == "pcm" and speed == 1:
            f.writelines(blocks())
        else:
            # A real file, not a pipe: FFmpeg can go back and write the sizes (RF64 above 4 GB).
            rf64 = ["-rf64","auto"] if fmt == "wav" else []
            _feed(["nice","-n","19",*_ffmpeg(fmt,speed,sample_rate),*rf64,"-y",str(tmp)], blocks(), stop)
        if stop():
            raise Stopped
    return size / 2 / sample_rate / speed
