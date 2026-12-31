# Local TTS Gateway

OpenAI-compatible speech server for **KittenTTS 2 Nano or Mini** (KittenML; Nano is the
default) and **NeuTTS Mini 1** (Neuphonic). One active backend per Compose project,
selected by environment variable; separate build targets, shared persistent model cache.
It runs on the CPU by default; Kitten can also use an NVIDIA GPU (`TTS_DEVICE=gpu`).

## Quick start (Linux, Docker Engine + Compose v2)

```bash
./scripts/init-secrets.sh
# .env is created only if absent; secrets are never overwritten.
```

### Which backend?

| | KittenTTS 2 (default) | NeuTTS Mini 1 |
|---|---|---|
| Portuguese | **Brazilian, most natural** | Sounds closer to European Portuguese |
| Languages | pt, en, es, fr, de, it, ru, hi; Mini adds da, fi, ko, nl, sv, sw, tr | pt, en, es, fr, de, it, ja, ko, zh |
| First streamed audio | 40 ms to 2 s, see the table below | about 20 ms |
| Weights | Apache-2.0, open download | Gated, NeuTTS Open License 1.1 |

Kitten is the default because it sounded clearly more natural in pt-BR when the
maintainer compared samples of both (2026-12-31). NeuTTS has no
Brazilian setting: `pt`, `pt-BR` and `pt-PT` give identical audio in neutts 2.1.0.
Prefer NeuTTS for ja, ko or zh, or when the first audio must start sooner.

### KittenTTS 2 (default)

No account or token needed:

```bash
docker compose up -d --build --wait --wait-timeout 600
docker compose logs -f tts
```

#### Nano or Mini, CPU or GPU

Set these in `.env`, then run the same `docker compose up` command:

| Variable | Values |
|---|---|
| `TTS_KITTEN_MODEL` | `nano` (default), `mini` (larger, more natural pt-BR voices) |
| `TTS_DEVICE` | `cpu` (default), `gpu` (NVIDIA; needs the NVIDIA Container Toolkit) |
| `GPU_ID` | Which GPU: its number in `nvidia-smi`, `0` (default), `1`, `2`..., or its UUID |
| `TTS_KITTEN_WEIGHTS` | `int8` (default), `int4` (smaller download, CPU only) |

Measured through the HTTP API in Portuguese (2026-12-31, INT8, Core Ultra 7 270K Plus
limited to 4 CPUs, RTX 3090 under WSL2). Times are medians on a warmed-up server:

| | Nano CPU | Mini CPU | Nano GPU | Mini GPU |
|---|---|---|---|---|
| Speed, 13-16 s of audio (x playback) | 32x | 6.4x | 147x | 101x |
| First audio, short sentence | 140 ms | 402 ms | 41 ms | 43 ms |
| First audio, 13-16 s paragraph | 483 ms | 2,029 ms | 104 ms | 128 ms |
| About 100-120 s of audio, complete | 3.8 s | 15.9 s | 0.7 s | 1.0 s |
| Container RAM (pt, en) | 0.7 GiB | 1.1 GiB | 1.6 GiB | 1.6 GiB |
| GPU memory | - | - | about 0.8 GB | about 1.3 GB |
| Image size | 1.1 GB | 1.1 GB | 3.5 GB | 3.5 GB |

On the GPU, texts of varying length take about 110 ms rather than 40 ms, because each new
length has a setup cost. The GPU always uses the INT8 files, whatever `TTS_KITTEN_WEIGHTS`
says: ONNX Runtime cannot run the INT4 graphs on CUDA. If CUDA cannot start, the server
refuses to start instead of silently using the CPU. The GPU image has its own RAM limit,
`TTS_GPU_MEMORY` (4g): Nano with 8 languages exceeded 2 GiB. (Upstream's
`kitten-tts-2-cpp` / GGUF runtime is for the separate 1.7B KittenTTS 2 model.)

#### Loudness of the voices

Mini's voices differ by up to 15 dB: Giulia speaks at -14 LUFS and Carmen at -29. The server applies a fixed gain to
each voice, so that all speak at about -20 LUFS, for requests and jobs. It costs no measurable time and works
while streaming. There is nothing to configure.

- **Diego, Luca, Chloe and Louis stay 2 to 4 dB lower**: their peaks leave no room for more without clipping.
- **One text still differs from another** by a dB or two with the same voice, as in natural speech.
- **Not covered**: Nano, NeuTTS and Mini's voices in da, fi, hi, ko, nl, ru, sv, sw and tr keep their own loudness.
- **To measure a voice again**: remove its entry in `GAIN` (`app/backends.py`), get half a dozen texts from the server as
  `pcm`, and run `ffmpeg -af ebur128=peak=true` on each. The gain is -20 minus the median loudness, or -1 minus
  the highest peak if that is less.

#### Noise before the first word

Many Mini voices make a short noise, like a choke, in the pause before the first word; Thiago, Camila, Javier, Giulia,
Marco, Lena and Jonas do so in most texts. It comes from the model, not from the server or the audio format. The server
silences what comes before the last quiet moment ahead of the first word, for requests and jobs, without changing the
length of the audio. It knows where the word starts from the durations the model gives with the audio, and judges
the noise after the gain above, as you hear it. There is nothing to configure.

- **When the voice goes from the noise straight into the word**, as before some "s", "ch" or "d" ("Sim", "Chegou"), there is no
  pause to cut in. For the voices in `NOISE_MEETS` (`app/backends.py`) the cut is then at the quietest point where the two
  meet, with a 10 ms fade. It can take the very start of the consonant, or leave the end of the noise.
- **Not covered**: Nano's French voices have a fainter noise. In Mini's voices in da, fi, hi, ko, nl, ru, sv, sw and tr the
  noise is silenced too, but nobody checked the result.

#### Freeing memory when idle

`TTS_IDLE_UNLOAD=300` makes the API free the model after 300 seconds without speech requests; the next
request loads it again, without using the network. The default, 0, keeps it loaded. Kitten only.
Measured with Mini on an RTX 3090: about 530 MiB of GPU memory freed, and about 0.6 s more for the first
sentence after a pause. CUDA itself keeps about 260 MiB while the process runs. On the CPU, about 240 MiB of
RAM and 0.1-0.3 s. If another program has
taken the GPU memory meanwhile, requests may fail with a 500 until there is room again.

Both models download only what they need. Nano has one model per language; Mini has one for all of them. The English
spaCy model is installed at image build time. Kitten weights are Apache-2.0.
No HF token is needed, but `HF_TOKEN` in `.env` is used if set (higher
download limits); an invalid token can make even public downloads fail.
English words missing from the bundled dictionaries are pronounced by espeak-ng
instead of upstream's BART model, which would require PyTorch (`app/kitten.py`).
The upstream packages are pinned to neutts 2.1.0 and kittenml 0.9.9.

#### Numbers and abbreviations

Upstream warns that its text normalizer is tuned for English and should be turned off
(`normalize=False`) for other languages. That option belongs to the 1.7B KittenTTS 2
model. Nano and Mini have no such parameter: they normalize English only, and other languages go
to espeak-ng as written, so there is nothing to pass.

For Portuguese, the gateway spells out the forms espeak-ng misreads (`app/pt.py`,
Kitten only) and leaves the rest of the text alone:

| Written | Spoken as |
|---|---|
| `R$ 25,90`, `US$ 10`, `€ 5`, `£ 2`, `R$ 2,5 milhões` | "vinte e cinco reais e noventa centavos", "dez dólares", ... |
| `15h30`, `2h`, `15h 21m`, `2m30s` | "quinze horas e trinta minutos", "duas horas", ... |
| `80 km/h`, `2,5 kg`, `25°C`, `30 m²`, `125 m`, `500 GB` | "oitenta quilômetros por hora", ... |
| `3107-1234`, `99999-1234`, `CEP 70910-900`, `1998-2002` | digit by digit; "1998 a 2002" |
| `Av.` `Sr.` `Dra.` `Prof.` `pág.` `tel.` `art.` `séc.` `Ltda.` `n°` `km 45` ... | the full word |
| `2 alunas`, `200 pessoas`, `2 mil vagas` | "duas alunas", "duzentas pessoas", "duas mil vagas" |
| `4,2 m/s²`, `em km/h`, `em m³/s`, `por m²`, `t²`, `x³`, `10⁻³`, `a · b`, `a − b` | "... metros por segundo ao quadrado", "em quilômetros por hora", "em metros cúbicos por segundo", "por metro quadrado", "tê ao quadrado", "xis ao cubo", "dez elevado a menos três", "a vezes b", "a menos b" |
| `ﬂ`, `ﬁ` (one character, in text copied from a PDF) | "fl", "fi" |
| `LBMD`, `CNPJ`, `CF1` (capitals without vowels) | letter by letter: "éle bê ême dê", ... |
| `(CF1)`, `(P1)`, `(IBGE)`, `(ONU)` | between commas, because Mini rushes what is in parentheses: ", cê éfe um,", ", ONU,", ... |

`m` means minutes right after an hour (`15h 21m`) and metres otherwise (`125 m`).

Gender is guessed from the noun's ending plus word lists. On 13,299 plural nouns from
two labelled Portuguese corpora (Universal Dependencies GSD and Bosque) the guess was
right 99% of the time; the lists were tuned on the same text, so expect slightly less
elsewhere. After `1`, only common nouns change (`1 aluna`), so that `capítulo 1 mostra`
stays intact. Decimals (`2,5 horas`) keep the masculine. Add missing words, units or
abbreviations to the tables in `app/pt.py`.

### Switch to NeuTTS

Set `TTS_BACKEND=neutts` in `.env`.

Accept the model terms at
<https://huggingface.co/neuphonic/neutts-mini-1> using your own account and create
a read-only Hugging Face token authorized for the gated repository.
Do not use a personal write token. Put it in `.env` as `HF_TOKEN=...`, then:

```bash
docker compose up -d --build --force-recreate --wait --wait-timeout 600
docker compose logs -f tts
```

The HF token is a runtime setting, never an image build argument. The container
needs internet access for the initial weights download. For private use, check
the NeuTTS Open License 1.1; do not assume the model is Apache licensed. If
startup fails, confirm the terms, read token scope and network access.

## OpenAI-compatible API

```bash
export TTS_KEY="$(sed -n 's/^TTS_API_KEY=//p' .env)"
curl -fsS http://127.0.0.1:8008/v1/models \
  -H "Authorization: Bearer $TTS_KEY"

curl -fsS http://127.0.0.1:8008/v1/audio/speech \
  -H "Authorization: Bearer $TTS_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"Olá! Este é um teste local.","voice":"alloy","response_format":"wav"}' \
  -o output.wav
```

Python SDK (install openai in the client environment):

```python
import os
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8008/v1",
                api_key=os.environ["TTS_KEY"])
with client.audio.speech.with_streaming_response.create(
    model="tts-1", voice="alloy", input="Olá, tudo bem?", response_format="mp3"
) as response:
    response.stream_to_file("output.mp3")
```

Native low-latency audio (raw signed 16-bit little-endian PCM, mono, 24 kHz):

```bash
curl -fsSN http://127.0.0.1:8008/v1/audio/speech \
  -H "Authorization: Bearer $TTS_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"Olá! Este áudio pode ser tocado enquanto é gerado.","voice":"alloy","response_format":"pcm"}' \
  | ffplay -nodisp -autoexit -f s16le -ar 24000 -ac 1 -
```

| Endpoint | Auth | Purpose |
|---|---|---|
| GET /health/live | No | Server liveness |
| GET /health/ready | No | Readiness after warmup |
| GET /v1/models | Bearer | Active native model |
| GET /v1/voices | Bearer | Native voices and aliases (extension) |
| GET /v1/audio/voices | Bearer | Voices labelled with their native language, for Open WebUI's selector |
| GET /v1/audio/models | Bearer | Active model, for Open WebUI's selector |
| POST /v1/audio/speech | Bearer | Audio binary |
| /v1/audio/jobs | Bearer | Long texts, see below |

Model IDs: `neutts-mini-1`, `kitten-tts-2-nano`, `kitten-tts-2-mini` (only the loaded one),
and compatibility aliases `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`. All aliases
route to the same loaded local model, not OpenAI systems. The default output is
MP3. WAV, MP3, AAC (ADTS), FLAC, Opus (Ogg), PCM are supported. Speed 0.25–4
uses FFmpeg pitch-preserving tempo filters. The default is 1x;
`TTS_PT_SPEED` in `.env` changes it for Kitten in Portuguese only, and an explicit
`speed` in the request always wins. PCM uses the backend's streaming API: Kitten at any speed
(sentence/phoneme chunks, not token-level audio), NeuTTS at speed 1 only.
Other formats, and NeuTTS PCM at other speeds, buffer before returning.
NeuTTS speaks at most 30 seconds per call, so the gateway splits long text at
sentence ends (then clauses, then words) and joins the audio. If a piece still
hits that limit the request fails instead of returning truncated speech.

`language` is an optional local extension (`pt`, `pt-BR`, ... or `auto`); with the official
OpenAI SDK pass it as `extra_body={"language":"pt"}`. Without it, the language is detected
from the text of each request, among `TTS_LANGUAGES`, and stays the voice's own (`TTS_LANGUAGE`
for OpenAI aliases) unless another is clearly more likely. Short sentences are the weak spot:
in 5,000 sentences starting from a Portuguese voice, Portuguese was kept in 99% and es, fr, de
and it recognized in 95-99%, but English in only 80%. A client that knows the language of the
whole message should send it. If the chosen voice isn't native to the language, a native one of
the same gender speaks instead (with English text, `Thiago` becomes `Otis` and `Camila` becomes `Iris`); the response headers
`X-TTS-Voice` and `X-TTS-Language` tell what was used.

Aliases map to local male/female voices, not clones. Native voice examples:
Kitten Nano `Gustavo`/`Juliana`, Kitten Mini `Thiago`/`Camila`, NeuTTS `rafael`/`sofia`.
Native pt-BR voices, female then male: Nano `Juliana`, `Larissa`, `Gustavo`, `Caio`; Mini
`Camila`, `Beatriz`, `Thiago`, `Rafael`. The first of each gender is the default. `Thiago` is Mini's default male voice because
the maintainer preferred it in a blind comparison (2026-12-31).
Configured languages are warmed up before readiness.
NeuTTS: en, fr, de, es, pt, it, ko, zh, ja. Kitten: en, de, es, it,
pt, ru, hi, fr, and on Mini also da, fi, ko, nl, sv, sw, tr. Default: pt,en. Add only languages you intend to serve.

Unsupported: SSE (`stream_format=sse`), voice cloning, arbitrary style
instructions, remote input references. Nonempty instructions fail explicitly
rather than silently ignoring them. This is an audio speech endpoint, not
the OpenAI Realtime API. Errors use the OpenAI-style error envelope for
application-level errors; proxy/ASGI server errors may differ.

Requests that arrive while another is being spoken wait their turn, in order. Kitten switches
between them at every chunk (a sentence or two), so a long text doesn't hold up a short one;
NeuTTS finishes one request before the next. A request whose client disconnects is dropped.
Beyond `TTS_QUEUE` waiting requests (default 128; 0 disables waiting) the answer is 429.

## Long texts: jobs

`/v1/audio/speech` is for texts up to `TTS_MAX_CHARS`. Books and other long texts go to a job: send
the text, get an ID back at once, and download the audio later. Closing the connection, crashes and
restarts don't lose it.

```bash
python3 scripts/job.py book.txt book.mp3 --voice Thiago   # send, follow, download
python3 scripts/job.py --id job_... book.mp3              # follow it again after closing the script
python3 scripts/job.py --list
python3 scripts/job.py --cancel job_...
```

| Endpoint | Purpose |
|---|---|
| POST /v1/audio/jobs | Same fields as `/v1/audio/speech`; answers 202 with the job |
| GET /v1/audio/jobs, /v1/audio/jobs/{id} | Status, `progress` (0-1), `audio_seconds`, `eta_seconds`, `skipped` sentences |
| GET /v1/audio/jobs/{id}/audio | The finished file; supports `Range` |
| DELETE /v1/audio/jobs/{id} | Cancel, or delete with its files |

Jobs are spoken by the `worker` service, in containers of its own with their own copy of the model, so
normal requests don't queue behind them; workers have the lowest CPU priority. A text is cut into
segments of about a minute of audio, kept with the queue (SQLite) in the `jobs` volume. Workers take
segments one by one, taking turns between jobs. A worker holds a segment with a 30-second lease that it
keeps renewing: if it dies, another redoes that segment only. A sentence that fails twice is left out and
listed in `skipped`. The language is chosen once per job, from the beginning of the text.

| Setting | Default | |
|---|---|---|
| `TTS_WORKERS` | 1 | 0 turns jobs off |
| `TTS_WORKER_CPUS` | 4 | CPUs and threads of each worker |
| `TTS_JOB_MAX_CHARS` | 1000000 | Longest text |
| `TTS_JOB_QUEUE` | 20 | Unfinished jobs; beyond it, 429 |
| `TTS_JOB_KEEP_DAYS` | 7 | Finished jobs are **deleted**, text and audio, after this; 0 = never |

Measured with Mini INT8 on a 24-core CPU. "Chat" is the time to speak a 110-character sentence meanwhile
(1.3 s without a job, 0.8 s with 8 threads):

| | Job speed | 300,000 characters (about 5 h), estimated | Chat |
|---|---|---|---|
| 1 worker | 6x real time | about 50 min | 1.3-1.8 s |
| 1 worker, `TTS_CPUS=8` and `TTS_THREADS=8` for the API | 6x | about 50 min | 1.2-1.4 s |
| 2 workers | 9.5x | about 32 min | 1.7 s |
| 3 workers | 13x | about 23 min | 1.8 s |
| 1 worker, RTX 3090 | about 50x | about 6 min | 0.24 s |

Even with idle cores the two slow each other down a little, probably through the shared memory
bandwidth, which CPU priority doesn't govern. A worker takes about 1 GB of RAM (2 GB with a GPU) while it
has work and drops the model after a minute without any (or after `TTS_IDLE_UNLOAD`, if set). While a job runs it needs about 170 MB of disk per
hour of audio; the request is refused (507) if there isn't room. SQLite suits one host: spreading
workers over several would need another queue, and `Store` in `app/jobs.py` is the only code that touches it.

## Integration with Open WebUI

In Admin Settings > Audio choose the OpenAI engine, with `http://tts:8000/v1` as the URL (both
containers on the same Docker network), the `TTS_API_KEY` from `.env` as the key, and a
voice from the list. Point it here directly rather than through LiteLLM, which has no route for
the voice list.

## Integration with LiteLLM and Caddy

See `litellm.example.yaml` and `Caddyfile.example`. Add the model entry to your
existing proxy config. Set LOCAL_TTS_API_KEY in the LiteLLM service environment
or via your existing secret management. Merge its `pass_through_endpoints` too: without them LiteLLM
answers 404 to the list of voices, and Open WebUI offers OpenAI's names instead. Set API base to a reachable internal
address (127.0.0.1 works only if LiteLLM is on the same host/network namespace).
For container-to-container traffic, attach both services to your existing
private Docker network and use http://tts:8000/v1; do not expose the port
publicly. Caddy can terminate TLS and pass Authorization through unchanged.
Restrict access by firewall/VPN or proxy authentication as appropriate.

## Resource and security defaults

| Setting | Default |
|---|---|
| Host bind | 127.0.0.1:8008 |
| CPU quota | 4 CPU equivalents |
| Memory / RAM + swap | 2 GiB / 2 GiB, or 4 GiB / 4 GiB with a GPU (no extra swap, Linux cgroups) |
| Threads | 4 (passed to both engines; keep it at or below the CPU quota) |
| PID limit | 128 |
| Worker / concurrent speech | 1 / 1, and 128 more waiting (then 429 and Retry-After) |
| Input / body | 4096 Unicode characters / 32 KiB |
| Audio limit | 600 seconds before tempo adjustment |
| Cache, jobs | Docker named volumes (`model-cache`, `jobs`) |
| Container identity | UID/GID 10001 |
| Hardening | read-only root, no caps, no-new-privileges, tmpfs (`/tmp` allows exec: Kitten loads espeak-ng from it) |
| Telemetry | off (Hugging Face Hub, NeuTTS and ONNX Runtime) |
| Logs | no request texts, no access logs, request IDs, size rotation |

The API key (`TTS_API_KEY`) and the Hugging Face token (`HF_TOKEN`) live in `.env`, which is
not in git and which the init script sets to 0600. The container gets them as environment
variables: whoever can run `docker inspect` can read them.
Rotate the API key by editing `.env` and running `docker compose up -d`.

If running behind a public proxy, enforce per-client rate limits, connection
timeouts, TLS, and request-size limits there. The app speaks one request
at a time per process and queues the others. Run independent Compose projects
with different ports for parallel replicas; do not increase uvicorn workers
without memory/load testing. Health checks do not automatically restart an
unhealthy but running process under standalone Docker Compose. Inference is
not forcibly interrupted mid-native call; use supervisor/restart escalation
for stuck calls and proxy deadlines for clients. Audio limits are checked
during streaming or after buffered model inference, not a hard compute timeout.
Slow uploads are capped at 10 seconds. Configure upstream write/idle deadlines
for slow audio consumers. For strict offline operation, first warm up all
configured languages, then test HF_HUB_OFFLINE=1; third-party assets and cache
behavior must be verified on the actual host. Model revisions/indirect packages
are not fully lockfile-pinned: capture resolved versions, image digest and
weights snapshots after successful acceptance tests and scan before release.

## Tests

```bash
# After deployment, against real backend (also checks auth, WAV, PCM timing)
python3 scripts/smoke.py
# Switch backend and repeat.
```

The smoke script writes smoke.wav, prints RTF and first-sample latency; it is
a simple end-to-end check, not a standardized benchmark.

Local API contract tests use simulated audio, and require FFmpeg and:
```bash
python -m pip install -r requirements-common.txt httpx
python -m unittest discover -s tests -v
```

These cover auth, voice routing, model IDs, formats, speed, PCM streaming,
busy response, body cap, validation, long-text splitting and synthesis errors.

Real-model status (2026-12-31, x86-64, 4 CPU quota):

- **KittenTTS 2 Nano**: smoke test passes with INT4 and INT8. All 8 languages were
  synthesized and transcribed back with Whisper small: pt, en, es, fr, de, it and ru
  matched the input; hi was less accurate. A 3,978-character pt text gave 292 s of
  complete audio. Memory peaked near 1.3 GiB with all 8 languages loaded.
- **KittenTTS 2 Mini**: 15 languages were synthesized on the GPU with a female and a male
  voice; the female ones, transcribed back, matched the input (da was the weakest).
- **Queue** (Mini INT8 on CPU, through an Open WebUI fork): 24 sentences sent at once all
  succeeded, the first ready in 0.8 s and the last in 19 s; a short sentence sent during a
  3,751-character request took 2.3 s; right after 20 requests were abandoned, the next one took 1.7 s.
- **Jobs**: a 30,000-character job survived a killed worker process, a killed container and a restart of
  everything. The transcript of its 30 minutes had no sentence missing or repeated. A million characters
  are accepted in 0.3 s; joining 10 hours of audio took 86 s and 55 MB of RAM.
- **Loudness of the voices** (Mini, 35 voices of pt, es, it, de, fr and en, 6 texts each through the server): from -29.4...-14.3 LUFS
  before to -20.1...-19.9 now, except Diego, Luca, Chloe and Louis (-24...-21.6). The highest peak was -0.9 dBFS.
- **Noise before the first word** (same voices, on the GPU, 10 new texts each, not used to choose the limits): heard by the
  measurement in 130 of 350 openings before and in 7 now, in Lucia, Greta, Diego, Rafael and Jonas, mostly before "s", "ch"
  and "w". The audio was never cut later than 30 ms before the word, and is unchanged from there on.
- **GPU**: Nano with 8 languages and Mini with 15 each gave a complete 4,090-character pt
  text in under 3 s. Memory peaked near 3 GiB (Nano) and 1.8 GiB (Mini).
- **NeuTTS Mini 1**: smoke test passes. All 9 languages (pt, en, es, fr, de, it, ja,
  ko, zh) were transcribed back and matched. Long pt texts (1,700 and 3,978
  characters) gave complete audio of 114 s and 277 s. Memory stayed near 0.7 GiB
  with all 9 languages loaded.

Nano and NeuTTS ran on the CPU at about 0.04-0.09x real time (10-25x faster than playback).

Review upstream licenses, listen to the voices you plan to use and tune resource
limits for your actual CPU.

## Upstream documentation

- https://github.com/neuphonic/neutts
- https://huggingface.co/neuphonic/neutts-mini-1
- https://github.com/KittenML/KittenTTS/blob/main/docs/kitten-tts-2-tiny.md
- https://huggingface.co/KittenML/kitten-tts-2-nano
- https://huggingface.co/KittenML/kitten-tts-2-mini

