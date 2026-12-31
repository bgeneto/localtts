#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
umask 077
[ -e .env ] || cp .env.example .env
# Rewritten in place, so .env keeps its owner; a key already there is kept.
python3 - <<'EOF'
import re, secrets
env = open(".env").read()
if not re.search(r"^TTS_API_KEY=[ \t]*\S", env, re.M):
    line = "TTS_API_KEY=sk-" + secrets.token_urlsafe(48)
    env, found = re.subn(r"^TTS_API_KEY=.*$", line, env, count=1, flags=re.M)
    open(".env", "w").write(env if found else env.rstrip("\n") + "\n" + line + "\n")
EOF
chmod 600 .env
printf '%s\n' 'API key set in .env (TTS_API_KEY). For NeuTTS, accept the HF model terms and fill HF_TOKEN there.'
