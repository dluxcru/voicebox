#!/usr/bin/env python3
"""Live check: POST /transcribe must cover the whole clip, not only the first 30 s.

Why: Whisper sees one 30 s window at a time. Before DLU-481 the PyTorch STT
backend handed Whisper a single window, so any longer upload came back as the
first ~30 s of text with no error. Callers such as the /watch skill and the
voicebox_transcribe MCP tool then worked from a silently truncated transcript.

The check sends two clips cut from the same point of the same speech: the
first 30 s, and a longer clip (default 90 s). A long-form transcriber returns
roughly proportional text for the long clip; a truncating one returns the same
text for both. So it asserts:

  1. words(long) >= RATIO * words(30 s)   (default RATIO 2.2 for 90 s)
  2. the long transcript does not end where the 30 s one ends (its last words
     are not found in the 30 s text).

This needs a running Voicebox server; it is not part of the pytest suite.

Usage:
  python backend/tests/check_long_form_transcribe.py CLIP_30.wav CLIP_LONG.wav \
      [--url http://127.0.0.1:17493] [--language en] [--model turbo] [--ratio 2.2]

Make the clips from any English speech, for example:
  yt-dlp -f bestaudio -o src.webm 'https://www.youtube.com/watch?v=IBuTxQqQe0w'
  ffmpeg -ss 600 -t 30 -i src.webm -ac 1 -ar 16000 clip_30.wav
  ffmpeg -ss 600 -t 90 -i src.webm -ac 1 -ar 16000 clip_90.wav

Exit code 0 = PASS, 1 = FAIL, 2 = could not run.
"""

import argparse
import json
import re
import sys
import time
import urllib.request
import uuid
from pathlib import Path


def transcribe(url: str, path: Path, language: str | None, model: str | None) -> tuple[dict, float]:
    boundary = uuid.uuid4().hex
    parts = []
    fields = {"language": language, "model": model}
    for name, value in fields.items():
        if value:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            )
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        + path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        f"{url.rstrip('/')}/transcribe",
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        body = json.loads(resp.read())
    return body, time.monotonic() - start


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip_30", type=Path)
    ap.add_argument("clip_long", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:17493")
    ap.add_argument("--language", default="en")
    ap.add_argument("--model", default=None)
    ap.add_argument("--ratio", type=float, default=2.2)
    args = ap.parse_args()

    try:
        short, t_short = transcribe(args.url, args.clip_30, args.language, args.model)
        long_, t_long = transcribe(args.url, args.clip_long, args.language, args.model)
    except Exception as exc:  # noqa: BLE001 - report any transport failure as "could not run"
        print(f"ERROR: request failed: {exc}")
        return 2

    w_short, w_long = words(short["text"]), words(long_["text"])
    print(f"30 s clip : {short['duration']:.1f}s audio, {len(w_short)} words, {t_short:.1f}s wall")
    print(f"long clip : {long_['duration']:.1f}s audio, {len(w_long)} words, {t_long:.1f}s wall")
    print(f"long tail : ...{' '.join(w_long[-12:])}")

    failures = []
    if len(w_short) == 0:
        failures.append("30 s clip returned no words")
    elif len(w_long) < args.ratio * len(w_short):
        failures.append(
            f"long clip has {len(w_long)} words, need >= {args.ratio} x {len(w_short)} = "
            f"{args.ratio * len(w_short):.0f} (truncated to the first window?)"
        )
    tail = " ".join(w_long[-6:])
    if tail and tail in " ".join(w_short):
        failures.append("long transcript ends inside the 30 s transcript (stops at the 30 s mark)")

    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
