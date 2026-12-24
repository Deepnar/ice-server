"""What a picture shows and what a recording says, as text: then it is searched and remembered like anything else.

The background model does it when it can see and hear (gemma4:e4b can), so nothing leaves the computer; `reading_model` names another.
The model gets every picture at one small size. A page full of words is therefore cut, where it is emptiest, into pieces it can still read:
on a scanned page that raised the words it got right from 82% to 100% (2026-12-24).
"""
import base64
import io
import math
import os
import re
import tempfile
import time
import wave
from functools import lru_cache

import httpx
import numpy as np
import structlog
from PIL import Image, ImageOps, UnidentifiedImageError

from src.api.config import settings
from src.workers.bg_client_factory import bg_timeout, get_bg_client, get_bg_model_name, local_model_call
from src.workers.bg_native_transport import use_native
from src.workers.completion_text import complete_text

logger = structlog.get_logger("ice.ingestion.media")

PICTURES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".avif"}
SOUNDS = {".mp3", ".wav", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".aac", ".wma", ".aiff", ".weba"}
VIDEOS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".3gp"}
PIECE = 1000 * 700                               # pixels of a page the reading model still sees sharply at its own size
RATE = 16_000                                    # samples a second, as speech models hear
SPOKEN_PART = 300                                # seconds of sound in one request: short enough to stop for the person and go on later


class CannotRead(ValueError):
    """Said to the person: why this file gave no text."""


# ── who reads ───────────────────────────────────────────────────────────────
@lru_cache(maxsize=64)
def _abilities(url: str, model: str, _minute: int) -> frozenset:
    got = httpx.post(f"{url.rstrip('/')}/api/show", json={"model": model}, timeout=10)
    return frozenset(got.json().get("capabilities") or ()) if got.status_code == 200 else frozenset()


def abilities(model: str, url: str = "") -> frozenset:
    """What a model on an Ollama can do besides text: `vision`, `audio`. Asked again after five minutes, as models are exchanged."""
    try:
        return _abilities(url or settings.ollama_base_url, model, int(time.time() // 300))
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("model_abilities_unknown", model=model, error_type=type(exc).__name__)
        return frozenset()


def reader(ability: str) -> str:
    """The model that reads what is not text: the one named in the settings, the background model, or the answering one, whichever can."""
    named = [m for m in (settings.reading_model, get_bg_model_name(), settings.answer_model) if m]
    for model in named:
        if ability in abilities(model) or (model == named[0] and not use_native()):
            return model
    what = "see pictures" if ability == "vision" else "hear sound"
    raise CannotRead(f"None of ICE's models can {what} ({', '.join(named)}). gemma4:e4b can: name it as reading_model in the settings.")


def _ask(prompt: str, picture: Image.Image, room: int) -> str:
    done = get_bg_client().chat.completions.create(
        model=reader("vision"), temperature=0.0, max_tokens=room, timeout=bg_timeout(room),
        messages=[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": data_url(packed(picture))}}]}])
    choice = done.choices[0]
    if choice.finish_reason == "length" and (choice.message.content or "").strip():
        logger.warning("part_of_a_picture_not_read", reason="the model filled its room", tokens=room)
        return _whole_letters(_without_loops(choice.message.content.strip()))
    return _whole_letters(complete_text(done).strip())


# ── pictures ────────────────────────────────────────────────────────────────
def open_picture(data) -> Image.Image:
    """The picture as a person sees it: turned the right way, first frame, on white where it is see-through."""
    try:
        picture = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data)
        picture.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise CannotRead("That picture cannot be opened. ICE reads PNG, JPEG, WebP, GIF, BMP, TIFF and AVIF.") from exc
    picture = ImageOps.exif_transpose(picture)
    if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
        picture = picture.convert("RGBA")
        picture = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture)
    return picture.convert("RGB")


def packed(picture: Image.Image, side: int | None = None) -> bytes:
    """As JPEG, no longer than *side* pixels. A copy: what the camera wrote into the file (where it was taken) is not kept."""
    side = side or settings.picture_side
    if max(picture.size) > side:
        picture = picture.copy()
        picture.thumbnail((side, side), Image.LANCZOS)
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=88)
    return out.getvalue()


def data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def _busy(picture: Image.Image) -> np.ndarray:
    """How much changes from one pixel to the next: high at letters, nothing on empty paper."""
    grey = np.asarray(picture.convert("L"), dtype=np.float32)
    return np.abs(np.diff(grey, axis=1, append=grey[:, -1:]))


def _calm(busy: np.ndarray) -> np.ndarray:
    wide = max(3, len(busy) // 400)
    return np.convolve(busy, np.ones(wide) / wide, "same")


def _cuts(busy: np.ndarray, count: int) -> list[int]:
    """Where to cut a length into so many parts: near each even step, at the emptiest place, so through no word."""
    calm, step, out = _calm(busy), len(busy) / count, [0]
    for n in range(1, count):
        low, high = int((n - 0.2) * step), int((n + 0.2) * step)
        out.append(low + int(calm[low:high].argmin()))
    return [*out, len(busy)]


def _columns(across: np.ndarray) -> list[int]:
    """The edges of a screenshot's panels or a page's columns: where a band without letters, wider than any space between words, runs from top to bottom."""
    size, empty = len(across), across < 0.12 * across.mean()
    steps = np.flatnonzero(np.diff(np.concatenate([[False], empty, [False]]).astype(int)))
    bands = sorted(((end - start, (start + end) // 2) for start, end in zip(steps[::2], steps[1::2]) if end - start >= 0.01 * size), reverse=True)
    edges = [0, size]
    for _, middle in bands:
        if len(edges) < 5 and all(abs(middle - e) >= 0.15 * size for e in edges):
            edges.append(int(middle))
    return sorted(edges)


def pieces(picture: Image.Image) -> list[Image.Image]:
    """A page or a screenshot in pieces small enough to be read sharply, in reading order. Panels and columns are parted first."""
    busy = _busy(picture)
    used = np.flatnonzero(busy.max(axis=1) > 60)
    if len(used):                                # empty paper above and below only costs sharpness
        top, end = max(0, int(used[0]) - 20), min(picture.height, int(used[-1]) + 20)
        picture, busy = picture.crop((0, top, picture.width, end)), busy[top:end]
    out = []
    columns = _columns(busy.mean(axis=0)) if picture.width > 1200 else [0, picture.width]
    for left, right in zip(columns, columns[1:]):
        scale = min(1.0, 1000 / (right - left))  # what is left of its sharpness when it is as wide as the model sees
        rows = min(6, max(1, math.ceil((right - left) * scale * picture.height * scale / PIECE)))
        edges = _cuts(busy[:, left:right].mean(axis=1), rows)
        out += [picture.crop((left, top, right, end)) for top, end in zip(edges, edges[1:])]
    return out


def _whole_letters(text: str) -> str:
    """A rare letter or symbol comes out of the model as its bytes, <0xE2><0x8C><0xAB>."""
    return re.sub(r"(?:<0x[0-9A-F]{2}>)+", lambda m: bytes.fromhex(re.sub(r"<0x|>", "", m[0])).decode("utf-8", "ignore"), text)


def _without_loops(text: str) -> str:
    """A model can lose itself in a table or a pattern and write the same thing until its room is used up: what came before is kept."""
    lines, seen = [], {}
    for line in text.splitlines():
        seen[line] = seen.get(line, 0) + 1
        if len(line.strip()) > 2 and seen[line] > 6:
            break
        lines.append(line)
    return "\n".join([*lines, "(the rest of this part could not be read)"])


def words_on(picture: Image.Image) -> str:
    """Every word on a page or a screenshot, in reading order."""
    said = [_ask("Write out all the text in this picture exactly as it stands, in reading order, also small or grey text and the labels of buttons. Only words that are printed in it: no descriptions, no icons. If there is no text at all, write NO TEXT.", piece, 1500)
            for piece in pieces(picture)]
    return "\n".join(s for s in said if "NO TEXT" not in s[:12]).strip()


def describe(picture: Image.Image) -> str:
    """What a picture shows, for someone who cannot see it, and all its words."""
    shows = _ask("Someone who cannot see this picture will need to find it again and answer questions about it. Say what kind of picture it is, what is in it and where, with "
                 "colours, numbers, and names as written. Two to six plain sentences. Only what is there: do not guess who a person is or what happened.", picture, 500)
    text = words_on(picture)
    return shows + (f"\nText in it:\n{text}" if text else "")


# ── sound and video ─────────────────────────────────────────────────────────
def clock(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 3600}:{whole // 60 % 60:02}:{whole % 60:02}" if whole >= 3600 else f"{whole // 60}:{whole % 60:02}"


def _open(path: str):
    import av
    try:
        return av.open(path)
    except (av.FFmpegError, OSError) as exc:
        raise CannotRead("That recording cannot be opened: the file is damaged or of a kind ICE does not know.") from exc


def length(path: str) -> float:
    """Seconds of a recording."""
    with _open(path) as box:
        if box.duration:
            return box.duration / 1_000_000
        stream = next(iter(box.streams.audio or box.streams.video), None)
        return float(stream.duration * stream.time_base) if stream is not None and stream.duration else 0.0


def _sound(path: str, start: float, seconds: float) -> np.ndarray:
    """A stretch of a recording as plain samples; empty when it has no sound there."""
    import av
    out, wanted = [], int(seconds * RATE)
    with _open(path) as box:
        if not box.streams.audio:
            return np.zeros(0, np.int16)
        stream, change = box.streams.audio[0], av.AudioResampler(format="s16", layout="mono", rate=RATE)
        if start:
            box.seek(int(start * 1_000_000))
        have = 0
        for frame in box.decode(stream):
            at = frame.time or 0.0
            for piece in change.resample(frame):
                samples = piece.to_ndarray().reshape(-1)
                early = int((start - at) * RATE)
                samples = samples[early:] if early > 0 else samples
                out.append(samples)
                have += len(samples)
            if have >= wanted:
                break
    return np.concatenate(out)[:wanted] if out else np.zeros(0, np.int16)


def _heard(samples: np.ndarray) -> list[dict]:
    """What is said in it: [{start, text}]. Silence is not sent: a model asked to write down silence makes something up."""
    if len(samples) < RATE // 2 or np.abs(samples.astype(np.int32)).max() < 200:
        return []
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(samples.astype("<i2").tobytes())
    model = reader("audio")
    base = settings.ollama_base_url.rstrip("/")
    with local_model_call(model):
        got = httpx.post(f"{base}/v1/audio/transcriptions", data={"model": model, "response_format": "verbose_json"},
                         files={"file": ("sound.wav", out.getvalue(), "audio/wav")}, timeout=60 + len(samples) / RATE)
    if got.status_code != 200:
        raise RuntimeError(f"the sound could not be read ({got.status_code}): {got.text[:200]}")
    said = got.json()
    return [dict(start=float(s.get("start") or 0), text=s["text"].strip()) for s in said.get("segments") or [dict(start=0, text=said.get("text") or "")] if (s.get("text") or "").strip()]


def spoken(path: str, start: float = 0.0, seconds: float = SPOKEN_PART) -> list[dict]:
    """What is said between two moments of a recording, with the time of each stretch."""
    return [dict(start=start + s["start"], text=s["text"]) for s in _heard(_sound(path, start, seconds))]


def stills(path: str, start: float = 0.0, seconds: float = SPOKEN_PART) -> list[tuple[float, Image.Image]]:
    """Pictures of a video, one for each time what is seen changes; never closer than the settings say."""
    out, last = [], None
    with _open(path) as box:
        if not box.streams.video:
            return []
        stream = box.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"   # whole pictures only: a video keeps one every few seconds and at each cut
        if start:
            box.seek(int(start * 1_000_000))
        for frame in box.decode(stream):
            at = float(frame.time or 0.0)
            if at < start or (out and at - out[-1][0] < settings.video_still_seconds):
                continue
            if at >= start + seconds:
                break
            small = np.asarray(frame.to_image().convert("L").resize((32, 32)), dtype=np.float32)
            if small.std() > 4 and (last is None or np.abs(small - last).mean() > 8):      # an empty screen shows nothing
                out.append((at, frame.to_image()))
                last = small
    return out


def with_file(data: bytes, ending: str, work):
    """Run *work* on a file holding *data*."""
    with tempfile.NamedTemporaryFile(suffix=ending, delete=False) as file:
        file.write(data)
    try:
        return work(file.name)
    finally:
        os.unlink(file.name)


def as_said(parts: list[dict]) -> str:
    return "\n".join(f"[{clock(p['start'])}] {p['text']}" for p in parts)
