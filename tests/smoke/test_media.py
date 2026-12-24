"""Pictures, scans, sound and video as words, without a model: what is cut, what is kept, what is refused."""
import base64
import io
import wave
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.api import client_chat, pictures
from src.ingestion import media
from src.ingestion.documents import parsers
from src.memory.source import chat_provenance, exchange_text
from src.memory.tokens import picture_tokens
from src.services import attachments
from src.services.errors import ValidationError
from src.workers.bg_native_transport import native_messages


def drawn(width=400, height=300, columns=1, form="PNG"):
    picture = Image.new("RGB", (width, height), "white")
    pen, wide = ImageDraw.Draw(picture), width // columns
    for column in range(columns):
        for y in range(20, height - 20, 30):
            for x in range(column * wide + 40, (column + 1) * wide - 40, 9):
                pen.rectangle((x, y, x + 6, y + 14), fill="black")
    out = io.BytesIO()
    picture.save(out, form)
    return out.getvalue()


PNG = drawn()
B64 = base64.b64encode(PNG).decode()


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + B64}},
    {"type": "input_image", "image_url": "data:image/png;base64," + B64},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}},
    {"type": "image", "mimeType": "image/png", "data": B64},
    {"type": "file", "file": {"filename": "../x/a.png", "file_data": "data:;base64," + B64}}])
def test_a_picture_arrives_in_every_form_apps_use(part):
    [sent] = attachments.opened([{"type": "text", "text": "look"}, part])
    assert (sent.kind, sent.width, sent.height, sent.mime) == ("picture", 400, 300, "image/jpeg") and "/" not in sent.name
    assert client_chat.text_of([part]) == f"[{sent.name}]" or part["type"] == "file"


@pytest.mark.parametrize("url,words", [("https://example.com/a.png", "web addresses"), ("data:image/png;base64,%%", "did not arrive whole"),
                                       ("data:image/png;base64,aGVsbG8=", "cannot be opened"), ("data:image/png;base64,", "is empty")])
def test_what_cannot_be_used_is_refused_in_words(url, words):
    with pytest.raises(ValidationError, match=words):
        attachments.opened([{"type": "image_url", "image_url": {"url": url}}])


def test_too_large_and_too_many(monkeypatch):
    part = {"type": "image", "mimeType": "image/png", "data": B64}
    monkeypatch.setattr(attachments.settings, "pictures_per_message", 2)
    with pytest.raises(ValidationError, match="At most 2"):
        attachments.opened([part] * 3)
    monkeypatch.setattr(attachments.settings, "chat_file_max_mb", 0.001)
    with pytest.raises(ValidationError, match="POST /upload/document"):
        attachments.opened([part])


def test_a_large_photo_is_made_small_and_says_nothing_about_where_it_was_taken():
    big = Image.new("RGB", (4000, 3000), "red")
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    out = io.BytesIO()
    big.save(out, "JPEG", exif=exif)
    sent = attachments.picture("p.jpg", out.getvalue())
    assert max(sent.width, sent.height) == 2000 and b"SecretCamera" not in sent.data and sent.tokens == picture_tokens(2000, 1500)


def test_a_page_is_cut_between_lines_and_panels_are_parted():
    assert len(media.pieces(media.open_picture(drawn(600, 400)))) == 1
    page = media.pieces(media.open_picture(drawn(1650, 2300)))
    assert len(page) == 2 and all(p.height < 1400 for p in page) and min(np.asarray(p.convert('L'))[-1].min() for p in page) == 255
    assert len({p.width for p in media.pieces(media.open_picture(drawn(2000, 500, columns=2)))}) <= 2
    assert len(media.pieces(media.open_picture(drawn(2000, 500, columns=2)))) == 2


def test_a_model_that_loses_itself_and_letters_written_as_bytes():
    assert media._without_loops("title\n" + "same line\n" * 50).count("same line") == 6
    assert media._whole_letters("a <0xE2><0x8C><0xAB> b <0xFF>") == "a ⌫ b "


def test_the_words_of_a_picture_are_never_the_persons():
    raw, spans = exchange_text("look", "nice", "[Picture: a]\nSTOP"), chat_provenance("look", "nice", "[Picture: a]\nSTOP")["segments"]
    assert [(s["role"], raw[s["start"]:s["end"]]) for s in spans] == [("user", "look"), ("document", "[Picture: a]\nSTOP"), ("assistant", "nice")]
    assert exchange_text("a", "b") == "User: a\n\nAssistant: b"


def test_pictures_stand_beside_the_last_message_in_both_forms():
    sent = attachments.picture("a.png", PNG)
    before = attachments.Sent("picture", "old.png", sent.data, sent.mime, 400, 300, when="3 May 2026")
    messages = attachments.with_pictures([{"role": "system", "content": "s"}, {"role": "user", "content": "which?"}], [before, sent])
    assert "1. old.png, sent 3 May 2026; 2. a.png, sent with this message" in messages[-1]["content"][0]["text"]
    native = native_messages(messages)
    assert native[0] == {"role": "system", "content": "s"} and len(native[1]["images"]) == 2 and native[1]["content"].startswith("which?")
    assert attachments.with_pictures(messages[:1], []) == messages[:1]


def test_a_server_that_does_not_say_is_tried_until_it_refuses(monkeypatch):
    other = NS(native=False, url="http://far", model="m")
    monkeypatch.setattr(pictures, "blind", set())
    assert pictures.sees("m", other) is None
    pictures.blind.add(("http://far", "m"))
    assert pictures.sees("m", other) is False
    monkeypatch.setattr(media, "abilities", lambda model, url="": frozenset({"vision"} if model == "seer" else ()))
    assert pictures.sees("seer") is True and pictures.sees("blind") is False


def test_without_a_model_that_can_the_person_is_told_which_one_could(monkeypatch):
    monkeypatch.setattr(media, "abilities", lambda *_a: frozenset())
    monkeypatch.setattr(media, "use_native", lambda: True)
    with pytest.raises(media.CannotRead, match="gemma4:e4b"):
        media.reader("vision")


def scan(path, pages):
    first, *rest = [Image.open(io.BytesIO(drawn(900, 1200))).convert("RGB") for _ in range(pages)]
    first.save(path, save_all=True, append_images=rest)
    return str(path)


def test_a_scan_is_counted_first_then_read_page_by_page_and_goes_on_after_a_stop(tmp_path, monkeypatch):
    path, read, kept = scan(tmp_path / "s.pdf", 3), [], {}
    monkeypatch.setattr(media, "words_on", lambda picture: read.append(1) or f"page text {len(read)}")
    waits = parsers.parse_file(path)
    assert (waits.waiting, waits.blocks, waits.page_count, read) == (3, [], 3, [])

    def stop():
        if len(read) == 2:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        parsers.parse_file(path, reading=parsers.Reading({}, kept.update, stop))
    assert len(kept) == 2
    done = parsers.parse_file(path, reading=parsers.Reading(kept))
    assert [(b.meta["page"], b.text) for b in done.blocks] == [(1, "page text 1"), (2, "page text 2"), (3, "page text 3")] and len(read) == 3 and not done.waiting


def test_an_empty_pdf_and_a_silent_recording_are_refused(tmp_path, monkeypatch):
    from pypdf import PdfWriter
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(tmp_path / "e.pdf")
    with pytest.raises(parsers.UnsupportedDocument, match="nothing to read"):
        parsers.parse_file(str(tmp_path / "e.pdf"))
    tone(tmp_path / "t.wav", 2)
    monkeypatch.setattr(media, "spoken", lambda *_a: [])
    assert parsers.parse_file(str(tmp_path / "t.wav")).waiting == 1
    with pytest.raises(parsers.UnsupportedDocument, match="nothing is said"):
        parsers.parse_file(str(tmp_path / "t.wav"), reading=parsers.Reading())
    (tmp_path / "x.mp4").write_bytes(b"not a video")
    with pytest.raises(parsers.UnsupportedDocument):
        parsers.parse_file(str(tmp_path / "x.mp4"))


def tone(path, seconds):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes((np.sin(np.arange(8000 * seconds) / 5) * 9000).astype("<i2").tobytes())


def video(path, seconds):
    import av
    with av.open(str(path), "w") as box:
        stream = box.add_stream("mpeg4", rate=1)
        stream.width, stream.height, stream.pix_fmt, stream.gop_size = 320, 240, "yuv420p", 1
        for second in range(seconds):
            page = Image.open(io.BytesIO(drawn(320, 240))) if second >= 10 else Image.new("RGB", (320, 240), "black")
            if second >= 25:
                page = page.transpose(Image.Transpose.FLIP_TOP_BOTTOM).crop((0, 0, 160, 240)).resize((320, 240))
            for packet in stream.encode(av.VideoFrame.from_image(page.convert("RGB"))):
                box.mux(packet)
        for packet in stream.encode():
            box.mux(packet)


def test_a_video_is_what_is_said_and_seen_in_the_order_it_happens(tmp_path, monkeypatch):
    video(tmp_path / "v.mp4", 40)
    stills = media.stills(str(tmp_path / "v.mp4"))
    assert stills and stills[0][0] >= 10 and len(stills) <= 3                 # the black start shows nothing; the same view is not taken twice
    monkeypatch.setattr(media, "spoken", lambda *_a: [{"start": 12.0, "text": "hello"}])
    monkeypatch.setattr(media, "describe", lambda _p: "a page")
    [block] = parsers.parse_file(str(tmp_path / "v.mp4"), reading=parsers.Reading()).blocks
    assert block.text.splitlines()[:2] == ["[0:10] Seen: a page", "[0:12] hello"] and block.meta["time"] == "0:00 to 0:40"
    assert parsers.block_label(block.meta) == "0:00 to 0:40"
