"""Gemini chats from Google Takeout ("My Activity", Gemini Apps), as the web page Google gives by default or as JSON.

Google exports a list of single exchanges, newest first, without saying which chat each belonged to. Exchanges closer together than
`session_gap_minutes` are taken as one chat: two chats held at the same time come out as one.
"""
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog
from bs4 import BeautifulSoup, NavigableString
from dateutil import parser as dates

from src.api.config import settings

logger = structlog.get_logger("ice.ingestion.gemini")

ENTRY = '<div class="outer-cell'
CLOCK = re.compile(r"\d{1,2}[:.]\d{2}[:.]\d{2}")
HOURS = {"UTC": 0, "GMT": 0, "WET": 0, "BST": 1, "WEST": 1, "CET": 1, "CEST": 2, "EET": 2, "EEST": 3, "MSK": 3, "IST": 5.5, "SGT": 8, "HKT": 8, "AWST": 8,
         "JST": 9, "KST": 9, "AEST": 10, "AEDT": 11, "NZST": 12, "NZDT": 13, "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8,
         "PDT": -7, "AKST": -9, "AKDT": -8, "HST": -10}      # the page names zones by letters; IST is taken as India


def is_page(text: str) -> bool:
    return ENTRY in text and "Gemini" in text[text.index(ENTRY):][:2000]


def is_list(data) -> bool:
    return isinstance(data, list) and any(_about_gemini(e) for e in data[:50])


def _about_gemini(entry) -> bool:
    return isinstance(entry, dict) and "time" in entry and "title" in entry and "Gemini" in f"{entry.get('header')} {entry.get('products')}"


def _when(text: str) -> Optional[datetime]:
    # "GMT+2" is two hours ahead; dateutil reads it the POSIX way, two behind. "+2" alone it reads as meant.
    text = re.sub(r"(?:GMT|UTC)\s*([+-]\d)", r"\1", " ".join(text.split()))
    # A month in digits is not guessed at: 03/04 is March to some and April to others.
    if len(text) > 60 or not CLOCK.search(text) or not re.search(r"[^\W\d_]{3}.*\d{4}", CLOCK.sub("", text)):
        return None
    try:
        at = dates.parse(text, tzinfos=lambda name, offset: offset if offset is not None else round(HOURS.get(name, 0) * 3600))
    except (ValueError, OverflowError):
        return None
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def markdown(html: str) -> str:
    """The answer as it was written: Gemini's headings, lists, code and tables, back from the page."""
    def inside(node, depth=0) -> str:
        return "".join(str(c) if isinstance(c, NavigableString) else one(c, depth) for c in node.children)

    def one(tag, depth) -> str:
        name = tag.name
        if name == "pre":
            language = next((c[9:] for c in (tag.code or tag).get("class") or [] if c.startswith("language-")), "")
            return f"\n\n```{language}\n{tag.get_text().strip(chr(10))}\n```\n\n"
        if name == "br":
            return "\n"
        if name == "hr":
            return "\n\n---\n\n"
        if name in ("ul", "ol"):
            rows = []
            for n, item in enumerate(tag.find_all("li", recursive=False), int(tag.get("start") or 1) if name == "ol" else 1):
                rows.append("  " * depth + (f"{n}. " if name == "ol" else "- ") + inside(item, depth + 1).strip())
            return "\n" + "\n".join(rows) + ("\n" if depth else "\n\n")
        if name == "table":
            rows = [[" ".join(inside(c).split()) for c in row.find_all(["td", "th"])] for row in tag.find_all("tr")]
            lines = [f"| {' | '.join(r)} |" for r in rows if r]
            return "\n\n" + "\n".join(lines[:1] + ["|" + "---|" * len(rows[0])] + lines[1:]) + "\n\n" if lines else ""
        text = inside(tag, depth)
        if not text.strip():
            return text
        if re.fullmatch("h[1-6]", name):
            return f"\n\n{'#' * int(name[1])} {text.strip()}\n\n"
        if name in ("p", "div"):
            return f"\n\n{text.strip()}\n\n" if not depth else f"{text.strip()}\n"
        if name == "blockquote":
            return "\n\n" + "\n".join(f"> {line}".rstrip() for line in tidy(text).split("\n")) + "\n\n"
        if name == "a" and (tag.get("href") or "").startswith("http") and tag["href"] != text:
            return f"[{text}]({tag['href']})"
        mark = {"strong": "**", "b": "**", "em": "*", "i": "*", "code": "`"}.get(name, "")
        return f"{mark}{text}{mark}"

    def tidy(text: str) -> str:
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    return tidy(inside(BeautifulSoup(html, "html.parser")))


def _from_page(text: str) -> list:
    out = []
    for cell in text.split(ENTRY)[1:]:
        if "Gemini" not in cell[:600] or 'body-1">' not in cell:
            continue
        main = cell.split('body-1">', 1)[1].split('<div class="content-cell', 1)[0]
        main = main.rsplit("</div>", 1)[0]
        parts = main.split("<br>")          # the prompt, the names of files sent with it, the time, the answer
        plain = [BeautifulSoup(p, "html.parser").get_text().replace("\xa0", " ").strip() for p in parts[:40]]
        at = next((i for i in range(1, len(plain)) if _when(plain[i])), None)
        if at is None:
            out.append((plain[0], [], None, ""))
        else:
            out.append((plain[0], [p.removeprefix("-").strip() for p in plain[1:at] if p.startswith("-")], _when(plain[at]), "<br>".join(parts[at + 1:])))
    return out


def _from_list(data: list) -> list:
    from src.ingestion.formats import _parse_ts
    return [(e["title"].replace("\xa0", " "), [str(f) for f in e.get("attachedFiles") or []], _parse_ts(e["time"]),
             "".join(i.get("html", "") for i in e.get("safeHtmlItem") or [] if isinstance(i, dict))) for e in data if _about_gemini(e)]


def parse(source) -> list:
    """`source` is the page's text or the JSON's list."""
    from src.ingestion.formats import NormalizedConversation, NormalizedTurn
    entries = _from_page(source) if isinstance(source, str) else _from_list(source)
    undated = sum(1 for _, _, at, _ in entries if at is None)
    if undated:
        if undated > len(entries) / 2:
            raise ValueError("The times in this Gemini export cannot be read. In Google Takeout, under My Activity, choose the format JSON "
                             "and Gemini Apps, and send that file.")
        logger.warning("gemini_entries_without_a_time_left_out", count=undated, of=len(entries))
    # "Prompted" is Google's word in an English export; what it notes otherwise ("Cleared…", "Created a canvas…") is no exchange.
    english = sum(1 for prompt, *_ in entries if prompt.startswith("Prompted ")) > len(entries) / 2
    kept = []
    for prompt, files, at, answer in reversed(entries):
        if at is None or (english and not prompt.startswith("Prompted ")):
            continue
        prompt = prompt.removeprefix("Prompted ").strip() if english else prompt.strip()
        if files:
            prompt += "\n\n[Files sent: " + ", ".join(files) + "]"
        if prompt:
            kept.append((at, prompt, markdown(answer)))
    kept.sort(key=lambda e: e[0])

    chats, last = [], None
    for at, prompt, answer in kept:
        if last is None or at - last > timedelta(minutes=settings.session_gap_minutes):
            chats.append(NormalizedConversation(provider="gemini", source_id=at.isoformat(), title=" ".join(prompt.split())[:80], created_at=at))
        chat, last = chats[-1], at
        chat.turns.append(NormalizedTurn("user", prompt, at))
        if answer:
            chat.turns.append(NormalizedTurn("assistant", answer, at))
        chat.updated_at = at
    return chats
