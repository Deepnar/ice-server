"""When ICE may do its background work: whenever it is quiet, or only in the hours a person chose ("22:00-07:00 Asia/Kolkata")."""
import re
from datetime import datetime, time, timezone
from typing import Optional
from zoneinfo import ZoneInfo

FORM = re.compile(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s+(\S+)\s*")


def read(text: str) -> Optional[tuple[time, time, ZoneInfo]]:
    """None for no chosen hours. ValueError when it cannot be read: a mistake must not quietly mean 'always'."""
    if not text.strip():
        return None
    found = FORM.fullmatch(text)
    if not found:
        raise ValueError("Write the hours like 22:00-07:00 Asia/Kolkata, or leave it empty.")
    h1, m1, h2, m2, zone = found.groups()
    start, end = time(int(h1), int(m1)), time(int(h2), int(m2))
    if start == end:
        raise ValueError("The first and the last hour are the same.")
    try:
        return start, end, ZoneInfo(zone)
    except Exception:
        raise ValueError(f"There is no time zone {zone!r}. Use one like Asia/Kolkata.") from None


def open_now(text: str, now: Optional[datetime] = None) -> bool:
    chosen = read(text)
    if chosen is None:
        return True
    start, end, zone = chosen
    at = (now or datetime.now(timezone.utc)).astimezone(zone).time()
    return start <= at < end if start < end else at >= start or at < end
