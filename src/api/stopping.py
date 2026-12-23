"""Stopping an answer half way: by asking (`POST /chats/{id}/stop`), or by the app closing the connection.

What the person wrote, and as much of the answer as was written, is kept as an exchange like any other: a chat goes on from what was said in it.
"""
import asyncio
import uuid
import weakref

_running: "weakref.WeakValueDictionary[uuid.UUID, asyncio.Event]" = weakref.WeakValueDictionary()


def answering(chat_id: uuid.UUID) -> asyncio.Event:
    """Call when an answer begins; the event is set when someone stops it."""
    _running[chat_id] = event = asyncio.Event()
    return event


def finished(chat_id: uuid.UUID, event: asyncio.Event) -> None:
    if _running.get(chat_id) is event:           # a newer answer in the same chat stays stoppable
        del _running[chat_id]


def stop(chat_id: uuid.UUID) -> bool:
    """False when nothing is being answered in this chat."""
    event = _running.get(chat_id)
    if event is None or event.is_set():
        return False
    event.set()
    return True


async def until_stopped(chunks, event: asyncio.Event):
    """The chunks, until the event is set; also while the model is still reading and has sent nothing."""
    stopped = asyncio.ensure_future(event.wait())
    following = None
    try:
        while not event.is_set():
            following = asyncio.ensure_future(anext(chunks, None))
            await asyncio.wait({following, stopped}, return_when=asyncio.FIRST_COMPLETED)
            if not following.done():
                return
            chunk = following.result()
            if chunk is None:
                return
            yield chunk
    finally:
        for task in (following, stopped):        # a cancelled read closes the connection, and the model stops working
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await chunks.aclose()
