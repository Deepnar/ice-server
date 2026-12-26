"""What a chat is called. An app may use its own ids; ICE's are UUIDs, so any other gets a fixed one of its own. One rule for every way in."""
import uuid


def chat_uuid(value) -> uuid.UUID:
    text = str(value).strip()
    try:
        return uuid.UUID(text)
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, f"ice-chat:{text}")
