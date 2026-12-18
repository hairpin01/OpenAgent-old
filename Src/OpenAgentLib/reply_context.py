"""Resolve a replied-to Telegram message, including guest-query references."""

from __future__ import annotations

from telethon import events, types, utils


async def sender_label(message: types.Message) -> str:
    """Format a Telegram sender on one line."""
    sender = message.sender or await message.get_sender()
    name = " ".join(utils.get_display_name(sender).split())
    if isinstance(sender, (types.User, types.Channel)) and sender.username:
        return f"{name} (@{sender.username})" if name else f"@{sender.username}"
    return name or str(message.sender_id or "unknown")


async def resolve_reply_message(
    event: events.GuestMessage.Event | events.NewMessage.Event | None,
    inline_bot_id: int | None,
) -> types.Message | None:
    """Resolve a reply without feeding the inline bot's output back to it."""
    trigger = getattr(event, "message", None)
    if trigger is None:
        return None

    if getattr(event, "is_query", False):
        header = trigger.reply_to
        if not isinstance(header, types.MessageReplyHeader):
            return None
        peer = header.reply_to_peer_id or trigger.peer_id
        for reply in event.reference_messages:
            if (
                isinstance(reply, types.Message)
                and reply.id == header.reply_to_msg_id
                and reply.peer_id == peer
            ):
                break
        else:
            return None
    else:
        reply = await trigger.get_reply_message()

    if reply is not None and inline_bot_id is not None and reply.sender_id == inline_bot_id:
        return None
    return reply
