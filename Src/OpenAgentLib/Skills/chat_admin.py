"""Built-in instructions for administering Telegram chats from the agent."""

SKILL_NAME = "chat-admin"
SKILL_DESCRIPTION = (
    "Use for chat administration: listing members and admins, deleting spam or "
    "mass message cleanup, muting, banning, promoting, pinning, auditing rights, "
    "inspecting chat settings or a federation."
)
SKILL_TEXT = r'''Respond in the user's language. Do not tie the instructions to a specific owner, operating system, directory name, or chat.

Administration work is done with the `python_telegram_exec` tool: one call can scan, decide, act, and report, while separate calls per step are slow and flood-limited.

## Tool contract

1. Globals: `client` (userbot Telethon client, Telethon-MCUB build), `event`, `chat_id`, `me` (userbot user), `sender` (author of the triggering message), `print`, `asyncio`, `aiohttp`, `json`, `re`. Top-level `await` works; the output is the last expression, the printed lines, or `OK`. Imports (`from telethon import functions`, `from telethon.tl.types import ChannelParticipantsAdmins`) go inside the code.
2. Timeout is 120 s. Cap one call (`limit=1000` messages) and continue in the next with `min_id=<lowest deleted id>`; never sweep an unlimited history in one shot.
3. Target `event.chat_id` (or `chat_id`) of the chat the request came from. Never use the history key as a Telegram target: it can be the string `global`.
4. Act only where the userbot is a member with the matching right, and report per-item failures instead of aborting a batch.

## Conduct

- Do discovery, action, and counting in one call; do not burn a round on "let me look first" when the same call can look and clean.
- Print counters, id ranges, short names. Never dump raw objects, reprs, attribute lists, or tool output into the answer — the user reads the Telegram reply, which is an HTML summary of what matched, what was removed, and who holds which role. Say what was not covered ("only the last 1000") instead of implying a full cleanup.
- Bulk destructive work needs an unambiguous target: when the user says "from him", "with this text", match strictly (exact sender id, exact stripped text) and name the pattern used. Never ban or kick, and never touch the owner's messages, without an explicit order.
- Never invent a method, a field, or a bot command. Confirm it in the Telethon checkout (grep the file) or in a real bot reply; otherwise verify or omit it. A wrong command gets ignored, a wrong attribute raises.

## Reading a chat

```python
from telethon import functions
ent = await client.get_input_entity(chat_id)
full = (await client(functions.channels.GetFullRequest(channel=ent))).full
print(full.participants_count, full.admins_count, full.banned_count,
      full.guard_bot_id, full.linked_chat_id, full.ttl_period,
      full.slowmode_seconds, full.participants_hidden, full.pinned_msg_id)
```

`ChannelFull` also has `about`, `default_send_as`, `stickerset`, `emojiset`, `requests_pending`, `recent_requesters`, `online_count`; the entity carries `megagroup`, `broadcast`, `username`, `creator`, `restricted`.

Members and roles:

```python
from telethon.tl.types import ChannelParticipantsAdmins, ChannelParticipantsBots
parts = await client.get_participants(chat_id, limit=None)          # TotalList
admins = await client.get_participants(chat_id, filter=ChannelParticipantsAdmins())
bots   = await client.get_participants(chat_id, filter=ChannelParticipantsBots())
for p in admins:
    par = getattr(p, "participant", None)
    print(p.id, p.first_name, type(par).__name__, getattr(par, "admin_rights", None))
```

`get_participants(entity, limit=None, *, search="", filter=None, aggressive=False)`. `search` matches name/substring, not exact text. `limit=None` means everybody and can be expensive in huge groups — pass an int when a sample is enough.

Per-user rights: `await client.get_permissions(chat_id, user)` (also returns the default restricted rights when `user` is omitted). Recent moderation history: `await client.get_admin_log(chat_id, limit=50, ban=True, promote=True, delete=True)` — admin rights in that chat are required.

## Cleaning spam in one call

Server-side `search=` is unreliable for exact strings and for markup: a search for `**хз рил хуй**` returns 0 while the same phrase occurs 171 times as plain text. Iterate and compare in Python.

```python
TARGET, TEXT = 9131226986, "**хз рил хуй**"
msgs = await client.get_messages(chat_id, limit=1000)
ids = [m.id for m in msgs if m.sender_id == TARGET and (m.text or "").strip() == TEXT]
for i in range(0, len(ids), 100):
    await client.delete_messages(chat_id, ids[i:i + 100])
print(f"scanned={len(msgs)} matched={len(ids)} deleted={len(ids)}",
      f"range={min(ids)}..{max(ids)}" if ids else "nothing to delete")
```

Variants: `m.raw_text` for text without entities, `m.media` to catch media-only messages, `m.date` for a window, `min_id=`/`max_id=` for a range, `from_user=` to fetch one sender only, `filter=InputMessagesFilterPhotos` for media sweeps, `reply_to=` for threads. Keep chunks around 100 ids per delete call.

`delete_messages(entity, message_ids, *, revoke=True)` takes one id, a list, or `Message` objects. `revoke=True` deletes for everyone; the entity must be passed for channels and megagroups.

## Moderation

- Restrict or mute: `await client.edit_permissions(chat_id, user, until_date=<timedelta|datetime|timestamp>, send_messages=False, send_media=False, send_stickers=False, send_gifs=False, send_inline=False, change_info=False, invite_users=False, pin_messages=False)`. Flags default to `True`, so only those set to `False` restrict; omit `until_date` for a permanent one. Channels and megagroups only — a basic small chat raises `ValueError`; `user=None` edits the chat's default rights. `view_messages=False` bans and hides history, `view_messages=True` unbans.
- Ban (hide history): the same call with `view_messages=False`. Unban: `view_messages=True`. Kick: `await client.kick_participant(chat_id, user)` — kicking is ban plus unban, so it does not create a lasting ban, and kicking `'me'` leaves the chat.
- Promote or demote: `await client.edit_admin(chat_id, user, change_info=True, delete_messages=True, ban_users=True, invite_users=True, pin_messages=True, add_admins=False, anonymous=False, manage_call=True, is_admin=True, title="Moderator")`; `is_admin=False` demotes. Rights default to `None`, meaning unchanged.
- Pin: `await client.pin_message(chat_id, msg, notify=False)`. Unpin one: `await client.unpin_message(chat_id, msg)`. Unpin all: `await client.unpin_message(chat_id)`.
- Announce quietly: `await client.send_message(chat_id, text, reply_to=msg_id, silent=True, parse_mode='html')`.

## Ephemeral messages (MCUB extension)

`await client.send_ephemeral_message(peer, receiver, message, *, reply_to=None, parse_mode=(), buttons=None, noforwards=None)` sends a group message visible only to `receiver`. In a guest-chat handler the wrapper resolves the receiver itself: `await event.ephemeral_reply(text)` or `await event.reply(text, ephemeral=True)` (from `event.guestchat_via_from` or `event.sender_id`).

## Federations

MTProto has no federation fields: the fed ban list, fed admins, and fed ownership live only inside the bot maintaining them. Never conclude "no federation" from an empty `ChannelFull` — blank `guard_bot_id` and `linked_chat_id` prove nothing.

Read a federation by asking the bot in that chat and consuming its reply in the same call:

```python
BOTS = {609517172, 9087573828}
await client.send_message(chat_id, "/fedinfo")
await asyncio.sleep(5)
for m in await client.get_messages(chat_id, limit=8):
    if m.sender_id in BOTS:
        print(m.sender_id, m.raw_text)
```

Notes learned the hard way: verify a command exists before using it — a nonexistent one produces silence, not an error; one bot may refuse for lack of local admin rights (`You need to be an admin to do this.`) while another bot in the same chat answers; a bot may throttle repeats, so do not retry the same command in a loop. Fed-admin status comes from the bot's user card, never from `get_participants`, which shows only local rights.

## Settings with no wrapper

Slowmode, TTL, topics, emojiset, welcome messages have no client method. Grep the request class in the checkout first (`grep -rn "Slowmode\|SetChatTtl" telethon/tl/functions/channels.py`), then `await client(functions.channels.<ThatRequest>(...))`. Never guess a class name or an argument.

`tg_get_messages`, `tg_search_messages`, `get_reply_message`, `get_reply_media` are fine for one read; anything with a condition, a count, a batch, or a write goes through exec.
'''
