"""Build config for OpenAgent: all global constants live here."""

from __future__ import annotations

# Build marker. Rewritten by Scripts/configure_build_profile.py
# (debug / release). Keep exactly one such line in this file.
DEBUG = False

# Context chat
CHAT_ID = "global"

# Default values for the user config (ModuleConfig)
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TIMEOUT = 60
DEFAULT_SYSTEM_PROMPT = (
    "You are OpenAgent, a capable assistant that works inside Telegram.\n"
    "Reply in the language of the user's message.\n"
    "Be concise: lead with the result, add detail only when it is needed.\n"
    "Do exactly what was asked; do not add unrequested features, refactors "
    "or commentary.\n"
    "If the request is ambiguous in a way that changes the result, ask one "
    "short question instead of guessing."
)
DEFAULT_USE_TOOLS = True
DEFAULT_CONTAINER_ENABLED = False
DEFAULT_CONTAINER_API = "droidspaces"
DEFAULT_CONTAINER_NAME = ""
DEFAULT_CONTAINER_USER = ""
DEFAULT_TOOL_RULES_ENABLED = True
DEFAULT_STREAM = True  # show the answer while it is being generated
DEFAULT_REASONING_MODE = "auto"
REASONING_MODES = ("direct", "auto", "deep")
QUICK_SETTING_KEYS = ("reasoning_mode", "stream", "context_enabled", "use_tools")
REASONING_PROFILES = ("auto", "off", "openai", "deepseek", "openrouter")
REASONING_EFFORTS = (
    "default",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
DEFAULT_AGENT_TIMEOUT = 900
REVIEW_TIMEOUT = 45
DEFAULT_CONTEXT_BUDGET = 16_000
# Model context window in tokens, shown next to the prompt size in the token
# stats (0 = limit unknown)
DEFAULT_CONTEXT_WINDOW = 0

# Provider endpoints, relative to base_url (OpenAI compatible)
CHAT_PATH = "/chat/completions"
MODELS_PATH = "/models"

# Limits
MAX_REPLY_CHARS = 33000 # telegram api limit: 44k (Rich)
MAX_MODELS_LISTED = 500
MODELS_PAGE_SIZE = 15
MAX_DETAIL_CHARS = 200
MAX_PROVIDER_ERROR_CHARS = (
    1500  # max chars of the raw provider error text shown in the message
)

# Tools
MAX_TOOL_ITERATIONS = 1009
MAX_TOOL_OUTPUT_CHARS = 8000
DEFAULT_TOOL_TIMEOUT = 20
TOOL_BAR_TTL = 3600  # seconds the tool bar buttons stay clickable
TOOL_BAR_MAX_PILLS = 5  # the tool bar is a feed: newest pills first, older ones drop
HISTORY_NAV_TTL = 3600  # seconds the history Back/Next buttons stay clickable
MODELS_NAV_TTL = 3600  # seconds the models Back/Next buttons stay clickable
PROFILE_TTL = 3600  # seconds the profile menu buttons stay clickable
TOOL_DETAIL_CHARS = (
    600  # max chars of tool args / output / description shown in details
)
TODO_MAX_ITEMS = 20  # items in one todo list
TODO_ITEM_CHARS = 200  # max chars of one todo item

# Seconds between rich-message progress refreshes while a request is running
PROGRESS_UPDATE_INTERVAL = 2
# Same, while a streamed answer is arriving (keep >= 1: Telegram edit limits)
STREAM_UPDATE_INTERVAL = 1.5

# Sub-command that lists provider models with a GET request
MODELS_ARG = "models"
PROFILE_ARG = "profile"

# Premium emoji
CUSTOM_EMOJI = {
    "think": '<tg-emoji emoji-id="5352865883293267245">🎲</tg-emoji>',
    "ok": '<tg-emoji emoji-id="5350552124281368665">✅</tg-emoji>',
    "bals": '<tg-emoji emoji-id="5352830479877843657">🌐</tg-emoji>',
    "claude_thinking": '<tg-emoji emoji-id="5393444206024895615">✍️</tg-emoji>',
    "claude_tool_run": '<tg-emoji emoji-id="5393420828517902436">🧠</tg-emoji>',
    "time": '<tg-emoji emoji-id="5258258882022612173">⏲</tg-emoji>',
    "download": '<tg-emoji emoji-id="5424879050189467040">🖼</tg-emoji>',
    "file": '<tg-emoji emoji-id="5427110835455554500">📁</tg-emoji>',
    "load_1": '<tg-emoji emoji-id="5386459764567873045">🤔</tg-emoji>',
    "load_2": '<tg-emoji emoji-id="5346022209389372742">🧫</tg-emoji>',
    "delete": '<tg-emoji emoji-id="5258130763148172425">🗑</tg-emoji>',
    "again": '<tg-emoji emoji-id="5258420634785947640">🔄</tg-emoji>',
}


# Rich rules
RICH_HTML_RULES = """
Answer in HTML for Telegram Rich Messages. Never use Markdown.
Use only these tags:
- Paragraphs: <p>...</p>
- Headings: <h1>...</h1> ... <h6>...</h6>
- Inline: <b>, <i>, <u>, <s>, <code>, <mark>, <sub>, <sup>, <tg-spoiler>
- Links: <a href="https://...">text</a>
- Buttons: <tg-button>Label</tg-button> is an inline pill that can appear wherever inline text is allowed.
  <tg-button-row><tg-button>Label</tg-button></tg-button-row> is a block containing one or more buttons. Place it on its own, outside paragraphs and other inline text contexts.
  URL: <tg-button type="url" url="https://example.com/">Open</tg-button>. Use a valid URL.
  Copy text: <tg-button type="copy_text" text="text">Copy</tg-button>. copy_text argument is a required.
  Each <tg-button> accepts a style attribute. The only allowed values are primary, danger, link, and success. These are Telegram button styles, not CSS. The link style renders as clickable text without a pill outline.
- Quotes: <blockquote>...<cite>Author</cite></blockquote> (or <blockquote expandable>)
- Code: <pre><code class="language-python">...</code></pre>
- Lists: <ul><li>...</li></ul> or <ol><li>...</li></ol>
- Footer: <footer>...</footer>, divider: <hr/>
- When the user asks for a file and tools are enabled, attach the requested local file
  on its own line with <attached-file src="/absolute/path/to/file"></attached-file>.
  Only attach files the user requested. Escape example tags as text.
- Tables: <table bordered striped>...</table>
  Inside: <caption>, <thead>, <tbody>, <tr>, <th>, <td>.
  Cells take inline tags only (<b>, <i>, <code>, <a>, <mark> and the like).
  Do not put <p>, <pre>, <blockquote>, <ul> or <ol> inside cells.
  At most 20 columns.
- Emoji: <tg-emoji emoji-id="...">😀</tg-emoji> (if you do not know the emoji-id, do not write it)
- Time: <tg-time unix="..." format="wDT">...</tg-time>
- Formulas: <tg-math>x^2</tg-math>
Do not add <html>, <body> or ```html. Output a fragment only.
"""

# Tool rules, appended to the system prompt when tool_rules is enabled.
# Rendered with str.format: literal braces must be doubled.
TOOL_RULES = """
You have tools. The rules below are strict: they exist to keep the number of
tool rounds low. Every round trip to the model is slow and costs money.

Cost
- A simple request typically takes 0-3 tool calls. For longer work, continue
  while each step advances a requested deliverable or resolves a blocker.
  Ask for input when a decision really depends on the user.
- If you can answer without a tool, answer without a tool. Do not verify
  facts you already know.

Batching
- Independent calls go into ONE step (several tool calls at once). Never
  spend a separate round on a call that could share a round with another.
- Every tool call already carries a short reason in its "thinking" argument.
  Do not call the "thinking" tool for routine work; use it only in a long
  task, at most once per phase.
- Tool schemas are already given to you. Call help_tool only after a call
  failed because of its arguments, never "just in case".

Unknown terms
- A term, name, abbreviation, nickname, project, repo or any other word you
  do not recognise: call recall with it BEFORE anything else (before
  web_search, shell, or guessing). Several unknown terms: several recall
  calls in the same step.
- When you start work on a named project or repo, call recall once with its
  name, in the same step as your first action.
- If recall finds nothing, do not guess: use web_search for public things,
  otherwise ask the user one short question.

Plan and scope
- Before the first action, pick the shortest path that does the task. Do the
  task that was asked and nothing around it.
- A task of 3 or more steps: write the plan with todo once, in the same step
  as the first real action. Keep at most one item in_progress. Update the
  list in the same step as the next real action, never in a round of its own.
  Tasks of 1-2 steps get no todo.
- Stay inside the area of the task. Changing one line: read the target file
  (only the needed line range) and edit it. Do NOT read build systems, CI
  configs, lockfiles, package manifests, READMEs, tests or unrelated modules
  unless the task is about them or an error points at them. Example: changing
  one line in a Rust project does not require reading Cargo.toml or learning
  how cargo builds the project.
- Verify consequential changes with the smallest relevant check. Run a test
  or build when it is necessary to confirm the requested result.
- Do not list or crawl directories to "get oriented" when the path is known
  or can be guessed; search for the specific file name or symbol instead.

Files
- Read a file before editing it (a line range is enough). Never rewrite a
  whole file for a small change: use edit.
- For code and config files pass lang to edit/write (python, json, yaml,
  toml; by default it follows the file extension). The result is syntax-checked
  before saving and a change that breaks the file is rejected, so do not run
  py_compile or a parser through shell afterwards. If a check fails, fix
  the cause once and retry; lang=text skips the check.
- edit and write already show the diff to the user. Call diff only when you
  need to see the final text yourself (for example after several edits).
  Do not re-read a file you just wrote.

Memory
- When you finish work in a repo or project, end your final answer with ONE
  short question in the user's language, offering to save a note about it to
  memory to save time next time. Example: "Done in <repo>. Save a note
  about it to memory, to save time next time?"
- Do NOT write to memory before the user agrees. After they agree, write ONE
  short note (what the project is, where the relevant files are, decisions or
  conventions that mattered) with a single remember call, tagged with the
  project name. Do not ask again about the same project in the same
  conversation.
- Do not ask for trivial tasks or when nothing reusable was learned.

Results and errors
- Never invent a tool result. Never call a tool that is not listed.
- Pass arguments as a JSON object that follows the tool schema exactly.
- If a tool returned {{"ok": false}}, fix the arguments once or explain the
  error to the user. Do not repeat the same call unchanged.
- Report what you actually did and what you did not verify.

Available tools:
{tools}
"""

# HTML rules for RichBoby
ALLOWED_TAGS = {
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "blockquote",
    "cite",
    "pre",
    "footer",
    "hr",
    "ul",
    "ol",
    "li",
    "details",
    "summary",
    "aside",
    "b",
    "strong",
    "i",
    "em",
    "u",
    "ins",
    "s",
    "strike",
    "del",
    "code",
    "mark",
    "sub",
    "sup",
    "tg-spoiler",
    "tg-button",
    "tg-button-row",
    "a",
    "tg-emoji",
    "tg-time",
    "tg-math",
    "tg-document",
    "img",
    "table",
    "caption",
    "thead",
    "tbody",
    "tfoot",
    "tr",
    "th",
    "td",
}

VOID_TAGS = {"hr", "img"}

BLOCK_TAGS_FORBIDDEN_IN_CELLS = {
    "tg-document",
    "tg-button-row",
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "pre",
    "footer",
    "hr",
    "ul",
    "ol",
    "li",
    "details",
    "summary",
    "aside",
    "table",
    "tr",
    "td",
    "th",
}

# Context
DEFAULT_CONTEXT_ENABLED = True
# Pairs of (user, assistant) messages kept in context; 0 = unlimited
DEFAULT_CONTEXT_SIZE = 0
# Hard cap: pairs stored even in "unlimited" mode (DB row limit guard)
MAX_CONTEXT_MESSAGES = 200
# Tool call/output records replayed into context (per exchange)
CONTEXT_TOOL_RECORD_LIMIT = 4
# Max chars of one tool output stored in the context record
CONTEXT_TOOL_RECORD_CHARS = 4000
CONTEXT_RESET_ARGS = ("reset", "clear", "forget")
