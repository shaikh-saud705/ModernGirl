"""
parser.py — Module 1 of "moderngirl" (AI Chat History Grader).

Reads a chat-history export at a given path (file OR folder) and converts it
into ONE common format that the rest of the tool understands.

Common format
-------------
{
  "provider": "chatgpt" | "claude" | "gemini" | "unknown",
  "conversations": [
    {
      "title": str,
      "messages": [
        {"role": "user" | "assistant", "text": str},
        ...
      ]
    },
    ...
  ]
}

Supported, verified against REAL exports on this machine
--------------------------------------------------------
- Claude JSONL : one {"role","content"} object per line   (what the user has)
- Claude HTML  : <div class="msg msg-user"> / msg-assistant (what the user has)

Supported, defensive best-effort (documented formats)
-----------------------------------------------------
- ChatGPT      : conversations.json with a `mapping` tree (zip or json)
- Claude       : conversations.json (list) with `chat_messages` + `sender`
- Gemini       : Google Takeout MyActivity.json / MyActivity.html

Design rules
------------
- READ ONLY. This module never writes, edits, moves, or deletes any file.
- Defensive: a malformed entry is skipped, never crashes the whole parse.
- If nothing parseable is found: {"provider": "unknown", "conversations": []}.
- Stdlib only (json, zipfile, html.parser, re, os) — no pip install needed to test.
"""

from __future__ import annotations

import json
import os
import re
import sys
import zipfile
from html.parser import HTMLParser

# ---------------------------------------------------------------------------
# Small config
# ---------------------------------------------------------------------------

# Extensions we will even bother to look at when scanning a folder / zip.
_INTERESTING_EXTS = (".json", ".jsonl", ".ndjson", ".html", ".htm", ".zip")

# Roles we keep. Everything else (system / tool / etc.) is dropped.
_USER_ROLES = {"user", "human"}
_ASSISTANT_ROLES = {"assistant", "ai", "bot", "model", "gemini", "bard", "claude"}

# Set MODERNGIRL_DEBUG=1 to see why files were skipped (stderr only, never content).
_DEBUG = os.environ.get("MODERNGIRL_DEBUG") == "1"


def _debug(msg: str) -> None:
    if _DEBUG:
        print(f"[parser] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Text coercion helpers
# ---------------------------------------------------------------------------

def _coerce_text(content) -> str:
    """Turn the many shapes a 'message body' can take into a plain string.

    Handles: plain string; list of content blocks (strings or dicts with a
    'text'/'content'/'parts' field); a single dict block. Anything unknown
    becomes "". Never raises.
    """
    try:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    parts.append(_coerce_text(block))
            return "\n".join(p for p in parts if p)
        if isinstance(content, dict):
            # Common keys across providers.
            for key in ("text", "content", "input", "result"):
                if key in content and isinstance(content[key], str):
                    return content[key]
            if "parts" in content:
                return _coerce_text(content["parts"])
            # Nested content block list.
            if "content" in content:
                return _coerce_text(content["content"])
            return ""
        return ""
    except Exception:  # pragma: no cover - belt and suspenders
        return ""


def _norm_role(raw) -> str | None:
    """Map a provider's role string to 'user'/'assistant', or None to drop it."""
    if not isinstance(raw, str):
        return None
    r = raw.strip().lower()
    if r in _USER_ROLES:
        return "user"
    if r in _ASSISTANT_ROLES:
        return "assistant"
    return None


def _make_message(role_raw, content) -> dict | None:
    """Build a {'role','text'} message, or None if it should be skipped."""
    role = _norm_role(role_raw)
    if role is None:
        return None
    text = _coerce_text(content).strip()
    if not text:
        return None
    return {"role": role, "text": text}


def _clean_title_from_filename(filename: str) -> str:
    """Derive a human title from an export filename.

    'Claude_export_2D pixel game..._e2fbb141-....jsonl' -> '2D pixel game...'
    """
    name = os.path.basename(filename)
    name = re.sub(r"\.(jsonl|ndjson|json|html?|zip)$", "", name, flags=re.I)
    # Strip a trailing UUID (e.g. exporter appends the conversation id).
    name = re.sub(
        r"[ _-]*[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        "",
        name,
        flags=re.I,
    )
    # Strip a leading provider/export prefix — but only if something remains,
    # so a file literally named "chat.jsonl" doesn't reduce to an empty title.
    for prefix_re in (r"^(claude|chatgpt|gpt|openai|gemini|bard)[ _-]*",
                      r"^(export|chat|conversation)[ _-]*"):
        stripped = re.sub(prefix_re, "", name, flags=re.I)
        if stripped.strip():
            name = stripped
    name = name.replace("_", " ").strip()
    return name or "Untitled conversation"


# ---------------------------------------------------------------------------
# Provider parsers — each returns (provider, [conversations]) or None
# ---------------------------------------------------------------------------

def _try_chatgpt_json(data, filename):
    """ChatGPT conversations.json: list (or single) of objects with a `mapping`."""
    if isinstance(data, dict) and "mapping" in data:
        convos_raw = [data]
    elif isinstance(data, list) and data and isinstance(data[0], dict) and "mapping" in data[0]:
        convos_raw = data
    else:
        return None

    conversations = []
    for conv in convos_raw:
        if not isinstance(conv, dict):
            continue
        title = conv.get("title") or _clean_title_from_filename(filename)
        mapping = conv.get("mapping")
        if not isinstance(mapping, dict):
            continue

        # Collect message nodes, then order by create_time when available.
        nodes = []
        for node in mapping.values():
            if not isinstance(node, dict):
                continue
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue
            author = msg.get("author") or {}
            role_raw = author.get("role") if isinstance(author, dict) else None
            content = msg.get("content")
            # ChatGPT content: {"content_type": "...", "parts": [...]} usually.
            if isinstance(content, dict) and "parts" in content:
                text_src = content["parts"]
            else:
                text_src = content
            ct = msg.get("create_time")
            nodes.append((ct if isinstance(ct, (int, float)) else None, role_raw, text_src))

        # Stable sort: timed nodes by time; untimed keep insertion order at the end.
        nodes_sorted = sorted(
            enumerate(nodes),
            key=lambda pair: (pair[1][0] is None, pair[1][0] if pair[1][0] is not None else 0, pair[0]),
        )

        messages = []
        for _, (_, role_raw, text_src) in nodes_sorted:
            m = _make_message(role_raw, text_src)
            if m:
                messages.append(m)

        if messages:
            conversations.append({"title": str(title).strip() or "Untitled conversation",
                                   "messages": messages})

    if not conversations:
        return None
    return ("chatgpt", conversations)


def _try_claude_json(data, filename):
    """Claude conversations.json: list of objects with `chat_messages`."""
    if isinstance(data, dict):
        if "chat_messages" in data:
            convos_raw = [data]
        else:
            return None
    elif isinstance(data, list) and data and isinstance(data[0], dict) and "chat_messages" in data[0]:
        convos_raw = data
    else:
        return None

    conversations = []
    for conv in convos_raw:
        if not isinstance(conv, dict):
            continue
        title = conv.get("name") or conv.get("title") or _clean_title_from_filename(filename)
        chat_messages = conv.get("chat_messages")
        if not isinstance(chat_messages, list):
            continue
        messages = []
        for cm in chat_messages:
            if not isinstance(cm, dict):
                continue
            role_raw = cm.get("sender") or cm.get("role")
            # Prefer flat `text`, else assemble from `content` blocks.
            text_src = cm.get("text")
            if not text_src:
                text_src = cm.get("content")
            m = _make_message(role_raw, text_src)
            if m:
                messages.append(m)
        if messages:
            conversations.append({"title": str(title).strip() or "Untitled conversation",
                                   "messages": messages})

    if not conversations:
        return None
    return ("claude", conversations)


def _try_gemini_json(data, filename):
    """Google Takeout MyActivity.json for Gemini/Bard. Messy — best effort.

    Each item is one activity; the prompt usually lives in `title`
    ('Prompted <text>') and there is rarely a stored response. We extract the
    prompt as a user turn and, if any response-like field exists, an assistant
    turn. All items are folded into a single conversation.
    """
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return None

    sample = data[0]
    looks_gemini = (
        str(sample.get("header", "")).lower() in ("gemini", "bard")
        or str(sample.get("title", "")).lower().startswith("prompted")
        or "products" in sample and any(str(p).lower() in ("gemini", "bard")
                                        for p in (sample.get("products") or []))
    )
    if not looks_gemini:
        return None

    messages = []
    for item in data:
        if not isinstance(item, dict):
            continue
        title = item.get("title", "")
        if isinstance(title, str) and title:
            prompt = re.sub(r"^\s*prompted\s+", "", title, flags=re.I).strip()
            if prompt:
                messages.append({"role": "user", "text": prompt})
        # Best-effort response extraction from common Takeout fields.
        resp = ""
        for key in ("description",):
            v = item.get(key)
            if isinstance(v, str) and v.strip():
                resp = v.strip()
                break
        subtitles = item.get("subtitles")
        if not resp and isinstance(subtitles, list):
            for s in subtitles:
                if isinstance(s, dict) and isinstance(s.get("name"), str):
                    resp = s["name"].strip()
                    break
        if resp:
            messages.append({"role": "assistant", "text": resp})

    if not messages:
        return None
    return ("gemini", [{"title": _clean_title_from_filename(filename) or "Gemini activity",
                        "messages": messages}])


def _parse_jsonl(text, filename):
    """Newline-delimited JSON. The real Claude export the user has is this shape:
    one {"role","content"} object per line = one conversation.
    """
    messages = []
    saw_any_json = False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        saw_any_json = True
        if not isinstance(obj, dict):
            continue
        role_raw = obj.get("role") or obj.get("sender") or obj.get("author")
        content = obj.get("content")
        if content is None:
            content = obj.get("text")
        m = _make_message(role_raw, content)
        if m:
            messages.append(m)

    if not saw_any_json or not messages:
        return None

    # Provider hint from filename (the format itself is generic).
    fn = os.path.basename(filename).lower()
    if "claude" in fn:
        provider = "claude"
    elif "chatgpt" in fn or "openai" in fn or "gpt" in fn:
        provider = "chatgpt"
    elif "gemini" in fn or "bard" in fn:
        provider = "gemini"
    else:
        provider = "unknown"

    return (provider, [{"title": _clean_title_from_filename(filename),
                        "messages": messages}])


# ---------------------------------------------------------------------------
# HTML parsing (Claude HTML export uses <div class="msg msg-user/-assistant">)
# ---------------------------------------------------------------------------

class _ClaudeHTMLParser(HTMLParser):
    """Extracts messages from Claude's HTML export.

    Each turn is a <div class="msg msg-user"> / <div class="msg msg-assistant">.
    Inside it:
      <div class="msg-header">User</div>        <- role label, skipped
      <div class="msg-body">...visible text...  <- captured
        <details class="thinking-block">...      <- hidden reasoning, skipped
    We capture the visible answer only, to match the JSONL export and to grade
    what the user actually saw. Uses a tag stack so skip-regions nest correctly.
    """

    _BLOCK_TAGS = {"p", "div", "li", "pre", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"}
    _VOID_TAGS = {"br", "img", "hr", "input", "meta", "link", "source", "col",
                  "area", "base", "embed", "param", "track", "wbr"}
    _SKIP_TAGS = {"script", "style", "button", "svg", "summary"}
    _SKIP_CLASSES = {"msg-header", "thinking-block", "thinking-content"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = None
        self.messages = []
        self._stack = []           # frames: {"tag","skip","role"} for open elements
        self._capture_role = None  # role of the message currently being captured
        self._skip_count = 0       # >0 means we are inside a skip-region
        self._buf = []             # text buffer for current message
        self._in_title = False

    @staticmethod
    def _classes(attrs):
        for k, v in attrs:
            if k == "class" and v:
                return v.split()
        return []

    def _capturing(self):
        return self._capture_role is not None and self._skip_count == 0

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
            return

        if tag in self._VOID_TAGS:
            if tag == "br" and self._capturing():
                self._buf.append("\n")
            return

        classes = self._classes(attrs)
        opens_msg = (
            tag == "div" and self._capture_role is None
            and "msg" in classes and ("msg-user" in classes or "msg-assistant" in classes)
        )
        is_skip = tag in self._SKIP_TAGS or any(c in self._SKIP_CLASSES for c in classes)

        role = None
        if opens_msg:
            role = "user" if "msg-user" in classes else "assistant"
            self._capture_role = role
            self._buf = []
        if is_skip:
            self._skip_count += 1

        self._stack.append({"tag": tag, "skip": is_skip, "role": role})

        if self._capturing() and tag in self._BLOCK_TAGS:
            self._buf.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag == "br" and self._capturing():
            self._buf.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
            return
        if tag in self._VOID_TAGS:
            return

        # Pop down to the nearest matching open tag (tolerates minor mis-nesting).
        idx = None
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i]["tag"] == tag:
                idx = i
                break
        if idx is None:
            return
        for frame in reversed(self._stack[idx:]):
            if frame["skip"] and self._skip_count > 0:
                self._skip_count -= 1
            if frame["role"] is not None:
                self._finalize_message()
        del self._stack[idx:]

    def handle_data(self, data):
        if self._in_title:
            self.title = (self.title or "") + data
            return
        if self._capturing():
            self._buf.append(data)

    def _finalize_message(self):
        text = re.sub(r"\n{3,}", "\n\n", "".join(self._buf)).strip()
        if text:
            self.messages.append({"role": self._capture_role, "text": text})
        self._capture_role = None
        self._buf = []


def _parse_html(text, filename):
    """Parse a Claude-style HTML export. Returns ('claude', [conv]) or None."""
    # Quick guard: only worth parsing if it actually has Claude message markers.
    if "msg-user" not in text and "msg-assistant" not in text:
        return None
    parser = _ClaudeHTMLParser()
    try:
        parser.feed(text)
        parser.close()
    except Exception as exc:  # never crash on a weird HTML file
        _debug(f"html parse error in {os.path.basename(filename)}: {exc}")
        return None

    if not parser.messages:
        return None
    title = (parser.title or "").strip() or _clean_title_from_filename(filename)
    return ("claude", [{"title": title, "messages": parser.messages}])


# ---------------------------------------------------------------------------
# Per-file dispatch
# ---------------------------------------------------------------------------

def _parse_text_blob(text, filename):
    """Try every parser against a text blob. Returns (provider, convos) or None."""
    ext = os.path.splitext(filename)[1].lower()

    # HTML first if it clearly is HTML.
    if ext in (".html", ".htm"):
        return _parse_html(text, filename)

    # Try strict JSON document.
    json_data = None
    if ext in (".json",) or text.lstrip()[:1] in ("{", "["):
        try:
            json_data = json.loads(text)
        except Exception:
            json_data = None

    if json_data is not None:
        for fn in (_try_chatgpt_json, _try_claude_json, _try_gemini_json):
            try:
                result = fn(json_data, filename)
            except Exception as exc:
                _debug(f"{fn.__name__} failed on {os.path.basename(filename)}: {exc}")
                result = None
            if result:
                return result
        # A .json that didn't match any schema might still be NDJSON saved as .json.

    # Try JSONL / NDJSON.
    if ext in (".jsonl", ".ndjson") or json_data is None:
        try:
            result = _parse_jsonl(text, filename)
        except Exception as exc:
            _debug(f"jsonl parse failed on {os.path.basename(filename)}: {exc}")
            result = None
        if result:
            return result

    # Last resort: maybe it's HTML without the right extension.
    if "msg-user" in text or "msg-assistant" in text:
        return _parse_html(text, filename)

    return None


def _read_text(path):
    """Read a file as text, tolerant of encoding. Returns None on failure."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except Exception as exc:
        _debug(f"could not read {path}: {exc}")
        return None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def _is_html_name(name):
    return os.path.splitext(name)[1].lower() in (".html", ".htm")


def _parse_zip(path):
    """Look inside a .zip for an export. Returns list of (provider, convos, is_html)."""
    results = []
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist()
                     if not n.endswith("/") and n.lower().endswith(_INTERESTING_EXTS[:-1])]
            # Prefer the canonical filename if present.
            names.sort(key=lambda n: (0 if os.path.basename(n).lower() == "conversations.json" else 1, n))
            for name in names:
                try:
                    with zf.open(name) as fh:
                        raw = fh.read()
                    text = None
                    for enc in ("utf-8", "utf-8-sig", "latin-1"):
                        try:
                            text = raw.decode(enc)
                            break
                        except Exception:
                            continue
                    if text is None:
                        text = raw.decode("utf-8", errors="replace")
                    result = _parse_text_blob(text, name)
                    if result:
                        results.append((result[0], result[1], _is_html_name(name)))
                except Exception as exc:
                    _debug(f"zip entry {name} failed: {exc}")
    except Exception as exc:
        _debug(f"could not open zip {path}: {exc}")
    return results


def _parse_single_file(path):
    """Parse one file (zip, json, jsonl, html). Returns list of (provider, convos, is_html)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".zip":
        return _parse_zip(path)
    text = _read_text(path)
    if text is None:
        return []
    result = _parse_text_blob(text, path)
    if not result:
        return []
    return [(result[0], result[1], _is_html_name(path))]


# ---------------------------------------------------------------------------
# Candidate gathering + public entry point
# ---------------------------------------------------------------------------

def _gather_candidates(path):
    """Return a list of file paths worth trying, in priority order."""
    if os.path.isfile(path):
        return [path]

    candidates = []
    for root, _dirs, files in os.walk(path):
        for fname in files:
            if fname.lower().endswith(_INTERESTING_EXTS):
                candidates.append(os.path.join(root, fname))

    def priority(p):
        base = os.path.basename(p).lower()
        ext = os.path.splitext(p)[1].lower()
        if base == "conversations.json":
            return 0
        if base in ("myactivity.json",):
            return 1
        if ext == ".json":
            return 2
        if ext in (".jsonl", ".ndjson"):
            return 3
        if ext == ".zip":
            return 4
        return 5  # html last (often a duplicate of a json/jsonl export)

    candidates.sort(key=lambda p: (priority(p), p))
    return candidates


def _dedup_conversations(conversations):
    """Drop conversations that are clearly duplicates (same title + size + head)."""
    seen = set()
    unique = []
    for conv in conversations:
        msgs = conv.get("messages", [])
        head = msgs[0]["text"][:120] if msgs else ""
        sig = (conv.get("title", "").strip().lower(), len(msgs), head.strip())
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(conv)
    return unique


def parse_path(path: str) -> dict:
    """Parse the export at `path` (file OR folder) into the common format.

    Always returns a dict with 'provider' and 'conversations'. On total failure
    returns {"provider": "unknown", "conversations": []}. Never raises.
    """
    empty = {"provider": "unknown", "conversations": []}
    if not path or not os.path.exists(path):
        _debug(f"path does not exist: {path}")
        return empty

    candidates = _gather_candidates(path)
    if not candidates:
        return empty

    parsed = []  # list of (provider, [conversations], is_html)
    for cand in candidates:
        try:
            for result in _parse_single_file(cand):
                if result:
                    parsed.append(result)
        except Exception as exc:  # absolute safety net per-file
            _debug(f"unexpected error on {cand}: {exc}")

    if not parsed:
        return empty

    # De-duplication: if any structured (non-HTML) parse succeeded, drop HTML
    # parses, because the HTML export is usually a copy of the json/jsonl one
    # (e.g. Claude exports ship both a .jsonl and a .html of the same chat).
    structured = [p for p in parsed if not p[2]]
    if structured:
        parsed = structured

    # Merge conversations; pick the dominant provider.
    all_convos = []
    provider_counts = {}
    for provider, convos, _is_html in parsed:
        all_convos.extend(convos)
        provider_counts[provider] = provider_counts.get(provider, 0) + len(convos)

    all_convos = _dedup_conversations(all_convos)
    if not all_convos:
        return empty

    # Dominant provider = most conversations; ignore 'unknown' if a real one exists.
    real = {p: c for p, c in provider_counts.items() if p != "unknown"}
    pool = real or provider_counts
    provider = max(pool, key=pool.get)

    return {"provider": provider, "conversations": all_convos}


# ---------------------------------------------------------------------------
# Standalone test entry point  (Module 1 can be tested ALONE)
# ---------------------------------------------------------------------------

def _truncate(text, n=300):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " …"


def _main(argv):
    if len(argv) < 2:
        print("usage: python parser.py <path-to-export-file-or-folder>")
        return 2

    path = argv[1]
    result = parse_path(path)

    provider = result["provider"]
    conversations = result["conversations"]
    total_messages = sum(len(c["messages"]) for c in conversations)

    print("=" * 60)
    print(f"  Provider detected   : {provider}")
    print(f"  Conversations found : {len(conversations)}")
    print(f"  Total messages      : {total_messages}")
    print("=" * 60)

    if not conversations:
        print("\nNo parseable chat history found at that path.")
        print("(Set MODERNGIRL_DEBUG=1 to see why files were skipped.)")
        return 0

    # Per-conversation summary.
    print("\nConversations:")
    for i, conv in enumerate(conversations, 1):
        print(f"  {i:>3}. [{len(conv['messages']):>4} msgs]  {_truncate(conv['title'], 70)}")

    # First 2 messages of the first conversation.
    first = conversations[0]
    print(f"\nFirst 2 messages of: {_truncate(first['title'], 70)}")
    print("-" * 60)
    for msg in first["messages"][:2]:
        print(f"[{msg['role']}] {_truncate(msg['text'], 400)}")
        print("-" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
