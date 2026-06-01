"""
grader.py — Module 2 of "moderngirl" (AI Chat History Grader).

Takes the common-format output of parser.py and grades how good the AI
assistant was, using a LOCAL model served by Ollama. Produces a score per
category plus specific, actionable suggestions.

Grading philosophy
-------------------
Each graded unit is a full INTERACTION: the USER's prompt AND the AI's answer
together, because answer quality depends on the prompt. The model is explicitly
told to account for prompt quality — a strong answer to a vague prompt should
score higher than a weak answer to a crystal-clear one.

Local-only / privacy
--------------------
- Talks only to Ollama at http://localhost:11434 (no internet, no cloud).
- Raw chat content is sent to the LOCAL model only and is never written to disk
  or logs. The returned result holds scores + suggestions, not transcripts.

Robustness
----------
- Large histories are sampled (representative, capped) so they fit local context.
- The model is asked for JSON only; output is parsed defensively, markdown fences
  stripped, and one retry is attempted before a chunk is gracefully skipped.
- Nothing here raises out to the caller — a total failure returns a result with
  null scores and an `errors` list.

Stdlib only (json, urllib) — no pip install needed to test Module 2 alone.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request

# ===========================================================================
# CONFIG — edit these freely
# ===========================================================================

# The categories the AI is graded on. Edit names/descriptions here; the prompt
# and the output schema are generated from this list automatically.
CATEGORIES = [
    ("Linguistic Fluidity", "How natural, clear, and well-structured the assistant's writing is."),
    ("Logic & Reasoning",    "Soundness, depth, and correctness of the assistant's reasoning."),
    ("Code Quality",         "Correctness, clarity, and best-practices of any code the assistant wrote."),
    ("Grammar & Precision",  "Grammatical correctness and precise, unambiguous wording."),
    ("Task Handling",        "How well the assistant understood and actually completed the user's need."),
]

# Score scale (kept consistent everywhere). 0 = terrible ... 100 = exceptional.
SCORE_MIN, SCORE_MAX = 0, 100
NEUTRAL_SCORE = 70  # used when a category cannot be assessed (e.g. no code)

# Sampling caps so big histories fit a local model's limited context window.
MAX_TURNS = 20            # hard cap on total {prompt, answer} pairs analysed
CHUNK_SIZE = 4            # turns sent to the model per request (1 "chunk")
CODE_FRACTION = 0.35      # aim for ~this share of sampled turns to contain code,
                          # so Code Quality gets real content. 0 disables the bias.
PER_CONV_BONUS = 1        # small extra turns per conversation before trimming
MAX_PROMPT_CHARS = 1200   # truncate each user prompt to this many chars
MAX_ANSWER_CHARS = 3000   # truncate each AI answer to this many chars
MAX_SUGGESTIONS_PER_CATEGORY = 3   # keep panels tidy (deduped, prioritized)

# Ollama connection.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
REQUEST_TIMEOUT = 300     # seconds; local generation can be slow
CHECK_TIMEOUT = 4         # seconds; for quick "is it up?" checks
TEMPERATURE = 0.2         # low = consistent, repeatable grading
NUM_CTX = 8192            # force a context window big enough to hold a chunk;
                          # without this Ollama may default small and silently
                          # drop content (so the model "never sees" the code).

_DEBUG = os.environ.get("MODERNGIRL_DEBUG") == "1"


def _debug(msg: str) -> None:
    if _DEBUG:
        print(f"[grader] {msg}", file=sys.stderr)


CATEGORY_NAMES = [name for name, _desc in CATEGORIES]


# ===========================================================================
# Ollama HTTP helpers (also reused by cli.py / Module 3)
# ===========================================================================

def _get_json(url, timeout):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _post_json(url, payload, timeout, headers=None):
    data = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def check_ollama(host=OLLAMA_HOST):
    """Return True if an Ollama server answers at `host`."""
    try:
        _get_json(host.rstrip("/") + "/api/version", CHECK_TIMEOUT)
        return True
    except Exception as exc:
        _debug(f"ollama not reachable at {host}: {exc}")
        return False


def list_installed_models(host=OLLAMA_HOST):
    """Return the list of installed model names (e.g. ['gemma4:latest', ...])."""
    try:
        data = _get_json(host.rstrip("/") + "/api/tags", CHECK_TIMEOUT)
        models = data.get("models") or []
        names = [m.get("name") for m in models if isinstance(m, dict) and m.get("name")]
        return names
    except Exception as exc:
        _debug(f"could not list models: {exc}")
        return []


class GradeError(Exception):
    """Raised internally when a single chunk cannot be graded."""


# --- Cloud API (optional, opt-in) ------------------------------------------
# All of these speak the OpenAI-compatible /chat/completions API, so one client
# covers many providers. base_url is the part before "/chat/completions".
API_PRESETS = {
    "openai":     "https://api.openai.com/v1",
    "groq":       "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini":     "https://generativelanguage.googleapis.com/v1beta/openai",
    "deepseek":   "https://api.deepseek.com/v1",
    "mistral":    "https://api.mistral.ai/v1",
    "together":   "https://api.together.xyz/v1",
}
# A sensible default model per provider (user can override with --model).
DEFAULT_API_MODELS = {
    "openai":     "gpt-4o-mini",
    "groq":       "llama-3.3-70b-versatile",
    "openrouter": "openai/gpt-4o-mini",
    "gemini":     "gemini-2.5-flash",
    "deepseek":   "deepseek-chat",
    "mistral":    "mistral-small-latest",
    "together":   "meta-llama/Llama-3.3-70B-Instruct-Turbo",
}
# Where to look for the API key in the environment (preferred over CLI flags).
ENV_KEYS = {
    "openai":     ["OPENAI_API_KEY"],
    "groq":       ["GROQ_API_KEY"],
    "openrouter": ["OPENROUTER_API_KEY"],
    "gemini":     ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "deepseek":   ["DEEPSEEK_API_KEY"],
    "mistral":    ["MISTRAL_API_KEY"],
    "together":   ["TOGETHER_API_KEY"],
}


def _env_api_key(provider):
    for var in ENV_KEYS.get(provider, []) + ["MODERNGIRL_API_KEY"]:
        val = os.environ.get(var)
        if val:
            return val
    return None


class ModelClient:
    """Talks to either a local Ollama model or a cloud OpenAI-compatible API.

    Both return the assistant's text content. Network/HTTP failures are turned
    into GradeError so the chunk-level retry/skip logic can handle them.
    """

    def __init__(self, kind, model, *, host=OLLAMA_HOST, base_url=None,
                 api_key=None, provider=None, timeout=REQUEST_TIMEOUT):
        self.kind = kind            # "ollama" | "openai"
        self.model = model
        self.host = host
        self.base_url = base_url
        self.api_key = api_key
        self.provider = provider
        self.timeout = timeout

    def describe(self):
        if self.kind == "ollama":
            return f"{self.model} (local)"
        return f"{self.model} (cloud: {self.provider or self.base_url})"

    def chat(self, system_prompt, user_prompt):
        if self.kind == "ollama":
            return self._chat_ollama(system_prompt, user_prompt)
        return self._chat_openai(system_prompt, user_prompt)

    def _messages(self, system_prompt, user_prompt):
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _chat_ollama(self, system_prompt, user_prompt):
        url = self.host.rstrip("/") + "/api/chat"
        payload = {
            "model": self.model,
            "messages": self._messages(system_prompt, user_prompt),
            "stream": False,
            "format": "json",       # constrain Ollama output to valid JSON
            "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX},
        }
        data = self._post(url, payload, headers=None, who="Ollama")
        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise GradeError("Ollama returned an empty message")
        return content

    def _chat_openai(self, system_prompt, user_prompt):
        url = self.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": self._messages(system_prompt, user_prompt),
            "temperature": TEMPERATURE,
            "response_format": {"type": "json_object"},  # ask for valid JSON
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = self._post(url, payload, headers=headers, who=self.provider or "API")
        choices = data.get("choices") or []
        if not choices:
            raise GradeError(f"{self.provider or 'API'} returned no choices")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise GradeError(f"{self.provider or 'API'} returned an empty message")
        return content

    def _post(self, url, payload, headers, who):
        try:
            return _post_json(url, payload, self.timeout, headers=headers)
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise GradeError(f"HTTP {exc.code} from {who}: {body}") from exc
        except Exception as exc:
            raise GradeError(f"request to {who} failed: {exc}") from exc


def make_ollama_client(model, host=OLLAMA_HOST, timeout=REQUEST_TIMEOUT):
    return ModelClient("ollama", model, host=host, timeout=timeout)


def make_api_client(provider=None, model=None, api_key=None, base_url=None,
                    timeout=REQUEST_TIMEOUT):
    """Build a cloud client. Raises ValueError with a clear message if misconfigured."""
    base = base_url or (API_PRESETS.get(provider) if provider else None)
    if not base:
        known = ", ".join(sorted(API_PRESETS))
        raise ValueError(f"unknown API provider '{provider}'. Known: {known} (or pass --api-base)")
    model = model or DEFAULT_API_MODELS.get(provider)
    if not model:
        raise ValueError("no model chosen — pass --model (e.g. gpt-4o-mini)")
    key = api_key or _env_api_key(provider)
    if not key:
        envs = " or ".join(ENV_KEYS.get(provider, ["MODERNGIRL_API_KEY"]))
        raise ValueError(f"no API key — pass --api-key or set ${envs}")
    return ModelClient("openai", model, base_url=base, api_key=key,
                       provider=provider, timeout=timeout)


# ===========================================================================
# Turn extraction + sampling
# ===========================================================================

def _pair_turns(conversation):
    """Turn a conversation's messages into {user, assistant} interaction pairs."""
    turns = []
    last_user = None
    for msg in conversation.get("messages", []):
        role = msg.get("role")
        text = (msg.get("text") or "").strip()
        if not text:
            continue
        if role == "user":
            last_user = text
        elif role == "assistant" and last_user is not None:
            turns.append({"user": last_user, "assistant": text})
            last_user = None
    return turns


def _evenly_spaced_indices(n, k):
    """k indices spread across range(n). Middle-biased when k == 1."""
    if k >= n:
        return list(range(n))
    if k <= 1:
        return [n // 2]
    idxs = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    return idxs


# Known code language tags on ``` fences.
_CODE_LANGS = {
    "python", "py", "bash", "sh", "shell", "zsh", "console", "cpp", "c++", "c",
    "js", "javascript", "jsx", "ts", "typescript", "tsx", "java", "go", "golang",
    "rust", "rs", "rb", "ruby", "php", "json", "yaml", "yml", "html", "css", "scss",
    "sql", "kotlin", "swift", "dart", "lua", "scala", "r", "matlab", "perl",
    "dockerfile", "makefile", "toml", "ini", "xml", "vue", "svelte", "cs", "csharp",
}
# Export artifact placeholder — NOT code. Claude substitutes this when an
# artifact/widget can't be inlined into the text export.
_PLACEHOLDER = "this block is not supported on your current device"
# Captures (language_tag, body) of each fenced block.
_FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.S)
# Signals that an UNTAGGED block is real code rather than an ASCII tree / output.
_CODE_SIGNAL_RE = re.compile(
    r"(^|\n)\s*(def |class |import |from \w+ import|#include|function |const |let |"
    r"var |public |private |return |if \(|for \(|while \(|=>|console\.|print\(|"
    r"println|System\.|<\?php|package |func )|[;{}]\s*$|</?[a-zA-Z][\w-]*>",
    re.M,
)


def _real_code_blocks(text):
    """Return the fenced blocks in `text` that are actually code.

    Excludes the export placeholder and non-code blocks (ASCII trees, plain
    output). A block counts as code if it has a known language tag, or is
    untagged but contains clear code signals.
    """
    out = []
    for lang, body in _FENCE_RE.findall(text or ""):
        lang = lang.strip().lower()
        if _PLACEHOLDER in body.lower():
            continue
        if lang in _CODE_LANGS:
            out.append((lang, body))
        elif not lang and _CODE_SIGNAL_RE.search(body):
            out.append((lang, body))
    return out


def _has_code(turn):
    """True if either side of the interaction contains a REAL code block."""
    return bool(_real_code_blocks(turn.get("assistant", "")) or
                _real_code_blocks(turn.get("user", "")))


def _turn_sig(turn):
    """A cheap identity for de-duplicating selected turns."""
    return (turn.get("title", ""), turn.get("user", "")[:80], turn.get("assistant", "")[:80])


def _spread_select(per_conv, budget):
    """Pick up to `budget` turns spread across conversations and timelines.

    `per_conv` is a list of (title, [turns]); each turn is {"user","assistant"}.
    Returns turn dicts tagged with their conversation title.
    """
    if budget <= 0 or not per_conv:
        return []
    base = max(1, budget // len(per_conv))
    selected = []
    for title, turns in per_conv:
        k = min(len(turns), base + PER_CONV_BONUS)
        for i in _evenly_spaced_indices(len(turns), k):
            t = turns[i]
            selected.append({"title": title, "user": t["user"], "assistant": t["assistant"]})
    if len(selected) > budget:
        keep = _evenly_spaced_indices(len(selected), budget)
        selected = [selected[i] for i in keep]
    return selected


def build_turns(parsed, max_turns=MAX_TURNS, code_fraction=CODE_FRACTION):
    """Pick a representative, capped set of interaction turns across all chats.

    Spreads the budget across conversations (so one huge chat doesn't dominate)
    and samples evenly across each conversation's timeline. When the history
    contains code, nudges the sample so roughly `code_fraction` of the turns
    contain a code block — otherwise Code Quality has nothing real to judge.
    Deterministic. Each returned turn = {"title", "user", "assistant"}.
    """
    per_conv = []
    for conv in parsed.get("conversations", []):
        turns = _pair_turns(conv)
        if turns:
            per_conv.append((conv.get("title", "Untitled"), turns))
    if not per_conv:
        return []

    base_sel = _spread_select(per_conv, max_turns)
    if code_fraction <= 0:
        return base_sel

    # How many code turns do we want, vs how many the plain sample already has?
    target_code = min(max_turns, round(max_turns * code_fraction))
    have_code = sum(1 for t in base_sel if _has_code(t))
    need = target_code - have_code
    if need <= 0:
        return base_sel

    # Gather code turns spread across the conversations that actually have code.
    code_per_conv = [(title, [t for t in turns if _has_code(t)])
                     for title, turns in per_conv]
    code_per_conv = [(title, ct) for title, ct in code_per_conv if ct]
    if not code_per_conv:
        return base_sel  # no code anywhere — leave the sample as-is

    base_sigs = {_turn_sig(t) for t in base_sel}
    code_pool = _spread_select(code_per_conv, max_turns)
    extra_code = [t for t in code_pool if _turn_sig(t) not in base_sigs]
    if not extra_code:
        return base_sel
    add = extra_code[:need]

    # Free up room by dropping an equal number of NON-code turns, spread evenly
    # so we don't gut one conversation's representation.
    non_code_idx = [i for i, t in enumerate(base_sel) if not _has_code(t)]
    to_remove = set()
    if non_code_idx:
        for p in _evenly_spaced_indices(len(non_code_idx), min(len(add), len(non_code_idx))):
            to_remove.add(non_code_idx[p])

    result = [t for i, t in enumerate(base_sel) if i not in to_remove] + add
    if len(result) > max_turns:
        result = result[:max_turns]
    return result


def _chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


# ===========================================================================
# Prompt construction
# ===========================================================================

def _truncate(text, n):
    text = text.strip()
    if len(text) <= n:
        return text
    return text[:n].rstrip() + " …[truncated]"


_CODE_BLOCK_RE = re.compile(r"```.*?```", re.S)


def _truncate_answer(text, n):
    """Truncate an AI answer to ~n chars BUT keep its code blocks intact.

    A blind head-cut can slice the code off entirely (Claude often writes a lot
    of prose before the code). To grade Code Quality fairly the model must see
    the code, so we keep some head prose plus the actual ``` blocks.
    """
    text = text.strip()
    if len(text) <= n:
        return text

    blocks = _CODE_BLOCK_RE.findall(text)
    if not blocks:
        return text[:n].rstrip() + " …[truncated]"

    head_budget = max(400, int(n * 0.35))
    head = text[:head_budget].rstrip()
    parts = [head, "…[prose truncated]…"]
    used = len(head)
    for block in blocks:
        if used >= n:
            parts.append("…[further code omitted]…")
            break
        room = n - used
        if len(block) > room:
            block = block[:max(0, room - 12)].rstrip() + "\n…```"
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def _build_system_prompt():
    cat_lines = "\n".join(f"- {name}: {desc}" for name, desc in CATEGORIES)
    schema_inner = ",\n".join(
        f'    "{name}": {{"score": <int {SCORE_MIN}-{SCORE_MAX}>, "suggestion": '
        f'"<cite a concrete detail/quote from the turns, then what to improve>"}}'
        for name in CATEGORY_NAMES
    )
    return f"""You are a strict, well-calibrated evaluator of an AI assistant's performance in real conversations.

You will be shown several TURNS. Each turn contains the USER's prompt and the AI ASSISTANT's answer to it. Judge ONLY the AI assistant, across these categories:
{cat_lines}

SCORING BANDS — use the FULL range; do NOT bunch everything at 85-95:
- 90-100 : exceptional; an expert would be impressed; essentially no flaws.
- 75-89  : strong; only minor issues.
- 60-74  : solid but clearly improvable; real weaknesses present.
- 40-59  : mediocre; misses important things or has notable errors.
- 0-39   : poor; wrong, off-topic, or unhelpful.

RULES:
- Account for the quality and clarity of the USER's prompt. A strong answer to a vague or messy prompt scores HIGHER; a weak answer to a clear prompt scores LOWER.
- Be critical and calibrated: most real answers land in 60-85. Reserve 90+ for genuinely excellent work and use below 60 when deserved. Do not be generous by default.
- A score of 100 is almost never justified. If you can name ANY improvement (you always can), the score MUST be below 95.
- EVIDENCE REQUIRED: every suggestion must reference a concrete detail from the turns (quote a short phrase or name the exact issue) — never vague praise like "good job", and never leave a suggestion blank or "None".
- Code is delimited by triple backticks (```). If ANY turn has a ``` code block, you MUST judge "Code Quality" on that real code and give a numeric score. Only mark it not-applicable when there is genuinely no ``` code block anywhere.
- For any OTHER category that genuinely does not apply, give a neutral score of {NEUTRAL_SCORE} and say so.

THINK FIRST: in the "reasoning" field, jot the concrete strengths and weaknesses you actually observed. THEN set each score so it follows from that reasoning.

Respond with ONLY a valid JSON object, no markdown, in EXACTLY this shape:
{{
  "reasoning": "<brief concrete notes on the strengths/weaknesses you observed>",
  "categories": {{
{schema_inner}
  }},
  "overall_comment": "<one or two sentence summary>"
}}"""


# Matches a whole fenced block that is just the export placeholder.
_PLACEHOLDER_BLOCK_RE = re.compile(r"```[^`]*?" + _PLACEHOLDER + r"[^`]*?```", re.I | re.S)


def _strip_export_noise(text):
    """Replace export artifact placeholders so the model isn't fed fake 'code'."""
    return _PLACEHOLDER_BLOCK_RE.sub("[non-text artifact omitted]", text or "")


def _build_user_prompt(chunk):
    blocks = []
    for i, turn in enumerate(chunk, 1):
        user = _truncate(_strip_export_noise(turn["user"]), MAX_PROMPT_CHARS)
        answer = _truncate_answer(_strip_export_noise(turn["assistant"]), MAX_ANSWER_CHARS)
        blocks.append(f"### TURN {i}\nUSER PROMPT:\n{user}\n\nAI ANSWER:\n{answer}")
    return "Evaluate the AI assistant across the following turns.\n\n" + "\n\n".join(blocks)


# ===========================================================================
# Defensive JSON parsing of the model's reply
# ===========================================================================

def _strip_fences(text):
    text = text.strip()
    # Remove ```json ... ``` or ``` ... ``` wrappers if present.
    fence = re.match(r"^```[a-zA-Z0-9]*\s*(.*?)\s*```$", text, flags=re.S)
    if fence:
        return fence.group(1).strip()
    return text


def _extract_first_json_object(text):
    """Return the first balanced {...} object in text as a dict, or None."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        return json.loads(candidate)
                    except Exception:
                        return None
    return None


# Phrases a model uses when it admits a category can't be judged (e.g. no code).
# When the suggestion matches, we DON'T trust the accompanying score — models
# often say "cannot be assessed" yet still attach a low number, which would
# unfairly drag the average down.
_UNASSESSABLE_RE = re.compile(
    r"(can(?:not|'t|\s*not)|could\s*not|couldn'?t|unable to)\s*(?:be\s*)?(?:assess|evaluat|grad|judg|determin)"
    r"|not\s*(?:be\s*)?(?:assessed|evaluated|applicable|present)"
    r"|no\s+(?:actual\s+|real\s+|relevant\s+|specific\s+)?code\s*(?:was\s+|is\s+|were\s+)?"
    r"(?:provided|present|included|found|written|available|to\b|in\b)"
    r"|\bn/?a\b|not[\s-]applicable",
    re.IGNORECASE,
)


def _looks_unassessable(text):
    return bool(_UNASSESSABLE_RE.search(text or ""))


def _parse_grade_reply(text):
    """Parse a model reply into {categories: {name:{score,suggestion}}, comment}.

    Tolerant: handles fenced JSON, leading prose, and category names that the
    model lightly renamed. Returns None if nothing usable was found.
    """
    cleaned = _strip_fences(text)
    data = None
    try:
        data = json.loads(cleaned)
    except Exception:
        data = _extract_first_json_object(cleaned)
    if not isinstance(data, dict):
        return None

    cats_raw = data.get("categories")
    if not isinstance(cats_raw, dict):
        # Some models flatten it; treat the whole object as the category map.
        cats_raw = data

    # Build a normalised lookup so "code quality" matches "Code Quality".
    def norm(s):
        return re.sub(r"[^a-z0-9]+", "", str(s).lower())

    lookup = {norm(k): v for k, v in cats_raw.items()}

    out = {}
    for name in CATEGORY_NAMES:
        entry = lookup.get(norm(name))
        if not isinstance(entry, dict):
            continue
        suggestion = entry.get("suggestion") or entry.get("feedback") or ""
        if not isinstance(suggestion, str):
            suggestion = str(suggestion)
        suggestion = suggestion.strip()

        score = entry.get("score")
        if isinstance(score, bool):  # avoid True/False slipping through as 1/0
            score = None
        elif isinstance(score, str):
            m = re.search(r"-?\d+(\.\d+)?", score)
            score = float(m.group()) if m else None  # e.g. "not-applicable" -> None

        if isinstance(score, (int, float)):
            score = int(round(max(SCORE_MIN, min(SCORE_MAX, score))))
            assessable = not _looks_unassessable(suggestion)
        else:
            # Non-numeric score (e.g. "n/a"): keep the note but don't average it.
            score = None
            assessable = False

        out[name] = {"score": score, "suggestion": suggestion, "assessable": assessable}

    if not out:
        return None
    comment = data.get("overall_comment") or data.get("summary") or ""
    return {"categories": out, "comment": str(comment).strip()}


def _grade_chunk(client, chunk):
    """Grade one chunk of turns. Retries once on bad JSON. Raises GradeError."""
    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(chunk)

    reply = client.chat(system_prompt, user_prompt)
    parsed = _parse_grade_reply(reply)
    if parsed:
        return parsed

    # Retry once, harder.
    _debug("first reply was not parseable JSON; retrying once")
    strict_system = system_prompt + "\n\nIMPORTANT: Output ONLY the raw JSON object. No prose, no markdown fences."
    reply = client.chat(strict_system, user_prompt)
    parsed = _parse_grade_reply(reply)
    if parsed:
        return parsed
    raise GradeError("model did not return parseable JSON after one retry")


# ===========================================================================
# Aggregation + public entry point
# ===========================================================================

# Matches throwaway, non-actionable "suggestions" the model sometimes emits.
_NON_SUGGESTION_RE = re.compile(
    r"^\W*("
    r"none|n/?a|nil|null|good job|great job|nothing|"
    r"none\s+needed|no\s+(\w+\s+)?(suggestions?|improvements?|changes?|issues?)(\s+(needed|required|observed|found))?"
    r")\W*$",
    re.I,
)


def _dedupe_suggestions(suggestions):
    """Keep distinct, non-trivial suggestions, merging near-duplicates.

    Uses word-overlap (Jaccard) so re-phrasings of the same point — e.g.
    "sentences are long" vs "some sentences are too long and could be split" —
    collapse to one, instead of repeating across panels.
    """
    def toks(s):
        return set(re.findall(r"[a-z]{4,}", s.lower()))

    out, out_toks = [], []
    for sug in suggestions:
        sug = (sug or "").strip()
        if len(sug) <= 3:
            continue
        if _NON_SUGGESTION_RE.match(sug):
            continue  # model emitted a placeholder like "None" / "None needed."
        t = toks(sug)
        if any(t and ot and len(t & ot) / len(t | ot) >= 0.55 for ot in out_toks):
            continue
        out.append(sug)
        out_toks.append(t)
        if len(out) >= MAX_SUGGESTIONS_PER_CATEGORY:
            break
    return out


def _aggregate(chunk_results):
    """Average scores per category and collect distinct suggestions.

    A category entry the model flagged as unassessable (e.g. "no code provided")
    is excluded from that category's score average — its attached number is not
    trustworthy. A category with no assessable entries at all scores None ("n/a").
    """
    entries = {name: [] for name in CATEGORY_NAMES}  # list of entry dicts
    comments = []
    for res in chunk_results:
        for name, entry in res["categories"].items():
            entries[name].append(entry)
        if res.get("comment"):
            comments.append(res["comment"])

    categories = {}
    per_cat_avgs = []
    for name in CATEGORY_NAMES:
        items = entries[name]
        assessable = [e for e in items if e.get("assessable", True)]
        if assessable:
            avg = int(round(sum(e["score"] for e in assessable) / len(assessable)))
            per_cat_avgs.append(avg)
            sugg = _dedupe_suggestions(e["suggestion"] for e in assessable)
        else:
            avg = None
            # Show the model's own "couldn't assess" notes, or a default.
            sugg = _dedupe_suggestions(e["suggestion"] for e in items) or \
                ["Not assessed — no relevant content for this category in the sampled turns."]
        categories[name] = {"score": avg, "suggestions": sugg}

    overall = int(round(sum(per_cat_avgs) / len(per_cat_avgs))) if per_cat_avgs else None
    summary = max(comments, key=len) if comments else ""
    return categories, overall, summary


def grade(parsed, client, *, max_turns=MAX_TURNS, chunk_size=CHUNK_SIZE, on_progress=None):
    """Grade a parsed export with a ModelClient (local Ollama or cloud API).

    `client` may also be a plain string for backward-compatibility (treated as a
    local Ollama model name). `on_progress(done, total, note)` is called after
    each chunk. Always returns a result dict; never raises.
    """
    if isinstance(client, str):
        client = make_ollama_client(client)

    result = {
        "model": client.describe(),
        "backend": client.kind,
        "provider": parsed.get("provider", "unknown"),
        "turns_graded": 0,
        "chunks_total": 0,
        "chunks_ok": 0,
        "chunks_failed": 0,
        "categories": {name: {"score": None, "suggestions": []} for name in CATEGORY_NAMES},
        "overall": None,
        "summary": "",
        "errors": [],
    }

    turns = build_turns(parsed, max_turns=max_turns)
    if not turns:
        result["errors"].append("No gradable {prompt, answer} turns were found.")
        return result

    chunks = list(_chunks(turns, chunk_size))
    result["turns_graded"] = len(turns)
    result["chunks_total"] = len(chunks)

    chunk_results = []
    for idx, chunk in enumerate(chunks, 1):
        note = f"chunk {idx}/{len(chunks)} ({len(chunk)} turns)"
        try:
            chunk_results.append(_grade_chunk(client, chunk))
            result["chunks_ok"] += 1
        except GradeError as exc:
            result["chunks_failed"] += 1
            result["errors"].append(f"chunk {idx}: {exc}")
            _debug(f"chunk {idx} failed: {exc}")
        if on_progress:
            try:
                on_progress(idx, len(chunks), note)
            except Exception:
                pass

    if chunk_results:
        categories, overall, summary = _aggregate(chunk_results)
        result["categories"] = categories
        result["overall"] = overall
        result["summary"] = summary
    elif not result["errors"]:
        result["errors"].append("Grading produced no results.")
    return result


# ===========================================================================
# Standalone test entry point  (Module 2 can be tested ALONE)
# ===========================================================================

def _bar(score, width=20):
    if score is None:
        return "[" + "?" * width + "]"
    filled = int(round(score / 100 * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _main(argv):
    import argparse

    ap = argparse.ArgumentParser(
        description="Module 2 standalone test: parse an export and grade it via local Ollama."
    )
    ap.add_argument("path", help="path to a chat export file or folder")
    ap.add_argument("--model", help="model name (local Ollama, or API model)")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS, help=f"sampling cap (default {MAX_TURNS})")
    ap.add_argument("--host", default=OLLAMA_HOST, help=f"Ollama host (default {OLLAMA_HOST})")
    ap.add_argument("--api", help="use a cloud API provider: " + ", ".join(sorted(API_PRESETS)))
    ap.add_argument("--api-base", help="custom OpenAI-compatible base URL")
    ap.add_argument("--api-key", help="API key (else read from env)")
    args = ap.parse_args(argv[1:])

    # Module 1 provides the input.
    try:
        import parser as parser_module
    except Exception as exc:
        print(f"Could not import parser.py (Module 1): {exc}")
        return 1

    print(f"Parsing: {args.path}")
    parsed = parser_module.parse_path(args.path)
    convs = parsed.get("conversations", [])
    total_msgs = sum(len(c["messages"]) for c in convs)
    print(f"  provider={parsed['provider']}  conversations={len(convs)}  messages={total_msgs}")
    if not convs:
        print("Nothing to grade.")
        return 0

    # Build the model client: cloud API if requested, else local Ollama.
    if args.api or args.api_base:
        try:
            client = make_api_client(provider=args.api, model=args.model,
                                     api_key=args.api_key, base_url=args.api_base)
        except ValueError as exc:
            print(f"\nAPI config error: {exc}")
            return 1
    else:
        if not check_ollama(args.host):
            print(f"\nOllama is not reachable at {args.host}.")
            print("Start it with:  ollama serve")
            return 1
        model = args.model
        if not model:
            installed = list_installed_models(args.host)
            if not installed:
                print("\nNo Ollama models installed. e.g.:  ollama pull llama3.2")
                return 1
            model = installed[0]
            print(f"  no --model given, using first installed: {model}")
        client = make_ollama_client(model, host=args.host)

    turns = build_turns(parsed, max_turns=args.max_turns)
    print(f"\nGrading {len(turns)} sampled turns with {client.describe()} "
          f"(~{(len(turns) + CHUNK_SIZE - 1) // CHUNK_SIZE} requests)...\n")

    def on_progress(done, total, note):
        print(f"  [{done}/{total}] graded {note}")

    result = grade(parsed, client, max_turns=args.max_turns, on_progress=on_progress)

    print("\n" + "=" * 64)
    print(f"  RESULTS — model: {result['model']}   provider: {result['provider']}")
    print(f"  turns graded: {result['turns_graded']}   "
          f"chunks ok/failed: {result['chunks_ok']}/{result['chunks_failed']}")
    print("=" * 64)

    for name in CATEGORY_NAMES:
        cat = result["categories"][name]
        score = cat["score"]
        score_txt = f"{score:>3}/100" if score is not None else "  n/a"
        print(f"\n{name:<22} {score_txt}  {_bar(score)}")
        for sug in cat["suggestions"]:
            print(f"    • {sug}")

    print("\n" + "-" * 64)
    ov = result["overall"]
    print(f"  OVERALL: {ov if ov is not None else 'n/a'}/100   {_bar(ov)}")
    if result["summary"]:
        print(f"  Summary: {result['summary']}")
    if result["errors"]:
        print(f"\n  Notes/errors ({len(result['errors'])}):")
        for e in result["errors"]:
            print(f"    - {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
