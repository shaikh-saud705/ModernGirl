"""
cli.py — Module 3 of "moderngirl" (AI Chat History Grader).

The real command:  moderngirl <path-to-export>

Ties Module 1 (parser) and Module 2 (grader) together into a polished terminal
experience:
  1. verify Ollama is running (tell the user how to start it if not),
  2. detect installed models and let the user pick one (or use --model),
  3. parse the export and show what was found,
  4. grade it with live progress,
  5. print a category score table + a suggestions panel per category.

Output uses `rich` when available and falls back to plain text otherwise, so the
tool runs even before dependencies are installed.

Privacy: the raw chat history lives only in memory during the run. It is never
written to disk and never logged — only scores and suggestions are displayed.
"""

from __future__ import annotations

import argparse
import datetime
import getpass
import json
import os
import sys

# Make sure sibling modules (parser.py, grader.py) import whether this is run as
# `python3 cli.py ...`, or as the installed `moderngirl` console command.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import parser as chat_parser   # Module 1
import grader                  # Module 2

# --- optional pretty output -------------------------------------------------
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    from rich.text import Text
    HAS_RICH = True
    console = Console()
except Exception:  # rich not installed — plain fallback
    HAS_RICH = False
    console = None


# Lightweight, laptop-friendly models to recommend when none are installed.
RECOMMENDED_MODELS = [
    ("llama3.2",  "~2 GB · 3B — fast, runs on most laptops"),
    ("gemma2:2b", "~1.6 GB · 2B — lightest option, lower quality"),
    ("qwen2.5:7b", "~4.7 GB · 7B — more capable, needs more RAM"),
]
PRIMARY_RECOMMENDATION = "llama3.2"


# ===========================================================================
# Plain-text / rich output helpers
# ===========================================================================

def _print(msg=""):
    if HAS_RICH:
        console.print(msg)
    else:
        # Strip simple rich markup like [bold]..[/] for the plain path.
        import re
        print(re.sub(r"\[/?[a-zA-Z0-9_ #]+\]", "", str(msg)))


def info(msg):
    _print(msg)


def warn(msg):
    _print(f"[yellow]{msg}[/yellow]")


def error(msg):
    _print(f"[red]{msg}[/red]")


def banner():
    if HAS_RICH:
        console.print(Panel.fit(
            "[bold magenta]ModernGirl[/bold magenta] — AI Chat History Grader\n"
            "[dim]grade how good your AI was, from your past chats · local or cloud[/dim]",
            border_style="magenta",
        ))
    else:
        print("=" * 60)
        print("  ModernGirl — AI Chat History Grader")
        print("  grade how good your AI was, from your past chats")
        print("=" * 60)


def _tier(score):
    """Return (color, label) for a score, matching the rich palette."""
    if score is None:
        return ("dim", "n/a")
    if score >= 85:
        return ("bright_green", "excellent")
    if score >= 70:
        return ("green", "solid")
    if score >= 50:
        return ("yellow", "mediocre")
    return ("red", "weak")


def _bar(score, width=24):
    if score is None:
        return "░" * width
    filled = int(round(score / 100 * width))
    return "█" * filled + "░" * (width - filled)


# ===========================================================================
# Saved config + interactive helpers (so the key + path are easy to provide)
# ===========================================================================

def _default_config_dir():
    """Platform-native config location (Windows: %APPDATA%; else ~/.config)."""
    override = os.environ.get("MODERNGIRL_CONFIG_DIR")
    if override:
        return os.path.expanduser(override)
    if os.name == "nt":  # Windows
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return os.path.join(base, "ModernGirl")
    return os.path.expanduser("~/.config/moderngirl")


CONFIG_DIR = _default_config_dir()
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.json")


def _normalize_config(cfg):
    """Migrate the old single-key layout to per-provider keys/models.

    Lets the user save a key for EACH provider (gemini, openai, …) and switch
    between them freely without re-pasting.
    """
    if not isinstance(cfg, dict):
        return {}
    prov = cfg.get("api_provider")
    if isinstance(cfg.get("api_key"), str) and prov:
        cfg.setdefault("api_keys", {}).setdefault(prov, cfg["api_key"])
    cfg.pop("api_key", None)
    if isinstance(cfg.get("api_model"), str) and prov:
        cfg.setdefault("api_models", {}).setdefault(prov, cfg["api_model"])
    cfg.pop("api_model", None)
    cfg.setdefault("api_keys", {})
    cfg.setdefault("api_models", {})
    return cfg


LEGACY_CONFIG_DIRS = [os.path.expanduser(p) for p in
                      ("~/.config/modergirl", "~/.config/aigrade")]


def _migrate_legacy_config():
    """One-time: carry an older config (from the 'aigrade' name) into the new dir."""
    if "MODERNGIRL_CONFIG_DIR" in os.environ or os.path.exists(CONFIG_PATH):
        return
    for legacy in LEGACY_CONFIG_DIRS:
        if os.path.isfile(os.path.join(legacy, "config.json")):
            try:
                import shutil
                os.makedirs(CONFIG_DIR, exist_ok=True)
                for fn in ("config.json", "history.json"):
                    src = os.path.join(legacy, fn)
                    if os.path.isfile(src):
                        shutil.copy2(src, os.path.join(CONFIG_DIR, fn))
            except Exception:
                pass
            return


def load_config():
    """Load saved settings (backend, provider, per-provider keys/models). Never raises."""
    _migrate_legacy_config()
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return _normalize_config(data if isinstance(data, dict) else {})
    except Exception:
        return _normalize_config({})


def save_config(cfg):
    """Write settings with owner-only permissions (the API key is sensitive)."""
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2)
        try:
            os.chmod(CONFIG_PATH, 0o600)
        except Exception:
            pass
        return True
    except Exception as exc:
        error(f"Could not save config: {exc}")
        return False


def _ask(prompt, default=""):
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{prompt}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return ans or default


def prompt_for_path():
    """Ask the user for the export path when none was given on the command line."""
    if not sys.stdin.isatty():
        return None
    try:
        raw = input("Path to your chat export (file or folder): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    raw = raw.strip().strip('"').strip("'")
    return os.path.expanduser(raw) if raw else None


def run_setup():
    """Interactive wizard: save default mode + provider + API key + model once."""
    banner()
    if not sys.stdin.isatty():
        error("Setup needs an interactive terminal.")
        return 1
    info(f"Setup — saved to [bold]{CONFIG_PATH}[/bold] (owner-only).\n")
    cfg = load_config()

    choice = _ask("Default mode — 1) Local (private)   2) Cloud API (faster)",
                  "2" if cfg.get("backend") == "api" else "1")
    wants_api = choice.strip().lower()[:1] in ("2", "c", "a")

    if wants_api:
        cfg["backend"] = "api"
        saved = [p for p, k in cfg.get("api_keys", {}).items() if k]
        if saved:
            info(f"Keys already saved for: [bold]{', '.join(saved)}[/bold]")
        providers = ", ".join(sorted(grader.API_PRESETS))
        provider = _ask(f"Provider ({providers})", cfg.get("api_provider", "gemini"))
        cfg["api_provider"] = provider
        has_existing = bool(cfg["api_keys"].get(provider))
        hint = "; Enter to keep existing" if has_existing else ""
        key = getpass.getpass(f"Paste your {provider} API key (hidden{hint}): ").strip()
        if key:
            cfg["api_keys"][provider] = key
        default_model = grader.DEFAULT_API_MODELS.get(provider, "")
        model = _ask(f"Model (blank = default '{default_model}')",
                     cfg["api_models"].get(provider, ""))
        if model:
            cfg["api_models"][provider] = model
        elif provider in cfg["api_models"]:
            del cfg["api_models"][provider]
    else:
        cfg["backend"] = "local"
        model = _ask("Default local model (blank = ask each run)", cfg.get("local_model", ""))
        if model:
            cfg["local_model"] = model
        elif "local_model" in cfg:
            del cfg["local_model"]

    if save_config(cfg):
        info("\n[green]✓ Saved.[/green] Now just run:  [bold]moderngirl <path>[/bold]")
        if cfg.get("backend") == "api":
            info("It'll use your saved key automatically — no need to type it again.")
    return 0


def _mask_key(k):
    if not k:
        return "****"
    return (k[:4] + "…" + k[-4:]) if len(k) > 9 else "****"


def run_list_keys():
    """Show which providers have a saved API key (masked)."""
    banner()
    cfg = load_config()
    keys = cfg.get("api_keys", {})
    if not keys:
        info("No API keys saved yet. Add one with:  [bold]moderngirl --setup[/bold]")
        return 0
    info("[bold]Saved API keys:[/bold]")
    for prov, k in keys.items():
        is_default = cfg.get("backend") == "api" and cfg.get("api_provider") == prov
        tag = "  [green](default)[/green]" if is_default else ""
        model = cfg.get("api_models", {}).get(prov, grader.DEFAULT_API_MODELS.get(prov, ""))
        info(f"  • [bold]{prov:12}[/bold] {_mask_key(k)}   [dim]{model}[/dim]{tag}")
    info("\nDelete one:  [bold]moderngirl --delete-key <provider>[/bold]   "
         "(or [bold]--delete-key all[/bold])")
    return 0


def run_delete_key(provider):
    """Delete a saved key (e.g. one pasted by mistake), or all of them."""
    banner()
    cfg = load_config()
    keys = cfg.get("api_keys", {})
    if provider == "all":
        if not keys:
            info("No saved keys to delete.")
            return 0
        cfg["api_keys"], cfg["api_models"] = {}, {}
        cfg.pop("api_provider", None)
        if cfg.get("backend") == "api":
            cfg["backend"] = "local"
        save_config(cfg)
        info("[green]✓[/green] Deleted all saved API keys.")
        return 0
    if provider not in keys:
        have = ", ".join(keys) or "none"
        warn(f"No saved key for '{provider}'. Saved providers: {have}")
        return 1
    del keys[provider]
    cfg.get("api_models", {}).pop(provider, None)
    if cfg.get("api_provider") == provider:
        remaining = list(keys)
        if remaining:
            cfg["api_provider"] = remaining[0]
        else:
            cfg.pop("api_provider", None)
            if cfg.get("backend") == "api":
                cfg["backend"] = "local"
    save_config(cfg)
    info(f"[green]✓[/green] Deleted saved key for '[bold]{provider}[/bold]'.")
    return 0


# ===========================================================================
# Grade history — save results and compare skill over time
# ===========================================================================

HISTORY_PATH = os.path.join(CONFIG_DIR, "history.json")


def load_history():
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def append_history(entry):
    hist = load_history()
    hist.append(entry)
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(HISTORY_PATH, "w", encoding="utf-8") as fh:
            json.dump(hist, fh, indent=2)
        try:
            os.chmod(HISTORY_PATH, 0o600)
        except Exception:
            pass
    except Exception as exc:
        error(f"Could not save history: {exc}")


def _result_to_entry(result, label):
    """A compact, privacy-light record (scores only — no raw chat, no quotes)."""
    return {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "label": label,
        "chat_provider": result.get("provider"),
        "grader_model": result.get("model"),
        "turns": result.get("turns_graded"),
        "scores": {n: result["categories"][n]["score"] for n in grader.CATEGORY_NAMES},
        "overall": result.get("overall"),
    }


def _latest_for_label(label):
    matches = [h for h in load_history() if h.get("label") == label]
    return matches[-1] if matches else None


def _fmt(v):
    return str(v) if v is not None else "n/a"


def _delta(old, new):
    if old is None or new is None:
        return "[dim]—[/dim]"
    d = new - old
    if d > 0:
        return f"[green]▲{d}[/green]"
    if d < 0:
        return f"[red]▼{abs(d)}[/red]"
    return "[dim]=[/dim]"


def _delta_plain(old, new):
    if old is None or new is None:
        return "-"
    d = new - old
    return f"+{d}" if d > 0 else (str(d) if d < 0 else "=")


def save_and_compare(result, parsed, label):
    """Save this grade and, if a previous one exists for the label, show progress."""
    entry = _result_to_entry(result, label)
    prior = _latest_for_label(label)
    append_history(entry)
    _show_comparison(entry, prior)


def _show_comparison(entry, prior):
    label = entry["label"]
    if not prior:
        info(f"\n[green]✓ Saved[/green] this grade as '[bold]{label}[/bold]'. "
             "It's the first one — next time I'll show how it changed. 📈")
        return

    when = (prior.get("ts") or "?")[:10]
    ov_old, ov_new = prior.get("overall"), entry.get("overall")
    if HAS_RICH:
        from rich.table import Table as _Table
        t = _Table(title=f"Progress vs your last '{label}' grade ({when})",
                   title_style="bold", title_justify="left")
        t.add_column("Category"); t.add_column("Then", justify="right")
        t.add_column("Now", justify="right"); t.add_column("Δ", justify="right")
        for name in grader.CATEGORY_NAMES:
            o = prior.get("scores", {}).get(name)
            n = entry["scores"].get(name)
            t.add_row(name, _fmt(o), _fmt(n), _delta(o, n))
        t.add_row("[bold]OVERALL[/bold]", f"[bold]{_fmt(ov_old)}[/bold]",
                  f"[bold]{_fmt(ov_new)}[/bold]", _delta(ov_old, ov_new))
        console.print(t)
        if ov_old is not None and ov_new is not None:
            d = ov_new - ov_old
            if d > 0:
                console.print(f"[green]📈 Up {d} points since last time — improving![/green]")
            elif d < 0:
                console.print(f"[red]📉 Down {abs(d)} points since last time.[/red]")
            else:
                console.print("[dim]→ Same overall as last time.[/dim]")
    else:
        print(f"\nProgress vs last '{label}' grade ({when}):")
        for name in grader.CATEGORY_NAMES:
            o = prior.get("scores", {}).get(name)
            n = entry["scores"].get(name)
            print(f"  {name:<20} {_fmt(o):>4} -> {_fmt(n):>4}  {_delta_plain(o, n)}")
        print(f"  {'OVERALL':<20} {_fmt(ov_old):>4} -> {_fmt(ov_new):>4}  {_delta_plain(ov_old, ov_new)}")


def run_history(label):
    """Show saved grade history — all labels, or one label's trend over time."""
    banner()
    hist = load_history()
    if not hist:
        info("No grade history yet — grade an export first (then it's saved automatically).")
        return 0

    if label is None:
        groups = {}
        for h in hist:
            groups.setdefault(h.get("label", "?"), []).append(h)
        info("[bold]Your grade history[/bold]:")
        for lab, rows in sorted(groups.items()):
            latest = rows[-1]
            info(f"  • [bold]{lab}[/bold] — {len(rows)} grade(s), latest overall "
                 f"[bold]{_fmt(latest.get('overall'))}[/bold] ({(latest.get('ts') or '?')[:10]})")
        info("\nSee one label's trend:  [bold]moderngirl --history <label>[/bold]")
        return 0

    rows = [h for h in hist if h.get("label") == label]
    if not rows:
        labels = ", ".join(sorted({h.get("label", "?") for h in hist}))
        warn(f"No history for '{label}'. Available labels: {labels}")
        return 1

    if HAS_RICH:
        from rich.table import Table as _Table
        t = _Table(title=f"'{label}' over time", title_style="bold", title_justify="left")
        t.add_column("When")
        for n in grader.CATEGORY_NAMES:
            t.add_column(n.split()[0], justify="right")
        t.add_column("Overall", justify="right", style="bold")
        for h in rows:
            cells = [(h.get("ts") or "?")[:16].replace("T", " ")]
            for n in grader.CATEGORY_NAMES:
                cells.append(_fmt(h.get("scores", {}).get(n)))
            cells.append(_fmt(h.get("overall")))
            t.add_row(*cells)
        console.print(t)
        if len(rows) > 1:
            first, last = rows[0], rows[-1]
            console.print(f"Overall since first grade: {_delta(first.get('overall'), last.get('overall'))}")
    else:
        for h in rows:
            print(f"  {(h.get('ts') or '?')[:16]}  overall {_fmt(h.get('overall'))}")
    return 0


# ===========================================================================
# Ollama checks + model selection
# ===========================================================================

def ensure_ollama(host):
    if grader.check_ollama(host):
        return True
    error(f"\nOllama is not reachable at {host}.")
    info("Start it in another terminal with:")
    info("    [bold]ollama serve[/bold]")
    info("Then re-run moderngirl. (Ollama: https://ollama.com)")
    return False


def _print_no_models():
    error("\nNo Ollama models are installed.")
    info("Install a small, capable model to get started — recommended:")
    info(f"    [bold]ollama pull {PRIMARY_RECOMMENDATION}[/bold]")
    info("\nOther good options:")
    for name, note in RECOMMENDED_MODELS:
        info(f"    • [bold]{name}[/bold]  [dim]{note}[/dim]")
    info("\nThen re-run:  [bold]moderngirl <path>[/bold]")


def _resolve_model(requested, installed):
    """Map a user-supplied model name onto an installed one (tolerant of tags)."""
    if requested in installed:
        return requested
    # 'llama3.2' should match installed 'llama3.2:latest'.
    if ":" not in requested:
        for m in installed:
            if m == requested or m.split(":")[0] == requested:
                return m
        if f"{requested}:latest" in installed:
            return f"{requested}:latest"
    return None


def choose_model(args):
    """Decide which model to use. Returns a model name, or None to abort."""
    installed = grader.list_installed_models(args.host)

    if args.model:
        resolved = _resolve_model(args.model, installed) if installed else args.model
        if resolved is None:
            error(f"\nModel '{args.model}' is not installed.")
            if installed:
                info("Installed models:")
                for m in installed:
                    info(f"    • {m}")
            info(f"\nInstall it with:  [bold]ollama pull {args.model}[/bold]")
            return None
        return resolved

    if not installed:
        _print_no_models()
        return None

    if len(installed) == 1:
        info(f"Using the only installed model: [bold]{installed[0]}[/bold]")
        return installed[0]

    # Multiple models: pick interactively, unless we can't / shouldn't.
    if args.yes or not sys.stdin.isatty():
        info(f"Auto-selected model: [bold]{installed[0]}[/bold]  [dim](pass --model to choose)[/dim]")
        return installed[0]

    info("\nInstalled models:")
    for i, m in enumerate(installed, 1):
        info(f"  [bold]{i}[/bold]) {m}")
    while True:
        try:
            choice = input(f"Pick a model [1-{len(installed)}] (default 1): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not choice:
            return installed[0]
        if choice.isdigit() and 1 <= int(choice) <= len(installed):
            return installed[int(choice) - 1]
        warn("Please enter a valid number.")


# ===========================================================================
# Report rendering
# ===========================================================================

def render_report(result):
    model = result["model"]
    provider = result["provider"]

    if HAS_RICH:
        console.rule(f"[bold]Results[/bold] · {provider} · model: {model}")

        table = Table(show_header=True, header_style="bold", expand=False)
        table.add_column("Category", style="bold", no_wrap=True)
        table.add_column("Score", justify="right")
        table.add_column("")  # bar
        table.add_column("", style="dim")  # label
        for name in grader.CATEGORY_NAMES:
            score = result["categories"][name]["score"]
            color, label = _tier(score)
            score_txt = f"{score}/100" if score is not None else "n/a"
            table.add_row(name, f"[{color}]{score_txt}[/{color}]",
                          f"[{color}]{_bar(score)}[/{color}]", label)
        console.print(table)

        # Overall.
        ov = result["overall"]
        ov_color, _ = _tier(ov)
        ov_txt = f"{ov}/100" if ov is not None else "n/a"
        console.print(Panel(
            f"[{ov_color}]OVERALL  {ov_txt}[/{ov_color}]   [{ov_color}]{_bar(ov)}[/{ov_color}]"
            + (f"\n[dim]{result['summary']}[/dim]" if result.get("summary") else ""),
            border_style=ov_color,
        ))

        # One panel of suggestions per category.
        for name in grader.CATEGORY_NAMES:
            cat = result["categories"][name]
            score = cat["score"]
            color, _ = _tier(score)
            score_txt = f"{score}/100" if score is not None else "n/a"
            body = Text()
            if cat["suggestions"]:
                for sug in cat["suggestions"]:
                    body.append("• ", style=color)
                    body.append(sug + "\n")
            else:
                body.append("No suggestions.", style="dim")
            console.print(Panel(body, title=f"{name} — {score_txt}", title_align="left",
                                border_style=color))

        if result.get("errors"):
            console.print(Panel(
                "\n".join(f"- {e}" for e in result["errors"]),
                title="Notes", border_style="yellow", title_align="left"))
        return

    # ---- plain fallback ----
    print("\n" + "=" * 64)
    print(f"  RESULTS — provider: {provider}   model: {model}")
    print("=" * 64)
    for name in grader.CATEGORY_NAMES:
        cat = result["categories"][name]
        score = cat["score"]
        score_txt = f"{score:>3}/100" if score is not None else "  n/a"
        print(f"\n{name:<22} {score_txt}  [{_bar(score, 20)}]")
        for sug in cat["suggestions"]:
            print(f"    • {sug}")
    print("\n" + "-" * 64)
    ov = result["overall"]
    print(f"  OVERALL: {ov if ov is not None else 'n/a'}/100   [{_bar(ov, 20)}]")
    if result.get("summary"):
        print(f"  Summary: {result['summary']}")
    if result.get("errors"):
        print(f"\n  Notes ({len(result['errors'])}):")
        for e in result["errors"]:
            print(f"    - {e}")


# ===========================================================================
# Main
# ===========================================================================

def build_parser():
    ap = argparse.ArgumentParser(
        prog="moderngirl",
        description="Grade your AI chat-history exports locally with an Ollama model.",
        epilog="Everything runs on your machine. Your chats never leave it.",
    )
    ap.add_argument("path", nargs="?",
                    help="path to a chat export file or folder (zip/json/jsonl/html). "
                         "If omitted, you'll be asked for it.")
    ap.add_argument("--model", help="model name (local Ollama model, or API model)")
    ap.add_argument("--max-turns", type=int, default=grader.MAX_TURNS,
                    help=f"cap on interaction turns analysed (default {grader.MAX_TURNS})")
    ap.add_argument("--host", default=grader.OLLAMA_HOST,
                    help=f"Ollama host (default {grader.OLLAMA_HOST})")
    ap.add_argument("-y", "--yes", action="store_true",
                    help="don't prompt; auto-pick the first installed model")
    ap.add_argument("--plain", action="store_true", help="disable rich formatting")
    ap.add_argument("--setup", action="store_true",
                    help="run the setup wizard (save provider, API key, model once)")
    ap.add_argument("--local", action="store_true",
                    help="force local mode even if a cloud default is saved")

    hist = ap.add_argument_group("grade history (save + compare over time)")
    hist.add_argument("--label", help="tag this grade (default: the chat's provider, e.g. 'claude')")
    hist.add_argument("--no-save", action="store_true", help="don't save this grade to history")
    hist.add_argument("--history", nargs="?", const="__ALL__", default=None, metavar="LABEL",
                      help="show saved grades (optionally just one label) and exit")

    keys = ap.add_argument_group("API key management")
    keys.add_argument("--list-keys", action="store_true", help="list saved API keys (masked)")
    keys.add_argument("--delete-key", metavar="PROVIDER",
                      help="delete a saved key (a provider name, or 'all')")

    cloud = ap.add_argument_group("cloud API mode (faster, but sends chats to the provider)")
    cloud.add_argument("--api", metavar="PROVIDER",
                       help="grade via a cloud API instead of local: "
                            + ", ".join(sorted(grader.API_PRESETS)))
    cloud.add_argument("--api-base", help="custom OpenAI-compatible base URL")
    cloud.add_argument("--api-key", help="API key (else env var or saved config)")
    return ap


def _make_client(args, cfg):
    """Return (client, None) or (None, exit_code).

    Backend precedence: explicit flags > saved config > local default.
    The API key comes from --api-key > env var > saved config > interactive prompt.
    """
    use_api = bool(args.api or args.api_base)
    if not use_api and not args.local and not args.model and cfg.get("backend") == "api":
        use_api = True          # honour a saved cloud default
    if args.local:
        use_api = False

    if use_api:
        provider = args.api or cfg.get("api_provider")
        base = args.api_base or cfg.get("api_base")
        model = args.model or cfg.get("api_models", {}).get(provider)
        key = (args.api_key or grader._env_api_key(provider or "")
               or cfg.get("api_keys", {}).get(provider))

        # Still no key? Offer to paste it (hidden) and optionally remember it.
        if not key and sys.stdin.isatty():
            warn(f"No API key found for '{provider or base}'.")
            entered = getpass.getpass(f"Paste your {provider or 'API'} key (hidden): ").strip()
            if entered:
                key = entered
                if _ask("Save this key for next time? (y/N)", "N").lower().startswith("y"):
                    cfg["backend"] = "api"
                    if provider:
                        cfg["api_provider"] = provider
                        cfg.setdefault("api_keys", {})[provider] = key
                    save_config(cfg)
                    info(f"Saved to {CONFIG_PATH}")

        try:
            client = grader.make_api_client(provider=provider, model=model,
                                            api_key=key, base_url=base)
        except ValueError as exc:
            error(f"\nCloud API setup problem: {exc}")
            info("Tip: run [bold]moderngirl --setup[/bold] once to save your provider + key.")
            return None, 1
        info(f"Using cloud API: [bold]{client.describe()}[/bold]")
        warn("Privacy note: in API mode your chat text is sent to the provider to be graded.")
        return client, None

    # Local (default).
    if not ensure_ollama(args.host):
        return None, 1
    if not args.model and cfg.get("local_model"):
        args.model = cfg["local_model"]   # use the saved local model
    model = choose_model(args)
    if model is None:
        return None, 1
    return grader.make_ollama_client(model, host=args.host), None


def main(argv=None):
    global HAS_RICH
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    if args.plain:
        HAS_RICH = False

    # Command modes that do one thing and exit.
    if args.setup:
        return run_setup()
    if args.list_keys:
        return run_list_keys()
    if args.delete_key:
        return run_delete_key(args.delete_key)
    if args.history is not None:
        return run_history(None if args.history == "__ALL__" else args.history)

    banner()
    cfg = load_config()

    # Resolve the export path — ask for it if not provided.
    path = args.path or prompt_for_path()
    if not path:
        error("\nNo export path given.")
        info("Usage:  [bold]moderngirl <path-to-export>[/bold]   "
             "(first time? run [bold]moderngirl --setup[/bold])")
        return 1
    args.path = os.path.expanduser(path)
    if not os.path.exists(args.path):
        error(f"\nPath not found: {args.path}")
        return 1

    # 1) + 2) Choose backend (local Ollama by default, or saved/cloud API).
    client, exit_code = _make_client(args, cfg)
    if client is None:
        return exit_code

    # 3) Parse (Module 1).
    if HAS_RICH:
        with console.status("[bold]Reading export…[/bold]", spinner="dots"):
            parsed = chat_parser.parse_path(args.path)
    else:
        print("Reading export…")
        parsed = chat_parser.parse_path(args.path)

    convs = parsed.get("conversations", [])
    total_msgs = sum(len(c["messages"]) for c in convs)
    if not convs:
        error("\nNo parseable chat history found at that path.")
        info("Supported: ChatGPT/Claude/Gemini exports (zip, conversations.json, jsonl, or html).")
        return 1
    info(f"\nFound [bold]{len(convs)}[/bold] conversation(s), "
         f"[bold]{total_msgs}[/bold] message(s)  ·  provider: [bold]{parsed['provider']}[/bold]")

    # 4) Grade (Module 2) with live progress.
    turns = grader.build_turns(parsed, max_turns=args.max_turns)
    if not turns:
        error("\nNo gradable {prompt → answer} turns were found.")
        return 1
    n_chunks = (len(turns) + grader.CHUNK_SIZE - 1) // grader.CHUNK_SIZE
    info(f"Grading [bold]{len(turns)}[/bold] sampled turn(s) "
         f"in [bold]{n_chunks}[/bold] chunk(s) with [bold]{client.describe()}[/bold] …")

    if HAS_RICH:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} chunks"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Grading", total=n_chunks)

            def on_progress(done, total, note):
                progress.update(task, completed=done, description=f"Grading [dim]{note}[/dim]")

            result = grader.grade(parsed, client, max_turns=args.max_turns, on_progress=on_progress)
    else:
        def on_progress(done, total, note):
            print(f"  [{done}/{total}] {note}")
        result = grader.grade(parsed, client, max_turns=args.max_turns, on_progress=on_progress)

    # 5) Report. If EVERYTHING failed, say why clearly instead of an all-n/a table.
    if result["chunks_ok"] == 0 and result.get("errors"):
        _report_total_failure(result, args)
        return 2

    render_report(result)

    # Save this grade + show progress vs the last grade with the same label.
    if result.get("overall") is not None and not args.no_save:
        label = args.label or parsed.get("provider") or "chat"
        save_and_compare(result, parsed, label)

    return 0 if result.get("overall") is not None else 2


def _report_total_failure(result, args):
    """Explain a complete grading failure (bad key, quota, server down, …)."""
    first = result["errors"][0]
    low = first.lower()
    error("\n✗ Grading failed — no results were produced.")
    info(f"Reason: {first}")
    if "429" in first or "quota" in low or "rate" in low:
        warn("→ The API hit a rate/quota limit. Wait a bit, switch the model, "
             "or try another provider (e.g. [bold]--api groq[/bold]).")
    elif "401" in first or "403" in first or "unauth" in low or "api key" in low:
        warn("→ The API key looks invalid or unauthorized. Double-check the key and provider.")
    elif any(w in low for w in ("connection", "refused", "unreachable", "failed", "timed out")):
        if args.api or args.api_base:
            warn("→ Could not reach the API — check your internet connection.")
        else:
            warn("→ Could not reach Ollama. Is [bold]ollama serve[/bold] running?")
    else:
        warn("→ The model returned unusable output. Try a different or bigger model.")


if __name__ == "__main__":
    raise SystemExit(main())
