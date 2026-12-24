#!/usr/bin/env python3
"""Leak gate: fail when private names, paths, ids, secrets or third-party marks are in the tree.

Scans file CONTENTS and file NAMES (and optionally a git history) against block rules, then drops a
finding only when an allowlist entry covers it. An allowlist entry names a category, the paths it
applies to, and optionally the exact text it covers: the matched span must lie inside one match of
that text on the same line, so a modified copy next to an approved one still fails.

Two sets of rules run:

- the generic rules in this file: home folders, IP addresses, secrets and credential files, ticket-id
  shapes, the upstream and competitor marks, the example theme's look, and the owner's account (allowed
  only where it belongs);
- private terms (people, internal tools, internal id formats) are never written into this repository.
  They load at run time from a file kept outside it: `--private-terms PATH`, or the path in the
  THE_CLIPPER_LEAK_TERMS environment variable. One regex per line, compiled case-insensitively; a line
  starting with `#` is a comment. Without a file the gate prints a warning and runs the generic rules
  only. A release run must pass the file (docs/RELEASING.md).

    python3 scripts/leak_gate.py --private-terms PATH    scan the tracked + new files of this checkout
    python3 scripts/leak_gate.py --root DIR              scan DIR (a checkout or an export, no .git needed)
    python3 scripts/leak_gate.py --only engine docs      limit to these paths
    python3 scripts/leak_gate.py --history HEAD --base REV --patches
                                                         check author/committer, messages and added lines
                                                         of the commits after REV

A file that starts with a UTF-8, UTF-16 or UTF-32 byte-order mark is scanned twice: decoded by the mark (when that
decodes cleanly) and as the bytes after the mark read as UTF-8, NUL bytes dropped. Any other file with a NUL byte in
its first 8 KB is binary, and only its name is scanned. The export allows a binary file (that, or a file whose mark
does not decode cleanly) only when its path and SHA-256 are listed in scripts/public-binaries.txt.

Exit 0 = clean, 1 = findings, 2 = bad usage or an unreadable private-terms file. Standard library only
(Python 3.9+). The rule source must not match its own rules: patterns are written so their text does not
contain what they match, and the unit tests scan this file with the gate.
"""
from __future__ import annotations

import argparse
import codecs
import fnmatch
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Optional, Sequence, Tuple

# --- rules ---------------------------------------------------------------------------------------

# The owner's account name, written in two pieces so this file does not contain it whole.
HANDLE = "smoke" + "ysrh"
NOREPLY_ID = "209850232"
NOREPLY_EMAIL = f"{NOREPLY_ID}+{HANDLE}@users.noreply.github.com"
DEFAULT_IDENTITY = f"{HANDLE} <{NOREPLY_EMAIL}>"
# Committer set by GitHub's web UI and merge button.
GITHUB_COMMITTER = "GitHub <noreply@github.com>"

# Text a finding may be skipped for, by category (see Allow).
CREDIT_LINE = r"Based on Bridge" + r"Clip by Bridge" + r"Mind \(MIT\)"

SLUG = r"[a-z0-9][a-z0-9._-]*"
# One IPv4 literal: four octets 0-255, not part of a longer dotted number or a word.
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IPV4 = rf"(?<![\w.]){_OCTET}(?:\.{_OCTET}){{3}}(?![\w-]|\.\d)"

PRIVATE_TERMS_ENV = "THE_CLIPPER_LEAK_TERMS"
PRIVATE_CATEGORY = "private_term"


@dataclass(frozen=True)
class Rule:
    category: str
    pattern: str
    flags: int = 0
    scope: str = "both"  # "content", "path" or "both"


RULES: tuple[Rule, ...] = (
    Rule("upstream_name", r"bridge.?clip|bridge.?mind", re.I),
    Rule("competitor_mark", r"opus.?clip|opus\.pro", re.I),
    Rule("owner", HANDLE, re.I),
    Rule("grind_squad", r"grind\s?squad", re.I),
    Rule(
        "home_path",
        r"/home/[A-Za-z][\w.-]*|(?<![\w.~-])/roo[t](?![\w.-])|/Users/[A-Za-z](?:[\w.' -]*[\w.])?"
        r"|[A-Za-z]:\\{1,2}Users\\{1,2}",
    ),
    Rule("network_address", IPV4 + r"|\.ts\.net\b", re.I),
    Rule(
        "channel_id",
        r"\bUC(?=[A-Za-z0-9_-]*[a-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{22}\b"
        r"|\bPL(?=[A-Za-z0-9_-]*[a-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{16,40}\b"
        r"|youtube\.com/(?:@|channel/|c/)|tiktok\.com/@",
    ),
    Rule("card_id", r"(?<![\w&])#\d{3,5}\b|\btask-\d{4}\b|\bcard #?\d{3,5}\b", re.I),
    Rule(
        "secret",
        r"\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"
        r"|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{35}|\bxox[abpr]-[A-Za-z0-9-]{10,}|\bya29\.[A-Za-z0-9_-]{20,}"
        r"|\b1//0[A-Za-z0-9_-]{30,}|\beyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.|\bsk_live_[A-Za-z0-9]{20,}"
        r"|\bGOCSPX-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KE[Y]-----"
        # A password in a URL, a Telegram bot token, Discord and Slack webhook addresses.
        r"|(?i:\b[a-z][a-z0-9+.-]*://[^/\s:@'\"`]+:[^/\s@'\"`]+@)|\b\d{8,10}:AA[A-Za-z0-9_-]{30,}"
        r"|(?i:discord(?:app)?\.com/api/webhooks/|hooks\.slack\.com)",
        scope="content",
    ),
    Rule(
        "personal_email",
        r"[\w.+-]+@(?:gmail|googlemail|outlook|hotmail|yahoo|icloud|proton|protonmail)\.[a-z.]+",
        re.I,
        scope="content",
    ),
    Rule("sound_file", r"\.wav$|\.mp3$|\.flac$", re.I, scope="path"),
    Rule(
        "credential_file",
        r"(?:^|/)\.env(?:\.(?!example$)[^/]*)?$|\.(?:pem|p8|p12|pfx|key)$|(?:^|/)(?:\.npmrc|\.pypirc|id_rsa|id_ed25519)$"
        r"|release-public-key|credentials[^/]*\.json$",
        re.I,
        scope="path",
    ),
    Rule(
        "brand_look",
        r"night[ _-]?plat[e]|spark[ _-]?po[p]|shorts[ _-]?san[s]|#FBA10[2]|#110F2[E]|#0E0E1[2]|#F2F3F[1]"
        r"|0xFBA10[2]|0x110F2[E]",
        re.I,
    ),
)

CATEGORIES = tuple(dict.fromkeys(rule.category for rule in RULES))


@dataclass(frozen=True)
class Allow:
    """Skip a finding of `category` in files matching one of `paths` (fnmatch on the posix path).

    With `text`, the match must also lie inside a match of that regex on the same line (for a path
    finding: inside a match of it in the path). Without it, the whole file is allowed for the category.
    """

    category: str
    paths: tuple[str, ...]
    text: Optional[str] = None


# The example theme: the one place the neutral default look may name its own palette and font.
THEME_PATHS = (
    "engine/assets/themes/*",
    "engine/assets/fonts/Shorts" + "Sans-*",
    "engine/THIRD_PARTY_NOTICES.md",
    "engine/tests/test_theme_*.py",
    "docs/themes.md",
    "scripts/build_shorts_" + "sans.py",
)
# The pipeline's example theme (shorts/themes/) and the tests that render it.
_NP = "night" + "-plate"
SHORTS_THEME_PATHS = (
    "shorts/themes/" + _NP + "/*",
    "shorts/themes/README.md",
    "shorts/tests/test_themes.py",
    "shorts/tests/test_brand.py",
    "shorts/tests/theme_fixtures.py",
)
# Upstream's licence and notice files carry the upstream names verbatim: attribution, not a leak.
NOTICE_PATHS = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "engine/LICENSE", "engine/THIRD_PARTY_NOTICES.md")
CREDIT_PATHS = ("README.md", "NOTICE", "src/shared/brand.ts", "package.json")
# The review lists of the export: one path per line, optionally after its SHA-256.
LIST_PATHS = ("scripts/public-draft-manifest.txt", "scripts/public-binaries.txt")
UPSTREAM_TESTS = ("bridge/test_*.py", "engine/tests/*", "tests/*")
# Upstream's network-guard tests: these exact lines (leading and trailing space aside) may carry IPv4 literals.
NETWORK_FIXTURES: dict[str, tuple[str, ...]] = {
    'bridge/test_audit_bridge.py': (
        r'"100\.64\.0\.1", "169\.254\.169\.254", "198\.18\.0\.1", "255\.255\.255\.255"\),',
        r'socket\.AF_INET6: \("::", "::1", "::ffff:127\.0\.0\.1", "::ffff:7f00:1", "::ffff:10\.0\.0\.1",',
        r'answers = \[\(socket\.AF_INET, socket\.SOCK_STREAM, 6, "", \("93\.184\.216\.34", 443\)\)\]',
        r'self\.assertEqual\(_public_address\(sock, \("public\.example", 443\)\), \("93\.184\.216\.34", 443\)\)',
        r'mixed = answers \+ \[\(socket\.AF_INET, socket\.SOCK_STREAM, 6, "", \("10\.0\.0\.5", 443\)\)\]',
    ),
    'bridge/test_bridge_runner.py': (
        r'secret = "socks5h://user:secret-pass@10\.0\.0\.1:1 /Users/someone/private\.mp4"',
    ),
    'bridge/test_network_guard.py': (
        r'for host in \("127\.0\.0\.1", "10\.0\.0\.1", "169\.254\.169\.254", "192\.168\.1\.2"\):',
        r'self\.assertEqual\(_public_address\(sock, \("8\.8\.8\.8", 443\)\), \("8\.8\.8\.8", 443\)\)',
        r'private = \[\(socket\.AF_INET, socket\.SOCK_STREAM, 6, "", \("10\.1\.2\.3", 443\)\)\]',
        r'public = \[\(socket\.AF_INET, socket\.SOCK_STREAM, 6, "", \("8\.8\.8\.8", 443\)\)\]',
        r'self\.assertEqual\(_public_address\(sock, \("public\.example", 443\)\), \("8\.8\.8\.8", 443\)\)',
        r'self\.assertEqual\(result, \("8\.8\.8\.8", 443\)\)',
        r'self\.assertEqual\(addresses, \[\("8\.8\.8\.8", 443\)\]\)',
    ),
    'engine/tests/test_audit_infra.py': (
        r'with patch\.object\(network_policy\.socket, "getaddrinfo", return_value=_answer\("93\.184\.216\.34"\)\):',
        r'assert pinned\.url == "https://93\.184\.216\.34/a/b\?c=d"',
        r'for address, family in \[\("::ffff:127\.0\.0\.1", socket\.AF_INET6\), \("::ffff:169\.254\.169\.254", socket\.AF_INET6\),',
        r'\("198\.18\.0\.1", socket\.AF_INET\), \("192\.0\.0\.8", socket\.AF_INET\)\]:',
        r'mixed = _answer\("93\.184\.216\.34"\) \+ _answer\("10\.0\.0\.5"\)',
    ),
    'engine/tests/test_network_policy.py': (
        r'with patch\("clip_engine\.network_policy\.socket\.getaddrinfo", return_value=_answer\("8\.8\.8\.8"\)\):',
    ),
    'engine/tests/test_webhook_response_security.py': (
        r'"https://8\.8\.8\.8/notify", "callback\.example", "callback\.example",',
    ),
    'tests/main/audit-pipeline.test.cjs': (
        r"OPENROUTER_API_KEY: 'stale-process-key', AWS_SECRET_ACCESS_KEY: 'aws', THE_CLIPPER_API_KEY: 'server', YTDLP_PROXIES: 'socks5h://u:p@10\.0\.0\.1:1'",
    ),
    'tests/main/security.test.cjs': (
        r"'dns/promises': \{ lookup: async \(host\) => \[\{ address: host === 'public\.example' \? '93\.184\.216\.34' : '10\.0\.0\.1' \}\] \}",
        r"for \(const address of \['127\.0\.0\.1', '10\.1\.2\.3', '169\.254\.169\.254', '192\.168\.1\.1', '::1', '::ffff:127\.0\.0\.1', 'fc00::1',",
        r"for \(const address of \['8\.8\.8\.8', '2606:4700::1111', '2001:4860:4860::8888', '2001:470:1f0b::1', '2001:0db9:0000:0000:0000:0000:0000:0001'\]\) \{",
    ),
    'tests/zernio/posts.test.cjs': (
        r"const addresses = \[\{ address: '127\.0\.0\.1', family: 4 \}, \{ address: '8\.8\.8\.8', family: 4 \}, \{ address: '1\.1\.1\.1', family: 4 \}\]",
    ),
}
# Upstream's Windows path tests: these exact lines name the placeholder account `Test` in a JS-escaped C: path.
WINDOWS_HOME_FIXTURES: dict[str, tuple[str, ...]] = {
    'tests/main/security.test.cjs': (
        r"const userData = 'C:\\\\Users\\\\Test\\\\[\w .-]+'",
        r"const app = \{ isPackaged: false, getPath: \(name\) => name === 'home' \? 'C:\\\\Users\\\\Test' : userData \}",
    ),
}

ALLOWLIST: tuple[Allow, ...] = (
    Allow("upstream_name", NOTICE_PATHS),
    Allow("upstream_name", CREDIT_PATHS, CREDIT_LINE),
    Allow("upstream_name", CREDIT_PATHS, r"Not affiliated with or endorsed by Bridge" + r"Mind\."),
    Allow("upstream_name", CREDIT_PATHS, r"https://github\.com/bridge-" + r"mind/bridge" + r"clip"),
    Allow("upstream_name", ("electron-builder.yml",), r"portions © 2026 Bridge" + r"Mind LLC"),
    # The owner's account: the repository path, the noreply author address, and the maintainer handle.
    Allow("owner", ("*",), rf"github\.com/{HANDLE}(?:/{SLUG})?"),
    Allow("owner", ("*",), rf"api\.github\.com/repos/{HANDLE}/{SLUG}"),
    Allow("owner", ("src/main/update-provider.ts", "tests/main/auto-updater.test.cjs"), rf"owner: '{HANDLE}'"),
    Allow("owner", ("*",), re.escape(NOREPLY_EMAIL)),
    Allow("owner", (".github/CODEOWNERS", "CONTRIBUTING.md"), rf"@{HANDLE}"),
    # The app id and the source repository named in the release manifest are the owner's account under the product slug.
    Allow("owner", ("electron-builder.yml", "src/main/index.ts"), rf"io\.github\.{HANDLE}\.{SLUG}"),
    Allow("owner", ("scripts/release/collect-artifacts.cjs",), rf"'{HANDLE}/{SLUG}'"),
    # The copyright holder, only in the places a copyright line or credit goes.
    Allow("grind_squad", ("LICENSE", "NOTICE", "README.md"), r"Copyright \(c\) 2026 Grind" + r"Squad"),
    Allow("grind_squad", ("NOTICE", "README.md"), r"A Grind" + r"Squad project"),
    Allow("grind_squad", ("electron-builder.yml",), r"Copyright © 2026 Grind" + r"Squad"),
    Allow("grind_squad", ("package.json",), r'"name": "Grind' + r'Squad"'),
    # A third-party licence file with its author's own address.
    Allow("personal_email", ("engine/assets/models/YuNet-LICENSE",)),
    # Generic placeholder accounts and addresses in upstream's test fixtures.
    Allow(
        "home_path", ("*",),
        r"/(?:home|Users)/(?:u|user|dev|someone|person|private|runner|example|me|sk-" + r"or-v1-secret"
        + r"credential)(?![\w.-])/?",
    ),
    *(Allow("home_path", (path,), r"^\s*(?:" + "|".join(lines) + r")\s*$")
      for path, lines in WINDOWS_HOME_FIXTURES.items()),
    # Loopback, "this host" and the RFC 5737 documentation ranges, anywhere.
    Allow(
        "network_address", ("*",),
        r"\b(?:127(?:\.\d{1,3}){3}|0\.0\.0\.0|192\.0\.2\.\d{1,3}|198\.51\.100\.\d{1,3}|203\.0\.113\.\d{1,3})\b",
    ),
    Allow("network_address", UPSTREAM_TESTS, r"\b100\.64\.0\.1\b"),
    *(Allow("network_address", (path,), r"^\s*(?:" + "|".join(lines) + r")\s*$")
      for path, lines in NETWORK_FIXTURES.items()),
    # A pinned dependency version with four parts is not an address.
    Allow("network_address", ("*requirements*",), r"==[\d.]+"),
    Allow("channel_id", ("tests/*",), r"tiktok\.com/@(?:me|mock)/"),
    # Placeholder credentials in URLs: upstream's tests and an example in a config comment.
    Allow("secret", ("*",), r"\b[a-z][a-z0-9+.-]*://(?:u|user):(?:p|pw|pass|secret-pass)@"),
    # Colours that are only digits, not ticket ids: a CSS shadow and a test of a bad colour value.
    Allow("card_id", ("src/renderer/components/CaptionPresetPicker.tsx",), r"px 0 #00[0]`"),
    Allow("card_id", ("engine/tests/test_theme_loader.py",), r'inset_border_color="#12[3]45"'),
    # Upstream's synthetic credentials: a log-redaction probe and a fake JWT.
    Allow("secret", ("tests/main/security.test.cjs",), r"sk-" + r"or-v1-secret" + r"credential"),
    Allow("secret", ("tests/zernio/client.test.cjs",), r"eyJhbGciOiJIUzI1NiJ9" + r"\.eyJzdWIiOiIxIn0\."),
    # The example theme and its fonts.
    *(Allow("brand_look", (path,)) for path in THEME_PATHS),
    # The review lists only name those theme paths; a test that renders the example theme names it by id.
    Allow(
        "brand_look", LIST_PATHS,
        r"^(?:[0-9a-f]{64}  )?"
        r"(?:engine/assets/themes/|engine/tests/test_theme_|engine/assets/fonts/Shorts|scripts/build_shorts_)[\w./-]*$",
    ),
    Allow("brand_look", ("engine/tests/test_end_ceiling.py",), r'get_caption_preset\("night' + r'-plate"\)'),
    # The pipeline in shorts/: its example theme, the example sound pack, the share addresses it accepts, the fake
    # accounts of its tests, the words its features are named by, and the root README's plain line about the writer.
    *(Allow("brand_look", (path,)) for path in SHORTS_THEME_PATHS),
    Allow("brand_look", ("shorts/*",),
          r"themes/" + _NP + r"|" + _NP + r" preset|== \"" + _NP + r"\"|Shorts" + r"Sans-Caption\.ttf"
          r"|Night " + r"Plate captions sit|#FBA10" + r"2 \(tests/test_brand\.py"),
    Allow("brand_look", LIST_PATHS, r"^(?:[0-9a-f]{64}  )?shorts/themes/" + _NP + r"/[\w./-]*$"),
    Allow("brand_look", ("THIRD_PARTY_NOTICES.md",), r"^\| Shorts" + r" Sans card face \(`shorts/themes/.*\|$"),
    Allow("sound_file", ("shorts/packs/example/*.wav",)),
    Allow("network_address", ("shorts/*",), r"\b(?:100\.64\.0\.0/10|10\.0\.0\.0/8|172\.16\.0\.0/12|192\.168\.0\.0/16)"),
    Allow("network_address", ("shorts/windows/install-recording-share.ps1",), r"\b100\.64\.0\.0 to 100\.127\.255\.255\b"),
    Allow("network_address", ("shorts/windows/SETUP-STEPS.md", "shorts/tests/test_recordings_rclone.py"),
          r"\b100\.64\.0\.[59]\b"),
    Allow("network_address", ("shorts/*",), r"(?:ending in `?|only |\*|evil|tail1234)\.ts\.net\b"),
    Allow("secret", ("shorts/tests/fake_youtube.py",), r'^(?:CLIENT_SECRET = "GOCSPX-|ACCESS_TOKEN = "ya29\.)[\w.-]+"$'),
    Allow("channel_id", ("shorts/tests/*", "shorts/zernio.py"),
          r"tiktok\.com/@(?:exampletok|a|name)/|youtube\.com/@example\b"
          r"|\bPL(?:testplaylist0001|changedPlaylist01|exampleplaylist01)\b"),
    Allow(PRIVATE_CATEGORY, ("shorts/*",), r"(?i:tail" + r"scale|gold" + r"[ _]set)"),
    Allow(PRIVATE_CATEGORY, ("shorts/*",), r"hard" + r"-words\.txt|algo" + r"-flagged-words\.txt"),
    # The review lists name those files by path.
    Allow(PRIVATE_CATEGORY, LIST_PATHS, r"^(?:[0-9a-f]{64}  )?shorts/(?:gold" + r"_set\.py|(?:tests/fixtures|wordlists)/"
          r"(?:hard" + r"-words|algo" + r"-flagged-words)\.txt)$"),
    Allow(PRIVATE_CATEGORY, ("README.md", "shorts/*"), r"(?i:shorts pipe" + r"line)"),
    Allow(PRIVATE_CATEGORY, ("shorts/stats.py", "shorts/tests/test_stats.py", "shorts/tests/stats_controls.py"),
          r"(?i:\bda" + r"y (?:1|7|10|30)\b)"),
    Allow(PRIVATE_CATEGORY, ("README.md",), r"^Beck" + r"y, our AI social media manager, isn't out yet\. "),
    Allow("grind_squad", ("README.md",), r"https://grind" + r"squadai\.com\b"),
)

# Directories never scanned in a plain walk (a git checkout is read through git instead).
SKIP_DIRS = frozenset({".git", "node_modules", "out", "dist", ".venv", "engine-venv", "engine-bin", "__pycache__"})
BINARY_SNIFF_BYTES = 8192
# Byte-order marks, longest first: a UTF-32 LE mark starts with the UTF-16 LE one.
BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"), (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"),
)
EXCERPT_CONTEXT = 30
# An embedded data URI is a picture, not text: strip it before matching so base64 cannot fake an id.
DATA_URI = re.compile(r"base64,[A-Za-z0-9+/=]{200,}")

Compiled = Tuple[Tuple[Rule, "re.Pattern[str]"], ...]


def compile_rules(rules: Iterable[Rule]) -> Compiled:
    return tuple((rule, re.compile(rule.pattern, rule.flags)) for rule in rules)


GENERIC = compile_rules(RULES)
_ALLOW_COMPILED = tuple((allow, re.compile(allow.text) if allow.text else None) for allow in ALLOWLIST)


# --- private terms -------------------------------------------------------------------------------


class TermsError(ValueError):
    """The private-terms file is missing, unreadable, empty or has a bad pattern."""


def load_private_terms(path: Path) -> tuple[Rule, ...]:
    """One case-insensitive rule per non-comment line of `path` (category PRIVATE_CATEGORY)."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise TermsError(f"cannot read the private-terms file {path}: {error}") from None
    rules = []
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            re.compile(line, re.I)
        except re.error as error:
            raise TermsError(f"{path}:{number}: not a valid regex ({error})") from None
        rules.append(Rule(PRIVATE_CATEGORY, line, re.I))
    if not rules:
        raise TermsError(f"the private-terms file {path} has no terms")
    return tuple(rules)


def private_terms_path(argument: Optional[Path], environ: Mapping[str, str] = os.environ) -> Optional[Path]:
    """The private-terms file: the command-line argument, else the environment variable, else None."""
    if argument is not None:
        return argument
    value = environ.get(PRIVATE_TERMS_ENV, "").strip()
    return Path(value).expanduser() if value else None


def gate_rules(terms: Optional[Path]) -> Compiled:
    """The generic rules plus the private terms in `terms`; a warning on stderr when there is no file."""
    if terms is None:
        print(f"leak gate: warning: no private-terms file (--private-terms PATH or {PRIVATE_TERMS_ENV}); "
              "private names, internal tools and id formats were NOT checked", file=sys.stderr)
        return GENERIC
    return GENERIC + compile_rules(load_private_terms(terms))


# --- scanning ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    path: str
    line: int  # 0 = the file name, 1.. = a content line, for history: 0 = identity or message
    category: str
    excerpt: str

    def render(self) -> str:
        where = self.path if self.line == 0 else f"{self.path}:{self.line}"
        return f"{where}: [{self.category}] {self.excerpt}"


def _path_allowed(patterns: Sequence[str], path: str) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def _allowed(category: str, path: str, text: str, start: int, end: int) -> bool:
    for allow, compiled in _ALLOW_COMPILED:
        if allow.category != category or not _path_allowed(allow.paths, path):
            continue
        if compiled is None:
            return True
        if any(m.start() <= start and end <= m.end() for m in compiled.finditer(text)):
            return True
    return False


def _excerpt(text: str, start: int, end: int) -> str:
    left = max(0, start - EXCERPT_CONTEXT)
    right = min(len(text), end + EXCERPT_CONTEXT)
    return text[left:right].strip().replace("\t", " ")


def scan_text(path: str, text: str, line: int, scope: str, rules: Compiled = GENERIC) -> Iterator[Finding]:
    """Findings for one line of content (scope "content") or for the file name (scope "path")."""
    text = DATA_URI.sub("base64,", text) if scope == "content" else text
    for rule, compiled in rules:
        if rule.scope not in (scope, "both"):
            continue
        for match in compiled.finditer(text):
            if _allowed(rule.category, path, text, match.start(), match.end()):
                continue
            yield Finding(path, line, rule.category, _excerpt(text, match.start(), match.end()))


def _mark(data: bytes) -> Optional[Tuple[bytes, str]]:
    """The byte-order mark `data` starts with, and its codec; None without one."""
    return next(((bom, codec) for bom, codec in BOMS if data.startswith(bom)), None)


def _clean_text(data: bytes, codec: str) -> Optional[str]:
    """`data` decoded strictly under its byte-order mark, or None when that fails or yields a NUL character."""
    try:
        text = data.decode(codec)
    except UnicodeDecodeError:
        return None
    return None if "\0" in text else text


def text_views(data: bytes) -> Tuple[str, ...]:
    """The texts of a file to scan; none for a binary one (no byte-order mark and a NUL in the first 8 KB).

    A file with a byte-order mark has two views: its strict decode under the mark when that is clean, and the bytes
    after the mark read as UTF-8 with NUL bytes dropped. A mark in front of UTF-8 text or a binary decodes to noise,
    so the second view keeps the mark from hiding what follows it.
    """
    mark = _mark(data)
    if mark is None:
        return () if b"\0" in data[:BINARY_SNIFF_BYTES] else (data.decode("utf-8", errors="replace"),)
    bom, codec = mark
    raw = data[len(bom):].replace(b"\0", b"").decode("utf-8", errors="replace")
    return tuple(dict.fromkeys(view for view in (_clean_text(data, codec), raw) if view is not None))


def is_binary(data: bytes) -> bool:
    """A file the export treats as binary: a NUL in the first 8 KB without a byte-order mark, or a mark the rest of
    the file does not decode cleanly under."""
    mark = _mark(data)
    if mark is None:
        return b"\0" in data[:BINARY_SNIFF_BYTES]
    return _clean_text(data, mark[1]) is None


def scan_file(root: Path, relative: str, rules: Compiled = GENERIC) -> Iterator[Finding]:
    yield from scan_text(relative, relative, 0, "path", rules)
    for text in text_views((root / relative).read_bytes()):
        for number, line in enumerate(text.splitlines(), start=1):
            yield from scan_text(relative, line, number, "content", rules)


def list_files(root: Path, only: Sequence[str] = ()) -> list[str]:
    """Posix paths of regular files to scan. A git checkout: tracked plus new, unignored files."""
    if (root / ".git").exists():
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True, capture_output=True,
        ).stdout.decode("utf-8", errors="surrogateescape")
        names = [name for name in out.split("\0") if name]
    else:
        names = []
        for current, directories, files in os.walk(root, followlinks=False):
            directories[:] = sorted(d for d in directories if d not in SKIP_DIRS)
            names.extend(Path(current, f).relative_to(root).as_posix() for f in files)
    prefixes = tuple(p.strip("/") for p in only)
    selected = []
    for name in sorted(set(names)):
        full = root / name
        if full.is_symlink() or not full.is_file():
            continue
        if prefixes and not any(name == p or name.startswith(p + "/") for p in prefixes):
            continue
        selected.append(name)
    return selected


def scan_tree(root: Path, only: Sequence[str] = (), rules: Compiled = GENERIC) -> list[Finding]:
    findings: list[Finding] = []
    for relative in list_files(root, only):
        findings.extend(scan_file(root, relative, rules))
    return findings


# --- history -------------------------------------------------------------------------------------

_FIELD_SEPARATOR = "\x1f"
_RECORD_SEPARATOR = "\x1e"
_PRETTY = _RECORD_SEPARATOR + _FIELD_SEPARATOR.join(["%H", "%an <%ae>", "%cn <%ce>", "%B"])


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True,
    ).stdout.decode("utf-8", errors="replace")


def _added_lines(diff: str) -> Iterator[tuple[str, str]]:
    path = ""
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:]
        elif line.startswith("+++ "):
            path = ""
        elif line.startswith("+") and path:
            yield path, line[1:]


def scan_history(
    root: Path,
    revision: str,
    base: Optional[str],
    identities: Sequence[str],
    patches: bool,
    rules: Compiled = GENERIC,
) -> list[Finding]:
    """Author and committer must be an allowed identity; messages (and optionally added lines) must be clean.

    `base`: commits reachable from it are someone else's published history and are not checked.
    """
    allowed = set(identities) | {GITHUB_COMMITTER}
    span = [f"{base}..{revision}"] if base else [revision]
    log = _git(root, "log", f"--format={_PRETTY}", *span)
    findings: list[Finding] = []
    for record in log.split(_RECORD_SEPARATOR):
        if not record.strip():
            continue
        sha, author, committer, message = record.split(_FIELD_SEPARATOR, 3)
        label = f"commit {sha[:10]}"
        for role, who in (("author", author), ("committer", committer)):
            if who not in allowed:
                findings.append(Finding(label, 0, "identity", f"{role} is {who}, expected one of {sorted(allowed)}"))
        for number, line in enumerate(message.splitlines(), start=1):
            findings.extend(scan_text(label, line, number, "content", rules))
        if patches:
            diff = _git(root, "show", "--format=", "--unified=0", "--no-color", "--no-renames", sha)
            for path, added in _added_lines(diff):
                findings.extend(Finding(f"{label} {f.path}", f.line, f.category, f.excerpt)
                                for f in scan_text(path, added, 1, "content", rules))
    return findings


# --- command line --------------------------------------------------------------------------------


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when private or third-party material is in the tree or history.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--only", nargs="+", default=[], metavar="PATH", help="limit to these paths under --root")
    parser.add_argument("--private-terms", type=Path, metavar="PATH",
                        help=f"file of private-term regexes kept outside the repository (default: ${PRIVATE_TERMS_ENV})")
    parser.add_argument("--history", metavar="REV", help="check the commits up to REV instead of the files")
    parser.add_argument("--base", metavar="REV", help="with --history: skip commits reachable from REV")
    parser.add_argument("--patches", action="store_true", help="with --history: scan added lines too")
    parser.add_argument("--identity", action="append", default=None, metavar="'Name <email>'",
                        help=f"allowed author/committer (repeatable; default {DEFAULT_IDENTITY})")
    parser.add_argument("--json", action="store_true", help="print findings as JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = args.root.resolve()
    if not root.is_dir():
        print(f"leak gate: {root} is not a directory", file=sys.stderr)
        return 2
    try:
        rules = gate_rules(private_terms_path(args.private_terms))
    except TermsError as error:
        print(f"leak gate: {error}", file=sys.stderr)
        return 2
    try:
        if args.history:
            identities = args.identity or [DEFAULT_IDENTITY]
            findings = scan_history(root, args.history, args.base, identities, args.patches, rules)
        else:
            findings = scan_tree(root, args.only, rules)
    except subprocess.CalledProcessError as error:
        print(f"leak gate: git failed: {error.stderr.decode('utf-8', errors='replace').strip()}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps([f.__dict__ for f in findings], indent=2))
    else:
        for finding in findings:
            print(finding.render())
        counts = {c: sum(1 for f in findings if f.category == c) for c in sorted({f.category for f in findings})}
        print(f"leak gate: {len(findings)} finding(s)" + (f" {counts}" if counts else " - clean"), file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
