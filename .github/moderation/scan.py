#!/usr/bin/env python3
"""Moderation scan for issues and comments.

Finds text that tries to get readers to download and run code: PowerShell
download-and-execute one-liners, encoded commands, LOLBins fetching from the
web, `curl | sh`, and links to executables or archives on file hosts. Such a
comment is deleted (or, when the command only appears inside a quote of
someone else, the quote is cut out); such an issue is blanked, closed and
locked. Maintainers (OWNER, MEMBER, COLLABORATOR) are never touched.

Standard library only. The event text is read from the event file, never
interpolated into a shell.

Usage:
  scan.py EVENT_JSON          act on a GitHub event (needs GITHUB_TOKEN, GITHUB_REPOSITORY)
  scan.py --check FILE        print the verdict for a text file (no network)
"""
import json
import os
import re
import sys
import urllib.request

TRUSTED = {"OWNER", "MEMBER", "COLLABORATOR"}

# Hosts a link to a file may point at without being suspicious.
ALLOWED_HOSTS = (
    "github.com/larpcity/",
    "github.com/leixner/LXlarp/",
    # Files attached through GitHub's own upload (bug reports attach log zips).
    "github.com/user-attachments/",
    "user-images.githubusercontent.com",
    "private-user-images.githubusercontent.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "nvidia.com",
    "microsoft.com",
    "amd.com",
    "libsdl.org",
)
RISKY_EXT = r"(?:exe|scr|msi|bat|cmd|ps1|vbs|js|hta|dll|zip|rar|7z|iso|img|lnk|jar)"

FLAGS = re.IGNORECASE
RULES = [
    # iex/Invoke-Expression together with something that fetches from the web
    ("download and run (PowerShell)",
     re.compile(r"\b(?:iex|invoke-expression)\b", FLAGS),
     re.compile(r"\b(?:irm|iwr|invoke-restmethod|invoke-webrequest|downloadstring|downloadfile|net\.webclient|start-bitstransfer|curl|wget)\b", FLAGS)),
    ("encoded PowerShell command",
     re.compile(r"-e(?:nc|ncodedcommand|c)?\s+[A-Za-z0-9+/=]{40,}", FLAGS), None),
    ("hidden PowerShell window",
     re.compile(r"powershell(?:\.exe)?[^\n]{0,80}-w(?:indowstyle)?\s+h(?:idden)?\b", FLAGS), None),
    ("base64 decoded and run",
     re.compile(r"frombase64string", FLAGS),
     re.compile(r"\b(?:iex|invoke-expression|invoke-command|\[scriptblock\]::create|start-process|reflection\.assembly)\b", FLAGS)),
    ("mshta from the web",
     re.compile(r"\bmshta(?:\.exe)?\s+[\"']?(?:https?:|vbscript:|javascript:)", FLAGS), None),
    ("certutil download",
     re.compile(r"\bcertutil(?:\.exe)?\b[^\n]{0,60}-urlcache", FLAGS), None),
    ("bitsadmin download",
     re.compile(r"\bbitsadmin(?:\.exe)?\b[^\n]{0,60}/transfer", FLAGS), None),
    ("rundll32/regsvr32 from the web",
     re.compile(r"\b(?:rundll32|regsvr32)(?:\.exe)?\b[^\n]{0,120}https?:", FLAGS), None),
    ("curl/wget piped to a shell",
     re.compile(r"\b(?:curl|wget)\b[^\n|]{0,200}\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", FLAGS), None),
]
URL = re.compile(r"https?://[^\s)\]>\"'`]+", FLAGS)
RISKY_URL = re.compile(r"\." + RISKY_EXT + r"(?:[?#][^\s]*)?$", FLAGS)
FILE_HOSTS = re.compile(
    r"(?:mediafire\.com|mega\.nz|gofile\.io|pixeldrain\.com|anonfiles|catbox\.moe|transfer\.sh|"
    r"file\.io|dropbox\.com/s|we\.tl|wetransfer\.com|cdn\.discordapp\.com/attachments|"
    r"bit\.ly|tinyurl\.com|t\.ly|cutt\.ly|is\.gd|rebrand\.ly)", FLAGS)


def normalize(text):
    """Undo cheap obfuscation: escapes, quote concatenation, zero-width chars."""
    t = text.replace("`", "").replace("^", "")
    t = re.sub(r"[​-‏⁠﻿]", "", t)
    t = re.sub(r"[\"']\s*\+\s*[\"']", "", t)  # "ie"+"x" -> iex
    return t


def find(text):
    """Return the names of the rules that match, empty if the text is clean."""
    t = normalize(text)
    hits = []
    for name, first, second in RULES:
        if first.search(t) and (second is None or second.search(t)):
            hits.append(name)
    for url in URL.findall(t):
        low = url.lower()
        if any(h in low for h in ALLOWED_HOSTS):
            continue
        if FILE_HOSTS.search(low):
            hits.append("link to a file host or link shortener")
        elif RISKY_URL.search(low):
            hits.append("link to an executable or archive")
    return sorted(set(hits))


def split_quoted(text):
    lines = text.split("\n")
    quoted = "\n".join(l for l in lines if l.lstrip().startswith(">"))
    own = "\n".join(l for l in lines if not l.lstrip().startswith(">"))
    return quoted, own


NOTE = ("A comment was removed automatically because it asked readers to download "
        "or run code. Never paste commands from other users into PowerShell or a terminal, "
        "and only download LXlarp++ from github.com/leixner/LXlarp releases.")


def api(method, path, body=None):
    req = urllib.request.Request(
        "https://api.github.com/repos/" + os.environ["GITHUB_REPOSITORY"] + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.status


def summary(line):
    print(line)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def act(event_path):
    with open(event_path, encoding="utf-8") as f:
        ev = json.load(f)
    issue = ev.get("issue") or {}
    number = issue.get("number")
    comment = ev.get("comment")
    item = comment or issue
    if not item or item.get("author_association") in TRUSTED:
        summary("trusted author or nothing to scan")
        return
    user = (item.get("user") or {}).get("login", "?")
    text = item.get("body") or ""
    if not comment:
        text = (issue.get("title") or "") + "\n" + text
    hits = find(text)
    if not hits:
        summary("clean")
        return
    reason = ", ".join(hits)
    if comment:
        quoted, own = split_quoted(text)
        if find(quoted) and not find(own):
            # A reply that quotes the bad command: keep the reply, cut the quote.
            api("PATCH", "/issues/comments/%d" % comment["id"],
                {"body": "> _[quote removed automatically: it contained a command that downloads or runs code]_\n\n" + own.strip()})
            summary("comment %d by %s on #%s: quote removed (%s)" % (comment["id"], user, number, reason))
            return
        api("DELETE", "/issues/comments/%d" % comment["id"])
        api("POST", "/issues/%d/comments" % number, {"body": NOTE})
        summary("comment %d by %s on #%s deleted (%s)" % (comment["id"], user, number, reason))
    else:
        api("PATCH", "/issues/%d" % number,
            {"title": "[removed]", "body": "_Removed automatically: it asked readers to download or run code._",
             "state": "closed", "state_reason": "not_planned"})
        api("PUT", "/issues/%d/lock" % number, {"lock_reason": "spam"})
        summary("issue #%s by %s blanked, closed and locked (%s)" % (number, user, reason))


def main(argv):
    if len(argv) == 3 and argv[1] == "--check":
        with open(argv[2], encoding="utf-8") as f:
            hits = find(f.read())
        print("MALICIOUS: " + ", ".join(hits) if hits else "clean")
        return 1 if hits else 0
    if len(argv) == 2:
        act(argv[1])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
