#!/usr/bin/env python3
"""Checks the model families and builds catalog.json.

    catalog.py check    schema, pins, sizes and aliases; reads the Hub
    catalog.py build OUT   writes the catalog with recipes inlined
"""

import fnmatch
import json
import os
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHA = re.compile(r"^[0-9a-f]{40}$")
GATE = re.compile(r"^>=\d+\.\d+\.\d+$")
FAMILY_KEYS = {"family", "aliases", "license", "gated", "pick"}
PICK_KEYS = {"recipe", "needs", "tested"}
NEEDS_KEYS = {"bytes", "arch", "tesserax", "files"}


def families():
    for path in sorted(ROOT.glob("*/family.toml")):
        yield path, tomllib.loads(path.read_text())


def key(alias):
    return re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()


def hub(repo, sha):
    url = f"https://huggingface.co/api/models/{repo}/revision/{sha}?blobs=true"
    request = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)


def schema(path, fam, errors):
    where = path.parent.name

    def bad(text):
        errors.append(f"{where}: {text}")

    for extra in set(fam) - FAMILY_KEYS:
        bad(f"unknown key {extra}")
    if fam.get("family") != where:
        bad("family must equal the folder name")
    aliases = fam.get("aliases")
    if not (isinstance(aliases, list) and aliases and all(isinstance(a, str) for a in aliases)):
        bad("aliases must be a list of strings")
    if not isinstance(fam.get("license"), str):
        bad("license must be a string")
    if not isinstance(fam.get("gated"), bool):
        bad("gated must be a bool")
    picks = fam.get("pick")
    if not (isinstance(picks, list) and picks):
        bad("at least one [[pick]] is required")
        return
    for n, pick in enumerate(picks):
        at = f"pick {n + 1}"
        for extra in set(pick) - PICK_KEYS:
            bad(f"{at}: unknown key {extra}")
        recipe = path.parent / str(pick.get("recipe", ""))
        if not recipe.is_file():
            bad(f"{at}: recipe file is missing")
        elif not (tomllib.loads(recipe.read_text()).get("weights", {}).get("hf")):
            bad(f"{at}: recipe has no weights.hf")
        if not isinstance(pick.get("tested"), list):
            bad(f"{at}: tested must be a list")
        needs = pick.get("needs", {})
        for extra in set(needs) - NEEDS_KEYS:
            bad(f"{at}: unknown needs key {extra}")
        if not (isinstance(needs.get("bytes"), int) and needs["bytes"] > 0):
            bad(f"{at}: needs.bytes must be a positive integer")
        if not isinstance(needs.get("arch"), str):
            bad(f"{at}: needs.arch must be a string")
        if not GATE.match(str(needs.get("tesserax", ""))):
            bad(f"{at}: needs.tesserax must look like >=1.2.3")
        files = needs.get("files", ["*.safetensors"])
        if not (isinstance(files, list) and all(isinstance(f, str) for f in files)):
            bad(f"{at}: needs.files must be a list of patterns")


def aliases(errors):
    seen = {}
    for path, fam in families():
        words = [fam.get("family", "")] + list(fam.get("aliases", []))
        for word in {key(w) for w in words}:
            other = seen.setdefault(word, fam.get("family"))
            if other != fam.get("family"):
                errors.append(f"alias {word!r} is in {other} and {fam.get('family')}")


def pins(errors):
    for path, fam in families():
        for n, pick in enumerate(fam.get("pick", [])):
            at = f"{path.parent.name}: pick {n + 1}"
            recipe = path.parent / str(pick.get("recipe", ""))
            if not recipe.is_file():
                continue
            weights = tomllib.loads(recipe.read_text()).get("weights", {})
            specs = [weights.get("hf")] + list(weights.get("extra", {}).values())
            for spec in specs:
                repo, _, sha = (spec or "").partition("@")
                if not SHA.match(sha):
                    errors.append(f"{at}: {spec} is not pinned to a 40-digit SHA")
            main = (weights.get("hf") or "").partition("@")
            if not SHA.match(main[2]):
                continue
            try:
                info = hub(main[0], main[2])
            except Exception as e:
                errors.append(f"{at}: {main[0]}@{main[2]} not found on the Hub: {e}")
                continue
            if info.get("sha") != main[2]:
                errors.append(f"{at}: the Hub answered with {info.get('sha')}")
            if bool(info.get("gated")) != bool(fam.get("gated")):
                errors.append(f"{at}: gated is {info.get('gated')} on the Hub")
            patterns = pick.get("needs", {}).get("files", ["*.safetensors"])
            for pattern in patterns:
                if not any(fnmatch.fnmatchcase(s['rfilename'], pattern) for s in info['siblings']):
                    errors.append(f"{at}: no file matches {pattern}")
            # A file two patterns match counts once.
            names = {
                s["rfilename"]: s.get("size") or 0
                for s in info["siblings"]
                if any(fnmatch.fnmatchcase(s["rfilename"], p) for p in patterns)
            }
            total = sum(names.values())
            if total != pick.get("needs", {}).get("bytes"):
                errors.append(f"{at}: needs.bytes is {pick['needs'].get('bytes')}, files total {total}")


def check():
    errors = []
    found = list(families())
    if not found:
        errors.append("no families")
    for path, fam in found:
        schema(path, fam, errors)
    aliases(errors)
    pins(errors)
    for line in errors:
        print(f"error: {line}", file=sys.stderr)
    return 1 if errors else 0


def build(out):
    result = []
    for path, fam in families():
        picks = []
        for pick in fam["pick"]:
            recipe = tomllib.loads((path.parent / pick["recipe"]).read_text())
            needs = {k: v for k, v in pick["needs"].items() if k != "files"}
            picks.append({"recipe": recipe, "needs": needs, "tested": pick["tested"]})
        result.append(
            {
                "family": fam["family"],
                "aliases": fam["aliases"],
                "license": fam["license"],
                "gated": fam["gated"],
                "picks": picks,
            }
        )
    text = json.dumps({"version": 1, "families": result}, indent=1, sort_keys=False) + "\n"
    Path(out).write_text(text)
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["check"]:
        sys.exit(check())
    if len(args) == 2 and args[0] == "build":
        sys.exit(build(args[1]))
    sys.exit(__doc__)
