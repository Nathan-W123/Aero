"""Read the on-screen wording from edit/copy.json and fill its placeholders.

Used by numbers/compute_numbers.py (almost every string), render/compose.py (the B4 sparkline
label) and render/compose_voxel.py (the voxel still).  See edit/HOW_TO_EDIT_TEXT.md.

Template syntax inside copy.json
  {key}      replaced by a computed value: any numbers.json key gives its "display" string
             (e.g. {re} -> 2,750); {key.display_lo} etc. give that entry's other display_* fields;
             some entries also get local values (listed in the entry's "uses").
  x^{sup}    superscript markup (kept as is; the renderers draw 'sup' raised and smaller).
  "lines"    a multi-line string is a list of lines; "text" is one line.
A placeholder that is not available is an error: nothing falls back silently.

The file's "groups" section switches element groups on or off ({"<group>": {"enabled": true|false, ...}});
load_groups() returns it (empty for an older copy.json without one: every group at its default).
"""
import json
import re
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "copy.json"
_PH = re.compile(r"(?<!\^)\{([^{}]+)\}")


def load(path=None):
    p = Path(path) if path else DEFAULT_PATH
    data = json.loads(Path(p).read_text())
    entries = data["entries"]
    for k, e in entries.items():
        if ("text" in e) == ("lines" in e):
            raise ValueError(f"copy.json entry {k!r}: give exactly one of 'text' (one line) or 'lines' (a list)")
        if "lines" in e and not (isinstance(e["lines"], list) and all(isinstance(s, str) for s in e["lines"])):
            raise ValueError(f"copy.json entry {k!r}: 'lines' must be a list of strings")
    return entries


def load_groups(path=None):
    """The 'groups' section: group name -> {"enabled": bool, ...}.  {} if the file has none."""
    p = Path(path) if path else DEFAULT_PATH
    groups = json.loads(Path(p).read_text()).get("groups", {})
    for k, g in groups.items():
        if not isinstance(g, dict) or not isinstance(g.get("enabled"), bool):
            raise ValueError(f"copy.json groups[{k!r}]: needs \"enabled\": true or false")
    return groups


def raw(entries, key):
    """The template string of one entry (lines joined with newlines), placeholders unfilled."""
    if key not in entries:
        raise KeyError(f"copy.json has no entry {key!r}")
    e = entries[key]
    return "\n".join(e["lines"]) if "lines" in e else e["text"]


def placeholders(template):
    return _PH.findall(template)


def fill(template, values, where=""):
    def sub(m):
        k = m.group(1)
        if k not in values:
            raise KeyError(f"copy.json{(' ' + where) if where else ''}: unknown placeholder {{{k}}}; "
                           f"use a numbers.json key or one of the entry's listed values")
        v = values[k]
        if not isinstance(v, str):
            raise TypeError(f"placeholder {{{k}}} is not a display string: {v!r}")
        return v
    return _PH.sub(sub, template)


def number_values(numbers):
    """Placeholder values from numbers.json: key -> display, key.display_x -> display_x."""
    vals = {}
    for k, e in numbers.items():
        if isinstance(e.get("display"), str):
            vals[k] = e["display"]
        for f, v in e.items():
            if f.startswith("display") and f != "display" and isinstance(v, str):
                kk = f"{k}.{f}"
                assert kk not in numbers, kk
                vals[kk] = v
    return vals


def text(entries, key, values=None, **local):
    """The filled string of one entry: numbers.json values (dict) plus local values."""
    vals = dict(values or {})
    vals.update(local)
    return fill(raw(entries, key), vals, where=key)
