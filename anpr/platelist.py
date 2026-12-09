"""Stage 11 - is the plate I just read one of mine?

The owner keeps a list of plate numbers in a file: a CSV exported from Excel,
or a plain text file with one plate per line.  This module loads that list and
answers three things about a reading:

* is the number in the list (exact match),
* if not, is there an entry one character away (a likely misread),
* and if there is no list at all, it says so instead of guessing.

Both Arabic-Indic digits and Latin digits are accepted, and spaces, dashes and
dots are ignored, so ٩٠٩٣٣, 90933 and 90-933 are the same plate.

Only the number block is compared.  The reader reads the digits, not the
governorate letters, so letters are shown when the list has them but are never
required for a match.
"""
import csv
import os

ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
LATIN_DIGITS = "0123456789"
_DIGIT_MAP = {a: l for a, l in zip(ARABIC_DIGITS, LATIN_DIGITS)}
_DIGIT_MAP.update({l: l for l in LATIN_DIGITS})

# Letters that are written differently in the same governorate code.
_LETTER_MAP = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ئ": "ي",
               "ؤ": "و", "ة": "ه", "گ": "ك", "ڤ": "ف"}

# Column names that hold the plate number, most specific first.
_PLATE_COLUMNS = ("plate", "plate_number", "number", "digits", "لوحة", "اللوحة", "رقم")


def normalise_digits(text):
    """Keep only digits, Arabic-Indic turned into Latin."""
    return "".join(_DIGIT_MAP[ch] for ch in str(text) if ch in _DIGIT_MAP)


def normalise_letters(text):
    """Keep only Arabic letters, unified and sorted, so order does not matter."""
    out = []
    for ch in str(text):
        if "\u0621" <= ch <= "\u064a":
            out.append(_LETTER_MAP.get(ch, ch))
    return "".join(sorted(out))


def edit_distance(a, b):
    """Levenshtein distance between two strings."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class PlateList:
    """A list of plates the owner typed in, plus a lookup against a reading."""

    def __init__(self, entries=None, source=None):
        self.entries = entries or []
        self.source = source

    def __len__(self):
        return len(self.entries)

    @property
    def size(self):
        return len(self.entries)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path):
        """Read a CSV/TSV or a plain text file.  Raises FileNotFoundError."""
        if not path:
            return cls([], None)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, encoding="utf-8-sig", newline="") as fh:
            text = fh.read()
        entries = []
        lines = [ln for ln in text.splitlines() if ln.strip()]
        first = lines[0] if lines else ""
        if "," in first or ";" in first or "\t" in first:
            dialect = "\t" if "\t" in first else (";" if ";" in first else ",")
            rows = list(csv.DictReader(text.splitlines(), delimiter=dialect))
            for row in rows:
                row = {(k or "").strip().lower(): (v or "").strip()
                       for k, v in row.items() if k is not None}
                raw = _pick_plate_cell(row)
                if not raw:
                    continue
                entries.append(_entry(raw, row.get("letters", ""), row))
        else:
            for ln in lines:
                raw = ln.strip()
                if normalise_digits(raw):
                    entries.append(_entry(raw, "", {}))
        return cls(entries, path)

    # ---------------------------------------------------------------- lookup
    def lookup(self, digits, letters="", max_distance=1):
        """Compare a reading with the list.  Never guesses: an empty list says so."""
        digits = normalise_digits(digits)
        letters = normalise_letters(letters)
        if not self.entries:
            return {"state": "no_list", "list_size": 0, "list_source": self.source,
                    "matches": [], "near": []}
        if not digits:
            return {"state": "no_read", "list_size": self.size, "list_source": self.source,
                    "matches": [], "near": []}
        matches = [e for e in self.entries if e["digits"] == digits]
        if matches:
            return {"state": "in_list", "list_size": self.size, "list_source": self.source,
                    "matches": matches, "near": [],
                    "letters_agree": _letters_agree(matches, letters)}
        near = []
        for e in self.entries:
            d = edit_distance(digits, e["digits"])
            if d <= max_distance:
                near.append(dict(e, distance=d))
        near.sort(key=lambda e: (e["distance"], e["digits"]))
        return {"state": "close" if near else "not_in_list", "list_size": self.size,
                "list_source": self.source, "matches": [], "near": near[:3]}


def _pick_plate_cell(row):
    for key in _PLATE_COLUMNS:
        if row.get(key):
            return row[key]
    for key, value in row.items():
        if value and normalise_digits(value):
            return value
    return ""


def _entry(raw, letters, row):
    return {"raw": raw, "digits": normalise_digits(raw),
            "letters": normalise_letters(letters or raw),
            "owner": row.get("owner", ""), "note": row.get("note", "")}


def _letters_agree(matches, letters):
    """True/False when both sides carry letters, None when they cannot be compared."""
    if not letters or not any(m["letters"] for m in matches):
        return None
    return any(m["letters"] == letters for m in matches)


def load(path):
    """Load a list, or return an empty one when no path is given."""
    if not path:
        return PlateList([], None)
    return PlateList.load(path)


def no_plate(plate_list):
    """Verdict for a photo where no plate was found at all."""
    plate_list = plate_list or PlateList([], None)
    return {"state": "no_plate", "list_size": plate_list.size,
            "list_source": plate_list.source, "matches": [], "near": [],
            "read_digits": "", "min_score": None, "unsure": False}


def check(read, plate_list, max_distance=1):
    """Turn a reading into the verdict the annotated image shows."""
    if plate_list is None:
        plate_list = PlateList([], None)
    digits = (read or {}).get("text_latin", "")
    letters = (read or {}).get("text_letters", "")
    verdict = plate_list.lookup(digits, letters, max_distance=max_distance)
    verdict["read_digits"] = normalise_digits(digits)
    verdict["min_score"] = (read or {}).get("min_score")
    # A reading the classifier is unsure about must not be presented as fact.
    verdict["unsure"] = bool(verdict["min_score"] is not None
                             and verdict["min_score"] < 0.5)
    return verdict
