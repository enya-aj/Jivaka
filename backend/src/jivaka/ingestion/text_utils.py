import re

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_term(term: str) -> str:
    """Lowercases and collapses whitespace so entity mentions and definition
    terms can be matched despite minor surface variation."""
    return _WHITESPACE_RE.sub(" ", term.strip().lower())


_UPLOAD_PREFIX_RE = re.compile(r"^[0-9a-f]{32}_")


def display_filename(stored_filename: str) -> str:
    """Strips the uuid hex prefix /ingest adds to avoid on-disk name
    collisions, recovering the name the user originally uploaded. The stored
    (prefixed) name stays the source of truth for locating the file on disk."""
    return _UPLOAD_PREFIX_RE.sub("", stored_filename, count=1)
