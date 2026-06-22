import re
import os
from urllib.parse import urlparse, urljoin


def sanitize_filename(name: str) -> str:
    """Convert a string into a safe filename.

    Strips leading/trailing whitespace, replaces runs of non-alphanumeric
    characters (except hyphens and underscores) with a single underscore,
    and truncates to 200 characters to stay within filesystem limits.
    """
    name = name.strip()
    name = re.sub(r'[^\w\s-]', '', name)
    name = re.sub(r'[\s]+', '_', name)
    name = name.strip('_')
    if not name:
        name = "untitled"
    return name[:200]


def title_from_url(url: str) -> str:
    """Derive a readable name from a URL path."""
    path = urlparse(url).path.rstrip('/')
    segment = path.rsplit('/', 1)[-1] if path else ''
    if segment:
        segment = segment.replace('-', ' ').replace('_', ' ')
        return segment
    return "untitled"


def resolve_url(base: str, href: str) -> str:
    """Resolve a possibly-relative href against a base URL."""
    return urljoin(base, href)


def ensure_directory(path: str) -> None:
    """Create the directory (and parents) if it doesn't exist."""
    os.makedirs(path, exist_ok=True)
