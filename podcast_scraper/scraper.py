import logging
from typing import Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from .utils import sanitize_filename, title_from_url, resolve_url

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 30
DEFAULT_HEADERS = {
    "User-Agent": "PodcastTranscriptScraper/1.0",
}


def fetch_page(url: str) -> Optional[BeautifulSoup]:
    """Fetch a URL and return a parsed BeautifulSoup document, or None on failure."""
    try:
        response = requests.get(url, headers=DEFAULT_HEADERS, timeout=DEFAULT_TIMEOUT)
        response.raise_for_status()
        return BeautifulSoup(response.text, "lxml")
    except requests.RequestException as exc:
        logger.error("Failed to fetch %s: %s", url, exc)
        return None


def find_episode_links(soup: BeautifulSoup, base_url: str,
                       selector: Optional[str] = None) -> list[dict]:
    """Extract episode links from a show page.

    Returns a list of dicts with 'url' and 'title' keys.
    If a CSS selector is provided, it is used to locate the <a> tags.
    Otherwise, all <a> tags with an href are returned.
    """
    if selector:
        elements = soup.select(selector)
    else:
        elements = soup.find_all("a", href=True)

    episodes = []
    seen_urls = set()
    for el in elements:
        href = el.get("href")
        if not href:
            continue
        url = resolve_url(base_url, href)
        if url in seen_urls:
            continue
        seen_urls.add(url)
        title = el.get_text(strip=True) or title_from_url(url)
        episodes.append({"url": url, "title": title})

    return episodes


def extract_transcript(soup: BeautifulSoup,
                       selector: Optional[str] = None) -> Optional[str]:
    """Extract transcript text from an episode page.

    If a CSS selector is provided, text is extracted from matching elements.
    Otherwise, the full page body text is returned as a fallback.
    """
    if selector:
        elements = soup.select(selector)
        if not elements:
            return None
        parts = [el.get_text(separator="\n", strip=True) for el in elements]
        return "\n\n".join(parts)

    body = soup.find("body")
    if body:
        return body.get_text(separator="\n", strip=True)
    return None


def scrape_episode(url: str, transcript_selector: Optional[str] = None) -> Optional[dict]:
    """Fetch an episode page and extract its title and transcript.

    Returns a dict with 'title' and 'transcript' keys, or None on failure.
    """
    soup = fetch_page(url)
    if soup is None:
        return None

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else title_from_url(url)

    transcript = extract_transcript(soup, selector=transcript_selector)
    if not transcript:
        logger.warning("No transcript content found on %s", url)
        return None

    return {"title": title, "transcript": transcript}


def build_filename(title: str) -> str:
    """Create a .txt filename from an episode title."""
    return sanitize_filename(title) + ".txt"
