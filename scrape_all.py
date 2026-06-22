#!/usr/bin/env python3
"""Discover all podcast episode URLs from the sitemap and scrape any missing transcripts."""

import logging
import os
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

from podcast_scraper.scraper import fetch_page, extract_transcript, build_filename, DEFAULT_HEADERS, DEFAULT_TIMEOUT
from podcast_scraper.utils import ensure_directory, title_from_url

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SITEMAP_URL = "https://www.iwillteachyoutoberich.com/post-sitemap.xml"
OUTPUT_DIR = "./transcripts"
TRANSCRIPT_SELECTOR = "div.textbox"
DELAY_BETWEEN_REQUESTS = 1  # seconds, be polite


def get_episode_urls() -> list[dict]:
    """Fetch the sitemap and extract all podcast episode URLs."""
    logger.info("Fetching sitemap: %s", SITEMAP_URL)
    r = requests.get(SITEMAP_URL, headers=DEFAULT_HEADERS, timeout=DEFAULT_TIMEOUT)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml-xml")
    all_urls = [loc.text for loc in soup.find_all("loc")]

    # Match episode URL patterns:
    #   /001-name/  (zero-padded 3 digits)
    #   /episode-NNN-.../
    #   /1NN-name/ or /2NN-name/ (100+ bare numbers)
    pattern = re.compile(r"iwillteachyoutoberich\.com/(0\d{2}-|episode-\d+|[12]\d{2}-)")

    episodes = []
    for url in all_urls:
        if pattern.search(url):
            slug = url.split(".com/")[1].rstrip("/")
            if slug.startswith("episode-"):
                m = re.match(r"episode-(\d+)", slug)
            else:
                m = re.match(r"(\d+)", slug)
            num = int(m.group(1)) if m else 0
            episodes.append({"url": url, "number": num, "slug": slug})

    episodes.sort(key=lambda e: e["number"])
    return episodes


def already_scraped_numbers(output_dir: str) -> set[int]:
    """Check which episode numbers already have transcript files."""
    scraped = set()
    if not os.path.isdir(output_dir):
        return scraped
    for fname in os.listdir(output_dir):
        m = re.match(r"(\d+)", fname)
        if m:
            scraped.add(int(m.group(1)))
        # Also match "Episode_NNN_" pattern
        m2 = re.match(r"Episode_(\d+)", fname)
        if m2:
            scraped.add(int(m2.group(1)))
    return scraped


def main():
    episodes = get_episode_urls()
    logger.info("Found %d episode URLs in sitemap.", len(episodes))

    ensure_directory(OUTPUT_DIR)
    done = already_scraped_numbers(OUTPUT_DIR)
    logger.info("Already scraped: %d episodes. Skipping those.", len(done))

    to_scrape = [e for e in episodes if e["number"] not in done]
    logger.info("Remaining to scrape: %d episodes.", len(to_scrape))

    if not to_scrape:
        logger.info("Nothing to do.")
        return 0

    saved = 0
    failed = 0
    for i, ep in enumerate(to_scrape, start=1):
        logger.info("[%d/%d] Episode %d: %s", i, len(to_scrape), ep["number"], ep["url"])

        soup = fetch_page(ep["url"])
        if soup is None:
            failed += 1
            continue

        transcript = extract_transcript(soup, selector=TRANSCRIPT_SELECTOR)
        if not transcript:
            logger.warning("  No transcript found, skipping.")
            failed += 1
            continue

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else title_from_url(ep["url"])
        filename = build_filename(title)
        filepath = os.path.join(OUTPUT_DIR, filename)

        # Avoid overwriting
        base, ext = os.path.splitext(filepath)
        counter = 1
        while os.path.exists(filepath):
            filepath = f"{base}_{counter}{ext}"
            counter += 1

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(transcript)
            logger.info("  Saved: %s", filepath)
            saved += 1
        except OSError as exc:
            logger.error("  Failed to write %s: %s", filepath, exc)
            failed += 1

        time.sleep(DELAY_BETWEEN_REQUESTS)

    logger.info("Done. Saved %d, failed %d.", saved, failed)
    return 0 if saved > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
