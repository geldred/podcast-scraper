#!/usr/bin/env python3
"""CLI entry point for the podcast transcript scraper."""

import argparse
import logging
import os
import sys

from .scraper import fetch_page, find_episode_links, scrape_episode, build_filename
from .utils import ensure_directory

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape podcast transcripts from episode web pages."
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Podcast show page URL that lists episodes.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Directory to save transcript text files.",
    )
    parser.add_argument(
        "--episode-selector",
        default=None,
        help="CSS selector for episode links on the show page.",
    )
    parser.add_argument(
        "--transcript-selector",
        default=None,
        help="CSS selector for transcript content on episode pages.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    args = parse_args(argv)

    # Step 1: Fetch the show page
    logger.info("Fetching show page: %s", args.url)
    soup = fetch_page(args.url)
    if soup is None:
        logger.error("Could not fetch show page. Exiting.")
        return 1

    # Step 2: Find episode links
    episodes = find_episode_links(soup, args.url, selector=args.episode_selector)
    if not episodes:
        logger.error("No episode links found on the show page.")
        return 1
    logger.info("Found %d episode link(s).", len(episodes))

    # Step 3: Prepare output directory
    ensure_directory(args.output)

    # Step 4: Visit each episode and save transcript
    saved = 0
    failed = 0
    for i, episode in enumerate(episodes, start=1):
        logger.info("[%d/%d] Processing: %s", i, len(episodes), episode["url"])

        result = scrape_episode(episode["url"], transcript_selector=args.transcript_selector)
        if result is None:
            failed += 1
            continue

        filename = build_filename(result["title"])
        filepath = os.path.join(args.output, filename)

        # Avoid overwriting: append a counter if file exists
        base, ext = os.path.splitext(filepath)
        counter = 1
        while os.path.exists(filepath):
            filepath = f"{base}_{counter}{ext}"
            counter += 1

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(result["transcript"])
            logger.info("  Saved: %s", filepath)
            saved += 1
        except OSError as exc:
            logger.error("  Failed to write %s: %s", filepath, exc)
            failed += 1

    logger.info("Done. Saved %d transcript(s), %d failed.", saved, failed)
    return 0 if saved > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
