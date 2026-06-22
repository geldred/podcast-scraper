#!/usr/bin/env python3
"""Pass 1: Analyze each podcast transcript with Claude Opus to extract
behavioral patterns, cognitive biases, and product-relevant insights."""

import json
import logging
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

import anthropic

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL = "claude-opus-4-5-20251101"
TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
OUTPUT_DIR = Path(__file__).parent / "output" / "episodes"
MAX_RETRIES = 3
RETRY_BASE_DELAY = 5  # seconds

# Patterns used to strip sponsor/ad blocks from transcripts
AD_PATTERNS = [
    # URLs (sponsor links)
    re.compile(r"https?://\S+", re.IGNORECASE),
    # Common sponsor intro lines
    re.compile(
        r"^.*(?:this episode is (?:brought to you|sponsored) by|"
        r"brought to you by|sponsored by|"
        r"for \d+% off|use code \w+ for|"
        r"go to \S+\.com/\w+).*$",
        re.IGNORECASE | re.MULTILINE,
    ),
]

SYSTEM_PROMPT = """\
You are a behavioral psychology researcher analyzing podcast transcripts from \
"I Will Teach You To Be Rich" by Ramit Sethi. These episodes feature real \
couples and individuals discussing their finances, money psychology, and \
relationship dynamics around money.

Your analysis will be used by a product team building personal finance \
management (PFM) features for a major banking app. Extract insights that \
reveal how real people think, feel, and behave with money — especially the \
gaps between intention and action.

Analyze the transcript and return a JSON object with this exact structure:

{
  "episode_title": "string — cleaned-up title from the transcript or filename",
  "people": {
    "names": ["list of participant names mentioned"],
    "context": "brief description: relationship status, ages, income range, key situation"
  },
  "behavioral_patterns": [
    {
      "pattern": "concise name for the behavior (e.g., 'Financial avoidance through delegation')",
      "description": "what the behavior looks like in practice",
      "evidence": "direct quote from transcript that demonstrates this",
      "frequency_cue": "one of: systemic, recurring, situational, one-time"
    }
  ],
  "cognitive_biases": [
    {
      "bias": "named cognitive bias (e.g., 'Status quo bias', 'Anchoring', 'Present bias')",
      "manifestation": "how this bias shows up specifically in this episode",
      "evidence": "direct quote from transcript"
    }
  ],
  "emotional_dynamics": [
    {
      "dynamic": "name of the emotional pattern (e.g., 'Shame spiral around spending')",
      "description": "how it plays out",
      "trigger": "what triggers this emotional response"
    }
  ],
  "financial_missteps": [
    {
      "misstep": "what went wrong financially",
      "root_cause": "underlying psychological or behavioral cause",
      "evidence": "direct quote"
    }
  ],
  "money_scripts": [
    "list of implicit beliefs about money expressed (e.g., 'Money is scarce', 'I don't deserve to spend on myself', 'Men should be providers')"
  ],
  "relationship_dynamics": [
    "list of relationship patterns around money (e.g., 'One partner controls, other avoids', 'Secret spending', 'Financial infidelity')"
  ],
  "breakthroughs_or_insights": [
    "list of key realizations, aha moments, or mindset shifts that occurred during the episode"
  ],
  "pfm_relevant_signals": [
    {
      "signal": "observable user need or pain point (e.g., 'No visibility into combined household spending')",
      "product_implication": "what a PFM tool could do to address this (e.g., 'Joint spending dashboard with category breakdowns')"
    }
  ]
}

Guidelines:
- Be specific and concrete, not generic. Every insight should be grounded in what actually happened in the episode.
- Use direct quotes as evidence wherever possible. Keep quotes under 2 sentences.
- For cognitive biases, only list biases you can clearly identify from the transcript — don't force-fit.
- For money_scripts, capture the implicit beliefs people reveal, even if they don't state them explicitly.
- For pfm_relevant_signals, think like a product manager: what feature or tool would have helped these people?
- If the episode is a "lessons" or "reaction" episode (Ramit commenting solo), focus on the behavioral insights Ramit highlights rather than participant dynamics.
- Return ONLY valid JSON. No markdown, no commentary outside the JSON."""


def strip_ads(text: str) -> str:
    """Remove sponsor/ad blocks, preamble, and URLs from transcript text."""
    lines = text.split("\n")
    cleaned = []
    skip_block = False

    for line in lines:
        stripped = line.strip()

        # Detect start of ad block (sponsor section)
        if re.search(
            r"this episode is (?:brought to you|sponsored) by",
            stripped,
            re.IGNORECASE,
        ):
            skip_block = True
            continue

        # End ad block at "Show Transcript" marker or first timestamp line
        if skip_block:
            if stripped.lower() in ("show transcript", "show transcript:"):
                skip_block = False
                continue
            if re.search(r"\[\d{2}:\d{2}:\d{2}\]", stripped):
                skip_block = False
                # Fall through to include this line
            else:
                continue

        # Remove standalone URL lines
        if re.match(r"^\s*https?://\S+\s*$", line):
            continue

        # Remove lines that are just "Download the full transcript PDF" etc.
        if re.match(
            r"^(?:Download the full transcript|Tools mentioned in this episode|"
            r"Get the Podcast Newsletter)",
            stripped,
            re.IGNORECASE,
        ):
            continue

        # Remove HTML artifacts
        if re.match(r"^<span\b.*?>.*?</span>$", stripped):
            continue

        # Remove isolated periods (artifact from scraped links)
        if stripped == ".":
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def title_from_filename(filename: str) -> str:
    """Extract a readable title from the transcript filename."""
    name = Path(filename).stem
    # Replace underscores with spaces
    name = name.replace("_", " ")
    # Clean up common patterns
    name = re.sub(r"^Episode (\d+) ", r"Episode \1: ", name)
    return name


def analyze_transcript(client: anthropic.Anthropic, filepath: Path) -> dict | None:
    """Send a single transcript to Claude Opus for analysis."""
    text = filepath.read_text(encoding="utf-8")
    cleaned = strip_ads(text)
    title = title_from_filename(filepath.name)

    user_prompt = f"""Transcript filename: {filepath.name}
Episode title (from filename): {title}

--- TRANSCRIPT START ---
{cleaned}
--- TRANSCRIPT END ---

Analyze this transcript and return the JSON object as specified."""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=8192,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw = response.content[0].text

            # Strip markdown code fences if present
            raw = raw.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)

            result = json.loads(raw)
            result["_meta"] = {
                "filename": filepath.name,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "model": MODEL,
            }
            return result

        except json.JSONDecodeError as e:
            logger.warning(
                "  Attempt %d/%d: Invalid JSON response: %s", attempt, MAX_RETRIES, e
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)
        except anthropic.RateLimitError:
            delay = RETRY_BASE_DELAY * (2**attempt)
            logger.warning(
                "  Rate limited. Waiting %ds before retry %d/%d...",
                delay,
                attempt,
                MAX_RETRIES,
            )
            time.sleep(delay)
        except anthropic.APIError as e:
            logger.error(
                "  Attempt %d/%d: API error: %s", attempt, MAX_RETRIES, e
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)

    return None


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transcripts = sorted(TRANSCRIPTS_DIR.glob("*.txt"))
    if not transcripts:
        logger.error("No transcript files found in %s", TRANSCRIPTS_DIR)
        return 1

    # Check which episodes are already processed (resumable)
    already_done = {p.stem for p in OUTPUT_DIR.glob("*.json")}
    to_process = [t for t in transcripts if t.stem not in already_done]

    logger.info(
        "Found %d transcripts. Already processed: %d. Remaining: %d.",
        len(transcripts),
        len(already_done),
        len(to_process),
    )

    if not to_process:
        logger.info("All episodes already analyzed. Nothing to do.")
        return 0

    client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
    succeeded = 0
    failed = 0
    total_input_tokens = 0
    total_output_tokens = 0

    for i, filepath in enumerate(to_process, start=1):
        logger.info(
            "[%d/%d] Analyzing: %s", i, len(to_process), filepath.name
        )

        result = analyze_transcript(client, filepath)

        if result is None:
            logger.error("  FAILED after %d retries. Skipping.", MAX_RETRIES)
            failed += 1
            continue

        # Write output
        out_path = OUTPUT_DIR / f"{filepath.stem}.json"
        out_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        input_tok = result["_meta"]["input_tokens"]
        output_tok = result["_meta"]["output_tokens"]
        total_input_tokens += input_tok
        total_output_tokens += output_tok

        logger.info(
            "  Saved. Tokens: %d in / %d out", input_tok, output_tok
        )
        succeeded += 1

    logger.info("=" * 60)
    logger.info("Done. Succeeded: %d, Failed: %d", succeeded, failed)
    logger.info(
        "Total tokens: %d input, %d output",
        total_input_tokens,
        total_output_tokens,
    )

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
