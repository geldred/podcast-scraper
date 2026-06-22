#!/usr/bin/env python3
"""Pass 2: Synthesize per-episode analyses into aggregated themes,
behavioral patterns, and product opportunity areas."""

import json
import logging
import os
import re
import sys
import time
from datetime import datetime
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
EPISODES_DIR = Path(__file__).parent / "output" / "episodes"
OUTPUT_DIR = Path(__file__).parent / "output"
MAX_RETRIES = 3
RETRY_BASE_DELAY = 10

# Opus has a 200K context window. We'll batch if the payload exceeds this
# conservative threshold (in characters — roughly 4 chars per token).
BATCH_CHAR_THRESHOLD = 500_000  # ~125K tokens, leaving room for system + output


SYSTEM_PROMPT = """\
You are a senior behavioral researcher and product strategist. You have been \
given per-episode analyses from {episode_count} episodes of the "I Will Teach \
You To Be Rich" podcast by Ramit Sethi, where real people discuss their \
finances, money psychology, and relationship dynamics.

Your audience is a product team at a major bank building embedded personal \
finance management (PFM) and money management features. They need to \
understand real user behavior — not what people say they do, but what they \
actually do — to build tools that work for how people really behave with money.

Synthesize all the per-episode analyses into a comprehensive thematic report. \
Return a JSON object with this exact structure:

{{
  "meta": {{
    "episodes_analyzed": {episode_count},
    "analysis_date": "{date}"
  }},
  "behavioral_themes": [
    {{
      "theme": "descriptive name",
      "prevalence": "appeared in approximately N of {episode_count} episodes",
      "description": "what this pattern looks like in practice across multiple people",
      "sub_patterns": ["specific variations of this theme"],
      "example_episodes": ["episode titles where this was most prominent"],
      "representative_quotes": ["1-2 direct quotes that best illustrate this theme"],
      "severity": "how much financial damage this pattern typically causes (low/medium/high)"
    }}
  ],
  "cognitive_bias_inventory": [
    {{
      "bias": "named bias",
      "frequency": "how often it appeared across episodes",
      "typical_manifestation": "how it most commonly shows up in money decisions",
      "example_episodes": ["episodes"],
      "financial_impact": "what damage this bias typically causes"
    }}
  ],
  "emotional_trigger_map": [
    {{
      "trigger": "what initiates the emotional response",
      "emotional_response": "what people feel",
      "behavioral_result": "what they do as a result",
      "prevalence": "how common across episodes"
    }}
  ],
  "common_financial_missteps": [
    {{
      "misstep": "what goes wrong",
      "root_cause_pattern": "the underlying behavioral or psychological driver",
      "prevalence": "how many episodes featured this",
      "typical_profile": "who tends to make this mistake and why"
    }}
  ],
  "money_script_archetypes": [
    {{
      "archetype": "name for this cluster of beliefs (e.g., 'The Scarcity Mindset')",
      "core_beliefs": ["the implicit beliefs about money"],
      "behavioral_signatures": ["observable behaviors that stem from these beliefs"],
      "prevalence": "how many episodes featured people with this script",
      "typical_demographics": "who tends to hold these beliefs"
    }}
  ],
  "relationship_money_archetypes": [
    {{
      "archetype": "name (e.g., 'The Controller & The Avoider')",
      "description": "how this dynamic plays out",
      "prevalence": "how often seen",
      "conflict_points": ["where this dynamic creates friction"],
      "resolution_patterns": ["what helped couples with this pattern, if anything"]
    }}
  ],
  "product_opportunity_areas": [
    {{
      "opportunity": "specific feature or product concept",
      "behavioral_basis": "the pattern(s) it addresses",
      "user_need": "the job-to-be-done in the user's language",
      "episodes_supporting": ["episodes that demonstrate this need"],
      "design_considerations": "what to keep in mind when building this — pitfalls, behavioral nuances"
    }}
  ],
  "jobs_to_be_done": [
    {{
      "job": "when I [situation], I want to [motivation], so I can [outcome]",
      "frequency": "how common this job is across episodes",
      "current_workarounds": "how people currently try to do this (often poorly)",
      "emotional_dimension": "the feelings involved"
    }}
  ],
  "key_quotes": [
    {{
      "quote": "direct quote",
      "episode": "episode title",
      "context": "what it illustrates",
      "theme": "which theme it maps to"
    }}
  ]
}}

Guidelines:
- Rank themes by prevalence (most common first).
- Be specific and concrete. Every theme should be grounded in actual episode evidence.
- For product_opportunity_areas, think like a PM at a bank: what is feasible, high-impact, and differentiated?
- For jobs_to_be_done, use the classic JTBD format and make them specific to money management.
- Include 15-25 key_quotes that a product team would find most compelling for building empathy.
- Don't just list — synthesize. Look for patterns ACROSS episodes, not just within them.
- Return ONLY valid JSON. No markdown, no commentary outside the JSON."""


def load_episode_analyses(episodes_dir: Path) -> list[dict]:
    """Load all per-episode JSON files."""
    analyses = []
    for path in sorted(episodes_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Strip _meta to save tokens in the synthesis payload
        data.pop("_meta", None)
        analyses.append(data)
    return analyses


def compact_for_payload(analyses: list[dict]) -> str:
    """Serialize analyses compactly for the API payload."""
    return json.dumps(analyses, separators=(",", ":"), ensure_ascii=False)


def call_opus(
    client: anthropic.Anthropic, system: str, user_content: str
) -> dict | None:
    """Call Opus with retries and return parsed JSON (uses streaming)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw_parts = []
            input_tokens = 0
            output_tokens = 0
            with client.messages.stream(
                model=MODEL,
                max_tokens=32768,
                system=system,
                messages=[{"role": "user", "content": user_content}],
            ) as stream:
                for text in stream.text_stream:
                    raw_parts.append(text)
                response = stream.get_final_message()
                input_tokens = response.usage.input_tokens
                output_tokens = response.usage.output_tokens

            raw = "".join(raw_parts).strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)

            result = json.loads(raw)
            logger.info(
                "  Tokens: %d input / %d output",
                input_tokens,
                output_tokens,
            )
            return result

        except json.JSONDecodeError as e:
            logger.warning(
                "  Attempt %d/%d: Invalid JSON: %s", attempt, MAX_RETRIES, e
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)
        except anthropic.RateLimitError:
            delay = RETRY_BASE_DELAY * (2**attempt)
            logger.warning("  Rate limited. Waiting %ds...", delay)
            time.sleep(delay)
        except anthropic.APIError as e:
            logger.error("  Attempt %d/%d: API error: %s", attempt, MAX_RETRIES, e)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)

    return None


def synthesize_batch(
    client: anthropic.Anthropic, analyses: list[dict], batch_label: str
) -> dict | None:
    """Run synthesis on a batch of episode analyses."""
    payload = compact_for_payload(analyses)
    date = datetime.now().strftime("%Y-%m-%d")
    system = SYSTEM_PROMPT.format(episode_count=len(analyses), date=date)

    user_content = f"""Here are the per-episode analyses for {len(analyses)} episodes:

{payload}

Synthesize these into the thematic report JSON as specified."""

    logger.info("  Payload size: %d characters (~%d tokens)", len(payload), len(payload) // 4)
    return call_opus(client, system, user_content, )


def merge_syntheses(
    client: anthropic.Anthropic, batch_results: list[dict], total_episodes: int
) -> dict | None:
    """Merge multiple batch syntheses into a final report."""
    logger.info("Merging %d batch syntheses into final report...", len(batch_results))

    payload = compact_for_payload(batch_results)
    date = datetime.now().strftime("%Y-%m-%d")

    system = f"""\
You are a senior behavioral researcher. You have been given {len(batch_results)} \
partial synthesis reports, each covering a batch of podcast episodes. \
The total corpus is {total_episodes} episodes.

Merge these partial reports into ONE final comprehensive report using the \
same JSON schema as the inputs. Deduplicate themes, aggregate prevalence \
counts, pick the best quotes, and produce a unified view.

Return ONLY valid JSON matching the schema of the input reports, with \
meta.episodes_analyzed set to {total_episodes} and \
meta.analysis_date set to "{date}"."""

    user_content = f"""Here are the partial synthesis reports to merge:

{payload}

Merge into a single unified report."""

    return call_opus(client, system, user_content)


def json_to_markdown(data: dict) -> str:
    """Convert the synthesis JSON to a readable markdown report."""
    lines = []
    meta = data.get("meta", {})
    lines.append(f"# Podcast Transcript Analysis — Thematic Synthesis")
    lines.append(f"")
    lines.append(f"**Episodes analyzed:** {meta.get('episodes_analyzed', 'N/A')}")
    lines.append(f"**Date:** {meta.get('analysis_date', 'N/A')}")
    lines.append("")

    # Behavioral Themes
    lines.append("## Behavioral Themes")
    lines.append("")
    for item in data.get("behavioral_themes", []):
        lines.append(f"### {item.get('theme', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')} | **Severity:** {item.get('severity', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        subs = item.get("sub_patterns", [])
        if subs:
            lines.append("**Sub-patterns:**")
            for s in subs:
                lines.append(f"- {s}")
            lines.append("")
        quotes = item.get("representative_quotes", [])
        if quotes:
            for q in quotes:
                lines.append(f"> {q}")
                lines.append("")
        eps = item.get("example_episodes", [])
        if eps:
            lines.append(f"*Example episodes: {', '.join(eps)}*")
            lines.append("")

    # Cognitive Bias Inventory
    lines.append("## Cognitive Bias Inventory")
    lines.append("")
    for item in data.get("cognitive_bias_inventory", []):
        lines.append(f"### {item.get('bias', 'Unnamed')}")
        lines.append(f"**Frequency:** {item.get('frequency', 'N/A')}")
        lines.append("")
        lines.append(item.get("typical_manifestation", ""))
        lines.append("")
        lines.append(f"**Financial impact:** {item.get('financial_impact', 'N/A')}")
        lines.append("")

    # Emotional Trigger Map
    lines.append("## Emotional Trigger Map")
    lines.append("")
    lines.append("| Trigger | Emotional Response | Behavioral Result | Prevalence |")
    lines.append("|---|---|---|---|")
    for item in data.get("emotional_trigger_map", []):
        lines.append(
            f"| {item.get('trigger', '')} | {item.get('emotional_response', '')} "
            f"| {item.get('behavioral_result', '')} | {item.get('prevalence', '')} |"
        )
    lines.append("")

    # Common Financial Missteps
    lines.append("## Common Financial Missteps")
    lines.append("")
    for item in data.get("common_financial_missteps", []):
        lines.append(f"### {item.get('misstep', 'Unnamed')}")
        lines.append(f"**Root cause:** {item.get('root_cause_pattern', 'N/A')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')}")
        lines.append(f"**Typical profile:** {item.get('typical_profile', 'N/A')}")
        lines.append("")

    # Money Script Archetypes
    lines.append("## Money Script Archetypes")
    lines.append("")
    for item in data.get("money_script_archetypes", []):
        lines.append(f"### {item.get('archetype', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')}")
        lines.append("")
        beliefs = item.get("core_beliefs", [])
        if beliefs:
            lines.append("**Core beliefs:**")
            for b in beliefs:
                lines.append(f"- {b}")
            lines.append("")
        sigs = item.get("behavioral_signatures", [])
        if sigs:
            lines.append("**Behavioral signatures:**")
            for s in sigs:
                lines.append(f"- {s}")
            lines.append("")

    # Relationship Money Archetypes
    lines.append("## Relationship Money Archetypes")
    lines.append("")
    for item in data.get("relationship_money_archetypes", []):
        lines.append(f"### {item.get('archetype', 'Unnamed')}")
        lines.append(f"**Prevalence:** {item.get('prevalence', 'N/A')}")
        lines.append("")
        lines.append(item.get("description", ""))
        lines.append("")
        conflicts = item.get("conflict_points", [])
        if conflicts:
            lines.append("**Conflict points:**")
            for c in conflicts:
                lines.append(f"- {c}")
            lines.append("")
        resolutions = item.get("resolution_patterns", [])
        if resolutions:
            lines.append("**Resolution patterns:**")
            for r in resolutions:
                lines.append(f"- {r}")
            lines.append("")

    # Product Opportunity Areas
    lines.append("## Product Opportunity Areas")
    lines.append("")
    for i, item in enumerate(data.get("product_opportunity_areas", []), 1):
        lines.append(f"### {i}. {item.get('opportunity', 'Unnamed')}")
        lines.append(f"**Behavioral basis:** {item.get('behavioral_basis', 'N/A')}")
        lines.append(f"**User need:** {item.get('user_need', 'N/A')}")
        lines.append("")
        lines.append(f"**Design considerations:** {item.get('design_considerations', 'N/A')}")
        lines.append("")
        eps = item.get("episodes_supporting", [])
        if eps:
            lines.append(f"*Supporting episodes: {', '.join(eps)}*")
            lines.append("")

    # Jobs to be Done
    lines.append("## Jobs to Be Done")
    lines.append("")
    for item in data.get("jobs_to_be_done", []):
        lines.append(f"**{item.get('job', 'Unnamed')}**")
        lines.append(f"- Frequency: {item.get('frequency', 'N/A')}")
        lines.append(f"- Current workarounds: {item.get('current_workarounds', 'N/A')}")
        lines.append(f"- Emotional dimension: {item.get('emotional_dimension', 'N/A')}")
        lines.append("")

    # Key Quotes
    lines.append("## Key Quotes")
    lines.append("")
    for item in data.get("key_quotes", []):
        lines.append(f"> \"{item.get('quote', '')}\"")
        lines.append(f">")
        lines.append(f"> — *{item.get('episode', 'Unknown')}*")
        lines.append(f">")
        lines.append(f"> Context: {item.get('context', '')} | Theme: {item.get('theme', '')}")
        lines.append("")

    return "\n".join(lines)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    analyses = load_episode_analyses(EPISODES_DIR)
    if not analyses:
        logger.error("No episode analyses found in %s. Run analyze_episodes.py first.", EPISODES_DIR)
        return 1

    logger.info("Loaded %d episode analyses.", len(analyses))

    client = anthropic.Anthropic()
    payload_size = len(compact_for_payload(analyses))
    logger.info("Total payload size: %d characters (~%d tokens)", payload_size, payload_size // 4)

    if payload_size <= BATCH_CHAR_THRESHOLD:
        # Single-shot synthesis
        logger.info("Payload fits in one request. Running single-shot synthesis...")
        result = synthesize_batch(client, analyses, "all")
    else:
        # Batch synthesis + merge
        batch_size = len(analyses) // ((payload_size // BATCH_CHAR_THRESHOLD) + 1)
        batches = [
            analyses[i : i + batch_size]
            for i in range(0, len(analyses), batch_size)
        ]
        logger.info(
            "Payload too large for one request. Splitting into %d batches of ~%d episodes.",
            len(batches),
            batch_size,
        )

        batch_results = []
        for i, batch in enumerate(batches, 1):
            logger.info("Processing batch %d/%d (%d episodes)...", i, len(batches), len(batch))
            batch_result = synthesize_batch(client, batch, f"batch_{i}")
            if batch_result is None:
                logger.error("Batch %d failed. Aborting.", i)
                return 1
            batch_results.append(batch_result)

        result = merge_syntheses(client, batch_results, len(analyses))

    if result is None:
        logger.error("Synthesis failed.")
        return 1

    # Write JSON output
    json_path = OUTPUT_DIR / "synthesis.json"
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved JSON: %s", json_path)

    # Write Markdown report
    md_path = OUTPUT_DIR / "synthesis.md"
    md_path.write_text(json_to_markdown(result), encoding="utf-8")
    logger.info("Saved report: %s", md_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
