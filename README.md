# Podcast Transcript Analysis Pipeline

A three-stage pipeline that **scrapes** podcast transcripts, **analyzes** each one with
Claude for behavioral and psychological patterns, and **synthesizes** the results into
cross-episode themes for product research.

It's built around the *I Will Teach You To Be Rich* podcast (Ramit Sethi), where real
people talk candidly about money, psychology, and relationships — a rich corpus for
understanding how people actually behave with their finances (not how they say they do).

## How it works

```
scrape            →   analyze (per episode)      →   synthesize (across episodes)
transcripts/*.txt     output/episodes/*.json          output/synthesis.json + .md
```

1. **Scrape** — [`scrape_all.py`](scrape_all.py) reads the site's `sitemap.xml`, finds
   episode URLs, and saves each transcript as a `.txt`. It's polite (1s delay between
   requests, descriptive User-Agent) and resumable (skips episodes already downloaded).
2. **Analyze — Pass 1** — [`analyze_episodes.py`](analyze_episodes.py) sends each
   transcript to Claude Opus with a behavioral-psychology system prompt and extracts a
   structured JSON record per episode: behavioral patterns, cognitive biases, emotional
   dynamics, money scripts, relationship dynamics, and product-relevant signals.
3. **Synthesize — Pass 2** — [`synthesize_themes.py`](synthesize_themes.py) aggregates
   all per-episode records into cross-episode themes and a written synthesis.

The reusable scraping core lives in the [`podcast_scraper/`](podcast_scraper/) package
(`scraper.py`, `cli.py`, `utils.py`); `scrape_all.py` is the site-specific driver.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# The analysis stages need an Anthropic API key:
cp .env.example .env        # then edit .env and paste your key
```

## Usage

```bash
# 1. Scrape transcripts  ->  transcripts/
python scrape_all.py

# 2. Analyze each transcript  ->  output/episodes/*.json
python analyze_episodes.py

# 3. Synthesize across episodes  ->  output/synthesis.json + markdown
python synthesize_themes.py
```

Both analysis stages are **resumable** — rerun them and they skip work already done,
which matters for long, rate-limited API jobs.

The scraping core is generic and can target other sites directly:

```bash
python -m podcast_scraper.cli \
  --url <show-page-url> \
  --output transcripts/ \
  --transcript-selector "div.textbox"
```

## What's included — and what's not

- **Included:** the pipeline code and the *derived* analysis under `output/`
  (per-episode JSON records and the cross-episode synthesis).
- **Not included:** the raw episode transcripts. They are third-party copyrighted
  content and are intentionally excluded from this repo. Run `scrape_all.py` to fetch
  your own local copies into `transcripts/`.

## Notes on use

- The per-episode analyses and synthesis are derived from copyrighted podcast content
  and reference real individuals. Treat them as **private research material** — don't
  redistribute them.
- The [`LICENSE`](LICENSE) (MIT) covers **the code only** — not the podcast content or
  the derived analyses.
- Be a good scraping citizen: keep the rate limiting and the descriptive User-Agent in
  place, and respect the source site's terms.

## Stack

Python 3 · `requests` / `beautifulsoup4` / `lxml` (scraping) · `anthropic` /
`python-dotenv` (analysis).
