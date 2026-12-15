# screening-assistant

An LLM agent for the **full-text screening of scientific articles** in a literature review. It goes through a folder of PDFs, has a model read each article in full, decides whether the article fits your project and extracts the information you define in `config.json`. Every important statement must be backed by a verbatim quote and the program checks each quote against the article text. The result is one Excel workbook with an `accepted` and a `rejected` sheet.

Independently of the model, the program can also check where an article was published: the publication type, whether the source is peer reviewed, whether the article was retracted and the journal's CiteScore rank and percentile in Scopus. It can filter articles on these.

## How it works

```
                      ┌─► Crossref / Scopus (optional source check) ─┐
PDF folder ─► CLI ─► ScreeningService                                ├─► cache (JSON per article) ─► Excel
                      └─► LLM engine reads the trimmed PDF ──────────┘
                           ▲ submit_assessment, verify_quote
                           └── checks: structure, quotes, abstract, keywords
```

1. **References are removed** from each PDF (`strip_references`). Pages containing only the reference list are dropped; where references share a page with text or an appendix, only their lines are blanked out. The original file is never changed.
2. **The model receives the whole trimmed PDF** (text, tables, figures, layout) together with the mapping to the original page numbers. The program does not feed the model its own text extraction.
3. The model returns its assessment by calling the `submit_assessment` tool. It can check a quote with `verify_quote` beforehand.
4. **Every quote is verified by code** against the PDF text layer. Matching tolerates line breaks, hyphenation and typographic quotes; the threshold is `agent.quote_match_threshold`. A quote that is not found is sent back to the model for correction. If it still does not match after `agent.max_quote_fix_rounds` rounds, it is written to Excel marked `!UNVERIFIED` and the row is highlighted. The abstract and the article's keywords are verified the same way.
5. **Every column needs a supporting quote**, or the exact marker "Not stated in the article" when the article does not contain the information. There is deliberately no opt-out: requiring evidence is the main guard against hallucinated content.
6. **Scanned PDFs without a text layer** are still assessed (the model sees the page images), but their quotes cannot be verified; such articles are flagged.
7. Each result is stored in `output/cache/*.json`. Re-running skips articles that are already assessed, unless the file, the engine, the model, the language, the project or the columns changed.

The program's own text extraction is used only internally: to find the reference list, verify quotes, detect scans and read the DOI. To see exactly what the model receives, use `trim-pdfs`.

**The model must accept PDF input**: Claude (API or Claude Code), or for the `openai` engine e.g. GPT-4.1 / GPT-5 through the OpenAI API. Models without PDF support (many local models served through Ollama / LM Studio) will not work.

## The workbook

Sheets:

- `accepted`: articles the model accepted that also pass the source filter.
- `rejected`: articles the model rejected, plus articles rejected by the source filter (with the reason in "Decision rationale").
- `_run_info`: the last run's date, engine, model, counts, errors, token usage and source-check settings, plus the topic, criteria and column instructions used.

Columns, in this order:

| Column | Source | Always present |
|---|---|---|
| Title | model | yes |
| Abstract | copied verbatim by the model, verified against the PDF; empty when the article has none | yes |
| Keywords (article) | the article's own keyword list copied verbatim, verified; empty when it has none | yes |
| Keywords (agent) | 5-10 keywords the model chooses from the content (methods, domain, task, data) | yes |
| Publisher, Year, DOI | model (taken from the article) | yes |
| Summary | 3-5 sentences on aim, method and main findings | yes |
| Publication type, Journal / conference, Peer reviewed, CiteScore (Scopus), Rank and percentile in subject area (Scopus) | Crossref and Scopus | when `source_check.enabled` |
| *one pair per configured column*: `<name>` and `<name> – quotes` | model description + verified quotes | as configured |
| Decision rationale, Quotes (decision), Confidence | model | yes |
| Flags | program | yes |
| File | program | yes |

The CiteScore cell links to the journal's page in Scopus. Flags point a human reviewer to what needs checking: no text layer (scan), unverified quotes, unverified abstract or keywords, a missing quote, low decision confidence, a retracted article, a source that is not peer reviewed, or peer review that could not be confirmed.

Descriptions, the summary and the rationale are written in `output_language`; quotes, the abstract and the keywords stay in the article's language.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
```

## Configuration

Copy `config.example.json` to `config.json` and fill it in. `config.json` is in `.gitignore`.

| Field | Meaning |
|---|---|
| `articles_dir` | folder with the PDF articles (relative paths are resolved from the config's location) |
| `output_file` | path of the `.xlsx` workbook |
| `output_language` | language of descriptions and workbook labels: `en` or `pl`. Other codes are passed to the model, but the workbook labels fall back to English |
| `strip_references` | remove the reference list from the PDF sent to the model |
| `input.recursive` | also look for PDFs in subfolders; the article id is then the relative path, e.g. `cohort/study.pdf` |
| `llm.provider` | engine: `openai` (default), `anthropic` or `claude_code` (see "Engines") |
| `llm.base_url`, `llm.model` | for `openai`: an OpenAI-compatible API whose model accepts PDF files |
| `llm.effort` | Claude only: `low`, `medium`, `high`, `xhigh`, `max` |
| `llm.claude_code` | `claude_code` only: `executable` (path to `claude`) and `timeout_seconds` per article |
| `llm.price_per_million_*` | optional prices used by `estimate` |
| `project` | topic, description, inclusion and exclusion criteria |
| `columns` | what to extract: `name` is the Excel column, `instruction` tells the model what to look for |
| `agent` | loop limit, number of quote-fix rounds, quote match threshold (0-100) |
| `source_check` | source verification and filter (see "Source verification") |

### Writing the project and the columns

The example config is deliberately generic. Replace the topic, description and criteria with your own; the description is the most important part, as the model uses it to judge relevance. Each column is one question answered for every article, for example:

| Column | Instruction (shortened) |
|---|---|
| `Domain_Task` | application domain, the concrete task or problem, intended users |
| `Dataset` | data source, setting, size, data types, public or private |
| `Limitations` | limitations reported by the authors |
| `Future_Work` | future work and open questions proposed by the authors |

Add columns for what your review needs (methods, metrics, results, study design, population...). Ask for what the authors state, not for the model's opinion, so every answer can be supported by a quote. Changing the project or the columns re-assesses all articles on the next `run`.

### Secrets

Keys can be put in `config.json` (which is not committed) or in environment variables / a `.env` file in the folder you run the program from (also ignored by git):

| Key | Used for |
|---|---|
| `LLM_API_KEY` or `llm.api_key` | the `openai` engine |
| `ANTHROPIC_API_KEY` or `llm.api_key` (or `ant auth login`) | the `anthropic` engine |
| `SCOPUS_API_KEY` or `source_check.scopus_api_key` | Scopus metrics (the value in `config.json` takes precedence) |

The `claude_code` engine and Crossref need no key.

## Usage

```powershell
.venv\Scripts\screening-assistant validate-config config.json
.venv\Scripts\screening-assistant estimate config.json
.venv\Scripts\screening-assistant trim-pdfs config.json
.venv\Scripts\screening-assistant run config.json
.venv\Scripts\screening-assistant rebuild-excel config.json
```

| Command | What it does |
|---|---|
| `validate-config` | checks the config and shows the columns and the source-check settings |
| `estimate` | estimates tokens (text and an image of every page sent) and the cost |
| `trim-pdfs [--output-dir DIR]` | saves the PDFs exactly as sent to the model (default `output/trimmed_pdfs`) |
| `run [--only file.pdf] [--limit N] [--force] [-v]` | assesses the articles and writes the workbook |
| `rebuild-excel` | rebuilds the workbook from the cache without calling the model |

A good first step is `run config.json --limit 2` and a look at the workbook before running the whole folder. If the workbook is open in Excel, the program writes a timestamped copy instead.

## Engines

### Claude through the API (`provider: anthropic`)

The built-in agent through the official `anthropic` SDK. The trimmed PDF is sent as a document; the system prompt and the article are cached; the model uses adaptive thinking; if the API refuses for safety reasons, it falls back to another model.

```json
"llm": {
  "provider": "anthropic",
  "model": "claude-opus-5-5",
  "effort": "high",
  "max_output_tokens": 32000
}
```

Billing is per token, separate from a Claude subscription. Put the prices in `price_per_million_*` so `estimate` can show the cost.

### Claude Code (`provider: claude_code`), within a Claude subscription

`run` starts a separate `claude -p` session for each article (a fresh context). The trimmed PDF is written to the work folder `output/claude_code_work`, and Claude Code runs there with a single built-in tool, `Read`, which cannot reach files outside that folder. Through the program's MCP server it gets the instructions, may check quotes and submits the assessment with `submit_assessment`. The server validates the submission, verifies the quotes, sends problems back and stores the result.

```json
"llm": {
  "provider": "claude_code",
  "model": "claude-opus-5-5",
  "effort": "medium",
  "claude_code": {"executable": "claude", "timeout_seconds": 1800}
}
```

- Claude Code must be installed and logged in (`claude` on PATH, or its full path in `executable`).
- `ANTHROPIC_API_KEY` is not passed to Claude Code, so it uses the subscription rather than API credits.
- The PDF copy is deleted after each article and the work folder at the end of `run`.
- Subscription limits apply. `run` can be interrupted and resumed: finished results are in the cache.

### OpenAI-compatible APIs (`provider: openai`)

The built-in agent with any chat-completions endpoint (`llm.base_url`) whose model accepts PDF files.

## Source verification (Crossref and Scopus)

An optional step that does not involve the model.

```json
"source_check": {
  "enabled": true,
  "scopus_api_key": "",
  "require_peer_reviewed": true,
  "min_citescore_percentile": 50,
  "reject_unknown": false
}
```

1. **Identification.** The DOI comes from the first pages of the PDF (or an arXiv stamp) and, after assessment, from the model. Crossref gives the publication type (journal article, conference paper, preprint...), the journal or conference, ISSN, year, retractions, and the published version of a preprint.
2. **Peer review** is not stated by any database, so it is inferred: a journal or proceedings indexed in Scopus → `yes`; a preprint (Crossref `posted-content`, arXiv) → `no`; everything else (no DOI, no ISSN, source not in Scopus, no Scopus key) → `unknown`. The workbook always shows the basis of the verdict.
3. **Metrics.** The Scopus Serial Title API (`view=CITESCORE`) gives the CiteScore of the latest complete year and the rank and percentile in every Scopus subject area, the same figures as on the source page at scopus.com. Each journal is looked up once per run.
4. **Filter.** An article is rejected when it was retracted, when `require_peer_reviewed` is set and the source is not peer reviewed, or when its best percentile is below `min_citescore_percentile`. `unknown` cases are only flagged unless `reject_unknown` is set.

When the DOI found in the PDF is confirmed by the article's title, a rejection happens **before** the article is sent to the model, at no token cost. Otherwise the article is assessed and the filter is applied with the DOI the model reported. The rules are applied again every time the workbook is written, so changing them needs no re-assessment (`rebuild-excel` is enough); an article that was filtered out is assessed on the next `run` once the rules let it through. For articles assessed before the check was enabled, `run` adds the source data without calling the model.

A Scopus key is issued at dev.elsevier.com; access to the metrics usually requires an institutional network or entitlement. Without a key only Crossref is used (publication type, preprints, retractions). Only DOIs and ISSNs are sent to Crossref and Scopus. A contact e-mail for Crossref (`crossref_mailto`) is optional.

## Input files and the cache

- Only `.pdf` files are read (case-insensitive extension). **Archives (`.zip`, `.7z`, `.rar`...) are not opened** and other files are ignored: extract archives into `articles_dir` (or a subfolder, with `input.recursive: true`) first.
- The cache keeps one JSON file per article, overwritten when the article is assessed again; there is no history of earlier assessments.
- The workbook is rebuilt from the cache for the PDFs currently in `articles_dir`. Removing a PDF from the folder removes it from the workbook, but its cached result stays and is reused if the file comes back unchanged.
- Delete `output/cache` (or use `run --force`) to assess everything again.

## Project structure

```
screening_assistant/
├── cli/            # typer commands; dependencies are created here (LLM, repository, MCP server)
├── services/       # use cases: screening (agent or Claude Code), estimate, trim-pdfs, workbook
├── agent/          # agent loop, prompts, MCP tool access, submission review and verification
├── mcp_server/     # MCP server with the articles; screening mode for Claude Code
├── documents/      # PDF reading, reference detection, PDF trimming, quote verification
├── llm/            # LLM clients (OpenAI-compatible, Anthropic) and message types
├── sources/        # source verification: Crossref, Scopus, peer-review verdict and filter
├── repositories/   # per-article results (JSON)
├── reporting/      # Excel writer and labels per language
├── domain/         # models: assessment, result, flags, source information
└── core/           # config, secrets (.env), errors, logging
```

## License

The code is released under the MIT License; see [LICENSE](LICENSE).

The license covers this tool only. The articles you screen, and the metadata
returned by Crossref and Scopus, stay under their own copyright and terms of use.
The Scopus API in particular is subject to the terms you accepted when you
created your key on the [Elsevier Developer Portal](https://dev.elsevier.com/).
