# screening-assistant

An LLM agent for the **full-text screening of scientific articles** in a literature review. It goes through a folder of PDFs, has a model read each article in full, decides whether the article fits your project and extracts the information you define in `config.json`. Every important statement must be backed by a verbatim quote and the program checks each quote against the article text. The result is one Excel workbook with an `accepted` and a `rejected` sheet.

The articles come from one of two places:

- **a folder of PDFs** you already have (the default), or
- **research mode**: the program searches Scopus with your query, lets a cheaper model pick the promising records from their title, keywords and abstract, downloads the open-access PDFs from OpenAlex and then assesses them in the same way. See [Research mode](#research-mode).

Independently of the model, the program can also check where an article was published: the publication type, whether the source is peer reviewed, whether the article was retracted and the journal's CiteScore rank and percentile in Scopus. It can filter articles on these.

## How it works

This is the assessment itself, the same for both sources of articles.

```
                      ┌─► Crossref / Scopus (optional source check) ─┐
PDF folder ─► CLI ─► ScreeningService                                ├─► cache (JSON per article) ─► Excel
                      └─► LLM engine reads the article ──────────────┘
                           ▲ submit_assessment, verify_quote
                           └── checks: structure, quotes, abstract, keywords
```

1. **References are removed** from each PDF (`strip_references`). Pages containing only the reference list are dropped; where references share a page with text or an appendix, only their lines are blanked out. The original file is never changed.
2. **The model receives the whole article**, by default as Markdown text made from the PDF, or as the trimmed PDF itself. See [Text or PDF](#text-or-pdf).
3. The model returns its assessment by calling the `submit_assessment` tool. It can check a quote with `verify_quote` beforehand.
4. **Every quote is verified by code** against the text layer of the original PDF, whichever format the model received. Matching tolerates line breaks, hyphenation and typographic quotes; the threshold is `agent.quote_match_threshold`. A quote that is not found is sent back to the model for correction. If it still does not match after `agent.max_quote_fix_rounds` rounds, it is written to Excel marked `!UNVERIFIED` and the row is highlighted. The abstract and the article's keywords are verified the same way.
5. **Every column needs a supporting quote**, or the exact marker "Not stated in the article" when the article does not contain the information. There is deliberately no opt-out: requiring evidence is the main guard against hallucinated content.
6. **Scanned PDFs without a text layer** can only be assessed with `input.format: "pdf"` (the model sees the page images). Their quotes cannot be verified, so such articles are flagged. In text mode they end with an error that says so.
7. Each result is stored in `output/cache/*.json`. Re-running skips articles that are already assessed, unless the file, the engine, the model, the article format, the language, the project or the columns changed.

To see exactly what the model receives, use `trim-pdfs`.

### Text or PDF

`screening.input.format` decides how the model gets the article:

| | `text` (default) | `pdf` |
|---|---|---|
| What is sent | Markdown made from the PDF's text layer, with original page numbers | the trimmed PDF; providers add an image of every page |
| Tokens | the article itself takes about half; a whole assessment took about 30% less in a test on three articles with Claude Code | full |
| Figures and charts | only captions and text inside figures | visible |
| Formulas and complex tables | may be garbled | visible |
| Scans | not possible | possible, quotes cannot be verified |
| Model | any model with tool calling and a large enough context | must accept PDF files |

The text comes from the characters stored in the PDF, not from OCR. Three safeguards protect the content: table cells keep their places (an empty cell stays empty), text that the layout analysis leaves out is added at the end of its page, and a page whose sentences it mixed up is sent as the plain text layer. The model is told that figures are missing and that it must not guess values it cannot read.

Choose `pdf` when the information you need is mainly in charts, formulas or complex tables. Changing the format assesses the articles again.

## The workbook

Sheets (research mode adds a `research` sheet in front, see [Research mode](#research-mode)):

- `accepted`: articles the model accepted that also pass the source filter.
- `rejected`: articles the model rejected, plus articles rejected by the source filter (with the reason in "Decision rationale").
- `_run_info`: a block for every run, the newest at the bottom, with its date, engine, model, counts, errors, token usage and source-check settings, plus the topic, criteria and column instructions used.

Columns, in this order:

| Column | Source | Always present |
|---|---|---|
| Title | model | yes |
| Abstract | copied verbatim by the model, verified against the PDF; empty when the article has none | yes |
| Keywords (article) | the article's own keyword list copied verbatim, verified; empty when it has none | yes |
| Keywords (agent) | 5-10 keywords the model chooses from the content (methods, domain, task, data) | yes |
| Publisher | model (taken from the article) | yes |
| Year, DOI | Crossref, when it knows the article's confirmed DOI; otherwise the model (taken from the article) | yes |
| Summary | 3-5 sentences on aim, method and main findings | yes |
| Publication type, Journal / conference, Peer reviewed, CiteScore (Scopus), Rank and percentile in subject area (Scopus) | Crossref and Scopus | when `source_check.enabled` |
| *one pair per configured column*: `<name>` and `<name> – quotes` | model description + verified quotes | as configured |
| Decision rationale, Quotes (decision), Confidence | model | yes |
| Flags | program | yes |
| File | program | yes |

The CiteScore cell links to the journal's page in Scopus. Flags point a human reviewer to what needs checking: no text layer (scan), unverified quotes, unverified abstract or keywords, a missing quote, low decision confidence, a retracted article, a source that is not peer reviewed, peer review that could not be confirmed, or (research mode) a PDF that is probably another version than the one in Scopus.

Descriptions, the summary and the rationale are written in `output_language`; quotes, the abstract and the keywords stay in the article's language.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
```

## Configuration

Copy `config.example.json` to `config.json` and fill it in. `config.json` is in `.gitignore`.

The file has two sections: `research` on top (finding articles in Scopus; optional and off by default) and `screening` below (assessing the PDFs). A `config.json` from older versions, with the screening settings at the top level, is rejected with a hint to move them into a `screening` section.

```json
{
  "research": { "enabled": false, "query": "...", "...": "..." },
  "screening": { "articles_dir": "./articles", "llm": { "...": "..." }, "project": { "...": "..." }, "columns": [] }
}
```

#### `research`

Used only when `enabled` is `true`; the whole process is described in [Research mode](#research-mode).

| Field | Meaning |
|---|---|
| `enabled` | `true` switches to research mode: `screening.articles_dir` is ignored and the PDFs are kept, one at a time, in a `temp` folder next to `config.json` |
| `query` | Scopus advanced-search query, e.g. `TITLE-ABS-KEY(...) AND PUBYEAR > 2018` (required when enabled) |
| `prescreen` | `context`, `accept` and `skip`: what the research agent accepts or skips from the title, keywords and abstract (at least one must be filled in) |
| `recheck_on_change` | `true` prescreens the stored records again after `prescreen` or `output_language` changes; `false` (default) keeps their decisions and uses the new rules only for records without one |
| `output_file` | workbook of research mode (default `output/research.xlsx`) |
| `openalex_api_key` | OpenAlex key for PDF downloads (or `OPENALEX_API_KEY`) |
| `max_pdf_mb` | largest PDF that is downloaded (default 50) |

#### `screening`

| Field | Meaning |
|---|---|
| `articles_dir` | folder with the PDF articles (relative paths are resolved from the config's location) |
| `output_file` | path of the `.xlsx` workbook; the cache is kept in a `cache` folder next to it, also in research mode |
| `output_language` | language of descriptions and workbook labels: `en` or `pl`. Other codes are passed to the model, but the workbook labels fall back to English |
| `strip_references` | remove the reference list from the PDF sent to the model |
| `input.recursive` | also look for PDFs in subfolders; the article id is then the relative path, e.g. `cohort/study.pdf` |
| `input.format` | how the model receives an article: `text` (default) or `pdf` (see [Text or PDF](#text-or-pdf)) |
| `llm.provider` | engine: `openai` (default), `anthropic` or `claude_code` (see "Engines") |
| `llm.base_url`, `llm.model` | for `openai`: an OpenAI-compatible API; with `input.format: "pdf"` its model must accept PDF files |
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
| `LLM_API_KEY` or `screening.llm.api_key` | the `openai` engine |
| `ANTHROPIC_API_KEY` or `screening.llm.api_key` (or `ant auth login`) | the `anthropic` engine |
| `SCOPUS_API_KEY` or `screening.source_check.scopus_api_key` | Scopus metrics and the Scopus search of research mode (the value in `config.json` takes precedence) |
| `OPENALEX_API_KEY` or `research.openalex_api_key` | research mode: PDF downloads from OpenAlex |

The `claude_code` engine and Crossref need no key.

## Usage

```powershell
.venv\Scripts\screening-assistant validate-config
.venv\Scripts\screening-assistant estimate
.venv\Scripts\screening-assistant trim-pdfs
.venv\Scripts\screening-assistant run
.venv\Scripts\screening-assistant rebuild-excel
```

Every command reads `config.json` from the current folder; pass another path as the first argument, e.g. `run my_config.json`.

| Command | What it does |
|---|---|
| `validate-config` | checks the config and shows the research settings, the columns and the source-check settings |
| `estimate` | estimates tokens (with `input.format: "pdf"` also an image of every page) and the cost; for a folder of PDFs, not for research mode |
| `trim-pdfs [--output-dir DIR]` | saves the articles as sent to the model (default `output/trimmed_pdfs`): trimmed PDFs, in text mode also `.md` files; for a folder of PDFs, not for research mode |
| `run [--only file.pdf] [--limit N] [--force] [-v]` | assesses the articles and adds them to the workbook |
| `run [--limit N] [--stop-after STEP] [--refresh-search] [--force] [-v]` | the same command with `research.enabled`: searches, prescreens, downloads and assesses |
| `rebuild-excel` | rewrites the rows of the current articles from the cache without calling the model |

A good first step is `run --limit 2` and a look at the workbook before running the whole folder. If the workbook is open in Excel, the program writes a timestamped copy instead.

When the model's limit or credit runs out, `run` stops, writes the workbook with what is finished and says when to come back, if the service tells it. Run the same command again to continue. The exit code is 0 after a clean run and 1 when an article failed or a limit stopped the run.

## Research mode

```
Scopus Search ─► source check and filter ─► prescreening ─► open-access PDF ─► full assessment ─► Excel
 (your query)      (Crossref, CiteScore)      (Agent)         (OpenAlex)        (your engine)
```

Each record goes through all the steps before the next one starts:

1. **Search.** The query is sent to the Scopus Search API, which returns the title, abstract, author keywords and DOI, most relevant first. Records without a DOI are dropped.
2. **Source check.** The rules of `screening.source_check` are applied right away, so no tokens are spent on articles they would reject. The result is stored and reused in the full assessment. With `source_check.enabled: false` this step is skipped.
3. **Prescreening.** Claude Sonnet reads only the title, keywords and abstract and answers `True` (get the PDF) or `False` (skip), with a reason and quotes checked against the record. It decides by `research.prescreen`; the prompts contain no topic of their own.
4. **Download.** OpenAlex is asked for the DOI. Its PDF is saved to `temp` after checking that it really is a readable PDF within `max_pdf_mb`. Many articles have no open-access PDF there; they stay in the `research` sheet with their DOI.
5. **Full assessment.** Same as for your own PDFs, with the engine from `screening.llm`. The PDF is deleted once its result is stored.

### What you need

- A **Scopus API key** ([dev.elsevier.com](https://dev.elsevier.com/)) used from your institution's network. Without that access Scopus returns no abstracts, and the program stops and says so.
- An **OpenAlex API key**, free with an account at [openalex.org](https://openalex.org/).
- The `anthropic` or `claude_code` engine. Prescreening always uses `claude-sonnet-5-5`; the `openai` engine works only with `--stop-after search`.

### First run

1. In `config.json` set `research.enabled` to `true`, write the `query` (try it in the Scopus advanced search first) and describe in `prescreen` what to look for and what to skip.
2. Fill in `screening` as usual: `project` and `columns` are used in the full assessment.
3. Run until the first article is accepted and check whether you agree with the decisions. Every article assessed on the way uses tokens; Ctrl+C stops the run and keeps what is finished:

```powershell
.venv\Scripts\screening-assistant validate-config
.venv\Scripts\screening-assistant run --limit 1
```

4. Run the same command again for the next articles. The limit starts from zero in every run, and articles from earlier runs are not assessed again.

### Options of `run`

| Option | Meaning |
|---|---|
| `--limit N` | stop after N newly accepted articles (default 100). Rejected articles are assessed and stored but do not count, so a run may assess many more than N. PDFs already waiting in `temp` are assessed too. Articles from earlier runs, records dropped on the way and failed articles do not count. The end of the output shows the number for this run and for the whole query |
| `--stop-after search` | only the search and the source check; `--limit` then counts new records that pass the filter |
| `--stop-after prescreen` | also the prescreening; useful for tuning `prescreen` before anything is downloaded |
| `--stop-after download` | also the download; the PDFs stay in `temp` |
| `--refresh-search` | search again instead of using the saved list of records, e.g. to find new publications |
| `--force` | assess the articles again; their PDFs are downloaded again |

`--only` is ignored in research mode.

### The workbook of research mode

`research.output_file` has four sheets: `research`, `accepted`, `rejected` and `_run_info`. The `research` sheet has a row for every record looked at, in Scopus order, with records of later queries added below: the bibliographic data, the keywords of your query, the status, the prescreening decision with its reason and quotes, the PDF and its license, and the source data. The other sheets are the same as in [The workbook](#the-workbook). As the PDF is deleted, the File cell links to the article's DOI.

| Status | Meaning |
|---|---|
| no DOI | the Scopus record has no DOI |
| rejected by the source filter | dropped by `source_check` |
| skipped by the research agent | prescreening said `False` |
| no open-access PDF | OpenAlex has no PDF of the article |
| download failed | the file was not a PDF, was too large or could not be opened |
| PDF downloaded | waiting for the full assessment, which failed, was stopped or was not requested |
| accepted / rejected | the decision of the full assessment |

### Limits and costs

Figures as of December 2026; check the services for the current ones.

- **Scopus**: 20,000 search requests a week, 25 records per request. The CiteScore lookups have their own weekly quota.
- **OpenAlex**: looking up a DOI is free, a PDF costs $0.01 and a free key gets $1 a day, so about 100 PDFs a day. A new account may also have a short-term limit, which the program waits out. The budget left is shown after each run.
- **Claude**: in test runs prescreening took about 6,000 input tokens per record and the full assessment 90,000-130,000 per article as text, or 70,000-195,000 as PDF, about a minute each. With `claude_code` this counts towards your subscription limits.

A short rate limit is waited out. When a daily, weekly or subscription limit is used up, the run stops as described in [Usage](#usage): nothing finished is lost, and a PDF waiting for its assessment stays in `temp`.

### Good to know

- Results of every step are stored in `cache/research` next to `screening.output_file`, so nothing is searched, decided, downloaded or assessed twice.
- Changing `prescreen` affects only records without a decision, unless `recheck_on_change` is `true`. Changing `project`, `columns`, `input.format` or the model assesses the articles again, which downloads their PDFs again.
- Changed `source_check` rules are applied to the stored records by the next `run`, without new lookups.
- OpenAlex sometimes has a preprint instead of the published version. Such an article is flagged; the source filter still uses the record from Scopus.
- "No open-access PDF" and "download failed" are final; the program does not ask again. You can get such an article yourself and assess it with research mode off. When both modes use the same `cache_dir`, the next research run finds that assessment by the DOI and does not assess the article again.
- Records are processed one at a time.

## Engines

### Claude through the API (`provider: anthropic`)

The built-in agent through the official `anthropic` SDK. The article is sent as text or as a PDF document; the system prompt and the article are cached; the model uses adaptive thinking; if the API refuses for safety reasons, it falls back to another model.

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

`run` starts a separate `claude -p` session for each article (a fresh context). In text mode the article is part of the prompt and Claude Code runs without any built-in tools. In PDF mode the trimmed PDF is written to the work folder `output/claude_code_work`, and Claude Code runs there with a single built-in tool, `Read`, which cannot reach files outside that folder. Through the program's MCP server it gets the instructions, may check quotes and submits the assessment with `submit_assessment`. The server validates the submission, verifies the quotes, sends problems back and stores the result.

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
- The PDF copy (PDF mode) is deleted after each article and the work folder at the end of `run`.
- Subscription limits apply. When one is used up, `run` stops and can be resumed later: finished results are in the cache.

### OpenAI-compatible APIs (`provider: openai`)

The built-in agent with any chat-completions endpoint (`llm.base_url`) and tool calling. In PDF mode the model must also accept PDF files.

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
- The cache is keyed by file name. Two different PDFs with the same name in two folders both get a row in the workbook, but going back to the first folder assesses its PDF again.
- Delete `output/cache` (or use `run --force`) to assess everything again.

## Project structure

```
screening_assistant/
├── cli/            # typer commands; dependencies are created here (LLM, repository, MCP server)
├── services/       # use cases: screening and research mode, engines, PDF download, estimate, trim-pdfs, workbook
├── agent/          # agent loop, prompts, MCP tool access, prescreening, submission review and verification
├── mcp_server/     # MCP servers: articles and full assessment, prescreening for Claude Code
├── documents/      # PDF reading, reference detection, PDF trimming, text extraction, quote verification
├── llm/            # LLM clients (OpenAI-compatible, Anthropic), message types, used-up limits
├── sources/        # Crossref, Scopus (metrics and search), OpenAlex, peer-review verdict and filter
├── repositories/   # stored results, Scopus records and searches (JSON)
├── reporting/      # Excel writers and labels per language
├── domain/         # models: assessment, result, flags, source information, research candidates
└── core/           # config (research and screening sections), secrets (.env), errors, logging
tests/              # pytest tests, mirroring the package layout
```

## Tests

```powershell
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

The tests need no network access and no API keys.

## License

The code is released under the MIT License; see [LICENSE](LICENSE).

The license covers this tool only. The articles you screen or download, and the metadata
returned by Crossref, Scopus and OpenAlex, stay under their own copyright and terms of use.
The Scopus API in particular is subject to the terms you accepted when you
created your key on the [Elsevier Developer Portal](https://dev.elsevier.com/).
