# siftr

A local, human-approved AI file organizer. It scans a folder (typically
`~/Downloads`), proposes a category and destination for each file, and shows
you every proposal for approval before anything moves. It never writes to
disk without you saying yes.

Everything runs locally: file content never leaves your machine except to a
locally-hosted Ollama model.

## Philosophy

Three rules shape every design decision in this codebase:

1. **Nothing moves without approval.** The only module allowed to touch the
   filesystem's write path is `executor.py`, and it only acts on proposals
   you explicitly approved.
2. **The model never controls a real path.** A destination is always
   rebuilt from a taxonomy-validated category plus the file's real name -
   never taken directly from the model's output. A boundary check also
   refuses any destination that would resolve outside the watched
   directory, regardless of where it came from.
3. **Observability over automation.** When something could either be fixed
   automatically or surfaced for a human to decide, this project chooses
   the latter. Corrections you make during review are logged for you to
   read (`siftr corrections`), never fed back into classification on their
   own. A possible duplicate gets a note, never an automatic decision about
   which copy to keep. Handwriting the vision model can't read reliably
   gets routed to a review folder instead of a confident guess.

## Quick start

```bash
pip install -e .          # or: pip install -e '.[dev]' to also get pytest
cp config/default.yaml ~/.config/siftr/config.yaml
# edit ~/.config/siftr/config.yaml: set watch_dirs and your taxonomy

siftr run                 # scan, review proposals, execute what you approve
# or: siftr web            # same thing, in a browser instead of the terminal
```

For AI-backed classification, install [Ollama](https://ollama.com), pull a
model (e.g. `ollama pull llama3.1:8b-instruct-q4_K_M`), and set
`classifier.backend: ollama` with that model name in your config. Without
Ollama, `classifier.backend: rules` still works - it just only classifies
files whose extension alone is unambiguous (archives, installers, plain
images).

## Configuration

`~/.config/siftr/config.yaml` (falls back to the packaged `config/default.yaml`
if you haven't created one). Full schema, in the order siftr reads it:

```yaml
watch_dirs:
  - ~/Downloads               # one or more directories to organize

ignore_patterns:              # glob patterns, checked before scanning
  - ".*"                      # a pattern with no "/" matches that name at any depth
  - "node_modules/**"         # a pattern with "/" is anchored to the watch dir root
  - "*.tmp"

taxonomy:                     # folder -> hint describing what belongs there
  Documents/Invoices: "receipts, invoices, bills"
  Images/Photos: "actual photos taken with a camera or phone"
  # ... category names double as destination subfolders (relative to watch_dir)

custom_rules:                 # optional: filename-glob overrides, checked before the LLM
  - pattern: "*.ics"
    category: Calendar

confidence_threshold: 0.6     # proposals below this are hidden behind --show-all

classifier:
  backend: ollama              # "rules" (no AI) or "ollama"
  model: llama3.1:8b-instruct-q4_K_M
  vision_model: llava:7b       # optional - see "Vision path" below
  timeout_seconds: 90
  max_concurrency: 4           # concurrent classify() calls (ollama backend only)
  suggest_filenames_text: true       # let the model rename files it read as text
  suggest_filenames_vision: false    # separately gate renames from the vision path
  flag_handwriting: true             # route detected handwriting to manual review
```

You rarely need to hand-edit the `taxonomy` or `custom_rules` sections
directly - see the [CLI reference](#cli-reference) below for commands that
edit them safely (validated, atomically written, automatically backed up).

## How it works: the pipeline

```
scan -> extract -> classify -> plan -> [YOU APPROVE] -> execute -> journal
```

Everything left of `[YOU APPROVE]` is read-only. Nothing on disk changes
until you explicitly approve a proposal.

### 1. Scan (`siftr/core/scanner.py`)

Walks each `watch_dir` recursively (`os.walk`, `followlinks=False` so a
symlink can never walk siftr outside the directory it was pointed at),
skipping anything matching `ignore_patterns`. Produces a `FileRecord` per
file: path, size, mtime, extension, guessed mime type. No file content is
read at this stage.

### 2. Extract (`siftr/core/extractor.py`)

Reads real content for files worth reading, wrapped in a content-identity
cache (`extraction_cache.py`) so an unchanged file is never re-read on a
later run:

- **PDF**: text via `pypdf`; if a page has no extractable text (a scanned
  document), the first page is rendered to an image instead (via
  `pymupdf`) for the vision path to read.
- **`.docx` / `.pptx` / `.xlsx`**: text via `python-docx` / `python-pptx` /
  `openpyxl` (capped at a bounded row count for spreadsheets).
- **Code files and `.csv`**: read directly as plain text.
- **`.zip` / `.tar` / `.gz` / `.tgz`**: the archive's file listing is read
  (not extracted to disk), plus EXIF sampled off a few photo entries inside
  - so a zip that's mostly camera photos gets recognized as photos, not
    blindly rule-matched to source code just because it's a zip. `.rar` and
    `.7z` are matched by extension only (no dependency to peek inside them);
    legacy `.doc`/`.ppt`/`.xls` aren't read at all (different toolchain).
- **Images**: EXIF metadata (camera make/model, timestamp) via `exifread`.

### 3. Classify (`siftr/core/classifier.py`)

Every classifier implements the same interface and returns a `Suggestion`
(category, confidence, reason, optional filename). They compose into a
cheap-first chain:

```
CustomRuleClassifier   (your filename globs - free, certain, checked first)
        |  (no match)
        v
RuleBasedClassifier    (hardcoded extension rules - .zip, .jpg, installers... - free)
        |  (no match, or deferred - see below)
        v
OllamaClassifier       (reads taxonomy + filename + content, wrapped in a cache)
```

- **`CustomRuleClassifier`**: matches `record.path.name` against your
  `custom_rules` glob patterns (same `fnmatch` syntax as `ignore_patterns`).
  A match is confidence 1.0 and costs no LLM call at all. If the matched
  category isn't actually in your taxonomy, it falls through gracefully
  (Unsorted, not an error) rather than blocking the rest of the pipeline.
- **`RuleBasedClassifier`**: a fixed, small set of extensions where the
  extension alone genuinely determines the answer (archives, installers,
  unambiguous images) - deliberately excludes anything ambiguous like
  `.pdf`/`.docx`, which could be almost anything.
- **`DeferringClassifier`**: a wrapper that forces the classifier beneath it
  to back off for records a smarter stage should handle instead - e.g. an
  ordinary `.jpg` would otherwise always win on `RuleBasedClassifier`'s
  confident extension rule before the vision model (and anything gated on
  it, like handwriting detection) ever gets a look; a `.zip` would always
  get rule-matched to `Code/Archives` before its peeked contents (maybe
  mostly photos) get considered.
- **`OllamaClassifier`**: the real reasoning stage. Reads the taxonomy and
  the file's filename/content_snippet, asks the model for a category,
  confidence, and reason. Two independent paths:
  - **Text path**: real extracted text (a PDF's actual words). Used
    whenever a `content_snippet` exists.
  - **Vision path**: sent to `vision_model` instead, for an actual image
    file or a rendered scanned-PDF page. Handwriting-detection
    (`flag_handwriting`) and vision-derived renames
    (`suggest_filenames_vision`) only apply here, since reading pixels is
    meaningfully less reliable than reading extracted text - a specific-
    sounding but wrong read is a real, observed failure mode on
    handwriting specifically, so a detected handwritten file is routed to
    a fixed `Needs Review/Handwriting` folder instead of trusting any
    guess read off it.

  A technical failure (Ollama unreachable, timed out, malformed response)
  is retried once, then reported distinctly from an honest "nothing in the
  taxonomy fit" result - `siftr run` prints failed files separately instead
  of letting them silently vanish from the output.

  The model is trusted for exactly two things: which category, and how
  confident. The destination path is always rebuilt from the (taxonomy-
  validated) category plus the real filename - never taken from the
  model's own output.
- **`HybridClassifier`**: tries a fast classifier first, only pays for the
  LLM when the fast one has nothing to say (confidence 0.0).
- **`CachingClassifier`**: wraps `OllamaClassifier`, keyed by everything
  that can change the answer (see [Storage & caching](#storage--caching)).
  An unchanged file is never re-classified.

### 4. Plan (`siftr/core/planner.py`)

Turns raw `Suggestion`s into a `Plan` of `Proposal`s:

- Classifies all records concurrently (`ThreadPoolExecutor`, since each
  call is I/O-bound waiting on Ollama).
- **Collision disambiguation**: when two files would land on the exact same
  destination, the classifier gets one chance to name them so their
  difference is clear (a draft vs. a final report) instead of a numeric
  suffix - but only if they actually look like related content (a
  similarity check, same one duplicate detection uses), and never for a
  file that's already correctly sitting at its destination (an unrelated
  new arrival colliding with it must never trigger an unwanted rename of
  the stable file).
- **Duplicate detection**: flags "possible duplicate of X" as a purely
  informational note - never changes a category or destination on its own.
  Only compares content between files where at least one is new this run;
  two files that were both already organized and unchanged since the last
  run are never re-compared (their similarity can't have changed), which
  keeps this check's cost proportional to what's new rather than to the
  size of your whole organized archive.
- Drops anything below `confidence_threshold` and anything already sitting
  exactly at its proposed destination (nothing to do).
- Refuses any destination that would resolve outside `watch_dir` - the one
  hard security boundary, checked independently of anything upstream.

### 5. Review (`siftr/interfaces/cli.py`)

The only place a human decision happens. Each proposal: `[y]es` / `[n]o` /
`[e]dit` (type a different destination) / `[a]ll remaining` / `[q]uit`.
An `[e]dit` to a different valid taxonomy folder is logged to
`CorrectionLog`; a `[n]o` is logged to `DismissalLog` so the same file isn't
re-proposed every future run (unless you pass `--include-rejected`).

### 6. Execute (`siftr/core/executor.py`)

The only module allowed to touch the filesystem write path. Re-checks the
destination doesn't already exist right before every move (the plan could
be minutes stale by the time you finish reviewing it), journals the move
*before* performing it - so a crash mid-move leaves a safely-detectable,
skippable orphan journal entry rather than an unrecoverable move with no
record - then performs it.

### 7. Undo (`siftr/core/undo.py`)

Replays journal entries in reverse to undo a batch or the last run.

## CLI reference

```
siftr run [--config PATH] [--show-all] [--include-rejected]
    Scan, build a plan, review it interactively, execute approved moves.
    --show-all          also review suggestions below the confidence threshold
    --include-rejected  also re-propose files you previously rejected with [n]o

siftr undo [--batch ID] [--list]
    Undo the last run, or a specific batch id.
    --list  list recent batches (id, when, file count, revert status) instead

siftr corrections
    Show patterns in past [e]dit corrections - purely informational, never
    fed back into classification. A repeated pair is a signal a taxonomy
    hint needs tightening.

siftr taxonomy list
siftr taxonomy add    <category> <hint>
siftr taxonomy edit   <category> <new-hint>
siftr taxonomy remove <category>
siftr taxonomy test   <file> [--config PATH]
    Manage taxonomy categories. `test` classifies one real file against the
    current taxonomy and prints the result - no move, no cache/journal
    write - for quickly checking whether a hint edit actually changes a
    file's classification, without a full `siftr run`.

siftr rules list
siftr rules add    <pattern> <category>
siftr rules edit   <pattern> <new-category>
siftr rules remove <pattern>
    Manage custom_rules - filename-glob overrides checked before the LLM.

siftr web [--config PATH] [--host HOST] [--port PORT] [--no-browser]
    Start a local web GUI on the same core pipeline - a browser-based
    review flow (one detailed proposal at a time, keyboard shortcuts,
    open-the-real-file-before-deciding) instead of the terminal loop.
    Binds to 127.0.0.1 by default; opens your browser automatically unless
    --no-browser is passed.
```

Every mutating `taxonomy`/`rules` command validates the whole resulting
config before writing anything, writes atomically (temp file + rename), and
keeps a timestamped backup of what was there before.

## Storage & caching

Everything durable lives under `~/.config/siftr/` as append-only JSONL,
fsync'd on every write:

| File | What it is |
|---|---|
| `journal.jsonl` | Every executed move - the source of truth for `siftr undo` |
| `extraction_cache.jsonl` | Cached content extraction (text snippet, EXIF) |
| `classify_cache.jsonl` | Cached classification results |
| `corrections.jsonl` | `[e]dit` corrections you made during review |
| `dismissed.jsonl` | Files you rejected with `[n]o` |

Both caches key on **content identity** (filename + extension + size +
mtime), never on absolute path - so the same file classified from two
different locations shares a cache hit, and a moved file doesn't lose its
cache entry. The classification cache additionally keys on your whole
taxonomy, the model name(s), whether a rename was actually being requested
for that specific file, and a hash of the prompt templates themselves - so
editing a taxonomy hint, switching models, or fixing a prompt's wording
takes effect immediately instead of silently serving a stale answer.

Only successful (confidence > 0) results are cached; a technical failure or
an honest "nothing fit" is never remembered, so it's retried on the next
run rather than getting stuck.

## Safety guarantees

- A destination is always rebuilt from a taxonomy-validated category plus
  the real filename - never taken directly from model output.
- Any destination that would resolve outside `watch_dir` is refused, even
  if nothing else upstream caught it.
- A destination that already exists is never silently overwritten - caught
  once at plan time, and re-checked immediately before every move in case
  the plan went stale while you were reviewing it.
- Every move is journaled *before* it happens, so a crash mid-move is
  always safely detectable and never unrecoverable.
- Config edits (`taxonomy`/`rules` commands) are validated before writing,
  written atomically, and backed up automatically.

## Known limitations

- **Vision models**: `llama3.2-vision` and other "mllama"-architecture
  models currently fail to load on Ollama - a known, unresolved upstream
  regression from its v0.30 engine rewrite
  ([ollama/ollama#16490](https://github.com/ollama/ollama/issues/16490)).
  `llava` and `moondream` are confirmed working.
- **`.rar` / `.7z`**: matched by extension only, contents never peeked (no
  dependency to read them without shelling out to an external binary).
- **Legacy `.doc` / `.ppt` / `.xls`**: not read at all (a different,
  heavier toolchain than the modern XML-based formats).
- **Taxonomy hint tuning has a ceiling**: classification quality depends
  heavily on how well a taxonomy hint is worded, and getting a hint exactly
  right can take a few rounds - a model can weigh a document's structure
  over careful wording in ways that resist further phrasing changes. For
  anything you'd rather not leave to a model's judgment at all, use a
  `custom_rules` filename pattern instead.
- **Web GUI review doesn't log corrections/dismissals yet**: `siftr web`
  shares the exact same core pipeline as the CLI, but its review flow
  doesn't yet write to `CorrectionLog`/`DismissalLog` the way the CLI's
  `[e]dit`/`[n]o` do - so `siftr corrections` and `--include-rejected`
  currently only reflect CLI-driven review sessions.

## Development

```bash
pip install -e '.[dev]'
pytest -q
```

The full suite runs in about a second and is fully deterministic - no real
Ollama server or network access required (the Ollama-backed classifier's
tests stub `ollama_client` directly).
