# Response Schema README

This document explains the `response.json` output schema and the recommended workflow for the painting aesthetic commentary generation pipeline.

This README is written for the current working setup in:

- `response_schema.json`
- `03_run_api_tasks.py`
- `02_validate_and_append_all.py`

It reflects live API testing and the current stable runtime strategy.

---

## Files

- `schema/response_schema.json`  
  The JSON Schema used to constrain each generated `response.json`.

- `scripts/03_run_api_tasks.py`  
  The API runner that:
  - loads the schema
  - sends the image + prompt request
  - parses the returned JSON
  - validates it locally
  - writes `response.json`

- `scripts/02_validate_and_append_all.py`  
  The downstream validation and merge script used after generation.

---

## What this schema is aligned with

This schema is aligned with:

- the prompt template
- `02_validate_and_append_all.py`
- the observed output structure in real generated samples
- the Structured Outputs requirements used by the API runner

---

## Important schema update

The current schema was revised after live API testing.

The main fix was in the `observations[*].boxes` definition.

An earlier version used a tuple-style schema pattern that caused the API to reject the schema with an `invalid_json_schema` error.

The current version uses a more compatible nested-array definition:

- `boxes` is an array
- each item in `boxes` is an array
- each box array must contain exactly 4 integers

This version has already been tested successfully in the API runner.

---

## What the schema enforces

The schema enforces these structural rules:

- Top-level keys must be exactly:
  - `id`
  - `image`
  - `observations`
  - `claims`
  - `final_outputs`
  - `hard_negatives`

- `observations` must contain 12 to 14 items

- `claims` must contain 11 to 12 items

- `hard_negatives` must contain exactly 4 items

- `final_outputs` must contain exactly:
  - `thinking_chain`
  - `commentary`
  - `short_summary`

- All prompt-defined enumerations are fixed in the schema

- Each observation box must be an integer 4-value array:
  - `[x1, y1, x2, y2]`

- Each observation may contain 1 to 3 boxes

- Each claim must cite 1 to 3 observation ids

---

## What the schema does NOT fully enforce

Some rules are better handled by Python validation rather than JSON Schema alone.

These include:

- `id` must match `Path(image).stem`
- claim level ordering must be:
  - all `perception`
  - then all `cognition`
  - then all `emotion`
- all 10 claim dimensions should be covered across the full claim set
- `source_obs_ids` should refer to observation ids that actually exist in the same file
- hard negatives should be split into exactly:
  - 2 `unsupported`
  - 2 `unverifiable`
- word-count limits for:
  - `thinking_chain`
  - `commentary`
  - `short_summary`
- numbering continuity such as:
  - `obs_01`, `obs_02`, ...
  - `claim_01`, `claim_02`, ...

Those rules should stay in script-level validation.

---

## Recommended project placement

A clean layout is:

```text
Task_1_Data_annotation/
├── prompt_template.txt
├── schema/
│   └── response_schema.json
├── scripts/
│   ├── 02_validate_and_append_all.py
│   └── 03_run_api_tasks.py
└── outputs/
    ├── logs/
    └── tasks/
```

---

## Recommended usage in script 3

The API runner should do the following:

1. Load `response_schema.json`
2. Pass it to the API as the structured output schema
3. Parse the returned content as JSON
4. Validate the JSON locally before writing `response.json`
5. Apply extra business checks that are not fully expressible in schema
6. Write `response.json` only if all checks pass

This two-layer setup is safer than relying on schema-only validation.

---

## Runtime recommendation

### Recommended default settings

For normal batch generation, the currently recommended settings are:

- `--model gpt-5.4`
- `--reasoning-effort medium`
- `--concurrency 3`

This recommendation is based on live testing, not theory.

### Why `medium` is the current default

In testing:

- `high` sometimes produced repeated read timeouts under the current request size and timeout setting
- `medium` completed successfully and produced valid outputs that passed downstream validation
- `medium` gave a better balance of:
  - stability
  - throughput
  - acceptable output quality

So for batch generation, `medium` is the practical default.

### When to use `high`

`high` should not be treated as the default batch setting.

Use `high` only for:

- single-sample quality comparison
- manual spot-check experiments
- especially important samples you want to refine
- prompt and schema quality analysis

In current testing, `high` can work, but it is slower and more likely to approach timeout limits.

---

## Concurrency recommendation

### Current recommendation

The currently recommended concurrency is:

- `--concurrency 3`

### Why concurrency 3 is recommended

Live tests showed that:

- serial mode (`--concurrency 1`) is stable but slow
- limited concurrency improves total throughput significantly
- concurrency 3 provided a good balance between:
  - speed
  - stability
  - manageable logging
  - easier debugging

### Why not use higher concurrency by default

Higher concurrency has not yet been sufficiently validated for this workflow.

Possible risks include:

- API-side rate limiting
- more timeouts
- noisier retry patterns
- harder debugging when multiple tasks fail simultaneously

So the current practical recommendation is:

- use `3` for normal batch runs
- test higher values only deliberately and in small ranges

---

## Timeout note

The current runner uses a read timeout for each request.

This means:

- the request is sent successfully
- the script waits for the API response
- if the response is not fully returned within the configured time limit, that attempt is treated as failed

For this workflow, the main factors that increase timeout risk are:

- long structured outputs
- image input
- stronger reasoning settings
- larger effective request complexity

If repeated timeout failures appear, the recommended adjustment order is:

1. keep the schema unchanged
2. keep the prompt unchanged
3. lower `reasoning_effort`
4. only then consider increasing timeout

Do not treat timeout first as a schema problem unless there is actual schema rejection from the API.

---

## Skip and overwrite behavior

The runner does not blindly regenerate every task.

### Normal behavior

If `response.json` already exists:

- if it is valid, the task is skipped
- if it is invalid, the task is re-run

This makes interrupted runs resumable.

### Overwrite behavior

If you add:

```bash
--overwrite
```

then the task will be regenerated even if the existing `response.json` is already valid.

This is the correct way to do:

- A/B runtime testing
- serial vs concurrent testing
- `medium` vs `high` comparisons
- forced refresh of earlier outputs

Do **not** intentionally corrupt old JSON files just to force a rerun.  
Use `--overwrite` instead.

---

## Recommended command examples

### 1. Activate the virtual environment

```bash
source .venv/bin/activate
```

### 2. Normal batch run

```bash
python scripts/03_run_api_tasks.py \
  --start 139 \
  --end 200 \
  --model gpt-5.4 \
  --reasoning-effort medium \
  --concurrency 3
```

### 3. Force rerun for a specific range

```bash
python scripts/03_run_api_tasks.py \
  --start 149 \
  --end 154 \
  --model gpt-5.4 \
  --reasoning-effort medium \
  --concurrency 3 \
  --overwrite
```

### 4. Single-sample high-effort comparison

```bash
python scripts/03_run_api_tasks.py \
  --start 151 \
  --end 151 \
  --model gpt-5.4 \
  --reasoning-effort high \
  --concurrency 1 \
  --overwrite
```

### 5. Dry run

```bash
python scripts/03_run_api_tasks.py \
  --start 139 \
  --end 145 \
  --dry-run
```

---

## Recommended workflow

A practical workflow is:

1. activate the virtual environment
2. run a bounded task range
3. spot-check a few generated `response.json` files
4. run `02_validate_and_append_all.py`
5. merge only after generation and spot-checks both look normal
6. continue with the next range

### Spot-check recommendation

For a newly tested configuration:

- run a small range first
- inspect a few outputs manually
- confirm that:
  - JSON structure is valid
  - downstream validation passes
  - reasoning quality looks stable
  - no obvious prompt drift or schema drift appears

Only then move to larger batch ranges.

---

## Practical validation strategy

Use a two-layer validation system:

### Layer 1: API-side schema constraint
Use `response_schema.json` to strongly constrain the output structure.

### Layer 2: Local Python validation
After receiving the response:

- run `json.loads(...)`
- validate against the schema
- apply script-level business checks
- write `response.json` only if all checks pass

This remains the safest setup for avoiding malformed or unusable outputs.

---

## Current status

The following path has now been verified end-to-end:

- API key configured successfully
- virtual environment working
- `response_schema.json` accepted by the API
- `03_run_api_tasks.py` successfully generated real `response.json` files
- `02_validate_and_append_all.py` accepted generated results
- batch generation works in serial mode
- batch generation also works with `--concurrency 3`
- sampled outputs from concurrent runs remained structurally valid and qualitatively stable

So the current setup is no longer just a draft design.  
It is a working and practically tested pipeline.

---

## Current recommended default

If you just want the safest practical default right now, use:

```bash
python scripts/03_run_api_tasks.py \
  --start <START_INDEX> \
  --end <END_INDEX> \
  --model gpt-5.4 \
  --reasoning-effort medium \
  --concurrency 3
```

This is the current best-known default for balancing:

- speed
- stability
- valid output generation
- downstream compatibility
