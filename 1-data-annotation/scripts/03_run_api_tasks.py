#!/usr/bin/env python3
"""Run image+prompt subtask folders through the OpenAI Responses API.

Expected task folder layout:
    outputs/tasks/0001_xxxxx/
        prompt.txt
        <image>.png|jpg|jpeg|webp
        response.json   # written by this script when valid

Key features:
- preserves the existing folder structure
- supports start/end range filtering by folder numeric prefix
- shows a tqdm progress bar with ETA
- uses Responses API + Structured Outputs (json_schema)
- validates API results with:
  1) local JSON parsing
  2) JSON Schema validation
  3) optional business validation aligned with 02_validate_and_append_all.py
  4) optional extra prompt-derived checks
- retries transient failures with exponential backoff
- skips existing valid response.json files unless --overwrite is set
- supports limited concurrency with ThreadPoolExecutor

Environment:
    export OPENAI_API_KEY=...

Example:
    python 03_run_api_tasks.py --start 100 --end 200 --model gpt-5.4 --reasoning-effort medium --concurrency 3
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import requests
from jsonschema import Draft202012Validator
from tqdm import tqdm

API_URL = "https://api.openai.com/v1/responses"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class TaskFolder:
    index: int
    path: Path
    image_path: Path
    prompt_path: Path
    response_path: Path
    debug_path: Path


class TaskValidationError(Exception):
    """Raised when a task folder is malformed."""


class ApiResponseError(Exception):
    """Raised when the API response cannot be used."""


class BusinessValidationError(Exception):
    """Raised when parsed JSON fails local validation."""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run task folders through the OpenAI Responses API.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Project root. Defaults to parent of this script's directory.",
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=None,
        help="Tasks directory. Defaults to <project-root>/outputs/tasks.",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=None,
        help="Logs directory. Defaults to <project-root>/outputs/logs.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=None,
        help="Schema file. Defaults to <project-root>/schema/response_schema.json, then project root.",
    )
    parser.add_argument(
        "--validator-script",
        type=Path,
        default=None,
        help="Path to 02_validate_and_append_all.py. Defaults to <project-root>/scripts/02_validate_and_append_all.py, then project root.",
    )
    parser.add_argument("--start", type=int, default=None, help="Start task index (inclusive).")
    parser.add_argument("--end", type=int, default=None, help="End task index (inclusive).")
    parser.add_argument("--model", type=str, default="gpt-5.4", help="Model name.")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="medium",
        choices=["minimal", "low", "medium", "high"],
        help="Reasoning effort sent to the Responses API.",
    )
    parser.add_argument(
        "--image-detail",
        type=str,
        default="high",
        choices=["low", "high", "auto", "original"],
        help="Image detail level for input_image.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if a valid response.json already exists.")
    parser.add_argument("--retry", type=int, default=3, help="Maximum retries per task for transient failures.")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout in seconds for each API call.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional fixed sleep after each successful task completion.")
    parser.add_argument("--api-key", type=str, default=None, help="API key. Defaults to OPENAI_API_KEY env var.")
    parser.add_argument("--dry-run", action="store_true", help="Validate folders and print what would run, without calling the API.")
    parser.add_argument(
        "--strict-prompt-checks",
        action="store_true",
        help="Also enforce prompt-derived word-count checks for observation/claim/final text lengths.",
    )
    parser.add_argument(
        "--store",
        action="store_true",
        help="Store responses on the API side. Default is false.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Maximum number of API tasks to run concurrently. Default is 3.",
    )
    return parser


def infer_project_root(script_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    return script_path.resolve().parent.parent


def resolve_existing_path(candidates: Iterable[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError("Could not resolve required path from candidates: " + ", ".join(map(str, candidates)))


def setup_logging(logs_dir: Path) -> tuple[logging.Logger, Path]:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"api_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger("api_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger, log_path


def load_schema(schema_path: Path) -> tuple[dict[str, Any], Draft202012Validator]:
    with schema_path.open("r", encoding="utf-8") as f:
        schema = json.load(f)
    validator = Draft202012Validator(schema)
    return schema, validator


def load_script2_validator(
    validator_script_path: Path,
    project_root: Path,
) -> tuple[
    Callable[[dict[str, Any], dict[str, Any]], list[str]] | None,
    Callable[[dict[str, Any]], tuple[dict[str, Any], list[str]]] | None,
    dict[str, Any] | None,
]:
    if not validator_script_path.exists():
        return None, None, None

    spec = importlib.util.spec_from_file_location("validate_and_append_all", validator_script_path)
    if spec is None or spec.loader is None:
        return None, None, None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    source_json_file = project_root / "package_1.json"
    if not source_json_file.exists():
        return getattr(module, "validate_response_obj", None), getattr(module, "try_auto_fix_known_issue", None), None

    source_items = module.load_source_items(source_json_file)
    image_map = module.build_image_map(source_items)
    return getattr(module, "validate_response_obj", None), getattr(module, "try_auto_fix_known_issue", None), image_map


def extract_task_index(folder_name: str) -> int | None:
    match = re.match(r"^(\d+)_", folder_name)
    if not match:
        return None
    return int(match.group(1))


def find_single_image(task_dir: Path) -> Path:
    image_files = [
        p for p in task_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if len(image_files) == 0:
        raise TaskValidationError(f"No image file found in {task_dir}")
    if len(image_files) > 1:
        raise TaskValidationError(
            f"Expected exactly 1 image file in {task_dir}, found {len(image_files)}: {[p.name for p in image_files]}"
        )
    return image_files[0]


def discover_tasks(tasks_dir: Path, start: int | None, end: int | None) -> list[TaskFolder]:
    tasks: list[TaskFolder] = []
    for child in sorted(tasks_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        task_index = extract_task_index(child.name)
        if task_index is None:
            continue
        if start is not None and task_index < start:
            continue
        if end is not None and task_index > end:
            continue

        prompt_path = child / "prompt.txt"
        if not prompt_path.exists():
            raise TaskValidationError(f"Missing prompt.txt in {child}")
        image_path = find_single_image(child)
        response_path = child / "response.json"
        debug_path = child / "response_debug_raw.txt"
        tasks.append(TaskFolder(task_index, child, image_path, prompt_path, response_path, debug_path))
    return sorted(tasks, key=lambda t: t.index)


def encode_image_to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower().lstrip(".")
    mime = "jpeg" if suffix == "jpg" else suffix
    raw = image_path.read_bytes()
    encoded = base64.b64encode(raw).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


def read_prompt(prompt_path: Path) -> str:
    return prompt_path.read_text(encoding="utf-8").strip()


def estimate_word_count(text: str) -> int:
    return len(re.findall(r"\b\S+\b", text))


def extra_prompt_checks(obj: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    observations = obj.get("observations", [])
    for idx, obs in enumerate(observations, start=1):
        text = obs.get("text", "")
        wc = estimate_word_count(text)
        if wc < 18 or wc > 40:
            errors.append(f"Observation {idx} word count out of range (18-40): {wc}")

    claims = obj.get("claims", [])
    for idx, claim in enumerate(claims, start=1):
        text = claim.get("text", "")
        wc = estimate_word_count(text)
        if wc < 20 or wc > 40:
            errors.append(f"Claim {idx} word count out of range (20-40): {wc}")

    final_outputs = obj.get("final_outputs", {})
    thinking_wc = estimate_word_count(final_outputs.get("thinking_chain", ""))
    if thinking_wc < 400 or thinking_wc > 600:
        errors.append(f"thinking_chain word count out of range (400-600): {thinking_wc}")

    commentary_wc = estimate_word_count(final_outputs.get("commentary", ""))
    if commentary_wc < 400 or commentary_wc > 600:
        errors.append(f"commentary word count out of range (400-600): {commentary_wc}")

    summary_wc = estimate_word_count(final_outputs.get("short_summary", ""))
    if summary_wc < 25 or summary_wc > 60:
        errors.append(f"short_summary word count out of range (25-60): {summary_wc}")

    hard_negatives = obj.get("hard_negatives", [])
    for idx, hn in enumerate(hard_negatives, start=1):
        wc = estimate_word_count(hn.get("text", ""))
        if wc < 10 or wc > 26:
            errors.append(f"Hard negative {idx} word count out of range (10-26): {wc}")

    return errors


def validate_with_schema(obj: dict[str, Any], validator: Draft202012Validator) -> list[str]:
    return [
        f"Schema validation: {'/'.join(map(str, err.path)) or '<root>'}: {err.message}"
        for err in validator.iter_errors(obj)
    ]


def validate_all(
    obj: dict[str, Any],
    validator: Draft202012Validator,
    script2_validator: Callable[[dict[str, Any], dict[str, Any]], list[str]] | None,
    auto_fix_func: Callable[[dict[str, Any]], tuple[dict[str, Any], list[str]]] | None,
    image_map: dict[str, Any] | None,
    strict_prompt_checks: bool,
) -> tuple[dict[str, Any], list[str], list[str]]:
    applied_fixes: list[str] = []
    working = obj

    if auto_fix_func is not None:
        working, fix_messages = auto_fix_func(working)
        applied_fixes.extend(fix_messages)

    errors: list[str] = []
    errors.extend(validate_with_schema(working, validator))

    if image_map is not None and script2_validator is not None:
        errors.extend(script2_validator(working, image_map))

    if strict_prompt_checks:
        errors.extend(extra_prompt_checks(working))

    return working, errors, applied_fixes


def maybe_skip_existing(
    task: TaskFolder,
    overwrite: bool,
    validator: Draft202012Validator,
    script2_validator: Callable[[dict[str, Any], dict[str, Any]], list[str]] | None,
    auto_fix_func: Callable[[dict[str, Any]], tuple[dict[str, Any], list[str]]] | None,
    image_map: dict[str, Any] | None,
    strict_prompt_checks: bool,
) -> tuple[bool, str]:
    if overwrite or not task.response_path.exists():
        return False, ""

    try:
        existing = json.loads(task.response_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Existing response.json is invalid JSON: {exc}"

    _, errors, _ = validate_all(
        existing,
        validator=validator,
        script2_validator=script2_validator,
        auto_fix_func=auto_fix_func,
        image_map=image_map,
        strict_prompt_checks=strict_prompt_checks,
    )
    if errors:
        return False, "Existing response.json failed validation"
    return True, "Existing response.json is valid"


def build_request_body(
    model: str,
    prompt_text: str,
    image_data_url: str,
    image_detail: str,
    schema: dict[str, Any],
    reasoning_effort: str,
    store: bool,
) -> dict[str, Any]:
    return {
        "model": model,
        "store": store,
        "reasoning": {"effort": reasoning_effort},
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt_text},
                    {"type": "input_image", "image_url": image_data_url, "detail": image_detail},
                ],
            }
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "faithful_aesthetic_commentary_response",
                "strict": True,
                "schema": schema,
            }
        },
    }


def api_post(url: str, headers: dict[str, str], body: dict[str, Any], timeout: int) -> dict[str, Any]:
    response = requests.post(url, headers=headers, json=body, timeout=timeout)
    if response.status_code >= 400:
        body_text = response.text[:3000]
        raise ApiResponseError(f"HTTP {response.status_code}: {body_text}")
    try:
        return response.json()
    except Exception as exc:
        raise ApiResponseError(f"Response was not valid JSON: {exc}") from exc


def recursive_string_candidates(obj: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            strings.extend(recursive_string_candidates(value))
    elif isinstance(obj, list):
        for value in obj:
            strings.extend(recursive_string_candidates(value))
    return strings


def extract_balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for idx, ch in enumerate(text[start:], start=start):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return None


def extract_response_payload(raw: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    direct_candidates: list[Any] = []
    for key in ("output_parsed", "parsed"):
        if key in raw:
            direct_candidates.append(raw[key])

    output_items = raw.get("output", [])
    if isinstance(output_items, list):
        for item in output_items:
            if not isinstance(item, dict):
                continue
            content = item.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if "parsed" in part:
                        direct_candidates.append(part["parsed"])
                    if "text" in part and isinstance(part["text"], str):
                        direct_candidates.append(part["text"])

    for candidate in direct_candidates:
        if isinstance(candidate, (dict, list)):
            return json.dumps(candidate, ensure_ascii=False), candidate
        if isinstance(candidate, str):
            try:
                parsed = json.loads(candidate)
                return candidate, parsed
            except Exception:
                balanced = extract_balanced_json_object(candidate)
                if balanced is not None:
                    try:
                        parsed = json.loads(balanced)
                        return balanced, parsed
                    except Exception:
                        pass

    all_strings = sorted(recursive_string_candidates(raw), key=len, reverse=True)
    for candidate in all_strings:
        balanced = extract_balanced_json_object(candidate)
        if balanced is None:
            continue
        try:
            parsed = json.loads(balanced)
            return balanced, parsed
        except Exception:
            continue

    raise ApiResponseError("Could not extract a valid JSON object from the Responses API payload")


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def process_single_task(
    task: TaskFolder,
    api_key: str,
    model: str,
    reasoning_effort: str,
    image_detail: str,
    schema: dict[str, Any],
    validator: Draft202012Validator,
    script2_validator: Callable[[dict[str, Any], dict[str, Any]], list[str]] | None,
    auto_fix_func: Callable[[dict[str, Any]], tuple[dict[str, Any], list[str]]] | None,
    image_map: dict[str, Any] | None,
    retry: int,
    timeout: int,
    strict_prompt_checks: bool,
    store: bool,
    logger: logging.Logger,
) -> tuple[bool, str, list[str]]:
    prompt_text = read_prompt(task.prompt_path)
    image_data_url = encode_image_to_data_url(task.image_path)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = build_request_body(
        model=model,
        prompt_text=prompt_text,
        image_data_url=image_data_url,
        image_detail=image_detail,
        schema=schema,
        reasoning_effort=reasoning_effort,
        store=store,
    )

    applied_fixes: list[str] = []
    last_error = ""
    task.debug_path.unlink(missing_ok=True)

    for attempt in range(1, retry + 1):
        try:
            raw = api_post(API_URL, headers=headers, body=body, timeout=timeout)
            raw_json_text, parsed_obj = extract_response_payload(raw)
            write_text(task.debug_path, raw_json_text)

            fixed_obj, errors, fix_messages = validate_all(
                parsed_obj,
                validator=validator,
                script2_validator=script2_validator,
                auto_fix_func=auto_fix_func,
                image_map=image_map,
                strict_prompt_checks=strict_prompt_checks,
            )
            applied_fixes.extend(fix_messages)

            if errors:
                joined = " | ".join(errors)
                raise BusinessValidationError(joined)

            write_json(task.response_path, fixed_obj)
            task.debug_path.unlink(missing_ok=True)
            return True, "ok", applied_fixes

        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = f"network error: {exc}"
        except ApiResponseError as exc:
            last_error = str(exc)
        except BusinessValidationError as exc:
            last_error = f"business validation failed: {exc}"
        except Exception as exc:
            last_error = f"unexpected error: {exc}"

        if attempt < retry:
            sleep_s = min(2 ** (attempt - 1), 15)
            logger.warning(
                "Task %s attempt %s/%s failed, retrying in %.1fs: %s",
                task.path.name,
                attempt,
                retry,
                sleep_s,
                last_error,
            )
            time.sleep(sleep_s)

    return False, last_error, applied_fixes


def run_task_wrapper(
    task: TaskFolder,
    api_key: str,
    model: str,
    reasoning_effort: str,
    image_detail: str,
    schema: dict[str, Any],
    validator: Draft202012Validator,
    script2_validator: Callable[[dict[str, Any], dict[str, Any]], list[str]] | None,
    auto_fix_func: Callable[[dict[str, Any]], tuple[dict[str, Any], list[str]]] | None,
    image_map: dict[str, Any] | None,
    retry: int,
    timeout: int,
    strict_prompt_checks: bool,
    store: bool,
    logger: logging.Logger,
) -> tuple[TaskFolder, bool, str, list[str]]:
    ok, message, fixes = process_single_task(
        task=task,
        api_key=api_key,
        model=model,
        reasoning_effort=reasoning_effort,
        image_detail=image_detail,
        schema=schema,
        validator=validator,
        script2_validator=script2_validator,
        auto_fix_func=auto_fix_func,
        image_map=image_map,
        retry=retry,
        timeout=timeout,
        strict_prompt_checks=strict_prompt_checks,
        store=store,
        logger=logger,
    )
    return task, ok, message, fixes


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")

    script_path = Path(__file__).resolve()
    project_root = infer_project_root(script_path, args.project_root)

    tasks_dir = (args.tasks_dir or (project_root / "outputs" / "tasks")).resolve()
    logs_dir = (args.logs_dir or (project_root / "outputs" / "logs")).resolve()

    schema_path = args.schema
    if schema_path is None:
        schema_path = resolve_existing_path([
            project_root / "schema" / "response_schema.json",
            project_root / "response_schema.json",
        ])
    else:
        schema_path = schema_path.resolve()

    validator_script_path = args.validator_script
    if validator_script_path is None:
        validator_script_path = resolve_existing_path([
            project_root / "scripts" / "02_validate_and_append_all.py",
            project_root / "02_validate_and_append_all.py",
        ])
    else:
        validator_script_path = validator_script_path.resolve()

    logger, log_path = setup_logging(logs_dir)

    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not args.dry_run and not api_key:
        logger.error("OPENAI_API_KEY is missing. Set the environment variable or pass --api-key.")
        return 2

    if not tasks_dir.exists():
        logger.error("Tasks directory does not exist: %s", tasks_dir)
        return 2

    schema, schema_validator = load_schema(schema_path)
    script2_validator, auto_fix_func, image_map = load_script2_validator(validator_script_path, project_root)

    tasks = discover_tasks(tasks_dir, args.start, args.end)
    if not tasks:
        logger.warning("No tasks found for the requested range.")
        return 0

    logger.info("Project root: %s", project_root)
    logger.info("Tasks dir: %s", tasks_dir)
    logger.info("Schema: %s", schema_path)
    logger.info("Validator script: %s", validator_script_path)
    logger.info("Log file: %s", log_path)
    logger.info("Task count selected: %s", len(tasks))
    logger.info("Concurrency    : %s", args.concurrency)

    if args.dry_run:
        for task in tasks:
            logger.info("Would run: %s", task.path)
        return 0

    success_count = 0
    fail_count = 0
    skipped_count = 0

    attempted_indices: list[int] = []
    succeeded_indices: list[int] = []
    skipped_indices: list[int] = []

    failure_details: list[tuple[int, str, str]] = []
    start_ts = time.time()

    # First do local validation and split into skipped vs runnable.
    runnable_tasks: list[TaskFolder] = []

    with tqdm(total=len(tasks), desc="Processing tasks", unit="task") as pbar:
        for task in tasks:
            should_skip, reason = maybe_skip_existing(
                task,
                overwrite=args.overwrite,
                validator=schema_validator,
                script2_validator=script2_validator,
                auto_fix_func=auto_fix_func,
                image_map=image_map,
                strict_prompt_checks=args.strict_prompt_checks,
            )
            if should_skip:
                skipped_count += 1
                skipped_indices.append(task.index)
                pbar.update(1)
                pbar.set_postfix(
                    success=success_count,
                    failed=fail_count,
                    skipped=skipped_count,
                    running=0,
                    task=task.index,
                )
                logger.info("Skipped task %s (%s): %s", task.index, task.path.name, reason)
            else:
                runnable_tasks.append(task)

        # Nothing to run after skips.
        if not runnable_tasks:
            elapsed = time.time() - start_ts
            failed_indices = [idx for idx, _, _ in failure_details]

            logger.info("=" * 72)
            logger.info("Run summary")
            logger.info(
                "Selected range : %s -> %s",
                args.start if args.start is not None else "min",
                args.end if args.end is not None else "max",
            )
            logger.info("Selected tasks : %s", len(tasks))
            logger.info("Attempted      : %s", 0)
            logger.info("Succeeded      : %s", success_count)
            logger.info("Failed         : %s", fail_count)
            logger.info("Skipped        : %s", skipped_count)
            logger.info("Elapsed seconds: %.1f", elapsed)

            logger.info("Attempted task indices: []")
            logger.info("Succeeded task indices: []")
            logger.info("Skipped task indices  : %s", skipped_indices if skipped_indices else [])
            logger.info("Failed task indices   : %s", failed_indices if failed_indices else [])
            return 0

        max_workers = min(args.concurrency, len(runnable_tasks))
        future_to_task: dict[Any, TaskFolder] = {}
        pending_iter = iter(runnable_tasks)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Prime the executor.
            for _ in range(max_workers):
                try:
                    task = next(pending_iter)
                except StopIteration:
                    break
                attempted_indices.append(task.index)
                future = executor.submit(
                    run_task_wrapper,
                    task,
                    api_key,
                    args.model,
                    args.reasoning_effort,
                    args.image_detail,
                    schema,
                    schema_validator,
                    script2_validator,
                    auto_fix_func,
                    image_map,
                    args.retry,
                    args.timeout,
                    args.strict_prompt_checks,
                    args.store,
                    logger,
                )
                future_to_task[future] = task

            while future_to_task:
                done, _ = wait(list(future_to_task.keys()), return_when=FIRST_COMPLETED)

                for future in done:
                    task = future_to_task.pop(future)
                    try:
                        finished_task, ok, message, fixes = future.result()
                    except Exception as exc:
                        finished_task = task
                        ok = False
                        message = f"unexpected worker error: {exc}"
                        fixes = []

                    if ok:
                        success_count += 1
                        succeeded_indices.append(finished_task.index)
                        if fixes:
                            logger.info("Task %s succeeded with auto-fixes: %s", finished_task.path.name, fixes)
                        else:
                            logger.info("Task %s succeeded", finished_task.path.name)
                        if args.sleep > 0:
                            time.sleep(args.sleep)
                    else:
                        fail_count += 1
                        failure_details.append((finished_task.index, finished_task.path.name, message))
                        logger.error("Task %s failed: %s", finished_task.path.name, message)

                    pbar.update(1)
                    pbar.set_postfix(
                        success=success_count,
                        failed=fail_count,
                        skipped=skipped_count,
                        running=len(future_to_task),
                        task=finished_task.index,
                    )

                    # Submit next pending task.
                    try:
                        next_task = next(pending_iter)
                    except StopIteration:
                        next_task = None

                    if next_task is not None:
                        attempted_indices.append(next_task.index)
                        next_future = executor.submit(
                            run_task_wrapper,
                            next_task,
                            api_key,
                            args.model,
                            args.reasoning_effort,
                            args.image_detail,
                            schema,
                            schema_validator,
                            script2_validator,
                            auto_fix_func,
                            image_map,
                            args.retry,
                            args.timeout,
                            args.strict_prompt_checks,
                            args.store,
                            logger,
                        )
                        future_to_task[next_future] = next_task

    elapsed = time.time() - start_ts
    failed_indices = [idx for idx, _, _ in failure_details]

    logger.info("=" * 72)
    logger.info("Run summary")
    logger.info(
        "Selected range : %s -> %s",
        args.start if args.start is not None else "min",
        args.end if args.end is not None else "max",
    )
    logger.info("Selected tasks : %s", len(tasks))
    logger.info("Attempted      : %s", len(attempted_indices))
    logger.info("Succeeded      : %s", success_count)
    logger.info("Failed         : %s", fail_count)
    logger.info("Skipped        : %s", skipped_count)
    logger.info("Elapsed seconds: %.1f", elapsed)

    logger.info("Attempted task indices: %s", attempted_indices if attempted_indices else [])
    logger.info("Succeeded task indices: %s", succeeded_indices if succeeded_indices else [])
    logger.info("Skipped task indices  : %s", skipped_indices if skipped_indices else [])
    logger.info("Failed task indices   : %s", failed_indices if failed_indices else [])

    if failure_details:
        for idx, folder_name, message in failure_details:
            logger.info("FAILED | %s | %s | %s", idx, folder_name, message)

    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())