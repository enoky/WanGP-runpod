"""Reads storyboard bundles and works out what each stage still has to generate. No Gradio or WanGP imports.

A storyboard bundle (written by SRT2VID's Export tab, format described in its docs/storyboard-format.md)
is a zip holding storyboard.json: stages of WanGP tasks run in order, where a later task can name the
result of an earlier one with a placeholder such as "@char_C1" in image_start, image_end or image_refs.
Since version 2 a placeholder may also name a task listed before it in its own stage (each first frame
is drawn from the previous one): such a stage runs in waves, each wave making the tasks whose results
it needs exist.

Every result is named after its task key ("<key>_seed<seed>.<ext>") in its stage's folder, so what is
done is simply what is on disk: an interrupted run continues where it stopped.
"""
import hashlib
import json
import os
import re
import shutil
import time
import zipfile

FORMAT = "srt2vid-storyboard"
MAX_VERSION = 2
STORYBOARD_FILE = "storyboard.json"
SUPPLIED_FOLDER = "references/"  # images in the zip that replace generated results
PLACEHOLDER_PARAMS = ("image_start", "image_end", "image_refs")
RESULT_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mkv", ".mov", ".webm", ".gif"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPLIED_SEED = "0"  # a supplied image is stored as <key>_seed0.<ext>
REPLACED_FOLDER = "replaced"  # results set aside for regeneration go here, never deleted
KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class BundleError(Exception):
    """A problem the user can fix (missing file, not a storyboard...)."""


# ------------------------------------------------------------------------------------ loading

def load(path):
    """Returns (storyboard dict, fingerprint) of a storyboard .zip, or of a bare storyboard.json."""
    path = str(path)
    if not os.path.isfile(path):
        raise BundleError(f"Storyboard file not found: {path}")
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                if STORYBOARD_FILE not in archive.namelist():
                    raise BundleError(f"This zip file is not a storyboard: it has no {STORYBOARD_FILE}.")
                raw = archive.read(STORYBOARD_FILE)
        else:
            with open(path, "rb") as reader:
                raw = reader.read()
        data = json.loads(raw.decode("utf-8-sig"))
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise BundleError(f"The storyboard could not be read: {error}")
    validate(data)
    return data, hashlib.sha256(raw).hexdigest()[:16]


def validate(data):
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise BundleError(f'This is not a storyboard bundle (its "format" should be "{FORMAT}").')
    version = data.get("version")
    if not isinstance(version, int) or version < 1:
        raise BundleError("The storyboard has no valid version number.")
    if version > MAX_VERSION:
        raise BundleError(f"The storyboard is version {version}, newer than this plugin understands ({MAX_VERSION}). Update the plugin.")
    stages = data.get("stages")
    if not isinstance(stages, list) or not stages:
        raise BundleError("The storyboard has no stages.")
    names, keys = set(), {}
    for index, stage in enumerate(stages, 1):
        name = stage.get("name") if isinstance(stage, dict) else None
        if not isinstance(name, str) or not KEY_RE.match(name) or name in names:
            raise BundleError(f"Stage {index} has a missing, unusable or repeated name.")
        names.add(name)
        tasks = stage.get("tasks")
        if not isinstance(tasks, list):
            raise BundleError(f'Stage "{name}" has no task list.')
        for task in tasks:
            key = task.get("key") if isinstance(task, dict) else None
            if not isinstance(key, str) or not KEY_RE.match(key):
                raise BundleError(f'A task of stage "{name}" has a missing or unusable key: {key!r}.')
            if key in keys:
                raise BundleError(f'The task key "{key}" is used twice.')
            if not isinstance(task.get("params"), dict) or not task["params"].get("model_type"):
                raise BundleError(f'Task "{key}" has no params or no model_type.')
            keys[key] = name
    # A placeholder may only name a task listed before it: in an earlier stage or earlier in its own stage.
    seen = set()
    for stage in stages:
        for task in stage["tasks"]:
            for ref in placeholders(task["params"]):
                if ref not in keys:
                    raise BundleError(f'Task "{task["key"]}" uses "@{ref}", which is not a task of the storyboard.')
                if ref not in seen:
                    raise BundleError(f'Task "{task["key"]}" uses "@{ref}", which is not a task listed before it.')
            seen.add(task["key"])
    pause_after = data.get("pause_after", [])
    if not isinstance(pause_after, list) or any(p not in names for p in pause_after):
        raise BundleError('"pause_after" must list stage names of the storyboard.')


def stem_of(path):
    """A file-name-safe name for a bundle, from its file name."""
    base = os.path.splitext(os.path.basename(str(path)))[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "storyboard"


# ------------------------------------------------------------------------------- placeholders

def _values(value):
    return value if isinstance(value, list) else [value]


def placeholders(params):
    """The task keys a task's params name with "@key", in order."""
    found = []
    for name in PLACEHOLDER_PARAMS:
        for item in _values(params.get(name)):
            if isinstance(item, str) and item.startswith("@") and item[1:] not in found:
                found.append(item[1:])
    return found


def resolve(params, results):
    """Returns (params with each "@key" replaced by results[key], keys that have no result). The shape of each param is kept."""
    resolved, missing = dict(params), []
    for name in PLACEHOLDER_PARAMS:
        if name not in params:
            continue
        items = []
        for item in _values(params[name]):
            if isinstance(item, str) and item.startswith("@"):
                path = results.get(item[1:])
                if not path:
                    missing.append(item[1:])
                items.append(path)
            else:
                items.append(item)
        resolved[name] = items if isinstance(params[name], list) else items[0]
    return resolved, missing


# ------------------------------------------------------------------------------------ results

def stage_dir(output_root, stage_name):
    return os.path.join(output_root, stage_name)


def result_pattern(key):
    return re.compile(re.escape(key) + r"_seed\d+(\.[A-Za-z0-9]+)$")


def find_result(key, folder):
    """The newest result of the task `key` in folder, or None."""
    pattern = result_pattern(key)
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    best, best_time = None, -1.0
    for name in names:
        match = pattern.match(name)
        if not match or match.group(1).lower() not in RESULT_EXTENSIONS:
            continue
        path = os.path.join(folder, name)
        try:
            modified = os.path.getmtime(path)
        except OSError:
            continue
        if modified > best_time:
            best, best_time = path, modified
    return os.path.abspath(best) if best else None


def all_results(storyboard, output_root):
    """{key: absolute path of its result} for every task that has one."""
    results = {}
    for stage in storyboard["stages"]:
        folder = stage_dir(output_root, stage["name"])
        for task in stage["tasks"]:
            path = find_result(task["key"], folder)
            if path:
                results[task["key"]] = path
    return results


def add_supplied(bundle_path, storyboard, output_root):
    """Copies the images supplied in the zip (references/<key>.<ext>) next to the generated results, unless the task
    already has a result. Returns the keys added."""
    if not zipfile.is_zipfile(str(bundle_path)):
        return []
    stage_of = {task["key"]: stage["name"] for stage in storyboard["stages"] for task in stage["tasks"]}
    added = []
    with zipfile.ZipFile(str(bundle_path)) as archive:
        for name in archive.namelist():
            if not name.startswith(SUPPLIED_FOLDER) or name.endswith("/"):
                continue
            key, extension = os.path.splitext(name[len(SUPPLIED_FOLDER):])
            if key not in stage_of or extension.lower() not in IMAGE_EXTENSIONS:
                continue
            folder = stage_dir(output_root, stage_of[key])
            if find_result(key, folder):
                continue
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, f"{key}_seed{SUPPLIED_SEED}{extension.lower()}"), "wb") as writer:
                writer.write(archive.read(name))
            added.append(key)
    return added


def dependents(storyboard, key):
    """The keys of the tasks of key's own stage that use its result, directly or through one another, in order."""
    for stage in storyboard["stages"]:
        if any(task["key"] == key for task in stage["tasks"]):
            found, using = [], {key}
            for task in stage["tasks"]:
                if task["key"] not in using and using.intersection(placeholders(task["params"])):
                    using.add(task["key"])
                    found.append(task["key"])
            return found
    return []


def set_aside(key, folder):
    """Moves every result of `key` into folder/replaced, so that the next run generates it again. Returns how many."""
    pattern, moved = result_pattern(key), 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    target = os.path.join(folder, REPLACED_FOLDER)
    for name in names:
        if pattern.match(name):
            os.makedirs(target, exist_ok=True)
            stem, extension = os.path.splitext(name)
            shutil.move(os.path.join(folder, name), os.path.join(target, f"{stem}_{int(time.time())}{extension}"))
            moved += 1
    return moved


def replace_with(key, image_path, folder):
    """Makes image_path the result of `key`: the old results are set aside first."""
    extension = os.path.splitext(str(image_path))[1].lower()
    if extension not in IMAGE_EXTENSIONS:
        raise BundleError("The replacement must be a .png, .jpg or .webp image.")
    set_aside(key, folder)
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, f"{key}_seed{SUPPLIED_SEED}{extension}")
    shutil.copyfile(str(image_path), target)
    return target


# --------------------------------------------------------------------------------- planning

def stages_to_run(storyboard, output_root, ignore_pause=False):
    """The names of the stages the next run goes through, and the stage it pauses after (or None).

    Every stage with work left runs, in order. A stage named in pause_after that still has work left
    ends the run, so that its results can be checked; once it is complete, the next run goes past it.
    """
    results = all_results(storyboard, output_root)
    names, pause_at = [], None
    for stage in storyboard["stages"]:
        pending = [task for task in stage["tasks"] if task["key"] not in results]
        if not pending:
            continue
        names.append(stage["name"])
        if not ignore_pause and stage["name"] in storyboard.get("pause_after", []):
            pause_at = stage["name"]
            break
    return names, pause_at


def stage_jobs(storyboard, stage_name, output_root, failed=()):
    """Returns (WanGP jobs for the tasks of the stage that have no result yet and can run now,
    [(key, missing keys)] of tasks skipped because a result they need is missing,
    [keys] of tasks waiting for a task listed before them in the same stage, to be run in a later wave).

    `failed` are tasks of the stage already tried in this run without a result: they are not run again,
    and the tasks that need them are skipped."""
    results = all_results(storyboard, output_root)
    stage = next(s for s in storyboard["stages"] if s["name"] == stage_name)
    jobs, blocked, waiting = [], [], []
    pending = set()  # tasks of this stage that will have a result later in this run: run now or waiting
    for task in stage["tasks"]:
        key = task["key"]
        if key in results or key in failed:
            continue
        params, missing = resolve(task["params"], results)
        if missing:
            if all(m in pending for m in missing):
                waiting.append(key)
                pending.add(key)
            else:
                blocked.append((key, missing))
            continue
        pending.add(key)
        params = {name: value for name, value in params.items() if name != "state"}
        params["output_filename"] = task["key"] + "_seed{seed}"
        jobs.append(params)
    return jobs, blocked, waiting


def counts(storyboard, output_root):
    """[(stage name, done, total)] in stage order."""
    results = all_results(storyboard, output_root)
    return [(s["name"], sum(t["key"] in results for t in s["tasks"]), len(s["tasks"])) for s in storyboard["stages"]]


def describe(storyboard, output_root, ignore_pause=False):
    title = storyboard.get("title") or "Untitled"
    lines = [f"Storyboard: {title}"]
    models = {}
    for stage in storyboard["stages"]:
        for task in stage["tasks"]:
            model = str(task["params"].get("model_type"))
            models.setdefault(stage["name"], {}).setdefault(model, 0)
            models[stage["name"]][model] += 1
    for name, done, total in counts(storyboard, output_root):
        used = ", ".join(f"{count} x {model}" for model, count in sorted(models.get(name, {}).items())) or "no tasks"
        lines.append(f"  {name}: {done} of {total} done ({used})")
    names, pause_at = stages_to_run(storyboard, output_root, ignore_pause)
    if not names:
        lines.append("Everything is done.")
    else:
        lines.append("Next run: " + " -> ".join(names) + (f", then it pauses so you can check the {pause_at}." if pause_at else "."))
    lines.append(f"Results go to {output_root}")
    return "\n".join(lines)
