"""Runs the stages of a storyboard one after the other, each as a headless WanGP queue.

Started by the plugin through the shared batch_runner (which keeps the log and status, uploads the
results and can shut the pod down afterwards):

    python chain_driver.py --dir WORK_DIR --bundle STORYBOARD --output-root DIR --stages references,video
                           [--python EXE] -- [WANGP OPTIONS...]

Before each stage it fills the "@key" placeholders with the results of the earlier stages, writes the
stage's job list and runs "wgp.py --process" on it. A stage whose tasks need results of the same stage
(each first frame drawn from the previous one) runs in waves: after each WanGP run the tasks whose
results now exist are run next, until nothing is left that can run. Its output goes to stdout, which the runner logs.
Standard library only.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import storyboard  # noqa: E402

CHAIN_FILE = "chain.json"  # in the work folder: what the driver is doing, for the plugin's report


def write_chain(work_dir, **changes):
    path = os.path.join(work_dir, CHAIN_FILE)
    try:
        with open(path, "r", encoding="utf-8") as reader:
            state = json.load(reader)
    except (OSError, ValueError):
        state = {}
    state.update(changes)
    temporary = f"{path}.{os.getpid()}.tmp"
    with open(temporary, "w", encoding="utf-8") as writer:
        json.dump(state, writer, indent=2)
    os.replace(temporary, path)


def say(text):
    print(f"\n[chain] {text}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--stages", required=True, help="comma-separated stage names, in order")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--wgp", default="wgp.py")
    parser.add_argument("wangp", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    wangp_args = args.wangp[1:] if args.wangp[:1] == ["--"] else args.wangp
    work_dir, output_root = args.dir, args.output_root

    stop = {"requested": False, "child": None}

    def on_signal(_signum, _frame):
        stop["requested"] = True
        child = stop["child"]
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    data, _fingerprint = storyboard.load(args.bundle)
    supplied = storyboard.add_supplied(args.bundle, data, output_root)
    if supplied:
        say("Using the images supplied in the bundle for: " + ", ".join(supplied))
    names = [name for name in args.stages.split(",") if name]
    write_chain(work_dir, stages=names, stage=None, blocked={}, returncodes={}, started=time.time())

    worst = 0
    blocked_all = {}
    for name in names:
        if stop["requested"]:
            break
        folder = storyboard.stage_dir(output_root, name)
        tried, wave = set(), 0
        while not stop["requested"]:
            failed = tried - set(storyboard.all_results(data, output_root))
            jobs, blocked, waiting = storyboard.stage_jobs(data, name, output_root, failed)
            if not jobs:
                for key in sorted(failed):
                    say(f"No result for {key}: WanGP did not make it (see the log above).")
                for key, missing in blocked:
                    say(f'Skipping {key}: no result for {", ".join("@" + m for m in missing)}.')
                blocked_all[name] = {key: missing for key, missing in blocked}
                write_chain(work_dir, stage=name, blocked=blocked_all)
                if not wave:
                    say(f'Stage "{name}": nothing to generate.')
                break
            wave += 1
            tried.update(job["output_filename"].rsplit("_seed", 1)[0] for job in jobs)
            write_chain(work_dir, stage=name, wave=wave, blocked=blocked_all)
            os.makedirs(folder, exist_ok=True)
            jobs_file = os.path.join(work_dir, f"stage_{name}.json")
            with open(jobs_file, "w", encoding="utf-8") as writer:
                json.dump(jobs, writer, indent=1)
            later = f", {len(waiting)} more waiting for them" if waiting else ""
            say(f'Stage "{name}"' + (f", wave {wave}" if wave > 1 or waiting else "") +
                f": {len(jobs)} task(s){later}, results in {folder}")
            command = [args.python, args.wgp, "--process", jobs_file, "--output-dir", folder, *wangp_args]
            try:
                stop["child"] = subprocess.Popen(command, stdin=subprocess.DEVNULL)
            except OSError as error:
                say(f"Could not start WanGP: {error}")
                return 1
            returncode = stop["child"].wait()
            stop["child"] = None
            write_chain(work_dir, returncodes={**_read_returncodes(work_dir), name: returncode})
            say(f'Stage "{name}"' + (f", wave {wave}," if wave > 1 or waiting else "") + f" finished with exit code {returncode}.")
            worst = worst or returncode
    write_chain(work_dir, stage=None, finished=time.time(), stopped=stop["requested"])
    return worst


def _read_returncodes(work_dir):
    try:
        with open(os.path.join(work_dir, CHAIN_FILE), "r", encoding="utf-8") as reader:
            return json.load(reader).get("returncodes", {})
    except (OSError, ValueError):
        return {}


if __name__ == "__main__":
    sys.exit(main())
