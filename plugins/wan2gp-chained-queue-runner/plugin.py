"""Chained Queue Runner: runs a storyboard bundle's stages one after the other, without the browser.

A storyboard (written by SRT2VID's Export tab) holds stages of WanGP tasks: typically one reference
image per recurring character and location, then every video clip, made by a reference-to-video
model that is given those images (optionally after a first frame per clip, drawn from them). Before each stage, the "@key" placeholders of its tasks are filled
with the results of the earlier stages. The whole chain runs in a separate WanGP process, so the
browser can be closed; this tab starts it, shows its progress, lets you check or replace the reference
images, and can stop it.
"""
import json
import os
import re
import shutil
import sys
import threading
import time
import zipfile

import gradio as gr

from shared.utils.plugins import WAN2GPPlugin
from shared.utils.process_locks import acquire_GPU_ressources, any_GPU_process_running, release_GPU_ressources

from . import batch_runner, drive_upload, headless, pod_control, storyboard
from .storyboard import BundleError

PlugIn_Name = "Chained Queue Runner"
PlugIn_Id = "ChainedQueueRunner"
SHUTDOWN_DELAY = 60  # seconds left to press Stop before the pod is shut down
WORK_FOLDER = "chained_queue_runner"  # inside the WanGP folder: bundle copy, run file, status, chain state and log
RUN_FILE = "run.json"
SOURCE_BASENAME = "storyboard_source"
CHAIN_DRIVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chain_driver.py")

INTRO = """**Run a storyboard from start to finish.** Give the `_storyboard.zip` written by SRT2VID's Export tab and press
**Start**. It first makes the reference images (one per recurring character and location), then every clip, each given the
images of who and where is in it.

The run goes on by itself on the server: **you can close this page or let your tablet sleep**, and come back to this tab later.
While it runs, the Media Generator has to wait for the GPU.

Results are named after their task and remembered: if the run is interrupted, press **Start** again (with the same file or
none) and it continues with what is missing. If the storyboard asks to pause after the references, the run stops there:
check them under *Reference images*, regenerate or replace any you do not like, then press **Start** to make the clips.

When each first frame is drawn from the previous frame of its scene, the frames are made in waves (the first frame of every
scene, then the second...), and setting a frame aside also sets aside the later frames drawn from it, unless you untick that."""


class ChainedQueueRunnerPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = PlugIn_Name
        self.version = "1.0.0"
        self.description = "Runs a storyboard bundle's stages (reference images, then clips) one after the other without the browser."

    def setup_ui(self):
        self.request_global("release_model")
        self.request_global("server_config")
        self.request_component("state")
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)

    # ------------------------------------------------------------------ helpers
    @property
    def work_dir(self):
        return os.path.abspath(WORK_FOLDER)

    def _default_output_dir(self):
        config = self.server_config if isinstance(getattr(self, "server_config", None), dict) else {}
        return os.path.abspath(config.get("save_path") or "outputs")

    def _read_json(self, name):
        try:
            with open(os.path.join(self.work_dir, name), "r", encoding="utf-8") as reader:
                return json.load(reader)
        except (OSError, ValueError):
            return {}

    def _stored_source(self):
        for extension in (".zip", ".json"):
            path = os.path.join(self.work_dir, SOURCE_BASENAME + extension)
            if os.path.isfile(path):
                return path
        return None

    def _keep_source(self, path):
        """Copies the bundle into the work folder (uploads are temporary) and returns the copy."""
        os.makedirs(self.work_dir, exist_ok=True)
        target = os.path.join(self.work_dir, SOURCE_BASENAME + (".zip" if zipfile.is_zipfile(path) else ".json"))
        if os.path.abspath(path) != os.path.abspath(target):
            for extension in (".zip", ".json"):
                try:
                    os.remove(os.path.join(self.work_dir, SOURCE_BASENAME + extension))
                except OSError:
                    pass
            shutil.copyfile(path, target)
        return target

    def _resolve(self, upload, path, output_dir):
        """Returns (source path, storyboard, stem, output root) for the given file, or for the previous run's."""
        given = (path or "").strip() or (getattr(upload, "name", upload) if upload else None)
        run = self._read_json(RUN_FILE)
        if given:
            source = os.path.expanduser(str(given))
            stem = storyboard.stem_of(source)
        else:
            source = self._stored_source()
            stem = run.get("stem")
            if not source or not stem:
                raise BundleError("Give a storyboard file: upload it, or type its path on the server.")
        data, _fingerprint = storyboard.load(source)
        output_dir = (output_dir or "").strip()
        if output_dir:
            root = os.path.join(os.path.abspath(os.path.expanduser(output_dir)), stem)
        elif not given and run.get("output_root"):
            root = run["output_root"]
        else:
            root = os.path.join(self._default_output_dir(), stem)
        return source, data, stem, root

    def _current(self):
        """(storyboard, run) of the latest run, or (None, run)."""
        run = self._read_json(RUN_FILE)
        source = self._stored_source()
        if not run or not source:
            return None, run
        try:
            return storyboard.load(source)[0], run
        except BundleError:
            return None, run

    def _report(self):
        """Returns (text, gallery items, active)."""
        data, run = self._current()
        status = batch_runner.read_status(self.work_dir)
        if not data or not status:
            text = ["No storyboard has been run yet."]
            if self._stored_source():
                text[0] += " A storyboard from an earlier session is still here: press Start to use it."
            return "\n".join([*text, *drive_upload.manual_upload_lines(self.work_dir)]), [], False
        root = run["output_root"]
        chain = self._read_json("chain.json")
        active = headless.is_active(self.work_dir)
        phase = status.get("phase")
        stage_counts = storyboard.counts(data, root)
        progress = ", ".join(f"{name} {done}/{total}" for name, done, total in stage_counts)
        pause_at = run.get("pause_at")
        if phase == "running" and active:
            elapsed = headless.duration(time.time() - (status.get("started") or time.time()))
            stage = chain.get("stage")
            wave = f" (wave {chain['wave']})" if stage and (chain.get("wave") or 1) > 1 else ""
            head = f"RUNNING for {elapsed}" + (f", stage {stage}{wave}" if stage else "") + f" - {progress}."
        elif phase == "uploading" and active:
            head = f"FINISHED: {progress}. Uploading the results to Google Drive (progress in the log lines below)..."
        elif phase == "countdown" and active:
            head = f"FINISHED: {progress}. " + headless.shutdown_countdown_text(status)
        elif phase == "stopped":
            head = f"STOPPED: {progress}."
        elif phase == "done" and pause_at and not chain.get("stopped"):
            head = (f"PAUSED after the {pause_at}: {progress}. Check them under Reference images below, regenerate or replace any "
                    "you do not like, then press Start to continue.")
        elif phase == "done":
            head = f"FINISHED: {progress}."
            if status.get("returncode"):
                head += f" WanGP reported a problem (exit code {status['returncode']}): see the log below."
        else:
            head = f"INTERRUPTED (the run's process is gone): {progress}."
        text = [head, f"Storyboard: {data.get('title') or run.get('stem')}. Results are in {root}"]
        blocked = {key: missing for stage in (chain.get("blocked") or {}).values() for key, missing in stage.items()}
        if blocked:
            text.append("Skipped because an earlier result is missing: " +
                        ", ".join(f"{key} (needs {', '.join('@' + m for m in missing)})" for key, missing in sorted(blocked.items())))
        if status.get("live_uploads_ok") or status.get("live_uploads_failed"):
            line = f"Uploads to Google Drive during this run: {status.get('live_uploads_ok', 0)} done"
            if status.get("live_uploads_failed"):
                line += f", {status['live_uploads_failed']} failed (retried by the following ones and by the final upload)"
            text.append(line + ".")
        for key in ("upload_message", "shutdown_message"):
            if status.get(key):
                text.append(status[key])
        if not active and any(done < total for _name, done, total in stage_counts) and not (phase == "done" and pause_at):
            text.append("Press Start again to continue with what is missing.")
        text += drive_upload.manual_upload_lines(self.work_dir)
        text += ["", "Latest log lines:"] + [f"  {row}" for row in headless.log_tail(self.work_dir)]
        return "\n".join(text), self._gallery(data, root), active

    def _gallery(self, data, root):
        """(image path, caption) of every image result, i.e. the reference images."""
        items = []
        for stage in data["stages"]:
            folder = storyboard.stage_dir(root, stage["name"])
            for task in stage["tasks"]:
                path = storyboard.find_result(task["key"], folder)
                if path and os.path.splitext(path)[1].lower() in storyboard.IMAGE_EXTENSIONS:
                    items.append((path, f"{task['key']} - {task.get('label', '')}".rstrip(" -")))
        return items

    def _hold_gpu_while_running(self, state, process):
        """Keeps WanGP's own generations waiting until the run has ended."""
        def wait():
            try:
                process.wait()
                while headless.is_active(self.work_dir):  # the pod shutdown countdown
                    time.sleep(2)
            finally:
                release_GPU_ressources(state, PlugIn_Id)

        threading.Thread(target=wait, daemon=True, name="chained-queue-runner-gpu").start()

    def _task_folder(self, key):
        """The stage folder of a task of the latest run."""
        data, run = self._current()
        if not data:
            raise BundleError("No storyboard has been run yet.")
        for stage in data["stages"]:
            if any(task["key"] == key for task in stage["tasks"]):
                return storyboard.stage_dir(run["output_root"], stage["name"])
        raise BundleError(f'"{key}" is not a task of the storyboard.')

    def on_tab_select(self, state: dict):
        text, items, _active = self._report()
        return text, items

    # ----------------------------------------------------------------------- UI
    def create_ui(self):
        def check(upload, path, output_dir, ignore_pause):
            try:
                _source, data, _stem, root = self._resolve(upload, path, output_dir)
            except BundleError as error:
                raise gr.Error(str(error))
            return storyboard.describe(data, root, bool(ignore_pause))

        def start(state, upload, path, output_dir, ignore_pause, when_done, upload_when_done, destination, upload_each):
            if headless.is_active(self.work_dir):
                raise gr.Error("A storyboard is already running. Stop it first, or wait for it to finish.")
            if headless.other_active_run(self.work_dir):
                raise gr.Error("Another headless run (Queue Runner or Image Folder Batch) is still going. Stop it first, or wait for it to finish.")
            try:
                source, data, stem, root = self._resolve(upload, path, output_dir)
            except BundleError as error:
                raise gr.Error(str(error))
            description = storyboard.describe(data, root, bool(ignore_pause))
            names, pause_at = storyboard.stages_to_run(data, root, bool(ignore_pause))
            if not names:
                return description, gr.update()
            # A run that pauses keeps the pod and uploads nothing: the user still has to come back and continue.
            effective_when_done = pod_control.KEEP if pause_at else when_done
            upload_to = ""
            if upload_when_done and not pause_at:
                reason = drive_upload.unavailable_reason(destination or "")
                if reason:
                    raise gr.Error(f"The results cannot be uploaded: {reason}. Fix this, or untick the upload.")
                upload_to = f"{(destination or '').strip().rstrip('/')}/{stem}"
            if any_GPU_process_running(state, PlugIn_Id):
                raise gr.Error("WanGP is generating right now. Wait for its queue to finish (or abort it), then press Start again.")

            acquire_GPU_ressources(state, PlugIn_Id, PlugIn_Name, gr=gr)
            try:
                self.release_model()
                source = self._keep_source(source)
                os.makedirs(self.work_dir, exist_ok=True)
                try:
                    os.remove(os.path.join(self.work_dir, "chain.json"))
                except OSError:
                    pass
                with open(os.path.join(self.work_dir, RUN_FILE), "w", encoding="utf-8") as writer:
                    json.dump({"stem": stem, "output_root": root, "stages": names, "pause_at": pause_at}, writer)
                python = sys.executable
                work = [python, CHAIN_DRIVER, "--dir", self.work_dir, "--bundle", source, "--output-root", root,
                        "--stages", ",".join(names), "--python", python, "--",
                        *headless.headless_args(sys.argv[1:], headless.own_rss_gb())]
                process = headless.launch_command(self.work_dir, work, root, effective_when_done, SHUTDOWN_DELAY,
                                                  python=python, upload_to=upload_to, upload_each=bool(upload_each))
            except Exception as error:
                release_GPU_ressources(state, PlugIn_Id)
                raise gr.Error(f"The storyboard could not be started: {error}")
            self._hold_gpu_while_running(state, process)
            note = f" It pauses after the {pause_at}, so the pod is kept and nothing is uploaded yet." if pause_at else ""
            gr.Info(f"Storyboard started: {' -> '.join(names)}.{note} You can close this page.")
            return description + f"\n\nStarted.{note} This report refreshes by itself.", gr.update()

        def upload_now(output_dir, destination):
            _data, run = self._current()
            source = run.get("output_root") or self._default_output_dir()
            target = (destination or "").strip()
            if run.get("stem"):
                target = f"{target.rstrip('/')}/{run['stem']}"
            gr.Info(drive_upload.start_manual_upload(source, target, self.work_dir))
            return self._report()[0]

        def regenerate(keys_text, with_dependents):
            if headless.is_active(self.work_dir):
                raise gr.Error("Stop the running storyboard first.")
            keys = [key for key in re.split(r"[\s,]+", keys_text or "") if key]
            if not keys:
                raise gr.Error("Type the keys of the images to make again, e.g. char_C1 loc_L2 (shown under each image).")
            data, _run = self._current()
            if with_dependents and data:
                for key in list(keys):
                    keys += [k for k in storyboard.dependents(data, key) if k not in keys]
            moved = []
            for key in keys:
                try:
                    if storyboard.set_aside(key, self._task_folder(key)):
                        moved.append(key)
                except BundleError as error:
                    raise gr.Error(str(error))
            gr.Info(f"Set aside: {', '.join(moved) or 'nothing (no result found)'}. Press Start to make them again.")
            text, items, _active = self._report()
            return text, items

        def replace(key, image):
            if headless.is_active(self.work_dir):
                raise gr.Error("Stop the running storyboard first.")
            key = (key or "").strip()
            image = getattr(image, "name", image)
            if not key or not image:
                raise gr.Error("Give the key of the image to replace and the new image.")
            try:
                storyboard.replace_with(key, image, self._task_folder(key))
            except BundleError as error:
                raise gr.Error(str(error))
            gr.Info(f"{key} replaced. The old image is kept in the replaced folder.")
            text, items, _active = self._report()
            return text, items

        def stop():
            gr.Info(headless.stop(self.work_dir))

        def refresh():
            text, items, _active = self._report()
            return text, items

        def refresh_if_active(current_text):
            text, items, active = self._report()
            current_text = str(current_text or "")
            live = (current_text.startswith("RUNNING") or "Started." in current_text or "press Stop to keep it running" in current_text
                    or "Uploading the results" in current_text or "upload (RUNNING)" in current_text)
            if active or live or drive_upload.manual_upload_running(self.work_dir):
                return text, items
            return gr.update(), gr.update()

        with gr.Column():
            gr.Markdown(INTRO)
            with gr.Row():
                upload = gr.File(label="Storyboard (_storyboard.zip)", file_types=[".zip", ".json"], type="filepath")
                with gr.Column():
                    path = gr.Textbox(label="...or its path on the server", placeholder="/workspace/my_video_storyboard.zip",
                                      info="Leave both empty to continue with the storyboard of the previous run.")
                    output_dir = gr.Textbox(label="Output folder (empty = WanGP's usual outputs folder)", placeholder="/workspace/storyboards",
                                            info="Results go into a folder named after the storyboard, one subfolder per stage.")

            pod_reason = pod_control.unavailable_reason()
            when_done = gr.Dropdown(label="When everything is finished", choices=pod_control.CHOICES, value=pod_control.KEEP,
                                    interactive=not pod_reason,
                                    info=(f"Not available: {pod_reason}." if pod_reason else
                                          f"The pod is shut down {SHUTDOWN_DELAY}s after the last clip, unless you press Stop. A run that pauses "
                                          "for you to check the references never shuts the pod down."))
            drive_reason = drive_upload.unavailable_reason()
            with gr.Row():
                upload_when_done = gr.Checkbox(label="Upload the results to Google Drive when everything is finished, before any shutdown",
                                               value=False, interactive=not drive_reason,
                                               info=(f"Not available: {drive_reason}." if drive_reason else
                                                     "They go into a folder named after the storyboard. If the upload fails, the pod is left running."))
                destination = gr.Textbox(label="Google Drive folder (rclone remote:folder)", value=drive_upload.DEFAULT_DESTINATION)
                upload_btn = gr.Button("Upload now", size="sm", interactive=not drive_reason)
            upload_each = gr.Checkbox(label="...and also upload each result as soon as it is generated", value=True, interactive=not drive_reason)
            with gr.Accordion("Options", open=False):
                ignore_pause = gr.Checkbox(label="Do not pause after the reference images, even if the storyboard asks to", value=False)

            with gr.Row():
                check_btn = gr.Button("Check")
                start_btn = gr.Button("Start / Continue", variant="primary")
                stop_btn = gr.Button("Stop", variant="stop")
                refresh_btn = gr.Button("Refresh")
            initial_text, initial_items, _active = self._report()
            report = gr.Textbox(label="Report", lines=16, interactive=False, value=initial_text)

            with gr.Accordion("Reference images", open=True):
                gallery = gr.Gallery(label="Generated or supplied images, named by key", value=initial_items or None, columns=4,
                                     height="auto", object_fit="contain")
                with gr.Row():
                    regenerate_keys = gr.Textbox(label="Make these again (keys, e.g. char_C1 loc_L2)", scale=3)
                    regenerate_dependents = gr.Checkbox(label="Also the later images of the same stage drawn from them", value=True, scale=1)
                    regenerate_btn = gr.Button("Set aside for regeneration", scale=1)
                with gr.Row():
                    replace_key = gr.Textbox(label="Replace the image of this key", placeholder="char_C1", scale=1)
                    replace_image = gr.File(label="with this image", file_types=["image"], type="filepath", scale=2)
                    replace_btn = gr.Button("Replace", scale=1)
            timer = gr.Timer(5)

        self.on_tab_outputs = [report, gallery]

        check_btn.click(fn=check, inputs=[upload, path, output_dir, ignore_pause], outputs=[report])
        start_btn.click(fn=start, inputs=[self.state, upload, path, output_dir, ignore_pause, when_done, upload_when_done, destination, upload_each],
                        outputs=[report, gallery])
        upload_btn.click(fn=upload_now, inputs=[output_dir, destination], outputs=[report])
        regenerate_btn.click(fn=regenerate, inputs=[regenerate_keys, regenerate_dependents], outputs=[report, gallery])
        replace_btn.click(fn=replace, inputs=[replace_key, replace_image], outputs=[report, gallery])
        stop_btn.click(fn=stop, queue=False)
        refresh_btn.click(fn=refresh, outputs=[report, gallery])
        timer.tick(fn=refresh_if_active, inputs=[report], outputs=[report, gallery], show_progress="hidden")
