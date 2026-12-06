# WanGP on RunPod

`setup.sh` installs and launches [WanGP](https://github.com/deepbeepmeep/WanGP) on a RunPod GPU pod.

## Pod settings

| Setting | Value |
| --- | --- |
| Template | Any Ubuntu-based NVIDIA image, e.g. *RunPod PyTorch 2.x* (the script brings its own Python and PyTorch) |
| GPU | Any RTX 30xx or newer / A-series / L-series card |
| Exposed HTTP port | `7860` |
| Volume (`/workspace`) | 100 GB or more: the saved environment takes ~15 GB, each model 10-30 GB |
| Container disk | 40 GB: the Python environment (~15 GB) runs from it |

Optional pod environment variable: `WANGP_AUTH_PASSWORD` (the password for the web UI).

## Install

In the pod's web terminal, the Jupyter Lab terminal or over SSH:

```bash
cd /workspace
git clone https://github.com/enoky/WanGP-runpod.git
bash WanGP-runpod/setup.sh install
```

The installation takes 10-20 minutes and only has to be done once per volume.

## Start

```bash
WANGP_AUTH_PASSWORD=choose-a-password \
nohup bash /workspace/WanGP-runpod/setup.sh start > /workspace/wangp.log 2>&1 &
```

WanGP runs in the background and keeps running when the terminal is closed. Once the log
shows `Running on local URL`, open the pod's **Connect → HTTP Service [7860]** link
(`https://<pod-id>-7860.proxy.runpod.net`) and log in with the password.

The UI is password protected by default. Without `WANGP_AUTH_PASSWORD`, WanGP generates a new
password at each start and writes it to the log (`WanGP web password: ...`).

After a pod restart, run the same start command again: everything on `/workspace` is reused.

## Logs

All output goes to `/workspace/wangp.log`.

```bash
tail -n 40 /workspace/wangp.log    # the latest 40 lines
tail -f /workspace/wangp.log       # follow live
```

`tail -f` runs until Ctrl+C. On a tablet, close the terminal tab instead: WanGP is not affected.
The file can also be opened from Jupyter Lab's file browser.

## Stop and restart

```bash
pkill -f setup.sh; pkill -f wgp.py
```

Then run the start command again.

## Update

```bash
cd /workspace/WanGP-runpod && git pull             # this script
bash /workspace/WanGP-runpod/setup.sh update       # WanGP itself and its dependencies
```

If `git pull` refuses because `setup.sh` was edited locally, `git reset --hard origin/main`
discards those edits.

## Commands

```bash
bash setup.sh            # install if needed, then launch
bash setup.sh install    # install / repair only
bash setup.sh start      # launch only
bash setup.sh update     # pull the latest WanGP and refresh dependencies
bash setup.sh run ARGS   # run wgp.py with your own arguments, e.g. --process queue.zip
```

## Downloading LoRAs

`get-lora` downloads a LoRA straight onto the pod, into WanGP's `loras` folder, so it never
goes through your own connection:

```bash
CIVITAI_TOKEN=your-civitai-api-key \
bash /workspace/WanGP-runpod/setup.sh get-lora "https://civitai.com/models/2557755/retro-90s-anime-style-lora-ltx-23"
```

- **The link** can be a Civitai model page (its latest version), a page with
  `?modelVersionId=...` (that version), a Civitai download link, a bare version number, or
  any direct link to a file (Hugging Face, for example).
- **The key**: most Civitai downloads need an API key. Create one on civitai.com under
  Account settings -> API Keys. Give it on the command line as above, or set `CIVITAI_TOKEN`
  as an environment variable in the pod's settings so you never have to type it.
- **Where it goes**: `/workspace/WanGP/loras/ltx2/` by default, the folder every LTX-2 model
  reads. `--folder wan` (or any other subfolder of `loras`, or an absolute path) puts it
  elsewhere.
- **The file name** is Civitai's own, unless you give one with `--name FILE`. The command
  prints the name to use in WanGP or in a queue, along with what Civitai says the LoRA was
  trained for and its trigger words.
- **Checks**: a file that is already there is not downloaded again (`--force` replaces it). The
  download goes to a temporary file and is only kept if it really is a model file, so a
  refused link that returns a web page never ends up where WanGP would try to load it.

It lives on `/workspace`, so it survives pod restarts; WanGP sees a new LoRA after a refresh of
its LoRA list or a restart.

## Image Folder Batch plugin

This repository ships a WanGP plugin that runs one generation per image of a folder, all with
the same settings and the same audio file. `setup.sh` copies it into WanGP and enables it at
every start, so it appears in the app bar as **Image Folder Batch**.

1. In the **Media Generator**, set up one generation the way you want it: model, prompt,
   resolution, length, and how images and audio are used. Test it there if you like.
2. Open **Image Folder Batch**. Give the images, either as a folder on the pod
   (e.g. `/workspace/input_images`) or by uploading them, and the audio file.
3. Press **Check** to see what will be generated, then **Start**.

**The batch does not need the browser.** It runs in a separate WanGP process on the pod, so you
can close the page or let a tablet sleep. Open the tab again at any time to see the progress,
the latest log lines and the results, or to press **Stop**. While a batch runs, the Media
Generator has to wait for the GPU.

Each image becomes the start frame, the first reference image or both, whichever the settings
use; "Use each image as" overrides this. Results go to the usual outputs folder, named after
their image, e.g. `photo12_seed123456789.mp4`.

Under "Settings and options" you can use an exported settings file instead of the Media
Generator's settings, replace the prompt, or limit the run to the first N images. Images that
already have a result in the outputs folder are skipped, so pressing **Start** again after an
interruption only generates what is missing.

**Shutting the pod down afterwards.** "When all the generations are complete" can stop or
terminate the pod once the batch is finished, so that it stops costing GPU time. There is a
60 second countdown first; pressing **Stop** during it keeps the pod running. A batch stopped
by hand never shuts the pod down.

- **Stop** keeps the pod and its disks, but RunPod does not allow it for a pod with a network volume.
- **Terminate** deletes the pod. Files on a network volume survive; everything else, including a
  regular (non-network) `/workspace` volume, is lost.

The batch's job list, status and full log are in `/workspace/WanGP/image_folder_batch/`
(`tail -n 40 /workspace/WanGP/image_folder_batch/batch.log`).

After pulling a new version of this repository, restart WanGP to load the updated plugin.

## Queue Runner plugin

A second plugin, **Queue Runner**, processes a whole WanGP queue file and can then shut the pod
down. It takes a `queue.json` or a queue `.zip` saved with WanGP's *Save Queue*.

1. Open **Queue Runner** and upload the queue file, or type its path on the pod.
2. Choose what happens "When the queue is finished": leave the pod running, stop it or terminate
   it (the same choices and 60 second countdown as in Image Folder Batch).
3. Press **Check** to see what will be generated, then **Start**.

Like the image batch, the queue runs in a separate WanGP process on the pod, so the browser can
be closed. The tab shows how many tasks are done, an estimate of the time left and the latest
log lines.

Completed tasks are remembered. After an interruption or a pod restart, press **Start** again
with the same file, or with no file at all, and it continues with the tasks that are left;
tasks that failed are tried again. "Forget the completed tasks" under Options starts the queue
over. Only one headless run (queue or image batch) can be active at a time.

The queue copy, progress and full log are in `/workspace/WanGP/queue_runner/`
(`tail -n 40 /workspace/WanGP/queue_runner/batch.log`).

## Chained Queue Runner plugin

**Chained Queue Runner** runs a storyboard bundle (the `_storyboard.zip` that SRT2VID's Export tab writes)
from start to finish. It first makes one reference image per recurring character and location, then every
clip with a reference-to-video model (MiniMax H3 Ref2VA by default), each clip given the images of who and
where is in it. That keeps characters and places looking the same from one clip to the next.

1. Open **Chained Queue Runner** and upload the storyboard, or type its path on the pod.
2. Choose what happens "When everything is finished", and whether to upload the results to Google Drive.
3. Press **Check** to see what each stage still has to make, then **Start / Continue**.

Like the Queue Runner, it runs in a separate WanGP process on the pod, so the browser can be closed. The
models of both stages have to be downloaded by WanGP the first time they are used.

**Checking the reference images.** If the storyboard asks to pause after the references (an option on
SRT2VID's Export tab), the run stops once they are made. It keeps the pod running and uploads nothing.
They appear under *Reference images*, named by key (`char_C1`, `loc_L2`...); first frames have their own
gallery, captioned with their clip's narration. Click an image to see what it was asked to show (narration,
pictures, prompt and what uses it). To change images, either:
- click each one you want made again (click again to take it off the list), or type their keys under
  "Make these again", then press "Set aside for regeneration" once, or
- give a key (clicking an image fills it in) and upload your own image under "Replace the image of this key".

Then press **Start / Continue**: any reference set aside is made again (and the run pauses once more so you
can check it), otherwise it goes on to the clips. Replaced images are kept in a `replaced` folder, never deleted.
"Do not pause after the reference images" under Options runs straight through.

**First frames.** A storyboard can draw a first frame for each clip before the clips (a `frames` stage,
with its own pause), and each frame from the previous frame of its scene, so clothes, props and light
carry over. Such a stage runs in waves: the first frame of every scene, then the second, and so on, one
WanGP run per wave. Setting a frame aside also sets aside the later frames drawn from it (untick "Also the
later images..." to keep them).

**Where results go.** Into a folder named after the storyboard file inside the output folder, with one
subfolder per stage: `outputs/my_video_storyboard/references/char_C1_seed123.png`,
`.../video/clip0001_seed456.mp4`. Clip numbers match the `queue_id` column of the bundle's `manifest.csv`,
for editing. The Google Drive upload goes into a folder of the same name under the destination.

**Resuming.** What is done is what is on disk: after an interruption or a pod restart, press **Start /
Continue** again, with the same file or none, and it makes only what is missing. A reference that failed is
tried again; the clips that need it are skipped (and listed in the report) until it exists. Images supplied
in the zip as `references/<key>.png` are used in place of generating those references.

The bundle copy, run file, progress and log are in `/workspace/WanGP/chained_queue_runner/`
(`tail -n 40 /workspace/WanGP/chained_queue_runner/batch.log`). Only one headless run (queue, chained queue
or image batch) can be active at a time.

## Uploading results to Google Drive

All three plugins (Queue Runner, Chained Queue Runner and Image Folder Batch) can copy the output folder to Google Drive,
either when the run is finished (before any pod shutdown) or at once with **Upload now**. It uses [rclone](https://rclone.org),
which has to be connected to your Google account once:

```bash
bash /workspace/WanGP-runpod/setup.sh drive-setup
```

The command prints a Google sign-in address. Open it in any browser (a tablet is fine) and
allow access. The browser then lands on a page that cannot be displayed, with an address
starting with `http://127.0.0.1:53682/`: copy that address from the address bar and paste it
back into the terminal. Restart WanGP afterwards so that the plugin sees the connection.

rclone and its configuration are stored on the volume (`/workspace/.rclone`,
`/workspace/rclone.conf`), so this survives pod restarts. Keep `rclone.conf` private: it gives
access to your Drive.

With "...and also upload each result as soon as it is generated" ticked (the default), every
finished result is sent to Drive while the queue keeps running, so the upload at the end is
short and the pod can be shut down right after the last task. The newest result is left for
the following pass, in case WanGP is still writing it; the upload at the end of the queue
sends whatever is missing.

In the plugins, the destination is written `gdrive:WanGP-outputs` (the remote name set up
above, a colon, a folder in your Drive). Files already in Drive are skipped, so uploading the
same folder again only sends what is new. If the upload at the end of a run fails, the pod is
left running instead of being shut down.

To upload by hand from a terminal:

```bash
/workspace/.rclone/rclone copy /workspace/WanGP/outputs gdrive:WanGP-outputs --config /workspace/rclone.conf --progress
```

## Settings

Set these as environment variables (in the pod template or in front of the command).

| Variable | Default | Meaning |
| --- | --- | --- |
| `WANGP_AUTH_PASSWORD` | generated | Web UI password |
| `WANGP_AUTH` | `1` | `0` disables the password. The RunPod proxy URL is reachable by anyone who has it |
| `WANGP_PORT` | `7860` | Port of the web UI |
| `WANGP_PUBLIC_URL` | the pod's RunPod proxy URL | The address the UI is opened at; logins from any other address are rejected. `none` lifts the restriction |
| `WANGP_MAX_RAM` | pod limit minus 10% | RAM budget for WanGP in GB. Without it WanGP plans with the host's full RAM and is killed when it exceeds the pod's limit. `0` disables |
| `WANGP_ARGS` | empty | Extra `wgp.py` flags, e.g. `"--profile 3 --compile"` |
| `WANGP_REF` | default branch | WanGP branch, tag or commit to install |
| `WANGP_STACK` | `auto` | `cu130` (PyTorch 2.10, needs NVIDIA driver 580+) or `cu128` (PyTorch 2.7.1). `auto` picks from the pod's driver |
| `WANGP_EXTRA_KERNELS` | `1` | `0` skips the optional Nunchaku / GGUF / NVFP4 kernels |
| `WORKSPACE` | `/workspace` | Where everything is stored |

## Where things are

| Path | Content |
| --- | --- |
| `/workspace/WanGP` | WanGP checkout and config (`wgp_config.json`) |
| `/workspace/.wangp-env.tar` | Saved Python environment, unpacked to `/opt/wangp` on the container disk |
| `/workspace/WanGP/ckpts` | Downloaded models |
| `/workspace/WanGP/loras` | LoRAs |
| `/workspace/WanGP/outputs` | Generated videos and images |
| `/workspace/.cache/huggingface` | Hugging Face cache |

## What gets installed

Following WanGP's own Linux recommendations: Python 3.11, PyTorch 2.10 / CUDA 13, the
requirements, and the prebuilt SageAttention 2.2, WGPKernels, GGUF and Nunchaku wheels
(plus NVFP4 kernels on RTX 50xx). On pods whose NVIDIA driver is older than 580 it falls back
to WanGP's legacy stack: Python 3.10, PyTorch 2.7.1 / CUDA 12.8.

Flash and Sparge attention are not installed: on Linux they compile from source for a long
time, and SageAttention is the recommended mode.
