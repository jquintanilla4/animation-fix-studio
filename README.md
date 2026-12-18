# Animation Fix Studio

Local Codex desktop plugin for reviewing and repairing animation. It runs inside a Codex conversation and opens a private comparison player in the app's browser. The plugin uses the active model for visual review and the built-in GPT Image tool for redraws. It has no OpenAI API client or API key. Tool availability and limits depend on the host account. The visual mode requests GPT-6.3 Astra for its own reviews and leaves the model selected in your chat unchanged.

## Start a repair

In a fresh local Codex chat, select Animation Fix Studio and give it the source video or an absolute local path. For example, try this request.

> Repair the broken run cycle in my animation. Check foot plants and arm timing across the turn. Apply confident fixes, ask about ambiguous poses and open the comparison.

For hands-free desktop use, ask for automatic repair or run the command below in a new project directory. The player opens through the printed private link. A running server, a signed-in Codex CLI with Video Understanding, FFmpeg and Python dependencies are required. Each section can use multiple model calls. Whole sequence allows up to eight passes per section. The single-pose reviewer defaults to two. Use Stop in the player to cancel.

```sh
plugins/animation-fix/run auto projects/shot-01 /absolute/path/animation.mp4 --sequence
```

The [desktop skill](plugins/animation-fix/skills/repair-animation/SKILL.md) also supports manual edits. The automatic workflow scans without applying the local detector's unreviewed guesses. It checks each section, leaves unresolved changes out and exports an MP4 and JSON log. A separate conversational fal workflow is optional.

## Perceived speed in a running turn

Whole-sequence Persistent mode checks for a front-facing run even when the footfalls stay evenly spaced. Once structural repairs are complete, it compares the projected width and swept area of the legs over a full cycle with cycles on both sides. A marked drop in both can trigger a separate reversible trial. The helper isolates the runner, reinforces the rise at the existing flight peaks and adds arm and leg swing. Optical flow checks the resulting change in visible travel. The adjustment eases in and out at the original timestamps. The review log reports lower-body tracking and timing separately. A percentage change in tracked movement does not directly measure how fast the run feels.

The detector needs a large, centered runner in a dark costume against a light background, visible feet and several steady steps on each side. Include the approach and exit in the selection. Short windows, occlusions or irregular footfalls can leave too little evidence. The desktop reviewer checks the synchronized video and poses before retaining a trial. In the ChatGPT package the host performs that review with the `drive` command. Neither workflow should apply the effect repeatedly to an accepted turn.

## Keeping projects independent

Both `scan` and `auto` copy the input video into `assets/` for new projects under `projects/`. The path in `project.json` is relative to the project folder. Each project uses its own copy, even when the input is an older project's export. Keep the whole folder together and preserve modification times when copying it. Studio checks source size and modification time before reading frames. Projects created outside `projects/` still use the original video in place.

For experiments, keep required clips and helper scripts in the experiment folder. Use project-relative paths in reports and resolve script inputs from the script directory. Shared tools, Python dependencies and model weights stay in the workspace. Before clearing history, check older manifests for absolute source paths and verify that retained projects open on their own.

## Automatic project cleanup

The plugin keeps the four most recently modified managed projects per workspace. A new project counts as one of the four. Edits and exports inside an older folder refresh its position. Cleanup runs inside the plugin without a timer or a separate service.

- **ChatGPT** uses a private `animation-fix/projects/` in the current file workspace. Successful `start` and `finish` commands remove older temporary working copies, including exported files and undo history. Download results you want to keep. Original uploads stay outside this directory. The helper skips projects with pending review, unfamiliar files or active commands. It cannot manage files in other chats or recover expired workspaces.
- **Desktop** runs cleanup after a successful `scan` or `auto` setup directly under `projects/`. Older managed folders go to the system Trash using macOS `trash` or Linux `gio trash`. Open players and running jobs are skipped. If Trash is unavailable, cleanup is deferred. Move projects outside `projects/` to retain them indefinitely.

Each plugin recognizes its own `.animation-fix-project` marker. Unmarked folders, unrelated files and symlinks are excluded. Deferred projects can temporarily bring the total above four until a later cleanup.

## Distribution

- **Desktop** includes the local review UI, signed-in CLI and verified video tool events. The manifest declares local execution. See [desktop distribution](https://developers.openai.com/plugins/deploy/desktop-only).
- **ChatGPT prototype** in [plugins/animation-fix-chat](plugins/animation-fix-chat) uses the chat's own model, video and image tools and file workspace. It includes a Python helper for timed clips, reversible patches, exports and a downloadable side-by-side video. The host must provide Python 3, FFmpeg and ffprobe and allow file exchange between the video, image and code tools. If OpenCV or NumPy is missing, the first media command uses pip to download compatible binary wheels into a private temporary directory. Later commands reuse them until the runtime clears that directory. The workflow runs within a conversation and has no local server, separate CLI, model selector, independent background worker or CLI event audit.
- **Hosted test** of v0.11.4 started in a fresh ChatGPT workspace without OpenCV. The plugin installed dependencies once. With pip's package index disabled, it exported a comparison and kept the four most recently used projects out of five. Public approval and the optional review card were outside this test.
- All builds write ZIPs to `releases/` at the repository root. Run `python3 package.py --chat-only` to build the ChatGPT ZIP alone. Run `python3 package.py` to build separate plugin ZIPs and a local marketplace archive. Do not submit the marketplace archive as a single plugin. Test a clean install with a separate account before following [the submission process](https://developers.openai.com/plugins/deploy/submission). No user footage, logs, weights or secrets are included.

## Review a project

After creating the example project above, ask Codex to **open the Animation Fix Studio review for projects/shot-01**. To reopen it directly from this workspace, run the following and open the printed link.

```sh
plugins/animation-fix/run serve projects/shot-01
```

The link works while the local process is running. Each launch makes a new private URL. The review and decisions persist in the project folder.

- Select a row or colored segment to visit a repair. Step with the left and right arrows. Click either preview to play or pause.
- Select a speed and use the loop control to replay a change with surrounding motion. Zoom crops both views to the same area.
- Apply or revert an edit to save its state. A pending proposal is visible in the player and excluded from export. The **Export MP4** button saves a versioned movie and JSON edit log under the project's exports folder. It also offers download links.
- Select 24 or 48 fps above the right preview to compare the two renders. The timeline uses one-based source frames for both rates. Arrow keys step one output frame. In double-rate mode the decimal .5 marks a generated pose halfway between consecutive source frames. Those edits are visible only in the double-rate export.


### Pale fabric detail

At native rate, Persistent mode checks for two to six consecutive drawings where a light coat fades between clean exposures. It follows the visible seams in each drawing and borrows only the surrounding fabric color. It skips ambiguous shapes, cuts, missing references and spans that fail to improve throughout. This operation leaves the legs and frame timing untouched. A separate check for a dark trail beside the fabric requires evidence on consecutive frames and compares the wall against the corresponding source exposures. Review the marked coat range with both clean anchors. Verify running pace and the turn separately, including how fast the runner appears to move while facing the camera.

Before the first native-rate stride comparison, Persistent mode checks for a drop in front-facing leg travel and residual outline damage. An accepted adjustment is tracked to avoid applying it twice. Persistent mode checks isolated rebuilt outlines for a soft fold in pale fabric. It uses both adjacent drawings to restore a missing line only where it can register the fabric, protect dark foreground objects and measure a local gain in edge definition. It skips cuts and unsupported textures. Review the indicated frame with its neighbors for changes to the glove, hem or silhouette. This detail step preserves the motion clock. It does not correct perceived speed.

## Provisional motion repairs

Version 0.14 adds a refinement pass to native-rate Persistent whole-sequence review. Astra separates progress on the original problem from approval of the complete shot. When the motion checks pass and a candidate makes clear progress, the engine can spend remaining passes refining its full-resolution frames. It checks the apparent pace through a turn and can address reported shoulder rotation, residual background spill or a localized hitch. The review log identifies the provisional pass and its follow-up.

The approved cut stays unchanged until the combined repair passes numerical checks and synchronized visual review. A failed refinement leaves the baseline available for other strategies. Only an approved result is exported. The ChatGPT helper supports `refine GROUP` on pending stride, sequence and bridge groups.

## Automatic halo cleanup

At native frame rate, Persistent mode with Astra whole-sequence review compares already edited frames and new motion proposals with the matching source exposures. It looks for color spill around a clear silhouette against a simple, lighter background. It restores visible background and estimates hidden gradients behind the old pose. The player lists the frames and shows the measured change. Existing halo repairs are separate undoable edits. A standalone cleanup never initiates a timing pass.

A visual comparison and motion checks gate acceptance. Inspect thin pale edges and moving lights in the comparison. Use this before double-rate interpolation. It cannot identify glow already present in the source from a source comparison. Complex scenes and uncertain silhouettes may be skipped. In the ChatGPT helper, `halo FIRST LAST` checks existing edits, and motion commands check new candidates automatically.

## Persistent mode

Select a repair, click **Persistent mode** and choose a reviewer. The loop runs while the local server is open. It survives a tab reload. Use **Stop** to end a run. Requests already submitted may count toward your usage. Choose **Previous pass** to undo a replacement or **Revert** to return the span to the source. Resolve pending decisions before starting. Exclude reverted spans to avoid replacing user decisions.

### Astra · Whole sequence

This is the default reviewer in the player. Select the whole action, including a stable pose on each side. Use Whole clip with an empty note for automatic detection. For repeated steps, include the opening or ending of the clip where possible. Passes preserve interior selection boundaries and check the approach and exit. Longer selections split into overlapping sections of up to 128 source frames at native rate or 64 at double rate, subject to the resolution limit. For a tempo mismatch, select several normal steps before and after the burst too. Persistent mode checks pace with or without a note. It looks for localized changes in an applied timing map, a repeated flight and stance pattern against a contrasting background, or changes in coherent tracked motion. It can miss poorly separated silhouettes, very short selections and obscured subjects. Astra checks the timing in context and screens for deliberate ramps.

For timing corrections the plugin integrates a bounded change of playback rate. A quintic easing curve brings the adjustment back to zero at both ends and balances the total time within the selection. RIFE supplies new poses or the source-rate reviewer uses bidirectional optical flow. When available, a player link opens an unapproved trial for comparison. Rejected trials stay out of the export.

The reviewer traces movement and contact order in silent video windows. The local solver adjusts spacing along motion paths and can redistribute a rushed arm swing, recover missing poses or rebuild upper-body in-betweens with RIFE. For a repeated support during a turn, the solver first checks whether the exit contains enough clean running to reconstruct the opposing phase after the last stable flight. It preserves earlier drawings and registers the new body to the original neckline while protecting the head and outside background. The final pose can change. This method needs an isolated runner, a dark torso and a distinguishable warm-colored head against a simple light background. If registration is uncertain, the solver declines that candidate.

A separate time check compares the top and side bands to the original timeline in overlapping half-second windows. It rejects a strong sustained shift of more than one frame on repeated-support repairs. A steady or obscured background can make lag ambiguous. The full-rate visual review and individual drawing checks still matter. The player uses one synchronized MP4 made from the original and exported file for approved native-rate cuts. Pending edits still use image overlays. To check the comparison timestamps, activity and new holds at playback speed, use `python plugins/animation-fix/scripts/turn.py PATH_TO_PAIRED_MP4 --realtime`. The same helper ships in the chat plugin. The video connector returns timestamped samples. This check measures decoded video and does not measure the display refresh rate.

For other repeated support, the solver checks the opening and ending for a matching full cycle. It replaces the extra landing with one clean step from the best matching edge. Both paths advance at the original rate through eased transitions. This can change the opening or closing pose and shift the action in between by one step relative to the unchanged audio. The log identifies the donor frames and the shift. If neither edge matches, the reviewer tries a local crossing repair. When footfalls can be tracked, the solver rejects lost stances, mean step duration changes over 2.5% and three-step duration changes over 5.5% against the original. These estimates need a clearly separated silhouette. Review the turn and any synchronized sound effects before delivery. The reconstructed sequence is also checked for transient, detached dark fragments near a large silhouette on a light background. Cleanup is limited to small regions without a corresponding detached shape in the source or adjacent frames. It requires a consistent surrounding background and a subsequent visual check. For a local crossing it can use stable neighboring poses to build a new key and its transitions.

If earlier attempts fail and Astra identifies a target, correction and valid drawing region, the sequence reviewer can use one GPT Image redraw per section under the signed-in account. It composites the region and rebuilds the surrounding exposures. Missing image access, rejected corrections and uncertain verdicts leave the last approved cut intact. Pass limits can stop the run before generation.

The movement check uses the original source for every trial. It estimates tracked motion and appearance change in overlapping windows of up to 16 source-frame intervals, separately for the upper and lower halves of the picture. It flags substantial drops or spikes. The percentage in the review log is a visual proxy, affected by framing, viewpoint, blur and occlusions. It does not measure physical running speed. Sparse, still or low-contrast regions can lack enough evidence. The log shows the active method, observations, comparison decisions, original movement checks and follow-up findings. Select a frame to seek or a motion measurement to mark that interval. An export with no repairs is labeled separately from one containing only interpolation.

In whole-sequence mode, Astra can approve a smooth improvement with high confidence or with two independent medium-confidence reviews that both find the same trial better and smooth. Each comparison uses the last accepted cut. Later rejected attempts leave that cut in the export. The log preserves both confidence ratings and the reason for acceptance. A single medium verdict, an incomplete comparison or a failed motion check cannot qualify for agreement.

Motion repairs require at least two changed exposures, a check on motion irregularity and a check on the largest spike. Ordinary repairs must reduce irregularity. Timing repairs check the expected pace improvement, endpoint alignment and unchanged exterior frames, with at most 2% regression in the irregularity score. Reconstruction can increase the mean irregularity score by at most 2.5%. Astra rechecks the updated sequence for residual hitches. **Until smooth** ends on a high-confidence clean review, uncertainty, a cut, exhausted repair strategies or eight attempts per section. Unresolved sections are flagged. Each accepted pass groups earlier overlapping edits so Previous pass restores them together. With no previous edit use Revert.

### GPT-6.3 Astra + GPT Image

1. Sign in using ChatGPT in Codex CLI and check that Video Understanding is available. Tested with CLI 0.178.0. The source-rate workflow uses optical flow if RIFE is absent. Double rate requires the local model.
2. Pick a range or Whole clip. Set one to four passes per section and optionally describe the issue. This uses signed-in [noninteractive Codex](https://developers.openai.com/codex/noninteractive/).
3. Each pass sends a silent MP4 with up to 24 source frames and up to eight on either side plus feedback to OpenAI. Astra requests timed samples at the selected cadence, including intermediate poses in double-rate mode. The app verifies the file reference, rate and every timestamp against successful tool results. Missing coverage stops the run. Motion estimates highlight changes in speed. A low-confidence or medium-confidence clean judgment can trigger a closer video pass.
4. GPT Image receives the problem drawing and both neighbors. Timing fixes use local interpolation. Astra inspects a timed comparison and detail crops before a high-confidence acceptance can change the project. After a rejection the engine may test a smaller region, or use RIFE to interpolate halfway between two drawings of the same instant. It checks this candidate in a new video comparison. The runner continues past uncertain sections and flags those sections or pass limits for review. No fal calls are made.
5. Each completed visual run exports automatically. The runs directory contains private video windows, feedback, model results, coverage proofs and candidate media. Generated images also remain in Codex's image folder. Keep these files private. Use Previous pass or Revert in the player to undo changes.

### Local timing only

The engine measures timing changes in small regions and tries two RIFE offsets at each candidate frame. Where enough features are visible, it tracks them through neighboring frames with optical flow. It checks for loss of detail, displaced motion and new speed spikes before keeping an edit. The next pass measures the revised sequence. Each run writes its attempts and decisions to the project's runs folder. If you started in double-rate mode, a successful run rebuilds the comparison. An interrupted render can be restarted from the frame rate menu.

The loop stops when timing meets the target, further changes fail the quality checks, or eight passes have run per section. Sections follow existing repair boundaries and are limited to 96 frames or fewer at high resolutions. Resolve pending edits first and exclude reverted repairs from the range. The loop avoids suspected cuts and holds. This is a local timing check. It cannot reliably judge anatomy or artistic intent. This option does not send frames to external models.

## Request another pass

Drag on **Fix range** or set the playhead and press **I** and **O**. Loop the range with context. Choose **Give feedback**, adjust the inclusive frame numbers if needed, describe the defect and click **Fix this range**. Persistent mode uses whole-sequence review for four or more frames and the pose reviewer for shorter selections. It respects prior decisions and records the range, cut revision, note, attempts and outcome in the private runs folder.

- **In chat** you can say “Fix the footfall in my selection” or specify times. Codex runs `plugins/animation-fix/run feedback projects/shot-01 --note "The foot skips"` with optional `--frames 76 97` or `--seconds 3.15 4`. A private temporary file pairs the conversation and project with the open player. The command waits for the result and the assistant replies once.
- **In the player** a terminal review queues a short completion request containing the range, counts and local audit path in the launching Codex conversation. This uses the inherited CODEX_THREAD_ID, the local Codex app-server daemon (started if needed) and `codex queue --resume`. This can appear as a user-side follow-up and use a chat turn. The browser cannot choose another destination. The UI distinguishes queued, resume warning, uncertain or failed delivery and a standalone unlinked player. Queue acceptance does not prove a reply reached the app. A failed wake may require opening the original conversation. The video and log remain available locally. Closing the tab is safe while the server remains open.
- **Run timing pass** uses the selected range and the local RIFE model. It ignores the note. Select a whole applied repair or an unedited span of at most 96 frames. Higher resolutions can require shorter spans. The new timing appears as a pending proposal. Choose **Apply**, **Keep original** for the source, or **Previous pass** to recover a replaced repair. Resolve pending edits before rendering at double rate.

## ChatGPT review component

The ordinary ChatGPT ZIP uses conversation and file tools. It includes the same motion checks, stride and crossing helper commands. The host skill coordinates image editing and visual review. The optional card shows the final review notes when supplied by the host. The optional [review card](chatgpt-ui/review.html) uses the [ChatGPT widget bridge](https://developers.openai.com/plugins/build/chatgpt-ui) for playback, selection state and a user-initiated follow-up. A stateless MCP render tool receives a temporary file grant for the comparison. It never fetches or saves the media. Keep request bodies and signed URLs out of proxy logs. Review is performed by the host skill in the same chat. Availability depends on the host exposing generated video files, workspace tools and follow-up messages.

Run `uv run --with-requirements chatgpt-ui/requirements.txt python chatgpt-ui/check.py` and `node tests/review_card.js` to test the SDK and simulated widget bridge. Start server.py the same way behind a trusted HTTPS reverse proxy forwarding /mcp to 127.0.0.1:8000/mcp with the local Host header. Apply request limits and rate limiting. Build with `python3 package.py --review-url https://YOUR-HOST/mcp` to include the remote tool in a separate chat-ui ZIP. The packaged manifest assumes an unauthenticated, read-only, stateless renderer. Review [submission requirements](https://developers.openai.com/plugins/deploy/submission), configure your widget domain and verify playback, file access and follow-ups in a real ChatGPT test install before submission. No endpoint is deployed by this build.

## Optional interpolation

The repository and release archives omit project media and model weights. To enable local timing passes and double-rate rendering, download the [RIFE timestep model](https://huggingface.co/walterlow/RIFE_fp32_timestep). Run these commands from the workspace root.

```sh
mkdir -p .models
curl -fLsS https://huggingface.co/walterlow/RIFE_fp32_timestep/resolve/main/RIFE_fp32_timestep.onnx -o .models/rife.onnx
shasum -a 256 .models/rife.onnx
plugins/animation-fix/run smooth projects/shot-01
```

Expected SHA-256 is `4da60c1f20d42dba4f21503140940aa48a488585ead977532bf22e95a0319327`. The engine verifies it before inference. Substitute your scanned project path for projects/shot-01. You can also select **Render** in the output frame rate menu. The renderer holds the last frame for two ticks to preserve duration and caches in-between frames locally. Inspect fast crossovers for soft contours or extra limbs.

## Pose transfer example

To try a mirrored leg sequence, replace `shot-01` with your scanned project. Adjust the frame numbers, box, matte and reflection settings for your footage. The output contains independent PNGs.

```sh
plugins/animation-fix/run transfer projects/shot-01 projects/pose-experiment 83 84 85 86 87 89 91 -74 -75 -76 -78 --box 485 354 280 366 --matte 86 --reflection 52
```

Inspect the edges, floor and shadow before accepting a new transfer.

## Work on the plugin

The source lives under [plugins/animation-fix](plugins/animation-fix). The local marketplace is defined in [.agents/plugins/marketplace.json](.agents/plugins/marketplace.json). On a new Mac, install FFmpeg with ffprobe, uv, and Codex. The launcher uses a compatible workspace .venv or resolves the dependencies with uv. The following commands register the local plugin and check its status.

```sh
codex plugin marketplace add "$PWD"
codex plugin add animation-fix@animation-studio
codex plugin list --marketplace animation-studio --json
```

Open a new chat after installing. Restart the desktop app if the plugin list is stale. Local installs use a cached copy. Refer to [OpenAI's plugin packaging guide](https://developers.openai.com/plugins/build/plugins) when distributing updates.

To run the media engine directly and inspect the review data, use a new project path.

```sh
plugins/animation-fix/run scan projects/shot-01 /absolute/path/animation.mp4
plugins/animation-fix/run context projects/shot-01 81 96 --original
plugins/animation-fix/run propose --help
plugins/animation-fix/run serve projects/shot-01
```

To run regression tests without model calls, use the local environment.

```sh
uv venv --python 3.12 .venv
uv pip install -r plugins/animation-fix/requirements.txt
.venv/bin/python -B -m unittest discover -s tests -v
node --check plugins/animation-fix/ui/studio.js
node tests/review_card.js
```

## Scope

The current engine targets local macOS or Linux, constant-rate SDR video with even dimensions, and a Chromium browser supporting H.264. The exported video is re-encoded as H.264. The first audio stream is copied for AAC or encoded to AAC otherwise. Additional tracks and subtitles are omitted. The player uses a proxy and full-resolution repair images. Use the exported file for final color checks.

A single edit covers each affected frame. Group interacting fixes into one proposal. Scene changes, complex occlusion, intentionally exaggerated poses, and large perspective changes need visual judgment. The pose transfer helper assumes an isolated high-contrast subject and simple background. No detector can guarantee an artifact-free result. Keep project folders local because they can contain source videos, frames and previews.

## License

Animation Fix Studio is available under the [MIT License](LICENSE).
