# Animation Fix Studio

The primary product is the [ChatGPT desktop plugin](plugins/animation-fix). Each user runs the bundled UI and repair engine on their own computer. The player listens only on 127.0.0.1. The developer distributes plugin updates and operates no service for uploads, playback, rendering or model calls.

## Start in ChatGPT desktop

Follow the [local install guide](INSTALL.md) and open a local conversation in a writable workspace.

- **Chat** — Give the clip and instructions in chat. Ask for a comparison and export without opening the controls.
- **Studio** — Say “Open Studio beside this chat.” Drop in a video, attach optional references and describe the repair. Leave the selection empty or mark several intervals. Start repair and review the result in the player.
- **Both** — Select a range in the review player and tell the same chat “fix the crossed eye in my selection.” Chat and the player use the same local project and revision. The launcher links the player to the thread that opened it. A standalone shell launch has no chat link.

The browser panel is separate from the message stream. No public web address, tunnel, hosted widget or shared API credential is required. AI reviews use the user's own ChatGPT sign-in through Codex CLI. Model and tool access and plan limits apply. Video processing and storage run locally. AI review sends silent footage, stills, notes and reference previews to OpenAI. See [ChatGPT authentication](https://learn.chatgpt.com/docs/auth).

### Start a local repair

Run the desktop plugin from your workspace and open the printed private link. **New repair** is the home page. **Recent repairs** reopens up to four saved projects in this workspace. Returning to a project does not start another pass.

```sh
plugins/animation-fix/run
```

Choose one constant-rate MP4, MOV, M4V or WebM and optionally add up to four reference images (PNG, JPEG, WebP) or clips. The combined limit is 1 GiB, with up to 32 MiB per image. Type a note or use **Dictate** and edit the transcript. Speech recognition depends on browser and microphone support and may use the browser vendor’s service. Keyboard dictation also works in the text box.

When you choose a video, Studio checks a temporary copy on this device for frame timing. This preview does not create a project or use model quota. Drag the timeline or use **←** and **→** to step through frames. **Space** plays or pauses. Frame numbers start at 1 and match the review player. Shortcuts are inactive while typing.

**Frame selection is automatic by default.** You can describe several moments in one note, using frame numbers or timestamps if you know them. To limit the repair to specific frames, choose **Mark range** (**I**), scrub to the other end and choose **Set end** (**O**). Repeat for more ranges. Both endpoints are included. Use **Esc** to cancel a range in progress. Starting a repair includes the current highlight. Click a label to jump to its start, **×** to remove it or **Clear all** to restore automatic selection. Marked ranges take priority over any range in the note. Overlaps are combined, and gaps are excluded from repairs.

Click **Start repair** once. Studio saves a new project under `projects/` in the four-project history. Below the progress controls, the **Activity log** shows what Studio is checking, what it finds and which changes it keeps. Scroll up to read earlier steps and return to the bottom to follow new updates. You can stop the run or refresh during repair to see the latest repair steps again. The comparison player opens automatically when processing finishes. Click **New repair** in the player to return home.

Studio uses the typed or dictated note, numbered source frames and any reference previews to choose the review method and pass limit for each range. The default scope is the whole clip. Each ordinary round has up to four passes total, shared across sections. The requested render counts as pass one. Any sections left unreviewed appear in the player. Ask for Persistent mode in chat or start it from the player for a longer round. This choice resets with the next request. With no note or references, Studio goes straight to a general review. The player lets you jump to each range and adjust settings for follow-up passes.

Visual reviews send silent footage, your note and reference previews to OpenAI through Codex. Each reference clip contributes up to three stills. The original files stay in the project. The note and reference names are included in the project and export log. Local timing mode ignores the note and references.

In a fresh local Codex chat, select Animation Fix Studio and give it the source video or an absolute local path. For example, try this request.

> Repair the broken run cycle in my animation. Check foot plants and arm timing across the turn. Apply confident fixes, ask about ambiguous poses and open the comparison.

For hands-free desktop use, ask for automatic repair or run the command below in a new project directory. The player opens through the printed private link. The launcher prepares FFmpeg and Python automatically. Visual review requires the signed-in Codex CLI with Video Understanding. Each section can use multiple model calls. Add `--persistent` to `auto` or `feedback` for up to eight passes per motion or gaze section. The single-pose reviewer defaults to two. Use Stop in the player to cancel.

```sh
plugins/animation-fix/run auto projects/shot-01 /absolute/path/animation.mp4 --sequence
```

The [desktop skill](plugins/animation-fix/skills/repair-animation/SKILL.md) also supports manual edits. The automatic workflow scans without applying the local detector's unreviewed guesses. It checks each section, leaves unresolved changes out and exports an MP4 and JSON log. A separate conversational fal workflow is optional.

## Automatic custom tools

Describe the visual result you want. If a local defect persists across drawings, Studio can build a tool for that shot during native-rate review. For example, when a glowing baton has a flat end, Studio can locate both ends, measure the moving contour and shape the visible rim while protecting the hand. A rejected single-frame redraw that flickers can also trigger this path if another pass is available.

The designer combines up to six operations with tracked or keyframed masks. It can round an end, push or scale a feature, borrow nearby texture, adjust brightness and protect foreground pixels. The local renderer accepts numeric instructions only. Studio never executes generated scripts. Each tool covers up to 24 frames. The activity log shows when it builds and checks a tool. The normal pass limit still applies.

Studio checks the candidate against the source motion, then reviews a synchronized comparison and numbered close-ups. It checks the whole section for missed frames and uses neighboring footage to judge transitions. After a custom edit in motion review, Studio checks the saved sequence again and flags any remaining issue. Only a high-confidence, smooth improvement can become a reversible edit. Unsupported or ambiguous repairs stay flagged. The project keeps each valid recipe in `runs/<job>/section-<section>/pass-<pass>/tool.json`. The run audit records the measured regions and review result. **Follow fix** centers the comparison on the moving edit.

## Perceived speed in a running turn

Whole-sequence Persistent mode checks for a front-facing run even when the footfalls stay evenly spaced. Once structural repairs are complete, it compares the projected width and swept area of the legs over a full cycle with cycles on both sides. A marked drop in both can trigger a separate reversible trial. The helper isolates the runner, reinforces the rise at the existing flight peaks and adds arm and leg swing. Optical flow checks the resulting change in visible travel. The adjustment eases in and out at the original timestamps. The review log reports lower-body tracking and timing separately. A percentage change in tracked movement does not directly measure how fast the run feels.

The detector needs a large, centered runner in a dark costume against a light background, visible feet and several steady steps on each side. Include the approach and exit in the selection. Short windows, occlusions or irregular footfalls can leave too little evidence. The desktop reviewer checks the synchronized video and poses before retaining a trial. In the optional portable chat helper the host performs that review with the `drive` command. Neither workflow should apply the effect repeatedly to an accepted turn.

## Keeping projects independent

Both `scan` and `auto` copy the input video into `assets/` for new projects under `projects/`. The path in `project.json` is relative to the project folder. Each project uses its own copy, even when the input is an older project's export. Keep the whole folder together and preserve modification times when copying it. Studio checks source size and modification time before reading frames. Projects created outside `projects/` still use the original video in place.

For experiments, keep required clips and helper scripts in the experiment folder. Use project-relative paths in reports and resolve script inputs from the script directory. Shared tools, Python dependencies and model weights stay in the workspace. Before clearing history, check older manifests for absolute source paths and verify that retained projects open on their own.

## Automatic project cleanup

The plugin keeps the four most recently modified managed projects per workspace. A new project counts as one of the four. Edits and exports inside an older folder refresh its position. Cleanup runs inside the plugin without a timer or a separate service.

- **Optional portable helper** uses a private `animation-fix/projects/` in the current file workspace. Successful `start` and `finish` commands remove older temporary working copies, including exported files and undo history. Download results you want to keep. Original uploads stay outside this directory. The helper skips projects with pending review, unfamiliar files or active commands. It cannot manage files in other chats or recover expired workspaces.
- **Desktop** runs cleanup after a successful `scan` or `auto` setup directly under `projects/`. Older managed folders go to the system Trash using macOS `trash` or Linux `gio trash`. Open players and running jobs are skipped. If Trash is unavailable, cleanup is deferred. Move projects outside `projects/` to retain them indefinitely.

Each plugin recognizes its own `.animation-fix-project` marker. Unmarked folders, unrelated files and symlinks are excluded. Deferred projects can temporarily bring the total above four until a later cleanup.

## Distribution

Run `python3 package.py` to produce two local artifacts in `releases/`.

- `animation-fix-studio-VERSION.zip` includes the local marketplace, plugin and [install guide](INSTALL.md). Use it for a clean local installation.
- `animation-fix-VERSION.zip` contains the single desktop plugin, with a local execution manifest, skill, scripts and UI. Follow [OpenAI's desktop-only plugin guide](https://developers.openai.com/plugins/deploy/desktop-only) for directory submission. Publishing and account eligibility are separate from local testing.

The optional [portable chat helper](plugins/animation-fix-chat) can be built independently with `python3 package.py --chat-only`. It uses a host file workspace and cannot control the local player. The [inline widget experiment](chatgpt-ui) stays out of both distributions. Neither build packages user projects, credentials, weights, a remote MCP connection or a hosted server.

## Review a project

After creating the example project above, ask Codex to **open the Animation Fix Studio review for projects/shot-01**. To reopen it directly from this workspace, run the following and open the printed link.

```sh
plugins/animation-fix/run serve projects/shot-01
```

The link works while the local process is running. Each launch makes a new private URL. The review and decisions persist in the project folder.

- With multiple ranges, click a frame label below the timeline or a shaded span on the track to jump to it. The teal selection controls looping, feedback and the default range for Persistent mode. Adjusting its handles leaves the original marks intact. Click a label again to restore its full range. Looping includes nearby frames up to the next marked interval. If you leave a selected pass’s range, Studio switches to the project’s default view so feedback cannot target the wrong pass.
- Select a row or colored segment to visit a repair. Step with the left and right arrows. Click either preview to play or pause.
- Select a speed and use the loop control to replay a change with surrounding motion. Choose a zoom level from 1.5× to 12×, then drag either image to pan both views together. This works even if no changes were applied. **Follow fix** tracks a selected edit until you pan. Double-click either magnified image or choose **Fit** to restore the full shot.
- The top-right **Export** button downloads the full video selected in the right pane, including Original, Saved cut, Requested or a specific pass. It uses the selection at click time, even during validation. Zoom and playback speed affect only the player. Trial and proposal exports are marked **unapproved** and stored separately under `exports/`. Exporting a preview leaves the saved cut and validation status unchanged.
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

### Tracked gaze

To run the automatic single-eye workflow on a new project at source rate, supply the affected range and the acting direction. The player opens a private review session. For example,

```sh
sh plugins/animation-fix/run auto projects/glance shot.mp4 --gaze --frames 20 42 \
  --focus "Correct the crossed frame-right iris. Follow the frame-left iris and keep that eye untouched."
```

The range is one-based and inclusive. Studio fits a moving facial plane outside the two irises. It separates rapid looks, occlusions and stationary guide frames from sustained fixations. During a fixation it moves the original texture by a shared correction in head coordinates, using both eye openings to estimate alignment. The original performance supplies the motion. It can use sclera color from a neighboring exposure of the same eye when that side becomes visible.

For single-eye corrections, look in `plan.fixations` and `metrics.continuity` in the run JSON. The first records the source motion model. The second measures the rendered result, including relative eye movement, highlight travel, visible iris edges and both transitions when available. Weak texture, heavy occlusion, inaccurate openings and steep perspective can make these measurements inconclusive. A numerical failure blocks approval. Inspect the numbered frames and play the result at normal speed and quarter speed.

Use `sh plugins/animation-fix/run export projects/glance --lossless` for a separate lossless RGB master of the saved cut. It preserves decoded pixels at the cost of size and player compatibility. The browser uses the regular H.264 preview. Automatic and command-line exports exclude unapproved trials.

If the character looks into the camera, describe the intended target. For example, “She should look at the person on the right until she glances away. Keep both irises round.” Studio can move an aligned pair together, using the same displacement for both irises and a separate lid contour for each. It measures oval distortion on open drawings and keeps the correction steady through each visible stretch. You can request rounding alone to preserve the eyeline. A single adjustment is limited to 15% of eye width horizontally and 10% vertically, with horizontal scaling between 90% and 112%. Both full-shot reviews must confirm the target, and the close-up review must confirm natural iris shape.

For a gaze mismatch, a mistimed glance or overly bright iris reflections, name the character, the eye to move and the reference eye in screen coordinates. For example, “Keep the eye on screen right fixed. Move the iris on screen left to match its gaze during frames 50–80.” Range marks are optional. The home page can route this to **Astra · Track gaze** automatically. You can also select that reviewer in Persistent mode at the original frame rate.

Astra locates both eyes and marks the visible stretches. Studio tracks the target iris in two dimensions, measures glance progress against the fixed eye, follows partially closed lids and skips fully closed frames. If the note mentions excessive shine, Studio compares compact highlights in both irises on each affected frame. It only attenuates measurable excess. An appearance-only correction can leave the iris in place.

During a partial blink Studio moves a round iris behind the lids and checks the upper edge for stray bright spots and pale arcs, even when the reference eye has no glint. For a flattened iris, it can borrow the pupil and ring colors from a nearby open drawing of the same eye in the same visible stretch. It asks for review if a requested texture repair has no reliable guide. Include a clear open drawing in the selection for this repair. Extra magnified pairs show the affected eye alongside the two-eye comparisons. The run log records the number of suspect rim pixels and any source frame used for color.

Each proposal needs four checks. Astra reviews individual frames and source-rate video in close-up and in the full shot, including the surrounding frames. The four requests use your signed-in account concurrently. Studio shows their progress separately and waits for all four before approval or refinement. Each pass stores the individual findings and elapsed times in `comparison/checks.json`. A failed or missing review blocks approval. The full-shot reviews judge the revised composition, with matching face details when available. A crossed gaze in either review blocks acceptance even when the close-up looks clean.

Studio retries a rejected gaze correction on the specific frames flagged by the reviewers. In Persistent mode choose **Until smooth** for up to eight passes per section. Each pass compares against the original cut. Unflagged frames keep their exact previous result. For single-eye corrections the signed-in CLI receives the original and trial crops, the note and the findings to refine position or soften edges on the affected frames. All four checks repeat. If confidence alone is insufficient, Studio can recheck the same proposal at higher resolution and compare the whole shot with matching detail frames. Review stops at approval, a repeated proposal, missing or unsafe evidence, cancellation or the pass limit.

When a softened iris edge still fails review, Studio can remeasure the upper lid on the affected drawings. If the same single-section request resumes from an edge-only failure, Studio verifies the clip revision, note, frame range and a byte-for-byte replay of the previous full-shot review before using its track. The new candidate still needs all four visual checks.

Studio shows each rendered gaze pass on the right as **Unapproved · Validating** while the four checks run. Play, scrub, zoom or pan either view. **Follow latest pass** switches to new renders automatically. Choosing a pass in **Right pane** pins it until you enable following again. For guided adjustments, **Requested · 1** keeps the exact requested render accessible through later refinements. To steer a revision in chat, name the pass and describe the change relative to it.

**Newest** follows render order. **Recommended for review** identifies the completed comparison with the strongest motion evidence. Studio requires at least one passing motion check and uses numerical results, frame reviews and flagged frames to break ties. Both badges can appear together. A recommendation never grants approval. While a round runs, the check panel follows live validation. When it finishes, the panel follows the selected pass.

When you reopen a guided run with no accepted edit, Studio selects the requested pass. Other rejected gaze runs open the latest available trial. The saved MP4 excludes unapproved attempts. Select a pass in **Right pane**, then choose **Give feedback**. The dialog names the starting pass. Give a relative note like “2 px right” or describe the remaining issue. Studio verifies the selected render, applies the change to that track and rechecks the full pass. Narrowing the range limits further changes to those frames. For independent feedback choose **Original** until a repair is applied. **Saved cut** appears when at least one repair is applied and disappears when the last one is reverted. Each section spans up to 48 source frames. A single selected drawing can be reviewed with its neighbors.

A single-pose rejection that identifies a one-frame flicker ends isolated retries. Other repeated failures such as overshoot stop after two consecutive rejections in the same category. If no repair was kept, the result distinguishes an unchanged export, existing edits and interpolation.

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

Drag on **Fix range** or set the playhead and press **I** and **O**. Loop the range with context. Choose **Give feedback**, adjust the inclusive frame numbers if needed, describe the defect and click **Fix this range**. For native-rate feedback about gaze, crossed eyes, a lazy eye or mismatched iris reflections, Studio selects tracked gaze. For native-rate selections longer than 24 frames, the planner uses your note and the numbered source sheets to choose a method while keeping your selection fixed. It divides recurring drawing repairs into balanced sections of up to 24 frames. Otherwise it uses whole-sequence review for four or more frames and the pose reviewer for shorter selections. It respects prior decisions and records the range, cut revision, note, attempts and outcome in the private runs folder.

- **In chat** you can say “Fix the footfall in my selection” or specify times. Codex runs `plugins/animation-fix/run feedback projects/shot-01 --note "The foot skips"` with optional `--frames 76 97` or `--seconds 3.15 4`. A private temporary file pairs the conversation and project with the open player. The command waits for the result and the assistant replies once.
- **In the player** a terminal review queues a short completion request containing the range, counts and local audit path in the launching Codex conversation. This uses the inherited CODEX_THREAD_ID, the local Codex app-server daemon (started if needed) and `codex queue --resume`. This can appear as a user-side follow-up and use a chat turn. The browser cannot choose another destination. The UI distinguishes queued, resume warning, uncertain or failed delivery and a standalone unlinked player. Queue acceptance does not prove a reply reached the app. A failed wake may require opening the original conversation. The video and log remain available locally. Closing the tab is safe while the server remains open.
- **Run timing pass** uses the selected range and the local RIFE model. It ignores the note. Select a whole applied repair or an unedited span of at most 96 frames. Higher resolutions can require shorter spans. The new timing appears as a pending proposal. Choose **Apply**, **Keep original** for the source, or **Previous pass** to recover a replaced repair. Resolve pending edits before rendering at double rate.

## Optional interpolation

On first launch the packaged plugin caches the verified RIFE model for local timing passes and double-rate rendering. If the optional download fails, ask Studio to retry setup. Ordinary repairs work without it. For source development with a preconfigured virtual environment, manually download the [RIFE timestep model](https://huggingface.co/walterlow/RIFE_fp32_timestep). Run these commands from the workspace root.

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

The desktop plugin lives under [plugins/animation-fix](plugins/animation-fix). The local marketplace is defined in [.agents/plugins/marketplace.json](.agents/plugins/marketplace.json). For the packaged Mac preview, see [Install Studio](INSTALL.md). Development checkouts can use a compatible repository .venv and system FFmpeg. The packaged plugin sets up a private runtime with pinned dependencies. Update both runtime lock files and the platform checksums in runtime.sh when changing the runtime. Bump the cache version there when changing Python or the media tools. The following commands register the local plugin and check its status.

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

The desktop engine targets local macOS or Linux, constant-rate SDR video with even dimensions, and a Chromium browser supporting H.264. The exported video is re-encoded as H.264. The first audio stream is copied for AAC or encoded to AAC otherwise. Additional tracks and subtitles are omitted. The player uses a proxy and full-resolution repair images. Use the exported file for final color checks.

A single edit covers each affected frame. Group interacting fixes into one proposal. Scene changes, complex occlusion, intentionally exaggerated poses, and large perspective changes need visual judgment. The pose transfer helper assumes an isolated high-contrast subject and simple background. No detector can guarantee an artifact-free result. Keep project folders local because they can contain source videos, frames and previews.

## License

Animation Fix Studio is available under the [MIT License](LICENSE).
