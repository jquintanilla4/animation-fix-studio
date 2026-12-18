# Animation Fix Studio for ChatGPT desktop

Use ChatGPT desktop on macOS 14 or newer. Sign in with your own ChatGPT account. Open a local conversation in a writable workspace. Visual review requires access to the model and Video Understanding. Redraws also need image generation. Plan limits apply.

## Install the Mac preview

1. Extract the full `animation-fix-studio` ZIP and keep the folder in a stable location.
2. Double-click **Install Studio.command**. The script opens Terminal, registers the local plugin and prints the result. You don't need to type commands. This preview is unsigned. If macOS or a managed device blocks the script, leave the security settings intact.
3. In a new local chat, select **Animation Fix Studio** and say “Open Studio beside this chat.” Restart ChatGPT if the plugin list hasn't refreshed.

The preview installer uses the CLI bundled with the current Mac app. It is separate from the single-plugin package intended for the [desktop plugin directory](https://developers.openai.com/plugins/deploy/desktop-only). This preview has not been submitted or approved for public distribution.

## First launch

Allow an internet connection and a few minutes. The app or operating system may ask for permission. Studio locates the command-line tool in ChatGPT desktop or on your PATH. It downloads a private copy of the following tools using version pins and checksum checks.

- [uv](https://pypi.org/project/uv/0.13.12/) and [managed Python 3.12](https://docs.astral.sh/uv/guides/install-python/) run the engine.
- OpenCV, NumPy and ONNX Runtime wheels from PyPI support tracking and interpolation.
- [FFmpeg and ffprobe](https://github.com/zackees/ffmpeg-bins2/releases/tag/v8.1.2) read, inspect and export video.
- The optional [RIFE model](https://huggingface.co/walterlow/RIFE_fp32_timestep) enables timing passes and 2× rendering. If unavailable, normal repair remains available. Ask Studio to retry setup later.

On Apple Silicon, allow roughly 155 MiB of downloads and 530 MiB of cache space, plus temporary setup space and room for your videos. The runtime is reused across projects under `~/Library/Caches/AnimationFixStudio`. Clearing the cache triggers setup again. No system packages, admin access or shell profile changes are needed. The setup uses public package sources and never uploads a clip.

For a chat-led repair, give the clip and your instructions directly in the local thread. To use just the controls, open Studio once and continue in the player. To switch between them, mark a range in the review player and ask in the same conversation to fix the selection.

## What runs where

Studio serves the interface only on your computer at a private 127.0.0.1 address. Keep the launcher running while using the player. You need no public URL, inbound firewall rule or tunnel. Projects, previews and exports live in your workspace. Studio keeps the four most recently used managed projects and can move older ones to Trash. Save results you want to keep outside the managed projects folder.

AI review sends silent footage, selected frames, notes and reference previews to OpenAI via the signed-in CLI. Browser dictation may use the browser vendor's service. The plugin developer receives no footage or repair requests. Automated reviews can use multiple calls against your account. A standalone shell launch has no linked conversation for reports.

Updates replace plugin code. Keep your workspace separate from the installation folder.
