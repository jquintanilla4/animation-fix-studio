#!/bin/sh
# Local preview installer. The public plugin package does not need this step.
set -eu
cd "$(dirname "$0")"
if [ ! -r .agents/plugins/marketplace.json ] || [ ! -r plugins/animation-fix/run ]; then
    echo "Extract the entire Animation Fix Studio ZIP before opening this installer." >&2
    exit 1
fi
client=
for app in /Applications/ChatGPT.app "$HOME/Applications/ChatGPT.app"; do
    path="$app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
    if [ -x "$path" ]; then client=$path; break; fi
done
if [ -z "$client" ]; then client=$(command -v codex || true); fi
if [ -z "$client" ]; then
    echo "Install or update ChatGPT desktop and sign in, then reopen this installer." >&2
    exit 1
fi
"$client" plugin marketplace add "$PWD"
"$client" plugin add animation-fix@animation-studio
echo 'Studio installed. Start a new local chat, select Animation Fix Studio and ask “Open Studio”.'
echo 'Keep this folder in place for local updates. The first launch sets up the video tools automatically.'
