# Sourced by run. No system install, global PATH change or workspace dependencies.
# Only use OS tools until the pinned uv executable has been verified.
studio_hash() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum < "$1"
    else shasum -a 256 < "$1"; fi
}

studio_fetch() {
    curl -qfsSL --proto '=https' --proto-redir '=https' --connect-timeout 20 \
        --max-time 300 --retry 2 --output "$3" "$1" || return 1
    digest=$(studio_hash "$3") || return 1
    if [ "${digest%% *}" != "$2" ]; then
        echo "Checksum did not match for ${3##*/}." >&2
        return 1
    fi
}

studio_platform() {
    requirements="$base/runtime.lock"
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64)
            platform=darwin_arm64
            wheel=c0/29/4d6699043af2d70363294ff78f613a870a5926f40bc266581631109a1c5d/uv-0.13.12-py3-none-macosx_11_0_arm64.whl
            uv_sha=b936899bf70be332514f79d405d9c5ffaf9b3a76b9a300b6d377e3b5bc6ecb83
            ff_sha=842ba18551e73f1f7f0e92408b210503fc9a13b88182db2014fd553bce990895 ;;
        Darwin-x86_64)
            platform=darwin_x64
            requirements="$base/runtime-intel.lock"
            wheel=cf/2d/40df0dc394a2dfaf237d610c2f5bdfe9911e257c5a62fe31c76ab216e80a/uv-0.13.12-py3-none-macosx_10_12_x86_64.whl
            uv_sha=eb96dacbdf28bb9850da383be8407c7444bd83775941885fd6f5477565c687bf
            ff_sha=60839c7196d19512e6b1fc9f9f46897a39438e408f4c95c28ebe178d080c038e ;;
        Linux-x86_64)
            platform=linux_x64
            wheel=a7/96/b45e5b4fe983d24d331b0466184ac7047d2498e666731606322408f5cf09/uv-0.13.12-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
            uv_sha=b474962e22ab0a1ee00921698763df427e944c166e27b0699c7f87db4dc80f7a
            ff_sha=150f20cfa659754115b74c2aa32f0e1aa150d08a14191156875c8efeb5713b29 ;;
        *) echo 'Automatic setup supports macOS and x86-64 Linux with glibc.' >&2; return 1 ;;
    esac
}

studio_install() (
    set -eu
    umask 077
    mkdir -p "$root"
    stage=$(mktemp -d "$root/setup.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    trap 'exit 1' HUP INT TERM
    echo 'Setting up Studio on this computer (1/3) · Python' >&2
    studio_fetch "https://files.pythonhosted.org/packages/$wheel" "$uv_sha" "$stage/uv.whl"
    unzip -p "$stage/uv.whl" '*/scripts/uv' > "$stage/uv"
    chmod 700 "$stage/uv"
    export UV_CACHE_DIR="$root/cache" UV_PYTHON_INSTALL_DIR="$root/python" UV_NO_CONFIG=1
    export UV_PYTHON_BIN_DIR="$root/bin" UV_LINK_MODE=copy
    unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_PROJECT_ENVIRONMENT UV_PYTHON_INSTALL_MIRROR UV_PYTHON_DOWNLOADS_JSON_URL
    "$stage/uv" venv --no-project --managed-python --python 3.12.16 --relocatable "$stage/env"
    echo 'Setting up Studio (2/3) · Motion and image tools' >&2
    bin="$stage/env/bin"
    "$stage/uv" pip sync --python "$bin/python" --require-hashes --only-binary :all: "$requirements"
    "$bin/python" -I -B -c 'import cv2, numpy, onnxruntime'
    echo 'Setting up Studio (3/3) · Video and audio tools' >&2
    studio_fetch "https://github.com/zackees/ffmpeg-bins2/releases/download/v8.1.2/$platform.zip" "$ff_sha" "$stage/media.zip"
    for tool in ffmpeg ffprobe; do
        unzip -p "$stage/media.zip" "*$tool" > "$bin/$tool"
        chmod 700 "$bin/$tool"
        "$bin/$tool" -version >/dev/null
    done
    # Publish only a complete runtime. Another local thread may have won the race.
    "$bin/python" -I -B - "$stage/env" "$runtime" <<'PY'
import fcntl, os, sys
from pathlib import Path
source, target = map(Path, sys.argv[1:])
with (target.parent / '.publish.lock').open('a') as guard:
    fcntl.flock(guard, fcntl.LOCK_EX)
    if not all(os.access(target / 'bin' / name, os.X_OK) for name in ('python', 'ffmpeg', 'ffprobe')):
        if target.exists():
            target.rename(target.with_name('incomplete-' + source.parent.name))
        source.rename(target)
PY
)

prepare_runtime() {
    studio_platform
    case "$platform" in
        darwin*) root="$HOME/Library/Caches/AnimationFixStudio" ;;
        *) root="${XDG_CACHE_HOME:-$HOME/.cache}/animation-fix-studio" ;;
    esac
    lock=$(studio_hash "$requirements")
    runtime="$root/v1-$platform-${lock%% *}"
    python="$runtime/bin/python"
    if [ ! -x "$python" ] || [ ! -x "$runtime/bin/ffmpeg" ] || [ ! -x "$runtime/bin/ffprobe" ]; then
        studio_install
    fi
    PATH="$runtime/bin:$PATH"
    export PATH
    export ANIMATION_FIX_RIFE="$root/rife.onnx"
    if [ ! -f "$ANIMATION_FIX_RIFE" ] && [ ! -f .models/rife.onnx ] &&
        { [ ! -f "$root/model-deferred" ] || [ "${1:-}" = setup ]; }; then
        echo 'Preparing optional 2× playback model…' >&2
        model_tmp=$(mktemp "$root/model.XXXXXXXX")
        if studio_fetch 'https://huggingface.co/walterlow/RIFE_fp32_timestep/resolve/main/RIFE_fp32_timestep.onnx' \
                4da60c1f20d42dba4f21503140940aa48a488585ead977532bf22e95a0319327 "$model_tmp"; then
            mv "$model_tmp" "$ANIMATION_FIX_RIFE"
        else
            rm -f "$model_tmp"
            touch "$root/model-deferred"
            echo 'Optional 2× model unavailable. Standard repairs are ready. Ask Studio to retry setup later.' >&2
        fi
    fi
}
