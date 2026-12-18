#!/usr/bin/env bash
# Package the release binaries into an AppImage.
#
# Usage: scripts/build-appimage.sh [version]
#
# Expects `cargo build --release` to have run first; writes
# dist/Pex-<version>-<arch>.AppImage plus a .sha256 file.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
version="${1:-$(sed -n 's/^version = "\([0-9][0-9.]*\)"$/\1/p' "$root/Cargo.toml" | head -n1)}"
if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "refusing version '$version': expected MAJOR.MINOR.PATCH" >&2
    exit 1
fi

arch="$(uname -m)"
case "$arch" in
    x86_64 | aarch64) ;;
    *)
        echo "unsupported architecture: $arch" >&2
        exit 1
        ;;
esac

bin="$root/target/release"
for exe in pex pex-ui pex-worker-native; do
    if [ ! -x "$bin/$exe" ]; then
        echo "missing $bin/$exe -- run: cargo build --release" >&2
        exit 1
    fi
done

dist="$root/dist"
appdir="$dist/Pex.AppDir"
tools="${XDG_CACHE_HOME:-$HOME/.cache}/pex-appimage"
mkdir -p "$dist" "$tools"

fetch() { # fetch <url> <dest>
    # The tools only ship as rolling `continuous` builds upstream, so there
    # is no release checksum to pin against; download to a temp file and
    # rename so a partial download is never cached as if complete.
    if [ ! -x "$2" ]; then
        echo "downloading $(basename "$2")"
        curl -fsSL --retry 3 "$1" -o "$2.tmp.$$"
        chmod +x "$2.tmp.$$"
        mv "$2.tmp.$$" "$2"
    fi
}

linuxdeploy="$tools/linuxdeploy-$arch.AppImage"
appimagetool="$tools/appimagetool-$arch.AppImage"
fetch "https://github.com/linuxdeploy/linuxdeploy/releases/download/continuous/linuxdeploy-$arch.AppImage" "$linuxdeploy"
fetch "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$arch.AppImage" "$appimagetool"

echo "assembling AppDir"
rm -rf "$appdir"
install -Dm755 "$bin/pex" "$appdir/usr/bin/pex"
install -Dm755 "$bin/pex-ui" "$appdir/usr/bin/pex-ui"
install -Dm755 "$bin/pex-worker-native" "$appdir/usr/bin/pex-worker-native"
install -Dm755 "$root/packaging/AppRun" "$appdir/AppRun"
install -Dm644 "$root/packaging/pex.desktop" "$appdir/usr/share/applications/pex.desktop"
install -Dm644 "$root/packaging/pex.png" "$appdir/pex.png"
install -Dm644 "$root/packaging/pex.png" "$appdir/usr/share/icons/hicolor/256x256/apps/pex.png"
install -Dm644 "$root/packaging/pex.svg" "$appdir/usr/share/icons/hicolor/scalable/apps/pex.svg"
install -Dm644 "$root/packaging/pex.appdata.xml" "$appdir/usr/share/metainfo/pex.appdata.xml"
cp "$root/packaging/pex.png" "$appdir/.DirIcon"

# Bundle userland libraries but keep the graphics/audio stack system-provided:
# Mesa, Vulkan loaders, GPU drivers, Wayland/X11 client libs and ALSA must come
# from the host (ALSA also resolves its plugin directory from the system libdir).
echo "bundling libraries"
export APPIMAGE_EXTRACT_AND_RUN=1
ARCH="$arch" "$linuxdeploy" \
    --appdir "$appdir" \
    --executable "$appdir/usr/bin/pex" \
    --executable "$appdir/usr/bin/pex-ui" \
    --executable "$appdir/usr/bin/pex-worker-native" \
    --desktop-file "$appdir/usr/share/applications/pex.desktop" \
    --icon-file "$root/packaging/pex.png" \
    --exclude-library 'libasound.so*' \
    --exclude-library 'libvulkan.so*' \
    --exclude-library 'libGL.so*' \
    --exclude-library 'libEGL.so*' \
    --exclude-library 'libGLX.so*' \
    --exclude-library 'libGLdispatch.so*' \
    --exclude-library 'libOpenGL.so*' \
    --exclude-library 'libdrm.so*' \
    --exclude-library 'libgbm.so*' \
    --exclude-library 'libwayland-*.so*' \
    --exclude-library 'libX11*.so*' \
    --exclude-library 'libxcb*.so*' \
    --exclude-library 'libnvidia-*.so*'

output="$dist/Pex-$version-$arch.AppImage"
echo "building $(basename "$output")"
rm -f "$output"
ARCH="$arch" VERSION="$version" "$appimagetool" \
    --no-appstream \
    "$appdir" "$output"

(
    cd "$dist"
    sha256sum "$(basename "$output")" >"$(basename "$output").sha256"
)
echo "built $output"
