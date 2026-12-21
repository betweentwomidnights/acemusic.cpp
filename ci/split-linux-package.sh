#!/usr/bin/env bash
# Split a staged Linux install into the gary4local core and Vulkan archives.
set -euo pipefail

platform=${1:?platform required}
version=${2:?version required}
install=${3:?install directory required}
case "$platform:$(uname -m)" in
    linux-x64:x86_64 | linux-arm64:aarch64) ;;
    *) echo "build $platform on a matching native Linux runner" >&2; exit 1 ;;
esac
[[ "$version" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
core="$work/core"
overlay="$work/overlay"
check="$work/check"
mkdir -p "$core" "$overlay/bin" "$check" dist-linux

# Gary extracts ordinary files. Dereference the versioned ELF aliases.
cp -aL "$install/." "$core/"
mv "$core/bin/libggml-vulkan.so" "$overlay/bin/"
plugin=bin/libggml-vulkan.so
if find "$core" -name 'libggml-vulkan.so*' | grep .; then
    echo "the core contains a Vulkan backend" >&2
    exit 1
fi
[[ -x "$core/bin/acemusic-server" ]]
jq -n --arg version "$version" --arg platform "$platform" --arg commit "$(git rev-parse HEAD)" \
    --arg ggml_commit "$(git -C ggml rev-parse HEAD)" \
    '{service:"acemusic", $version, $platform, $commit, $ggml_commit, backends:["vulkan"]}' > "$core/BUILD-INFO.json"

prefix="acemusic-$version-$platform"
core_zip="$prefix-core.zip"
vulkan_zip="$prefix-vulkan.zip"
(cd "$core" && zip -qr "$work/$core_zip" .)
(cd "$overlay" && zip -q "$work/$vulkan_zip" "$plugin")

# Exercise the same layout Gary gets when it extracts the two archives.
unzip -q "$work/$core_zip" -d "$check"
env -u LD_LIBRARY_PATH "$check/bin/acemusic-server" --props |
    jq -e --arg version "${version#v}" '.version == $version and .service == "acemusic" and any(.devices[]; .type == "cpu")'
unzip -q "$work/$vulkan_zip" -d "$check"
links=$(env -u LD_LIBRARY_PATH ldd "$check/$plugin")
printf '%s\n' "$links"
if [[ "$links" == *"not found"* || "$links" != *"$check/"* ]]; then
    echo "unresolved Vulkan module dependencies" >&2
    exit 1
fi
nm -D --defined-only "$check/$plugin" | grep ' ggml_backend_init$'
env -u LD_LIBRARY_PATH "$check/bin/acemusic-server" --props |
    jq -e --arg version "${version#v}" '.version == $version and .service == "acemusic" and any(.devices[]; .type == "cpu")'
env -u LD_LIBRARY_PATH "$check/bin/acemusic-generate" --help >/dev/null

sums="SHA256SUMS-$platform"
(cd "$work" && sha256sum "$core_zip" "$vulkan_zip" > "$sums")
mv "$work/$core_zip" "$work/$vulkan_zip" "$work/$sums" dist-linux/
