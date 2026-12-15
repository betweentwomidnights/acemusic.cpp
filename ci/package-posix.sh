#!/usr/bin/env bash
set -euo pipefail

platform=${1:?usage: package-posix.sh PLATFORM METAL [VULKAN]}
metal=${2:?set METAL to ON or OFF}
vulkan=${3:-OFF}
build="build-release-$platform"
package="$build/package"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DACEMUSIC_METAL="$metal" -DACEMUSIC_VULKAN="$vulkan" \
    -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF -DBUILD_TESTING=ON -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE
cmake --build "$build" --parallel 4
ctest --test-dir "$build" --output-on-failure
cmake --install "$build" --prefix "$package"
cargo build --release --locked --manifest-path native/Cargo.toml --target-dir "$build/rust" --bin acemusic-convert-translator --bin acemusic-download-models
cargo test --release --locked --manifest-path native/Cargo.toml --target-dir "$build/rust" --bin acemusic-convert-translator --bin acemusic-download-models
for tool in acemusic-convert-translator acemusic-download-models; do
    cp "$build/rust/release/$tool" "$package/bin/"
done
"$package/bin/acemusic-generate" --help >/dev/null
"$package/bin/acemusic-server" --help >/dev/null
cp README.md LICENSE NOTICE models.sh "$package/"
cp ggml/LICENSE "$package/GGML-LICENSE"
cp -R examples "$package/"
# Verify the installed loader paths with an actual GGML-linked executable.
set +e
"$package/bin/acemusic-flow"
status=$?
set -e
if [ "$status" -ne 1 ]; then
    echo "Packaged acemusic-flow did not launch" >&2
    exit 1
fi
tar -czf "acemusic-$platform.tar.gz" -C "$package" .
