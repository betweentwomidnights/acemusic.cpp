#!/usr/bin/env bash
set -euo pipefail

platform=${1:?usage: package-posix.sh PLATFORM METAL}
metal=${2:?set METAL to ON or OFF}
build="build-release-$platform"
package="$build/package"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DACEMUSIC_METAL="$metal" \
    -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF -DBUILD_TESTING=ON
cmake --build "$build" --parallel 4
ctest --test-dir "$build" --output-on-failure
cmake --install "$build" --prefix "$package"
cp README.md LICENSE NOTICE models.sh "$package/"
cp ggml/LICENSE "$package/GGML-LICENSE"
mkdir -p "$package/tools"
cp tools/*.py tools/requirements.txt "$package/tools/"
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
