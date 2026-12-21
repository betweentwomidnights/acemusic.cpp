#!/usr/bin/env bash
# Build, test and archive the portable Linux or macOS package.
# Usage: ci/package-posix.sh PLATFORM METAL
#
# On macOS, ACEMUSIC_SIGN_IDENTITY signs every Mach-O in the package with
# Developer ID, hardened runtime and a secure timestamp. ACEMUSIC_NOTARY_KEY
# (a .p8 path), ACEMUSIC_NOTARY_KEY_ID and ACEMUSIC_NOTARY_ISSUER notarize it.
# notarytool takes no tar.gz, so a zip of the same signed files is submitted;
# bare binaries cannot be stapled, and Gatekeeper looks their tickets up online.
# ACEMUSIC_REQUIRE_SIGNING=1 rejects a macOS build without all of these.
# Linux packages ignore the signing variables.
set -euo pipefail

fail() { echo "package-posix: $*" >&2; exit 1; }

platform=${1:?usage: package-posix.sh PLATFORM METAL [VULKAN]}
metal=${2:?set METAL to ON or OFF}
vulkan=${3:-OFF}
split_version=${4:-}
build="build-release-$platform"
package="$build/package"

sign=0
notarize=0
if [ "$(uname -s)" = Darwin ]; then
    if [ -n "${ACEMUSIC_SIGN_IDENTITY:-}" ]; then sign=1; fi
    if [ -n "${ACEMUSIC_NOTARY_KEY:-}" ] && [ -n "${ACEMUSIC_NOTARY_KEY_ID:-}" ] &&
       [ -n "${ACEMUSIC_NOTARY_ISSUER:-}" ]; then
        notarize=1
        [ -f "$ACEMUSIC_NOTARY_KEY" ] || fail "ACEMUSIC_NOTARY_KEY $ACEMUSIC_NOTARY_KEY does not exist"
    fi
    if [ "${ACEMUSIC_REQUIRE_SIGNING:-0}" = 1 ] && { [ "$sign" = 0 ] || [ "$notarize" = 0 ]; }; then
        fail "signing is required: set ACEMUSIC_SIGN_IDENTITY and the ACEMUSIC_NOTARY_* variables"
    fi
    if [ "$notarize" = 1 ] && [ "$sign" = 0 ]; then fail "notarizing needs ACEMUSIC_SIGN_IDENTITY too"; fi
    echo "signing   $([ "$sign" = 1 ] && echo "Developer ID" || echo "none (linker ad-hoc signatures)")"
    echo "notarize  $([ "$notarize" = 1 ] && echo yes || echo no)"
fi

backends=()
if [ -n "$split_version" ]; then
    [ "$(uname -s)" = Linux ] && [ "$vulkan" = ON ] || fail "split packages require Linux and Vulkan"
    backends=(-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON)
fi
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DACEMUSIC_METAL="$metal" -DACEMUSIC_VULKAN="$vulkan" \
    -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF -DBUILD_TESTING=ON -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE "${backends[@]}"
cmake --build "$build" --parallel 4
ctest --test-dir "$build" --output-on-failure
cmake --install "$build" --prefix "$package"
"$package/bin/acemusic-generate" --help >/dev/null
"$package/bin/acemusic-server" --help >/dev/null
"$package/bin/acemusic-convert-translator" --help >/dev/null
bash models.sh --dry-run --out "$build/models-plan" >/dev/null
cp README.md LICENSE NOTICE models.sh "$package/"
cp ggml/LICENSE "$package/GGML-LICENSE"
cp -R examples "$package/"

# Sign every Mach-O the package holds: bin/acemusic-* and every lib/*.dylib,
# ggml's included. Symlinks share their target's signature. Hardened runtime
# with no entitlements: nothing here JITs, and library validation passes because
# every dylib carries the same Team ID. Notarization needs the secure timestamp.
if [ "$sign" = 1 ]; then
    machos=()
    while IFS= read -r -d '' f; do
        case "$(file -b "$f")" in Mach-O*) machos+=("$f") ;; esac
    done < <(find "$package" -type f -print0)
    [ "${#machos[@]}" -gt 0 ] || fail "no Mach-O files in $package"
    for f in "${machos[@]}"; do
        codesign --force --options runtime --timestamp --sign "$ACEMUSIC_SIGN_IDENTITY" "$f"
        codesign --verify --strict --verbose=2 "$f"
    done
    # Nothing that should be signed was missed.
    for f in "$package"/bin/acemusic-* "$package"/lib/*.dylib; do
        codesign -dvv "$f" 2>&1 | grep -q '^Authority=Developer ID Application' ||
            fail "$f is not signed with Developer ID"
    done
    echo "signed ${#machos[@]} Mach-O files"
    codesign -dvv "$package/lib/libacemusic.dylib" 2>&1 |
        grep -E '^(Authority=Developer ID Application|TeamIdentifier|Timestamp)='
fi

# Verify the installed loader paths, and on macOS the signatures under hardened
# runtime, with an actual GGML-linked executable.
set +e
"$package/bin/acemusic-flow"
status=$?
set -e
if [ "$status" -ne 1 ]; then
    echo "Packaged acemusic-flow did not launch" >&2
    exit 1
fi
tar -czf "acemusic-$platform.tar.gz" -C "$package" .
if [ -n "$split_version" ]; then
    bash ci/split-linux-package.sh "${platform%-vulkan}" "$split_version" "$package"
fi

if [ "$notarize" = 1 ]; then
    zip="$build/acemusic-$platform-notarize.zip"
    rm -f "$zip"
    # ditto keeps the signatures, modes and symlinks as the tarball has them.
    ditto -c -k --norsrc "$package" "$zip"
    echo "notarizing acemusic-$platform"
    result="$(xcrun notarytool submit "$zip" --key "$ACEMUSIC_NOTARY_KEY" \
              --key-id "$ACEMUSIC_NOTARY_KEY_ID" --issuer "$ACEMUSIC_NOTARY_ISSUER" \
              --wait --timeout 30m --output-format json)" || true
    field() { printf '%s' "$result" | /usr/bin/python3 -c "import json,sys; print(json.load(sys.stdin).get('$1',''))" 2>/dev/null || true; }
    status="$(field status)"
    id="$(field id)"
    echo "notarization $id: ${status:-no status}"
    if [ "$status" != Accepted ]; then
        echo "$result" >&2
        if [ -n "$id" ]; then
            xcrun notarytool log "$id" --key "$ACEMUSIC_NOTARY_KEY" --key-id "$ACEMUSIC_NOTARY_KEY_ID" \
                --issuer "$ACEMUSIC_NOTARY_ISSUER" >&2 || true
        fi
        fail "notarization was not accepted"
    fi
    rm -f "$zip"
fi
