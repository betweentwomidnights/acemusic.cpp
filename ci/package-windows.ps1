# Package the native tools with an independently built, attested CUDA backend.
param([Parameter(Mandatory)][string]$PrebuiltCuda)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Set-Location (Split-Path -Parent $PSScriptRoot)
$bundle = Get-Content -Raw (Join-Path $PrebuiltCuda 'BUNDLE-INFO.json') | ConvertFrom-Json
$pin = (git -C ggml rev-parse HEAD).Trim()
if ($bundle.ggml_commit -ne $pin) { throw "Wrong GGML pin in CUDA bundle" }
if ($bundle.cuda -ne $env:ACEMUSIC_CUDA_VERSION) { throw "Wrong CUDA toolkit in bundle" }
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version '[17.0,18.0)' -latest -property installationPath
$msvc = (Get-Content (Join-Path $vs 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt') -Raw).Trim()
if ($bundle.msvc_toolset -ne $msvc) { throw "Wrong MSVC toolset in bundle" }

$build = 'build-preview'
$package = Join-Path $build 'package'
if (Test-Path $package) { throw "Use a clean package directory" }
& cmake -S . -B $build -G "Visual Studio 17 2022" -A x64 -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DACEMUSIC_CUDA=OFF -DBUILD_TESTING=ON -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE
if ($LASTEXITCODE) { throw "CMake configure failed" }
& cmake --build $build --config Release --parallel 4
if ($LASTEXITCODE) { throw "CMake build failed" }
& ctest --test-dir $build -C Release --output-on-failure
if ($LASTEXITCODE) { throw "CTest failed" }

& cmake --install $build --config Release --prefix $package
if ($LASTEXITCODE) { throw "CMake install failed" }
$bin = Join-Path $package 'bin'
& cargo build --release --locked --manifest-path native/Cargo.toml --target-dir "$build/rust" --bin acemusic-convert-translator --bin acemusic-download-models
if ($LASTEXITCODE) { throw "Native command build failed" }
& cargo test --release --locked --manifest-path native/Cargo.toml --target-dir "$build/rust" --bin acemusic-convert-translator --bin acemusic-download-models
if ($LASTEXITCODE) { throw "Rust tests failed" }
foreach ($tool in 'acemusic-convert-translator','acemusic-download-models') {
    Copy-Item "$build/rust/release/$tool.exe" $bin
}
& "$bin/acemusic-generate.exe" --help | Out-Null
if ($LASTEXITCODE) { throw "Packaged native driver did not launch" }
& "$bin/acemusic-server.exe" --help | Out-Null
if ($LASTEXITCODE) { throw "Packaged native server did not launch" }
# Runtime-loaded CPU variants may live beside the build executables.
Copy-Item "$build/bin/Release/*.dll" $bin -Force
foreach ($name in 'ggml-cuda.dll','cublas64_12.dll','cublasLt64_12.dll','cudart64_12.dll') {
    Copy-Item (Join-Path $PrebuiltCuda $name) $bin
}
Copy-Item (Join-Path $PrebuiltCuda 'NVIDIA-CUDA-EULA.txt') $package
Copy-Item (Join-Path $PrebuiltCuda 'BUNDLE-INFO.json') $package
Copy-Item README.md,LICENSE,NOTICE,models.cmd $package
Copy-Item ggml/LICENSE (Join-Path $package 'GGML-LICENSE')
Copy-Item examples $package -Recurse
& "$bin/acemusic-score.exe" "$package/examples/after-hours.abc" "$build/score-smoke.abc" 1 0
if ($LASTEXITCODE -ne 0) { throw "Packaged score CLI did not complete its smoke test" }
