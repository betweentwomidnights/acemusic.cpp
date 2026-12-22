# Package the native tools with an independently built, attested CUDA backend.
#
# Writes the combined CUDA package, and the split packages gary4local installs:
# a core and one zip per GPU backend, each holding only that backend's DLL. ggml
# loads the backends it finds beside the executable, so unpacking core and one
# backend into the same folder selects it. The CUDA runtime is not in the split
# packages: gary4local installs it once for every service (cudart-12.8).
param(
    [Parameter(Mandatory)][string]$PrebuiltCuda,
    [string]$Tag = '',
    [string]$OutDir = 'dist-windows'
)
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

$project = Select-String -Path CMakeLists.txt -Pattern '^project\(acemusic_cpp VERSION (\d+\.\d+\.\d+)'
if (-not $project) { throw "CMakeLists.txt has no project version" }
$version = $project.Matches[0].Groups[1].Value
if ($Tag -and $Tag -ne "v$version") { throw "Tag $Tag differs from v$version" }
if (-not $env:VULKAN_SDK) { throw "VULKAN_SDK is not set; install the Vulkan SDK" }
if (Test-Path $OutDir) { throw "Use a clean output directory" }

# The Visual C++ runtime goes beside the executables, so the package does not
# need an administrator install of it. It must be as new as the compiler.
$redist = Join-Path $vs "VC\Redist\MSVC\$((Get-Content (Join-Path $vs 'VC\Auxiliary\Build\Microsoft.VCRedistVersion.default.txt') -Raw).Trim())\x64"
$vcRuntime = @('msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll' | ForEach-Object { Join-Path $redist "Microsoft.VC143.CRT\$_" }) +
    (Join-Path $redist 'Microsoft.VC143.OpenMP\vcomp140.dll')
foreach ($file in $vcRuntime) {
    if ((Get-Item $file).VersionInfo.FileMinorPart -lt [int]($msvc -split '\.')[1]) { throw "$file is older than the compiler" }
}

$build = 'build-preview'
$package = Join-Path $build 'package'
if (Test-Path $package) { throw "Use a clean package directory" }
& cmake -S . -B $build -G "Visual Studio 17 2022" -A x64 -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DACEMUSIC_CUDA=OFF -DACEMUSIC_VULKAN=ON -DBUILD_TESTING=ON -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE
if ($LASTEXITCODE) { throw "CMake configure failed" }
& cmake --build $build --config Release --parallel 4
if ($LASTEXITCODE) { throw "CMake build failed" }
# Test on the CPU, whatever GPU this machine has.
$vulkan = Join-Path $build 'ggml-vulkan.dll'
Move-Item "$build/bin/Release/ggml-vulkan.dll" $vulkan -Force
try { & ctest --test-dir $build -C Release --output-on-failure }
finally { Copy-Item $vulkan "$build/bin/Release/ggml-vulkan.dll" }
if ($LASTEXITCODE) { throw "CTest failed" }

& cmake --install $build --config Release --prefix $package
if ($LASTEXITCODE) { throw "CMake install failed" }
$bin = Join-Path $package 'bin'
& "$bin/acemusic-generate.exe" --help | Out-Null
if ($LASTEXITCODE) { throw "Packaged native driver did not launch" }
& "$bin/acemusic-server.exe" --help | Out-Null
if ($LASTEXITCODE) { throw "Packaged native server did not launch" }
& "$bin/acemusic-convert-translator.exe" --help | Out-Null
if ($LASTEXITCODE) { throw "Packaged translator converter did not launch" }
& cmd /c .\models.cmd --dry-run --out "$build/models-plan" | Out-Null
if ($LASTEXITCODE) { throw "models.cmd dry run failed" }
# Runtime-loaded CPU variants may live beside the build executables.
Copy-Item "$build/bin/Release/*.dll" $bin -Force
Copy-Item $vcRuntime $bin
Get-ChildItem $package -Recurse -Filter 'ggml-vulkan.dll' | Remove-Item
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

# The combined package, then the same files split for gary4local.
$out = (New-Item -ItemType Directory $OutDir).FullName
Compress-Archive -Path "$package/*" -DestinationPath "$out/acemusic-windows-x64.zip"

$stage = Join-Path $build 'split'
if (Test-Path $stage) { throw "Use a clean split directory" }
$core = Join-Path $stage 'core'
New-Item -ItemType Directory $core, "$stage/cuda/bin", "$stage/vulkan/bin" | Out-Null
Copy-Item "$package/*" $core -Recurse
Move-Item "$core/bin/ggml-cuda.dll" "$stage/cuda/bin"
Copy-Item $vulkan "$stage/vulkan/bin"
Remove-Item "$core/bin/cublas64_12.dll","$core/bin/cublasLt64_12.dll","$core/bin/cudart64_12.dll","$core/NVIDIA-CUDA-EULA.txt","$core/BUNDLE-INFO.json"
if (Get-ChildItem $core -Recurse -Include 'ggml-cuda*.dll','ggml-vulkan*.dll','cu*64_*.dll') { throw "The core contains a GPU backend" }
$info = [ordered]@{
    service = 'acemusic'; version = "v$version"; platform = 'windows-x64'
    commit = (git rev-parse HEAD).Trim(); dirty = [bool](git status --porcelain --untracked-files=no); ggml_commit = $pin
    backends = @('cuda', 'vulkan'); cuda = $bundle.cuda; vulkan_sdk = Split-Path -Leaf $env:VULKAN_SDK
    msvc_runtime = (Get-Item $vcRuntime[0]).VersionInfo.FileVersion
    ggml_cuda_built_by_run = $bundle.run_id; ggml_cuda_built_from_commit = $bundle.source_commit
}
[IO.File]::WriteAllText((Join-Path (Resolve-Path $core) 'BUILD-INFO.json'), ($info | ConvertTo-Json) + "`n")
foreach ($part in 'core', 'cuda', 'vulkan') {
    Compress-Archive -Path "$stage/$part/*" -DestinationPath "$out/acemusic-v$version-windows-x64-$part.zip"
}

# Unpack them the way gary4local does and run its check. A GPU backend is only
# required to load where there is a GPU, which a hosted runner does not have.
foreach ($backend in 'cuda', 'vulkan') {
    $check = Join-Path $stage "check-$backend"
    foreach ($part in 'core', $backend) {
        Expand-Archive "$out/acemusic-v$version-windows-x64-$part.zip" $check -Force
    }
    $props = & "$check/bin/acemusic-server.exe" --props | ConvertFrom-Json
    if ($LASTEXITCODE -or $props.version -ne $version) { throw "The split $backend package did not start as $version" }
    Write-Host "$backend package devices: $(($props.devices | ForEach-Object { $_.name + ' ' + $_.description }) -join ', ')"
}
$sums = Get-ChildItem $out -Filter *.zip | Sort-Object Name |
    ForEach-Object { "$((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant())  $($_.Name)`n" }
[IO.File]::WriteAllText("$out/SHA256SUMS-windows-x64", -join $sums)
Get-ChildItem $out | ForEach-Object { Write-Host ("{0,-44} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB)) }
