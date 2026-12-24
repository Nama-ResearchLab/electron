# electron Windows installer
# Usage:
#   irm https://nama-researchlab.github.io/electron/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://nama-researchlab.github.io/electron/install.ps1))) -Watch
param(
    [string]$Version = "latest",
    [switch]$Watch,
    [switch]$FromSource
)

$ErrorActionPreference = "Stop"
$Repo = "Nama-ResearchLab/electron"
$Arch = if ([Environment]::Is64BitOperatingSystem) {
    if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "aarch64" } else { "x86_64" }
} else {
    throw "electron requires a 64-bit Windows environment."
}

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ($Version -eq "latest") {
    try {
        $Rel = Invoke-RestMethod -Headers @{ "User-Agent" = "electron-installer" } -Uri "https://api.github.com/repos/$Repo/releases/latest"
        $Version = $Rel.tag_name
    } catch {
        $Version = "v0.1.1"
    }
}

$InstallRoot = Join-Path $env:LOCALAPPDATA "Programs\electron"
$BinDir = Join-Path $InstallRoot "bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$Installed = $false
if (-not $FromSource) {
    $ZipName = "electron-$Version-windows-$Arch.zip"
    $Url = "https://github.com/$Repo/releases/download/$Version/$ZipName"
    $TmpZip = Join-Path $env:TEMP "electron-$Version.zip"
    $TmpDir = Join-Path $env:TEMP ("electron-ext-" + [Guid]::NewGuid().ToString("N"))
    try {
        Write-Host "[1/3] Downloading $Url ..."
        Invoke-WebRequest -UseBasicParsing -Headers @{ "User-Agent" = "electron-installer" } -Uri $Url -OutFile $TmpZip
        Expand-Archive -Path $TmpZip -DestinationPath $TmpDir -Force
        foreach ($Bin in @("electron.exe", "electron-serve.exe", "electron-bench.exe")) {
            $Found = Get-ChildItem -Path $TmpDir -Recurse -Filter $Bin | Select-Object -First 1
            if ($null -ne $Found) {
                Copy-Item -Path $Found.FullName -Destination (Join-Path $BinDir $Bin) -Force
            }
        }
        $Installed = Test-Path (Join-Path $BinDir "electron.exe")
    } catch {
        Write-Host "Prebuilt pack unavailable for $Version ($Arch); falling back to source build..."
    } finally {
        if (Test-Path $TmpZip) { Remove-Item $TmpZip -Force -ErrorAction SilentlyContinue }
        if (Test-Path $TmpDir) { Remove-Item $TmpDir -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

if (-not $Installed) {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        throw "Neither prebuilt pack nor Cargo found. Install Rust from https://rustup.rs or run the NSIS setup.exe from https://github.com/$Repo/releases"
    }
    Write-Host "[1/3] Building electron $Version from source..."
    cargo install --git "https://github.com/$Repo.git" --tag $Version --force
    $CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
    foreach ($Bin in @("electron.exe", "electron-serve.exe", "electron-bench.exe")) {
        $Src = Join-Path $CargoBin $Bin
        if (Test-Path $Src) { Copy-Item $Src (Join-Path $BinDir $Bin) -Force }
    }
}

Write-Host "[2/3] Adding $BinDir to User PATH..."
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$Parts = @()
if ($UserPath) { $Parts = $UserPath -split ";" | Where-Object { $_ -and $_ -ne $BinDir } }
[Environment]::SetEnvironmentVariable("Path", (($Parts + $BinDir) -join ";"), "User")
$env:Path = "$BinDir;$env:Path"

if ($Watch) {
    Write-Host "[3/3] Registering ElectronUpdateListener Scheduled Task..."
    $Exe = Join-Path $BinDir "electron.exe"
    schtasks /Create /F /SC ONLOGON /TN "ElectronUpdateListener" /TR "`"$Exe`" update --watch --apply --interval 3600" /RL LIMITED | Out-Null
} else {
    Write-Host "[3/3] Skipping background listener (pass -Watch or run: electron update --watch --apply)."
}

Write-Host "Installed electron $Version to $BinDir. Run: electron --help"
