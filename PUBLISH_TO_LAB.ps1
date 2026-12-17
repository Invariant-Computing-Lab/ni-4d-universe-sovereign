# Apply only this verified release to the existing, official Lab repository.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$repo = 'Invariant-Computing-Lab/ni-4d-universe-sovereign'
$base = '7739846ee867f6b05c59cb8fe39088d3d284056c'
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw 'Command failed; publication stopped.' } }
python verify_release.py
Check-Exit
$login = gh api user --jq '.login'
Check-Exit
if ($login.Trim() -ne 'emirhanyildirim-cloud') { throw 'Select the authorized research account in gh first.' }
$head = gh api "repos/$repo/commits/main" --jq '.sha'
Check-Exit
if ($head.Trim() -ne $base) { throw 'Upstream changed. Review the branch before applying the release.' }
$answer = Read-Host "Type PUBLISH to update ONLY $repo from $base"
if ($answer -cne 'PUBLISH') { throw 'Cancelled.' }
$dst = Join-Path ([System.IO.Path]::GetTempPath()) ('ni-v101-' + [guid]::NewGuid().ToString())
gh repo clone $repo $dst
Check-Exit
Push-Location $dst
try {
  git config core.autocrlf false
  Check-Exit
  $actual = git rev-parse HEAD
  Check-Exit
  if ($actual.Trim() -ne $base) { throw 'Clone HEAD differs from verified base.' }
  $manifest = Get-Content -Raw (Join-Path $PSScriptRoot 'RELEASE_SHA256_MANIFEST.json') | ConvertFrom-Json
  foreach ($entry in $manifest.files.PSObject.Properties) {
    $relative = $entry.Name
    $destination = Join-Path $dst $relative
    New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $relative) -Destination $destination -Force
  }
  Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'RELEASE_SHA256_MANIFEST.json') -Destination $dst -Force
  python verify_release.py
  Check-Exit
  git add --all
  Check-Exit
  git commit -m 'NI Sovereign public research release v1.0.1'
  Check-Exit
  git push origin HEAD:main
  Check-Exit
  git rev-parse HEAD
  Check-Exit
} finally { Pop-Location }
