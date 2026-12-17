# Creates only the intended new Lab repository; never writes to an existing repository.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$repo = 'Invariant-Computing-Lab/ni-4d-universe-sovereign'
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw 'Command failed; publication stopped.' } }
python verify_release.py
Check-Exit
if (Test-Path '.git') { throw 'Use a clean extracted release (existing .git directory).' }
gh auth status
Check-Exit
$login = gh api user --jq '.login'
Check-Exit
if ($login.Trim() -ne 'emirhanyildirim-cloud') { throw 'Select the authorized research account in gh first.' }
gh repo view $repo --json nameWithOwner 2>$null
if ($LASTEXITCODE -eq 0) { throw 'Target already exists; no overwrite or push.' }
$answer = Read-Host "Type PUBLISH to create the PUBLIC repository $repo and upload this verified release"
if ($answer -cne 'PUBLISH') { throw 'Cancelled.' }
git init -b main
Check-Exit
git config core.autocrlf false
Check-Exit
git add --all
Check-Exit
git commit -m 'NI Sovereign independent research release v1.0.0'
Check-Exit
gh repo create $repo --public --source . --remote origin --push
Check-Exit
gh repo view $repo --json url,visibility,defaultBranchRef
Check-Exit
