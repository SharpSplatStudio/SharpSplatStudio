param([string]$Base)
$Base = (Resolve-Path $Base).Path
$shell = New-Object -ComObject WScript.Shell
$targets = @(
  [Environment]::GetFolderPath('Desktop'),
  [Environment]::GetFolderPath('Programs'),
  [Environment]::GetFolderPath('SendTo')
)
foreach ($dir in $targets) {
  if (-not $dir) { continue }
  $lnk = $shell.CreateShortcut((Join-Path $dir 'SharpSplatStudio.lnk'))
  $lnk.TargetPath = Join-Path $Base '.venv\Scripts\pythonw.exe'
  $lnk.Arguments = '"' + (Join-Path $Base 'app\studio.py') + '"'
  $lnk.WorkingDirectory = $Base
  $lnk.IconLocation = (Join-Path $Base 'app\icon.ico') + ',0'
  $lnk.Description = 'SharpSplatStudio - 2D and 360 photos to 3D Gaussian Splats'
  $lnk.Save()
}
Write-Host 'Shortcuts created on Desktop, Start Menu, and Send To.'
