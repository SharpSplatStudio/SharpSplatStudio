#define AppName "SharpSplatStudio"
#define AppVersion "2026.12.30.1"
#define AppPublisher "SharpSplatStudio"
#define AppURL "https://github.com/SharpSplatStudio/SharpSplatStudio"

[Setup]
AppId={{7A9D5E14-9F3B-4B7C-8C12-4F81A2E5C6D9}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
DefaultDirName={localappdata}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile=..\LICENSE
SetupIconFile=..\app\icon.ico
UninstallDisplayIcon={app}\app\icon.ico
OutputDir=..\dist
OutputBaseFilename=SharpSplatStudio-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[CustomMessages]
english.SendToTask=Add to Windows "Send To" context menu
spanish.SendToTask=Añadir al menú contextual "Enviar a" de Windows
english.DownloadModelsTask=Download pre-converted ONNX FP16 models now (~1.5 GB, recommended)
spanish.DownloadModelsTask=Descargar modelos ONNX FP16 ahora (~1,5 GB, recomendado)
english.SetupRuntimeStatus=Installing Python runtime, GPU acceleration, and ONNX models (this takes ~2 minutes)...
spanish.SetupRuntimeStatus=Instalando entorno Python, aceleración GPU y modelos ONNX (tarda ~2 minutos)...
english.LibPageTitle=Library Folder
spanish.LibPageTitle=Carpeta de biblioteca
english.LibPageSub=Where should SharpSplatStudio store your photos, 3D splats, and exported videos?
spanish.LibPageSub=¿Dónde debe guardar SharpSplatStudio tus fotos, splats 3D y vídeos exportados?
english.LibPageNote=Recommended: an SSD drive with plenty of free space (each 3D scene uses ~15-40 MB and loads much faster on an SSD). You can also change this anytime in Settings.
spanish.LibPageNote=Recomendado: un disco SSD con buen espacio libre (cada escena 3D ocupa ~15-40 MB y en un SSD carga mucho más rápido). También podrás cambiarla en cualquier momento desde Ajustes.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "sendto"; Description: "{cm:SendToTask}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "downloadmodels"; Description: "{cm:DownloadModelsTask}"; GroupDescription: "Models (Hugging Face):"

[Files]
Source: "..\app\*"; DestDir: "{app}\app"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc"
Source: "..\tools\*"; DestDir: "{app}\tools"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc,samples"
Source: "..\installer\setup.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\Convert Models.bat"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\app\studio.py"""; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"; AppUserModelID: "{#AppName}.App"; Comment: "2D and 360 photos to 3D Gaussian Splats"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\app\studio.py"""; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"; AppUserModelID: "{#AppName}.App"; Tasks: desktopicon
Name: "{usersendto}\{#AppName}"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\app\studio.py"""; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"; Tasks: sendto

[Run]
Filename: "powershell.exe"; Parameters: "-ExecutionPolicy Bypass -NoProfile -File ""{app}\installer\setup.ps1"" -Base ""{app}"" -LibraryDir ""{code:GetLibraryDir}"""; StatusMsg: "{cm:SetupRuntimeStatus}"; Flags: waituntilterminated; Tasks: downloadmodels
Filename: "powershell.exe"; Parameters: "-ExecutionPolicy Bypass -NoProfile -File ""{app}\installer\setup.ps1"" -Base ""{app}"" -LibraryDir ""{code:GetLibraryDir}"" -SkipModels"; StatusMsg: "{cm:SetupRuntimeStatus}"; Flags: waituntilterminated; Tasks: not downloadmodels
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\app\studio.py"""; WorkingDir: "{app}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\window_data"
Type: filesandordirs; Name: "{app}\app\__pycache__"
Type: filesandordirs; Name: "{app}\tools\__pycache__"
Type: files; Name: "{app}\app.log"

[Code]
var
  LibDirPage: TInputDirWizardPage;
  LibDirCustom: Boolean;

procedure InitializeWizard;
begin
  LibDirCustom := False;
  LibDirPage := CreateInputDirPage(
    wpSelectDir,
    CustomMessage('LibPageTitle'),
    CustomMessage('LibPageSub'),
    CustomMessage('LibPageNote'),
    False,
    'SharpSplatStudio Library'
  );
  LibDirPage.Add('');
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = LibDirPage.ID) and (not LibDirCustom) then
    LibDirPage.Values[0] := ExpandConstant('{app}\library');
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = LibDirPage.ID then
  begin
    if Trim(LibDirPage.Values[0]) = '' then
      LibDirPage.Values[0] := ExpandConstant('{app}\library');
    LibDirCustom := CompareText(LibDirPage.Values[0], ExpandConstant('{app}\library')) <> 0;
  end;
end;

function GetLibraryDir(Param: String): String;
begin
  Result := Trim(LibDirPage.Values[0]);
  if Result = '' then
    Result := ExpandConstant('{app}\library');
end;
