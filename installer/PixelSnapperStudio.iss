; Pixel Snapper Studio - Inno Setup 6 Installer Script
#define AppName "Pixel Snapper Studio"
#define AppVersion "1.2.0"
#define AppPublisher "Pixel Snapper"
#define AppExe "spritefusion-pixel-snapper-studio.exe"
#define CliExe "spritefusion-pixel-snapper.exe"

[Setup]
AppId={{8D6E4E1B-3B28-4B1C-9C64-A1F47E88B5D2}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
SetupIconFile=..\assets\app.ico
UninstallDisplayIcon={app}\{#AppExe}
OutputDir=..\dist
OutputBaseFilename=PixelSnapperStudio-Setup-{#AppVersion}
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes

[Languages]
Name: "portuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "Adicionar CLI 'spritefusion-pixel-snapper' ao PATH do usuário"; GroupDescription: "Ferramentas de Linha de Comando:"

[Files]
Source: "..\target\release\{#AppExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\{#CliExe}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\DirectML.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\models\*.onnx"; DestDir: "{app}\models"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
const
  EnvKey = 'Environment';

procedure AddAppToUserPath();
var
  OldPath, NewPath, AppDir: string;
begin
  AppDir := ExpandConstant('{app}');
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', OldPath) then
    OldPath := '';
  if Pos(';' + Uppercase(AppDir) + ';', ';' + Uppercase(OldPath) + ';') = 0 then
  begin
    if (OldPath <> '') and (Copy(OldPath, Length(OldPath), 1) <> ';') then
      NewPath := OldPath + ';' + AppDir
    else
      NewPath := OldPath + AppDir;
    RegWriteExpandStringValue(HKCU, EnvKey, 'Path', NewPath);
  end;
end;

procedure RemoveAppFromUserPath();
var
  OldPath, AppDir, Target: string;
  P: Integer;
begin
  AppDir := ExpandConstant('{app}');
  if not RegQueryStringValue(HKCU, EnvKey, 'Path', OldPath) then
    Exit;
  Target := AppDir;
  P := Pos(Uppercase(';' + Target), Uppercase(OldPath));
  if P > 0 then
    Delete(OldPath, P, Length(';' + Target))
  else
  begin
    P := Pos(Uppercase(Target + ';'), Uppercase(OldPath));
    if P > 0 then
      Delete(OldPath, P, Length(Target + ';'))
    else if Uppercase(OldPath) = Uppercase(Target) then
      OldPath := '';
  end;
  RegWriteExpandStringValue(HKCU, EnvKey, 'Path', OldPath);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    AddAppToUserPath();
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveAppFromUserPath();
end;
