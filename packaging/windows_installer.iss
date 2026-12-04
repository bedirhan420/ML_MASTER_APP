; Inno Setup betiği. build_windows.ps1 tarafından çağrılır.
#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif

[Setup]
AppId={{6F1C2E7A-4B8D-4C1E-9A57-2D3E8B1F0A42}
AppName=ML Master
AppVersion={#AppVersion}
AppPublisher=ML Master
DefaultDirName={autopf}\ML Master
DefaultGroupName=ML Master
DisableProgramGroupPage=yes
; Yönetici izni gerektirmeden kullanıcı klasörüne kurulabilsin
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=ML-Master-{#AppVersion}-Windows-Setup
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\ML Master.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\ML Master\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\ML Master"; Filename: "{app}\ML Master.exe"
Name: "{group}\{cm:UninstallProgram,ML Master}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\ML Master"; Filename: "{app}\ML Master.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ML Master.exe"; Description: "{cm:LaunchProgram,ML Master}"; Flags: nowait postinstall skipifsilent
