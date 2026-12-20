; Cadence — per-user Windows Installer (Inno Setup 6)
; Builds dist\Cadence-Setup-v3.exe from the frozen dist\Cadence\* output.
; Installs only to {localappdata}\Programs\Cadence — NEVER touches
; %APPDATA%\Cadence\ (cadence.db, models, 48h history, dictionary, API keys),
; so an upgrade keeps every existing setting and the user's database.

#define MyAppName "Cadence"
#define MyAppVersion "3.0.0"
#define MyAppPublisher "Cadence"
#define MyAppExeName "Cadence.exe"
#define MyAppIcon "cadence\assets\cadence.ico"

[Setup]
AppId={{8B6E2C41-9F3A-4D27-BE18-5A0C7D3E1F42}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL=https://example.com/cadence
AppSupportURL=https://example.com/cadence
AppUpdatesURL=https://example.com/cadence
DefaultDirName={localappdata}\Programs\Cadence
DefaultGroupName={#MyAppName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
UninstallDisplayIcon={app}\{#MyAppExeName}
SetupIconFile={#MyAppIcon}
Compression=lzma2/max
SolidCompression=yes
OutputDir=dist
OutputBaseFilename=Cadence-Setup-v3
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Per-user install: no admin/UAC prompt for friends double-clicking this.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
DisableProgramGroupPage=yes
AllowNoIcons=yes
WizardStyle=modern
CreateAppDir=yes
VersionInfoCompany={#MyAppPublisher}
VersionInfoDescription={#MyAppName} Setup
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion={#MyAppVersion}
VersionInfoVersion={#MyAppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "launchapp"; Description: "Launch Cadence after installation"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
; Whole PyInstaller one-folder output, including Satoshi fonts, mascot ICO/PNG
; and the CPU onnxruntime. No user data is copied or modified.
Source: "dist\Cadence\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\cadence\assets\cadence.ico"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\cadence\assets\cadence.ico"; Tasks: desktopicon

[Run]
; Cadence.exe is built --windowed, so this launches with zero console window.
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent; Tasks: launchapp

; %APPDATA%\Cadence (cadence.db, models, dictionary, API keys) is deliberately
; never referenced here, so uninstall and upgrade both leave it untouched.
