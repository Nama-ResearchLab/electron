; electron NSIS Installer (Windows x86_64)
; Build with: makensis /DVERSION=0.1.0 /DDIST_DIR=..\..\dist\windows-x86_64 packaging\nsis\electron.nsi

!include "MUI2.nsh"
!include "x64.nsh"

!ifndef VERSION
  !define VERSION "0.1.2"
!endif
!ifndef DIST_DIR
  !define DIST_DIR "..\..\target\release"
!endif

!define APP_NAME "electron"
!define PUBLISHER "Nama Research Lab"
!define WEBSITE "https://nama-researchlab.github.io/electron/"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\electron"
!define ENV_KEY "Environment"

Name "${APP_NAME} v${VERSION}"
OutFile "electron-v${VERSION}-windows-x86_64-setup.exe"
InstallDir "$LOCALAPPDATA\Programs\electron"
InstallDirRegKey HKCU "Software\electron" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
Unicode True

!define MUI_ICON "..\..\assets\electron.ico"
!define MUI_UNICON "..\..\assets\electron.ico"
!define MUI_ABORTWARNING

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\..\LICENSE"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "electron Core Binaries (Required)" SecCore
  SectionIn RO
  SetOutPath "$INSTDIR\bin"
  File "${DIST_DIR}\electron.exe"
  File "${DIST_DIR}\electron-serve.exe"
  File "${DIST_DIR}\electron-bench.exe"

  SetOutPath "$INSTDIR"
  File "..\..\LICENSE"
  File "..\..\README.md"
  File "..\..\assets\electron.ico"

  ; Write Start Menu shortcuts
  CreateDirectory "$SMPROGRAMS\electron"
  CreateShortcut "$SMPROGRAMS\electron\electron CLI.lnk" "$SYSDIR\cmd.exe" '/k "$INSTDIR\bin\electron.exe" --help' "$INSTDIR\electron.ico"
  CreateShortcut "$SMPROGRAMS\electron\electron Site.lnk" "${WEBSITE}" "" "$INSTDIR\electron.ico"
  CreateShortcut "$SMPROGRAMS\electron\Uninstall electron.lnk" "$INSTDIR\Uninstall.exe"

  ; Registry + Add/Remove Programs
  WriteRegStr HKCU "Software\electron" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\electron" "Version" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APP_NAME} (pure rust cpu inference)"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "${PUBLISHER}"
  WriteRegStr HKCU "${UNINST_KEY}" "URLInfoAbout" "${WEBSITE}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\electron.ico"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1

  WriteUninstaller "$INSTDIR\Uninstall.exe"
SectionEnd

Section "Add electron to User PATH" SecPath
  nsExec::ExecToStack 'powershell -NoProfile -Command "$$p=[Environment]::GetEnvironmentVariable(\"Path\",\"User\"); if(-not $$p){$$p=\"\"}; $$parts=$$p -split \";\" | Where-Object {$$_ -and $$_ -ne \"$INSTDIR\bin\"}; [Environment]::SetEnvironmentVariable(\"Path\",(($$parts+\"$INSTDIR\bin\") -join \";\"),\"User\")"'
  Pop $0
  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=3000
SectionEnd

Section "Background Git Release Update Listener" SecWatch
  nsExec::ExecToStack 'schtasks /Create /F /SC ONLOGON /TN "ElectronUpdateListener" /TR "\"$INSTDIR\bin\electron.exe\" update --watch --apply --interval 3600" /RL LIMITED'
  Pop $0
SectionEnd

LangString DESC_SecCore ${LANG_ENGLISH} "Installs electron.exe, electron-serve.exe, and electron-bench.exe."
LangString DESC_SecPath ${LANG_ENGLISH} "Adds electron binaries to your user PATH so you can run electron from any terminal."
LangString DESC_SecWatch ${LANG_ENGLISH} "Registers a lightweight background listener (ElectronUpdateListener) that checks Nama-ResearchLab/electron for new releases and pulls updates."

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} $(DESC_SecCore)
  !insertmacro MUI_DESCRIPTION_TEXT ${SecPath} $(DESC_SecPath)
  !insertmacro MUI_DESCRIPTION_TEXT ${SecWatch} $(DESC_SecWatch)
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  nsExec::ExecToStack 'schtasks /Delete /F /TN "ElectronUpdateListener"'
  Pop $0

  nsExec::ExecToStack 'powershell -NoProfile -Command "$$p=[Environment]::GetEnvironmentVariable(\"Path\",\"User\"); if($$p){$$parts=$$p -split \";\" | Where-Object {$$_ -and $$_ -ne \"$INSTDIR\bin\"}; [Environment]::SetEnvironmentVariable(\"Path\",($$parts -join \";\"),\"User\")}"'
  Pop $0
  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=3000

  Delete "$SMPROGRAMS\electron\electron CLI.lnk"
  Delete "$SMPROGRAMS\electron\electron Site.lnk"
  Delete "$SMPROGRAMS\electron\Uninstall electron.lnk"
  RMDir "$SMPROGRAMS\electron"

  Delete "$INSTDIR\bin\electron.exe"
  Delete "$INSTDIR\bin\electron.exe.old"
  Delete "$INSTDIR\bin\electron-serve.exe"
  Delete "$INSTDIR\bin\electron-serve.exe.old"
  Delete "$INSTDIR\bin\electron-bench.exe"
  Delete "$INSTDIR\bin\electron-bench.exe.old"
  RMDir "$INSTDIR\bin"

  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\electron.ico"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "Software\electron"
  DeleteRegKey HKCU "${UNINST_KEY}"
SectionEnd
