@echo off
rem Launches Tobor: builds whatever is missing or out of date, then opens it
rem in a window of its own, with the robots in data. This black window closes.
rem
rem   tobor.bat            start (rebuilds the web front end when it is missing
rem                        or older than its sources)
rem   tobor.bat rebuild    always rebuild the web front end first, then start
rem
rem What the window itself remembers, and its log.txt, are in .tobor.
setlocal
cd /d "%~dp0"
if not defined TOBOR_PORT set TOBOR_PORT=7717
set TOBOR=target\release\Tobor.exe

rem Open already? Then the program file can't be replaced; show that window.
rem Tobor holds open.lock while it runs, so nothing can be appended to it.
if exist ".tobor\open.lock" (
    2>nul ( >>".tobor\open.lock" (call ) ) || goto show
)

where cargo >nul 2>nul
if errorlevel 1 (
    echo Rust is not installed or not on PATH. Get it from https://rustup.rs
    goto fail
)

if /i "%~1"=="rebuild" goto build_web
if not exist "web\dist\index.html" goto build_web
rem Rebuild when any front-end source is newer than the built copy, so the
rem app never opens with an old look after the code has changed. (Single files
rem with Get-Item: -Recurse would look for their names in every folder.)
powershell -NoProfile -Command "$built = (Get-Item 'web\dist\index.html').LastWriteTimeUtc; $newer = @(Get-ChildItem 'web\src','web\licences' -Recurse -File) + @(Get-Item 'web\licences.mjs','web\index.html','web\package.json','web\package-lock.json','web\vite.config.ts','web\tsconfig.json','Cargo.lock') | Where-Object { $_.LastWriteTimeUtc -gt $built } | Select-Object -First 1; if ($newer) { exit 1 }"
if errorlevel 1 goto build_web
goto build_tobor

:build_web
where npm >nul 2>nul
if errorlevel 1 (
    echo Node.js is not installed or not on PATH. Get it from https://nodejs.org
    goto fail
)
echo Building the web front end...
if not exist "web\node_modules" (
    call npm --prefix web install
    if errorlevel 1 goto fail
)
call npm --prefix web run build
if errorlevel 1 goto fail

:build_tobor
echo Building Tobor...
cargo build --release -p tobor-app
if errorlevel 1 goto fail

:show
start "" "%TOBOR%" --folder .tobor --data-dir data --port %TOBOR_PORT%
exit /b

:fail
echo.
echo Tobor could not start.
pause
exit /b 1
