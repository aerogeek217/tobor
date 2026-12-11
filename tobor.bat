@echo off
rem Launches Tobor: builds whatever is missing, starts the server and opens
rem the browser.
rem
rem   tobor.bat            start (rebuilds the web front end when it is missing
rem                        or older than its sources)
rem   tobor.bat rebuild    always rebuild the web front end first, then start
setlocal
cd /d "%~dp0"
set PORT=7717
set URL=http://127.0.0.1:%PORT%

where cargo >nul 2>nul
if errorlevel 1 (
    echo Rust is not installed or not on PATH. Get it from https://rustup.rs
    goto fail
)

if /i "%~1"=="rebuild" goto build_web
if not exist "web\dist\index.html" goto build_web
rem Rebuild when any front-end source is newer than the built copy, so the
rem app never opens with an old look after the code has changed.
powershell -NoProfile -Command "$built = (Get-Item 'web\dist\index.html').LastWriteTimeUtc; $newer = Get-ChildItem 'web\src','web\index.html','web\package.json','web\vite.config.ts','web\tsconfig.json' -Recurse -File | Where-Object { $_.LastWriteTimeUtc -gt $built } | Select-Object -First 1; if ($newer) { exit 1 }"
if errorlevel 1 goto build_web
goto build_server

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

:build_server
echo Building the server...
cargo build --release -p tobor-server
if errorlevel 1 goto fail

rem Open the browser as soon as the server is listening.
start "" /b powershell -NoProfile -Command "for ($i = 0; $i -lt 120; $i++) { try { (New-Object Net.Sockets.TcpClient('127.0.0.1', %PORT%)).Close(); Start-Process '%URL%'; break } catch { Start-Sleep -Milliseconds 250 } }"

echo.
echo Tobor is running at %URL%
echo Close this window or press Ctrl+C to stop it.
echo.
target\release\tobor-server.exe --port %PORT%
if errorlevel 1 pause
exit /b

:fail
echo.
echo Tobor could not start.
pause
exit /b 1
