@echo off
setlocal
set "QDRANT_STARTED_BY_SCRIPT="

where docker >nul 2>&1
if errorlevel 1 (
    echo Docker is not installed or not available on PATH.
    exit /b 1
)

powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:6333/' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 goto start_api

docker container inspect qdrant >nul 2>&1
if not errorlevel 1 (
    echo Starting existing Qdrant container...
    docker start qdrant >nul || goto startup_failed
    set "QDRANT_STARTED_BY_SCRIPT=1"
) else (
    echo Pulling Qdrant image...
    docker pull qdrant/qdrant:latest || exit /b 1
    echo Creating Qdrant container...
    docker run -d --name qdrant -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant:latest || exit /b 1
    set "QDRANT_STARTED_BY_SCRIPT=1"
)

echo Waiting for Qdrant...
for /l %%I in (1,1,30) do (
    powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:6333/' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
    if not errorlevel 1 goto start_api
    timeout /t 1 /nobreak >nul
)

echo Qdrant did not become available at http://127.0.0.1:6333.
goto startup_failed

:start_api
echo Qdrant is ready. Starting API...
uv run uvicorn app.main:app --reload
set "API_EXIT_CODE=%ERRORLEVEL%"
goto cleanup

:startup_failed
set "API_EXIT_CODE=1"

:cleanup
if defined QDRANT_STARTED_BY_SCRIPT (
    echo Stopping Qdrant started by this script...
    docker stop qdrant >nul 2>&1
)
exit /b %API_EXIT_CODE%
