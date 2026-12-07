import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

from access import DENIED_MESSAGE, BrowserAccess
from inference import process_image, IMAGE_EXTS
from config import (
    UPLOAD_DIR,
    PROCESSED_DIR,
    ANNOTATED_DIR,
    FAILED_DIR,
    POLL_INTERVAL,
    MAX_PROCESS_ATTEMPTS,
    MODEL_WEIGHTS,
    MODEL_CONF,
    MODEL_IOU,
    UPLOAD_TOKEN,
    UI_ALLOWED_ADDRESSES,
    WATCH_DIR,
)
import state
from routers import (upload, annotate, export, train, infer, config_help, thermal_view,
                     thermal_calibrate, client_update)

UPLOAD_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)
ANNOTATED_DIR.mkdir(exist_ok=True)
WATCH_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

_browser_access = BrowserAccess(UI_ALLOWED_ADDRESSES)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state._processed = state.load_processed_log()
    logging.info(f'Loaded {len(state._processed)} entries from processed log')
    if UPLOAD_TOKEN:
        logging.info('POST /upload requires a shared secret (UPLOAD_TOKEN is set)')
    else:
        logging.warning(
            'UPLOAD_TOKEN is not set — POST /upload accepts writes from anyone who can reach '
            'it. Safe only while this server has no public route; set UPLOAD_TOKEN before '
            'forwarding a public port or exposing a tunnel URL.'
        )
    logging.info(f'Browser routes answer only requests from {_browser_access.describe()} '
                 '(see access.py); /upload, /health, /config-help and /client-update/* are public')
    asyncio.create_task(watch_uploads())
    logging.info('Background upload watcher started')
    yield


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def restrict_browser_routes(request: Request, call_next):
    """Everything but the device-facing routes is reachable only from this host, i.e. through
    the SSH tunnel. Port 8000 is open to the internet for the field devices, and the browser
    routes have no login. See access.py for how "this host" is decided."""
    client_host = request.client.host if request.client else None
    if _browser_access.allows(request.url.path, client_host, request.headers):
        return await call_next(request)
    return PlainTextResponse(DENIED_MESSAGE, status_code=403)
app.include_router(upload.router)
app.include_router(annotate.router)
app.include_router(export.router)
app.include_router(train.router)
app.include_router(infer.router)
app.include_router(config_help.router)
app.include_router(thermal_view.router)
app.include_router(thermal_calibrate.router)
app.include_router(client_update.router)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/processing")
async def get_processing():
    return {"enabled": state.processing_enabled}


@app.post("/processing")
async def set_processing(enabled: bool):
    state.processing_enabled = enabled
    return {"enabled": state.processing_enabled}


async def _is_file_stable(path: Path, wait: float = 1.0) -> bool:
    try:
        size1 = path.stat().st_size
    except FileNotFoundError:
        return False
    await asyncio.sleep(wait)
    try:
        size2 = path.stat().st_size
    except FileNotFoundError:
        return False
    return size1 == size2


async def watch_uploads():
    logging.info('Starting uploads watcher')
    while True:
        try:
            if state.processing_enabled:
                files = sorted([
                    p for p in UPLOAD_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                ])
                for file_path in files:
                    if file_path.name in state._processed:
                        continue

                    fail_count = state._failed_counts.get(file_path.name, 0)
                    if fail_count >= MAX_PROCESS_ATTEMPTS:
                        FAILED_DIR.mkdir(exist_ok=True)
                        dest = FAILED_DIR / file_path.name
                        file_path.rename(dest)
                        logging.warning(
                            f"Moved permanently failed file to failed/: {file_path.name} "
                            f"({fail_count} attempts)"
                        )
                        del state._failed_counts[file_path.name]
                        continue

                    stable = await _is_file_stable(file_path)
                    if not stable:
                        logging.info(f'Skipping unstable file: {file_path.name}')
                        continue

                    logging.info(f'Processing {file_path.name}...')
                    try:
                        await asyncio.to_thread(process_image, str(file_path), weights=MODEL_WEIGHTS, project=str(PROCESSED_DIR), conf=MODEL_CONF, iou=MODEL_IOU)
                        state._failed_counts.pop(file_path.name, None)
                        state.record_processed(file_path.name)
                        logging.info(f'Recorded {file_path.name} in processed log')
                    except Exception:
                        logging.exception(f'Failed to process {file_path.name}')
                        state._failed_counts[file_path.name] = state._failed_counts.get(file_path.name, 0) + 1
        except Exception:
            logging.exception('Error while watching uploads')

        await asyncio.sleep(POLL_INTERVAL)
