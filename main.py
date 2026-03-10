import asyncio
import glob
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Optional

import yt_dlp
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Windows: use ProactorEventLoop so subprocesses (ffmpeg) work in threads
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

FORMAT_MAP: Dict[str, str] = {
    "360p": "bestvideo[height<=360][ext=mp4]+bestaudio[ext=m4a]/best[height<=360][ext=mp4]/best[height<=360]",
    "720p": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
    "1080p": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best[height<=1080]",
    "mp3": "bestaudio/best",
}

# ---------------------------------------------------------------------------
# Task state
# ---------------------------------------------------------------------------
@dataclass
class TaskState:
    status: str = "pending"  # pending | downloading | processing | done | error
    percent: float = 0.0
    speed: Optional[str] = None
    eta: Optional[str] = None
    filename: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)


tasks: Dict[str, TaskState] = {}
tasks_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=4)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="YouTube Downloader")


@app.on_event("startup")
async def startup_cleanup() -> None:
    """Remove stale download files from a previous server session."""
    cutoff = time.time() - 3600  # 1 hour
    for fname in os.listdir(DOWNLOAD_DIR):
        fpath = os.path.join(DOWNLOAD_DIR, fname)
        try:
            if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                os.remove(fpath)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------
class InfoRequest(BaseModel):
    url: str


class DownloadRequest(BaseModel):
    url: str
    format_key: str  # one of: 360p | 720p | 1080p | mp3


# ---------------------------------------------------------------------------
# Helper: fetch video info (runs in thread)
# ---------------------------------------------------------------------------
def _fetch_info(url: str) -> dict:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    formats = info.get("formats", [])
    available_heights = {f.get("height") for f in formats if f.get("height")}

    format_options = []
    for height, key, label in [(360, "360p", "MP4 360p"), (720, "720p", "MP4 720p"), (1080, "1080p", "MP4 1080p")]:
        if any(h and h <= height for h in available_heights):
            format_options.append({"key": key, "label": label})
    format_options.append({"key": "mp3", "label": "MP3 (Audio Only)"})

    return {
        "title": info.get("title", "Unknown"),
        "thumbnail": info.get("thumbnail", ""),
        "duration": info.get("duration"),
        "formats": format_options,
    }


# ---------------------------------------------------------------------------
# Helper: progress hooks (run in thread via yt-dlp callbacks)
# ---------------------------------------------------------------------------
def _make_progress_hook(task_id: str):
    def hook(d: dict) -> None:
        with tasks_lock:
            task = tasks.get(task_id)
            if task is None:
                return

            if d["status"] == "downloading":
                downloaded = d.get("downloaded_bytes") or 0
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                task.percent = (downloaded / total * 100) if total else 0.0

                speed = d.get("speed")
                if speed:
                    task.speed = (
                        f"{speed / 1_048_576:.2f} MiB/s"
                        if speed > 1_048_576
                        else f"{speed / 1024:.1f} KiB/s"
                    )
                else:
                    task.speed = None

                eta = d.get("eta")
                if eta is not None:
                    m, s = divmod(int(eta), 60)
                    task.eta = f"{m:02d}:{s:02d}"
                else:
                    task.eta = None

    return hook


def _make_postprocessor_hook(task_id: str):
    def hook(d: dict) -> None:
        with tasks_lock:
            task = tasks.get(task_id)
            if task and d["status"] in ("started", "processing"):
                task.status = "processing"

    return hook


# ---------------------------------------------------------------------------
# Helper: run download (runs in thread pool)
# ---------------------------------------------------------------------------
def _run_download(task_id: str, url: str, format_key: str) -> None:
    outtmpl = os.path.join(DOWNLOAD_DIR, f"{task_id}.%(ext)s")
    is_mp3 = format_key == "mp3"

    ydl_opts: dict = {
        "format": FORMAT_MAP[format_key],
        "outtmpl": outtmpl,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_make_progress_hook(task_id)],
        "postprocessor_hooks": [_make_postprocessor_hook(task_id)],
    }

    if is_mp3:
        ydl_opts["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ]

    try:
        with tasks_lock:
            tasks[task_id].status = "downloading"

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        # Discover the actual output file (extension resolved by yt-dlp)
        pattern = os.path.join(DOWNLOAD_DIR, f"{task_id}.*")
        matches = [f for f in glob.glob(pattern) if os.path.isfile(f)]

        with tasks_lock:
            if matches:
                tasks[task_id].filename = matches[0]
                tasks[task_id].status = "done"
                tasks[task_id].percent = 100.0
                tasks[task_id].speed = None
                tasks[task_id].eta = None
            else:
                tasks[task_id].status = "error"
                tasks[task_id].error = "Output file not found after download."

    except Exception as exc:
        err_msg = str(exc)
        if "ffmpeg" in err_msg.lower():
            err_msg = (
                "FFmpeg is required for this format but was not found. "
                "Please install FFmpeg and add it to your system PATH, then restart the server."
            )
        with tasks_lock:
            if task_id in tasks:
                tasks[task_id].status = "error"
                tasks[task_id].error = err_msg


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.post("/api/info")
async def get_info(req: InfoRequest) -> dict:
    loop = asyncio.get_event_loop()
    try:
        info = await loop.run_in_executor(executor, _fetch_info, req.url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return info


@app.post("/api/download")
async def start_download(req: DownloadRequest) -> dict:
    if req.format_key not in FORMAT_MAP:
        raise HTTPException(status_code=400, detail="Invalid format_key")

    # Sweep stale tasks (older than 30 minutes)
    cutoff = time.time() - 1800
    with tasks_lock:
        stale = [tid for tid, t in tasks.items() if t.created_at < cutoff]
        for tid in stale:
            tasks.pop(tid, None)

    task_id = str(uuid.uuid4())
    with tasks_lock:
        tasks[task_id] = TaskState()

    loop = asyncio.get_event_loop()
    loop.run_in_executor(executor, _run_download, task_id, req.url, req.format_key)

    return {"task_id": task_id}


@app.get("/api/progress/{task_id}")
async def progress_stream(task_id: str) -> StreamingResponse:
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")

    async def event_generator():
        while True:
            with tasks_lock:
                task = tasks.get(task_id)

            if task is None:
                yield f"data: {json.dumps({'status': 'error', 'error': 'Task not found'})}\n\n"
                break

            payload = {
                "status": task.status,
                "percent": round(task.percent, 1),
                "speed": task.speed,
                "eta": task.eta,
                "error": task.error,
            }
            yield f"data: {json.dumps(payload)}\n\n"

            if task.status in ("done", "error"):
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/file/{task_id}")
async def serve_file(task_id: str, background_tasks: BackgroundTasks) -> FileResponse:
    with tasks_lock:
        task = tasks.get(task_id)

    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if task.status != "done":
        raise HTTPException(status_code=400, detail=f"Task not ready: {task.status}")
    if not task.filename or not os.path.isfile(task.filename):
        raise HTTPException(status_code=404, detail="File not found on server")

    filepath = task.filename
    ext = os.path.splitext(filepath)[1].lower()
    media_type_map = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
    }
    media_type = media_type_map.get(ext, "application/octet-stream")
    download_name = os.path.basename(filepath)

    def cleanup() -> None:
        try:
            os.remove(filepath)
        except OSError:
            pass
        with tasks_lock:
            tasks.pop(task_id, None)

    background_tasks.add_task(cleanup)

    return FileResponse(
        path=filepath,
        media_type=media_type,
        filename=download_name,
    )


# ---------------------------------------------------------------------------
# Static files + root
# ---------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root() -> FileResponse:
    return FileResponse("static/index.html")
