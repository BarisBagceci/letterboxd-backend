import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from core import (
    init_db, compute_all_missing_scores,
    _letterboxd_user_exists, _load_profile_from_db, get_user_profile,
    get_match_queue, record_decision, get_mutual_matches,
)
from auth import create_token, decode_token


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    compute_all_missing_scores()
    yield


app = FastAPI(title="Letterboxd Matchmaking API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer()

_jobs: dict[str, str] = {}
_jobs_lock = threading.Lock()


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    username = decode_token(credentials.credentials)
    if not username:
        raise HTTPException(status_code=401, detail="Gecersiz veya suresi dolmus token")
    return username


class LoginRequest(BaseModel):
    username: str


class DecideRequest(BaseModel):
    target: str
    decision: Literal["accept", "reject"]


def _scrape_job(username: str):
    import traceback
    try:
        print(f"[SCRAPE] {username} basliyor...")
        profile = get_user_profile(username)
        if profile:
            print(f"[SCRAPE] {username} tamamlandi: {len(profile['watched_films'])} film")
        else:
            print(f"[SCRAPE] {username} profil None döndü (Letterboxd bulunamadi?)")
        with _jobs_lock:
            _jobs[username] = "done"
    except Exception as e:
        print(f"[SCRAPE ERROR] {username}: {e}")
        traceback.print_exc()
        with _jobs_lock:
            _jobs[username] = "error"


@app.post("/login")
async def login(body: LoginRequest, background_tasks: BackgroundTasks):
    """
    Letterboxd kullanıcı adıyla giriş yapar.
    Yeni kullanıcıysa arka planda scraping başlatılır, JWT hemen döner.
    Flutter /me/status endpoint'ini polling ile kontrol eder.
    """
    username = body.username.strip().lower()
    if not username:
        raise HTTPException(status_code=400, detail="Kullanici adi bos olamaz")

    if not _letterboxd_user_exists(username):
        raise HTTPException(
            status_code=404,
            detail=f"Letterboxd'da '{username}' adli kullanici bulunamadi",
        )

    profile = _load_profile_from_db(username)
    needs_scrape = profile is None or len(profile["watched_films"]) == 0
    if needs_scrape:
        with _jobs_lock:
            already_running = _jobs.get(username) == "pending"
            if not already_running:
                _jobs[username] = "pending"
                background_tasks.add_task(_scrape_job, username)
        status = "pending"
    else:
        status = _jobs.get(username, "ready")

    return {"token": create_token(username), "status": status}


@app.get("/me/status")
async def me_status(username: str = Depends(get_current_user)):
    """Scraping durumu ve profil özeti. status: pending | ready | error"""
    profile = _load_profile_from_db(username)
    has_films = profile is not None and len(profile["watched_films"]) > 0
    job_status = "ready" if has_films else _jobs.get(username, "pending")
    return {
        "username":      username,
        "status":        job_status,
        "watched_count": len(profile["watched_films"]) if profile else 0,
        "liked_count":   len(profile["liked_films"])   if profile else 0,
    }


@app.get("/queue")
async def queue(limit: int = 100, username: str = Depends(get_current_user)):
    """En yüksek skorlu, henüz karar verilmemiş eşleşmeleri döner."""
    return {"matches": get_match_queue(username, limit=limit)}


@app.post("/decide")
async def decide(body: DecideRequest, username: str = Depends(get_current_user)):
    """Accept veya reject kararı kaydeder. Karşılıklı match varsa mutual_match: true döner."""
    result = record_decision(username, body.target, body.decision)
    if result.get("error"):
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@app.get("/matches")
async def matches(username: str = Depends(get_current_user)):
    """Karşılıklı accept verilen eşleşmeleri döner."""
    return {"matches": get_mutual_matches(username)}
