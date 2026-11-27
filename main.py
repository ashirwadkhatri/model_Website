"""YouTube comment sentiment: paste a video link, get Positive / Neutral / Negative comments from your own model.

Filtering: this app only removes empty/short comments, non-Latin script and duplicates.
Hinglish (and anything else the model server decides to skip) is filtered by the trained
detector inside the model server, which returns "Neutral" with confidence 0.0.
"""
import math
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from preprocess import clean_text, non_latin_ratio, strip_emoji

load_dotenv()
YT_KEY = os.getenv("YOUTUBE_API_KEY", "")
MODEL_URL = os.getenv("SENTIMENT_API_URL", "http://127.0.0.1:8400").rstrip("/")
MODEL_KEY = os.getenv("SENTIMENT_API_KEY", "")

YT = "https://www.googleapis.com/youtube/v3"
MAX_PAGES_OLDEST = 30   # "oldest" has to read pages up to this cap (30 x 100 = 3000 comments)
CHUNK = 200             # texts per request to the model server (its limit is 500)
ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

app = FastAPI()


class Req(BaseModel):
    url: str
    order: str = "newest"   # newest | liked | oldest
    count: int = 750


def extract_video_id(text: str):
    text = text.strip()
    if ID_RE.match(text):
        return text
    if "://" not in text:
        text = "https://" + text
    u = urlparse(text)
    host = (u.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    host = host[2:] if host.startswith("m.") else host
    vid = None
    if host == "youtu.be":
        vid = u.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com"):
        if u.path == "/watch":
            vid = (parse_qs(u.query).get("v") or [None])[0]
        else:
            parts = [p for p in u.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
                vid = parts[1]
    return vid if vid and ID_RE.match(vid) else None


def yt_fail(resp: httpx.Response) -> HTTPException:
    reason = ""
    try:
        reason = resp.json()["error"]["errors"][0]["reason"]
    except Exception:
        pass
    known = {
        "commentsDisabled": (400, "Comments are turned off for this video."),
        "videoNotFound": (400, "Video not found. Check the link."),
        "quotaExceeded": (503, "The YouTube API daily quota is used up. It resets at midnight Pacific time."),
        "keyInvalid": (503, "The YouTube API key is invalid. Check YOUTUBE_API_KEY in .env."),
        "accessNotConfigured": (503, "Enable YouTube Data API v3 for this key in Google Cloud."),
        "forbidden": (400, "YouTube would not let us read this video’s comments."),
    }
    code, msg = known.get(reason, (502, f"YouTube API error (HTTP {resp.status_code}) {reason}".strip()))
    return HTTPException(code, msg)


async def yt_get(client: httpx.AsyncClient, path: str, **params):
    try:
        r = await client.get(f"{YT}/{path}", params={**params, "key": YT_KEY}, timeout=30)
    except httpx.HTTPError:
        raise HTTPException(503, "Could not reach YouTube. Check your internet connection.")
    if r.status_code != 200:
        raise yt_fail(r)
    return r.json()


async def fetch_comments(client, vid: str, order: str, count: int):
    """Return (comments, truncated). Newest-first for newest/oldest fetches, relevance order for liked."""
    yt_order = "relevance" if order == "liked" else "time"
    max_pages = MAX_PAGES_OLDEST if order == "oldest" else math.ceil(count / 100) + 1
    out, token, pages, more = [], None, 0, False
    while pages < max_pages:
        params = dict(part="snippet", videoId=vid, maxResults=100, order=yt_order, textFormat="plainText")
        if token:
            params["pageToken"] = token
        data = await yt_get(client, "commentThreads", **params)
        pages += 1
        for it in data.get("items", []):
            s = it["snippet"]["topLevelComment"]["snippet"]
            out.append({"text": s.get("textDisplay", ""), "author": s.get("authorDisplayName", ""),
                        "likes": s.get("likeCount", 0), "published": s.get("publishedAt", "")})
        token = data.get("nextPageToken")
        more = bool(token)
        if not token or (order != "oldest" and len(out) >= count):
            break
    if order == "oldest":
        return list(reversed(out)), more     # more=True -> video has more comments than the cap
    if order == "liked":
        out = out[:count]
        out.sort(key=lambda c: c["likes"], reverse=True)
        return out, False
    return out[:count], False


async def score(client, texts):
    headers = {"X-API-Key": MODEL_KEY} if MODEL_KEY else {}
    results = []
    for i in range(0, len(texts), CHUNK):
        try:
            r = await client.post(f"{MODEL_URL}/predict_batch", json={"texts": texts[i:i + CHUNK]},
                                  headers=headers, timeout=180)
        except httpx.HTTPError:
            raise HTTPException(503, f"Could not reach the sentiment model at {MODEL_URL}. Is the model server running?")
        if r.status_code == 401:
            raise HTTPException(503, "The sentiment model rejected the API key. SENTIMENT_API_KEY must match the model server’s key.")
        if r.status_code != 200:
            raise HTTPException(503, f"The sentiment model returned HTTP {r.status_code}.")
        results.extend(r.json()["results"])
    return results


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/analyze")
async def analyze(req: Req):
    if not YT_KEY:
        raise HTTPException(503, "YOUTUBE_API_KEY is not set in .env.")
    vid = extract_video_id(req.url)
    if not vid:
        raise HTTPException(400, "That doesn’t look like a YouTube video link.")
    if req.order not in ("newest", "liked", "oldest"):
        raise HTTPException(400, "order must be newest, liked or oldest.")
    count = max(50, min(req.count, 3000))

    async with httpx.AsyncClient() as client:
        info = await yt_get(client, "videos", part="snippet", id=vid)
        if not info.get("items"):
            raise HTTPException(400, "Video not found. Check the link.")
        title = info["items"][0]["snippet"]["title"]
        raw, truncated = await fetch_comments(client, vid, req.order, count)

        kept, skipped, seen = [], {}, set()
        for c in raw:
            cleaned = clean_text(c["text"])
            reason = None
            if len(cleaned) < 3:
                reason = "too_short"
            elif non_latin_ratio(cleaned) > 0.3:
                reason = "non_latin_script"
            elif cleaned.lower() in seen:
                reason = "duplicate"
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            seen.add(cleaned.lower())
            kept.append({**c, "cleaned": cleaned})

        results = await score(client, [c["cleaned"] for c in kept]) if kept else []

    pos, neu, neg = [], [], []
    for c, r in zip(kept, results):
        # Skipped comments (Hinglish etc.) come back with prob_positive = null, whatever their label is.
        if r.get("prob_positive") is None or r.get("label") not in ("Positive", "Neutral", "Negative"):
            skipped["model_filtered"] = skipped.get("model_filtered", 0) + 1
            continue
        item = {"text": strip_emoji(c["text"]), "author": c["author"], "likes": c["likes"],
                "published": c["published"], "confidence": r["confidence"]}
        {"Positive": pos, "Neutral": neu, "Negative": neg}[r["label"]].append(item)

    return {"video": {"id": vid, "title": title}, "order": req.order, "requested": count,
            "fetched": len(raw), "scored": len(pos) + len(neu) + len(neg), "skipped": skipped,
            "truncated": truncated, "positive": pos, "neutral": neu, "negative": neg}
