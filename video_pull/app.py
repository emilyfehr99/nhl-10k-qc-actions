"""API to resolve shared links (e.g. share.google) and download embedded videos."""

import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
import yt_dlp
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

try:
    from yt_dlp.networking.impersonate import ImpersonateTarget

    IMPERSONATE = ImpersonateTarget("chrome")
except Exception:
    IMPERSONATE = None

_IMPERSONATE_READY: bool | None = None

app = FastAPI(title="video-pull-api")

DOWNLOAD_DIR = Path(__file__).parent / "downloads"
DOWNLOAD_DIR.mkdir(exist_ok=True)

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
HEADERS = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}

SKIP_HOSTS = {
    "google.com", "www.google.com", "share.google", "googletagmanager.com",
    "gstatic.com", "google-analytics.com", "schema.org", "w3.org",
}

_VIDEO_HOST_RE = re.compile(
    r"(dailymotion\.com|ok\.ru|rutube\.ru|vk\.com/video|streamable\.com|"
    r"dood|filemoon|voe\.|mixdrop|streamtape|player\.html\?video=)",
    re.I,
)

# short-TTL cache so repeated calls don't refetch the same listing page
_link_cache: dict[tuple[str, int], tuple[float, tuple[str, str, list[dict]]]] = {}
_page_cache: dict[str, tuple[float, dict[int, str]]] = {}
CACHE_TTL = 300


def fetch_html(url: str) -> tuple[str, str]:
    """Fetch a URL, following redirects. Returns (final_url, html).

    Retries once — upstream listing sites throttle under parallel CI load.
    """
    last: Exception | None = None
    for attempt in range(2):
        try:
            resp = httpx.get(url, headers=HEADERS, follow_redirects=True, timeout=45)
            resp.raise_for_status()
            return str(resp.url), resp.text
        except httpx.HTTPError as e:
            last = e
            if attempt == 0:
                time.sleep(2)
    raise HTTPException(status_code=502, detail=f"Failed to fetch {url}: {last}")


def page_title(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    t = soup.title.string if soup.title and soup.title.string else ""
    return t.strip()


def extract_links(html: str, base_url: str, scope=None) -> list[dict]:
    """Extract outbound content links (video pages) from a listing page.

    If `scope` (a BeautifulSoup tag) is given, only links inside it are
    considered — used to restrict to the main entries container and avoid
    sidebar/nav links that repeat on every page.
    """
    soup = scope if scope is not None else BeautifulSoup(html, "html.parser")
    links = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"].strip())
        parsed = urlparse(href)
        if parsed.scheme not in ("http", "https"):
            continue
        host = parsed.netloc.lower()
        if any(host == h or host.endswith("." + h) for h in SKIP_HOSTS):
            continue
        path = parsed.path.lower()
        if re.search(r"\.(css|js|png|jpe?g|webp|gif|svg|ico|xml|json)(\?|$)", path):
            continue
        # skip home/pagination/anchor-only links
        if path in ("", "/") or (parsed.query.startswith("page") and len(parsed.path) <= 1):
            continue
        title = a.get_text(" ", strip=True)[:200]
        if href in seen:
            # upgrade an empty title if a later anchor for the same URL has text
            if title:
                for l in links:
                    if l["url"] == href and not l["title"]:
                        l["title"] = title
                        break
            continue
        seen.add(href)
        links.append({"url": href, "title": title})
    return links


def extract_embeds(html: str, base_url: str) -> list[str]:
    """Extract embeddable video URLs (iframes, video/source tags, direct files)."""
    soup = BeautifulSoup(html, "html.parser")
    embeds = []
    for tag in soup.find_all(["iframe", "embed", "video", "source"]):
        src = tag.get("src") or tag.get("data-src")
        if not src:
            continue
        src = urljoin(base_url, src.strip())
        if src.startswith(("http://", "https://")) and src not in embeds:
            embeds.append(src)
    for m in re.finditer(r'https?://[^\s"\'<>]+\.(?:mp4|m3u8|webm|mov)(?:\?[^\s"\'<>]*)?', html):
        u = m.group(0)
        if u not in embeds:
            embeds.append(u)
    # "server" buttons: anchors pointing at video-host player pages
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"].strip())
        if href.startswith(("http://", "https://")) and _VIDEO_HOST_RE.search(href) and href not in embeds:
            embeds.append(href)
    return embeds


def prefer_content_links(links: list[dict]) -> list[dict]:
    """Prefer deep content-page links over short nav/category slugs."""
    deep = [
        l for l in links
        if len(urlparse(l["url"]).path.rstrip("/").rsplit("/", 1)[-1]) > 30
    ]
    return deep or links


def extract_pagination(html: str, base_url: str) -> tuple[dict[int, str], str | None]:
    """Map page numbers to absolute URLs; also return a URL template like '/?page{n}'."""
    pages = {}
    template = None
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        m = re.search(r"page(\d+)", a["href"])
        if m:
            n = int(m.group(1))
            pages[n] = urljoin(base_url, a["href"].strip())
            if template is None:
                template = re.sub(r"page\d+", "page{n}", a["href"].strip())
    return pages, template


def content_scope(html: str):
    """Return the main entries container if the page has one, else None."""
    soup = BeautifulSoup(html, "html.parser")
    return soup.find(id="allEntries")


def filter_links(links: list[dict], q: str | None) -> list[dict]:
    """Case-insensitive substring match on title + URL slug."""
    if not q:
        return links
    ql = q.lower()
    return [l for l in links if ql in (l["title"] + " " + l["url"]).lower()]


def listing_links(url: str, page: int = 1) -> tuple[str, str, list[dict], dict[int, str]]:
    """Fetch a listing page and return (final_url, title, content links, pagination).

    `page` selects which paginated listing page to read (1 = first).
    """
    key = (url, page)
    now = time.time()
    hit = _link_cache.get(key)
    if hit and now - hit[0] < CACHE_TTL:
        return hit[1]

    # pagination map + first page come from the listing's first page
    p_hit = _page_cache.get(url)
    if p_hit and now - p_hit[0] < CACHE_TTL:
        pages, template, first = p_hit[1]
    else:
        first_url, html0 = fetch_html(url)
        pages, template = extract_pagination(html0, first_url)
        first = (first_url, html0)
        _page_cache[url] = (now, (pages, template, first))

    if page > 1:
        target = pages.get(page)
        if target is None and template:
            target = urljoin(first[0], template.format(n=page))
        if target is None:
            raise HTTPException(
                status_code=400,
                detail=f"page {page} not available; listing has pages: {sorted(pages)}",
            )
        try:
            final_url, html = fetch_html(target)
        except HTTPException:
            raise HTTPException(status_code=404, detail=f"page {page} not found")
    else:
        final_url, html = first

    title = page_title(html)
    scope = content_scope(html)
    links = prefer_content_links(extract_links(html, final_url, scope=scope))
    if not links:
        links = prefer_content_links(extract_links(html, final_url))
    result = (final_url, title, links, pages)
    _link_cache[key] = (now, result)
    return result


def impersonate_target():
    """Return the Chrome impersonation target only when yt-dlp can use it.

    A curl_cffi release outside yt-dlp's supported range still imports, then
    every extract fails with "Impersonate target chrome is not available".
    """
    global _IMPERSONATE_READY
    if IMPERSONATE is None:
        return None
    if _IMPERSONATE_READY is None:
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "impersonate": IMPERSONATE}) as ydl:
                _IMPERSONATE_READY = bool(ydl._impersonate_target_available(IMPERSONATE))
        except Exception as exc:
            print(f"[video-pull] chrome impersonate unavailable: {exc}", flush=True)
            _IMPERSONATE_READY = False
        if not _IMPERSONATE_READY:
            print("[video-pull] chrome impersonate unavailable; extracting without it", flush=True)
    return IMPERSONATE if _IMPERSONATE_READY else None


def ydl_opts(**extra) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": 30,
    }
    target = impersonate_target()
    if target is not None:
        opts["impersonate"] = target
    opts.update(extra)
    return opts


def probe_video(url: str, retries: int = 2) -> dict | None:
    """Run yt-dlp metadata extraction on a URL. Returns None if not a video.

    ok.ru (and peers) rate-limit/throttle datacenter IPs intermittently —
    a single extract_info failure must not become a hard 404, so retry
    with backoff and surface upstream failures as 502 for known video hosts.
    """
    info = None
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with yt_dlp.YoutubeDL(ydl_opts(skip_download=True)) as ydl:
                info = ydl.extract_info(url, download=False)
            break
        except Exception as exc:
            last_exc = exc
            print(f"[probe_video] attempt {attempt + 1}/{retries} failed for {url[:80]}: {exc}", flush=True)
            if attempt + 1 < retries:
                time.sleep(3 * (attempt + 1))
    if not info:
        if last_exc is not None and _VIDEO_HOST_RE.search(url):
            raise HTTPException(
                status_code=502,
                detail=f"Upstream video extract failed for {url}: {last_exc}",
            )
        return None
    formats = [
        {
            "format_id": f.get("format_id"),
            "ext": f.get("ext"),
            "height": f.get("height"),
            "filesize": f.get("filesize") or f.get("filesize_approx"),
        }
        for f in info.get("formats", [])
        if f.get("vcodec") != "none"
    ]
    return {
        "title": info.get("title"),
        "duration": info.get("duration"),
        "webpage_url": info.get("webpage_url"),
        "id": info.get("id"),
        "thumbnail": info.get("thumbnail"),
        "formats": formats,
    }


def find_video_source(page_url: str) -> tuple[str, dict]:
    """Fetch a page, find its video, return (source_url, yt-dlp info).

    Embed links are probed before the page URL itself: scraping the page with
    yt-dlp's generic extractor can stall for ~60s on throttled hosts, while
    the iframe/anchor embeds resolve in seconds.
    """
    final_url, html = fetch_html(page_url)
    candidates = extract_embeds(html, final_url)
    candidates.sort(key=lambda u: 0 if _VIDEO_HOST_RE.search(u) else 1)
    for cand in candidates:
        info = probe_video(cand)
        if info:
            return cand, info
    info = probe_video(final_url)
    if info:
        return final_url, info
    raise HTTPException(status_code=404, detail="No downloadable video found on page")


def is_listing_url(url: str) -> bool:
    """True for share links and listing homes that are not themselves videos.

    yt-dlp's generic extractor follows share.google onto the hockeyreplays
    listing and can stall for a minute per attempt. A game page still has to
    be probed first: its sidebar links would otherwise steal index 0.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host == "share.google" or host.endswith(".share.google"):
        return True
    if host in {"hockeyreplays.com", "www.hockeyreplays.com"} and parsed.path.strip("/") == "":
        return True
    return False


def resolve_target(url: str, index: int = 0, page: int = 1, q: str | None = None) -> tuple[str, str, dict]:
    """Resolve any supported URL to (page_url, video_source, info).

    Order matters: a direct video/embed URL must win over listing detection,
    otherwise pages that merely contain links (e.g. related-video sidebars)
    would be misrouted. Share and listing URLs skip that probe: they are not
    videos, and the generic extract can stall past the planner timeout.
    """
    # 1) direct video / embed / media URL
    if not is_listing_url(url):
        info = probe_video(url)
        if info:
            return url, url, info

    # 2) listing / share page -> pick a link -> find its video
    final_url, _, all_links, _pages = listing_links(url, page)
    links = filter_links(all_links, q)
    if q and not links:
        raise HTTPException(status_code=404, detail=f"no links match q={q!r} on page {page}")
    if links:
        if index < 0 or index >= len(links):
            raise HTTPException(
                status_code=400,
                detail=f"index {index} out of range; {len(links)} links match",
            )
        page_url = links[index]["url"]
    else:
        page_url = final_url
    source, info = find_video_source(page_url)
    return page_url, source, info


def fmt_selector(quality: str) -> str:
    if quality == "best":
        return "bestvideo*+bestaudio/best[ext=mp4]/best"
    if quality.isdigit():
        h = int(quality)
        return f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best"
    return "bestvideo[height<=720]+bestaudio/best[height<=720]/best"


def download_video(video_url: str, out_dir: Path, quality: str) -> Path:
    outtmpl = str(out_dir / "%(title).80s-%(id)s.%(ext)s")
    opts = ydl_opts(
        format=fmt_selector(quality),
        outtmpl=outtmpl,
        merge_output_format="mp4",
        concurrent_fragment_downloads=10,
        ffmpeg_location="ffmpeg",
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video_url, download=True)
    if not info:
        raise HTTPException(status_code=500, detail="yt-dlp returned no info")
    downloads = info.get("requested_downloads") or []
    if downloads and downloads[0].get("filepath"):
        return Path(downloads[0]["filepath"])
    # fallback: newest media file in out_dir
    media = sorted(
        (p for p in out_dir.iterdir() if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if media:
        return media[0]
    raise HTTPException(status_code=500, detail="Downloaded file not found")


def select_media(video_url: str, quality: str) -> tuple[str, dict]:
    """Pick a direct media URL for ffmpeg clipping: prefer HLS, height <= quality."""
    opts = ydl_opts(skip_download=True)
    info = None
    for attempt in range(3):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(video_url, download=False)
            break
        except Exception as exc:
            print(f"[select_media] attempt {attempt + 1}/3 failed: {exc}", flush=True)
            if attempt + 1 < 3:
                time.sleep(5 * (attempt + 1))
    if not info:
        raise HTTPException(status_code=404, detail="No video info")
    formats = [f for f in (info.get("formats") or []) if f.get("url")]
    if not formats:
        raise HTTPException(status_code=404, detail="No direct media URL for clips")
    limit = int(quality) if quality.isdigit() else 10**9
    cands = [f for f in formats if (f.get("height") or 0) <= limit] or formats
    cands.sort(
        key=lambda f: (
            0 if f.get("protocol") == "m3u8_native" else 1,
            -(f.get("height") or 0),
            -(f.get("tbr") or 0),
        )
    )
    sel = cands[0]
    return sel["url"], sel.get("http_headers") or {}


def cut_clip(media_url: str, headers: dict, start: float, end: float | None, out_path: Path) -> None:
    """Cut [start, end) seconds via ffmpeg stream copy (keyframe-aligned, fast)."""
    hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start > 0:
        cmd += ["-ss", str(start)]
    if hdr:
        cmd += ["-headers", hdr]
    cmd += ["-i", media_url]
    if end is not None:
        cmd += ["-t", str(end - start)]
    cmd += ["-c", "copy", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise HTTPException(status_code=500, detail=f"ffmpeg clip failed: {proc.stderr[-500:]}")


def media_type_for(path: Path) -> str:
    return {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
    }.get(path.suffix.lower(), "application/octet-stream")


def timeline_pieces(durations: list[float], start: float, end: float | None) -> list[tuple[int, float, float]]:
    """Map [start, end) onto concatenated parts. Each item is (index, local_start, local_end)."""
    out = []
    cursor = 0.0
    start = float(start)
    for i, dur in enumerate(durations):
        dur = float(dur or 0)
        a, b = cursor, cursor + dur
        hi = b if end is None else float(end)
        if dur > 0 and b > start and a < hi:
            local_s = max(0.0, start - a)
            local_e = min(dur, hi - a)
            if local_e > local_s + 0.05:
                out.append((i, local_s, local_e))
        cursor = b
    return out


def concat_media(paths: list[Path], dest: Path) -> None:
    """Join clips in order. One clip is copied. Several are concatenated."""
    if not paths:
        raise HTTPException(status_code=500, detail="no clips to combine")
    if len(paths) == 1:
        if paths[0].resolve() != dest.resolve():
            shutil.copy(paths[0], dest)
        return
    lst = dest.with_suffix(".concat.txt")
    lines = []
    for p in paths:
        escaped = str(p.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    lst.write_text("\n".join(lines) + "\n")
    copy_cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dest)]
    proc = subprocess.run(copy_cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        if dest.exists():
            dest.unlink()
        enc_cmd = [
            "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
            "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-pix_fmt", "yuv420p", str(dest),
        ]
        proc = subprocess.run(enc_cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
            raise HTTPException(status_code=500, detail=f"ffmpeg concat failed: {proc.stderr[-500:]}")


def _frame_game_stats(media_url: str, headers: dict, t: float) -> tuple[float, float] | None:
    """(luma 0-255, low-saturation-bright fraction) for the frame at t seconds.

    One ffmpeg range request + single-frame decode at 160x90 — cheap enough
    to sample hundreds of points across a full game.
    """
    hdr = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.2f}"]
    if hdr:
        cmd += ["-headers", hdr]
    cmd += ["-i", media_url, "-frames:v", "1", "-vf", "scale=160:90",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:
        return None
    data = proc.stdout
    n = 160 * 90
    if proc.returncode != 0 or len(data) < n * 3:
        return None
    lum = 0
    white = 0
    for i in range(0, n * 3, 3):
        r, g, b = data[i], data[i + 1], data[i + 2]
        lum += (r * 299 + g * 587 + b * 114) // 1000
        mx = max(r, g, b)
        mn = min(r, g, b)
        if mx - mn < 60 and mx > 180:
            white += 1
    return lum / n, white / n


def live_spans(
    media_url: str,
    headers: dict,
    start: float,
    end: float,
    sample_s: float = 20.0,
    merge_gap: float = 90.0,
    pad: float = 20.0,
    workers: int = 8,
) -> list[list[float]]:
    """Broadcast-hockey 'live' intervals inside [start, end).

    Samples one frame every ~sample_s seconds via parallel ffmpeg range
    requests, classifies each as game-like (luma >= 90 and white fraction
    >= 0.10 — the same rule the QC brightness gate uses), then merges live
    samples into spans, bridging dead stretches shorter than merge_gap.
    Intermissions/pregame (minutes of dark or non-ice footage) drop out;
    brief dark camera dips inside play stay included.
    """
    from concurrent.futures import ThreadPoolExecutor

    span = max(1.0, end - start)
    n = max(1, int(span / sample_s))
    times = [start + (i + 0.5) * span / n for i in range(n)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        stats = list(ex.map(lambda t: _frame_game_stats(media_url, headers, t), times))
    live = [
        t for t, s in zip(times, stats)
        if s is not None and s[0] >= 90.0 and s[1] >= 0.10
    ]
    if not live:
        return []
    groups = [[live[0]]]
    for t in live[1:]:
        if t - groups[-1][-1] <= sample_s + merge_gap:
            groups[-1].append(t)
        else:
            groups.append([t])
    out = []
    for g in groups:
        a = max(start, g[0] - pad)
        b = min(end, g[-1] + pad)
        if b - a > 5.0:
            out.append([round(a, 2), round(b, 2)])
    return out


def sibling_parts(page_url: str, source: str, info: dict) -> list[dict]:
    """Clips that form one game, in play order.

    A single video of about 70 minutes or more is already the full game.
    Shorter pieces (periods, parts) are combined.
    """
    primary = {
        "source": source,
        "duration": float(info.get("duration") or 0),
        "id": str(info.get("id") or ""),
        "title": info.get("title") or "",
    }
    if primary["duration"] >= 70 * 60:
        return [primary]
    entries = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts(skip_download=True, noplaylist=False)) as ydl:
            raw = ydl.extract_info(page_url, download=False)
        for e in (raw or {}).get("entries") or []:
            if not e:
                continue
            src = e.get("webpage_url") or e.get("url")
            if not src:
                continue
            entries.append({
                "source": src,
                "duration": float(e.get("duration") or 0),
                "id": str(e.get("id") or ""),
                "title": e.get("title") or "",
            })
    except Exception:
        entries = []
    if len(entries) > 1:
        return entries
    try:
        final_url, html = fetch_html(page_url)
    except HTTPException:
        return [primary]
    seen = {primary["id"]} if primary["id"] else set()
    parts = [primary] if primary["duration"] > 0 else []
    for cand in extract_embeds(html, final_url):
        if cand.rstrip("/") == str(source).rstrip("/"):
            continue
        got = probe_video(cand)
        if not got or not got.get("duration"):
            continue
        vid = str(got.get("id") or "")
        if vid and vid in seen:
            continue
        if vid:
            seen.add(vid)
        parts.append({
            "source": cand,
            "duration": float(got.get("duration") or 0),
            "id": vid,
            "title": got.get("title") or "",
        })
    return parts or [primary]


def display_name(info: dict, page_url: str) -> tuple[str, str]:
    title = (info.get("title") or "").strip()
    if not title or title == ".":
        title = urlparse(page_url).path.strip("/").rsplit("/", 1)[-1].replace("-", " ")
    safe = re.sub(r"[^\w\-.]+", "_", title)[:80] or "video"
    return safe, str(info.get("id") or "video")


@app.get("/")
def root():
    return {
        "service": "video-pull-api",
        "endpoints": {
            "/links?url=...&page=N&q=...": "list video pages on a listing/share page (paginated, filterable)",
            "/probe?url=...&index=N&page=N&q=...": "video metadata, no download",
            "/download?url=...&index=N&page=N&q=...&quality=720&start=S&end=E": "download full video or clip [start,end)s",
            "/download?...&live_only=1": "clip containing only broadcast-hockey live spans (drops intermissions/pregame)",
            "/live_map?url=...&start=S&end=E": "live/dead interval map without downloading",
        },
    }


@app.get("/links")
def links(
    url: str = Query(..., description="share.google or listing page URL"),
    page: int = Query(1, ge=1, description="listing page number (1 = latest)"),
    q: str | None = Query(None, description="case-insensitive text filter on title/URL"),
):
    final_url, title, items, pages = listing_links(url, page)
    matched = filter_links(items, q)
    return {
        "source": final_url,
        "title": title,
        "page": page,
        "pages_available": sorted(pages) if pages else [],
        "count": len(matched),
        "links": matched,
    }


@app.get("/probe")
def probe(
    url: str = Query(..., description="video page, embed, media URL, or listing page"),
    index: int = Query(0, description="which link to pick when url is a listing page"),
    page: int = Query(1, ge=1, description="listing page number"),
    q: str | None = Query(None, description="case-insensitive text filter on title/URL"),
):
    page_url, source, info = resolve_target(url, index, page, q)
    parts = sibling_parts(page_url, source, info)
    total = sum(float(p.get("duration") or 0) for p in parts)
    return {
        "page_url": page_url,
        "video_source": source,
        **info,
        "duration": total or info.get("duration"),
        "parts": [{"id": p.get("id"), "duration": p.get("duration"), "title": p.get("title")} for p in parts],
    }


@app.get("/live_map")
def live_map(
    url: str = Query(..., description="video page, embed, media URL, or listing page"),
    index: int = Query(0, description="which link to pick when url is a listing page"),
    page: int = Query(1, ge=1, description="listing page number"),
    q: str | None = Query(None, description="case-insensitive text filter on title/URL"),
    start: float | None = Query(None, ge=0, description="map start seconds (default 0)"),
    end: float | None = Query(None, description="map end seconds (default EOF)"),
    sample_s: float = Query(20.0, gt=1.0, description="seconds between luma/ice samples"),
):
    """Return the broadcast-hockey 'live' intervals for a video — the same
    classification /download?live_only=1 uses to cut dead time (intermissions,
    pregames, studio segments). Multi-part games map each part on its own
    local timeline; concatenate part durations to recover global time."""
    page_url, source, info = resolve_target(url, index, page, q)
    parts = sibling_parts(page_url, source, info)
    out = []
    cursor = 0.0
    g_start = start or 0.0
    g_end = end if end is not None else float("inf")
    for p in parts:
        dur = float(p.get("duration") or info.get("duration") or 0)
        # intersect requested global [g_start, g_end) with this part's span
        a = max(0.0, g_start - cursor)
        b = min(dur, g_end - cursor)
        intervals = []
        error = None
        if b > a:
            try:
                media_url, headers = select_media(p["source"], "best")
                intervals = live_spans(media_url, headers, a, b, sample_s=sample_s)
            except Exception as exc:
                error = str(exc)[:200]
        out.append({
            "part": p.get("title") or p.get("id"),
            "offset": cursor,
            "duration": dur,
            "range": [round(a, 2), round(b, 2)],
            "intervals": intervals,
            **({"error": error} if error else {}),
        })
        cursor += dur
    return {"page_url": page_url, "video_source": source, "parts": out}


@app.get("/download")
def download(
    url: str = Query(..., description="share/listing URL, video page, embed, or media URL"),
    index: int = Query(0, description="which link to pick when url is a listing page"),
    page: int = Query(1, ge=1, description="listing page number (higher = older games)"),
    q: str | None = Query(None, description="case-insensitive text filter, e.g. q=maple+leafs"),
    quality: str = Query("720", description="max height (e.g. 480, 720) or 'best'"),
    start: float | None = Query(None, ge=0, description="clip start seconds (optional)"),
    end: float | None = Query(None, description="clip end seconds (optional; omit for EOF)"),
    live_only: bool = Query(False, description="cut only broadcast-hockey 'live' spans (drops intermissions/pregame/non-game footage)"),
):
    page_url, source, info = resolve_target(url, index, page, q)
    parts = sibling_parts(page_url, source, info)
    safe, vid_id = display_name(info, page_url)
    out_dir = DOWNLOAD_DIR / safe
    out_dir.mkdir(exist_ok=True)

    if len(parts) <= 1 and start is None and end is None and not live_only:
        path = download_video(source, out_dir, quality)
        final = out_dir / f"{safe}-{vid_id}{path.suffix}"
        if path != final:
            path.rename(final)
            path = final
        return FileResponse(path, filename=path.name, media_type=media_type_for(path))

    if len(parts) <= 1:
        s = start or 0.0
        dur = float(info.get("duration") or 0)
        e = end if end is not None else (dur or None)
        if e is not None and e <= s:
            raise HTTPException(status_code=400, detail="end must be greater than start")
        media_url, headers = select_media(source, quality)
        if live_only:
            if not e:
                raise HTTPException(status_code=400, detail="live_only needs a known duration")
            spans_live = live_spans(media_url, headers, s, e)
            if not spans_live:
                raise HTTPException(status_code=422, detail="no live (game-like) segments in range")
            name = f"{safe}-{vid_id}-live-{int(s)}-{int(e)}.mp4"
            out_path = out_dir / name
            work = out_dir / "live_parts"
            work.mkdir(exist_ok=True)
            pieces = []
            for i, (a, b) in enumerate(spans_live):
                piece = work / f"live{i}.mp4"
                cut_clip(media_url, headers, a, b, piece)
                pieces.append(piece)
            concat_media(pieces, out_path)
            return FileResponse(out_path, filename=name, media_type="video/mp4")
        name = f"{safe}-{vid_id}-clip-{int(s)}-{int(e) if e is not None else 'eof'}.mp4"
        out_path = out_dir / name
        cut_clip(media_url, headers, s, e, out_path)
        return FileResponse(out_path, filename=name, media_type="video/mp4")

    s = start or 0.0
    e = end
    if e is not None and e <= s:
        raise HTTPException(status_code=400, detail="end must be greater than start")
    spans = timeline_pieces([float(p.get("duration") or 0) for p in parts], s, None if end is None and start is None else e)
    if start is None and end is None:
        spans = [(i, 0.0, float(p.get("duration") or 0)) for i, p in enumerate(parts)]
    if not spans:
        raise HTTPException(status_code=400, detail="clip is outside the video")
    work = out_dir / "parts"
    work.mkdir(exist_ok=True)
    # (media_url, headers, local_start, local_end) cut jobs in play order
    jobs: list[tuple[str, dict, float, float]] = []
    for i, local_s, local_e in spans:
        if start is None and end is None and not live_only:
            # full-part download path handled below via download_video
            jobs.append(("", {}, local_s, local_e))
            continue
        media_url, headers = select_media(parts[i]["source"], quality)
        if live_only:
            subs = live_spans(media_url, headers, local_s, local_e)
            for a, b in subs:
                jobs.append((media_url, headers, a, b))
        else:
            jobs.append((media_url, headers, local_s, local_e))
    if live_only and not jobs:
        raise HTTPException(status_code=422, detail="no live (game-like) segments in range")
    pieces = []
    for n, (media_url, headers, local_s, local_e) in enumerate(jobs):
        piece = work / f"part{n}.mp4"
        if not media_url:
            got = download_video(parts[spans[n][0]]["source"], work / f"full{n}", quality)
            if got.resolve() != piece.resolve():
                shutil.copy(got, piece)
        else:
            cut_clip(media_url, headers, local_s, local_e, piece)
        pieces.append(piece)
    if start is None and end is None and not live_only:
        name = f"{safe}-{vid_id}.mp4"
    elif live_only:
        name = f"{safe}-{vid_id}-live-{int(s)}-{int(e) if e is not None else 'eof'}.mp4"
    else:
        name = f"{safe}-{vid_id}-clip-{int(s)}-{int(e) if e is not None else 'eof'}.mp4"
    out_path = out_dir / name
    concat_media(pieces, out_path)
    return FileResponse(out_path, filename=name, media_type="video/mp4")
