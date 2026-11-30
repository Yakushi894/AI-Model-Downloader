#!/usr/bin/env python3
"""AI-Model-Downloader: Synology向け モデルDLコンテナ.

- WebGUIでURLを貼るだけ。DLはサーバ側スレッドで実行するので
  ブラウザ/セッションを閉じても続行する。
- 管理・一時キャッシュ(.part)は /work、完成ファイルは /downloads へ。
- 標準ライブラリのみで動作(軽量)。
"""
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WORK_DIR = os.environ.get("WORK_DIR", "/work")
DL_DIR = os.environ.get("DOWNLOAD_DIR", "/downloads")
CACHE_DIR = os.path.join(WORK_DIR, "cache")
DB_PATH = os.path.join(WORK_DIR, "downloads.db")
SETTINGS_PATH = os.path.join(WORK_DIR, "settings.json")
PORT = int(os.environ.get("PORT", "8080"))
CHUNK = 256 * 1024
UA = "ai-model-downloader/1.0 (+https://github.com/Yakushi894/AI-Model-Downloader)"

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(DL_DIR, exist_ok=True)

_db_lock = threading.Lock()
_speed = {}          # job_id -> deque[(ts, downloaded)]
_speed_lock = threading.Lock()
_controls = {}       # job_id -> "pause" | "cancel"
_controls_lock = threading.Lock()


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS jobs(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                relpath TEXT NOT NULL,
                subdir TEXT DEFAULT '',
                total INTEGER,
                downloaded INTEGER DEFAULT 0,
                status TEXT DEFAULT 'queued',
                error TEXT DEFAULT '',
                created_at REAL, updated_at REAL
            )""")
        # 再起動時: downloading のまま死んだジョブは queued に戻して再開する
        con.execute("UPDATE jobs SET status='queued' WHERE status='downloading'")


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            s = json.load(f)
    except Exception:
        s = {}
    s.setdefault("hf_token", "")
    s.setdefault("max_concurrent", 2)
    s.setdefault("max_speed_mbps", 0)        # 0 = 無制限
    s.setdefault("schedule_enabled", False)
    s.setdefault("schedule_start", "01:00")
    s.setdefault("schedule_end", "06:00")
    s.setdefault("schedule_days", [0, 1, 2, 3, 4, 5, 6])  # 月=0 … 日=6
    return s


def _hhmm(v):
    try:
        h, m = str(v).split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return 0


def allowed_now(now=None):
    """スケジュール内かどうか。日をまたぐ時間帯(例 23:00-06:00)にも対応。
    またぐ場合、終了側の早朝は『前日が対象曜日』として判定する。"""
    s = load_settings()
    if not s.get("schedule_enabled"):
        return True
    import datetime
    now = now or datetime.datetime.now()
    days = set(int(d) for d in s.get("schedule_days", []))
    start, end = _hhmm(s["schedule_start"]), _hhmm(s["schedule_end"])
    t = now.hour * 60 + now.minute
    if start == end:
        return now.weekday() in days
    if start < end:
        return now.weekday() in days and start <= t < end
    # 日をまたぐ
    if t >= start:
        return now.weekday() in days
    if t < end:
        return (now.weekday() - 1) % 7 in days
    return False


class _Limiter:
    """全体の最大速度制限(トークンバケット、全ジョブ合算)。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.tokens = 0.0
        self.last = time.monotonic()

    def consume(self, n):
        rate = float(load_settings().get("max_speed_mbps", 0) or 0) * 1024 * 1024
        if rate <= 0:
            return
        with self.lock:
            now = time.monotonic()
            self.tokens = min(rate, self.tokens + (now - self.last) * rate)
            self.last = now
            self.tokens -= n  # 不足分はマイナス(借金)として保持し、その分待つ
            wait = -self.tokens / rate if self.tokens < 0 else 0.0
        if wait > 0:
            time.sleep(wait)


_LIMITER = _Limiter()


def save_settings(s):
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f)
    os.replace(tmp, SETTINGS_PATH)


def set_control(job_id, action):
    with _controls_lock:
        _controls[job_id] = action


def get_control(job_id):
    with _controls_lock:
        return _controls.get(job_id)


def clear_control(job_id):
    with _controls_lock:
        _controls.pop(job_id, None)


def update_job(job_id, **kw):
    kw["updated_at"] = time.time()
    cols = ", ".join(f"{k}=?" for k in kw)
    with _db_lock, db() as con:
        con.execute(f"UPDATE jobs SET {cols} WHERE id=?",
                    [*kw.values(), job_id])


def get_job(job_id):
    with db() as con:
        row = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    return dict(row) if row else None


def speed_of(job_id, downloaded):
    now = time.time()
    with _speed_lock:
        dq = _speed.setdefault(job_id, deque(maxlen=20))
        dq.append((now, downloaded))
        if len(dq) >= 2:
            dt = dq[-1][0] - dq[0][0]
            if dt > 0.5:
                return (dq[-1][1] - dq[0][1]) / dt
    return 0.0


def auth_headers(url):
    h = {"User-Agent": UA}
    if "huggingface.co" in urllib.parse.urlparse(url).netloc:
        token = load_settings().get("hf_token", "").strip()
        if token:
            h["Authorization"] = f"Bearer {token}"
    return h


# ---------------- Hugging Face URL 展開 ----------------

def expand_url(url, subdir_hint=""):
    """URL -> [(download_url, relpath, subdir), ...]
    HFリポジトリURLは全ファイルを展開する。"""
    url = url.strip()
    p = urllib.parse.urlparse(url)
    if p.netloc == "huggingface.co":
        path = p.path.strip("/")
        parts = path.split("/")
        kind = "models"
        if parts and parts[0] in ("datasets", "spaces"):
            kind = parts[0]
            parts = parts[1:]
        if len(parts) >= 2:
            repo = "/".join(parts[:2])
            rest = parts[2:]
            repo_name = parts[1]
            subdir = subdir_hint or repo_name
            if not rest:  # リポジトリ全体
                api = f"https://huggingface.co/api/{kind}/{repo}"
                req = urllib.request.Request(api, headers=auth_headers(api))
                with urllib.request.urlopen(req, timeout=30) as r:
                    info = json.load(r)
                out = []
                for sib in info.get("siblings", []):
                    rel = sib.get("rfilename", "")
                    if not rel or rel == ".gitattributes":
                        continue
                    dl = f"https://huggingface.co/{'datasets/' if kind=='datasets' else ''}{repo}/resolve/main/{urllib.parse.quote(rel)}"
                    out.append((dl, rel, subdir))
                if not out:
                    raise ValueError("リポジトリにファイルが見つかりませんでした")
                return out
            if rest[0] in ("resolve", "blob") and len(rest) >= 3:
                rel = "/".join(rest[2:])
                dl = f"https://huggingface.co/{'datasets/' if kind=='datasets' else ''}{repo}/resolve/{rest[1]}/{urllib.parse.quote(rel)}"
                return [(dl, rel, subdir)]
            if rest[0] == "tree" and len(rest) >= 2:
                # tree URL はリポジトリ全体として扱う
                return expand_url(f"https://huggingface.co/{repo}", subdir_hint)
    # 通常の直接URL
    name = urllib.parse.unquote(os.path.basename(p.path)) or "download.bin"
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return [(url, name, subdir_hint)]


def add_jobs_items(items):
    """プレビューで選択されたファイルだけをジョブ登録する。"""
    added = []
    with _db_lock, db() as con:
        for it in items or []:
            url = str(it.get("url", "")).strip()
            rel = str(it.get("relpath", "")).strip().lstrip("/")
            subdir = str(it.get("subdir", "")).strip().strip("/")
            if not url.startswith(("http://", "https://")) or not rel:
                continue
            if ".." in rel.split("/") or ".." in subdir.split("/"):
                continue
            cur = con.execute(
                "INSERT INTO jobs(url, relpath, subdir, status, created_at, updated_at)"
                " VALUES(?,?,?,'queued',?,?)",
                (url, rel, subdir, time.time(), time.time()))
            added.append(cur.lastrowid)
    return added


def add_jobs(urls_text, subdir_hint=""):
    added, errors = [], []
    for line in urls_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items = expand_url(line, subdir_hint.strip().strip("/"))
        except Exception as e:
            errors.append(f"{line}: {e}")
            continue
        with _db_lock, db() as con:
            for dl_url, rel, subdir in items:
                cur = con.execute(
                    "INSERT INTO jobs(url, relpath, subdir, status, created_at, updated_at)"
                    " VALUES(?,?,?,'queued',?,?)",
                    (dl_url, rel, subdir, time.time(), time.time()))
                added.append(cur.lastrowid)
    return added, errors


# ---------------- ダウンローダ ----------------

def part_path(job_id):
    return os.path.join(CACHE_DIR, f"{job_id}.part")


def download_one(job):
    jid = job["id"]
    url = job["url"]
    part = part_path(jid)
    downloaded = os.path.getsize(part) if os.path.exists(part) else 0
    update_job(jid, status="downloading", downloaded=downloaded, error="")
    headers = auth_headers(url)
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and downloaded > 0:  # 既に全部落ちている
            resp = None
        else:
            update_job(jid, status="failed", error=f"HTTP {e.code}")
            return
    except Exception as e:
        update_job(jid, status="failed", error=str(e)[:200])
        return

    mode = "ab"
    if resp is not None and downloaded > 0 and resp.status == 200:
        mode = "wb"  # Rangeを無視されたので最初から
        downloaded = 0
    total = job.get("total")
    if resp is not None:
        cl = resp.headers.get("Content-Length")
        if cl is not None:
            total = int(cl) + (downloaded if (resp.status == 206) else 0)
    update_job(jid, total=total, downloaded=downloaded)

    last_write = time.time()
    try:
        if resp is not None:
            with open(part, mode) as f:
                while True:
                    ctl = get_control(jid)
                    if ctl == "pause":
                        update_job(jid, status="paused", downloaded=downloaded)
                        return
                    if ctl == "cancel":
                        update_job(jid, status="cancelled", downloaded=downloaded)
                        return
                    if not allowed_now():
                        update_job(jid, status="scheduled", downloaded=downloaded)
                        return
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    _LIMITER.consume(len(chunk))
                    f.write(chunk)
                    downloaded += len(chunk)
                    if time.time() - last_write > 0.5:
                        update_job(jid, downloaded=downloaded, total=total)
                        last_write = time.time()
    except Exception as e:
        update_job(jid, status="failed", downloaded=downloaded, error=str(e)[:200])
        return
    finally:
        if resp is not None:
            resp.close()

    if total is not None and downloaded < total:
        update_job(jid, status="failed", downloaded=downloaded,
                   error=f"途中で切断されました ({downloaded}/{total})")
        return

    dest = os.path.join(DL_DIR, job["subdir"], job["relpath"]) if job["subdir"] \
        else os.path.join(DL_DIR, job["relpath"])
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.move(part, dest)
    update_job(jid, status="completed", downloaded=downloaded,
               total=total if total is not None else downloaded)
    with _speed_lock:
        _speed.pop(jid, None)


def _download_guard(job):
    try:
        download_one(job)
    except Exception as e:  # スレッドが落ちてもジョブを failed にして次へ進む
        try:
            update_job(job["id"], status="failed", error=str(e)[:200])
        except Exception:
            pass


def worker_loop():
    running = {}
    while True:
      try:
        # 終わったスレッドを掃除
        for jid in [k for k, t in running.items() if not t.is_alive()]:
            del running[jid]
            clear_control(jid)
        maxc = int(load_settings().get("max_concurrent", 2))
        if len(running) < maxc and allowed_now():
            with db() as con:
                rows = con.execute(
                    "SELECT * FROM jobs WHERE status IN ('queued','scheduled')"
                    " ORDER BY id LIMIT ?",
                    (maxc - len(running),)).fetchall()
            for row in rows:
                job = dict(row)
                if job["id"] in running:
                    continue
                update_job(job["id"], status="downloading")
                t = threading.Thread(target=_download_guard, args=(job,), daemon=True)
                running[job["id"]] = t
                t.start()
      except Exception as e:
        print(f"worker_loop: {e}", flush=True)
      time.sleep(0.5)


def folder_status():
    """フォルダの読み込み・書き込み権限を確認する(実際に書いて消す)。"""
    out = []
    for label, path in (("管理・一時キャッシュ (/work)", WORK_DIR),
                        ("保存先 (/downloads)", DL_DIR)):
        st = {"label": label, "path": path, "exists": os.path.isdir(path),
              "read": False, "write": False, "free": None, "total": None, "error": ""}
        if st["exists"]:
            try:
                os.listdir(path)
                st["read"] = True
            except Exception as e:
                st["error"] = f"読み込み不可: {e}"
            probe = os.path.join(path, ".mdl_perm_test")
            try:
                with open(probe, "wb") as f:
                    f.write(b"ok")
                os.remove(probe)
                st["write"] = True
            except Exception as e:
                st["error"] = (st["error"] + " " if st["error"] else "") + f"書き込み不可: {e}"
            try:
                u = shutil.disk_usage(path)
                st["free"], st["total"] = u.free, u.total
            except Exception:
                pass
        else:
            st["error"] = "フォルダが存在しません(ボリューム割り当てを確認してください)"
        out.append(st)
    return out


_files_cache = {"ts": 0, "data": []}


def list_downloaded():
    """保存先にあるDL済みファイルの一覧(3秒キャッシュ)。"""
    now = time.time()
    if now - _files_cache["ts"] < 3:
        return _files_cache["data"]
    out = []
    for root, _dirs, files in os.walk(DL_DIR):
        for name in files:
            p = os.path.join(root, name)
            try:
                s = os.stat(p)
            except Exception:
                continue
            out.append({"path": os.path.relpath(p, DL_DIR),
                        "size": s.st_size, "mtime": s.st_mtime})
            if len(out) >= 2000:
                break
    out.sort(key=lambda x: -x["mtime"])
    _files_cache.update(ts=now, data=out)
    return out


def head_size(url):
    """HEADでファイルサイズを取得(取れなければ None)。"""
    try:
        req = urllib.request.Request(url, method="HEAD", headers=auth_headers(url))
        with urllib.request.urlopen(req, timeout=20) as r:
            cl = r.headers.get("Content-Length")
            return int(cl) if cl is not None else None
    except Exception:
        return None


def preview_items(urls_text, subdir_hint=""):
    """DL開始前プレビュー: 展開したファイル一覧と個別/合計サイズ。"""
    from concurrent.futures import ThreadPoolExecutor
    files, errors = [], []
    for line in urls_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            for dl_url, rel, subdir in expand_url(line, subdir_hint.strip().strip("/")):
                files.append({"url": dl_url, "relpath": rel, "subdir": subdir, "size": None})
        except Exception as e:
            errors.append(f"{line}: {e}")
    if files:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f, size in zip(files, ex.map(lambda f: head_size(f["url"]), files)):
                f["size"] = size
    total = sum(f["size"] for f in files if f["size"] is not None)
    return files, total, errors


# ---------------- Web ----------------

INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")


def jobs_json():
    with db() as con:
        rows = con.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()
    out = []
    for r in rows:
        j = dict(r)
        j["speed"] = speed_of(j["id"], j["downloaded"]) if j["status"] == "downloading" else 0
        j["percent"] = round(j["downloaded"] * 100 / j["total"], 1) if j["total"] else None
        out.append(j)
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            with open(INDEX, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/jobs":
            disk = {}
            for name, path in (("downloads", DL_DIR), ("work", WORK_DIR)):
                try:
                    u = shutil.disk_usage(path)
                    disk[name] = {"free": u.free, "total": u.total}
                except Exception:
                    pass
            st = load_settings()
            self.send_json({"jobs": jobs_json(), "disk": disk,
                            "folders": folder_status(), "schedule": {
                "enabled": bool(st.get("schedule_enabled")),
                "allowed": allowed_now(),
                "start": st.get("schedule_start"), "end": st.get("schedule_end"),
                "days": st.get("schedule_days"),
                "max_speed_mbps": st.get("max_speed_mbps", 0)}})
        elif self.path == "/api/settings":
            s = load_settings()
            s["hf_token"] = "***" if s.get("hf_token") else ""
            self.send_json(s)
        elif self.path == "/api/files":
            files = list_downloaded()
            self.send_json({"files": files,
                            "total_size": sum(f["size"] for f in files),
                            "count": len(files)})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            if self.path == "/api/preview":
                data = self.read_json()
                files, total, errors = preview_items(data.get("urls", ""), data.get("subdir", ""))
                self.send_json({"files": files, "total": total, "errors": errors})
            elif self.path == "/api/add":
                data = self.read_json()
                if data.get("items") is not None:
                    self.send_json({"added": add_jobs_items(data["items"]), "errors": []})
                else:
                    added, errors = add_jobs(data.get("urls", ""), data.get("subdir", ""))
                    self.send_json({"added": added, "errors": errors})
            elif self.path == "/api/clear_finished":
                with _db_lock, db() as con:
                    rows = con.execute(
                        "SELECT id FROM jobs WHERE status IN ('completed','cancelled','failed')"
                    ).fetchall()
                    for r in rows:
                        p = part_path(r["id"])
                        if os.path.exists(p):
                            os.remove(p)
                    con.execute(
                        "DELETE FROM jobs WHERE status IN ('completed','cancelled','failed')")
                self.send_json({"ok": True, "cleared": len(rows)})
            elif self.path == "/api/settings":
                data = self.read_json()
                s = load_settings()
                if "hf_token" in data and data["hf_token"] != "***":
                    s["hf_token"] = str(data["hf_token"]).strip()
                if "max_concurrent" in data:
                    s["max_concurrent"] = max(1, min(4, int(data["max_concurrent"])))
                if "max_speed_mbps" in data:
                    s["max_speed_mbps"] = max(0.0, min(1000.0, float(data["max_speed_mbps"] or 0)))
                if "schedule_enabled" in data:
                    s["schedule_enabled"] = bool(data["schedule_enabled"])
                for k in ("schedule_start", "schedule_end"):
                    if k in data and re.match(r"^\d{1,2}:\d{2}$", str(data[k])):
                        s[k] = str(data[k])
                if "schedule_days" in data:
                    s["schedule_days"] = sorted(
                        {int(d) for d in data["schedule_days"] if 0 <= int(d) <= 6})
                save_settings(s)
                self.send_json({"ok": True})
            else:
                m = re.match(r"^/api/jobs/(\d+)/(pause|resume|cancel|retry|delete)$", self.path)
                if not m:
                    return self.send_json({"error": "not found"}, 404)
                jid, action = int(m.group(1)), m.group(2)
                job = get_job(jid)
                if not job:
                    return self.send_json({"error": "no job"}, 404)
                if action == "pause" and job["status"] == "downloading":
                    set_control(jid, "pause")
                elif action == "resume" and job["status"] in ("paused", "failed", "cancelled", "scheduled"):
                    clear_control(jid)
                    update_job(jid, status="queued", error="")
                elif action == "retry":
                    clear_control(jid)
                    update_job(jid, status="queued", error="")
                elif action == "cancel":
                    if job["status"] == "downloading":
                        set_control(jid, "cancel")
                    else:
                        update_job(jid, status="cancelled")
                elif action == "delete":
                    if job["status"] == "downloading":
                        set_control(jid, "cancel")
                        time.sleep(0.3)
                    p = part_path(jid)
                    if os.path.exists(p):
                        os.remove(p)
                    with _db_lock, db() as con:
                        con.execute("DELETE FROM jobs WHERE id=?", (jid,))
                self.send_json({"ok": True})
        except Exception as e:
            self.send_json({"error": str(e)[:300]}, 500)


def main():
    init_db()
    threading.Thread(target=worker_loop, daemon=True).start()
    print(f"ai-model-downloader listening on :{PORT} work={WORK_DIR} downloads={DL_DIR}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
