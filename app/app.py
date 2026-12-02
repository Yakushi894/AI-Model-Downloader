#!/usr/bin/env python3
"""AI-Model-Downloader: Synology向け モデルDLコンテナ.

- WebGUIでURLを貼るだけ。DLはサーバ側スレッドで実行するので
  ブラウザ/セッションを閉じても続行する。
- 管理・一時キャッシュ(.part)は /work、完成ファイルは /downloads へ。
- 標準ライブラリのみで動作(軽量)。
"""
import contextlib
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


@contextlib.contextmanager
def db():
    """コミット後に必ず接続を閉じる(sqlite3 の with はクローズしないため)。"""
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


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


_settings_cache = {"mtime": None, "data": None}
_settings_lock = threading.Lock()


def load_settings():
    """設定を読む。DL中はチャンク毎に呼ばれるので mtime が変わった時だけ読み直す。"""
    try:
        mtime = os.stat(SETTINGS_PATH).st_mtime_ns
    except OSError:
        mtime = None
    with _settings_lock:
        if _settings_cache["data"] is not None and _settings_cache["mtime"] == mtime:
            return dict(_settings_cache["data"])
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
    with _settings_lock:
        _settings_cache.update(mtime=mtime, data=dict(s))
    return dict(s)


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


HF_HOSTS = ("huggingface.co", "hf.co")


def is_hf_host(url):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in HF_HOSTS)


def auth_headers(url):
    h = {"User-Agent": UA}
    # 部分一致だと "huggingface.co.example.com" 等にもトークンを送ってしまうのでホストで厳密判定
    if is_hf_host(url):
        token = load_settings().get("hf_token", "").strip()
        if token:
            h["Authorization"] = f"Bearer {token}"
    return h


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """リダイレクト先が HF 以外のホストなら Authorization を外す。
    (urllib 標準はトークンを CDN など別ホストにもそのまま転送してしまう)"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and not is_hf_host(new.full_url):
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_SafeRedirect)


def urlopen(req, timeout):
    return _opener.open(req, timeout=timeout)


def http_error_text(e):
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            return (f"HTTP {e.code}: 認証が必要です。gated モデルはHFのページで利用規約に同意し、"
                    "設定でHFトークンを登録してください")
        if e.code == 404:
            return "HTTP 404: ファイルが見つかりません(URL・ブランチ名を確認してください)"
        return f"HTTP {e.code}"
    return str(e)[:200]


def safe_rel(path):
    """保存先の相対パスを正規化。'..' や絶対パスで /downloads の外へ出るものは None。"""
    path = str(path or "").replace("\\", "/").strip().strip("/")
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def dest_path(subdir, relpath):
    return os.path.join(DL_DIR, *([subdir] if subdir else []), relpath)


# ---------------- Hugging Face URL 展開 ----------------

def _hf_api_json(url):
    req = urllib.request.Request(url, headers=auth_headers(url))
    try:
        with urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise ValueError(http_error_text(e)) from None


def expand_url(url, subdir_hint=""):
    """URL -> [(download_url, relpath, subdir, size_or_None), ...]
    HFリポジトリURLは全ファイル、tree URL はそのブランチ・フォルダ配下を展開する。"""
    url = url.strip()
    p = urllib.parse.urlparse(url)
    host = (p.hostname or "").lower()
    if host in ("huggingface.co", "www.huggingface.co", "hf.co"):
        parts = [urllib.parse.unquote(x) for x in p.path.strip("/").split("/") if x]
        kind = "models"
        if parts and parts[0] in ("datasets", "spaces"):
            kind = parts[0]
            parts = parts[1:]
        if len(parts) >= 2:
            repo = "/".join(parts[:2])
            rest = parts[2:]
            subdir = subdir_hint or parts[1]
            prefix = "" if kind == "models" else kind + "/"

            def dl(rev, rel):
                return (f"https://huggingface.co/{prefix}{repo}/resolve/"
                        f"{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(rel)}")

            if rest and rest[0] in ("resolve", "blob") and len(rest) >= 3:
                rel = "/".join(rest[2:])
                return [(dl(rest[1], rel), rel, subdir, None)]
            if not rest or (rest[0] == "tree" and len(rest) >= 2):
                rev = rest[1] if rest else "main"
                folder = "/".join(rest[2:]) if rest else ""
                api = (f"https://huggingface.co/api/{kind}/{repo}/revision/"
                       f"{urllib.parse.quote(rev, safe='')}?blobs=true")
                info = _hf_api_json(api)
                out = []
                for sib in info.get("siblings", []):
                    rel = sib.get("rfilename", "")
                    if not rel or rel == ".gitattributes":
                        continue
                    if folder and not rel.startswith(folder + "/"):
                        continue
                    size = sib.get("size")
                    if size is None and isinstance(sib.get("lfs"), dict):
                        size = sib["lfs"].get("size")
                    out.append((dl(rev, rel), rel, subdir, size))
                if not out:
                    raise ValueError("リポジトリ(フォルダ)にファイルが見つかりませんでした")
                return out
    # 通常の直接URL
    name = urllib.parse.unquote(os.path.basename(p.path)) or "download.bin"
    name = re.sub(r'[\\/:*?"<>|]', "_", name)
    return [(url, name, subdir_hint, None)]


def _active_dests(con):
    rows = con.execute(
        "SELECT subdir, relpath FROM jobs WHERE status IN"
        " ('queued','downloading','paused','scheduled')").fetchall()
    return {(r["subdir"] or "", r["relpath"]) for r in rows}


def _insert_job(con, active, url, rel, subdir):
    """同じ保存先が待機/DL中なら二重登録しない。"""
    rel, subdir = safe_rel(rel), safe_rel(subdir)
    if not url.startswith(("http://", "https://")) or not rel or subdir is None:
        return None
    if (subdir, rel) in active:
        return None
    cur = con.execute(
        "INSERT INTO jobs(url, relpath, subdir, status, created_at, updated_at)"
        " VALUES(?,?,?,'queued',?,?)",
        (url, rel, subdir, time.time(), time.time()))
    active.add((subdir, rel))
    return cur.lastrowid


def add_jobs_items(items):
    """プレビューで選択されたファイルだけをジョブ登録する。"""
    added, skipped = [], 0
    with _db_lock, db() as con:
        active = _active_dests(con)
        for it in items or []:
            jid = _insert_job(con, active, str(it.get("url", "")).strip(),
                              it.get("relpath", ""), it.get("subdir", ""))
            if jid:
                added.append(jid)
            else:
                skipped += 1
    return added, skipped


def add_jobs(urls_text, subdir_hint=""):
    added, errors = [], []
    for line in urls_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items = expand_url(line, safe_rel(subdir_hint) or "")
        except Exception as e:
            errors.append(f"{line}: {e}")
            continue
        with _db_lock, db() as con:
            active = _active_dests(con)
            for dl_url, rel, subdir, _size in items:
                jid = _insert_job(con, active, dl_url, rel, subdir)
                if jid:
                    added.append(jid)
    return added, errors


# ---------------- ダウンローダ ----------------

def part_path(job_id):
    return os.path.join(CACHE_DIR, f"{job_id}.part")


def _finish_move(part, dest):
    """.part を保存先へ。別ボリュームの場合は一時名でコピーしてから置き換えるので、
    コピー途中の壊れたファイルが完成品の名前で見えることがない。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        os.replace(part, dest)
        return
    except OSError:
        pass
    tmp = dest + ".mdl-tmp"
    shutil.copyfile(part, tmp)
    os.replace(tmp, dest)
    os.remove(part)


def download_one(job):
    jid = job["id"]
    url = job["url"]
    part = part_path(jid)
    rel, subdir = safe_rel(job["relpath"]), safe_rel(job["subdir"])
    if not rel or subdir is None:
        update_job(jid, status="failed", error="保存先パスが不正です")
        return
    with _speed_lock:  # 前回の速度サンプルが残るとマイナス速度などになる
        _speed.pop(jid, None)
    downloaded = os.path.getsize(part) if os.path.exists(part) else 0
    update_job(jid, status="downloading", downloaded=downloaded, error="")
    headers = auth_headers(url)
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and downloaded > 0:  # 既に全部落ちている
            resp = None
        else:
            update_job(jid, status="failed", error=http_error_text(e))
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
                    if ctl == "delete":
                        break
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

    if get_control(jid) == "delete":  # DL中に削除された: 残った .part を片付ける
        with contextlib.suppress(OSError):
            os.remove(part)
        return

    if total is not None and downloaded < total:
        update_job(jid, status="failed", downloaded=downloaded,
                   error=f"途中で切断されました ({downloaded}/{total})")
        return

    _finish_move(part, dest_path(subdir, rel))
    _files_cache["ts"] = 0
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
            if get_control(jid) == "delete":  # 削除済みジョブの .part が残らないように
                with contextlib.suppress(OSError):
                    os.remove(part_path(jid))
            clear_control(jid)
        maxc = int(load_settings().get("max_concurrent", 2))
        if len(running) < maxc and allowed_now():
            with db() as con:
                rows = con.execute(
                    "SELECT * FROM jobs WHERE status IN ('queued','scheduled')"
                    " ORDER BY id LIMIT ?",
                    (maxc,)).fetchall()
            rows = [r for r in rows if r["id"] not in running][:maxc - len(running)]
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


_folder_cache = {"ts": 0, "data": None}


def folder_status():
    """フォルダの読み込み・書き込み権限を確認する(実際に書いて消す)。
    画面は2秒毎に更新するので、毎回書き込むとNASのHDDが休止できない。結果は60秒キャッシュ。"""
    now = time.time()
    if _folder_cache["data"] is not None and now - _folder_cache["ts"] < 60:
        return _folder_cache["data"]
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
    _folder_cache.update(ts=now, data=out)
    return out


_files_cache = {"ts": 0, "data": ([], 0, 0)}
FILES_LIMIT = 2000


def list_downloaded():
    """保存先にあるDL済みファイル -> (新しい順の一覧(最大2000件), 合計サイズ, 総数)。10秒キャッシュ。"""
    now = time.time()
    if now - _files_cache["ts"] < 10:
        return _files_cache["data"]
    out = []
    for root, _dirs, files in os.walk(DL_DIR):
        for name in files:
            if name.endswith(".mdl-tmp") or name == ".mdl_perm_test":
                continue
            p = os.path.join(root, name)
            try:
                s = os.stat(p)
            except Exception:
                continue
            out.append({"path": os.path.relpath(p, DL_DIR),
                        "size": s.st_size, "mtime": s.st_mtime})
    out.sort(key=lambda x: -x["mtime"])
    data = (out[:FILES_LIMIT], sum(f["size"] for f in out), len(out))
    _files_cache.update(ts=now, data=data)
    return data


def _cd_filename(cd):
    """Content-Disposition からファイル名を取り出す。"""
    if not cd:
        return None
    m = re.search(r"filename\*\s*=\s*([^']*)'[^']*'([^;]+)", cd, re.I)
    if m:
        try:
            return urllib.parse.unquote(m.group(2).strip().strip('"'), encoding=m.group(1) or "utf-8")
        except LookupError:
            return urllib.parse.unquote(m.group(2).strip().strip('"'))
    m = re.search(r'filename\s*=\s*"([^"]+)"', cd, re.I) or re.search(r"filename\s*=\s*([^;]+)", cd, re.I)
    return m.group(1).strip() if m else None


def probe_url(url):
    """(サイズ, サーバが示すファイル名) を返す。取れなければ None。
    署名付きURL(Civitai→R2 等)は HEAD を拒否することがあるので、1バイトだけ GET する。"""
    req = urllib.request.Request(url, headers={**auth_headers(url), "Range": "bytes=0-0"})
    try:
        with urlopen(req, timeout=20) as r:
            size = None
            m = re.search(r"/(\d+)\s*$", r.headers.get("Content-Range", "") or "")
            if m:
                size = int(m.group(1))
            elif r.status == 200 and r.headers.get("Content-Length"):
                size = int(r.headers["Content-Length"])
            return size, _cd_filename(r.headers.get("Content-Disposition"))
    except Exception:
        return None, None


def preview_items(urls_text, subdir_hint=""):
    """DL開始前プレビュー: 展開したファイル一覧と個別/合計サイズ。"""
    from concurrent.futures import ThreadPoolExecutor
    files, errors = [], []
    hint = safe_rel(subdir_hint)
    if hint is None:
        return [], 0, ["保存先サブフォルダに '..' は使えません"]
    for line in urls_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            for dl_url, rel, subdir, size in expand_url(line, hint):
                files.append({"url": dl_url, "relpath": rel, "subdir": subdir,
                              "size": size, "direct": not is_hf_host(dl_url)})
        except Exception as e:
            errors.append(f"{line}: {e}")
    todo = [f for f in files if f["size"] is None or f["direct"]]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f, (size, cd_name) in zip(todo, ex.map(lambda f: probe_url(f["url"]), todo)):
                if f["size"] is None:
                    f["size"] = size
                # 直接URLで拡張子の無い名前(例: civitai の .../download/models/12345)はサーバのファイル名を使う
                if f["direct"] and cd_name and "." not in f["relpath"]:
                    name = re.sub(r'[\\/:*?"<>|]', "_", os.path.basename(cd_name))
                    if name.strip(". "):
                        f["relpath"] = name
    for f in files:
        f.pop("direct", None)
        r, sd = safe_rel(f["relpath"]), safe_rel(f["subdir"])
        f["exists"] = bool(r) and sd is not None and os.path.exists(dest_path(sd, r))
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
            files, total_size, count = list_downloaded()
            self.send_json({"files": files, "total_size": total_size,
                            "count": count, "shown": len(files)})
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
                    added, skipped = add_jobs_items(data["items"])
                    self.send_json({"added": added, "skipped": skipped, "errors": []})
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
                # 画面はトークンを伏せて表示するので、空欄で送られてきても消さない。
                # 削除は clear_hf_token で明示的に行う。
                if data.get("clear_hf_token"):
                    s["hf_token"] = ""
                elif str(data.get("hf_token", "")).strip() not in ("", "***"):
                    s["hf_token"] = str(data["hf_token"]).strip()
                try:
                    if "max_concurrent" in data:
                        s["max_concurrent"] = max(1, min(4, int(data["max_concurrent"])))
                    if "max_speed_mbps" in data:
                        s["max_speed_mbps"] = max(0.0, min(1000.0, float(data["max_speed_mbps"] or 0)))
                except (TypeError, ValueError):
                    return self.send_json({"error": "数値の入力が正しくありません"}, 400)
                if "schedule_enabled" in data:
                    s["schedule_enabled"] = bool(data["schedule_enabled"])
                for k in ("schedule_start", "schedule_end"):
                    m = re.match(r"^(\d{1,2}):(\d{2})$", str(data.get(k, "")))
                    if m and int(m.group(1)) < 24 and int(m.group(2)) < 60:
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
                elif action == "retry" and job["status"] != "downloading":
                    clear_control(jid)
                    update_job(jid, status="queued", error="")
                elif action == "cancel":
                    if job["status"] == "downloading":
                        set_control(jid, "cancel")
                    else:
                        update_job(jid, status="cancelled")
                elif action == "delete":
                    if job["status"] == "downloading":
                        # DLスレッド側で .part を消させる(ここで消すとスレッドが作り直してしまう)
                        set_control(jid, "delete")
                    else:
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
