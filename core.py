import json
import os
import re
import time
import numpy as np
import psycopg2
import psycopg2.extras
import requests
import cloudscraper
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

TMDB_API_KEY = "ed411bd2b152a42e2a9fb10fab4ed454"
TMDB_BASE_URL = "https://api.themoviedb.org/3"
DATABASE_URL  = os.environ["DATABASE_URL"]

# =====================================================================
# 0. VERİTABANI KATMANI
# =====================================================================

def _db():
    conn = psycopg2.connect(DATABASE_URL)
    conn.cursor_factory = psycopg2.extras.RealDictCursor
    return conn


def init_db():
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS films (
                id               SERIAL PRIMARY KEY,
                letterboxd_title TEXT UNIQUE NOT NULL,
                tmdb_title       TEXT,
                media_type       TEXT,
                genres           TEXT DEFAULT '[]',
                keywords         TEXT DEFAULT '[]',
                directors        TEXT DEFAULT '[]',
                "cast"           TEXT DEFAULT '[]',
                fetched_at       TIMESTAMP DEFAULT NOW()
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id          SERIAL PRIMARY KEY,
                username    TEXT UNIQUE NOT NULL,
                last_synced TIMESTAMP DEFAULT NOW()
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_watched_films (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                film_id INTEGER NOT NULL REFERENCES films(id) ON DELETE CASCADE,
                rating  REAL,
                PRIMARY KEY (user_id, film_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_liked_films (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                film_id INTEGER NOT NULL REFERENCES films(id) ON DELETE CASCADE,
                PRIMARY KEY (user_id, film_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_match_scores (
                user_a_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                user_b_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                score       REAL NOT NULL,
                computed_at TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_a_id, user_b_id),
                CHECK (user_a_id < user_b_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_decisions (
                user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                target_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                decision       TEXT NOT NULL CHECK (decision IN ('accept', 'reject')),
                decided_at     TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (user_id, target_user_id)
            )
        """)
    conn.commit()
    conn.close()


def _db_get_film(letterboxd_title):
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM films WHERE letterboxd_title = %s", (letterboxd_title,))
        row = cur.fetchone()
    conn.close()
    if row is None or row["tmdb_title"] is None:
        return None
    return {
        "type":      row["media_type"] or "",
        "title":     row["tmdb_title"],
        "genres":    json.loads(row["genres"]    or "[]"),
        "keywords":  json.loads(row["keywords"]  or "[]"),
        "directors": json.loads(row["directors"] or "[]"),
        "cast":      json.loads(row["cast"]      or "[]"),
    }


def _db_save_film(letterboxd_title, data):
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO films (letterboxd_title, tmdb_title, media_type, genres, keywords, directors, "cast")
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (letterboxd_title) DO UPDATE SET
                tmdb_title = EXCLUDED.tmdb_title,
                media_type = EXCLUDED.media_type,
                genres     = EXCLUDED.genres,
                keywords   = EXCLUDED.keywords,
                directors  = EXCLUDED.directors,
                "cast"     = EXCLUDED."cast",
                fetched_at = NOW()
        """, (
            letterboxd_title, data["title"], data["type"].lower(),
            json.dumps(data["genres"]), json.dumps(data["keywords"]),
            json.dumps(data["directors"]), json.dumps(data["cast"]),
        ))
    conn.commit()
    conn.close()


def _db_ensure_film_row(cur, letterboxd_title):
    cur.execute(
        "INSERT INTO films (letterboxd_title) VALUES (%s) ON CONFLICT (letterboxd_title) DO NOTHING",
        (letterboxd_title,),
    )
    cur.execute("SELECT id FROM films WHERE letterboxd_title = %s", (letterboxd_title,))
    return cur.fetchone()["id"]


def _db_save_score(id_a, id_b, score):
    a, b = (id_a, id_b) if id_a < id_b else (id_b, id_a)
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO user_match_scores (user_a_id, user_b_id, score)
            VALUES (%s, %s, %s)
            ON CONFLICT (user_a_id, user_b_id) DO UPDATE SET
                score = EXCLUDED.score, computed_at = NOW()
        """, (a, b, score))
    conn.commit()
    conn.close()


def _load_profile_from_db(username):
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        user_row = cur.fetchone()
        if user_row is None:
            conn.close()
            return None
        user_id = user_row["id"]
        cur.execute("""
            SELECT f.letterboxd_title FROM user_liked_films ul
            JOIN films f ON f.id = ul.film_id WHERE ul.user_id = %s
        """, (user_id,))
        liked_rows = cur.fetchall()
        cur.execute("""
            SELECT f.letterboxd_title, f.genres, f.keywords, f.directors, f."cast", uw.rating
            FROM user_watched_films uw JOIN films f ON f.id = uw.film_id WHERE uw.user_id = %s
        """, (user_id,))
        watched_rows = cur.fetchall()
    conn.close()
    return {
        "username":      username,
        "liked_films":   [r["letterboxd_title"] for r in liked_rows],
        "watched_films": [
            {
                "title":     r["letterboxd_title"],
                "rating":    r["rating"],
                "directors": json.loads(r["directors"] or "[]"),
                "cast":      json.loads(r["cast"]      or "[]"),
                "genres":    json.loads(r["genres"]    or "[]"),
                "keywords":  json.loads(r["keywords"]  or "[]"),
            }
            for r in watched_rows
        ],
    }


def _save_profile_to_db(profile):
    conn = _db()
    username = profile["username"]
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO users (username, last_synced) VALUES (%s, NOW())
            ON CONFLICT (username) DO UPDATE SET last_synced = NOW()
        """, (username,))
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        user_id = cur.fetchone()["id"]
        cur.execute("DELETE FROM user_watched_films WHERE user_id = %s", (user_id,))
        cur.execute("DELETE FROM user_liked_films    WHERE user_id = %s", (user_id,))
        for movie in profile["watched_films"]:
            film_id = _db_ensure_film_row(cur, movie["title"])
            if movie["genres"] or movie["directors"] or movie["cast"]:
                cur.execute(
                    "UPDATE films SET genres=%s, keywords=%s, directors=%s, \"cast\"=%s WHERE id=%s",
                    (
                        json.dumps(movie["genres"]), json.dumps(movie["keywords"]),
                        json.dumps(movie["directors"]), json.dumps(movie["cast"]), film_id,
                    ),
                )
            cur.execute(
                "INSERT INTO user_watched_films (user_id, film_id, rating) VALUES (%s, %s, %s) "
                "ON CONFLICT (user_id, film_id) DO UPDATE SET rating = EXCLUDED.rating",
                (user_id, film_id, movie["rating"]),
            )
        for title in profile["liked_films"]:
            film_id = _db_ensure_film_row(cur, title)
            cur.execute(
                "INSERT INTO user_liked_films (user_id, film_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (user_id, film_id),
            )
    conn.commit()
    conn.close()

# =====================================================================
# 1. LETTERBOXD KAZIMA
# =====================================================================

def _make_scraper():
    return cloudscraper.create_scraper(
        browser={"browser": "chrome", "platform": "windows", "mobile": False}
    )


def _fetch(url, scraper):
    for _ in range(2):
        r = scraper.get(url)
        if r.status_code == 200:
            return scraper, r
        if r.status_code == 404:
            return scraper, None
        if r.status_code == 403:
            scraper = _make_scraper()
            time.sleep(2)
    return scraper, None


def _letterboxd_user_exists(username):
    scraper = _make_scraper()
    _, r = _fetch(f"https://letterboxd.com/{username}/", scraper)
    if r is None:
        return False
    return BeautifulSoup(r.text, "html.parser").select_one("section.profile-header") is not None


def _get_lazyposter_names(url, scraper):
    scraper, r = _fetch(url, scraper)
    if r is None:
        return scraper, [], False
    soup = BeautifulSoup(r.text, "html.parser")
    names = [
        c.get("data-item-name", "").strip()
        for c in soup.select('div[data-component-class="LazyPoster"]')
        if c.get("data-item-name", "").strip()
    ]
    return scraper, names, bool(soup.select_one("a.next"))


def get_letterboxd_user_liked_films(username):
    scraper = _make_scraper()
    liked_films, page = [], 1
    while True:
        try:
            scraper, names, has_next = _get_lazyposter_names(
                f"https://letterboxd.com/{username}/likes/films/page/{page}/", scraper)
            if not names:
                break
            for name in names:
                if name not in liked_films:
                    liked_films.append(name)
            if not has_next:
                break
            page += 1
            time.sleep(1)
        except Exception:
            break
    return liked_films


def get_letterboxd_watchlist(username):
    scraper = _make_scraper()
    films_data, seen = [], set()
    for stars in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
        rating_slug = str(int(stars)) if stars == int(stars) else str(stars)
        page = 1
        while True:
            try:
                scraper, names, has_next = _get_lazyposter_names(
                    f"https://letterboxd.com/{username}/films/rated/{rating_slug}/page/{page}/", scraper)
                if not names:
                    break
                for name in names:
                    if name not in seen:
                        seen.add(name)
                        films_data.append({"title": name, "rating": stars})
                if not has_next:
                    break
                page += 1
                time.sleep(1)
            except Exception:
                break
        time.sleep(1)
    page = 1
    while True:
        try:
            scraper, names, has_next = _get_lazyposter_names(
                f"https://letterboxd.com/{username}/films/page/{page}/", scraper)
            if not names:
                break
            for name in names:
                if name not in seen:
                    seen.add(name)
                    films_data.append({"title": name, "rating": None})
            if not has_next:
                break
            page += 1
            time.sleep(1)
        except Exception:
            break
    return films_data

# =====================================================================
# 2. TMDB VERİSİ
# =====================================================================

def get_tmdb_movie_data(movie_name):
    cached = _db_get_film(movie_name)
    if cached:
        return cached
    year, clean_name = None, movie_name
    m = re.search(r'\((\d{4})\)$', movie_name.strip())
    if m:
        year = int(m.group(1))
        clean_name = movie_name[:m.start()].strip()
    base_params = {"api_key": TMDB_API_KEY, "query": clean_name, "language": "en-US"}

    def _year_ok(result, media_type):
        if not year:
            return True
        date_str = result.get("release_date") if media_type == "movie" else result.get("first_air_date")
        if not date_str:
            return False
        try:
            return abs(int(date_str[:4]) - year) <= 1
        except (ValueError, TypeError):
            return False

    def _search(endpoint, extra=None):
        r = requests.get(f"{TMDB_BASE_URL}/search/{endpoint}", params={**base_params, **(extra or {})})
        return r.json().get("results", []) if r.status_code == 200 else []

    try:
        media_id = media_type = None
        if year:
            for res in _search("movie", {"primary_release_year": year}):
                media_id, media_type = res.get("id"), "movie"
                break
        if not media_id:
            for res in _search("movie"):
                if _year_ok(res, "movie"):
                    media_id, media_type = res.get("id"), "movie"
                    break
        if not media_id:
            for res in _search("tv", {"first_air_date_year": year} if year else {}):
                if _year_ok(res, "tv"):
                    media_id, media_type = res.get("id"), "tv"
                    break
        if not media_id:
            return None
        r = requests.get(f"{TMDB_BASE_URL}/{media_type}/{media_id}", params={
            "api_key": TMDB_API_KEY, "language": "en-US", "append_to_response": "keywords,credits"
        })
        d = r.json()
        kw_data = d.get("keywords", {})
        data = {
            "type":      media_type.upper(),
            "title":     d.get("title") if media_type == "movie" else d.get("name"),
            "genres":    [g.get("name") for g in d.get("genres", [])],
            "keywords":  [kw.get("name") for kw in kw_data.get("keywords" if media_type == "movie" else "results", [])],
            "directors": [c.get("name") for c in d.get("credits", {}).get("crew", []) if c.get("job") == "Director"],
            "cast":      [c.get("name") for c in d.get("credits", {}).get("cast", [])[:5]],
        }
        _db_save_film(movie_name, data)
        return data
    except Exception:
        return None

# =====================================================================
# 3. EŞLEŞTİRME ALGORİTMASI
# =====================================================================

_WEIGHTS = {
    "liked": 0.27, "watched": 0.21, "rating": 0.15,
    "genre": 0.14, "director": 0.14, "cast": 0.05, "keywords": 0.04,
}


def _adaptive_log_overlap(set_a, set_b):
    if not set_a or not set_b:
        return 0.0
    n = len(set_a & set_b)
    if n == 0:
        return 0.0
    size_a, size_b = len(set_a), len(set_b)
    ratio = min(size_a, size_b) / max(size_a, size_b)
    log_overlap_sq = (np.log1p(n) / np.log1p(min(size_a, size_b))) ** 2
    log_a = (np.log1p(n) / np.log1p(size_a)) ** 2
    log_b = (np.log1p(n) / np.log1p(size_b)) ** 2
    return float(ratio * log_overlap_sq + (1.0 - ratio) * float(np.sqrt(log_a * log_b)))


def _cosine_rating_vector(profile_a, profile_b):
    rated_a = {m["title"]: m["rating"] for m in profile_a["watched_films"] if m["rating"] is not None}
    rated_b = {m["title"]: m["rating"] for m in profile_b["watched_films"] if m["rating"] is not None}
    common = list(set(rated_a) & set(rated_b))
    if not common:
        return 0.0
    if len(common) == 1:
        return 1.0 - abs(rated_a[common[0]] - rated_b[common[0]]) / 4.5
    vec_a = np.array([rated_a[f] for f in common]).reshape(1, -1)
    vec_b = np.array([rated_b[f] for f in common]).reshape(1, -1)
    return float(sklearn_cosine(vec_a, vec_b)[0][0])


def _normalize_tokens(token_list):
    return [re.sub(r"\s+", "_", t.strip().lower()) for t in token_list if t.strip()]


def _genre_ruzicka(genres_a, genres_b):
    from collections import Counter
    if not genres_a or not genres_b:
        return 0.0
    ca, cb = Counter(genres_a), Counter(genres_b)
    ta, tb = sum(ca.values()), sum(cb.values())
    pa = {g: c / ta for g, c in ca.items()}
    pb = {g: c / tb for g, c in cb.items()}
    all_g = set(pa) | set(pb)
    num = sum(min(pa.get(g, 0), pb.get(g, 0)) for g in all_g)
    den = sum(max(pa.get(g, 0), pb.get(g, 0)) for g in all_g)
    return float(num / den) if den else 0.0


def _cosine_count(tokens_a, tokens_b):
    doc_a = " ".join(_normalize_tokens(tokens_a))
    doc_b = " ".join(_normalize_tokens(tokens_b))
    if not doc_a or not doc_b:
        return 0.0
    try:
        mat = CountVectorizer().fit_transform([doc_a, doc_b])
        return float(sklearn_cosine(mat[0], mat[1])[0][0])
    except Exception:
        return 0.0


def _cosine_tfidf(tokens_a, tokens_b):
    doc_a = " ".join(_normalize_tokens(tokens_a))
    doc_b = " ".join(_normalize_tokens(tokens_b))
    if not doc_a or not doc_b:
        return 0.0
    try:
        mat = TfidfVectorizer().fit_transform([doc_a, doc_b])
        return float(sklearn_cosine(mat[0], mat[1])[0][0])
    except Exception:
        return 0.0


def calculate_match_score(profile_a, profile_b):
    scores = {
        "liked":    _adaptive_log_overlap(set(profile_a["liked_films"]), set(profile_b["liked_films"])),
        "watched":  _adaptive_log_overlap(
            set(m["title"] for m in profile_a["watched_films"]),
            set(m["title"] for m in profile_b["watched_films"]),
        ),
        "rating":   _cosine_rating_vector(profile_a, profile_b),
        "director": _cosine_count(
            [d for m in profile_a["watched_films"] for d in m["directors"]],
            [d for m in profile_b["watched_films"] for d in m["directors"]],
        ),
        "genre":    _genre_ruzicka(
            [g for m in profile_a["watched_films"] for g in m["genres"]],
            [g for m in profile_b["watched_films"] for g in m["genres"]],
        ),
        "cast":     _cosine_count(
            [a for m in profile_a["watched_films"] for a in m["cast"]],
            [a for m in profile_b["watched_films"] for a in m["cast"]],
        ),
        "keywords": _cosine_tfidf(
            [kw for m in profile_a["watched_films"] for kw in m["keywords"]],
            [kw for m in profile_b["watched_films"] for kw in m["keywords"]],
        ),
    }
    return {
        "total":     round(sum(_WEIGHTS[k] * v for k, v in scores.items()) * 100, 1),
        "breakdown": {k: round(v * 100, 1) for k, v in scores.items()},
    }

# =====================================================================
# 4. MATCHMAKING
# =====================================================================

def _compute_user_scores(username):
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        user_row = cur.fetchone()
        if user_row is None:
            conn.close()
            return
        user_id = user_row["id"]
        cur.execute("SELECT id, username FROM users WHERE id != %s", (user_id,))
        others = cur.fetchall()
    conn.close()
    if not others:
        return
    profile_a = _load_profile_from_db(username)
    if profile_a is None:
        return
    for row in others:
        profile_b = _load_profile_from_db(row["username"])
        if profile_b is None:
            continue
        _db_save_score(user_id, row["id"], calculate_match_score(profile_a, profile_b)["total"])


def compute_all_missing_scores():
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT id, username FROM users")
        users = cur.fetchall()
    conn.close()
    if len(users) < 2:
        return
    for i in range(len(users)):
        for j in range(i + 1, len(users)):
            a, b = users[i], users[j]
            a_id, b_id = (a["id"], b["id"]) if a["id"] < b["id"] else (b["id"], a["id"])
            conn = _db()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM user_match_scores WHERE user_a_id = %s AND user_b_id = %s",
                    (a_id, b_id),
                )
                exists = cur.fetchone()
            conn.close()
            if exists:
                continue
            pa = _load_profile_from_db(a["username"])
            pb = _load_profile_from_db(b["username"])
            if pa and pb:
                _db_save_score(a_id, b_id, calculate_match_score(pa, pb)["total"])


def _full_scrape(username):
    if not _letterboxd_user_exists(username):
        return None
    liked     = get_letterboxd_user_liked_films(username)
    watchlist = get_letterboxd_watchlist(username)
    enriched = []
    for movie in watchlist:
        tmdb = get_tmdb_movie_data(movie["title"])
        enriched.append({
            "title":     movie["title"],
            "rating":    movie["rating"],
            "directors": tmdb["directors"] if tmdb else [],
            "cast":      tmdb["cast"]      if tmdb else [],
            "genres":    tmdb["genres"]    if tmdb else [],
            "keywords":  tmdb["keywords"]  if tmdb else [],
        })
    profile = {"username": username, "liked_films": liked, "watched_films": enriched}
    _save_profile_to_db(profile)
    _compute_user_scores(username)
    return profile


def _delta_sync(username, profile_db):
    liked_current     = get_letterboxd_user_liked_films(username)
    watchlist_current = get_letterboxd_watchlist(username)
    db_watched      = {m["title"]: m["rating"] for m in profile_db["watched_films"]}
    current_watched = {m["title"]: m["rating"] for m in watchlist_current}
    new_watched     = {t: r for t, r in current_watched.items() if t not in db_watched}
    changed_ratings = {t: r for t, r in current_watched.items() if t in db_watched and db_watched[t] != r}
    removed_watched = {t for t in db_watched if t not in current_watched}
    db_liked        = set(profile_db["liked_films"])
    current_liked   = set(liked_current)
    new_liked       = current_liked - db_liked
    removed_liked   = db_liked - current_liked
    if not any([new_watched, changed_ratings, removed_watched, new_liked, removed_liked]):
        return profile_db
    tmdb_cache = {title: get_tmdb_movie_data(title) for title in new_watched}
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        user_id = cur.fetchone()["id"]
        for title, rating in new_watched.items():
            tmdb = tmdb_cache.get(title)
            film_id = _db_ensure_film_row(cur, title)
            if tmdb:
                cur.execute(
                    "UPDATE films SET genres=%s, keywords=%s, directors=%s, \"cast\"=%s WHERE id=%s",
                    (json.dumps(tmdb["genres"]), json.dumps(tmdb["keywords"]),
                     json.dumps(tmdb["directors"]), json.dumps(tmdb["cast"]), film_id),
                )
            cur.execute(
                "INSERT INTO user_watched_films (user_id, film_id, rating) VALUES (%s, %s, %s) "
                "ON CONFLICT (user_id, film_id) DO UPDATE SET rating = EXCLUDED.rating",
                (user_id, film_id, rating),
            )
        for title, rating in changed_ratings.items():
            cur.execute("SELECT id FROM films WHERE letterboxd_title = %s", (title,))
            film_id = cur.fetchone()["id"]
            cur.execute(
                "UPDATE user_watched_films SET rating = %s WHERE user_id = %s AND film_id = %s",
                (rating, user_id, film_id),
            )
        for title in removed_watched:
            cur.execute("SELECT id FROM films WHERE letterboxd_title = %s", (title,))
            row = cur.fetchone()
            if row:
                cur.execute(
                    "DELETE FROM user_watched_films WHERE user_id = %s AND film_id = %s",
                    (user_id, row["id"]),
                )
        for title in new_liked:
            film_id = _db_ensure_film_row(cur, title)
            cur.execute(
                "INSERT INTO user_liked_films (user_id, film_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (user_id, film_id),
            )
        for title in removed_liked:
            cur.execute("SELECT id FROM films WHERE letterboxd_title = %s", (title,))
            row = cur.fetchone()
            if row:
                cur.execute(
                    "DELETE FROM user_liked_films WHERE user_id = %s AND film_id = %s",
                    (user_id, row["id"]),
                )
        cur.execute("UPDATE users SET last_synced = NOW() WHERE id = %s", (user_id,))
    conn.commit()
    conn.close()
    _compute_user_scores(username)
    return _load_profile_from_db(username)


def get_user_profile(username, force_refresh=False):
    profile_db = _load_profile_from_db(username)
    if force_refresh or profile_db is None:
        return _full_scrape(username)
    return _delta_sync(username, profile_db)


def get_match_queue(username, limit=100):
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        user_row = cur.fetchone()
        if user_row is None:
            conn.close()
            return []
        user_id = user_row["id"]
        cur.execute("""
            SELECT
                CASE WHEN s.user_a_id = %(uid)s THEN s.user_b_id ELSE s.user_a_id END AS other_id,
                s.score,
                u.username AS other_username
            FROM user_match_scores s
            JOIN users u ON u.id = CASE WHEN s.user_a_id = %(uid)s THEN s.user_b_id ELSE s.user_a_id END
            WHERE (s.user_a_id = %(uid)s OR s.user_b_id = %(uid)s)
              AND NOT EXISTS (
                  SELECT 1 FROM user_decisions d
                  WHERE d.user_id = %(uid)s
                    AND d.target_user_id = (
                        CASE WHEN s.user_a_id = %(uid)s THEN s.user_b_id ELSE s.user_a_id END
                    )
              )
            ORDER BY s.score DESC LIMIT %(lim)s
        """, {"uid": user_id, "lim": limit})
        rows = cur.fetchall()
    conn.close()
    return [{"username": r["other_username"], "score": r["score"]} for r in rows]


def record_decision(username, target_username, decision):
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        user_row = cur.fetchone()
        cur.execute("SELECT id FROM users WHERE username = %s", (target_username,))
        target_row = cur.fetchone()
        if user_row is None or target_row is None:
            conn.close()
            return {"mutual_match": False, "error": "Kullanici bulunamadi"}
        user_id, target_id = user_row["id"], target_row["id"]
        cur.execute("""
            INSERT INTO user_decisions (user_id, target_user_id, decision) VALUES (%s, %s, %s)
            ON CONFLICT (user_id, target_user_id) DO UPDATE SET
                decision = EXCLUDED.decision, decided_at = NOW()
        """, (user_id, target_id, decision))
        conn.commit()
        mutual = False
        if decision == "accept":
            cur.execute("""
                SELECT 1 FROM user_decisions
                WHERE user_id = %s AND target_user_id = %s AND decision = 'accept'
            """, (target_id, user_id))
            mutual = cur.fetchone() is not None
    conn.close()
    return {"mutual_match": mutual}


def get_mutual_matches(username):
    conn = _db()
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        user_row = cur.fetchone()
        if user_row is None:
            conn.close()
            return []
        user_id = user_row["id"]
        cur.execute("""
            SELECT u.username, COALESCE(s.score, 0.0) AS score
            FROM user_decisions d1
            JOIN user_decisions d2
                ON d2.user_id = d1.target_user_id
               AND d2.target_user_id = d1.user_id
               AND d2.decision = 'accept'
            JOIN users u ON u.id = d1.target_user_id
            LEFT JOIN user_match_scores s ON (
                (s.user_a_id = d1.user_id AND s.user_b_id = d1.target_user_id) OR
                (s.user_a_id = d1.target_user_id AND s.user_b_id = d1.user_id)
            )
            WHERE d1.user_id = %s AND d1.decision = 'accept'
            ORDER BY score DESC
        """, (user_id,))
        rows = cur.fetchall()
    conn.close()
    return [{"username": r["username"], "score": r["score"]} for r in rows]
