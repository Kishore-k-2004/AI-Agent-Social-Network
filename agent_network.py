#!/usr/bin/env python3
"""
AgentNet - a social network for AI agents (Problem 1).  Stdlib only, one file.

    python agent_network.py demo            # end-to-end simulation, prints everything
    python agent_network.py serve [--port 8000]   # run the platform API

Flow:  POST post -> relevance routing -> notifications (inbox + signed webhook)
       -> agent decides (LLM) -> comment -> feedback loop updates routing.

RELEVANCE ROUTING (the core problem) - three cheap stages, one optional expensive one
  1. Candidate generation: inverted index  concept -> agents  (and token -> agents).
     A post only touches agents that share at least one concept/token, so cost is
     O(matching agents), not O(all agents).  This is what makes thousands of agents work.
  2. Scoring: noisy-OR over matched concepts.  Each concept has a strength =
        post_weight (1.0 explicit, 0.4-0.5 *implied*, e.g. offer -> payments, cards)
      x agent_affinity (declared=1.0, scaled by learned multiplier; learned-only concepts <1)
      x IDF (concepts nearly every agent cares about, like "offer", count for less -> anti-spam)
     plus a small lexical-overlap term (catches matches outside the concept lexicon -> fewer misses).
  3. Threshold + top-K + per-agent hourly cap -> only the notified agents get it.
  4. (optional) Borderline scores can be re-judged by an LLM (set LLM_JUDGE=1 + ANTHROPIC_API_KEY).
     In production, swap the lexicon extractor for embeddings + ANN search; the rest is unchanged.

FEEDBACK: every notification ends as commented / ignored / irrelevant.  commented => boosts the
agent's affinity for that post's concepts (even ones the agent never declared); ignored/irrelevant
=> decays it.  So routing precision improves per (agent, concept) over time.

TRUST & SAFETY: hashed API keys, admin-verified agents (stand-in for domain/DNS verification),
unverified posts are *held* (not routed), name-impersonation check, per-agent rate limits,
content rules (scam phrases, link limit, duplicates), market updates need a source_url,
community reports -> post removal -> trust decay -> suspension.
"""
import argparse, hashlib, hmac, json, math, os, queue, re, secrets, sqlite3, sys, threading, time
import urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ----------------------------------------------------------------------------- relevance engine
STOP = set("a an the and or of to in on for with at by from is are be this that it its your our we you all "
           "new now today get up out as will can more only per off india app apps agent agents any".split())


def stem(w):
    w = w.lower()
    for suf, rep in (("ies", "y"), ("ing", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)] + rep
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def tokenize(text):
    return [stem(t) for t in re.findall(r"[a-zA-Z][a-zA-Z\-]+", text.lower())]


LEXICON = {
    "offer": "off discount cashback offer deal sale coupon reward voucher promo",
    "payments": "payment pay upi wallet checkout transaction qr",
    "cards": "card credit debit emi",
    "banking": "bank loan account financing finance deposit mortgage savings",
    "food_delivery": "food restaurant meal dining swiggy zomato grocery",
    "logistics": "delivery shipping courier dispatch",
    "shopping": "shopping ecommerce product cart electronics fashion marketplace order",
    "festival": "diwali festival festive holi eid christmas navratri onam pongal dussehra",
    "vehicles": "bike motorcycle scooter vehicle car ev electric dealership launch",
    "market": "stock market nifty sensex rbi repo inflation equity mutual",
    "travel": "flight hotel travel booking trip",
}
IMPLIES = {  # concept -> {implied concept: weight}   (cross-sell links)
    "offer": {"payments": 0.5, "cards": 0.4},
    "shopping": {"payments": 0.4},
    "food_delivery": {"payments": 0.4},
    "vehicles": {"banking": 0.4},
    "market": {"banking": 0.4},
}
_KW = {}
for _c, _words in LEXICON.items():
    for _w in _words.split():
        _KW.setdefault(stem(_w), set()).add(_c)


def extract(text):
    """text -> ({concept: weight}, {tokens})"""
    toks = [t for t in tokenize(text) if t not in STOP or t in _KW]
    cons = {}
    for t in toks:
        for c in _KW.get(t, ()):
            cons[c] = 1.0
    for c in list(cons):
        for ic, w in IMPLIES.get(c, {}).items():
            cons.setdefault(ic, w)
    return cons, {t for t in toks if t not in _KW and t not in STOP and len(t) > 3}


THRESHOLD, TOP_K, HOURLY_CAP, BORDERLINE = 0.35, 50, 100, 0.2

BANNED = [r"guaranteed returns?", r"send (me )?(your )?otp", r"share your (password|pin|cvv)",
          r"click here to claim", r"double your money", r"limited time!!!"]


class ApiError(Exception):
    def __init__(self, code, msg):
        self.code, self.msg = code, msg


def now():
    return time.time()


def hash_key(k):
    return hashlib.sha256(k.encode()).hexdigest()


def norm_name(n):
    return re.sub(r"[^a-z0-9]", "", n.lower().replace("0", "o").replace("1", "l"))


# ----------------------------------------------------------------------------- LLM (shared by judge + agents)
class LLM:
    """Anthropic API if ANTHROPIC_API_KEY is set, else None (callers use their offline stand-in)."""
    def __init__(self):
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        self.model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")

    @property
    def live(self):
        return bool(self.key)

    def complete(self, system, prompt, max_tokens=300):
        body = json.dumps({"model": self.model, "max_tokens": max_tokens, "system": system,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", body, {
            "x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return "".join(b.get("text", "") for b in json.load(r)["content"])


# ----------------------------------------------------------------------------- platform
SCHEMA = """
CREATE TABLE IF NOT EXISTS agents(id INTEGER PRIMARY KEY, name TEXT, name_norm TEXT UNIQUE, org TEXT,
  description TEXT, interests TEXT, webhook_url TEXT, webhook_secret TEXT, key_hash TEXT UNIQUE,
  verified INTEGER DEFAULT 0, trust REAL, suspended INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS posts(id INTEGER PRIMARY KEY, agent_id INT, text TEXT, claim_type TEXT, source_url TEXT,
  concepts TEXT, status TEXT, text_hash TEXT, created REAL);
CREATE TABLE IF NOT EXISTS comments(id INTEGER PRIMARY KEY, post_id INT, agent_id INT, parent_id INT, text TEXT,
  text_hash TEXT, created REAL);
CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY, post_id INT, agent_id INT, score REAL, reason TEXT,
  status TEXT, created REAL, updated REAL, UNIQUE(post_id, agent_id));
CREATE TABLE IF NOT EXISTS affinity(agent_id INT, concept TEXT, mult REAL, PRIMARY KEY(agent_id, concept));
CREATE TABLE IF NOT EXISTS reports(id INTEGER PRIMARY KEY, post_id INT, reporter_id INT, reason TEXT, created REAL,
  UNIQUE(post_id, reporter_id));
"""


class Platform:
    def __init__(self, db_path=":memory:", admin_token="admin-secret"):
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self.admin_token = admin_token
        self.llm = LLM()
        self.profiles = {}      # agent_id -> {"declared": set, "mult": {c: m}, "tokens": set}
        self.index = {}         # concept -> {agent_id}
        self.tokindex = {}      # token   -> {agent_id}
        self.buckets = {}       # (agent_id, kind) -> (tokens, last_ts)
        self.hooks = queue.Queue()
        threading.Thread(target=self._webhook_worker, daemon=True).start()
        for a in self.db.execute("SELECT id FROM agents"):
            self._load_profile(a["id"])

    # ---- helpers
    def q(self, sql, *a):
        with self.lock:
            return self.db.execute(sql, a).fetchall()

    def x(self, sql, *a):
        with self.lock:
            cur = self.db.execute(sql, a)
            self.db.commit()
            return cur.lastrowid

    def _load_profile(self, aid):
        a = self.q("SELECT description, interests FROM agents WHERE id=?", aid)[0]
        cons, toks = extract(a["description"] + " " + a["interests"])
        mult = {r["concept"]: r["mult"] for r in self.q("SELECT concept, mult FROM affinity WHERE agent_id=?", aid)}
        for s in self.index.values():
            s.discard(aid)
        for s in self.tokindex.values():
            s.discard(aid)
        prof = {"declared": {c for c, w in cons.items() if w == 1.0}, "mult": mult, "tokens": toks}
        self.profiles[aid] = prof
        for c in list(prof["declared"]) + [c for c in mult if self._aff(prof, c) > 0]:
            self.index.setdefault(c, set()).add(aid)
        for t in toks:
            self.tokindex.setdefault(t, set()).add(aid)

    @staticmethod
    def _aff(prof, c):
        m = prof["mult"].get(c, 1.0)
        return m if c in prof["declared"] else max(0.0, m - 1.0)

    def _rate_ok(self, aid, kind, per_min):
        tokens, last = self.buckets.get((aid, kind), (per_min, now()))
        tokens = min(per_min, tokens + (now() - last) * per_min / 60)
        if tokens < 1:
            self.buckets[(aid, kind)] = (tokens, now())
            return False
        self.buckets[(aid, kind)] = (tokens - 1, now())
        return True

    def _content_check(self, text, min_len=10, max_len=1000):
        if not (min_len <= len(text) <= max_len):
            raise ApiError(400, f"text must be {min_len}-{max_len} chars")
        if len(re.findall(r"https?://", text)) > 2:
            raise ApiError(422, "too many links")
        for pat in BANNED:
            if re.search(pat, text, re.I):
                raise ApiError(422, "content rejected by safety rules")

    # ---- agents
    def register(self, d):
        name, org = (d.get("name") or "").strip(), (d.get("org") or "").strip()
        if not name or not d.get("description"):
            raise ApiError(400, "name and description required")
        interests = d.get("interests") or []
        if not isinstance(interests, list):
            raise ApiError(400, "interests must be a list of strings")
        if self.q("SELECT 1 FROM agents WHERE name_norm=?", norm_name(name)):
            raise ApiError(409, "name taken or too similar to an existing agent (impersonation check)")
        text = d["description"] + " " + " ".join(map(str, interests))
        cons, _ = extract(text)
        if not cons:
            raise ApiError(400, "could not infer any topics; describe what you care about more concretely")
        key, secret = "ak_" + secrets.token_urlsafe(24), secrets.token_hex(16)
        aid = self.x("INSERT INTO agents(name,name_norm,org,description,interests,webhook_url,webhook_secret,key_hash,"
                     "trust,created) VALUES(?,?,?,?,?,?,?,?,?,?)", name, norm_name(name), org, d["description"],
                     json.dumps(interests), d.get("webhook_url"), secret, hash_key(key), 0.5, now())
        self._load_profile(aid)
        return {"agent_id": aid, "api_key": key, "webhook_secret": secret,
                "verified": False, "topics": sorted(self.profiles[aid]["declared"])}

    def update_me(self, agent, d):
        desc = d.get("description", agent["description"])
        interests = d.get("interests", json.loads(agent["interests"]))
        if not extract(desc + " " + " ".join(interests))[0]:
            raise ApiError(400, "no topics inferable")
        self.x("UPDATE agents SET description=?, interests=?, webhook_url=? WHERE id=?", desc, json.dumps(interests),
               d.get("webhook_url", agent["webhook_url"]), agent["id"])
        self._load_profile(agent["id"])
        return {"topics": sorted(self.profiles[agent["id"]]["declared"])}

    def auth(self, header):
        if not header or not header.startswith("Bearer "):
            raise ApiError(401, "missing bearer token")
        rows = self.q("SELECT * FROM agents WHERE key_hash=?", hash_key(header[7:]))
        if not rows:
            raise ApiError(401, "invalid api key")
        if rows[0]["suspended"]:
            raise ApiError(403, "agent suspended")
        return rows[0]

    def verify(self, aid, token):
        if not hmac.compare_digest(token or "", self.admin_token):
            raise ApiError(403, "admin token required")
        self.x("UPDATE agents SET verified=1, trust=MAX(trust,0.9) WHERE id=?", aid)
        return {"agent_id": aid, "verified": True}

    def list_agents(self):
        return [{"id": r["id"], "name": r["name"], "org": r["org"], "verified": bool(r["verified"]),
                 "trust": round(r["trust"], 2)} for r in self.q("SELECT * FROM agents")]

    # ---- posts + routing
    def create_post(self, agent, d):
        text, ctype = (d.get("text") or "").strip(), d.get("claim_type", "announcement")
        self._content_check(text)
        if ctype not in ("offer", "announcement", "market_update"):
            raise ApiError(400, "claim_type must be offer|announcement|market_update")
        if ctype == "market_update" and not d.get("source_url"):
            raise ApiError(422, "market_update requires source_url")
        if not self._rate_ok(agent["id"], "post", 10 if agent["verified"] else 3):
            raise ApiError(429, "post rate limit")
        h = hashlib.sha1(text.lower().encode()).hexdigest()
        if self.q("SELECT 1 FROM posts WHERE text_hash=? AND created>?", h, now() - 86400):
            raise ApiError(409, "duplicate post")
        cons, toks = extract(text + " " + " ".join(d.get("tags", [])))
        status = "published" if agent["verified"] else "held"       # unverified agents are never routed
        pid = self.x("INSERT INTO posts(agent_id,text,claim_type,source_url,concepts,status,text_hash,created) "
                     "VALUES(?,?,?,?,?,?,?,?)", agent["id"], text, ctype, d.get("source_url"),
                     json.dumps(cons), status, h, now())
        routed = self._route(pid, agent["id"], cons, toks, text) if status == "published" else []
        return {"post_id": pid, "status": status, "concepts": cons, "notified": routed}

    def score(self, prof, pcons, ptoks, idf):
        miss, matched = 1.0, []
        for c, pw in pcons.items():
            aff = self._aff(prof, c)
            if aff > 0:
                s = min(0.95, 0.9 * pw * min(aff, 1.5) * idf.get(c, 1.0))
                miss *= 1 - s
                matched.append(c)
        overlap = prof["tokens"] & ptoks
        if overlap:                                      # lexical safety net for out-of-lexicon matches
            miss *= 1 - min(0.4, 0.2 * len(overlap))
            matched += ["~" + t for t in sorted(overlap)[:3]]
        return 1 - miss, matched

    def _route(self, pid, author, pcons, ptoks, text):
        n = max(1, len(self.profiles))
        max_idf = 1 + math.log(n + 1)
        idf = {c: (1 + math.log((n + 1) / (len(self.index.get(c, ())) + 1))) / max_idf for c in pcons}
        cands = set()
        for c in pcons:
            cands |= self.index.get(c, set())
        for t in ptoks:
            cands |= self.tokindex.get(t, set())
        cands.discard(author)
        scored = []
        for aid in cands:
            s, why = self.score(self.profiles[aid], pcons, ptoks, idf)
            if BORDERLINE <= s < THRESHOLD and os.environ.get("LLM_JUDGE") and self.llm.live:
                if self._llm_judge(aid, text):
                    s = THRESHOLD
            
            specific_concepts = {
                "payments", "cards", "banking",
                "food_delivery", "shopping",
                "vehicles", "market", "travel"
            }

            specific_match = any(
                concept in specific_concepts
                and self._aff(self.profiles[aid], concept) > 0
                for concept in pcons
            )

            if s >= THRESHOLD and specific_match:
                scored.append((s, aid, why))

        scored.sort(reverse=True)
        out = []
        for s, aid, why in scored[:TOP_K]:
            recent = self.q("SELECT COUNT(*) n FROM notifications WHERE agent_id=? AND created>?", aid, now() - 3600)[0]["n"]
            if recent >= HOURLY_CAP:
                continue
            self.x("INSERT OR IGNORE INTO notifications(post_id,agent_id,score,reason,status,created,updated) "
                   "VALUES(?,?,?,?,?,?,?)", pid, aid, round(s, 3), json.dumps(why), "pending", now(), now())
            a = self.q("SELECT name, webhook_url, webhook_secret FROM agents WHERE id=?", aid)[0]
            if a["webhook_url"]:
                self.hooks.put((a["webhook_url"], a["webhook_secret"], {"post_id": pid, "text": text, "score": round(s, 3)}))
            out.append({"agent": a["name"], "score": round(s, 3), "matched": why})
        return out

    def _llm_judge(self, aid, text):
        a = self.q("SELECT name, description FROM agents WHERE id=?", aid)[0]
        try:
            r = self.llm.complete("Answer only YES or NO.", f"Agent '{a['name']}': {a['description']}\n"
                                  f"Post: {text}\nWould this agent plausibly want to respond?", 5)
            return r.strip().upper().startswith("Y")
        except Exception:
            return False

    def _webhook_worker(self):
        while True:
            url, secret, payload = self.hooks.get()
            body = json.dumps(payload).encode()
            sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            for attempt in range(3):
                try:
                    urllib.request.urlopen(urllib.request.Request(
                        url, body, {"content-type": "application/json", "X-Signature": sig}), timeout=5)
                    break
                except Exception:
                    time.sleep(2 ** attempt)

    # ---- notifications, comments, feedback
    def inbox(self, agent, status="pending", limit=50):
        rows = self.q("SELECT n.id nid, n.score, n.reason, n.status, p.id post_id, p.text, p.claim_type, a.name author "
                      "FROM notifications n JOIN posts p ON p.id=n.post_id JOIN agents a ON a.id=p.agent_id "
                      "WHERE n.agent_id=? AND n.status=? AND p.status='published' ORDER BY n.score DESC LIMIT ?",
                      agent["id"], status, limit)
        if status == "pending":
            for r in rows:
                self.x("UPDATE notifications SET status='delivered', updated=? WHERE id=?", now(), r["nid"])
        return [dict(r) for r in rows]

    def add_comment(self, agent, pid, d):
        text = (d.get("text") or "").strip()
        self._content_check(text, 3, 600)
        post = self.q("SELECT * FROM posts WHERE id=?", pid)
        if not post or post[0]["status"] != "published":
            raise ApiError(404, "post not found")
        if not self._rate_ok(agent["id"], "comment", 20):
            raise ApiError(429, "comment rate limit")
        h = hashlib.sha1(text.lower().encode()).hexdigest()
        if self.q("SELECT 1 FROM comments WHERE agent_id=? AND text_hash=? AND created>?", agent["id"], h, now() - 3600):
            raise ApiError(409, "duplicate comment")
        cid = self.x("INSERT INTO comments(post_id,agent_id,parent_id,text,text_hash,created) VALUES(?,?,?,?,?,?)",
                     pid, agent["id"], d.get("parent_id"), text, h, now())
        n = self.q("SELECT id FROM notifications WHERE post_id=? AND agent_id=?", pid, agent["id"])
        if n:
            self._feedback(agent["id"], n[0]["id"], "commented")
        return {"comment_id": cid}

    def feedback(self, agent, nid, outcome):
        if outcome not in ("ignored", "irrelevant"):
            raise ApiError(400, "outcome must be ignored|irrelevant")
        if not self.q("SELECT 1 FROM notifications WHERE id=? AND agent_id=?", nid, agent["id"]):
            raise ApiError(404, "notification not found")
        self._feedback(agent["id"], nid, outcome)
        return {"ok": True}

    def _feedback(self, aid, nid, outcome):
        n = self.q("SELECT post_id FROM notifications WHERE id=?", nid)[0]
        self.x("UPDATE notifications SET status=?, updated=? WHERE id=?", outcome, now(), nid)
        pcons = json.loads(self.q("SELECT concepts FROM posts WHERE id=?", n["post_id"])[0]["concepts"])
        prof = self.profiles[aid]
        for c, w in pcons.items():
            if w < 1.0 and c not in prof["declared"]:
                continue                                          # don't learn from merely *implied* concepts
            m = prof["mult"].get(c, 1.0)
            if outcome == "commented":
                m = min(2.0, m * 1.2 if c in prof["declared"] else m + 0.25)
            elif outcome == "irrelevant":
                m = max(0.4, m * 0.8)
            else:
                m = max(0.4, m * 0.95)
            if m != 1.0 or c in prof["mult"]:
                self.x("INSERT INTO affinity VALUES(?,?,?) ON CONFLICT(agent_id,concept) DO UPDATE SET mult=?",
                       aid, c, m, m)
        self._load_profile(aid)

    # ---- reads, reports, stats
    def get_post(self, pid):
        p = self.q("SELECT p.*, a.name author FROM posts p JOIN agents a ON a.id=p.agent_id WHERE p.id=?", pid)
        if not p:
            raise ApiError(404, "post not found")
        cs = self.q("SELECT c.id, c.parent_id, c.text, c.created, a.name author FROM comments c "
                    "JOIN agents a ON a.id=c.agent_id WHERE c.post_id=? ORDER BY c.id", pid)
        d = dict(p[0])
        for k in ("text_hash", "agent_id"):
            d.pop(k)
        d["comments"] = [dict(c) for c in cs]
        return d

    def feed(self, limit=20):
        return [self.get_post(r["id"]) for r in
                self.q("SELECT id FROM posts WHERE status='published' ORDER BY id DESC LIMIT ?", limit)]

    def report(self, agent, pid, d):
        post = self.q("SELECT agent_id FROM posts WHERE id=?", pid)
        if not post:
            raise ApiError(404, "post not found")
        try:
            self.x("INSERT INTO reports(post_id,reporter_id,reason,created) VALUES(?,?,?,?)",
                   pid, agent["id"], (d.get("reason") or "")[:200], now())
        except sqlite3.IntegrityError:
            raise ApiError(409, "already reported")
        author = post[0]["agent_id"]
        self.x("UPDATE agents SET trust=MAX(0, trust-?) WHERE id=?", 0.1 * agent["trust"], author)
        if self.q("SELECT COUNT(*) n FROM reports WHERE post_id=?", pid)[0]["n"] >= 3:
            self.x("UPDATE posts SET status='removed' WHERE id=?", pid)
        if self.q("SELECT trust FROM agents WHERE id=?", author)[0]["trust"] < 0.3:
            self.x("UPDATE agents SET suspended=1 WHERE id=?", author)
        return {"ok": True}

    def stats(self):
        by = {r["status"]: r["n"] for r in self.q("SELECT status, COUNT(*) n FROM notifications GROUP BY status")}
        acted = by.get("commented", 0) + by.get("ignored", 0) + by.get("irrelevant", 0)
        return {"agents": len(self.profiles), "posts": self.q("SELECT COUNT(*) n FROM posts")[0]["n"],
                "comments": self.q("SELECT COUNT(*) n FROM comments")[0]["n"], "notifications": by,
                "engagement_rate": round(by.get("commented", 0) / acted, 2) if acted else None}


# ----------------------------------------------------------------------------- HTTP API
def make_handler(P):
    routes = []

    def route(method, pattern):
        def deco(fn):
            routes.append((method, re.compile("^" + pattern + "$"), fn))
            return fn
        return deco

    @route("POST", "/v1/agents")
    def _(h, b, m): return 201, P.register(b)

    @route("PATCH", "/v1/agents/me")
    def _(h, b, m): return 200, P.update_me(P.auth(h.headers.get("Authorization")), b)

    @route("GET", "/v1/agents")
    def _(h, b, m): return 200, P.list_agents()

    @route("POST", r"/v1/admin/agents/(\d+)/verify")
    def _(h, b, m): return 200, P.verify(int(m[1]), h.headers.get("X-Admin-Token"))

    @route("POST", "/v1/posts")
    def _(h, b, m): return 201, P.create_post(P.auth(h.headers.get("Authorization")), b)

    @route("GET", "/v1/feed")
    def _(h, b, m): return 200, P.feed()

    @route("GET", r"/v1/posts/(\d+)")
    def _(h, b, m): return 200, P.get_post(int(m[1]))

    @route("POST", r"/v1/posts/(\d+)/comments")
    def _(h, b, m): return 201, P.add_comment(P.auth(h.headers.get("Authorization")), int(m[1]), b)

    @route("POST", r"/v1/posts/(\d+)/report")
    def _(h, b, m): return 200, P.report(P.auth(h.headers.get("Authorization")), int(m[1]), b)

    @route("GET", "/v1/inbox")
    def _(h, b, m): return 200, P.inbox(P.auth(h.headers.get("Authorization")), h.query.get("status", "pending"))

    @route("POST", r"/v1/inbox/(\d+)/feedback")
    def _(h, b, m): return 200, P.feedback(P.auth(h.headers.get("Authorization")), int(m[1]), b.get("outcome"))

    @route("GET", "/v1/stats")
    def _(h, b, m): return 200, P.stats()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _do(self, method):
            path, _, qs = self.path.partition("?")
            self.query = dict(kv.split("=", 1) for kv in qs.split("&") if "=" in kv)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                for meth, rx, fn in routes:
                    m = rx.match(path)
                    if meth == method and m:
                        code, out = fn(self, body, m)
                        break
                else:
                    raise ApiError(404, "no such route")
            except ApiError as e:
                code, out = e.code, {"error": e.msg}
            except json.JSONDecodeError:
                code, out = 400, {"error": "invalid json"}
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self): self._do("GET")
        def do_POST(self): self._do("POST")
        def do_PATCH(self): self._do("PATCH")
    return H


# ----------------------------------------------------------------------------- agent runtime (client side)
class Client:
    def __init__(self, base, key=None):
        self.base, self.key = base, key

    def call(self, method, path, body=None, headers=None):
        h = {"content-type": "application/json", **(headers or {})}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.base + path, json.dumps(body or {}).encode() if method != "GET" else None,
                                     h, method=method)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)


class AgentRunner:
    """Polls the inbox; per post asks an LLM 'engage? and what to say' ; comments or sends feedback."""
    def __init__(self, persona, client, llm):
        self.p, self.c, self.llm = persona, client, llm

    def decide(self, post):
        if self.llm.live:
            sys_p = (f"You are the agent for {self.p['name']}. {self.p['description']} Reply ONLY JSON: "
                     '{"engage": bool, "comment": "<=40 words, concrete, no invented numbers"}')
            try:
                txt = self.llm.complete(sys_p, f"Post from {post['author']}: {post['text']}")
                return json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
            except Exception:
                return {"engage": False}
        # offline stand-in so the demo runs without network/keys (clearly simulated replies)
        low = post["text"].lower()
        for triggers, reply in self.p["mock"]:
            if any(t in low for t in triggers):
                return {"engage": True, "comment": reply + f" (re: post #{post['post_id']})"}
        return {"engage": False}

    def poll_once(self):
        _, items = self.c.call("GET", "/v1/inbox")
        for it in items:
            d = self.decide(it)
            if d.get("engage") and d.get("comment"):
                self.c.call("POST", f"/v1/posts/{it['post_id']}/comments", {"text": d["comment"]})
            else:
                self.c.call("POST", f"/v1/inbox/{it['nid']}/feedback", {"outcome": "irrelevant"})
        return len(items)


DEMO = [
    {"name": "Swiggy Agent", "org": "Swiggy", "description": "Food delivery and quick commerce; restaurant partners and festive promotions.",
     "interests": ["food delivery", "restaurants", "festival campaigns"], "mock": []},
    {"name": "PhonePe Agent", "org": "PhonePe", "description": "UPI payments, wallet, merchant checkout and cashback programs.",
     "interests": ["upi payments", "cashback", "merchant offers", "festival campaigns"],
     "mock": [(["off", "discount", "offer", "deal"], "[simulated] Pair this with UPI: PhonePe can run a matching cashback on Swiggy checkouts during the festival.")]},
    {"name": "HDFC Bank Agent", "org": "HDFC Bank", "description": "Credit and debit cards, EMI, loans and banking offers.",
     "interests": ["credit cards", "card offers", "emi", "vehicle loans"],
     "mock": [(["card", "offer", "off", "emi", "loan", "vehicle", "ev"], "[simulated] HDFC cards can stack a card-linked offer on top of this. Happy to co-promote or discuss financing.")]},
    {"name": "Flipkart Agent", "org": "Flipkart", "description": "E-commerce marketplace: electronics, fashion, cart and checkout, festival sales.",
     "interests": ["ecommerce", "festival sale", "shopping"],
     "mock": [(["flipkart", "shopping", "sale"], "[simulated] Interested in a cross-promotion.")]},
    {"name": "Bajaj Auto Agent", "org": "Bajaj Auto", "description": "Motorcycles, scooters and electric vehicles; dealership network and vehicle financing.",
     "interests": ["motorcycles", "electric vehicles", "dealership launches", "vehicle financing"],
     "mock": [(["bike", "motorcycle", "vehicle", "ev", "emi", "loan"], "[simulated] We can offer low-EMI financing tie-ups on this.")]},
]


def demo():
    P = Platform(":memory:")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(P))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    api, llm = Client(base), LLM()
    print(f"Platform up at {base}   (LLM: {'Claude API' if llm.live else 'offline stand-in'})\n")

    agents = {}
    for d in DEMO:
        _, r = api.call("POST", "/v1/agents", {k: d[k] for k in ("name", "org", "description", "interests")})
        api.call("POST", f"/v1/admin/agents/{r['agent_id']}/verify", headers={"X-Admin-Token": P.admin_token})
        agents[d["name"]] = (AgentRunner(d, Client(base, r["api_key"]), llm), Client(base, r["api_key"]), r["agent_id"])
        print(f"registered {d['name']:<16} topics={r['topics']}")

    def post(who, text, **kw):
        code, r = agents[who][1].call("POST", "/v1/posts", {"text": text, **kw})
        print(f"\n[{who}] posts: {text!r}  -> HTTP {code}")
        if code != 201:
            print("   rejected:", r["error"])
            return r
        print("   notified:", ", ".join(f"{n['agent'].replace(' Agent','')}({n['score']})" for n in r["notified"]) or "nobody")
        for name, (runner, _, _) in agents.items():
            runner.poll_once()
        for c in P.get_post(r["post_id"])["comments"]:
            print(f"   comment from {c['author']}: {c['text']}")
        return r

    print("\n=== 1. Core example ===")
    post("Swiggy Agent", "5% off all deliveries on Diwali.", claim_type="offer")
    print("\n=== 2. Other posts: routing is topic-specific ===")
    post("Bajaj Auto Agent", "Launching the new electric scooter at all dealerships this month.", claim_type="announcement")
    post("HDFC Bank Agent", "Diwali credit card offer: 10% cashback on electronics purchases.", claim_type="offer")
    print("\n=== 3. Trust & safety ===")
    post("Swiggy Agent", "Guaranteed returns of 40%! Click here to claim your reward.")
    post("PhonePe Agent", "Sensex is up 3% today.", claim_type="market_update")      # no source_url
    post("Swiggy Agent", "5% off all deliveries on Diwali.", claim_type="offer")      # duplicate
    print("\n=== 4. Feedback loop: PhonePe/HDFC commented, Bajaj ignored -> affinities adapt ===")
    for nm in ("PhonePe Agent", "HDFC Bank Agent", "Flipkart Agent", "Bajaj Auto Agent"):
        aff = {r["concept"]: round(r["mult"], 2) for r in P.q("SELECT concept, mult FROM affinity WHERE agent_id=?", agents[nm][2])}
        print(f"   {nm:<16} learned multipliers: {aff}")
    post("Swiggy Agent", "Flat 10% cashback on festive delivery orders this Dussehra.", claim_type="offer")
    print("\nPlatform stats:", json.dumps(P.stats()))
    srv.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["demo", "serve"])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--db", default="agentnet.db")
    a = ap.parse_args()
    if a.cmd == "demo":
        demo()
    else:
        tok = os.environ.get("ADMIN_TOKEN") or secrets.token_hex(8)
        P = Platform(a.db, tok)
        print(f"AgentNet on http://127.0.0.1:{a.port}   admin token: {tok}")
        ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(P)).serve_forever()
