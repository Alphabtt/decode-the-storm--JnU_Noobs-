"""Decode the Storm controller: rolling-horizon fleet planner (large-neighbourhood search over hub-to-hub trips)."""
from __future__ import annotations

import math
import random

P = {
    "lam": 9.0,       # reward units one drone-tick is worth (opportunity cost of time)
    "kb": 0.7,        # share of lam/9 credited per battery unit left at the end of a plan
    "ce": 0.6,        # reward units per battery unit (efficiency term)
    "cw": 0.0145,     # reward units per unit of useful work (efficiency term)
    "late": 0.3214,   # 0.5*450/700
    "eb": 0.0857,     # 60/700
    "res": 3.0,       # battery reserve
    "seed": 23,
    "tn": 12, "tq": 3, "dg": 0.0,   # flight simulation: exact within tn ticks, start rounded to tq ticks after that; smallest gain worth a detour
    "iters": 40, "wmax": 4.5, "wtick": 0.15, "wmin": 0.008, "wf": 2.0, "whard": 8.0, "itmin": 8,   # search effort; limits on counted work per map and per tick (seconds of CPU on the test machine)
    "dc": 1,                 # 1: give up loaded cargo when its delivery is not worth crossing a no-fly zone
    "far": 1,                # 1: land on the far side of the delivery disc when the near side is in a storm or no-fly zone
    "ki": 1,                 # 1: keep the least bad route of a drone for which nothing is safe
    "zw": 35,                # wait at a hub inside a no-fly zone when the zone ends within this many ticks
    "ofr": 3,                # offer a rejected order again every ofr ticks
    "temp": 12.0,
    "scan": 0.35,
    "tz0": 185.0, "tz1": 228.0,   # opportunity cost fades out between these ticks
    "depoff": 10.0,
    "mix": "",
    "hs": 0.30, "rs": 0.42,     # budget shares of HEAVY and RUNNER in the draft (rest: SCOUT)
    "hm": 0,                 # 1: home hubs in proportion to charging pads
    "lo": 640, "rs0": 0.6,              # below a budget of lo: RUNNER share, no HEAVY
    "tv": 1.0, "rel": 30.0, "bout": 0.5,
    "L0": 11.0, "q": 0.6, "Hz": 25, "xw": 0.6, "al": 0.5,   # near-term value of an available drone given who else is available
    "cs": 0.0,               # class scarcity exponent (demand share / supply share of a class)
    "kb2": 0.7, "bs": 0.45,  # battery credit above the share bs of the capacity
    "to": 0.0,               # outage penalty when choosing the final hub
    "via": 1, "vr": 1.2, "vd": 30.0,   # hub stops with cargo on board (recharge / extra pickup on the way)
    "mS": 1.0, "mR": 1.0, "mH": 1.0,
    "esc": 1, "sf": 1,       # leave storms by the short way; smallest shortfall when nothing is safe
    "pr": 1,                 # plan around charging pads that other drones are going to use
}
STRICT = False
hypot = math.hypot
sqrt = math.sqrt
ceil = math.ceil
NEG = -1e9
CLS = ("SCOUT", "RUNNER", "HEAVY")
PW = {"STANDARD": 1.0, "URGENT": 2.0, "CRITICAL": 4.0}
TMAX = 240
DW = (47.45, 54.19, 35.64, -2.742, -2.465, -0.258, -2.636, -0.168, -0.584)   # draft surface: S, R, H, SS, RR, HH, SR, SH, RH
SIM = ((1.0, 0.6, 0.25), (0.5, 1.0, 0.4), (0.1, 0.3, 1.0))   # how much class j competes with class i for orders at a hub
RD = 19.95   # delivery radius with margin
RH = 24.95   # dock radius with margin


class SkyFleetController:
    # ------------------------------------------------------------------ draft
    def select_fleet(self, config):
        if STRICT: return self._draft(config)
        try: return self._draft(config)
        except Exception: return None      # the engine then uses the default fleet of the map

    def _draft(self, config):
        B = int(config["fleet_budget"]); hubs = [h["id"] for h in config["hubs"]]; mx = int(config["max_fleet_size"])
        sp = config["drone_specs"]; cS, cR, cH = (max(1, int(sp[c]["cost"])) for c in CLS)
        if P["mix"]: nS, nR, nH = (int(q) for q in P["mix"].split("/"))
        else:
            best = None; fit = 700 <= B <= 1300 and (cS, cR, cH) == (80, 110, 150)
            # very small budgets: more drones beat bigger drones (measured at 500 and 600); from 640 on one HEAVY is the safer choice
            hs, rs = (0.0, P["rs0"]) if B < P["lo"] else (P["hs"], P["rs"])
            for nH in range(B // cH + 1):
                for nR in range((B - nH * cH) // cR + 1):
                    nS = min(mx - nH - nR, (B - nH * cH - nR * cR) // cS)
                    if nS < 0 or nS + nR + nH < 1: continue
                    if fit and nH > 0:
                        # expected score surface fitted on about 2400 simulated games with random mixes
                        q = -(DW[0] * nS + DW[1] * nR + DW[2] * nH + DW[3] * nS * nS + DW[4] * nR * nR + DW[5] * nH * nH
                              + DW[6] * nS * nR + DW[7] * nS * nH + DW[8] * nR * nH)
                    else:
                        q = 1e6 + abs(nH * cH / B - hs) + abs(nR * cR / B - rs) + 3.0 * (B - nH * cH - nR * cR - nS * cS) / B
                    if best is None or (q, nH, nR) < best[0]: best = ((q, nH, nR), nS, nR, nH)
            if best is None or not hubs: return None      # nothing affordable: the engine then uses the default fleet
            nS, nR, nH = best[1:]
        # home hubs: never one without charging pads; with hm=1 hubs with more pads get more drones
        pads = {h["id"]: int(h.get("charge_pads", 1)) for h in config["hubs"]}; ok = [h for h in hubs if pads[h] > 0] or hubs
        if P["hm"]:
            seq = []; cn = {h: 0 for h in ok}
            for _ in range(nS + nR + nH):
                h = min(ok, key=lambda q: ((cn[q] + 1.0) / max(1, pads[q]) if P["hm"] == 1 else cn[q] + 1.0, ok.index(q))); cn[h] += 1; seq.append(h)
            hubs = seq
        else: hubs = ok
        out = []; k = 0; nh = len(hubs)
        # spread every class over the hubs; heavies first in execution order
        for cl, n in (("HEAVY", nH), ("RUNNER", nR), ("SCOUT", nS)):
            for i in range(n):
                out.append({"drone_class": cl, "home_hub": hubs[k % nh]}); k += 1
        return out

    # ------------------------------------------------------------------ init
    def __init__(self, config):
        sp = config["drone_specs"]
        self.SPD = [sp[c]["max_speed"] for c in CLS]; self.CAP = [sp[c]["max_payload"] for c in CLS]
        self.BMX = [sp[c]["max_battery"] for c in CLS]; self.BAS = [sp[c]["base_drain"] for c in CLS]
        self.SEN = [sp[c]["sensor_radius"] for c in CLS]
        self.hid = [h["id"] for h in config["hubs"]]; self.hix = {h: i for i, h in enumerate(self.hid)}
        self.hx = [float(h["x"]) for h in config["hubs"]]; self.hy = [float(h["y"]) for h in config["hubs"]]
        self.pads = [int(h["charge_pads"]) for h in config["hubs"]]; self.nh = len(self.hid)
        self.rng = random.Random(P["seed"])
        self.oid = {}; self.on = []
        self.ox = []; self.oy = []; self.ow = []; self.oh = []; self.ov = []; self.od = []; self.oe = []
        self.via = []
        self.osp = []; self.orr = []; self.ofl = []; self.ouc = []; self.owk = []; self.act = []; self.term = []
        self.did = [d["id"] for d in config["drones"]]; self.nd = len(self.did)
        self.dc = [CLS.index(d["drone_class"]) for d in config["drones"]]
        self.R = [((),) for _ in self.did]
        self.offd = {}; self.lpen = 0.0; self.PH = []; self.wk = 0.0; self.wind = {}; self.sig = None; self.eco = 0; self.fin = None; self.fh = {}
        self.surge = {}; self.lastr = {}; self.tgt = {}
        self.padb = [None] * self.nd; self.pb = None; self.rec = None; self.chev = {}
        self.bo = [dict() for _ in self.hid]
        self.segc = {}; self.flc = {}
        self.dem = [1300.0, 1550.0, 1250.0]   # value demanded from each class so far (prior: about 15 orders)
        self.cnt = [0] * self.nh; self.av = [(0, 0)] * self.nd
        L = P["lam"]; a, b = P["tz0"], P["tz1"]
        self.LAM = [L * (1.0 if t < a else max(0.0, (b - t) / (b - a))) for t in range(420)]
        self.CL = [0.0]
        for t in range(419): self.CL.append(self.CL[-1] + self.LAM[t])

    # ------------------------------------------------------------------ forecast
    def _env(self, st):
        now = st["tick"]
        W = self.wind
        W.setdefault(now, None)
        w0 = (st["wind"]["vx"], st["wind"]["vy"])
        known = {k: v for k, v in W.items() if v is not None}
        if not known: known[now] = w0
        for w in st["wind_forecast"]: known[w["tick"]] = (w["vx"], w["vy"])
        if 0 not in known and now == 0: known[0] = w0
        self.wind = known
        sg = []
        for s in st["storms"]:
            q = self.surge.setdefault(s["id"], {})
            if s["surge_status"] == "WARNING" and q.get("tg") != s["target_radius"]:
                q["tg"] = s["target_radius"]; q["st"] = now + 10; q["dn"] = None
            elif s["surge_status"] == "SURGE":
                if "tg" not in q: q["tg"] = s["target_radius"]; q["st"] = now; q["dn"] = None
                if q.get("dn") is None and s["radius"] < self.lastr.get(s["id"], 0.0) - 1e-6:
                    q["dn"] = now
            elif s["surge_status"] == "CALM" and "tg" in q:
                q.clear()
            self.lastr[s["id"]] = s["radius"]
            sg.append((s["id"], q.get("tg"), q.get("dn")))
        z = [(z["x"], z["y"], z["radius"], z["start_tick"], z["end_tick"]) for z in st["no_fly_zones"]]
        sig = (len(known), tuple(sg), tuple(z))
        for b in st["hub_blackouts"]:
            self.bo[self.hix[b["hub_id"]]][(b["start_tick"], b["end_tick"])] = 1
        if sig == self.sig: return
        self.sig = sig
        self.segc = {}; self.flc = {}
        N = TMAX + 90
        ts = sorted(known); DX = [0.0] * N; DY = [0.0] * N
        cur = w0; j = 0
        nxt = [N] * N
        for t in range(now, N):
            while j < len(ts) and ts[j] <= t:
                if ts[j] > now: cur = known[ts[j]]
                j += 1
            DX[t] = 0.35 * cur[0]; DY[t] = 0.35 * cur[1]
            nxt[t] = ts[j] if j < len(ts) else N
        CX = [0.0] * (N + 1); CY = [0.0] * (N + 1)
        for t in range(now, N): CX[t + 1] = CX[t] + DX[t]; CY[t + 1] = CY[t] + DY[t]
        self.DX, self.DY, self.CX, self.CY, self.NXT = DX, DY, CX, CY, nxt
        S = []
        for s in st["storms"]:
            q = self.surge[s["id"]]
            X = [0.0] * N; Y = [0.0] * N; Rr = [s["base_radius"]] * N
            x, y, vx, vy = s["x"], s["y"], s["vx"], s["vy"]
            base = s["base_radius"]
            for t in range(now, N):
                X[t] = x; Y[t] = y
                if "tg" in q:
                    tg = q["tg"]
                    if q.get("dn") is not None:
                        k = (s["radius"] - base) / max(1e-6, tg - base) - (t - now) * 0.2
                        r = base + (tg - base) * max(0.0, min(1.0, k))
                    elif t >= q["st"]: r = base + (tg - base) * min(1.0, (t - q["st"]) / 5.0)
                    else: r = base
                    Rr[t] = r
                if t + 1 < N:
                    x += vx + 0.15 / 0.35 * DX[t + 1]; y += vy + 0.15 / 0.35 * DY[t + 1]
                    if x < 0: x = -x; vx = abs(vx)
                    elif x > 1000: x = 2000 - x; vx = -abs(vx)
                    if y < 0: y = -y; vy = abs(vy)
                    elif y > 1000: y = 2000 - y; vy = -abs(vy)
            Rr[now] = s["radius"]
            S.append((X, Y, Rr, max(Rr[now:now + 60])))
        self.S = S; self.Z = z

    # ------------------------------------------------------------------ flight model
    def leg(self, c, x, y, tx, ty, r, t, nx, ny):
        """Minimum-tick flight to the disc (tx,ty,r); landing point biased toward (nx,ny).
        Returns ticks, landing x, y, weight-independent energy, per-kg energy, penalty."""
        dx = tx - x; dy = ty - y
        d = hypot(dx, dy)
        if d <= r + 0.04: return 0, x, y, 0.0, 0.0, 0.0
        v = self.SPD[c]; CX = self.CX; CY = self.CY
        if t >= TMAX:
            n = int((d - r) / v) + 1
            return n, tx, ty, n * self.BAS[c] + 0.035 * d, 0.12 * n, 0.0
        c0 = CX[t]; c1 = CY[t]
        n = int((d - r) / (v + (dx * self.DX[t] + dy * self.DY[t]) / d))
        if n < 1: n = 1
        if t + n >= self.NXT[t]: n = max(1, int((d - r) / (v + 8.0)))
        while True:
            gx = dx - CX[t + n] + c0; gy = dy - CY[t + n] + c1
            R = n * v
            if gx * gx + gy * gy <= (R + r) * (R + r): break
            n += 1
            if n > 75: return 99, tx, ty, 999.0, 0.0, 999.0
        ux = nx - tx; uy = ny - ty
        l = hypot(ux, uy)
        if l > r: ux *= r / l; uy *= r / l
        qx = ux + gx; qy = uy + gy
        if qx * qx + qy * qy > R * R:
            g = hypot(gx, gy)
            k = r / g if g > r else 1.0
            fx = -gx * k; fy = -gy * k
            ax = fx + gx; ay = fy + gy; hx = ux - fx; hy = uy - fy
            A = hx * hx + hy * hy
            if A > 1e-9:
                B = ax * hx + ay * hy; C = ax * ax + ay * ay - R * R
                q = B * B - A * C
                s = (-B + sqrt(q)) / A if q > 0 else 0.0
                if s < 0: s = 0.0
                elif s > 1: s = 1.0
                ux = fx + s * hx; uy = fy + s * hy
            else: ux = fx; uy = fy
        qx = tx + ux; qy = ty + uy
        ex = qx - x; ey = qy - y; L2 = ex * ex + ey * ey
        # hazards
        k = t + (n >> 1)
        for X, Y, Rr, mr in self.S:
            ax = X[k] - x; ay = Y[k] - y
            if L2 > 1e-9:
                u = (ax * ex + ay * ey) / L2
                if u < 0: u = 0.0
                elif u > 1: u = 1.0
                ax -= u * ex; ay -= u * ey
            q = mr + 3.0 * n + 5.0
            if ax * ax + ay * ay < q * q: return self.hleg(c, x, y, tx, ty, r, t, nx, ny, n, qx, qy)
        for zx, zy, zr, zs, ze in self.Z:
            if t <= ze and t + n >= zs:
                ax = zx - x; ay = zy - y
                if L2 > 1e-9:
                    u = (ax * ex + ay * ey) / L2
                    if u < 0: u = 0.0
                    elif u > 1: u = 1.0
                    ax -= u * ex; ay -= u * ey
                q = zr + 5.0
                if ax * ax + ay * ay < q * q: return self.hleg(c, x, y, tx, ty, r, t, nx, ny, n, qx, qy)
        return n, qx, qy, n * self.BAS[c] + 0.035 * sqrt(L2), 0.12 * n, 0.0

    def bad(self, x, y, t):
        """Centre (and kind: 0 storm, 1 zone) of a storm or no-fly zone that covers (x,y) at tick t."""
        for X, Y, Rr, mr in self.S:
            if t < len(Rr):
                ax = X[t] - x; ay = Y[t] - y; q = Rr[t] + 0.5
                if ax * ax + ay * ay <= q * q: return X[t], Y[t], 0
        for zx, zy, zr, zs, ze in self.Z:
            if zs - 1 <= t <= ze and hypot(x - zx, y - zy) <= zr + 0.3: return zx, zy, 1
        return None

    def dleg(self, c, x, y, o, t, nx, ny):
        """Flight to the delivery disc of order o, and the direction its landing point is biased to. A landing point inside a
        storm or no-fly zone is replaced by one on the far side of the disc when that takes no longer."""
        tx = self.ox[o]; ty = self.oy[o]
        q = self.leg(c, x, y, tx, ty, RD, t, nx, ny)
        if P["far"] and 0 < q[0] < 99:
            b = self.bad(q[1], q[2], t + q[0])
            if b is not None:
                l = hypot(tx - b[0], ty - b[1]) or 1.0
                fx = tx + 100.0 * (tx - b[0]) / l; fy = ty + 100.0 * (ty - b[1]) / l
                q2 = self.leg(c, x, y, tx, ty, RD, t, fx, fy)
                if q2[0] <= q[0] + b[2] and self.bad(q2[1], q2[2], t + q2[0]) is None: return q2, fx, fy
        return q, nx, ny

    def hleg(self, c, x, y, tx, ty, r, t, nx, ny, n, qx, qy):
        # far ahead the start tick is rounded down: those flights are planned again, exactly, before they happen
        if t > self.now + P["tn"]: t -= t % P["tq"]
        key = (c, int(x * 4), int(y * 4), int(tx * 4), int(ty * 4), t, r, int(nx), int(ny), self.eco)
        q = self.segc.get(key)
        if q is None: q = self.segc[key] = self.hleg2(c, x, y, tx, ty, r, t, n, qx, qy)
        return q

    def hleg2(self, c, x, y, tx, ty, r, t, n, qx, qy, want_step=False):
        # straight flight first (equal ground steps to the chosen landing point)
        res = self.straight(c, x, y, qx, qy, t, n)
        if res[6] == 0:
            return res if want_step else res[:6]
        tw = 1.0 if self.eco else 14.0
        best = None; bc = 1e18
        if res[7]:
            best = res; bc = res[0] * tw + 1.6 * res[3] + res[5]
            # just grazing a storm: no detour can save more than this
            if not want_step and res[5] == 0.0 and 1.6 * (res[3] - n * self.BAS[c] - 0.035 * hypot(qx - x, qy - y)) < P["dg"]: return res[:6]
        key = (c, int(x * 4), int(y * 4), int(tx * 4), int(ty * 4), t, r, self.eco)
        q = self.flc.get(key)
        if q is None:
            fb = None; fc = bc
            # only obstacles near the direct line matter for the detour
            k = min(t + (n >> 1), len(self.CX) - 2)
            S2 = [s for s in self.S if segd(x, y, tx, ty, s[0][k], s[1][k]) <= s[3] + 3.0 * n + 105.0]
            Z2 = [z for z in self.Z if z[3] <= t + 2 * n + 6 and t <= z[4] and segd(x, y, tx, ty, z[0], z[1]) <= z[2] + 105.0]
            sides = (1, -1) if res[7] else (0, 1, -1)
            if res[5] > 0: sides += (2,)
            if P["esc"] and not res[7] and (any(hypot(x - s[0][t], y - s[1][t]) <= s[2][t] + 0.5 for s in S2)
                                            or any(z[3] <= t <= z[4] and hypot(x - z[0], y - z[1]) <= z[2] + 0.5 for z in Z2)): sides += (3,)
            for side in sides:
                f = self.fly(c, x, y, tx, ty, r, t, side, S2, Z2, fc, tw)
                if f is not None:
                    cst = f[0] * tw + 1.6 * f[3] + f[5]
                    if cst < fc: fc = cst; fb = f
            q = self.flc[key] = (fb, fc, bc)
        fb, fc, lim = q
        if fb is None:
            if lim < bc - 1e-9 and lim < 1e17:
                # the cached search was cut off by a tighter bound: search again
                del self.flc[key]
                return self.hleg2(c, x, y, tx, ty, r, t, n, qx, qy, want_step)
        elif fc < bc: best = fb
        if best is None: best = res
        return best if want_step else best[:6]

    def straight(self, c, x, y, qx, qy, t, n):
        """Fly n equal air steps to (qx,qy) (the ground track bends when the wind changes); reports hazards met.
        ok=False if a storm/NFZ start would slow the drone down."""
        CX = self.CX; CY = self.CY; c0 = CX[t]; c1 = CY[t]
        sx = (qx - x - CX[t + n] + c0) / n; sy = (qy - y - CY[t + n] + c1) / n
        bas = self.BAS[c]; self.wk += 2.0 * n
        e = 0.0; m = 0.0; pen = 0.0; hits = 0; ok = True
        px, py = x, y; S = self.S; Z = [z for z in self.Z if z[3] < t + n and t <= z[4]]
        for i in range(1, n + 1):
            k = t + i - 1; ax = x + i * sx + CX[k + 1] - c0; ay = y + i * sy + CY[k + 1] - c1; mu = 1.0
            ex = ax - px; ey = ay - py; L2 = ex * ex + ey * ey
            for X, Y, Rr, mr in S:
                cx = X[k] - px; cy = Y[k] - py; R = Rr[k] + 0.8; R *= R
                if cx * cx + cy * cy <= R: ok = False; mu = 2.4; hits += 1
                elif L2 > 1e-9:
                    u = (cx * ex + cy * ey) / L2
                    if u > 0.0:
                        if u > 1.0: u = 1.0
                        cx -= u * ex; cy -= u * ey
                        if cx * cx + cy * cy <= R: mu = 2.4; hits += 1
            for zx, zy, zr, zs, ze in Z:
                if zs <= k <= ze:
                    cx = zx - px; cy = zy - py; R = zr + 0.3; R *= R
                    if cx * cx + cy * cy <= R: ok = False; hits += 1; pen += 450.0; e += 6.0
                    elif L2 > 1e-9:
                        u = (cx * ex + cy * ey) / L2
                        if u > 0.0:
                            if u > 1.0: u = 1.0
                            cx -= u * ex; cy -= u * ey
                            if cx * cx + cy * cy <= R: hits += 1; pen += 450.0; e += 6.0
            e += (bas + 0.035 * hypot(ex, ey)) * mu; m += 0.12 * mu
            px, py = ax, ay
        return n, qx, qy, e, m, pen, hits, ok, (sx + CX[t + 1] - c0, sy + CY[t + 1] - c1), 0

    def fly(self, c, x, y, tx, ty, r, t, side, S, Z, lim=1e18, tw=14.0):
        """Tick-by-tick flight that steers around storms and active NFZs on one side
        (side=0: straight through, side=2: straight, but hover in front of an NFZ that is about to expire,
        side=3: from inside a storm or NFZ, leave by the short way first)."""
        sd = 1; v = self.SPD[c]; base = self.BAS[c]; vm = v + 9.0; em = 1.6 * (base / vm + 0.035) + tw / vm
        e = 0.0; m = 0.0; pen = 0.0; n = 0; first = None; hits = 0
        while True:
            dx = tx - x; dy = ty - y; d = hypot(dx, dy)
            if d <= r: break
            if n * tw + 1.6 * e + pen + (d - r) * em > lim: self.wk += 18.0 + (3.8 + 0.22 * (len(S) + len(Z))) * n; return None
            if n >= 45 or t >= TMAX + 40: n = 99; pen += 999.0; break
            s = v; ins = None
            for X, Y, Rr, mr in S:
                ax = x - X[t]; ay = y - Y[t]; q = Rr[t] + 0.5
                if ax * ax + ay * ay <= q * q: s *= 0.55; ins = (X[t], Y[t]); break
            for zx, zy, zr, zs, ze in Z:
                if zs <= t <= ze:
                    ax = x - zx; ay = y - zy; q = zr + 0.5
                    if ax * ax + ay * ay <= q * q: s *= 0.5; ins = (zx, zy); break
            hx = dx / d; hy = dy / d
            if side == 3:
                if ins is None: hx, hy = self.steer(x, y, hx, hy, d, r, t, v, sd, tx, ty, S, Z)
                else:
                    # refraction: a tick inside costs much more, so head almost straight outwards
                    ux = x - ins[0]; uy = y - ins[1]; q = hypot(ux, uy)
                    if q > 1.0:
                        ux /= q; uy /= q; co = ux * hx + uy * hy; si = ux * hy - uy * hx
                        sd = -1 if si > 0 else 1
                        k = (abs(si) if co > 0 else 1.0) / (3.0 if tw < 5.0 else 2.1); g = sqrt(1.0 - k * k)
                        if si < 0: k = -k
                        hx = ux * g - uy * k; hy = uy * g + ux * k
            if side == 1 or side == -1: hx, hy = self.steer(x, y, hx, hy, d, r, t, v, side, tx, ty, S, Z)
            wx = self.DX[t]; wy = self.DY[t]
            al = hx * wx + hy * wy
            q = s * s - (wx * wx + wy * wy - al * al)
            g = al + sqrt(q) if q > 0 else 0.5
            if g < 0.5: g = 0.5
            # do not overshoot the disc
            pr = dx * hx + dy * hy
            if pr > 0:
                off2 = d * d - pr * pr
                if off2 < r * r:
                    st = pr - sqrt(r * r - off2) + 0.05
                    if 0 < st < g: g = st
            sx = g * hx; sy = g * hy
            ax = x + sx; ay = y + sy; mu = 1.0
            if side == 2:
                hold = False
                for zx, zy, zr, zs, ze in Z:
                    if zs <= t <= ze <= t + 12 and hypot(x - zx, y - zy) > zr + 0.4 and segd(x, y, ax, ay, zx, zy) <= zr + 0.4: hold = True; break
                if hold:
                    for X, Y, Rr, mr in S:
                        if hypot(x - X[t], y - Y[t]) <= Rr[t] + 0.5: mu = 2.4; break
                    e += 0.62 * mu; t += 1; n += 1
                    if first is None: first = (0.0, 0.0)
                    continue
            if ax < 1.0 or ax > 999.0 or ay < 1.0 or ay > 999.0:
                ax = min(999.0, max(1.0, ax)); ay = min(999.0, max(1.0, ay)); pen += 5.0
            ex = ax - x; ey = ay - y; L2 = ex * ex + ey * ey
            for X, Y, Rr, mr in S:
                cx = X[t] - x; cy = Y[t] - y; R = Rr[t] + 0.5; R *= R
                if cx * cx + cy * cy > R:
                    if L2 <= 1e-9: continue
                    u = (cx * ex + cy * ey) / L2
                    if u <= 0.0: continue
                    if u > 1.0: u = 1.0
                    cx -= u * ex; cy -= u * ey
                    if cx * cx + cy * cy > R: continue
                mu = 2.4; hits += 1; break
            for zx, zy, zr, zs, ze in Z:
                if zs <= t <= ze:
                    cx = zx - x; cy = zy - y; R = zr + 0.3; R *= R
                    if cx * cx + cy * cy > R:
                        if L2 <= 1e-9: continue
                        u = (cx * ex + cy * ey) / L2
                        if u <= 0.0: continue
                        if u > 1.0: u = 1.0
                        cx -= u * ex; cy -= u * ey
                        if cx * cx + cy * cy > R: continue
                    pen += 450.0; e += 6.0; hits += 1
            e += (base + 0.035 * g) * mu; m += 0.12 * mu
            if first is None: first = (sx, sy)
            x = ax; y = ay; t += 1; n += 1
        self.wk += 18.0 + (3.8 + 0.22 * (len(S) + len(Z))) * n
        return n, x, y, e, m, pen, hits, True, first or (0.0, 0.0), 1

    def steer(self, x, y, hx, hy, d, r, t, v, side, tx, ty, S, Z):
        """Turn the heading so that it passes the obstacles ahead on the given side."""
        obs = []; dr = d - r; N1 = TMAX + 89
        for X, Y, Rr, mr in S:
            ax = X[t] - x; ay = Y[t] - y; dc = hypot(ax, ay) - 0.5 * Rr[t]
            te = t + int(dc / v) if dc > 0.0 else t
            if te > N1: te = N1
            ax = X[te] - x; ay = Y[te] - y; dc = hypot(ax, ay); R0 = Rr[te]
            if Rr[t] > R0: R0 = Rr[t]
            R = R0 + 6.0
            if dc - R > dr: continue                    # beyond the target
            td = t + int(d / v)
            if td > N1: td = N1
            dt = hypot(tx - X[td], ty - Y[td])
            if dt < R + 1.0:
                if dt + r < R0 + 1.0: continue          # target is inside the storm: no way around it
                R = max(R0 + 1.0, min(R, dt + 0.5 * r - 1.0))
            if dc >= R - 10.0: obs.append((ax, ay, dc, R))     # (already deep inside: go straight)
        for zx, zy, zr, zs, ze in Z:
            ax = zx - x; ay = zy - y; dc = hypot(ax, ay); R = zr + 4.0
            if dc - R > dr: continue
            dt = hypot(tx - zx, ty - zy)
            if dt < R + 1.0:
                if dt + r < zr + 1.0: continue
                R = max(zr + 1.0, min(R, dt + 0.5 * r - 1.0))
            if t + max(0.0, dc - R) / v - 1 > ze or t + (dc + R) / v * 1.3 + 1 < zs: continue
            if dc >= R - 10.0: obs.append((ax, ay, dc, R))
        if not obs: return hx, hy
        for _ in range(3):
            hit = None; hd = 1e9
            for q in obs:
                ax, ay, dc, R = q
                if dc - R >= hd: continue
                al = ax * hx + ay * hy
                if al <= 0: continue
                pp = ax * hy - ay * hx; pp *= pp; R2 = R * R
                if pp >= R2 * 0.9999 or al - sqrt(R2 - pp) > dr: continue
                hd = dc - R; hit = q
            if hit is None: break
            ax, ay, dc, R = hit
            if dc <= R * 1.0001:
                # inside the margin ring: slide along the tangent, slightly outward
                ux = ax / dc; uy = ay / dc
                k = 0.15 + 0.9 * (R - dc) / 10.0
                hx = -uy * side - k * ux; hy = ux * side - k * uy
                q = hypot(hx, hy); hx /= q; hy /= q
                break
            sb = R / dc; cb = sqrt(1 - sb * sb); ux = ax / dc; uy = ay / dc
            nhx = ux * cb - side * uy * sb; nhy = uy * cb + side * ux * sb
            if abs(nhx - hx) + abs(nhy - hy) < 1e-6: break
            hx, hy = nhx, nhy
        return hx, hy

    # ------------------------------------------------------------------ trips
    def seg(self, c, x, y, dels, eh, w, t):
        """Fly `dels` in order then dock at hub eh. Returns (energy, end tick, delivery ticks, penalty, energy at last drop, tick after last drop)."""
        ox = self.ox; oy = self.oy; ow = self.ow; leg = self.leg
        E = 0.0; pen = 0.0; td = []
        n = len(dels); ex = self.hx[eh]; ey = self.hy[eh]; self.wk += 3.8 * (n + 1)
        for i in range(n):
            o = dels[i]
            if i + 1 < n: q = dels[i + 1]; nx = ox[q]; ny = oy[q]
            else: nx = ex; ny = ey
            if self.oh[o] == -2:
                k, x, y, e, m, p = leg(c, x, y, ox[o], oy[o], self.SEN[c] - 3.0, t, nx, ny)
                t += k; E += e + m * w; pen += p; td.append(t)
                continue
            k, x, y, e, m, p = self.dleg(c, x, y, o, t, nx, ny)[0]
            t += k; E += e + m * w + 0.3; pen += p
            for X, Y, Rr, mr in self.S:
                if t >= len(Rr): break
                ax = X[t] - x; ay = Y[t] - y; q = Rr[t] + 0.5
                if ax * ax + ay * ay <= q * q: E += 0.42; break      # dropping inside a storm costs 2.4 times as much
            for zx, zy, zr, zs, ze in self.Z:
                if zs <= t <= ze and hypot(x - zx, y - zy) <= zr + 0.3: pen += 450.0; E += 6.0
            td.append(t); t += 1; w -= ow[o]
        E1 = E; t1 = t; x1 = x; y1 = y
        k, x, y, e, m, p = leg(c, x, y, ex, ey, RH, t, ex, ey)
        return E + e + m * w, t + k, td, pen + p, E1, t1, (self.hov(x1, y1, t1) if t + k > TMAX - 1 else 0.0)

    def hov(self, x, y, t):
        """Battery needed to hover at (x,y) from tick t until the end of the game."""
        E = 0.0
        for k in range(t, TMAX):
            q = 0.62
            for X, Y, Rr, mr in self.S:
                if hypot(X[k] - x, Y[k] - y) <= Rr[k] + 4.0: q = 1.46; break
            E += q
        for zx, zy, zr, zs, ze in self.Z:
            if zs < TMAX and ze >= t and hypot(x - zx, y - zy) <= zr + 1.0: E += 500.0
        return E

    def hseg(self, c, h, dels, eh, w, t):
        key = (c, h, dels, eh, w, t)
        q = self.segc.get(key)
        if q is None:
            o = dels[0] if dels else None
            x = self.hx[h]; y = self.hy[h]
            if o is None: tx = self.hx[eh]; ty = self.hy[eh]
            else: tx = self.ox[o]; ty = self.oy[o]
            d = hypot(tx - x, ty - y)
            if d > 1: k = P["depoff"] / d; x += (tx - x) * k; y += (ty - y) * k
            q = self.segc[key] = self.seg(c, x, y, dels, eh, w, t)
        return q

    def oval(self, o, td, tl):
        if td > self.oe[o] or td >= TMAX: return 0.0
        if self.oh[o] == -2: return self.ov[o] if td >= self.osp[o] else 0.0
        v = self.ov[o]
        if self.orr[o] > 0.0:
            fl = self.ofl[o]
            if fl < 0: fl = tl
            f = 1.0 - self.orr[o] * (td - fl)
            v *= f if f > 0.35 else 0.35
        dl = self.od[o]
        if td <= dl:
            if self.ouc[o]: v *= 1.0 + P["eb"] * (dl - td) / max(1, dl - self.osp[o])
        else: v *= P["late"]
        return v + self.owk[o]

    def chg(self, h, t, k):
        """Tick at which k powered charge ticks at hub h are complete when starting at t."""
        bo = self.bo[h]; q = self.pb.get(h) if self.pb else None
        if q is not None:
            while k > 0:
                for a, b in bo:
                    if a <= t <= b: t = b + 1
                if t >= TMAX or not q[t]: k -= 1
                t += 1
            return t
        if not bo: return t + k
        while k > 0:
            for a, b in bo:
                if a <= t <= b: t = b + 1
            t += 1; k -= 1
        return t

    def reserve(self):
        """Simulate the planned charging of all drones and mark, for each drone, the ticks in which others fill all pads of a hub."""
        now = self.now; by = {}; self.padb = [None] * self.nd
        for d, L in self.chev.items():
            for h, t, k, f in L: by.setdefault(h, []).append([t, k, f, d])
        for h, L in by.items():
            n = self.pads[h]
            if len({q[3] for q in L}) <= n: continue
            use = {}; bo = self.bo[h]; t = min(q[0] for q in L); end = min(TMAX, now + 90)
            while t < end:
                if not any(a <= t <= b for a, b in bo):
                    A = sorted((q for q in L if q[0] <= t and q[1] > 0), key=lambda q: (q[2], q[3]))
                    for q in A[:n]: q[1] -= 1; q[2] += 9.0 / self.BMX[self.dc[q[3]]]; use.setdefault(t, []).append(q[3])
                t += 1
            for d in range(self.nd):
                if not self.alive[d]: continue
                full = None
                for t, ds in use.items():
                    if len(ds) - (d in ds) >= n:
                        if full is None: full = bytearray(TMAX + 1)
                        full[t] = 1
                if full is not None:
                    if self.padb[d] is None: self.padb[d] = {}
                    self.padb[d][h] = full

    def reval(self, di, route):
        key = (di, route)
        r = self.rc.get(key)
        if r is None: r = self.rc[key] = self._reval(di, route)[0]
        return r

    def _reval(self, di, route):
        """Simulate one drone's whole plan; value in reward units."""
        self.wk += 2.0 + 2.3 * len(route); self.pb = self.padb[di]
        c = self.dc[di]; now = t = self.now; b = self.db[di]; x = self.dx[di]; y = self.dy[di]
        w = self.dw[di]; dock = self.dock[di]; cap = self.CAP[c] + 1e-6; bmx = self.BMX[c]; res = P["res"]
        eh = dock
        val = 0.0; Et = 0.0; n = len(route); oh = self.oh; ow = self.ow; osp = self.osp
        tl = {}; ldw = None
        # where is each order loaded?
        cg = self.cargo[di]
        for i in range(1, n):
            h, dels = route[i]
            for o in dels:
                if oh[o] != h or o in cg:
                    if ldw is None: ldw = {}
                    if o in cg or oh[o] == -2: ldw[o] = 0; continue
                    j = i - 1
                    while j > 0 and route[j][0] != oh[o]: j -= 1
                    if j <= 0: return NEG, None
                    ldw[o] = j
        if ldw is not None:
            ld = [[] for _ in range(n)]
            for j in range(1, n):
                for o in route[j][1]: ld[ldw.get(o, j)].append(o)
        d0 = route[0]
        started = False
        if d0 or n == 1 or dock != route[1][0]:
            # first leg from the live position
            if n > 1: eh = route[1][0]
            elif d0: eh = self.tmn(di, d0[-1])
            elif dock >= 0: eh = dock
            else: eh = self.near(di)
            if not (n == 1 and not d0 and dock >= 0):
                S = self.pseg(di, c, x, y, d0, eh, w, t)
                if dock < 0 and b < S[0] + 1.0:
                    self.eco = 1; S2 = self.pseg(di, c, x, y, d0, eh, w, t); self.eco = 0
                    if S2[0] < S[0]: S = S2
                need = S[0] + res
                if S[1] > TMAX - 1 and n == 1: need = min(need, S[4] + res + S[6])
                if b < need:
                    if dock < 0:
                        if b < need - res + 0.8 or d0 or n > 1:
                            if b < need - res + 1.0: return NEG, None
                    else:
                        if need > bmx: return NEG, None
                        k = ceil((need - b) / 9.0)
                        if self.rec is not None: self.rec.append((dock, t, k, b / bmx))
                        t = self.chg(dock, t, k); b = min(bmx, b + 9.0 * k)
                        S = self.pseg(di, c, x, y, d0, eh, w, t)
                        if b < S[0] + 1.0: return NEG, None
                for o, td in zip(d0, S[2]):
                    val += self.oval(o, td, 0); w -= ow[o]
                val -= S[3]; Et += S[0]; b -= S[0]; t = S[1]; self.lpen += S[3]
        for i in range(1, n):
            h, dels = route[i]
            if t >= TMAX - 1: return NEG, None
            lo = dels if ldw is None else ld[i]      # orders loaded at this stop
            lw = 0.0
            for o in lo: lw += ow[o]
            w += lw
            if w > cap: return NEG, None
            L = 1 if lw > 0 else 0
            if i + 1 < n: eh = route[i + 1][0]
            elif dels: eh = self.tmn(di, dels[-1])
            else: eh = h
            here = (i == 1 and not d0 and dock == h)
            wk = round(w, 1)
            S = self.pseg(di, c, x, y, dels, eh, w, t + L) if here else self.hseg(c, h, dels, eh, wk, t + L)
            need = S[0] + res
            if i + 1 == n and S[1] > TMAX - 1: need = min(need, S[4] + res + S[6])
            t1 = t
            rel = 0
            for o in lo:
                if osp[o] > rel: rel = osp[o]
            if b < need or rel > t:
                if need > bmx: return NEG, None
                if b < need:
                    k = ceil((need - b) / 9.0)
                    if self.rec is not None: self.rec.append((h, t, k, b / bmx))
                    t1 = self.chg(h, t, k); b = min(bmx, b + 9.0 * k)
                if rel > t1:
                    k = rel - t1
                    if not self.bo[h]: b = min(bmx, b + 9.0 * k)
                    t1 = rel
                    if t1 + L >= TMAX: return NEG, None
                S = self.pseg(di, c, x, y, dels, eh, w, t1 + L) if here else self.hseg(c, h, dels, eh, wk, t1 + L)
                if b < S[0] + 1.0 and not (i + 1 == n and S[1] > TMAX - 1): return NEG, None
            if t1 >= TMAX: return NEG, None
            if ldw is None:
                for o, td in zip(dels, S[2]): val += self.oval(o, td, t1); w -= ow[o]
            else:
                for o in lo: tl[o] = t1
                for o, td in zip(dels, S[2]): val += self.oval(o, td, tl.get(o, t1)); w -= ow[o]
            if w < 0: w = 0.0
            val -= S[3]; Et += S[0]; b -= S[0]; t = S[1]; self.lpen += S[3]
        if b < 0: b = 0.0
        te = t if t < TMAX else TMAX
        if eh < 0: eh = 0
        bs = P["bs"] * bmx
        val += self.PH[di][eh][te] - P["ce"] * Et + (P["kb"] * b if b <= bs else P["kb"] * bs + P["kb2"] * (b - bs)) * self.LAM[te] / 9.0
        if self.bo[eh] and te < TMAX - 25 and b < 0.6 * bmx:
            for a0, a1 in self.bo[eh]:
                if a0 - 4 <= te <= a1: val -= P["bout"] * self.LAM[te] * min(a1 + 1 - te, 12)
        self.lte = te; self.leh = eh
        return val, t

    def pseg(self, di, c, x, y, dels, eh, w, t):
        key = (di, dels, eh, t, int(w * 10), self.eco)
        q = self.pc.get(key)
        if q is None: q = self.pc[key] = self.seg(c, x, y, dels, eh, w, t)
        return q

    def near(self, di):
        return self.tmn(di, -1)

    def tmn(self, di, o):
        """Hub where drone di should end after its last drop o (o=-1: from its current position)."""
        q = self.fin if self.fin is not None else self.tc.get((di, o))
        if q is None:
            if o < 0: x = self.dx[di]; y = self.dy[di]
            else: x = self.ox[o]; y = self.oy[o]
            c = self.dc[di]; PH = self.PH[di]; tn = min(self.now + 14, TMAX)
            k = (self.LAM[tn] + 2.4 * P["ce"]) / self.SPD[c]
            sc = []
            for h in range(self.nh):
                v = PH[h][tn] - k * hypot(self.hx[h] - x, self.hy[h] - y)
                if P["to"] > 0:
                    for a0, a1 in self.bo[h]:
                        if a0 - 4 <= tn <= a1: v -= P["to"] * self.LAM[tn] * min(a1 + 1 - tn, 12)
                sc.append((-v, h))
            sc.sort(); q = sc[0][1]
            self.tc[di, o] = q
        return q

    def class_mult(self):
        base = (P["mS"], P["mR"], P["mH"])
        if P["cs"] <= 0: return base
        sup = [0.0] * 3
        for d in range(self.nd):
            if self.alive[d]: sup[self.dc[d]] += (1.25, 1.0, 0.7)[self.dc[d]]
        ts = sum(sup) or 1.0; dem = self.dem; td = sum(dem)
        out = []
        for c in range(3):
            r = (dem[c] / td) / max(0.05, sup[c] / ts)
            out.append(base[c] * min(1.6, max(0.6, r ** P["cs"])))
        return out

    def set_ph(self, only=-1):
        """PH[d][h][t]: value of drone d being available at hub h from tick t on. In the near term an extra drone is worth
        less the more capable drones will be available there at the same time."""
        nh = self.nh; now = self.now; H = min(TMAX, now + int(P["Hz"])); L = P["lam"]; LAM = self.LAM
        tot = sum(self.cnt); rr = [((self.cnt[h] + 6.0) / (tot + 6.0 * nh) * nh) ** P["al"] for h in range(nh)]
        base = [0.0] * (TMAX + 1)
        for t in range(TMAX - 1, now - 1, -1): base[t] = base[t + 1] + LAM[t]
        lq = math.log(P["q"]); old = self.PH; self.PH = []
        mc = self.class_mult()
        for d in range(self.nd):
            if only >= 0 and d != only: self.PH.append(old[d]); continue
            row = []; c = self.dc[d]; mu = mc[c]
            for h in range(nh):
                ev = [0.0] * (H + 2 - now)
                for j in range(self.nd):
                    if j == d or not self.alive[j]: continue
                    te, eh = self.av[j]
                    if te >= H: continue
                    w = SIM[c][self.dc[j]]
                    if eh != h: w *= P["xw"] * max(0.0, 1.0 - hypot(self.hx[h] - self.hx[eh], self.hy[h] - self.hy[eh]) / 700.0)
                    ev[max(0, te - now)] += w
                p = [mu * q for q in base] if mu != 1.0 else base[:]; k = P["L0"] * rr[h] / L * mu; n = 0.0; f = [0.0] * (H - now)
                g = k
                for t in range(now, H):
                    if ev[t - now]: n += ev[t - now]; g = k * math.exp(lq * n)
                    f[t - now] = g * LAM[t]
                acc = p[H]
                for t in range(H - 1, now - 1, -1): acc += f[t - now]; p[t] = acc
                row.append(p)
            self.PH.append(row)

    def note(self, ds, R):
        """Remember when and where each drone becomes available under the current plan."""
        for d in ds:
            if P["pr"]: self.rec = []
            v = self._reval(d, R[d])[0]
            if P["pr"]: self.chev[d] = self.rec; self.rec = None
            self.av[d] = (self.lte, self.leh) if v > NEG / 2 else (self.now + 15, max(0, self.dock[d]))

    def last_hub(self, d, r):
        if len(r) > 1:
            h, dels = r[-1]
            return self.tmn(d, dels[-1]) if dels else h
        if r[0]: return self.tmn(d, r[0][-1])
        return self.dock[d] if self.dock[d] >= 0 else self.tmn(d, -1)

    # ------------------------------------------------------------------ search
    def best_ins(self, di, route, o):
        key = (di, route, o)
        q = self.ic.get(key)
        if q is not None: return q
        best = NEG; br = None; n = len(route); re = self.reval
        h = self.oh[o]
        if h == -2 or o in self.cargo[di]:
            for i in range(n):
                dels = route[i] if i == 0 else route[i][1]
                for j in range(len(dels) + 1):
                    nd = dels[:j] + (o,) + dels[j:]
                    nr = (nd,) + route[1:] if i == 0 else route[:i] + ((route[i][0], nd),) + route[i + 1:]
                    v = re(di, nr)
                    if v > best: best = v; br = nr
            if h != -2:
                # recharge at a hub on the way with the cargo on board
                for g in range(self.nh):
                    if self.near_way(di, o, g):
                        for i in range(1, n + 1):
                            nr = route[:i] + ((g, (o,)),) + route[i:]
                            v = re(di, nr)
                            if v > best: best = v; br = nr
        elif self.ow[o] <= self.CAP[self.dc[di]]:
            for i in range(1, n):
                hi, dels = route[i]
                if hi == h:
                    for j in range(len(dels) + 1):
                        nr = route[:i] + ((h, dels[:j] + (o,) + dels[j:]),) + route[i + 1:]
                        v = re(di, nr)
                        if v > best: best = v; br = nr
            for i in range(1, n + 1):
                nr = route[:i] + ((h, (o,)),) + route[i:]
                v = re(di, nr)
                if v > best: best = v; br = nr
            via = self.via[o]
            if P["via"]:
                for i in range(1, n):
                    if route[i][0] != h: continue
                    # carry o past later hub stops
                    for k in range(i + 1, n):
                        hk, dels = route[k]
                        if hk == h: break
                        for j in range(len(dels) + 1):
                            nr = route[:k] + ((hk, dels[:j] + (o,) + dels[j:]),) + route[k + 1:]
                            v = re(di, nr)
                            if v > best: best = v; br = nr
                    for g in via:
                        if i + 1 < n and route[i + 1][0] == g: continue
                        nr = route[:i + 1] + ((g, (o,)),) + route[i + 1:]
                        v = re(di, nr)
                        if v > best: best = v; br = nr
                for g in via:
                    for i in range(1, n + 1):
                        if i < n and route[i][0] == h: continue
                        if i < n and route[i][0] == g:
                            dels = route[i][1]
                            for j in range(len(dels) + 1):
                                nr = route[:i] + ((h, ()), (g, dels[:j] + (o,) + dels[j:])) + route[i + 1:]
                                v = re(di, nr)
                                if v > best: best = v; br = nr
                        nr = route[:i] + ((h, ()), (g, (o,))) + route[i:]
                        v = re(di, nr)
                        if v > best: best = v; br = nr
        q = self.ic[key] = (best, br)
        return q

    def near_way(self, di, o, g):
        x = self.dx[di]; y = self.dy[di]; a = hypot(self.ox[o] - x, self.oy[o] - y); b = hypot(self.hx[g] - self.ox[o], self.hy[g] - self.oy[o])
        return P["via"] and b < a - 40.0 and hypot(self.hx[g] - x, self.hy[g] - y) + b <= P["vr"] * a + P["vd"]

    def norm(self, route):
        """Remove hub stops without deliveries unless a later trip carries an order picked up there."""
        n = len(route); bad = False
        for i in range(1, n):
            if not route[i][1]: bad = True; break
        if not bad: return route
        need = set(); out = []
        for i in range(n - 1, 0, -1):
            h, dels = route[i]
            for o in dels:
                if self.oh[o] >= 0 and not self.loaded[o]: need.add(self.oh[o])
            if dels or h in need: out.append(route[i])
            need.discard(h)
        out.append(route[0]); out.reverse()
        return tuple(out)

    def drop(self, route, o):
        return self.norm(self.drop0(route, o))

    @staticmethod
    def drop0(route, o):
        out = []
        for i, s in enumerate(route):
            if i == 0:
                out.append(tuple(q for q in s if q != o) if o in s else s)
            elif o in s[1]:
                d = tuple(q for q in s[1] if q != o)
                if d: out.append((s[0], d))
            else: out.append(s)
        return tuple(out)

    def improve(self, R, F, U, iters, lim, hard):
        rng = self.rng; nd = self.nd; live = [d for d in range(nd) if self.alive[d] and (F[d] > NEG / 2 or not P["ki"])]
        if not live: return R, F, U
        ox, oy, oh = self.ox, self.oy, self.oh
        where = {}
        for d in live:
            for i, s in enumerate(R[d]):
                for o in (s if i == 0 else s[1]): where[o] = d
        for o in U: where[o] = -1
        cur = sum(F[d] for d in live); best = cur; bR = list(R); bF = list(F); bw = dict(where)
        free = [o for o in where if not self.loaded[o]]
        cargo = [o for o in where if self.loaded[o]]
        if not free and not cargo: return R, F, U
        T0 = P["temp"]
        for it in range(iters):
            if self.wk > (lim if it >= P["itmin"] else hard): break
            T = T0 * (1.0 - it / iters)
            if cargo and (not free or rng.random() < 0.12):
                o = cargo[int(rng.random() * len(cargo))]; rem = [o]
            else:
                o = free[int(rng.random() * len(free))]
                k = 1 + int(rng.random() * 4)
                if k > 1:
                    x = ox[o]; y = oy[o]; h = oh[o]; dr = where[o]
                    if rng.random() < 0.3 and dr >= 0:
                        cand = [q for q in free if where[q] == dr and q != o]
                        rng.shuffle(cand); rem = [o] + cand[:k]
                    else:
                        sc = sorted((hypot(ox[q] - x, oy[q] - y) + (0 if oh[q] == h else 250) + rng.random() * 200, q) for q in free if q != o)
                        rem = [o] + [q for _, q in sc[:k - 1]]
                else: rem = [o]
            nR = {}; nF = {}
            for q in rem:
                d = where[q]
                if d >= 0: nR[d] = self.drop(nR.get(d, R[d]), q)
            ok = True
            for d in nR:
                nF[d] = self.reval(d, nR[d])
                # dropping cargo from the plan is allowed only temporarily
            pool = list(rem); nw = {q: -1 for q in rem}
            # insertion tables
            tab = {}
            for q in pool:
                if self.loaded[q]:
                    ds = [self.carrier[q]]
                else: ds = live
                row = {}
                for d in ds:
                    r = nR.get(d, R[d]); v, br = self.best_ins(d, r, q)
                    if br is not None: row[d] = (v - nF.get(d, F[d]), br, v)
                tab[q] = row
            while pool:
                bg = -1e18; bq = None; bd = None
                for q in pool:
                    g1 = -1e18; d1 = None; g2 = 0.0
                    for d, e in tab[q].items():
                        if e[0] > g1:
                            if d1 is not None: g2 = max(g2, g1)
                            g1 = e[0]; d1 = d
                        elif e[0] > g2: g2 = e[0]
                    if d1 is None: continue
                    if g1 <= 0 and not self.loaded[q]: continue
                    sc = g1 + 0.5 * (g1 - g2) + rng.random() * T
                    if self.loaded[q]:
                        if g1 < -250.0: continue
                        sc += 1e6
                    if sc > bg: bg = sc; bq = q; bd = d1
                if bq is None: break
                g, br, v = tab[bq][bd]
                nR[bd] = br; nF[bd] = v; nw[bq] = bd; pool.remove(bq)
                for q in pool:
                    if bd in tab[q] or not self.loaded[q]:
                        vv, b2 = self.best_ins(bd, br, q)
                        if b2 is not None: tab[q][bd] = (vv - v, b2, vv)
                        else: tab[q].pop(bd, None)
            new = cur + sum(nF[d] - F[d] for d in nR)
            if new >= cur - 1e-9 or (T > 0 and rng.random() < math.exp((new - cur) / T)):
                for d in nR: R[d] = nR[d]; F[d] = nF[d]
                where.update(nw); cur = new
                if cur > best + 1e-9: best = cur; bR = list(R); bF = list(F); bw = dict(where)
        U = [o for o in bw if bw[o] < 0]
        return bR, bF, U

    # ------------------------------------------------------------------ tick
    def decide(self, state):
        if STRICT: return self._decide(state)
        try:
            return self._decide(state)
        except Exception:
            pass
        # never lose a map to an unforeseen case: first keep flying the last plan ...
        try:
            self.sig = None; self.fin = None; self.eco = 0; self.rec = None
            self.prep(state)
            A = self.act_all(state)
            # drones without a plan get work by simple rules
            idle = {self.did[d] for d in range(self.nd) if self.alive[d] and self.dock[d] >= 0 and not self.cargo[d]
                    and len(self.R[d]) == 1 and not self.R[d][0]}
            if idle:
                used = {self.on[o] for r in self.R for i, q in enumerate(r) for o in (q if i == 0 else q[1])}
                A = [a for a in A if a["drone_id"] not in idle] + self.simple(state, idle, used)
            for a in A: a["debug_label"] = "backup plan"   # visible in the replay: the planner failed on this tick
            return A
        except Exception:
            pass
        # ... then fly this tick by simple rules
        self.R = [((),) for _ in self.did]; self.sig = None; self.fin = None; self.eco = 0
        try:
            return self.simple(state)
        except Exception:
            return []

    def simple(self, st, only=None, used=()):
        """Rule-based fallback for one tick: keep flying to the last target, finish deliveries that are safe, otherwise go home and charge."""
        acts = []; hubs = st["hubs"]; O = {o["id"]: o for o in st["orders"]}; taken = set(used); t = st["tick"]
        wx = 0.35 * st["wind"]["vx"]; wy = 0.35 * st["wind"]["vy"]
        for d in st["drones"]:
            if d["crashed"] or (only is not None and d["id"] not in only): continue
            c = CLS.index(d["drone_class"]); x = d["x"]; y = d["y"]; b = d["battery"]; v = self.SPD[c]; did = d["id"]
            use = lambda q, w: 1.35 * q / v * (self.BAS[c] + 0.035 * v + 0.12 * w) + 2.0
            home = lambda ax, ay: min(hubs, key=lambda h: hypot(h["x"] - ax, h["y"] - ay))
            h0 = home(x, y); dh = hypot(h0["x"] - x, h0["y"] - y); w = d["payload_weight"]
            cg = sorted((O[o] for o in d["cargo"] if o in O), key=lambda o: hypot(o["x"] - x, o["y"] - y))
            if cg and hypot(cg[0]["x"] - x, cg[0]["y"] - y) <= 19.9:
                self.tgt.pop(did, None)
                acts.append({"type": "DELIVER", "drone_id": did, "order_id": cg[0]["id"]}); continue
            go = None
            if dh <= 24.9: self.tgt.pop(did, None)
            elif did in self.tgt:
                go = self.tgt[did]
                if hypot(go[0] - x, go[1] - y) < 19.9: go = None; self.tgt.pop(did)
            for o in cg if go is None else ():
                q = hypot(o["x"] - x, o["y"] - y); g = home(o["x"], o["y"])
                if use(q, w) + use(hypot(g["x"] - o["x"], g["y"] - o["y"]), w) < b: go = (o["x"], o["y"]); break
            if go is None and dh <= 24.9:
                if b < 0.95 * d["max_battery"] and h0.get("power_status") != "OUTAGE":
                    acts.append({"type": "CHARGE", "drone_id": did, "hub_id": h0["id"]}); continue
                best = None
                if not cg:
                    for o in st["orders"]:
                        if o["status"] != "AVAILABLE" or o["hub_id"] != h0["id"] or o["id"] in taken or o["weight"] > self.CAP[c]: continue
                        q = hypot(o["x"] - x, o["y"] - y); g = home(o["x"], o["y"])
                        if t + q / v + 2 > min(o["deadline_tick"], TMAX - 1) or 2.0 * use(q, o["weight"]) + 2.0 > b: continue
                        s = o["base_reward"] * PW.get(o["priority"], 1.0) / (q + 60.0)
                        if best is None or s > best[0]: best = (s, o["id"])
                if best: taken.add(best[1]); acts.append({"type": "LOAD", "drone_id": did, "hub_id": h0["id"], "order_ids": [best[1]]})
                else: acts.append({"type": "IDLE", "drone_id": did})
                continue
            tx, ty = go if go else (h0["x"], h0["y"])
            tx -= wx; ty -= wy
            q = hypot(tx - x, ty - y) or 1.0; k = min(1.0, v / q)
            acts.append({"type": "MOVE", "drone_id": did, "x": min(1000.0, max(0.0, x + (tx - x) * k)), "y": min(1000.0, max(0.0, y + (ty - y) * k))})
        return acts

    def _sync(self, st):
        now = self.now = st["tick"]
        self.rc = {}; self.pc = {}; self.ic = {}
        self._env(st)
        seen = set()
        hx, hy = self.hx, self.hy
        self.loaded = getattr(self, "loaded", {})
        self.carrier = {}
        dix = {d: i for i, d in enumerate(self.did)}
        for o in st["orders"] + st.get("future", []):
            i = self.oid.get(o["id"])
            if i is None:
                i = self.oid[o["id"]] = len(self.on); self.on.append(o["id"])
                self.ox.append(o["x"]); self.oy.append(o["y"]); self.ow.append(o["weight"]); self.oh.append(0)
                v = o["base_reward"] * PW.get(o["priority"], 1.0)
                self.ov.append(v); self.od.append(o["deadline_tick"]); self.oe.append(o["expire_tick"]); self.osp.append(o["spawn_tick"])
                self.orr.append(o["decay_rate"] if o["perishable"] else 0.0); self.ofl.append(-1)
                self.ouc.append(o["priority"] != "STANDARD")
                g = self.hix[o["origin_hub_id"]]
                self.cnt[g] += 1
                for c, q in enumerate((0.55, 0.38, 0.07) if o["weight"] <= 4 else (0.0, 0.85, 0.15) if o["weight"] <= 7.5 else (0.0, 0.0, 1.0)): self.dem[c] += q * v
                D0 = hypot(o["x"] - hx[g], o["y"] - hy[g])
                self.via.append(tuple(h for h in range(self.nh) if h != g and P["via"]
                                      and hypot(hx[h] - hx[g], hy[h] - hy[g]) + hypot(hx[h] - o["x"], hy[h] - o["y"]) <= P["vr"] * D0 + P["vd"]
                                      and hypot(hx[h] - o["x"], hy[h] - o["y"]) < D0 - 40.0))
                self.owk.append(P["cw"] * (o["weight"] + 2.0) * hypot(o["x"] - hx[g], o["y"] - hy[g]))
                self.term.append(min(range(self.nh), key=lambda h: (hypot(hx[h] - o["x"], hy[h] - o["y"]), h)))
            self.oh[i] = self.hix[o["hub_id"]]
            if o["first_loaded_tick"] is not None: self.ofl[i] = o["first_loaded_tick"]
            self.loaded[i] = o["status"] == "LOADED"
            if self.loaded[i]: self.carrier[i] = dix[o["assigned_drone"]]
            seen.add(i)
        for z in st["recon_zones"]:
            k = "Z:" + z["id"]
            i = self.oid.get(k)
            if i is None:
                i = self.oid[k] = len(self.on); self.on.append(k)
                self.ox.append(z["x"]); self.oy.append(z["y"]); self.ow.append(0.0); self.oh.append(-2)
                self.ov.append(P["scan"] * 435.0 * z["hidden_order_count"]); self.od.append(z["expire_tick"]); self.oe.append(min(195, z["expire_tick"]))
                self.osp.append(z["active_tick"]); self.orr.append(0.0); self.ofl.append(-1); self.ouc.append(False); self.owk.append(0.0); self.via.append(())
                self.term.append(min(range(self.nh), key=lambda h: (hypot(hx[h] - z["x"], hy[h] - z["y"]), h)))
            self.loaded[i] = False
            if now <= self.oe[i]: seen.add(i)
        self.seen = seen
        self.dx = []; self.dy = []; self.db = []; self.dw = []; self.cargo = []; self.dock = []; self.alive = []
        for d in sorted(st["drones"], key=lambda q: dix[q["id"]]):      # always in the order of the config
            self.dx.append(d["x"]); self.dy.append(d["y"]); self.db.append(d["battery"]); self.dw.append(d["payload_weight"])
            self.cargo.append(tuple(self.oid[o] for o in d["cargo"])); self.alive.append(not d["crashed"])
            k = -1
            for h in range(self.nh):
                if hypot(hx[h] - d["x"], hy[h] - d["y"]) <= 24.99: k = h; break
            self.dock.append(k)

    def prep(self, st):
        """Read the state and bring the current plan up to date with it."""
        self._sync(st)
        seen = self.seen; R = list(self.R); F = [0.0] * self.nd
        self.tc = {}
        self.set_ph()
        placed = set()
        for d in range(self.nd):
            if not self.alive[d]: R[d] = ((),); continue
            cg = self.cargo[d]
            r = R[d]; out = []
            for i, s in enumerate(r):
                dels = s if i == 0 else s[1]
                nd = tuple(o for o in dels if o in seen and (not self.loaded[o] or o in cg) and o not in placed)
                placed.update(nd)
                if i == 0:
                    # everything in the first leg must be on board (or a scan point)
                    nd = tuple(o for o in nd if o in cg or self.oh[o] == -2)
                    out.append(nd)
                else: out.append((s[0], nd))
            r = self.norm(tuple(out))
            miss = [o for o in cg if o not in placed]
            v = self.reval(d, r)
            for o in miss:
                v2, r2 = self.best_ins(d, r, o)
                if r2 is not None and v2 - v < -250.0: placed.add(o); continue
                if r2 is not None: r = r2; v = v2
                else: r = ((o,) + r[0],) + r[1:]; v = self.reval(d, r)
                placed.add(o)
            if v <= NEG / 2:
                # infeasible: keep cargo only, try charge stops
                r, v = self.repair(d, r)
            elif cg and P["dc"]:
                self.lpen = 0.0; self._reval(d, r)
                if self.lpen > 0.0:
                    # the plan crosses a no-fly zone: is it better to give up some of the cargo?
                    bs = v + 250.0; br = None; L = [o for i, s in enumerate(r) for o in (s if i == 0 else s[1]) if o in cg]
                    for q in [[o] for o in L] + ([L] if len(L) > 1 else []):
                        r2 = r
                        for o in q: r2 = self.drop(r2, o)
                        v2 = self.reval(d, r2)
                        if v2 > bs: bs = v2; br = r2
                    if br is not None: r = br; v = bs
            R[d] = r; F[d] = v
        self.R = R; self.F = F

    def _decide(self, st):
        # work limit for this tick; shrinks when the budget for the map runs low
        lt = TMAX + 1 - st["tick"]; w0 = self.wk; cap = P["wtick"] * 1e6
        lim = w0 + min(cap, max(P["wmin"] * 1e6, P["wf"] * (P["wmax"] * 1e6 - w0) / lt))      # the search stops here (after itmin steps)
        hard = w0 + min(cap, max(P["wmin"] * 1e6, 4.0 * (P["whard"] * 1e6 - w0) / lt))        # nothing optional goes on beyond this
        self.prep(st)
        seen = self.seen; R = list(self.R); F = list(self.F)
        inr = set()
        for r in R:
            for i, s in enumerate(r): inr.update(s if i == 0 else s[1])
        U = [o for o in sorted(seen) if o not in inr and not self.loaded[o]]
        it = P["iters"]
        # seed: greedy insertion of everything unassigned
        live = [d for d in range(self.nd) if self.alive[d]]
        left = []
        for o in sorted(U, key=lambda q: -self.ov[q]):
            if self.wk > hard or self.now - self.offd.get(o, -99) < P["ofr"]: left.append(o); continue
            bg = 0.0; b = None; self.offd[o] = self.now
            for d in live:
                if F[d] <= NEG / 2 and P["ki"]: continue
                v, r = self.best_ins(d, R[d], o)
                if r is not None and v - F[d] > bg: bg = v - F[d]; b = (d, v, r)
            if b: R[b[0]] = b[2]; F[b[0]] = b[1]
            else: left.append(o)
        R, F, U = self.improve(R, F, left, it, lim, hard)
        self.R = R; self.F = F
        self.note(live, R)
        self.fh = {d: self.last_hub(d, R[d]) for d in live}
        # send idle drones to under-served hubs
        if P["tv"] > 0 and self.now < 190:
            idl = [d for d in live if len(R[d]) == 1 and not R[d][0] and self.dock[d] >= 0]
            for d in idl:
                if True:
                    self.tc = {}; self.rc = {}; self.set_ph(d if d != idl[-1] else -1)
                    v0 = self.reval(d, R[d]); best = v0 + P["rel"]; bh = -1
                    for h in range(self.nh):
                        if h != self.dock[d]:
                            v = self.reval(d, ((), (h, ())))
                            if v > best: best = v; bh = h
                    if bh >= 0: R[d] = ((), (bh, ())); self.fh[d] = bh; self.note([d], R)
        if P["pr"]: self.reserve()
        return self.act_all(st)

    def repair(self, d, r):
        cg = self.cargo[d]
        best = NEG; br = None
        base = tuple(o for o in r[0] if o in cg) + tuple(o for s in r[1:] for o in s[1] if o in cg)
        cands = [(base,)]
        for h in range(self.nh):
            for j in range(len(base) + 1):
                cands.append((base[:j], (h, base[j:])))
        for q in range(len(base)): cands.append((base[:q] + base[q + 1:],))
        cands.append(((),))
        for q in cands:
            v = self.reval(d, q) - 200.0 * (len(base) - sum(len(s) if i == 0 else len(s[1]) for i, s in enumerate(q)))
            if v > best: best = v; br = q
        if br is None:
            br = ((),)
            if P["sf"] and self.dock[d] < 0:
                # nothing is safe: take the way that needs the least battery
                be = 1e9; c = self.dc[d]; x = self.dx[d]; y = self.dy[d]; w = self.dw[d]; t = self.now
                for h in range(self.nh):
                    for j in range(len(base) + 1):
                        e = self.pseg(d, c, x, y, base[:j], h, w, t)[0]
                        self.eco = 1; e = min(e, self.pseg(d, c, x, y, base[:j], h, w, t)[0]); self.eco = 0
                        if e < be: be = e; br = (base[:j], (h, base[j:]))
        return br, self.reval(d, br)

    # ------------------------------------------------------------------ execution
    def go(self, d, tx, ty, r, nx, ny, lab):
        """One MOVE toward the disc (tx,ty,r) following the same flight model used for planning."""
        c = self.dc[d]; x = self.dx[d]; y = self.dy[d]; t = self.now; self.tgt[self.did[d]] = (tx, ty)
        q = self.leg(c, x, y, tx, ty, r, t, nx, ny)
        n = q[0]
        if n == 0 or n >= 99:
            ddx = tx - x; ddy = ty - y; l = hypot(ddx, ddy) or 1.0
            s = min(l, self.SPD[c]); step = (ddx / l * s, ddy / l * s)
            ax = x + step[0]; ay = y + step[1]
        else:
            # rebuild the step (ground displacement) for this tick
            g = self.step_of(c, x, y, tx, ty, r, t, nx, ny)
            if g is None: return {"type": "IDLE", "drone_id": self.did[d], "debug_label": "wait for zone"}
            ax = x + g[0]; ay = y + g[1]
        return {"type": "MOVE", "drone_id": self.did[d], "x": min(1000.0, max(0.0, ax)), "y": min(1000.0, max(0.0, ay)), "debug_label": lab}

    def step_of(self, c, x, y, tx, ty, r, t, nx, ny):
        """Air displacement to command this tick (wind drift is added by the engine)."""
        SS, ZZ = self.S, self.Z
        self.S = []; self.Z = []
        n, qx, qy, e, m, p = self.leg(c, x, y, tx, ty, r, t, nx, ny)
        self.S = SS; self.Z = ZZ
        f = self.hleg2(c, x, y, tx, ty, r, t, n, qx, qy, True)
        sx, sy = f[8]
        if sx == 0.0 and sy == 0.0 and f[9]: return None
        return sx - self.DX[t], sy - self.DY[t]

    def home(self, d, x, y, t):
        """Cheapest hub to reach from (x,y) at tick t: (energy, hub, ticks)."""
        c = self.dc[d]; w = self.dw[d]; best = (1e9, 0, 99)
        for h in range(self.nh):
            n, qx, qy, e, m, p = self.leg(c, x, y, self.hx[h], self.hy[h], RH, t, self.hx[h], self.hy[h])
            q = (e + m * w, h, n)
            if q < best: best = q
        return best

    def hover_ok(self, d):
        """True when no hub can be reached before the final tick but the battery lasts until then by hovering."""
        left = TMAX - self.now
        if left > 30: return False
        e, h, n = self.home(d, self.dx[d], self.dy[d], self.now)
        if n <= left and self.db[d] >= e + 1.0: return False
        return self.db[d] >= self.hov(self.dx[d], self.dy[d], self.now)

    def guard(self, d, a, need=1e9):
        """Last line of defence: never execute a move that leaves no reachable hub (need: battery the current plan takes)."""
        c = self.dc[d]; b = self.db[d]; t = self.now; x = self.dx[d]; y = self.dy[d]
        if b > 0.55 * self.BMX[c]: return a
        ax = min(1000.0, max(0.0, a["x"] + self.DX[t])); ay = min(1000.0, max(0.0, a["y"] + self.DY[t]))
        mu = 1.0; ex = 0.0
        for X, Y, Rr, mr in self.S:
            if segd(x, y, ax, ay, X[t], Y[t]) <= Rr[t] + 0.5: mu = 2.4
        for zx, zy, zr, zs, ze in self.Z:
            if zs <= t <= ze and segd(x, y, ax, ay, zx, zy) <= zr + 0.5: ex = 6.0
        use = (self.BAS[c] + 0.035 * hypot(ax - x, ay - y) + 0.12 * self.dw[d]) * mu + ex
        left = TMAX - t - 1
        rest = b - use
        self.eco = 1
        if rest >= min(self.home(d, ax, ay, t + 1)[0], self.hov(ax, ay, t + 1)) + 0.3: return a
        e, h, n = self.home(d, x, y, t)
        if b < e + 0.1 and b >= self.hov(x, y, t):
            return {"type": "IDLE", "drone_id": self.did[d], "debug_label": "end hover"}
        if P["sf"] and need < e: return a
        if self.dock[d] >= 0 and b < e + 1.0:
            return {"type": "CHARGE", "drone_id": self.did[d], "hub_id": self.hid[self.dock[d]], "debug_label": "guard charge"}
        self.R[d] = ((),)
        return self.go(d, self.hx[h], self.hy[h], RH, self.hx[h], self.hy[h], "guard home")

    def act_all(self, st):
        acts = []; chreq = {}
        t = self.now
        for d in range(self.nd):
            if not self.alive[d]: continue
            did = self.did[d]; r = self.R[d]; c = self.dc[d]; x = self.dx[d]; y = self.dy[d]; b = self.db[d]
            dock = self.dock[d]; res = P["res"]
            self.fin = self.fh.get(d)
            # zones within sensor range are scanned this tick whatever the drone does
            while r[0] and self.oh[r[0][0]] == -2 and hypot(self.ox[r[0][0]] - x, self.oy[r[0][0]] - y) <= self.SEN[c] - 2.9:
                r = self.R[d] = (r[0][1:],) + r[1:]
            d0 = r[0]
            a = None
            if d0:
                o = d0[0]
                if self.oh[o] != -2 and hypot(self.ox[o] - x, self.oy[o] - y) <= 19.99:
                    a = {"type": "DELIVER", "drone_id": did, "order_id": self.on[o], "debug_label": "drop " + self.on[o]}
                    self.R[d] = (d0[1:],) + r[1:]
            if a is None and dock >= 0 and self.cargo[d]:
                # put cargo that is no longer part of any plan back into the hub
                pl = set(d0)
                for s in r[1:]: pl.update(s[1])
                ab = [o for o in self.cargo[d] if o not in pl]
                if ab:
                    acts.append({"type": "UNLOAD", "drone_id": did, "hub_id": self.hid[dock], "order_ids": [self.on[o] for o in ab], "debug_label": "unload"})
                    continue
            if a is None and dock >= 0:
                # charging needed before the next departure?
                if d0 or (len(r) > 1 and r[1][0] != dock):
                    eh = r[1][0] if len(r) > 1 else self.tmn(d, d0[-1])
                    S = self.pseg(d, c, x, y, d0, eh, self.dw[d], t)
                    need = S[0] + res
                    if S[1] > TMAX - 1 and len(r) == 1: need = min(need, S[4] + res + S[6])
                    if b < min(need, self.BMX[c]) - 1e-9 and t < TMAX - 2: chreq.setdefault(dock, []).append((0, d)); continue
                elif len(r) > 1:
                    h, dels = r[1]
                    ld = [o for i in range(1, len(r)) for o in r[i][1] if self.oh[o] == h and not self.loaded[o] and all(r[j][0] != h for j in range(2, i + 1))]
                    w = self.dw[d] + sum(self.ow[o] for o in ld)
                    eh = r[2][0] if len(r) > 2 else (self.tmn(d, dels[-1]) if dels else h)
                    if any(self.osp[o] > t for o in ld): chreq.setdefault(dock, []).append((1, d)); continue
                    S = self.pseg(d, c, x, y, dels, eh, w, t + (1 if ld else 0))
                    need = S[0] + res
                    if S[1] > TMAX - 1 and len(r) == 2: need = min(need, S[4] + res + S[6])
                    if b < min(need, self.BMX[c]) - 1e-9: chreq.setdefault(dock, []).append((0, d)); continue
                    if ld:
                        a = {"type": "LOAD", "drone_id": did, "hub_id": self.hid[h], "order_ids": [self.on[o] for o in ld], "debug_label": "load x%d" % len(ld)}
                        self.R[d] = (dels,) + r[2:]
                    else:
                        r = self.R[d] = (dels,) + r[2:]; d0 = dels
                else:
                    if b < self.BMX[c] - 0.01: chreq.setdefault(dock, []).append((1, d))
                    else: acts.append({"type": "IDLE", "drone_id": did, "debug_label": "standby"})
                    continue
            planned = False; e1 = 1e9
            if a is None:
                if dock < 0 and (d0 or len(r) > 1):
                    eh = r[1][0] if len(r) > 1 else self.tmn(d, d0[-1])
                    e1 = self.pseg(d, c, x, y, d0, eh, self.dw[d], t)[0]
                    if b < e1 + 1.0:
                        self.eco = 1; e1 = self.pseg(d, c, x, y, d0, eh, self.dw[d], t)[0]
                    planned = b >= e1 + 0.5
                if d0:
                    o = d0[0]
                    if len(d0) > 1: nx = self.ox[d0[1]]; ny = self.oy[d0[1]]
                    else:
                        eh = r[1][0] if len(r) > 1 else self.tmn(d, o); nx = self.hx[eh]; ny = self.hy[eh]
                    if self.oh[o] == -2: a = self.go(d, self.ox[o], self.oy[o], self.SEN[c] - 3.0, nx, ny, "scan")
                    else:
                        nx, ny = self.dleg(c, x, y, o, t, nx, ny)[1:]
                        a = self.go(d, self.ox[o], self.oy[o], RD, nx, ny, "to " + self.on[o])
                elif len(r) == 1 and self.hover_ok(d):
                    a = {"type": "IDLE", "drone_id": did, "debug_label": "end hover"}
                else:
                    h = r[1][0] if len(r) > 1 else self.near(d)
                    nx = self.hx[h]; ny = self.hy[h]
                    if len(r) > 1 and r[1][1]: nx = self.ox[r[1][1][0]]; ny = self.oy[r[1][1][0]]
                    a = self.go(d, self.hx[h], self.hy[h], RH, nx, ny, "to " + self.hid[h])
            if a["type"] == "MOVE" and dock >= 0 and any(zs <= t <= ze <= t + P["zw"] and hypot(x - zx, y - zy) <= zr for zx, zy, zr, zs, ze in self.Z):
                # the hub lies in a no-fly zone that ends soon: every take-off now would count as a violation
                self.eco = 0; self.fin = None; chreq.setdefault(dock, []).append((1, d)); continue
            if a["type"] == "MOVE" and not planned: a = self.guard(d, a, e1)
            self.eco = 0; self.fin = None
            acts.append(a)
        self.fin = None
        for h, L in chreq.items():
            L.sort(key=lambda q: (q[0], self.db[q[1]] / self.BMX[self.dc[q[1]]], q[1]))
            out = any(a <= t <= b for a, b in self.bo[h])
            for i, (p, d) in enumerate(L):
                if i < self.pads[h] and not out: acts.append({"type": "CHARGE", "drone_id": self.did[d], "hub_id": self.hid[h], "debug_label": "charge"})
                else: acts.append({"type": "IDLE", "drone_id": self.did[d], "debug_label": "wait pad"})
        return acts


def segd(x1, y1, x2, y2, cx, cy):
    """Distance from a point to a segment."""
    dx = x2 - x1; dy = y2 - y1; q = dx * dx + dy * dy
    if q <= 1e-12: return hypot(cx - x1, cy - y1)
    u = ((cx - x1) * dx + (cy - y1) * dy) / q
    if u < 0: u = 0.0
    elif u > 1: u = 1.0
    return hypot(cx - x1 - u * dx, cy - y1 - u * dy)
