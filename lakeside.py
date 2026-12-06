import numpy as np, pygame as pg
W, H, K, SR = 240, 135, 5, 44100
SL, HZ, SY = 9.6, 50, 94
TAU = np.pi * 2
rng = np.random.default_rng(11)
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
A = lambda *a: np.array(a, np.float32)

def zm(a, h, w):
    y, x = np.linspace(0, a.shape[0] - 1, h), np.linspace(0, a.shape[1] - 1, w)
    y0, x0 = np.minimum(y.astype(int), a.shape[0] - 2), np.minimum(x.astype(int), a.shape[1] - 2)
    fy, fx = (y - y0)[:, None], (x - x0)[None]
    return (a[y0][:, x0] * (1 - fy) * (1 - fx) + a[y0 + 1][:, x0] * fy * (1 - fx)
            + a[y0][:, x0 + 1] * (1 - fy) * fx + a[y0 + 1][:, x0 + 1] * fy * fx).astype(np.float32)

def fbm(b=4, o=5, per=False):
    r, a, n = 0, 1, 0
    for i in range(o):
        s = b * 2 ** i
        g = rng.random((max(2, int(s * H / W) + 2), s + 2)).astype(np.float32)
        if per: g[:, -1] = g[:, 0]
        r = r + a * zm(g, H, W + 1 if per else W)[:, :W]; n += a; a *= .5
    r = r / n
    return (r - r.min()) / (r.max() - r.min())

r1 = lambda n: zm(rng.random((2, n + 2)).astype(np.float32), 1, W)[0]
F1, F2, F3, F5, F7 = fbm(3), fbm(7), fbm(5), fbm(9), fbm(14)
DP, DP2 = fbm(5, 4, True), fbm(8, 4, True)
HF = rng.random((H, W)).astype(np.float32)
TL = .45 * F3 + .15 * F7 + .1 * HF + .3 * X / W
TG = .7 * F5 + .3 * F1
SNT = np.clip(.7 * F7 + .3 * rng.random((H, W)).astype(np.float32), 0, 1)
BK = zm(rng.random((4, 100)).astype(np.float32), H, W)
BL = zm(rng.random((34, W)).astype(np.float32), H, W)
gx = np.clip(np.abs(np.arange(W) - .56 * W) / (.34 * W), 0, 1)
CAP = 20 + 34 * gx ** 1.4 + 8 * (r1(6) - .5)
MT = HZ - 34 * np.exp(-((np.arange(W) - .5 * W) / (.26 * W)) ** 2) * (.85 + .3 * r1(7)) - 4 * r1(20)
R2 = HZ - 9 + 6 * r1(8) + 3 * r1(60)
SH = 95 + 4 * r1(4) + 2 * r1(25)
SH2 = SH - (rng.random(W) < .5) * rng.integers(0, 4, W)

def yb(x):
    x = np.asarray(x, np.float32)
    return np.where(x >= .55 * W, 26 + 16 * ((x - .55 * W) / (.35 * W)) ** 2, 26 - 14 * (.55 * W - x) / (.55 * W))

# palettes: summer, autumn, winter, spring
SKT = A((.3,.58,.82), (.5,.55,.72), (.5,.58,.78), (.45,.7,.92))
SKH = A((.7,.88,.82), (.95,.72,.5), (.78,.82,.95), (.95,.82,.88))
SUN = A((1,.95,.7), (1,.75,.4), (.85,.9,1), (1,.88,.8))
MD = A((.1,.3,.32), (.3,.22,.2), (.4,.46,.62), (.2,.4,.44))
ML = A((.55,.74,.72), (.8,.66,.55), (.82,.86,.95), (.7,.84,.84))
FD = A((.02,.13,.03), (.28,.07,.02), (.18,.16,.17), (.42,.16,.24))
FM = A((.16,.42,.05), (.8,.3,.05), (.3,.26,.25), (.9,.5,.65))
FL = A((.78,.95,.25), (1,.78,.2), (.55,.53,.56), (1,.88,.93))
FH = A((.95,1,.5), (1,.95,.5), (.95,.95,.9), (1,.95,.97))
GD = A((.12,.4,.06), (.36,.26,.06), (.62,.68,.88), (.22,.55,.15))
GL = A((.7,.9,.22), (.8,.64,.22), (1,1,1), (.75,.92,.45))
GS = A((.01,.1,.03), (.12,.08,.02), (.35,.42,.62), (.06,.2,.06))
WD = A((.02,.3,.42), (.06,.3,.4), (.1,.18,.36), (.06,.38,.52))
WL = A((.1,.72,.8), (.3,.62,.62), (.4,.5,.68), (.4,.82,.86))
NM = ["summer", "autumn", "winter", "spring"]

def rp(t, d, m, l):
    a, b = np.clip(t * 2, 0, 1)[..., None], np.clip(t * 2 - 1, 0, 1)[..., None]
    return d + (m - d) * a + (l - m) * b

def disc(m, x, y, r):
    y0, y1, x0, x1 = int(max(y - r, 0)), int(min(y + r + 1, H)), int(max(x - r, 0)), int(min(x + r + 1, W))
    if y1 > y0 and x1 > x0:
        yy, xx = np.ogrid[y0:y1, x0:x1]
        m[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r

def path(m, xs, ys, a, b):
    for k in range(len(xs) - 1):
        for s in np.linspace(0, 1, 6):
            disc(m, xs[k] + (xs[k + 1] - xs[k]) * s, ys[k] + (ys[k + 1] - ys[k]) * s, a + (b - a) * (k + s) / len(xs))

def ln(im, x0, y0, x1, y1, c):
    n = int(max(abs(x1 - x0), abs(y1 - y0))) * 2 + 2
    x, y = np.linspace(x0, x1, n).round().astype(int), np.linspace(y0, y1, n).round().astype(int)
    m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    im[y[m], x[m]] = c

# trunk + bark
XL = 212 + 3 * np.sin(np.arange(H) * .04) - 8 * np.clip((np.arange(H) - 95) / 40, 0, 1) ** 1.5
TRK = X >= XL[:, None]
BARK = A(.1,.06,.04) + (A(.42,.28,.18) - A(.1,.06,.04)) * (BK * .7 + HF * .05)[..., None]
BARK = BARK * (1 - .45 * np.clip((X - XL[:, None]) / 30, 0, 1))[..., None]
BARK = BARK + A(1,.8,.5) * (np.exp(-(X - XL[:, None]) / 2.2) * (Y < 115) * .35)[..., None] * TRK[..., None]
# branches
BR = np.zeros((H, W), bool)
bx = np.linspace(.9 * W, -6, 70)
path(BR, bx, yb(bx), 3.6, 1.0)

BRS = np.zeros((H, W), bool)

def grow(x, y, a, n, r, d):
    px, py = [x], [y]
    for _ in range(n):
        x += np.cos(a) * 1.3; y += np.sin(a) * 1.3; a += rng.uniform(-.16, .16); px.append(x); py.append(y)
        if d < 2 and rng.random() < .07: grow(x, y, a + rng.choice([-1, 1]) * rng.uniform(.5, 1), int(n * .5), r * .6, d + 1)
    path(BRS, px, py, r, r * .4)
for _ in range(22):
    x = rng.uniform(5, 200); grow(x, float(yb(x)) + 1, np.pi + rng.uniform(-1.1, 1.1), int(rng.integers(25, 60)), 1.0, 0)
BRS &= Y < CAP[None] + 10
BRA = BR | BRS
SNC = BRA & (~np.roll(BRA, 1, 0) | ~np.roll(BRA, 2, 0))
# willow strands: curtains on the left, short ones on the right
gr = [(rng.uniform(2, 95), rng.uniform(6, 14), rng.uniform(38, 80), rng.integers(7, 13)) for _ in range(11)]
gr += [(rng.uniform(165, 205), rng.uniform(5, 10), rng.uniform(14, 30), rng.integers(4, 8)) for _ in range(4)]
gr += [(rng.uniform(95, 165), rng.uniform(4, 8), rng.uniform(8, 16), rng.integers(3, 6)) for _ in range(3)]
sx, sy, sl = [], [], []
for cx, sp, L, n in gr:
    for _ in range(n):
        x = cx + rng.uniform(-sp, sp); sx.append(x); sy.append(CAP[int(np.clip(x, 0, W - 1))] - 4); sl.append(L * rng.uniform(.65, 1.15))
sx, sy, sl = np.array(sx), np.array(sy), np.array(sl); ns = len(sx)
sk = np.repeat(np.arange(ns), sl.astype(int))
sj = np.concatenate([np.arange(int(l)) for l in sl]).astype(np.float32)
STX, STY, STF = sx[sk], np.rint(sy[sk] + sj).astype(int), sj / sl[sk]
STP, STK = rng.uniform(0, TAU, ns)[sk], rng.random(ns)[sk]
STA = (rng.uniform(.8, 2.6, ns) * (sl / 60 + .3))[sk]
bump = np.sin(sj * 1.2 + rng.uniform(0, TAU, ns)[sk]) > .3
STT = np.clip(.3 + .45 * rng.random(ns)[sk] + .25 * bump + .15 * STF, 0, 1)
ok = STY < H; STX, STY, STF, STP, STA, STK, STT, bump = [v[ok] for v in (STX, STY, STF, STP, STA, STK, STT, bump)]
# reeds, flowers, litter, fireflies
nr = 55
rx0 = rng.uniform(0, 205, nr); rh = rng.integers(3, 8, nr)
rk = np.repeat(np.arange(nr), rh)
RJ = np.concatenate([np.arange(h) for h in rh]).astype(np.float32)
RX, RY, RP, RHH = rx0[rk], SH2[rx0.astype(int)][rk] - RJ, rng.uniform(0, TAU, nr)[rk], rh[rk]
nf = 150
FX, FY = rng.integers(0, W, nf), rng.integers(100, H, nf)
FY = np.minimum(np.maximum(FY, SH2[FX].astype(int) + 4), H - 1)
FC = A((1,1,1), (1,.9,.3), (1,.6,.8), (.8,.7,1))[rng.integers(0, 4, nf)]
FK = rng.random(nf)
nl = 220
LX, LY = rng.integers(0, W, nl), rng.integers(96, H, nl)
LY = np.minimum(np.maximum(LY, SH2[LX].astype(int) + 3), H - 1)
LC = A((.95,.4,.08), (.85,.15,.05), (1,.78,.2), (.7,.3,.05))[rng.integers(0, 4, nl)]
LK = rng.random(nl)
nff = 40
FFX, FFY, FFP = rng.uniform(0, W, nff), rng.uniform(40, 125, nff), rng.uniform(0, TAU, (nff, 3))
BFC = A((1,.7,.2), (.5,.7,1), (1,.5,.7))
# lighting statics
LSX, LSY = .53 * W, .19 * H
DST = np.sqrt((X - LSX) ** 2 + (Y - LSY) ** 2)
ANL = np.arctan2(Y - LSY, X - LSX)
RAY0 = np.clip(np.sin(ANL), 0, 1) ** .6 * np.exp(-DST / 130)
SD = np.sqrt((X - .12 * W) ** 2 + (Y - .2 * H) ** 2)
LFD = np.exp(-SD / 95)
VIG = (1 - .38 * (((X / W - .5) * 1.5) ** 2 + ((Y / H - .5) * 1.2) ** 2))[..., None]
RP_ = [(125, float(yb(125))), (168, float(yb(168)))]
PT, PV = [], [None]
PCOL = {2: A((1,1,1)), 3: A((1,.75,.85), (1,.9,.95), (.95,.6,.75))}
SPR = [[(0,0),(1,0),(2,0),(1,1)], [(0,0),(1,0),(1,1),(2,1)], [(0,1),(1,1),(2,1),(1,0)], [(1,0),(2,0),(0,1),(1,1)]]

def strands(im, t, w, i, j, f):
    xs = np.rint(STX + STA * np.sin(t * 1.0 + STP + STY * .04) * STF).astype(int)
    m = (STK > .72 * w[2]) & (xs >= 0) & (xs < W - 1)
    q = np.clip((f * 1.5 - STK[m]) / .5, 0, 1)[:, None]
    c = rp(STT[m], FD[i], FM[i], FL[i]) * (1 - q) + rp(STT[m], FD[j], FM[j], FL[j]) * q
    im[STY[m], xs[m]] = c
    if w[2] < .3:
        m2 = m & bump
        im[STY[m2], xs[m2] + 1] = c[bump[m]] * .85

CM, CS = np.zeros((H, W), bool), [0.]

def tri(xx, yy, a, b, c):
    d1 = (xx - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (yy - b[1])
    d2 = (xx - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (yy - c[1])
    d3 = (xx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (yy - a[1])
    return ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))

def cat(im, cx, by, t, dt, w, sc, wl):
    x0, x1, y0, y1 = int(cx) - 16, int(cx) + 28, int(by) - 34, int(by) + 4
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    br = np.sin(t * 1.5); hx, hy = cx, by - 19.5 - .35 * br
    sq = lambda cx_, cy_, rx, ry, p=2: (np.abs((xx - cx_) / rx) ** p + np.abs((yy - cy_) / ry) ** p) < 1
    m = sq(cx, by - 7.5, 7.2, 8.6, 2.3) | sq(cx, by - 3.6, 8.4, 4.2) | sq(cx, by - 12.5, 5.6, 4.2) | sq(hx, hy, 5.3, 4.4)
    tw = max(0., np.sin(t * 1.05) - .9) * 12
    for sg, tx in ((-1, 0), (1, tw * .5)):
        m |= tri(xx, yy, (hx + sg * 1.0, hy - 3.7), (hx + sg * 5.2, hy - 1.5), (hx + sg * 4.6 + tx, hy - 7.4))
    u = np.linspace(0, 1, 40)[:, None]
    sw = np.sin(t * 1.3)
    P = [np.array(p) for p in ((cx + 6, by - 2), (cx + 15, by - 1), (cx + 14.5, by - 9.5 + 1.2 * sw), (cx + 10.5 + 1.5 * sw, by - 14))]
    B = (1 - u) ** 3 * P[0] + 3 * (1 - u) ** 2 * u * P[1] + 3 * (1 - u) * u ** 2 * P[2] + u ** 3 * P[3]
    for k, (bx_, by_) in enumerate(B):
        r = 1.5 - .6 * k / 40; m |= (xx - bx_) ** 2 + (yy - by_) ** 2 < r * r
    ul = np.roll(np.roll(m, 1, 0), 1, 1)
    r1_ = m & ~ul
    r2_ = m & ~np.roll(np.roll(ul, 1, 0), 1, 1) & ~r1_
    yi, xi = np.clip(yy.astype(int), 0, H - 1), np.clip(xx.astype(int), 0, W - 1)
    dp = np.clip((np.roll(DP, int(t * 3), 1)[yi, xi] - .5) * 4, 0, 1)
    g = np.clip(1 - (yy - (by - 26)) / 26, 0, 1)
    base = A(.035, .04, .07) + A(.06, .07, .1) * g[..., None]
    col = base + sc * (dp * g * .28)[..., None] + wl * (.1 * np.clip((yy - (by - 6)) / 6, 0, 1))[..., None]
    col = np.where(r1_[..., None], base + sc * .75, col)
    col = np.where(r2_[..., None], col + sc * .25, col)
    cs = CS[0] = float(np.clip(CS[0] + (w[2] - CS[0]) * dt * .35, 0, 1))
    s1 = m & ~np.roll(m, 1, 0); s2 = m & np.roll(s1, 1, 0); s3 = m & np.roll(s2, 1, 0)
    sn = ((s1 & (cs > .08)) | (s2 & (cs > .4)) | (s3 & (cs > .8))) & (SNT[yi, xi] < cs * 1.15 + .1)
    col = np.where(sn[..., None], A(.93, .96, 1) * (.85 + .15 * g[..., None]), col)
    im[y0:y1, x0:x1] = np.where(m[..., None], col, im[y0:y1, x0:x1])
    CM[:] = False; CM[y0:y1, x0:x1] = m

def frame(t, dt):
    s = (t / SL) % 4; i, fr = int(s), s % 1; j = (i + 1) % 4
    f = np.clip((fr - .25) / .75, 0, 1); f = f * f * (3 - 2 * f)
    w = np.zeros(4, np.float32); w[i] = 1 - f; w[j] = f
    st, sh, sc = w @ SKT, w @ SKH, w @ SUN
    v = np.clip(Y / HZ, 0, 1)[..., None] ** 2.2
    im = st * (1 - v) + sh * v
    md, ml = w @ MD, w @ ML
    hz_ = np.clip((Y - (HZ - 30)) / 30, 0, 1)
    mc = md + (ml - md) * np.clip(.2 + .55 * F2 + .45 * hz_, 0, 1)[..., None]
    im = np.where((Y >= MT[None])[..., None], mc, im)
    im = np.where((Y >= R2[None])[..., None], ml * .8 + md * .2 - .06 * hz_[..., None], im)
    im = im + sh * .08 * np.exp(-((Y - HZ) / 7) ** 2)[..., None]
    br = (.5 + .5 * np.sin(ANL * 22 + t * .12)) * (.5 + .5 * np.sin(ANL * 9 - t * .07 + 1)) * RAY0
    im = im + sc * (br * .4 * (1 - .6 * w[2]) + np.exp(-DST ** 2 / 98) * .4)[..., None]
    im = np.where(TRK[..., None], BARK, im)
    im = np.where(BRA[..., None], BARK * .9, im)
    im = np.where((SNC & (SNT < w[2]))[..., None], A(.92, .95, 1), im)
    sl = np.clip((f * 1.5 - TL) / .5, 0, 1)
    pr = sl < .5 if j == 2 else (sl > .5 if i == 2 else True)
    vis = (Y < CAP[None] + 16 * (F1 - .5) + 16 * (F2 - .5) + 5 * (F7 - .5)) & (F7 > .1 + .1 * w[1]) & pr
    gone = PV[0] & ~vis if PV[0] is not None else None
    PV[0] = vis
    wd = np.sin(X * .35 + Y * .22 + t * 1.7 + F2 * 7) * .1 + np.sin(X * .11 - t * .9) * .05
    tone = np.clip(-.1 + .55 * F2 + .4 * F7 + .06 * HF + .4 * LFD + wd, 0, 1) ** 1.45
    s3 = sl[..., None]
    lc = rp(tone, FD[i], FM[i], FL[i]) * (1 - s3) + rp(tone, FD[j], FM[j], FL[j]) * s3
    hi = (np.clip((F7 - .6) * 5, 0, 1) * np.clip(LFD * 1.6, 0, 1))[..., None]
    lc = lc + (FH[i] * (1 - s3) + FH[j] * s3 - lc) * hi * .7
    im = np.where(vis[..., None], lc, im)
    strands(im, t, w, i, j, f)
    up = im.copy()
    # lake
    ys, xs = np.arange(HZ, 104, dtype=np.float32)[:, None], X[:1]
    d = np.clip((ys - HZ) / 45, 0, 1)
    wx = (1.2 + 3 * d) * np.sin(ys * .6 - t * 1.5 + xs * .05) + .8 * np.sin(ys * 1.3 + t * 2.1 + xs * .11)
    wy = .8 * np.sin(ys * .4 - t * 1.1 + xs * .09)
    rf = im[np.clip(2 * HZ - ys + wy, 0, H - 1).astype(int), np.clip(xs + wx, 0, W - 1).astype(int)]
    wd_, wl_ = w @ WD, w @ WL
    wb = wd_ + (wl_ - wd_) * np.sin(np.pi * d ** .7)[..., None]
    wb = wb + sh * .22 * np.exp(-(d / .12) ** 2)[..., None]
    wat = (wb * .62 + rf * .42 * (1 - .3 * d)[..., None]) * (1 - .25 * d ** 3)[..., None]
    gl_ = np.exp(-(((xs - .27 * W) / 30) ** 2 + ((ys - (HZ + 14)) / 9) ** 2))
    wat = wat + sc * (gl_ * .8)[..., None]
    sp = (np.sin(xs * 12.9898 + ys * 78.233 + np.floor(t * 7 + xs * .3) * 3.7) * 43758.5453) % 1
    wat = wat + sc * ((sp > .993 - .12 * gl_) * (.7 + .3 * gl_) * (1 - .5 * w[2]))[..., None]
    wat = wat + .025 * np.sin(ys * 1.8 - t * 2 + xs * .2)[..., None]
    im[HZ:104] = wat
    # grass with tree shadow
    r0 = 84; Ys, Xs = Y[r0:], X[r0:]
    N2 = np.roll(DP2, int(t * 2), 1)[r0:]
    lit = np.clip((np.roll(DP, -int(t * 3), 1)[r0:] - .55) * 5, 0, 1)
    ell = np.exp(-(((Xs - .4 * W) / (.45 * W)) ** 2 + ((Ys - .88 * H) / (.17 * H)) ** 2))
    dk = np.clip((ell * (.35 + 1.1 * N2) - .3) * 4, 0, 1) * (1 - .7 * lit)
    gv = np.clip(.45 + .4 * F5[r0:] + .18 * BL[r0:] + .03 * HF[r0:] + .25 * lit, 0, 1)[..., None]
    dk = dk[..., None] * .9
    sg = np.clip((f * 1.5 - TG[r0:]) / .5, 0, 1)[..., None]
    gA = (GD[i] + (GL[i] - GD[i]) * gv) * (1 - dk) + GS[i] * dk
    gB = (GD[j] + (GL[j] - GD[j]) * gv) * (1 - dk) + GS[j] * dk
    gc = gA * (1 - sg) + gB * sg
    gc = gc + sc * (np.exp(-((Ys - SH2[None]) / 1.8) ** 2) * .2)[..., None]
    gc = gc + ((np.sin(Xs * 91.7 + Ys * 17.3 + np.floor(t * 5) * 5.1) * 43758.5) % 1 > .997)[..., None] * w[2] * .35
    im[r0:] = np.where((Ys >= SH2[None])[..., None], gc, im[r0:])
    im = np.where(TRK[..., None], up, im)
    strands(im, t, w, i, j, f)
    m = FK < .5 * w[0] + w[3]; im[FY[m], FX[m]] = FC[m]
    m = LK < w[1] * .9; im[LY[m], LX[m]] = LC[m]
    rxx = np.rint(RX + 1.5 * np.sin(t * 1.5 + RP) * RJ / RHH).astype(int)
    m = (rxx >= 0) & (rxx < W)
    im[RY[m].astype(int), rxx[m]] = (w @ GD) * .9 + (w @ GL) * .3 * (RJ[m] / RHH[m])[:, None]
    # swing + sleeping cat
    th = .075 * np.sin(TAU * t / 4.5); e = []
    for rx, ry in RP_:
        L = SY - ry; ex, ey = rx + L * np.sin(th), ry + L * np.cos(th)
        ln(im, rx, ry, ex, ey, A(.9, .75, .5)); ln(im, rx + 1, ry, ex + 1, ey, A(.5, .38, .22)); e.append((ex, ey))
    sx_ = (e[0][0] + e[1][0]) / 2
    im = im * (1 - .3 * np.exp(-((X - sx_) / 22) ** 2 - ((Y - SY - 14) / 3) ** 2))[..., None]
    for k, c in enumerate((A(.85, .66, .4), A(.65, .48, .26), A(.3, .2, .12))):
        ln(im, e[0][0] - 2, e[0][1] + k, e[1][0] + 2, e[1][1] + k, c)
    cat(im, sx_, (e[0][1] + e[1][1]) / 2 - .5, t, dt, w, sc, w @ WL)
    # falling: leaves (summer/autumn), snow (winter), pink petals (spring)
    ys_, xs_ = np.nonzero(vis)
    if gone is not None and j == 2 and f < .7:
        gy, gx = np.nonzero(gone)
        for q in np.nonzero(rng.random(len(gy)) < .45)[0]:
            if len(PT) < 500:
                PT.append([float(gx[q]), float(gy[q]), rng.uniform(-1, 1), rng.uniform(3.5, 6.5), rng.uniform(0, TAU), 1,
                           rng.uniform(HZ + 6, H - 4), np.clip(lc[gy[q], gx[q]] * 1.15 + .05, 0, 1), None])
    for k, rate in ((1, w[0] + 4 * w[1]), (3, 4 * w[3] + (10 * f * (1 - f) if i == 2 else 0)), (2, 26 * w[2])):
        for _ in range(rng.poisson(float(rate) * dt)):
            if len(PT) > 500: break
            if k == 2: x, y, c = rng.uniform(0, W), -2., A(1, 1, 1)
            elif len(ys_) == 0: continue
            else:
                q = rng.integers(len(ys_)); x, y = float(xs_[q]), float(ys_[q])
                c = np.clip(im[int(y), int(x)] * 1.15 + .05, 0, 1) if k == 1 else PCOL[3][rng.integers(0, 3)]
            PT.append([x, y, rng.uniform(-1, 1), rng.uniform(6, 12) if k == 2 else rng.uniform(3.5, 6.5),
                       rng.uniform(0, TAU), k, rng.uniform(HZ + 6, H - 4), c, None])
    ok_ = {1: w[0] + w[1] > .3, 2: w[2] > .2, 3: w[3] > .2}
    for p in PT[:]:
        if not ok_[p[5]]: PT.remove(p); continue
        c = p[7]
        if p[8] is not None:
            a = t - p[8]
            if a > 3: PT.remove(p); continue
            p[0] += .8 * dt; c = c * .85 * (1 - np.clip((a - 1.5) / 1.5, 0, 1))
        else:
            p[0] += (p[2] + .6 + (2.5 if p[5] == 2 else 9) * np.cos(t * 1.2 + p[4])) * dt; p[1] += p[3] * dt
            if p[1] >= p[6]:
                if p[5] != 2 and 0 <= p[0] < W and p[6] < SH[int(p[0])]: p[8] = t; p[3] = 0; p[1] = p[6]
                else: PT.remove(p); continue
        if not -2 <= p[0] < W - 3: PT.remove(p); continue
        x, y = int(p[0]), int(p[1])
        if y < 0 or x < 0: continue
        if p[5] == 2 and CM[y, x]: PT.remove(p); CS[0] = min(1., CS[0] + .004); continue
        if p[5] == 2:
            im[y, x] = c
            if p[3] > 10: im[y, x + 1] = c; im[y + 1, x] = c; im[y + 1, x + 1] = c
        else:
            for n_, (dx, dy) in enumerate(SPR[0 if p[8] is not None else int(t * 1.6 + p[4] * 2) % 4]):
                im[min(y + dy, H - 1), x + dx] = c * (.7 if n_ == 0 else 1)
    fa = w[0] * .9 + w[3] * .35
    if fa > .02:
        al = fa * (.5 + .5 * np.sin(t * 1.8 + FFP[:, 2])) ** 2
        fx = np.rint(FFX + 12 * np.sin(t * .3 + FFP[:, 0]) + 5 * np.sin(t * .9 + FFP[:, 1])).astype(int) % W
        fy = np.rint(FFY + 8 * np.sin(t * .4 + FFP[:, 1])).astype(int) % H
        for x, y, a in zip(fx, fy, al):
            if a > .15 and not CM[y, x]:
                im[y, x] += A(1, .95, .5) * a
                im[y, (x + 1) % W] += A(1, .95, .5) * a * .35; im[y, (x - 1) % W] += A(1, .95, .5) * a * .35
    if w[0] + w[3] > .5:
        for j2 in range(3):
            x = int(W * (.3 + .4 * (.5 + .5 * np.sin(t * .11 + j2 * 2))) + 6 * np.sin(t * .7 + j2))
            y = int(70 + 25 * np.sin(t * .23 + j2 * 2) + 4 * np.sin(t * 3 + j2)); fl = int(t * 9 + j2) % 2
            im[y, x] = A(.1, .1, .1)
            for dx in (-1, 1): im[y - fl, x + dx] = BFC[j2]
    im = im + sc * (br * .1 * (1 - .6 * w[2]))[..., None]
    im = np.clip(im * VIG, 0, 1)
    return (im * 255).astype(np.uint8), NM[i if f < .5 else (i + 1) % 4]

def music():
    n, bt, bar = int(38.4 * SR), int(.8 * SR), int(3.2 * SR)
    ch = [(110, [164.8, 196, 246.9, 261.6, 329.6]), (87.3, [220, 261.6, 329.6, 392]),
          (130.8, [164.8, 196, 246.9, 293.7]), (98, [246.9, 293.7, 329.6, 349.2])]
    ep, pad, bs, dr, ml = (np.zeros(n) for _ in range(5))
    def put(b, o, s):
        o = int(o) % n; m = min(len(s), n - o); b[o:o + m] += s[:m]
        if m < len(s): b[:len(s) - m] += s[m:]
    tg = lambda d: np.arange(int(d * SR)) / SR
    def epn(f, d=1.8):
        t = tg(d); I = 1.3 * np.exp(-t * 6) + .2
        return np.sin(TAU * f * t + I * np.sin(TAU * f * t)) * np.exp(-t * 2.6) * (1 - np.exp(-t * 200))
    def pl(f, d=1.4):
        t = tg(d)
        return (np.sin(TAU * f * t) * np.exp(-t * 3.5) + .3 * np.sin(TAU * 2 * f * t) * np.exp(-t * 7)) * (1 - np.exp(-t * 300))
    sc, ix = [440, 523.25, 587.33, 659.25, 783.99, 880, 1046.5], 3
    for b in range(12):
        root, nts = ch[b % 4]; o = b * bar
        for beat, vel in ((0, 1), (2.5, .6)):
            for k, f in enumerate(nts): put(ep, o + beat * bt + k * .012 * SR, epn(f) * .045 * vel)
        t = tg(3.4)
        for f in nts: put(pad, o, (np.sin(TAU * f * t) + .5 * np.sin(TAU * f * 1.004 * t)) * .011 * np.sin(np.pi * np.minimum(t / 3.4, 1)) ** .6)
        for beat in (0, 2.5):
            t = tg(1.5); put(bs, o + beat * bt, (np.sin(TAU * root * t) + .25 * np.sin(TAU * 2 * root * t)) * np.exp(-t * 1.5) * (1 - np.exp(-t * 60)) * .2)
        for beat in (0, 2.5):
            t = tg(.35); put(dr, o + beat * bt, np.sin(np.cumsum(TAU * (45 + 90 * np.exp(-t * 30)) / SR)) * np.exp(-t * 9) * .5)
        for beat in (1, 3):
            t = tg(.25); put(dr, o + beat * bt, (np.convolve(rng.normal(size=len(t)), [.5, .5], 'same') * np.exp(-t * 18) * .18 + np.sin(TAU * 185 * t) * np.exp(-t * 25) * .1))
        for k in range(8):
            t = tg(.06); put(dr, o + (k * .5 + (.1 if k % 2 else 0)) * bt, np.diff(rng.normal(size=len(t) + 1)) * np.exp(-t * 70) * .05 * (1 if k % 2 == 0 else .6))
            if rng.random() < (.35 if b % 2 == 0 else .5):
                ix = int(np.clip(ix + rng.integers(-2, 3), 0, len(sc) - 1))
                put(ml, o + (k * .5 + (.1 if k % 2 else 0)) * bt, pl(sc[ix]) * .06 * (.6 + .4 * rng.random()))
    ml = ml + .38 * np.roll(ml, int(.6 * SR)) + .18 * np.roll(ml, int(1.2 * SR))
    wet = ep + pad + ml
    L = int(1.8 * SR); ir = rng.normal(size=L) * np.exp(-np.arange(L) / SR * 2.6); ir /= np.sqrt((ir ** 2).sum())
    rev = np.fft.irfft(np.fft.rfft(wet) * np.fft.rfft(ir, n), n)
    m = wet + bs + dr + .5 * rev
    S = np.fft.rfft(m) / (1 + (np.fft.rfftfreq(n, 1 / SR) / 7000) ** 2)
    m = np.fft.irfft(S, n)
    ci = rng.integers(0, n, int(n / SR * 18)); m[ci] += rng.normal(0, .03, len(ci))
    m += rng.normal(0, .0015, n)
    m = m / abs(m).max() * .75
    sh = int(.011 * SR)
    st = np.stack([m + .18 * np.roll(m, sh), m + .18 * np.roll(m, -sh)], 1)
    return np.ascontiguousarray((st / abs(st).max() * .75 * 32767).astype(np.int16))

if __name__ == "__main__":
    pg.mixer.pre_init(SR, -16, 2, 512); pg.init()
    scr = pg.display.set_mode((W * K, H * K), pg.RESIZABLE)
    pg.display.set_caption("lakeside  |  M mute  D dots  S skip  F fullscreen  Esc quit")
    ft = pg.font.SysFont("monospace", 18)
    try: snd = pg.sndarray.make_sound(music()); snd.play(-1)
    except Exception as e: snd = None; print("no audio:", e)
    q = np.arange(K) + .5 - K / 2
    m = np.tile(np.clip((K * .47 - np.sqrt(q[None] ** 2 + q[:, None] ** 2)) * 1.3 + .5, 0, 1), (H, W))
    mask = pg.surfarray.make_surface((np.stack([m] * 3, -1) * 255).astype(np.uint8).swapaxes(0, 1))
    clk, t, dots, nm, tl, run = pg.time.Clock(), 0., True, "", 0., True
    while run:
        dt = clk.tick(30) / 1000; t += dt
        for ev in pg.event.get():
            if ev.type == pg.QUIT: run = False
            if ev.type == pg.KEYDOWN:
                if ev.key == pg.K_ESCAPE: run = False
                if ev.key == pg.K_d: dots = not dots
                if ev.key == pg.K_s: t = (int(t / SL) + 1) * SL
                if ev.key == pg.K_m and snd: snd.set_volume(0 if snd.get_volume() else 1)
                if ev.key == pg.K_f: pg.display.toggle_fullscreen()
        a, n2 = frame(t, dt)
        if n2 != nm: nm, tl = n2, t
        a2 = (np.clip((a / 255 * 1.35) / (1 + .3 * a / 255 * 1.35), 0, 1) * 267).clip(0, 255).astype(np.uint8) if dots else a
        sm = pg.surfarray.make_surface(a2.swapaxes(0, 1))
        if dots:
            big = pg.transform.scale(sm, (W * K, H * K)); big.blit(mask, (0, 0), special_flags=pg.BLEND_MULT)
        else: big = pg.transform.smoothscale(sm, (W * K, H * K))
        bl = pg.surfarray.make_surface((np.clip(a.astype(np.int16) - 190, 0, 255) * 2).clip(0, 255).astype(np.uint8).swapaxes(0, 1))
        bl = pg.transform.smoothscale(pg.transform.smoothscale(bl, (W // 4, H // 4)), (W * K, H * K))
        big.blit(bl, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        scr.blit(pg.transform.smoothscale(big, scr.get_size()) if scr.get_size() != big.get_size() else big, (0, 0))
        if t - tl < 3:
            tx = ft.render(nm, True, (255, 255, 255)); tx.set_alpha(int(255 * min(1, (3 - (t - tl)))))
            scr.blit(tx, (14, 10))
        pg.display.flip()
    pg.quit()