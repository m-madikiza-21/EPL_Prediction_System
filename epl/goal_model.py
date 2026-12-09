"""Approach A: per-half Poisson / Dixon-Coles goal model with time decay and a game-state link.

For each half h in {1H, 2H} and each team t we fit an attack and a defence rating:
    log lambda_home = mu_h + home_adv_h + att[home] - def[away]
    log lambda_away = mu_h + att[away] - def[home]
by time-decayed, ridge-penalised Poisson maximum likelihood (analytic gradient). A Dixon-Coles
rho corrects the 0-0 / 1-0 / 0-1 / 1-1 cells of each half's score matrix.

Game state: the 2H rates are scaled by exp(+-gamma * s) where s = clipped 1H goal difference
(gamma is estimated from data; gamma > 0 means the side that leads scores more).

Full-time totals are computed EXACTLY by enumerating the 1H score grid and convolving with the
conditional 2H distribution - no sampling noise. (`monte_carlo` below is only a cross-check.)
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

LINES = (0.5, 1.5, 2.5)
S_MAX = 2                    # 1H goal difference is clipped to [-2, 2] for the game-state effect
HALVES = {"1h": ("ht_hg", "ht_ag"), "2h": ("h2_hg", "h2_ag")}


def _period_loss(params, hi, ai, gh, ga, w, n, ridge):
    mu, ha = params[0], params[1]
    att, dfn = params[2:2 + n], params[2 + n:]
    eta_h = mu + ha + att[hi] - dfn[ai]
    eta_a = mu + att[ai] - dfn[hi]
    lh, la = np.exp(eta_h), np.exp(eta_a)
    ll = np.sum(w * (gh * eta_h - lh + ga * eta_a - la))
    loss = -ll + 0.5 * ridge * (att @ att + dfn @ dfn)
    rh, ra = w * (gh - lh), w * (ga - la)
    g = np.zeros_like(params)
    g[0] = -(rh.sum() + ra.sum())
    g[1] = -rh.sum()
    g[2:2 + n] = -(np.bincount(hi, rh, n) + np.bincount(ai, ra, n)) + ridge * att
    g[2 + n:] = (np.bincount(ai, rh, n) + np.bincount(hi, ra, n)) + ridge * dfn
    return loss, g


def _tau(gh, ga, lh, la, rho):
    t = np.ones_like(lh, dtype=float)
    m = (gh == 0) & (ga == 0); t[m] = 1 - lh[m] * la[m] * rho
    m = (gh == 0) & (ga == 1); t[m] = 1 + lh[m] * rho
    m = (gh == 1) & (ga == 0); t[m] = 1 + la[m] * rho
    m = (gh == 1) & (ga == 1); t[m] = 1 - rho
    return t


def _score_matrix(lh: float, la: float, rho: float, n: int) -> np.ndarray:
    k = np.arange(n + 1)
    P = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
    P[0, 0] *= max(1 - lh * la * rho, 0)
    P[0, 1] *= max(1 + lh * rho, 0)
    P[1, 0] *= max(1 + la * rho, 0)
    P[1, 1] *= max(1 - rho, 0)
    return P / P.sum()


def prob_over(pmf: np.ndarray, line: float) -> float:
    return float(pmf[int(np.floor(line)) + 1:].sum())


class HalfGoalModel:
    def __init__(self, half_life_days: float = 240.0, ridge: float = 3.0,
                 max_goals: int = 10, use_game_state: bool = True):
        self.half_life, self.ridge, self.n_goals, self.use_gs = half_life_days, ridge, max_goals, use_game_state
        self.par: dict[str, dict] = {}
        self.gamma = 0.0
        self._cache: dict = {}

    # ------------------------------------------------------------------ fitting
    def fit(self, matches: pd.DataFrame, ref_date=None) -> "HalfGoalModel":
        cols = ["ht_hg", "ht_ag", "h2_hg", "h2_ag"]
        d = matches.dropna(subset=cols).copy()
        d["match_date"] = pd.to_datetime(d["match_date"])
        ref = pd.Timestamp(ref_date) if ref_date is not None else d["match_date"].max()
        d = d[d["match_date"] <= ref]
        teams = sorted(set(d["home"]) | set(d["away"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi = d["home"].map(idx).to_numpy()
        ai = d["away"].map(idx).to_numpy()
        age = (ref - d["match_date"]).dt.days.clip(lower=0).to_numpy()
        w = 0.5 ** (age / self.half_life)
        self.par, self._cache = {}, {}
        lam2 = None
        for p, (a, b) in HALVES.items():
            gh, ga = d[a].to_numpy(float), d[b].to_numpy(float)
            x0 = np.zeros(2 + 2 * n)
            x0[0] = np.log(max(np.average(np.r_[gh, ga], weights=np.r_[w, w]), 0.1))
            res = minimize(_period_loss, x0, args=(hi, ai, gh, ga, w, n, self.ridge),
                           jac=True, method="L-BFGS-B")
            mu, ha, att, dfn = res.x[0], res.x[1], res.x[2:2 + n], res.x[2 + n:]
            lh = np.exp(mu + ha + att[hi] - dfn[ai])
            la = np.exp(mu + att[ai] - dfn[hi])
            rho = self._fit_rho(lh, la, gh, ga, w)
            self.par[p] = dict(mu=mu, ha=ha, rho=rho,
                               att=dict(zip(teams, att)), dfn=dict(zip(teams, dfn)))
            if p == "2h":
                lam2 = (lh, la)
        self.gamma = self._fit_gamma(d, w, lam2) if self.use_gs else 0.0
        return self

    @staticmethod
    def _fit_rho(lh, la, gh, ga, w) -> float:
        def nll(rho):
            t = _tau(gh, ga, lh, la, rho)
            return 1e9 if (t <= 1e-6).any() else -np.sum(w * np.log(t))
        return float(minimize_scalar(nll, bounds=(-0.3, 0.3), method="bounded").x)

    def _fit_gamma(self, d, w, lam2) -> float:
        s = np.clip(d["ht_hg"].to_numpy(float) - d["ht_ag"].to_numpy(float), -S_MAX, S_MAX)
        gh, ga = d["h2_hg"].to_numpy(float), d["h2_ag"].to_numpy(float)
        l2h, l2a = lam2

        def nll(g):
            lh, la = l2h * np.exp(g * s), l2a * np.exp(-g * s)
            return -np.sum(w * (gh * np.log(lh) - lh + ga * np.log(la) - la)) + 0.5 * 5.0 * g * g
        return float(minimize_scalar(nll, bounds=(-0.4, 0.4), method="bounded").x)

    # ------------------------------------------------------------------ prediction
    def lambdas(self, half: str, home: str, away: str) -> tuple[float, float]:
        q = self.par[half]
        ah, dh = q["att"].get(home, 0.0), q["dfn"].get(home, 0.0)
        aa, da = q["att"].get(away, 0.0), q["dfn"].get(away, 0.0)   # unseen team -> league average
        return (float(np.exp(q["mu"] + q["ha"] + ah - da)), float(np.exp(q["mu"] + aa - dh)))

    def distributions(self, home: str, away: str):
        """Return (total-goals pmf for 1H, 2H, FT) as arrays indexed by goals."""
        key = (home, away)
        if key in self._cache:
            return self._cache[key]
        n = self.n_goals
        l1h, l1a = self.lambdas("1h", home, away)
        l2h, l2a = self.lambdas("2h", home, away)
        P1 = _score_matrix(l1h, l1a, self.par["1h"]["rho"], n)
        i = np.arange(n + 1)
        tot = (i[:, None] + i[None, :]).ravel()
        s = np.clip(i[:, None] - i[None, :], -S_MAX, S_MAX).ravel() if self.use_gs else np.zeros((n + 1) ** 2, int)
        p1 = P1.ravel()
        tot1 = np.bincount(tot, p1, 2 * n + 1)
        tot2, totft = np.zeros(2 * n + 1), np.zeros(4 * n + 1)
        for sv in np.unique(s):
            m = s == sv
            P2 = _score_matrix(l2h * np.exp(self.gamma * sv), l2a * np.exp(-self.gamma * sv),
                               self.par["2h"]["rho"], n)
            t2 = np.bincount(tot, P2.ravel(), 2 * n + 1)
            t1_s = np.bincount(tot[m], p1[m], 2 * n + 1)          # joint P(total1, s)
            tot2 += p1[m].sum() * t2
            totft += np.convolve(t1_s, t2)
        out = (tot1 / tot1.sum(), tot2 / tot2.sum(), totft / totft.sum())
        self._cache[key] = out
        return out

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for h, a in zip(df["home"], df["away"]):
            t1, t2, tf = self.distributions(h, a)
            r = {}
            for name, pmf in (("1h", t1), ("2h", t2), ("ft", tf)):
                for L in LINES:
                    r[f"y_{name}_o{str(L).replace('.', '')}"] = prob_over(pmf, L)
            rows.append(r)
        return pd.DataFrame(rows, index=df.index)

    def monte_carlo(self, home: str, away: str, n: int = 200_000, seed: int = 0) -> dict:
        """Independent simulation of the same model, for validating `distributions`."""
        rng = np.random.default_rng(seed)
        mod = self.par
        P1 = _score_matrix(*self.lambdas("1h", home, away), mod["1h"]["rho"], self.n_goals)
        flat = rng.choice(P1.size, size=n, p=P1.ravel() / P1.sum())
        h1, a1 = np.divmod(flat, self.n_goals + 1)
        s = np.clip(h1 - a1, -S_MAX, S_MAX) if self.use_gs else np.zeros(n)
        l2h, l2a = self.lambdas("2h", home, away)
        g2 = rng.poisson(l2h * np.exp(self.gamma * s)) + rng.poisson(l2a * np.exp(-self.gamma * s))
        return {"ft_o25": float(((h1 + a1 + g2) > 2.5).mean()), "2h_o15": float((g2 > 1.5).mean())}
