"""Team rating systems for Experiment 7: Elo and five alternatives, all computed before kickoff.

Every system runs through the same driver (`run_system`), so the only differences are the rating rules:

* Elo          - the notebook's Elo (K, home advantage, goal-margin weight).
* pi-rating    - Constantinou & Fenton (2013): separate home and away ratings driven by goal difference.
* pi-rating xG - the same rules, driven by the xG difference instead of the goal difference (our variant).
* Glicko-2     - Glickman (2012): a rating, a rating deviation (uncertainty) and a volatility for each team.
* TrueSkill    - Herbrich, Minka & Graepel (2007): Gaussian skill (mu, sigma) with an explicit draw margin.
* OpenSkill    - Weng & Lin (2011) Bayesian approximation (Plackett-Luce model, `openskill` package).

Shared season rules for every system, the same as our Elo: each summer every team's rating is pulled 20% back toward the
league average, and a team that returns to the league keeps its old (pulled-back) rating. A team in its first Premier
League season of the data starts from the average end-of-season rating of the teams relegated that summer (our Elo uses
its fixed 1420, which is that average). Bayesian systems also give such a team their starting uncertainty, and every
team's uncertainty grows a little each summer. Home advantage is a tuned constant added to the home team, except for the
pi-ratings, which have separate home and away ratings by design.
"""
from math import erf, exp, log, log10, pi, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

CARRY = 0.8          # share of last season's distance from the average that a team keeps over the summer
_N = NormalDist()


def _cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def _pdf(x):
    return exp(-x * x / 2) / sqrt(2 * pi)


# --------------------------------------------------------------------------------------------- driver
def run_system(m, system):
    """Pre-match features for every row of m (sorted by date), as a DataFrame indexed by match_id.

    m needs Season, HomeTeam, AwayTeam, FTHG, FTAG and match_id (HxG and AxG for the xG pi-rating).
    Unplayed fixtures get features but do not update anything.
    """
    teams = {s: set(d.HomeTeam) | set(d.AwayTeam) for s, d in m.groupby("Season", sort=False)}
    state, season = {}, None
    feats = np.empty((len(m), len(system.names)))
    has_xg = "HxG" in m.columns
    for i, r in enumerate(m.itertuples(index=False)):
        if r.Season != season:
            if season is None:
                state = {t: system.init() for t in teams[r.Season]}
            else:
                relegated = [state[t] for t in teams[season] - teams[r.Season]]
                newcomer = system.promoted(relegated) if relegated else system.init()
                state = {t: system.summer(s_) for t, s_ in state.items()}   # every team ever seen, as in our Elo
                for t in teams[r.Season]:
                    state.setdefault(t, newcomer)                          # first Premier League season in the data
            season = r.Season
        h, a = state[r.HomeTeam], state[r.AwayTeam]
        feats[i] = system.features(h, a)
        if pd.isna(r.FTHG):
            continue
        xg = (r.HxG, r.AxG) if has_xg else (np.nan, np.nan)
        state[r.HomeTeam], state[r.AwayTeam] = system.update(h, a, int(r.FTHG), int(r.FTAG), xg)
    return pd.DataFrame(feats, columns=system.names, index=m.match_id.to_numpy())


# --------------------------------------------------------------------------------------------- Elo
class Elo:
    label = "Elo"

    def __init__(self, k=20, hfa=60, promoted_start=None, use_margin=True):
        self.k, self.hfa, self.promoted_start, self.use_margin = k, hfa, promoted_start, use_margin
        self.names = ["elo2_h", "elo2_a", "elo2_diff", "elo2_p_home"]

    def init(self):
        return 1500.0

    def summer(self, r):
        return 1500 + CARRY * (r - 1500)

    def promoted(self, relegated):
        return self.promoted_start if self.promoted_start is not None else float(np.mean(relegated))

    def features(self, h, a):
        d = h + self.hfa - a
        return h, a, d, 1 / (1 + 10 ** (-d / 400))

    def update(self, h, a, gh, ga, xg):
        e = 1 / (1 + 10 ** (-(h + self.hfa - a) / 400))
        s = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
        gd = abs(gh - ga)
        margin = 1 if gd <= 1 or not self.use_margin else 1.5 if gd == 2 else (11 + gd) / 8
        d = self.k * margin * (s - e)
        return h + d, a - d


# --------------------------------------------------------------------------------------------- pi-rating
class PiRating:
    """Constantinou & Fenton (2013). Each team has a home rating and an away rating (expected goal margin, log scale)."""
    label = "pi-rating"
    b, c = 10.0, 3.0

    def __init__(self, lam=0.035, gamma=0.7, use_xg=False):
        self.lam, self.gamma, self.use_xg = lam, gamma, use_xg
        p = "pixg" if use_xg else "pi"
        self.names = [f"{p}_h_home", f"{p}_a_away", f"{p}_gd"]
        if use_xg:
            self.label = "pi-rating on xG"

    def _goals(self, r):
        return np.sign(r) * (self.b ** (abs(r) / self.c) - 1)

    def init(self):
        return (0.0, 0.0)                                   # (home rating, away rating)

    def summer(self, s):
        return (CARRY * s[0], CARRY * s[1])

    def promoted(self, relegated):
        return (float(np.mean([s[0] for s in relegated])), float(np.mean([s[1] for s in relegated])))

    def features(self, h, a):
        return h[0], a[1], self._goals(h[0]) - self._goals(a[1])

    def update(self, h, a, gh, ga, xg):
        observed = gh - ga
        if self.use_xg and not (np.isnan(xg[0]) or np.isnan(xg[1])):
            observed = xg[0] - xg[1]
        expected = self._goals(h[0]) - self._goals(a[1])
        err = self.c * log10(1 + abs(observed - expected))
        psi_h = err if observed > expected else -err
        psi_a = -psi_h
        h_home = h[0] + psi_h * self.lam
        h_away = h[1] + (h_home - h[0]) * self.gamma
        a_away = a[1] + psi_a * self.lam
        a_home = a[0] + (a_away - a[1]) * self.gamma
        return (h_home, h_away), (a_home, a_away)


# --------------------------------------------------------------------------------------------- Glicko-2
class Glicko2:
    """Glickman (2012). State on the Glicko-2 scale: (mu, phi, sigma). Each match is its own rating period."""
    label = "Glicko-2"
    SCALE = 173.7178

    def __init__(self, tau=0.5, hfa=60, rd0=300, sigma0=0.06, rd_summer=50):
        self.tau, self.h = tau, hfa / self.SCALE
        self.phi0, self.sigma0, self.phi_summer = rd0 / self.SCALE, sigma0, rd_summer / self.SCALE
        self.names = ["gl_h", "gl_a", "gl_h_rd", "gl_a_rd", "gl_e_home"]

    @staticmethod
    def _g(phi):
        return 1 / sqrt(1 + 3 * phi * phi / (pi * pi))

    def init(self):
        return (0.0, self.phi0, self.sigma0)

    def summer(self, s):
        return (CARRY * s[0], min(self.phi0, sqrt(s[1] ** 2 + self.phi_summer ** 2)), s[2])

    def promoted(self, relegated):
        return (float(np.mean([s[0] for s in relegated])), self.phi0, float(np.mean([s[2] for s in relegated])))

    def features(self, h, a):
        e = 1 / (1 + exp(-self._g(sqrt(h[1] ** 2 + a[1] ** 2)) * (h[0] + self.h - a[0])))
        return 1500 + self.SCALE * h[0], 1500 + self.SCALE * a[0], self.SCALE * h[1], self.SCALE * a[1], e

    def _one(self, mu, phi, sigma, mu_j, phi_j, s):
        g = self._g(phi_j)
        e = 1 / (1 + exp(-g * (mu - mu_j)))
        v = 1 / (g * g * e * (1 - e))
        delta = v * g * (s - e)
        a = log(sigma * sigma)
        tau2 = self.tau * self.tau

        def f(x):
            ex = exp(x)
            return ex * (delta * delta - phi * phi - v - ex) / (2 * (phi * phi + v + ex) ** 2) - (x - a) / tau2

        A = a
        if delta * delta > phi * phi + v:
            B = log(delta * delta - phi * phi - v)
        else:
            k = 1
            while f(a - k * self.tau) < 0:
                k += 1
            B = a - k * self.tau
        fA, fB = f(A), f(B)
        while abs(B - A) > 1e-6:
            C = A + (A - B) * fA / (fB - fA)
            fC = f(C)
            if fC * fB <= 0:
                A, fA = B, fB
            else:
                fA = fA / 2
            B, fB = C, fC
        sigma_new = exp(A / 2)
        phi_star = sqrt(phi * phi + sigma_new * sigma_new)
        phi_new = 1 / sqrt(1 / (phi_star * phi_star) + 1 / v)
        return mu + phi_new * phi_new * g * (s - e), phi_new, sigma_new

    def update(self, h, a, gh, ga, xg):
        s = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
        mh, ph, sh = self._one(h[0] + self.h, h[1], h[2], a[0], a[1], s)
        ma, pa, sa = self._one(a[0], a[1], a[2], h[0] + self.h, h[1], 1 - s)
        return (mh - self.h, ph, sh), (ma, pa, sa)


# --------------------------------------------------------------------------------------------- TrueSkill
class TrueSkill:
    """Herbrich, Minka & Graepel (2007), two-player closed-form update with a draw margin. State: (mu, sigma)."""
    label = "TrueSkill"

    def __init__(self, tau=0.15, hfa=1.0, p_draw=0.26, mu0=25.0, sigma0=25 / 3, beta=25 / 6, sigma_summer=1.0):
        self.tau, self.hfa, self.mu0, self.sigma0, self.beta = tau, hfa, mu0, sigma0, beta
        self.sigma_summer = sigma_summer
        self.eps = _N.inv_cdf((p_draw + 1) / 2) * sqrt(2) * beta       # draw margin
        self.names = ["ts_h", "ts_a", "ts_h_sigma", "ts_a_sigma", "ts_p_home", "ts_p_draw"]

    def init(self):
        return (self.mu0, self.sigma0)

    def summer(self, s):
        return (self.mu0 + CARRY * (s[0] - self.mu0), min(self.sigma0, sqrt(s[1] ** 2 + self.sigma_summer ** 2)))

    def promoted(self, relegated):
        return (float(np.mean([s[0] for s in relegated])), self.sigma0)

    def probs(self, h, a):
        m = h[0] + self.hfa - a[0]
        sd = sqrt(2 * self.beta ** 2 + h[1] ** 2 + a[1] ** 2)
        ph, pa = _cdf((m - self.eps) / sd), _cdf((-m - self.eps) / sd)
        return ph, 1 - ph - pa, pa

    def features(self, h, a):
        ph, pd_, _ = self.probs(h, a)
        return h[0], a[0], h[1], a[1], ph, pd_

    @staticmethod
    def _v_win(t, e):
        den = _cdf(t - e)
        return _pdf(t - e) / den if den > 1e-12 else -(t - e)

    @staticmethod
    def _v_draw(t, e):
        at = abs(t)
        a_, b_ = e - at, -e - at
        den = _cdf(a_) - _cdf(b_)
        v = (_pdf(b_) - _pdf(a_)) / den if den > 1e-12 else a_
        return v if t >= 0 else -v

    @staticmethod
    def _w_draw(t, e):
        at = abs(t)
        a_, b_ = e - at, -e - at
        den = _cdf(a_) - _cdf(b_)
        if den <= 1e-12:
            return 1.0
        v = TrueSkill._v_draw(at, e)
        return v * v + (a_ * _pdf(a_) - b_ * _pdf(b_)) / den

    def update(self, h, a, gh, ga, xg):
        var_h, var_a = h[1] ** 2 + self.tau ** 2, a[1] ** 2 + self.tau ** 2
        c = sqrt(2 * self.beta ** 2 + var_h + var_a)
        e = self.eps / c
        mh = h[0] + self.hfa
        if gh == ga:
            t = (mh - a[0]) / c
            v, w = self._v_draw(t, e), self._w_draw(t, e)
            sign_h = 1
        else:
            first_home = gh > ga
            t = ((mh - a[0]) if first_home else (a[0] - mh)) / c
            v = self._v_win(t, e)
            w = v * (v + t - e)
            sign_h = 1 if first_home else -1
        new_h = (h[0] + sign_h * var_h / c * v, sqrt(var_h * max(1 - var_h / c ** 2 * w, 1e-6)))
        new_a = (a[0] - sign_h * var_a / c * v, sqrt(var_a * max(1 - var_a / c ** 2 * w, 1e-6)))
        return new_h, new_a


# --------------------------------------------------------------------------------------------- OpenSkill
class OpenSkill:
    """Weng & Lin (2011) Bayesian approximation, Plackett-Luce model from the `openskill` package. State: (mu, sigma)."""
    label = "OpenSkill"

    def __init__(self, tau=0.15, hfa=1.0, mu0=25.0, sigma0=25 / 3, beta=25 / 6, sigma_summer=1.0):
        from openskill.models import PlackettLuce
        self.model = PlackettLuce(mu=mu0, sigma=sigma0, beta=beta, tau=tau)
        self.hfa, self.mu0, self.sigma0, self.sigma_summer = hfa, mu0, sigma0, sigma_summer
        self.names = ["os_h", "os_a", "os_h_sigma", "os_a_sigma", "os_p_home", "os_p_draw"]

    def init(self):
        return (self.mu0, self.sigma0)

    def summer(self, s):
        return (self.mu0 + CARRY * (s[0] - self.mu0), min(self.sigma0, sqrt(s[1] ** 2 + self.sigma_summer ** 2)))

    def promoted(self, relegated):
        return (float(np.mean([s[0] for s in relegated])), self.sigma0)

    def _pair(self, h, a):
        return [[self.model.rating(mu=h[0] + self.hfa, sigma=h[1])], [self.model.rating(mu=a[0], sigma=a[1])]]

    def probs(self, h, a):
        teams = self._pair(h, a)
        pdraw = self.model.predict_draw(teams)
        win_h, win_a = self.model.predict_win(teams)
        return (1 - pdraw) * win_h, pdraw, (1 - pdraw) * win_a

    def features(self, h, a):
        ph, pd_, _ = self.probs(h, a)
        return h[0], a[0], h[1], a[1], ph, pd_

    def update(self, h, a, gh, ga, xg):
        ranks = [0, 0] if gh == ga else ([0, 1] if gh > ga else [1, 0])
        (nh,), (na,) = self.model.rate(self._pair(h, a), ranks=ranks)
        return (nh.mu - self.hfa, nh.sigma), (na.mu, na.sigma)
