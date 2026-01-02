import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.stats import ncx2


def _safe_norm(v: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.linalg.norm(v) + eps)


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = _safe_norm(v, eps)
    return v / n


def _rotate_90(u: np.ndarray) -> np.ndarray:
    """Rotate a 2D vector by 90 degrees."""
    return np.array([-float(u[1]), float(u[0])], dtype=np.float64)


def _get_param(params: Dict[str, Any], keys, default: float) -> float:
    for k in keys:
        if k in params and params[k] is not None:
            try:
                return float(params[k])
            except Exception:
                pass
    return float(default)


def reactive_displacement_paper(
    params: Dict[str, Any],
    human_pos_t: np.ndarray,
    u_hat: np.ndarray,
    robot_pos_y: np.ndarray,
    dt: float,
    eps_d: float = 1e-6,
    eps_n: float = 1e-6,
    delta_min: float = 1e-3,
    ell_min: float = 1e-3,
    tau_min: float = 1e-3,
) -> Dict[str, Any]:

    delta = max(_get_param(params, ["delta", "comfort_distance"], 0.0), delta_min)
    ell = max(
        _get_param(params, ["ell", "preferred_lateral_passing_distance"], 0.0),
        ell_min,
    )
    tau = max(_get_param(params, ["tau", "reaction_time"], 0.0), tau_min)

    # Reactivity gain rho: prefer explicit key, otherwise map legacy fields.
    rho = max(
        _get_param(params, ["rho", "reactivity_gain", "aggressiveness"], 0.0),
        0.0,
    )

    # Uncertainty factor sigma: used only for covariance inflation.
    sigma = max(
        _get_param(params, ["sigma", "uncertainty_factor", "decision_uncertainty"], 0.0),
        0.0,
    )

    # Geometry.
    d_vec = human_pos_t.astype(np.float64) - robot_pos_y.astype(np.float64)
    d = float(np.linalg.norm(d_vec))
    d_hat = d_vec / (d + float(eps_d))

    u_hat = _unit(u_hat.astype(np.float64))
    n_hat = _rotate_90(u_hat)

    # Signed lateral offset of robot position relative to walking direction.
    d_perp = float((robot_pos_y - human_pos_t).T @ n_hat)

    # Gates.
    g_rad = max(delta - d, 0.0) / delta
    g_lat = max(ell - abs(d_perp), 0.0) / ell

    # Safe sign for lateral direction.
    lat_sign = d_perp / (abs(d_perp) + float(eps_n))

    disp = (rho / tau) * float(dt) * (
        delta * g_rad * d_hat - ell * g_lat * lat_sign * n_hat
    )

    return {
        "disp": disp,
        "delta": delta,
        "ell": ell,
        "tau": tau,
        "rho": rho,
        "sigma": sigma,
        "u_hat": u_hat,
        "n_hat": n_hat,
        "d_perp": d_perp,
        "g_rad": g_rad,
        "g_lat": g_lat,
    }


def disc_entry_probability_isotropic_equiv(
    mean: np.ndarray,
    cov: np.ndarray,
    center: np.ndarray,
    radius: float,
    eps_var: float = 1e-12,
) -> float:
    cov = cov.astype(np.float64)
    sigma_eq2 = 0.5 * float(np.trace(cov))
    sigma_eq2 = max(sigma_eq2, float(eps_var))

    m = mean.astype(np.float64) - center.astype(np.float64)
    lam = float((m @ m) / sigma_eq2)
    x = float((radius * radius) / sigma_eq2)

    p = float(ncx2.cdf(x, df=2, nc=lam))
    if not np.isfinite(p):
        return 0.0
    return min(1.0, max(0.0, p))


class CollisionRiskCalculator:

    def __init__(
        self,
        wc: float,
        wd: float,
        wu: float,
        ws: float,
        wg: float,
        gamma: float,
        r_safe: float,
        dt: float = 0.1,
        alpha_sigma: float = 1.0,
        eps_clip: float = 1e-6,
        eps_d: float = 1e-6,
        eps_n: float = 1e-6,
    ):
        # We keep the legacy signature (wu, ws) for drop-in compatibility.
        self.wc, self.wd, self.wu, self.ws, self.wg = float(wc), float(wd), float(wu), float(ws), float(wg)
        self.gamma = float(gamma)
        self.r_safe = float(r_safe)
        self.dt = float(dt)
        self.alpha_sigma = float(alpha_sigma)
        self.eps_clip = float(eps_clip)
        self.eps_d = float(eps_d)
        self.eps_n = float(eps_n)

    def _get_heading(self, pred: Dict[str, Any]) -> np.ndarray:
        u_hat = pred.get("u_hat", None)
        if u_hat is not None:
            u = np.asarray(u_hat, dtype=np.float64).reshape(2)
            if np.linalg.norm(u) > 1e-12:
                return _unit(u)

        # Fallback: use the first-step mean direction.
        cur = np.asarray(pred["current_position"], dtype=np.float64).reshape(2)
        means = np.asarray(pred["means"], dtype=np.float64)
        if means.ndim == 3:
            nxt = means[0, 0]
        else:
            nxt = means[0]
        d = nxt - cur
        if np.linalg.norm(d) < 1e-12:
            return np.array([1.0, 0.0], dtype=np.float64)
        return _unit(d)

    def compute_collision_risk_at_point(
        self,
        point: np.ndarray,
        human_predictions: Dict[int, Dict[str, Any]],
        human_params: Any,
        current_position: Optional[np.ndarray] = None,
        horizon_T: Optional[int] = None,
    ) -> float:

        if not human_predictions:
            return 0.0
        if current_position is None:
            raise ValueError("current_position is required for rollout-aligned collision risk")

        cur = np.asarray(current_position, dtype=np.float64).reshape(2)
        pk = np.asarray(point, dtype=np.float64).reshape(2)

        # Normalize human_params to a dict keyed by pid.
        par_dict = human_params if isinstance(human_params, dict) else {i: p for i, p in enumerate(human_params)}

        # Infer horizon if needed.
        if horizon_T is None:
            any_pred = next(iter(human_predictions.values()))
            means = np.asarray(any_pred["means"], dtype=np.float64)
            horizon_T = int(means.shape[0])
        T = max(int(horizon_T), 1)

        total_risk = 0.0

        for tau in range(1, T + 1):
            y = cur + (float(tau) / float(T)) * (pk - cur)
            disc_term = 0.0

            for j, pred in human_predictions.items():
                params = par_dict.get(j, None)
                if params is None:
                    continue

                human_pos_t = np.asarray(pred["current_position"], dtype=np.float64).reshape(2)
                u_hat = self._get_heading(pred)

                disp_info = reactive_displacement_paper(
                    params=params,
                    human_pos_t=human_pos_t,
                    u_hat=u_hat,
                    robot_pos_y=y,
                    dt=self.dt,
                    eps_d=self.eps_d,
                    eps_n=self.eps_n,
                )
                disp = disp_info["disp"]
                delta = float(disp_info["delta"])
                sigma = float(disp_info["sigma"])

                r_s = self.r_safe + delta

                means = np.asarray(pred["means"], dtype=np.float64)
                covs = np.asarray(pred["covariances"], dtype=np.float64)
                weights = pred.get("weights", None)
                if weights is None:
                    # Uniform weights if not provided.
                    if means.ndim == 3:
                        C = int(means.shape[1])
                        w = np.ones(C, dtype=np.float64) / float(C)
                    else:
                        w = np.ones(1, dtype=np.float64)
                else:
                    w = np.asarray(weights, dtype=np.float64)
                    if w.ndim == 2:
                        w = w[tau - 1]
                    w = w / (float(w.sum()) + 1e-12)

                # Covariance inflation: Sigma' = Sigma + alpha_sigma * sigma^2 I.
                inflate = self.alpha_sigma * (sigma ** 2)

                # Component-wise disc probabilities.
                if means.ndim == 3:
                    mu_t = means[tau - 1]  # [C,2]
                    cov_t = covs[tau - 1]  # [C,2,2]
                    p_mix = 0.0
                    for c in range(mu_t.shape[0]):
                        mu_c = mu_t[c] + disp
                        cov_c = cov_t[c] + inflate * np.eye(2, dtype=np.float64)
                        p_c = disc_entry_probability_isotropic_equiv(mu_c, cov_c, y, r_s)
                        p_c = min(1.0 - self.eps_clip, max(self.eps_clip, float(p_c)))
                        p_mix += float(w[c]) * p_c
                else:
                    mu_c = means[tau - 1] + disp
                    cov_c = covs[tau - 1] + inflate * np.eye(2, dtype=np.float64)
                    p_mix = disc_entry_probability_isotropic_equiv(mu_c, cov_c, y, r_s)
                    p_mix = min(1.0 - self.eps_clip, max(self.eps_clip, float(p_mix)))

                # Safeguard after mixture aggregation.
                p_mix = min(1.0 - self.eps_clip, max(self.eps_clip, float(p_mix)))
                disc_term += -math.log(1.0 - p_mix)

            total_risk += (self.gamma ** (tau - 1)) * disc_term

        return float(total_risk)

    def deviation(self, point: np.ndarray, cur: np.ndarray, goal: np.ndarray) -> float:
        # Lateral deviation to the straight line from cur to goal.
        path = goal - cur
        L = float(np.linalg.norm(path))
        if L < 1e-9:
            return 0.0
        path_dir = path / L
        proj_len = float(np.dot(point - cur, path_dir))
        proj_pt = cur + proj_len * path_dir
        return float(np.linalg.norm(point - proj_pt))

    def goal_dist(self, point: np.ndarray, goal: np.ndarray) -> float:
        return float(np.linalg.norm(point - goal))

    def compute_utility_at_point(
        self,
        point: np.ndarray,
        human_predictions: Dict[int, Dict[str, Any]],
        human_params: Any,
        current_position: np.ndarray,
        goal: np.ndarray,
        horizon_T: Optional[int] = None,
    ) -> float:
        cur = np.asarray(current_position, dtype=np.float64).reshape(2)
        goal = np.asarray(goal, dtype=np.float64).reshape(2)
        pk = np.asarray(point, dtype=np.float64).reshape(2)

        coll = self.compute_collision_risk_at_point(
            pk,
            human_predictions,
            human_params,
            current_position=cur,
            horizon_T=horizon_T,
        )
        dev = self.deviation(pk, cur, goal)
        g = self.goal_dist(pk, goal)

        # wu and ws are kept for drop-in compatibility but are not used.
        return float(self.wc * coll + self.wd * dev + self.wg * g)
