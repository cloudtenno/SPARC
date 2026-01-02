import numpy as np
import math
from collision_risk import CollisionRiskCalculator


class Robot:
    def __init__(self, grid_size=(10, 10), speed=0.1, timestep_duration=0.1,
                 wc=5, wd=0.3, wu=0.01, ws=0.2, wg=2, gamma=0.9,
                 goal_position=None, r_safe=0.5,
                 detection_range=2,
                 human_detection_radius=5.0,
                 debug=True):

        self.debug = debug
        self.grid_size = grid_size
        self.speed = speed
        self.timestep_duration = timestep_duration
        self.wc, self.wd, self.wu, self.ws, self.wg = wc, wd, wu, ws, wg
        self.gamma = gamma

        self.current_position = np.random.rand(2) * np.array(grid_size)
        self.goal_position = goal_position if goal_position is not None else self._new_goal()
        self.target_distance = np.linalg.norm(self.current_position - self.goal_position)

        
        self.detection_range = detection_range if detection_range is not None else 2.0 * speed
        self.human_detection_radius = human_detection_radius

        
        self.r_safe = r_safe
        self.probability_map = None
        self.point_probabilities = None
        self.trajectory = np.empty((0, 2))
        self.target_reached = False

        self.collision_calculator = CollisionRiskCalculator(
            wc, wd, wu, ws, wg, gamma, r_safe, dt=timestep_duration
        )

        if self.debug:
            print(f"[Robot] spawn {self.current_position}, goal {self.goal_position}")

    def set_safety_radius(self, r_safe: float) -> None:
        self.r_safe = float(r_safe)
        if hasattr(self, "collision_calculator") and self.collision_calculator is not None:
            self.collision_calculator.r_safe = float(r_safe)

    def _new_goal(self):
        return np.random.rand(2) * np.array(self.grid_size)

    def _generate_probability_map(self, radius):
        a = self.speed / math.sqrt(3)
        cx, cy = self.current_position
        q_lim = int(math.ceil(radius / (1.5 * a)))
        r_lim = int(math.ceil(radius / (math.sqrt(3) * a)))

        pts = []
        for q in range(-q_lim, q_lim + 1):
            for r in range(-r_lim, r_lim + 1):
                x = 1.5 * a * q
                y = a * math.sqrt(3) * (r + 0.5 * q)
                px, py = cx + x, cy + y
                if (px - cx) ** 2 + (py - cy) ** 2 <= radius ** 2 \
                        and 0 <= px <= self.grid_size[0] \
                        and 0 <= py <= self.grid_size[1]:
                    pts.append((px, py))

        self.probability_map = np.array(pts)
        if self.debug:
            print(f"[Robot] lattice: {len(pts)} nodes (radius {radius:.2f})")

    def _assign_probabilities_along_optimal_path(self):
        direction = self.goal_position - self.current_position
        dist = np.linalg.norm(direction)
        direction /= (dist + 1e-12)

        offsets = []
        for p in self.probability_map:
            proj = np.dot(p - self.current_position, direction)
            closest = self.current_position + proj * direction
            offsets.append(np.linalg.norm(p - closest))

        probs = np.exp(-0.5 * (np.array(offsets) / 1.0) ** 2)
        self.point_probabilities = probs / probs.sum()

    def perform_mirror_descent_update(
        self,
        human_predictions,
        human_params,
        prediction_horizon: int = 8,
        beta: float = 1.0,
        eta: float = 0.25,
        psi: float = 1e-3,
        max_iter: int = 50,
    ):

        safety_margin = 1.0
        reach = max(self.detection_range, self.speed * prediction_horizon + safety_margin)

        self._generate_probability_map(reach)
        self._assign_probabilities_along_optimal_path()

        near_preds = {
            i: p for i, p in human_predictions.items()
            if np.linalg.norm(p['current_position'] - self.current_position) <= reach
        }

        if self.probability_map is None or len(self.probability_map) == 0:
            return

        util = np.zeros(len(self.probability_map), dtype=np.float64)
        self.collision_calculator.dt = self.timestep_duration

        for k, pt in enumerate(self.probability_map):
            util[k] = self.collision_calculator.compute_utility_at_point(
                pt,
                near_preds,
                human_params,
                self.current_position,
                self.goal_position,
                horizon_T=prediction_horizon,
            )

        pi = np.asarray(self.point_probabilities, dtype=np.float64)
        pi = np.clip(pi, 1e-12, None)
        pi = pi / pi.sum()

        beta = float(beta)
        eta = float(min(max(eta, 0.0), beta))
        pow_exp = 1.0 - eta / beta if beta > 0 else 0.0

        for _ in range(int(max_iter)):
            log_pi = pow_exp * np.log(pi) - eta * util
            m = np.max(log_pi)
            pi_new = np.exp(log_pi - m)
            pi_new = pi_new / (pi_new.sum() + 1e-12)
            if np.linalg.norm(pi_new - pi, ord=1) < float(psi):
                pi = pi_new
                break
            pi = pi_new

        self.point_probabilities = pi

    def perform_bayesian_update(self, human_predictions, human_params, prediction_horizon=8):
        return self.perform_mirror_descent_update(
            human_predictions=human_predictions,
            human_params=human_params,
            prediction_horizon=prediction_horizon,
        )

    def sample_trajectory_from_probability_map(
        self,
        num_steps=8,
        num_trajectories=8,
        reduction_factor=0.5,
    ):
        best_traj, best_score = None, -np.inf
        for _ in range(num_trajectories):
            cur = self.current_position.copy()
            probs = self.point_probabilities.copy()
            traj, score = [], 0.0
            for _ in range(num_steps):
                d = np.linalg.norm(self.probability_map - cur, axis=1)
                within = np.where(d <= self.speed + 1e-12)[0]
                if len(within) == 0:
                    within = [np.argmin(d)]
                sub = probs[within]
                mask = np.isfinite(sub) & (sub > 0)
                if not mask.any():
                    sub = np.ones(len(within)) / len(within)
                    idx = np.random.choice(within, p=sub)
                else:
                    clean = within[mask]
                    w = sub[mask]
                    w /= w.sum()
                    idx = np.random.choice(clean, p=w)
                nxt = self.probability_map[idx]
                traj.append(nxt)
                score += probs[idx]
                probs[idx] *= reduction_factor
                probs /= probs.sum()
                cur = nxt
            if score > best_score:
                best_traj, best_score = np.array(traj), score
        self.trajectory = best_traj
        if self.debug and self.trajectory.size:
            print(f"[Robot] trajectory len={len(self.trajectory)}, first {self.trajectory[0]}")

    def step(self):
        if self.trajectory.size == 0:
            self.sample_trajectory_from_probability_map()
        if self.trajectory.size == 0:
            return self.current_position
        nxt = self.trajectory[0]
        vec = nxt - self.current_position
        dist = np.linalg.norm(vec)
        move = vec if dist <= self.speed else vec / dist * self.speed
        self.current_position += move
        if self.debug:
            print(f"[Robot] moved {np.linalg.norm(move):.3f} m to {self.current_position}")
        if dist <= self.speed + 1e-9:
            self.trajectory = np.delete(self.trajectory, 0, axis=0)
        if np.linalg.norm(self.current_position - self.goal_position) < 0.3:
            self.target_reached = True
            self.goal_position = self._new_goal()
            self.target_distance = np.linalg.norm(self.current_position - self.goal_position)
            if self.debug:
                print(f"[Robot] Goal reached - new goal {self.goal_position}")
        else:
            self.target_reached = False
        return self.current_position
