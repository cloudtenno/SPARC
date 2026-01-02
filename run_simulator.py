import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
import threading
import queue
import time
import matplotlib.patches as patches
import pandas as pd

from CrowdNav.simulator import CrowdSimEnv
from CrowdNav.Agent_Batch_Converter import AgentBatchConverter
from traj_prediction import Traj_Prediction
from robot import Robot

from human_param_predictor import HumanParamPredictor


class CrowdSimWithRobotAndPrediction:
    def __init__(
        self,
        num_humans=12,
        prediction_start_step=10,
        prediction_interval=8,
        safety_distance=0.5,
        agent_params=None,
        param_source='assumed',
        model_dir="/mnt/d/Research_Project_Current/Human_Reactive/",
        checkpoint_cont="checkpoint_cont_epoch_1.pth",
        checkpoint_cat="checkpoint_cat_epoch_1.pth",
        param_seq_length=20,
        param_maxNumPeds=10,
        param_num_classes=3,
        param_grid_size=4,
        param_neighborhood_size=10.0,
        param_rnn_size=128,
        param_embedding_size=64,
        param_gru=True,
        use_predicted_group=True,
    ):
        print(f"Initializing simulation with {num_humans} humans.")
        self.env = CrowdSimEnv(num_humans=num_humans)

        timestep = getattr(self.env, "time_step", 0.1)
        self.robot = Robot(
            grid_size=(10, 10),
            timestep_duration=timestep,
            wc=1,
            wd=0.2,
            wg=0.6,
            debug=False,
        )

        self.param_source = param_source
        self.human_params = agent_params
        print(f"Using param_source: {self.param_source}")

        self.human_radius = self.env.get_human_radius()
        self.robot_radius = 0.30

        # Paper-aligned base physical safety radius: r_safe = r_robot + r_human.
        self.robot.set_safety_radius(self.robot_radius + float(self.human_radius))

        self.prediction_start_step = prediction_start_step
        self.prediction_interval = prediction_interval
        self.safety_distance = safety_distance

        self.reset_run_statistics()

        device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device_str)

        self.converter = AgentBatchConverter(device=device_str)
        self.predictor = Traj_Prediction(model_dir, device=device_str)

        self.param_predictor = None
        if self.param_source == 'assumed':
            self.param_predictor = HumanParamPredictor(
                model_dir=model_dir,
                device=self.device,
                checkpoint_6d="best_model_6d.pth",
                seq_length=param_seq_length,
                rnn_size=param_rnn_size,
                embedding_size=param_embedding_size,
                neighborhood_size=param_neighborhood_size,
                grid_size=param_grid_size,
                maxNumPeds=param_maxNumPeds,
                gru=param_gru,
                use_predicted_group=use_predicted_group,
            )

            self.human_params = {}

        self.plot_probability_map = False

        print(f"Using device: {self.device}")
        print(f"Robot Parameters: wc={self.robot.wc}, wd={self.robot.wd}, wg={self.robot.wg}")

    def reset_run_statistics(self):
        self.total_distance_travelled = 0.0
        self.num_collisions = 0
        self.min_distance_to_human = float('inf')
        self.num_safety_violations = 0
        self.prev_robot_pos = self.robot.current_position.copy()
        self.optimal_path_length = 0
        self.path_length_ratio = 0.0
        self.collision_flags = [False] * self.env.num_humans
        self.safety_flags = [False] * self.env.num_humans

        self.tracking_dict = {
            'run': [], 'total_distance': [], 'opt_path': [],
            'collisions': [], 'min_dist': [], 'safety_viol': [],
            'path_ratio': []
        }

    def _extract_first_distribution(self, obj):
        if isinstance(obj, torch.distributions.Distribution):
            return obj
        if isinstance(obj, dict):
            for v in obj.values():
                dist = self._extract_first_distribution(v)
                if dist is not None:
                    return dist
        return None

    def match_distribution_per_timestep(self, dist):
        if isinstance(dist, torch.distributions.Independent):
            base = dist.base_dist
        else:
            base = dist

        if isinstance(base, torch.distributions.MixtureSameFamily):
            mix = base.mixture_distribution
            comp = base.component_distribution

            w = mix.probs  
            loc = comp.loc 
            scale_tril = comp.scale_tril 

            if w.dim() == 1:
                w = w.unsqueeze(0)
            if loc.dim() == 2:
                loc = loc.unsqueeze(0)
            if scale_tril.dim() == 3:
                scale_tril = scale_tril.unsqueeze(0)

            if w.shape[0] == 1 and loc.shape[0] > 1:
                w = w.repeat(loc.shape[0], 1)

            T = loc.shape[0]
            K = loc.shape[1]

            means = []
            covs = []
            for t in range(T):
                wt = w[t]
                wt = wt / (wt.sum() + 1e-12)

                mut = loc[t]
                Sig_tk = torch.matmul(scale_tril[t], scale_tril[t].transpose(-1, -2))  

                mean_t = torch.sum(wt.view(K, 1) * mut, dim=0)  

                diff = (mut - mean_t.view(1, 2)).unsqueeze(-1) 
                outer = torch.matmul(diff, diff.transpose(-1, -2)) 

                cov_t = torch.sum(wt.view(K, 1, 1) * (Sig_tk + outer), dim=0) 
                means.append(mean_t.cpu().numpy())
                covs.append(cov_t.cpu().numpy())

            means = np.stack(means, axis=0)
            return means, covs

        if isinstance(base, torch.distributions.MultivariateNormal):
            loc = base.loc
            scale_tril = base.scale_tril

            if loc.dim() == 1:
                loc = loc.unsqueeze(0)
            if scale_tril.dim() == 2:
                scale_tril = scale_tril.unsqueeze(0)

            means = loc.cpu().numpy()
            covs = []
            for t in range(means.shape[0]):
                S = scale_tril[t]
                covs.append((S @ S.T).cpu().numpy())
            return means, covs

        loc = getattr(base, "loc", None)
        scale_tril = getattr(base, "scale_tril", None)
        if loc is not None and scale_tril is not None:
            if loc.dim() == 1:
                loc = loc.unsqueeze(0)
            if scale_tril.dim() == 2:
                scale_tril = scale_tril.unsqueeze(0)

            means = loc.cpu().numpy()
            covs = []
            for t in range(means.shape[0]):
                S = scale_tril[t]
                covs.append((S @ S.T).cpu().numpy())
            return means, covs

        raise TypeError(f"Unsupported distribution type for moment matching: {type(base)}")

    def extract_gmm_components_per_timestep(self, dist):

        if isinstance(dist, torch.distributions.Independent):
            base = dist.base_dist
        else:
            base = dist

        if isinstance(base, torch.distributions.MixtureSameFamily):
            mix = base.mixture_distribution
            comp = base.component_distribution

            w = mix.probs
            loc = comp.loc
            scale_tril = comp.scale_tril

            if w.dim() == 1:
                w = w.unsqueeze(0)
            if loc.dim() == 2:
                loc = loc.unsqueeze(0)
            if scale_tril.dim() == 3:
                scale_tril = scale_tril.unsqueeze(0)

            if w.shape[0] == 1 and loc.shape[0] > 1:
                w = w.repeat(loc.shape[0], 1)

            covs = torch.matmul(scale_tril, scale_tril.transpose(-1, -2))

            return w.detach().cpu().numpy(), loc.detach().cpu().numpy(), covs.detach().cpu().numpy()

        if isinstance(base, torch.distributions.MultivariateNormal):
            loc = base.loc
            scale_tril = base.scale_tril
            if loc.dim() == 1:
                loc = loc.unsqueeze(0)
            if scale_tril.dim() == 2:
                scale_tril = scale_tril.unsqueeze(0)
            covs = torch.matmul(scale_tril, scale_tril.transpose(-1, -2))

            T = int(loc.shape[0])
            w = torch.ones((T, 1), device=loc.device)
            loc = loc.unsqueeze(1)
            covs = covs.unsqueeze(1)
            return w.detach().cpu().numpy(), loc.detach().cpu().numpy(), covs.detach().cpu().numpy()

        loc = getattr(base, "loc", None)
        scale_tril = getattr(base, "scale_tril", None)
        if loc is not None and scale_tril is not None:
            if loc.dim() == 1:
                loc = loc.unsqueeze(0)
            if scale_tril.dim() == 2:
                scale_tril = scale_tril.unsqueeze(0)
            covs = torch.matmul(scale_tril, scale_tril.transpose(-1, -2))

            T = int(loc.shape[0])
            w = torch.ones((T, 1), device=loc.device)
            loc = loc.unsqueeze(1)
            covs = covs.unsqueeze(1)
            return w.detach().cpu().numpy(), loc.detach().cpu().numpy(), covs.detach().cpu().numpy()

        raise TypeError(f"Unsupported distribution type for extraction: {type(base)}")

    def prepare_human_predictions(self, pred_dists, agent_batches):
        human_preds = {}
        for batch in agent_batches:
            pid = int(batch.agent_name[0])
            raw = pred_dists.get(pid, {})
            if not raw:
                continue

            dist = self._extract_first_distribution(raw)
            if dist is None:
                continue

            w, means_rel, covs = self.extract_gmm_components_per_timestep(dist)

            last_pos = batch.curr_agent_state[0][:2].cpu().numpy()
            adj_means = means_rel + last_pos

            d = adj_means[0, 0] - last_pos
            n = np.linalg.norm(d)
            if n < 1e-9:
                u_hat = np.array([1.0, 0.0], dtype=np.float64)
            else:
                u_hat = (d / n).astype(np.float64)

            human_preds[pid] = {
                'current_position': last_pos,
                'means': adj_means,
                'covariances': covs,
                'weights': w,
                'u_hat': u_hat,
            }
        return human_preds

    def _refresh_assumed_params(self):
        if self.param_predictor is None:
            return
        self.human_params = self.param_predictor.predict_params_from_env(self.env)

    def _update_robot_distribution(
        self,
        human_predictions,
        human_params,
        prediction_horizon=8,
        beta=1.0,
        eta=0.25,
        psi=1e-3,
        max_iter=50,
    ):
        safety_margin = 1.0
        reach = max(
            getattr(self.robot, "detection_range", 0.0),
            self.robot.speed * prediction_horizon + safety_margin
        )

        self.robot._generate_probability_map(reach)
        self.robot._assign_probabilities_along_optimal_path()  

        near_preds = {
            i: p for i, p in human_predictions.items()
            if np.linalg.norm(p['current_position'] - self.robot.current_position) <= reach
        }

        if self.robot.probability_map is None or len(self.robot.probability_map) == 0:
            return

        util = np.zeros(len(self.robot.probability_map), dtype=np.float64)
        self.robot.collision_calculator.dt = self.robot.timestep_duration

        for k, pt in enumerate(self.robot.probability_map):
            util[k] = self.robot.collision_calculator.compute_utility_at_point(
                pt,
                near_preds,
                human_params,
                self.robot.current_position,
                self.robot.goal_position,
                horizon_T=prediction_horizon,
            )

        pi = np.asarray(self.robot.point_probabilities, dtype=np.float64)
        pi = np.clip(pi, 1e-12, None)
        pi = pi / (pi.sum() + 1e-12)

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

        self.robot.point_probabilities = pi

    def run_simulation(self, frame_queue=None, max_ahead=500):
        _ = self.env.reset()

        if self.param_source == 'assumed':
            self._refresh_assumed_params()

        done = False
        goal_reached_ct = 0
        robot_can_move = False
        previous_collision_humans = None
        previous_collision_frame = None

        human_preds = {}

        self.optimal_path_length += np.linalg.norm(self.robot.current_position - self.robot.goal_position)

        while not done:
            obs, reward, done, info = self.env.step()
            sim_frame = self.env.frame_number

            if (sim_frame >= self.prediction_start_step and
                    sim_frame % self.prediction_interval == 0):
                batches = self.converter.convert_to_agent_batch(self.env.get_current_states())

                pred_dists = {}
                for b in batches:
                    if int(b.data_idx.item()) % 8 == 0 and len(b.agent_hist) > 0:
                        pid = int(b.agent_name[0])
                        pred_dists[pid] = self.predictor.predict_from_agent_batch(
                            b, prediction_horizon=8
                        )

                human_preds = self.prepare_human_predictions(pred_dists, batches)

                if self.param_source == 'assumed':
                    self._refresh_assumed_params()

                self._update_robot_distribution(
                    human_preds, self.human_params,
                    prediction_horizon=8,
                    beta=1.0
                )

                self.robot.sample_trajectory_from_probability_map(num_steps=8, num_trajectories=10)
                robot_can_move = True

            if robot_can_move:
                self.robot.step()

                curr = self.robot.current_position.copy()
                dist = np.linalg.norm(curr - self.prev_robot_pos)
                self.total_distance_travelled += dist
                self.prev_robot_pos = curr

                if self.robot.target_reached:
                    print(f"[GOAL] Robot reached goal at frame {sim_frame} with goal count {goal_reached_ct}")
                    goal_reached_ct += 1
                    self.optimal_path_length += np.linalg.norm(curr - self.robot.goal_position)

                for i in range(self.env.num_humans):
                    human_pos = np.array(self.env.sim.getAgentPosition(i))
                    d = np.linalg.norm(curr - human_pos)
                    if d < self.min_distance_to_human:
                        self.min_distance_to_human = d

                    if d <= self.robot_radius*2 and not self.collision_flags[i]:
                        if (previous_collision_humans is None or previous_collision_humans != i
                                or sim_frame - previous_collision_frame > 30):
                            previous_collision_humans = i
                            previous_collision_frame = sim_frame
                            self.num_collisions += 1
                            self.collision_flags[i] = True
                            print(f"[Warning] Collision with human {i} at frame {sim_frame} (total {self.num_collisions})")
                    elif d > self.robot_radius*2:
                        self.collision_flags[i] = False

                    if d <= self.safety_distance + self.robot_radius*2  and not self.safety_flags[i]:
                        self.num_safety_violations += 1
                        self.safety_flags[i] = True
                        print(f"[Caution] Safety violation with human {i} at frame {sim_frame} (total {self.num_safety_violations})")
                    elif d > self.safety_distance + self.robot_radius*2:
                        self.safety_flags[i] = False

            human_positions = [self.env.sim.getAgentPosition(i) for i in range(self.env.num_humans)]
            goals = [goal for _, goal in self.env.humans]
            frame_data = {
                'frame_number': sim_frame,
                'human_positions': human_positions,
                'goals': goals,
                'robot_position': self.robot.current_position.copy(),
                'robot_goal': self.robot.goal_position.copy(),
                'robot_trajectory': self.robot.trajectory.copy(),
                'human_preds': human_preds,
                'plot_probability_map': self.plot_probability_map,
                'probability_map': getattr(self.robot, 'probability_map', None),
                'point_probabilities': getattr(self.robot, 'point_probabilities', None),
                'human_radius': self.human_radius,
                'robot_radius': self.robot_radius,
            }

            if frame_queue is not None:
                frame_queue.put(frame_data)
                if frame_queue.qsize() > max_ahead:
                    frame_queue.get()

            if sim_frame % 100 == 0:
                distance_to_goal = np.linalg.norm(self.robot.current_position - self.robot.goal_position)
                print(f"Frame {sim_frame}: Robot {self.robot.current_position}  Goal {self.robot.goal_position}  Dist {distance_to_goal:.2f}")

            if goal_reached_ct >= 350:
                done = True

        if frame_queue is not None:
            frame_queue.put(None)

        self.path_length_ratio = (
            self.total_distance_travelled / self.optimal_path_length
            if self.optimal_path_length > 0 else float('inf')
        )

        print(f"Path-length ratio: {self.path_length_ratio:.2f}")
        print(f"Total distance: {self.total_distance_travelled:.2f}")
        print(f"Collisions: {self.num_collisions}")
        print(f"Min distance to human: {self.min_distance_to_human:.2f}")
        print(f"Safety violations (<{self.safety_distance} m): {self.num_safety_violations}")

        pd.DataFrame([{
            'path_length_ratio': self.path_length_ratio,
            'total_distance_travelled': self.total_distance_travelled,
            'num_collisions': self.num_collisions,
            'min_distance_to_human': self.min_distance_to_human,
            'num_safety_violations': self.num_safety_violations
        }]).to_csv('simulation_tracking_log_assumed.csv', index=False)


class Visualizer:
    def __init__(self, num_humans, human_radius, robot_radius):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(0, 10)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.grid(False)

        self.human_scatters = [self.ax.scatter([], [], color='blue', s=100) for _ in range(num_humans)]
        self.goal_scatters = [self.ax.scatter([], [], color='red', s=100, marker='X') for _ in range(num_humans)]
        self.human_radius_circles = [plt.Circle((0, 0), human_radius, color='blue', fill=False) for _ in range(num_humans)]
        for c in self.human_radius_circles:
            self.ax.add_artist(c)
        self.human_texts = [self.ax.text(0, 0, str(i), fontsize=10, ha='center') for i in range(num_humans)]

        self.robot_scatter = self.ax.scatter([], [], color='black', s=100, marker='o')
        self.robot_radius_circle = plt.Circle((0, 0), robot_radius, color='yellow', fill=False)
        self.ax.add_artist(self.robot_radius_circle)
        self.robot_goal_scatter = self.ax.scatter([], [], color='green', s=100, marker='*')
        self.robot_traj_line, = self.ax.plot([], [], 'g-', lw=2)

        self.prob_scat = self.ax.scatter([], [], c=[], cmap='RdYlGn', s=50)

    def update(self, frame_data):
        for p in list(self.ax.patches):
            if isinstance(p, patches.Ellipse):
                p.remove()

        for i, pos in enumerate(frame_data['human_positions']):
            self.human_scatters[i].set_offsets(pos)
            self.human_radius_circles[i].center = pos
            self.goal_scatters[i].set_offsets(frame_data['goals'][i])
            self.human_texts[i].set_position((pos[0], pos[1] + 0.25))

        for pred in frame_data['human_preds'].values():
            means = pred['means']
            covs = pred['covariances']
            for mean, cov in zip(means, covs):
                eigvals, eigvecs = np.linalg.eigh(cov)
                width, height = 2 * np.sqrt(eigvals)
                angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
                e = patches.Ellipse(
                    mean, width, height, angle,
                    edgecolor='orange', facecolor='none',
                    lw=2, alpha=0.7
                )
                self.ax.add_patch(e)

        rp = frame_data['robot_position']
        self.robot_scatter.set_offsets(rp)
        self.robot_radius_circle.center = rp
        self.robot_goal_scatter.set_offsets(frame_data['robot_goal'])

        traj = frame_data['robot_trajectory']
        if traj is not None and hasattr(traj, "size") and traj.size > 0:
            xs, ys = traj[:, 0], traj[:, 1]
            self.robot_traj_line.set_data(xs, ys)

        if (frame_data['plot_probability_map']
                and frame_data['probability_map'] is not None
                and frame_data['point_probabilities'] is not None):
            self.prob_scat.set_offsets(frame_data['probability_map'])
            self.prob_scat.set_array(frame_data['point_probabilities'])

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


def display_loop(frame_queue, fps=5):
    vis = None
    while True:
        frame_data = frame_queue.get()
        if frame_data is None:
            break
        if vis is None:
            vis = Visualizer(
                num_humans=len(frame_data['human_positions']),
                human_radius=frame_data['human_radius'],
                robot_radius=frame_data['robot_radius']
            )
        vis.update(frame_data)
        time.sleep(1.0 / fps)
    plt.ioff()
    plt.show()


def main():
    seed = 69
    np.random.seed(seed)
    torch.manual_seed(seed)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--param_source',
        choices=['truth', 'assumed', 'fixed'],
        default='assumed',
        help=("truth   : use agent_parameters.py\n"
              "assumed : use learned parameter predictor\n"
              "fixed   : fixed human parameters")
    )
    parser.set_defaults(visualization=False)
    args = parser.parse_args()

    print(f"Using parameter source: {args.param_source}")

    if args.param_source == 'truth':
        from agent_parameters import AGENT_PARAMS as HUMAN_PARAMS
    elif args.param_source == 'assumed':
        HUMAN_PARAMS = None
    elif args.param_source == 'fixed':
        from fix_human_parameter import AGENT_PARAMS as HUMAN_PARAMS
    else:
        HUMAN_PARAMS = None

    sim = CrowdSimWithRobotAndPrediction(
        prediction_start_step=8,
        prediction_interval=8,
        safety_distance=0.5,
        agent_params=HUMAN_PARAMS,
        param_source=args.param_source,
        model_dir="/mnt/d/Research_Project_Current/Human_Reactive/",
        checkpoint_cont="checkpoint_cont_epoch_1.pth",
        checkpoint_cat="checkpoint_cat_epoch_1.pth",
        param_seq_length=20,
        param_maxNumPeds=10,
        param_num_classes=3,
        param_grid_size=4,
        param_neighborhood_size=10.0,
        param_rnn_size=128,
        param_embedding_size=64,
        param_gru=True,
        use_predicted_group=True,
    )

    if args.visualization:
        frame_queue = queue.Queue(maxsize=500)
        sim_thread = threading.Thread(target=sim.run_simulation, args=(frame_queue, 500), daemon=True)
        display_thread = threading.Thread(target=display_loop, args=(frame_queue,), daemon=True)
        sim_thread.start()
        display_thread.start()
        try:
            while sim_thread.is_alive() and display_thread.is_alive():
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("Interrupted by user.")
        sys.exit(0)
    else:
        try:
            sim.run_simulation()
        except KeyboardInterrupt:
            print("Interrupted by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
