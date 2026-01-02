import argparse
import importlib
import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
import threading
import queue
import time
import matplotlib.patches as patches
import pandas as pd 

from simulator import CrowdSimEnv
from Agent_Batch_Converter import AgentBatchConverter
from traj_prediction import Traj_Prediction
from robot_orca import Robot


class CrowdSimWithRobotAndPrediction:
    def __init__(self,
                 num_humans=5,
                 prediction_start_step=10,
                 prediction_interval=8,
                 safety_distance=0.5,
                 agent_params=None,
                 prediction_noise_std=0.0):

        print(f"Initializing simulation with {num_humans} humans.")
        # ------------------------------------------------------------------ #
        #  environment & robot                                              #
        # ------------------------------------------------------------------ #
        self.env = CrowdSimEnv(num_humans=num_humans)

        # Use env time step if available
        timestep = getattr(self.env, "time_step", 0.1)
        self.robot = Robot(grid_size=(10, 10),
                           speed=0.5,
                           timestep_duration=timestep,
                           wc=1, wd=0.2, wg=0.6,
                           debug=False)

        self.human_params = agent_params
        print(f"Using human parameters: {self.human_params}")

        self.human_radius = self.env.get_human_radius()
        self.robot_radius = 0.30
        self.robot.human_radius = float(self.human_radius)

        self.prediction_start_step = prediction_start_step
        self.prediction_interval = prediction_interval
        self.safety_distance = safety_distance

        self.reset_run_statistics()

        self.prediction_noise_std = prediction_noise_std
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.converter = AgentBatchConverter(device=device)
        model_dir = "/mnt/d/Research_Project_Current/Human_Reactive/"
        self.predictor = Traj_Prediction(model_dir, device=device)

        # ORCA variant: no probability map plotting
        self.plot_probability_map = False

        print(f'Robot Parameters: wc={self.robot.wc}, wd={self.robot.wd}, wg={self.robot.wg}')

    # ====================================================================== #
    #                       STATISTICS & HELPERS                             #
    # ====================================================================== #
    def reset_run_statistics(self):
        self.total_distance_travelled = 0.0
        self.num_collisions = 0
        self.min_distance_to_human = float('inf')
        self.num_safety_violations = 0
        self.prev_robot_pos = np.zeros(2)  # will be set on first step
        self.optimal_path_length = 0
        self.path_length_ratio = 0.0
        self.collision_flags = False
        self.safety_flags = False

        self.tracking_dict = {
            'run': [], 'total_distance': [], 'opt_path': [],
            'collisions': [], 'min_dist': [], 'safety_viol': [],
            'path_ratio': []
        }

    def prepare_human_predictions(self, pred_dists, agent_batches):
        human_preds = {}
        for batch in agent_batches:
            pid = int(batch.agent_name[0])
            gmm2d_dict = pred_dists.get(pid, {})
            if not gmm2d_dict:
                continue
            gmm2d = next(iter(gmm2d_dict.values()))
            means = gmm2d.component_distribution.loc.squeeze().cpu().numpy()
            scale = gmm2d.component_distribution.scale_tril.squeeze().cpu().numpy()
            last_pos = batch.curr_agent_state[0][:2].cpu().numpy()
            adj_means = means + last_pos
            covs = [scale[t] @ scale[t].T for t in range(adj_means.shape[0])]

            if self.prediction_noise_std > 0.0:
                sigma = self.prediction_noise_std
                adj_means = adj_means + np.random.normal(0.0, sigma, size=adj_means.shape)
                covs = [c + (sigma ** 2) * np.eye(2) for c in covs]

            human_preds[pid] = {
                'current_position': last_pos,
                'means': adj_means,
                'covariances': covs
            }
        return human_preds

    def run_simulation(self, frame_queue=None, max_ahead=500):
        _ = self.env.reset()
        done = False
        goal_reached_ct = 0
        robot_can_move = False
        self.prev_robot_pos = self.robot.current_position.copy()
        self.optimal_path_length += np.linalg.norm(self.robot.current_position - self.robot.goal_position)

        while not done:
            obs, reward, done, info = self.env.step()
            sim_frame = self.env.frame_number

            # prediction + ORCA planning update
            if (sim_frame >= self.prediction_start_step and
                    sim_frame % self.prediction_interval == 0):
                batches = self.converter.convert_to_agent_batch(
                    self.env.get_current_states())
                pred_dists = {}
                for b in batches:
                    if int(b.data_idx.item()) % 8 == 0 and len(b.agent_hist) > 0:
                        pid = int(b.agent_name[0])
                        pred_dists[pid] = self.predictor.predict_from_agent_batch(
                            b, prediction_horizon=8)
                human_preds = self.prepare_human_predictions(pred_dists, batches)

                # Cache neighbors for ORCA and plan a short rollout
                self.robot.perform_bayesian_update(human_preds, self.human_params, prediction_horizon=8)
                self.robot.sample_trajectory_from_probability_map(num_steps=8)
                robot_can_move = True

            if robot_can_move:
                # -- move robot (ORCA) --
                self.robot.step()

                # === begin tracking logic ===
                curr = self.robot.current_position.copy()
                dist = np.linalg.norm(curr - self.prev_robot_pos)
                self.total_distance_travelled += dist
                self.prev_robot_pos = curr

                if self.robot.target_reached:
                    print(f"[GOAL] Robot reached goal at frame {sim_frame} with goal count {goal_reached_ct}")
                    goal_reached_ct += 1
                    self.optimal_path_length += np.linalg.norm(curr - self.robot.goal_position)
                    self.collision_flags = False
                    self.safety_flags = False

                # collisions & safety
                for i in range(self.env.num_humans):
                    human_pos = np.array(self.env.sim.getAgentPosition(i))
                    d = np.linalg.norm(curr - human_pos)
                    self.min_distance_to_human = min(self.min_distance_to_human, d)

                    if d <= self.robot_radius and not self.collision_flags:
                        self.num_collisions += 1
                        self.collision_flags = True
                        print(f"[Warning] Collision with human {i} at frame {sim_frame} (total {self.num_collisions})")

                    if d <= self.safety_distance and not self.safety_flags:
                        self.num_safety_violations += 1
                        self.safety_flags = True
                        print(f"[Caution] Safety violation with human {i} at frame {sim_frame} (total {self.num_safety_violations})")
            human_positions = [self.env.sim.getAgentPosition(i) for i in range(self.env.num_humans)]
            goals = [goal for _, goal in self.env.humans]
            frame_data = {
                'frame_number': sim_frame,
                'human_positions': human_positions,
                'goals': goals,
                'robot_position': self.robot.current_position.copy(),
                'robot_goal': self.robot.goal_position.copy(),
                'robot_trajectory': self.robot.trajectory.copy(),
                'human_preds': human_preds if 'human_preds' in locals() else {},
                'plot_probability_map': False,            
                'probability_map': None,
                'point_probabilities': None,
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

        self.path_length_ratio = (self.total_distance_travelled / self.optimal_path_length
                                  if self.optimal_path_length > 0 else float('inf'))

        print(f"Path-length ratio: {self.path_length_ratio:.2f}")
        print(f"Total distance: {self.total_distance_travelled:.2f}")
        print(f"Collisions: {self.num_collisions}")
        print(f"Min distance to human: {self.min_distance_to_human:.2f}")
        print(f"Safety violations (<{self.safety_distance} m): {self.num_safety_violations}")

        # save CSV
        pd.DataFrame([{
            'path_length_ratio': self.path_length_ratio,
            'total_distance_travelled': self.total_distance_travelled,
            'num_collisions': self.num_collisions,
            'min_distance_to_human': self.min_distance_to_human,
            'num_safety_violations': self.num_safety_violations
        }]).to_csv('simulation_tracking_log_orca_5.csv', index=False)


import matplotlib.patches as patches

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
        # clear old prediction ellipses
        for p in list(self.ax.patches):
            if isinstance(p, patches.Ellipse):
                p.remove()

        # humans & goals
        for i, pos in enumerate(frame_data['human_positions']):
            self.human_scatters[i].set_offsets(pos)
            self.human_radius_circles[i].center = pos
            self.goal_scatters[i].set_offsets(frame_data['goals'][i])
            self.human_texts[i].set_position((pos[0], pos[1] + 0.25))

        # prediction ellipses
        for pred in frame_data['human_preds'].values():
            means = pred['means']
            covs = pred['covariances']
            for mean, cov in zip(means, covs):
                eigvals, eigvecs = np.linalg.eigh(cov)
                width, height = 2 * np.sqrt(eigvals)
                angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
                e = patches.Ellipse(mean, width, height, angle,
                                    edgecolor='orange', facecolor='none',
                                    lw=2, alpha=0.7)
                self.ax.add_patch(e)

        # robot
        rp = frame_data['robot_position']
        self.robot_scatter.set_offsets(rp)
        self.robot_radius_circle.center = rp
        self.robot_goal_scatter.set_offsets(frame_data['robot_goal'])
        traj = frame_data['robot_trajectory']
        if traj is not None and getattr(traj, "size", 0) > 0:
            xs, ys = traj[:, 0], traj[:, 1]
            self.robot_traj_line.set_data(xs, ys)


        self.prob_scat.set_visible(False)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()


def display_loop(frame_queue, fps=50):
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
    parser.add_argument('--param_source',
                        choices=['truth', 'assumed', 'fixed'],
                        default='truth',
                        help=("truth   : use agent_parameters.py\n"
                              "assumed : use assumed_human_parameter.py\n"
                              "fixed   : fixed human parameters"))
    parser.set_defaults(visualization=False)
    args = parser.parse_args()

    print(f"Using parameter source: {args.param_source}")

    if args.param_source == 'truth':
        from agent_parameters import AGENT_PARAMS as HUMAN_PARAMS
    elif args.param_source == 'assumed':
        from assumed_human_parameter import AGENT_PARAMS as HUMAN_PARAMS
    elif args.param_source == 'fixed':
        from fix_human_parameter import AGENT_PARAMS as HUMAN_PARAMS
    else:
        HUMAN_PARAMS = None  # not used by ORCA but kept for compatibility

    sim = CrowdSimWithRobotAndPrediction(
        num_humans=5,
        prediction_start_step=8,
        prediction_interval=8,
        safety_distance=0.5,
        agent_params=HUMAN_PARAMS,
        prediction_noise_std=0.00
    )

    if args.visualization:
        frame_queue = queue.Queue(maxsize=500)
        sim_thread = threading.Thread(target=sim.run_simulation,
                                      args=(frame_queue, 500), daemon=True)
        display_thread = threading.Thread(target=display_loop,
                                          args=(frame_queue,), daemon=True)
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
