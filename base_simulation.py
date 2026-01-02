import numpy as np
import matplotlib.pyplot as plt
import signal
import sys
import pandas as pd
import torch
from scipy.stats import multivariate_normal
import matplotlib.patches as patches
import os
import time
import random

from CrowdNav.simulator import CrowdSimEnv
from CrowdNav.Agent_Batch_Converter import AgentBatchConverter
from traj_prediction import Traj_Prediction

from agent_parameters import AGENT_PARAMS, assign_positions  

class CrowdSimWithPrediction:
    def __init__(self, num_humans=15, prediction_start_step=10, visualize=True, 
                 prediction_enabled=True, max_frames=500, group_generation_percentage=0):
        self.num_humans = num_humans
        self.prediction_start_step = prediction_start_step
        self.visualize = visualize
        self.prediction_enabled = prediction_enabled
        self.max_frames = max_frames
        self.group_generation_percentage = group_generation_percentage
        
        base_folder = "simulation_result"
        os.makedirs(base_folder, exist_ok=True)
        existing_runs = []
        for folder in os.listdir(base_folder):
            if folder.startswith("trajectory_logs_run"):
                run_str = folder.replace("trajectory_logs_run", "")
                if run_str.isdigit():
                    existing_runs.append(int(run_str))
        self.simulation_count = max(existing_runs) + 1 if existing_runs else 1
        self.base_folder = base_folder

        self.env = CrowdSimEnv(num_humans=num_humans)
        self.env.num_humans = num_humans

        self.human_radius = self.env.get_human_radius() if hasattr(self.env, 'get_human_radius') else 0.3

        if self.visualize:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(10, 10))
            self.ax.grid(False)
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.ax.set_xticklabels([])
            self.ax.set_yticklabels([])

            self.human_scatters = [
                self.ax.scatter([], [], color='blue', s=100, label='Human' if i == 0 else "")
                for i in range(self.env.num_humans)
            ]
            self.goal_scatters = [
                self.ax.scatter([], [], color='red', s=100, marker='X', label='Goal' if i == 0 else "")
                for i in range(self.env.num_humans)
            ]
            self.human_radius_circles = [
                plt.Circle((0, 0), self.human_radius, color='blue', fill=False)
                for _ in range(self.env.num_humans)
            ]
            for circle in self.human_radius_circles:
                self.ax.add_artist(circle)
            
            self.ax.set_xlim(0, 10)
            self.ax.set_ylim(0, 10)
            self.ax.legend()
            self.human_texts = [
                self.ax.text(0, 0, str(i), fontsize=12, ha='center')
                for i in range(self.env.num_humans)
            ]

        if self.prediction_enabled:
            self.converter = AgentBatchConverter(device='cuda' if torch.cuda.is_available() else 'cpu')
            model_dir = "/mnt/d/Research_Project_Current/Human_Reactive/"  # Adjust path as needed.
            self.predictor = Traj_Prediction(model_dir, device='cuda' if torch.cuda.is_available() else 'cpu')

    def generate_agent_params(self):
        
        new_params = {}
        for i in range(self.num_humans):
            # For each parameter, we sample from a normal distribution and clip to the desired range.
            comfort_distance = np.clip(np.random.normal(loc=0.7, scale=0.05), 0.5, 1)
            reaction_time = np.clip(np.random.normal(loc=0.55, scale=0.15), 0.1, 1)
            aggressiveness = np.clip(np.random.normal(loc=0.4, scale=0.05), 0.1, 1)
            time_urgency = np.clip(np.random.normal(loc=1.5, scale=0.1), 1, 3)
            if np.random.rand() < self.group_generation_percentage:
                group = 1
            else:
                group = None
            risk_tolerance = np.clip(np.random.normal(loc=1, scale=0.05), 0.1, 1)
            preferred_lateral_passing_distance = np.clip(np.random.normal(loc=0.6, scale=0.1), 0.5, 1)
            attentiveness = np.clip(np.random.normal(loc=0.8, scale=0.05), 0.1, 1)
            preferred_moving_speed = np.clip(np.random.normal(loc=0.6, scale=0.1), 0.3, 1)
            decision_uncertainty = np.clip(np.random.normal(loc=0.12, scale=0.1), 0.1, 0.3)

            new_params[i] = {
                'comfort_distance': float(comfort_distance),
                'reaction_time': float(reaction_time),
                'aggressiveness': float(aggressiveness),
                'time_urgency': float(time_urgency),
                'group': group,
                'risk_tolerance': float(risk_tolerance),
                'preferred_lateral_passing_distance': float(preferred_lateral_passing_distance),
                'attentiveness': float(attentiveness),
                'preferred_moving_speed': float(preferred_moving_speed),
                'decision_uncertainty': float(decision_uncertainty)
            }
        return new_params

    def visualize_human_future_trajectory(self, pred_dists, agent_batches):
        if not self.visualize:
            return
        # Remove previous ellipses.
        for patch in self.ax.patches[:]:
            if isinstance(patch, patches.Ellipse):
                patch.remove()
        
        # Draw new ellipses for each agent.
        for agent_id, agent_batch in enumerate(agent_batches):
            gmm2d_dict = pred_dists.get(agent_id, {})
            if not gmm2d_dict:
                continue

            gmm2d = next(iter(gmm2d_dict.values()))
            means = gmm2d.component_distribution.loc.squeeze().cpu().numpy()  # [T, 2]
            scale_tril = gmm2d.component_distribution.scale_tril.squeeze().cpu().numpy()  # [T, 2, 2]
            num_timesteps = means.shape[0]

            last_known_position = agent_batch.curr_agent_state[0][:2].cpu().numpy()
            for t in range(num_timesteps):
                mean = means[t] + last_known_position
                cov = scale_tril[t] @ scale_tril[t].T

                eigvals, eigvecs = np.linalg.eigh(cov)
                width, height = 2 * np.sqrt(eigvals)  # 2 std deviations.
                angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

                ellipse = patches.Ellipse(mean, width, height, angle=angle,
                                          edgecolor='orange', facecolor='none', lw=2, alpha=0.7)
                self.ax.add_patch(ellipse)
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def run_simulation(self):
        signal.signal(signal.SIGINT, self.handle_sigint)
        
        while True:
            new_params = self.generate_agent_params()
            from collections import defaultdict
            group_to_agents = defaultdict(list)
            for agent_id, params in new_params.items():
                g = params.get('group', None)
                if g is not None:
                    group_to_agents[g].append(agent_id)
            
            for group_id, agent_ids in group_to_agents.items():
                if not agent_ids:
                    continue
                leader_agent_id = random.choice(agent_ids)
                leader_param = new_params[leader_agent_id]
                
                for agent_id in agent_ids:
                    if agent_id != leader_agent_id:
                        new_params[agent_id] = dict(leader_param)
                        new_params[agent_id]['group'] = group_id
        
            AGENT_PARAMS.clear()
            AGENT_PARAMS.update(new_params)
            
            print(f"\nStarting simulation run {self.simulation_count} with agent parameters:")
            print(AGENT_PARAMS)
            
            positions = assign_positions(self.num_humans, new_params)
            print("Assigned positions:", positions)
            
            self.env = CrowdSimEnv(num_humans=self.num_humans)
            
            self.env.humans = [positions[i] for i in range(self.num_humans)]
            
            self.env.human_params = [new_params[i] for i in range(self.num_humans)]
            
            self.env.frame_number = 0  
            self.step_counter = 0
            print(f"Simulation run {self.simulation_count} started at time {time.strftime('%H:%M:%S')}")

            while self.env.frame_number < self.max_frames:
                obs, reward, done, info = self.env.step()
                if self.env.frame_number % 1000 == 0:
                    print(f"Frame {self.env.frame_number} of {self.simulation_count} at time {time.strftime('%H:%M:%S')}")

                if self.visualize:
                    for i in range(self.env.num_humans):
                        human_position = self.env.sim.getAgentPosition(i)
                        goal_position = self.env.humans[i][1]
                        self.human_scatters[i].set_offsets(human_position)
                        self.goal_scatters[i].set_offsets(goal_position)
                        self.human_radius_circles[i].center = human_position
                        self.human_texts[i].set_position((human_position[0], human_position[1] + 0.3))

                if self.prediction_enabled and self.env.frame_number >= self.prediction_start_step:
                    agent_batches = self.converter.convert_to_agent_batch(self.env.get_current_states())
                    pred_dists = {}
                    for agent_id, agent_batch in enumerate(agent_batches):
                        if agent_batch.data_idx % 8 == 0 and len(agent_batch.agent_hist) > 0:
                            pred_dists[agent_id] = self.predictor.predict_from_agent_batch(agent_batch, prediction_horizon=8)
                    self.visualize_human_future_trajectory(pred_dists, agent_batches)

                if self.visualize:
                    self.fig.canvas.draw()
                    self.fig.canvas.flush_events()

                self.step_counter += 1

            self.save_simulation_data()

    def save_simulation_data(self):
        print("\nMaximum frames reached. Saving trajectory data to CSV...")
        data = self.env.get_trajectory_data()
        df = pd.DataFrame(data, columns=["frame", "agent", "x", "y"])
        df.sort_values(by=["frame", "agent"], inplace=True)
        
        folder_name = os.path.join(self.base_folder, f"trajectory_logs_run{self.simulation_count}")
        os.makedirs(folder_name, exist_ok=True)
        
        csv_filename = os.path.join(folder_name, "trajectory_log.csv")
        df.to_csv(csv_filename, index=False)
        
        param_filename = os.path.join(folder_name, "trajectory_log_parameter.txt")
        with open(param_filename, 'w') as param_file:
            param_file.write(str(AGENT_PARAMS))
        
        print(f"Trajectory data saved to {csv_filename}.")
        print(f"Agent parameters saved to {param_filename}.")
        print("Restarting simulation with a fresh run...\n")
        
        # Increment simulation_count for the next run.
        self.simulation_count += 1


    def handle_sigint(self, sig, frame):
        print("\nReceived interrupt signal. Exiting gracefully...")
        if self.visualize:
            plt.close('all')
        time.sleep(1)
        sys.exit(0)

if __name__ == '__main__':
    crowd_sim_pred = CrowdSimWithPrediction(num_humans = 15, prediction_start_step=8, visualize=False, prediction_enabled=False, max_frames=200, group_generation_percentage=0)
    crowd_sim_pred.run_simulation()
