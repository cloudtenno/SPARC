import torch
import numpy as np
import math

from trajdata import UnifiedDataset, AgentType, AgentBatch

class AgentBatchConverter:
    def __init__(self, device='cpu'):
        self.device = device

    def generate_agent_hist_and_fut(self, current_states):
        agent_hist = {}
        agent_fut = {}
        for agent, states in current_states.items():
            if len(states) < 16:
                continue  # Not enough states to calculate the history and future

            history = []
            future = []
            current_state = states[7]
            for i in range(8):
                past_state = states[-(i + 1)]
                x_diff = current_state["X"] - past_state["X"]
                y_diff = current_state["Y"] - past_state["Y"]
                x_vel = current_state["Xd"]
                y_vel = current_state["Yd"]
                x_acc = current_state["Xdd"]
                y_acc = current_state["Ydd"]
                heading_diff = current_state["H"] - past_state["H"]
                sine_heading_diff = math.sin(heading_diff)
                cosine_heading_diff = math.cos(heading_diff)

                history.append([
                    x_diff, y_diff, x_vel, y_vel, x_acc, y_acc,
                    sine_heading_diff, cosine_heading_diff
                ])

            for i in range(8, 16):
                past_state = states[-(i + 1)]
                x_diff = current_state["X"] - past_state["X"]
                y_diff = current_state["Y"] - past_state["Y"]
                x_vel = current_state["Xd"]
                y_vel = current_state["Yd"]
                x_acc = current_state["Xdd"]
                y_acc = current_state["Ydd"]
                heading_diff = current_state["H"] - past_state["H"]
                sine_heading_diff = math.sin(heading_diff)
                cosine_heading_diff = math.cos(heading_diff)

                future.append([
                    x_diff, y_diff, x_vel, y_vel, x_acc, y_acc,
                    sine_heading_diff, cosine_heading_diff
                ])

            agent_hist[agent] = history[::-1]  # Reverse to match the desired order
            agent_fut[agent] = future  # Future does not need reversing

        return agent_hist, agent_fut

    def generate_neigh_hist_and_fut(self, current_states):
        neigh_hist = {}
        neigh_fut = {}
        for i, i_states in current_states.items():
            if len(i_states) < 16:
                continue  # Not enough states to calculate the history and future

            i_hist = []
            i_fut = []
            i_latest_state = i_states[7]  # Fixed state for the i-th agent
            for j, j_states in current_states.items():
                if i == j or len(j_states) < 16:
                    continue  # Skip the same agent or if there are not enough states

                j_hist = []
                j_fut = []
                for k in range(8):
                    j_past_state = j_states[-(k + 1)]
                    x_diff = i_latest_state["X"] - j_past_state["X"]
                    y_diff = i_latest_state["Y"] - j_past_state["Y"]
                    x_vel = i_latest_state["Xd"]
                    y_vel = i_latest_state["Yd"]
                    x_acc = i_latest_state["Xdd"]
                    y_acc = i_latest_state["Ydd"]
                    heading_diff = i_latest_state["H"] - j_past_state["H"]
                    sine_heading_diff = math.sin(heading_diff)
                    cosine_heading_diff = math.cos(heading_diff)

                    j_hist.append([
                        x_diff, y_diff, x_vel, y_vel, x_acc, y_acc,
                        sine_heading_diff, cosine_heading_diff
                    ])

                for k in range(8, 16):
                    j_past_state = j_states[-(k + 1)]
                    x_diff = i_latest_state["X"] - j_past_state["X"]
                    y_diff = i_latest_state["Y"] - j_past_state["Y"]
                    x_vel = i_latest_state["Xd"]
                    y_vel = i_latest_state["Yd"]
                    x_acc = i_latest_state["Xdd"]
                    y_acc = i_latest_state["Ydd"]
                    heading_diff = i_latest_state["H"] - j_past_state["H"]
                    sine_heading_diff = math.sin(heading_diff)
                    cosine_heading_diff = math.cos(heading_diff)

                    j_fut.append([
                        x_diff, y_diff, x_vel, y_vel, x_acc, y_acc,
                        sine_heading_diff, cosine_heading_diff
                    ])

                i_hist.append(j_hist[::-1])  # Reverse to match the desired order
                i_fut.append(j_fut)  # Future does not need reversing

            neigh_hist[i] = [i_hist]  # Wrap in an additional set of brackets
            neigh_fut[i] = [i_fut]  # Wrap in an additional set of brackets

        return neigh_hist, neigh_fut

    def convert_to_agent_batch(self, current_states) -> AgentBatch:
        agent_hist, agent_fut = self.generate_agent_hist_and_fut(current_states)
        neigh_hist, neigh_fut = self.generate_neigh_hist_and_fut(current_states)

        agent_batches = []
        running_number = 0  # Initialize running number for data_idx

        num_agents = len(current_states)
        num_neighbors = num_agents - 1  # Since one agent is the focal agent

        for agent_id, states in current_states.items():
            agent_name = [str(agent_id)]
            agent_type = torch.tensor([AgentType.PEDESTRIAN], dtype=torch.long).to(self.device)
            curr_agent_state = [
                [  # Wrapping in an additional set of brackets
                    states[-1]["X"], states[-1]["Y"],
                    states[-1]["Xd"], states[-1]["Yd"],
                    states[-1]["Xdd"], states[-1]["Ydd"],
                    states[-1]["H"]
                ]
            ]

            agent_hist_data = agent_hist.get(agent_id, [])
            agent_hist_tensor = torch.tensor(agent_hist_data, dtype=torch.float32).view(-1, 8, 8)

            agent_hist_extent = torch.tensor([[0.3, 0.3, 1.7]] * 8, dtype=torch.float32).view(1, 8, 3)
            agent_hist_len = torch.tensor([8])

            agent_fut_data = agent_fut.get(agent_id, [])
            agent_fut_tensor = torch.tensor(agent_fut_data, dtype=torch.float32).view(-1, 8, 8)

            agent_fut_extent = torch.tensor([[0.3, 0.3, 1.7]] * 8, dtype=torch.float32).view(1, 8, 3)
            agent_fut_len = torch.tensor([8])

            neigh_hist_data = neigh_hist.get(agent_id, [])
            if len(neigh_hist_data) > 0:
                neigh_hist_tensor = torch.tensor(neigh_hist_data, dtype=torch.float32).view(-1, num_neighbors, 8, 8)
            else:
                neigh_hist_tensor = torch.zeros((1, 0, 8, 8), dtype=torch.float32)  # Adding one more bracket

            neigh_hist_extent = torch.tensor([[[[0.3, 0.3, 1.7]] * 8] * num_neighbors], dtype=torch.float32)
            neigh_hist_len = torch.tensor([[8] * num_neighbors])

            neigh_fut_data = neigh_fut.get(agent_id, [])
            if len(neigh_fut_data) > 0:
                neigh_fut_tensor = torch.tensor(neigh_fut_data, dtype=torch.float32).view(-1, num_neighbors, 8, 8)
            else:
                neigh_fut_tensor = torch.zeros((1, 0, 8, 8), dtype=torch.float32)  # Adding one more bracket

            neigh_fut_extent = torch.tensor([[[[0.3, 0.3, 1.7]] * 8] * num_neighbors], dtype=torch.float32)
            neigh_fut_len = torch.tensor([[8] * num_neighbors])  # Ensure the length matches the number of neighbors

            agents_from_world_tf = torch.tensor([[[np.identity(3).tolist()]]], dtype=torch.float32)  # Wrapping in an additional set of brackets

            for scene_idx in range(8):
                agent_batch = AgentBatch(
                    data_idx=torch.tensor([running_number]),
                    scene_ts=torch.tensor([scene_idx]),
                    dt=torch.tensor([0.1], dtype=torch.float32),
                    agent_name=agent_name,
                    agent_type=agent_type,
                    curr_agent_state=torch.tensor(curr_agent_state, dtype=torch.float32),
                    agent_hist=agent_hist_tensor,
                    agent_hist_extent=agent_hist_extent,
                    agent_hist_len=agent_hist_len,
                    agent_fut=agent_fut_tensor,
                    agent_fut_extent=agent_fut_extent,
                    agent_fut_len=agent_fut_len,
                    num_neigh=torch.tensor([num_neighbors]),
                    neigh_types=torch.tensor([[AgentType.PEDESTRIAN] * num_neighbors], dtype=torch.long),
                    neigh_hist=neigh_hist_tensor,
                    neigh_hist_extents=neigh_hist_extent,
                    neigh_hist_len=neigh_hist_len,
                    neigh_fut=neigh_fut_tensor,
                    neigh_fut_extents=neigh_fut_extent,
                    neigh_fut_len=neigh_fut_len,
                    robot_fut=None,
                    robot_fut_len=torch.tensor([0]),
                    map_names=None,
                    maps=None,
                    maps_resolution=None,
                    vector_maps=None,
                    rasters_from_world_tf=None,
                    agents_from_world_tf=agents_from_world_tf,
                    scene_ids=[],
                    history_pad_dir=None,
                    extras={}
                )

                agent_batches.append(agent_batch)
                running_number += 1

        return agent_batches
