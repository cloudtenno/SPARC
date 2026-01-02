import os
import torch
import random
import pandas as pd
import ast

def load_trajectory_data(csv_file):
    df = pd.read_csv(csv_file)
    df = df.sort_values(by=["frame", "agent"])
    
    frames = sorted(df["frame"].unique())
    agents = sorted(df["agent"].unique())
    num_frames = len(frames)
    num_agents = len(agents)
    
    agent_to_index = {agent: idx for idx, agent in enumerate(agents)}
    frame_to_index = {frame: idx for idx, frame in enumerate(frames)}
    
    positions = torch.zeros((num_frames, num_agents, 2), dtype=torch.float)
    
    for _, row in df.iterrows():
        frame_idx = frame_to_index[row["frame"]]
        agent_idx = agent_to_index[row["agent"]]
        positions[frame_idx, agent_idx, 0] = row["x"]
        positions[frame_idx, agent_idx, 1] = row["y"]
    
    return positions, agent_to_index

def load_hyperparameters(param_file, agent_to_index):

    with open(param_file, 'r') as f:
        content = f.read()
    hp_dict = ast.literal_eval(content)
    
    hp_keys = ['comfort_distance', 'reaction_time', 'aggressiveness', 'time_urgency', 
               'group', 'risk_tolerance', 'preferred_lateral_passing_distance', 
               'attentiveness', 'preferred_moving_speed', 'decision_uncertainty']
    num_hparams = len(hp_keys)
    num_agents = len(agent_to_index)
    
    hparams_tensor = torch.zeros((num_agents, num_hparams), dtype=torch.float)
    
    for agent, idx in agent_to_index.items():
        key = int(agent) 
        if key in hp_dict:
            agent_params = hp_dict[key]
            values = []
            for i, k in enumerate(hp_keys):
                val = agent_params.get(k, 0.0)
                if k == 'group':
                    val = 0.0 if val is None else float(val)
                else:
                    val = float(val)
                values.append(val)
            hparams_tensor[idx] = torch.tensor(values)
        else:
            hparams_tensor[idx] = torch.zeros(num_hparams)
    
    return hparams_tensor

def prepare_random_hyperparameter_dataset(csv_file, param_file, seq_length, num_samples=None):
    positions, agent_to_index = load_trajectory_data(csv_file)
    hparams_tensor = load_hyperparameters(param_file, agent_to_index)
    
    num_frames, num_agents, _ = positions.shape
    valid_start_range = num_frames - seq_length + 1
    
    if num_samples is None or num_samples > valid_start_range:
        start_indices = list(range(valid_start_range))
        random.shuffle(start_indices)
    else:
        start_indices = random.sample(range(valid_start_range), num_samples)
    
    samples = []
    targets = []
    for start in start_indices:
        traj_seq = positions[start:start + seq_length, :, :]
        samples.append(traj_seq)
        targets.append(hparams_tensor)
        
    if len(samples) == 0:
        raise ValueError(f"No valid samples found in file: {csv_file}")
    
    samples = torch.stack(samples)
    targets = torch.stack(targets)
    
    return samples, targets, agent_to_index

def prepare_all_runs_dataset(base_dir, seq_length, num_random_samples_per_run):
    all_samples = []
    all_targets = []
    combined_agent_to_index = None
    
    run_dirs = [d for d in os.listdir(base_dir) if d.startswith("trajectory_logs_run")]
    print("Found run directories:", run_dirs)
    
    if not run_dirs:
        raise RuntimeError("No run directories found in the base directory. Please check your directory structure.")
    
    run_dirs.sort()
    
    for run_dir in run_dirs:
        run_path = os.path.join(base_dir, run_dir)
        csv_file = os.path.join(run_path, "trajectory_log.csv")
        param_file = os.path.join(run_path, "trajectory_log_parameter.txt")
        
        if not (os.path.isfile(csv_file) and os.path.isfile(param_file)):
            print(f"Skipping {run_dir} as necessary files were not found.")
            continue
        
        samples, targets, agent_to_index = prepare_random_hyperparameter_dataset(csv_file, param_file, seq_length, num_random_samples_per_run)
        all_samples.append(samples)
        all_targets.append(targets)
        
        if combined_agent_to_index is None:
            combined_agent_to_index = agent_to_index
    
    if not all_samples:
        raise RuntimeError("No valid run directories produced any samples. Please check your input data.")
    
    combined_samples = torch.cat(all_samples, dim=0)
    combined_targets = torch.cat(all_targets, dim=0)
    
    return combined_samples, combined_targets, combined_agent_to_index

def load_processed_data(base_dir, seq_length, num_random_samples_per_run, dataset_dir="dataset", device=torch.device("cpu")):
    samples_path = os.path.join(dataset_dir, "samples.pt")
    targets_path = os.path.join(dataset_dir, "targets.pt")
    mapping_path = os.path.join(dataset_dir, "agent_to_index.txt")
    
    if os.path.isfile(samples_path) and os.path.isfile(targets_path) and os.path.isfile(mapping_path):
        print("Loading preprocessed dataset...")
        samples = torch.load(samples_path)
        targets = torch.load(targets_path)
        samples = samples.to(device)
        targets = targets.to(device)
        agent_to_index = {}
        with open(mapping_path, 'r') as f:
            for line in f:
                agent, index = line.strip().split(': ')
                agent_to_index[int(agent)] = int(index)
        return samples, targets, agent_to_index
    else:
        print("Processed data not found. Building dataset from scratch...")
        samples, targets, agent_to_index = prepare_all_runs_dataset(base_dir, seq_length, num_random_samples_per_run)
        
        os.makedirs(dataset_dir, exist_ok=True)
        # Save on CPU for portability.
        torch.save(samples.cpu(), samples_path)
        torch.save(targets.cpu(), targets_path)
        with open(mapping_path, 'w') as f:
            for agent, index in agent_to_index.items():
                f.write(f"{agent}: {index}\n")
        print("Dataset processed and saved.")
        return samples.to(device), targets.to(device), agent_to_index

if __name__ == '__main__':
    base_dir = "/mnt/d/Research_Project_Current/Human_Reactive/simulation_result"
    seq_length = 20
    num_random_samples_per_run = 20
    device = torch.device("cpu")
    samples, targets, agent_to_index = load_processed_data(base_dir, seq_length, num_random_samples_per_run, device=device)
    print(f"Combined trajectory samples shape: {samples.shape}")
    print(f"Combined hyperparameter targets shape: {targets.shape}")
    print("Agent to index mapping:")
    for agent, idx in agent_to_index.items():
        print(f"Agent {agent} -> Index {idx}")
