import os
import json
import torch
import matplotlib.pyplot as plt

from trajectron.model.model_registrar import ModelRegistrar
from pathlib import Path
from typing import Dict, Optional
from trajectron.model.trajectron import Trajectron
from trajdata import UnifiedDataset, AgentType, AgentBatch

from queue import Queue

class Traj_Prediction:
    def __init__(self, model_dir: str, device: str = 'cuda'):
        self.model_dir = model_dir
        self.device = device
        self.trajectron, self.hyperparams = self.load_model(model_dir, device)

    def load_model(self, model_dir: str, device: str, epoch: int = 10, custom_hyperparams: Optional[Dict] = None):
        while epoch > 0:
            save_path = Path(model_dir) / f'model_registrar-{epoch}.pt'
            if save_path.is_file():
                break
            epoch -= 1

        model_registrar = ModelRegistrar(model_dir, device)
        with open(os.path.join(model_dir, 'config.json'), 'r') as config_json:
            hyperparams = json.load(config_json)

        if custom_hyperparams is not None:
            hyperparams.update(custom_hyperparams)

        trajectron = Trajectron(model_registrar, hyperparams, None, device)
        trajectron.set_environment()
        trajectron.set_annealing_params()

        checkpoint = torch.load(save_path, map_location=device)
        trajectron.load_state_dict(checkpoint["model_state_dict"], strict=False)

        return trajectron, hyperparams

    def predict_from_agent_batch(self, agent_batch: AgentBatch, prediction_horizon: int = 5):
        agent_batch.agent_hist_len = agent_batch.agent_hist_len.cpu().to(torch.int64)  
        agent_batch.neigh_hist_len = agent_batch.neigh_hist_len.cpu().to(torch.int64) 
        if agent_batch.robot_fut_len is not None:
            agent_batch.robot_fut_len = agent_batch.robot_fut_len.cpu().to(torch.int64)  

        with torch.no_grad():
            pred_dists, _ = self.trajectron.predict(agent_batch,
                                                    z_mode=False,
                                                    gmm_mode=False,
                                                    full_dist=True,
                                                    output_dists=True,
                                                    prediction_horizon=prediction_horizon)

        # print("Prediction distributions (pred_dists):", pred_dists)
        # print("Keys in pred_dists:", pred_dists.keys())

        return pred_dists



