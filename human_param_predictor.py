# human_param_predictor.py
import os
import numpy as np
import torch

from grid import getSequenceGridMask


class HumanParamPredictor:
    def __init__(
        self,
        model_dir: str,
        device: torch.device,
        checkpoint_6d: str = None,
        checkpoint_cont: str = None,
        checkpoint_cat: str = None,
        seq_length: int = 20,
        input_size: int = 2,
        rnn_size: int = 256,
        embedding_size: int = 128,
        neighborhood_size: float = 10.0,
        grid_size: int = 10,
        maxNumPeds: int = 20,
        gru: bool = False,
        use_predicted_group: bool = True,
        scene_dimensions=(10.0, 10.0),
        delta_min: float = 1e-3,
        ell_min: float = 1e-3,
        tau_min: float = 1e-3,
        sigma_min: float = 0.0,
        num_classes_legacy: int = 3,
    ):
        self.device = device
        self.seq_length = int(seq_length)
        self.neighborhood_size = float(neighborhood_size)
        self.grid_size = int(grid_size)
        self.maxNumPeds = int(maxNumPeds)
        self.rnn_size = int(rnn_size)
        self.use_predicted_group = bool(use_predicted_group)
        self.scene_dimensions = [float(scene_dimensions[0]), float(scene_dimensions[1])]

        self.delta_min = float(delta_min)
        self.ell_min = float(ell_min)
        self.tau_min = float(tau_min)
        self.sigma_min = float(sigma_min)

        self.mode = None
        self.num_group_classes = None

        if checkpoint_6d is not None:
            self.mode = "6d"
            ckpt_path = checkpoint_6d if os.path.isabs(checkpoint_6d) else os.path.join(model_dir, checkpoint_6d)

            from LSTM_model import SocialModel6D

            ckpt = torch.load(ckpt_path, map_location=device)
            if isinstance(ckpt, dict) and "num_group_classes" in ckpt:
                self.num_group_classes = int(ckpt["num_group_classes"])
            else:
                raise ValueError(
                    "6D checkpoint must be a dict containing 'num_group_classes'. "
                    "Use the 6D training script that saves this field."
                )

            self.model_6d = SocialModel6D(
                input_size=input_size,
                cont_dim=5,
                num_group_classes=self.num_group_classes,
                rnn_size=rnn_size,
                grid_size=grid_size,
                embedding_size=embedding_size,
                maxNumPeds=maxNumPeds,
                seq_length=seq_length,
                gru=gru,
                dropout=0.0,
                use_cuda=(device.type == "cuda"),
            ).to(device)

            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.model_6d.load_state_dict(state)
            self.model_6d.eval()
            self.model_cont = None
            self.model_cat = None

        else:
            self.mode = "legacy"

            if checkpoint_cont is None or checkpoint_cat is None:
                raise ValueError("Legacy mode requires checkpoint_cont and checkpoint_cat.")

            cont_path = checkpoint_cont if os.path.isabs(checkpoint_cont) else os.path.join(model_dir, checkpoint_cont)
            cat_path = checkpoint_cat if os.path.isabs(checkpoint_cat) else os.path.join(model_dir, checkpoint_cat)

            from LSTM_model import SocialModelContinuous, SocialModelCategorical

            self.num_group_classes = int(num_classes_legacy)

            self.model_cont = SocialModelContinuous(
                input_size=input_size,
                output_size=10 - 1,
                rnn_size=rnn_size,
                grid_size=grid_size,
                embedding_size=embedding_size,
                maxNumPeds=maxNumPeds,
                seq_length=seq_length,
                gru=gru,
                dropout=0.0,
                use_cuda=(device.type == "cuda"),
            ).to(device)

            self.model_cat = SocialModelCategorical(
                input_size=input_size,
                rnn_size=rnn_size,
                grid_size=grid_size,
                embedding_size=embedding_size,
                maxNumPeds=maxNumPeds,
                seq_length=seq_length,
                num_classes=self.num_group_classes,
                gru=gru,
                dropout=0.0,
                use_cuda=(device.type == "cuda"),
            ).to(device)

            cont_ckpt = torch.load(cont_path, map_location=device)
            cat_ckpt = torch.load(cat_path, map_location=device)
            self.model_cont.load_state_dict(cont_ckpt)
            self.model_cat.load_state_dict(cat_ckpt)
            self.model_cont.eval()
            self.model_cat.eval()
            self.model_6d = None

    def _extract_seq_from_env(self, env) -> np.ndarray:
        seq = np.zeros((self.seq_length, self.maxNumPeds, 2), dtype=np.float32)

        n_use = min(env.num_humans, self.maxNumPeds)
        if env.num_humans > self.maxNumPeds:
            print(
                f"[HumanParamPredictor] Warning: env.num_humans={env.num_humans} > "
                f"maxNumPeds={self.maxNumPeds}. Cropping to {n_use}."
            )

        for pid in range(n_use):
            traj_list = list(env.trajectory[pid])

            if len(traj_list) == 0:
                x, y = env.sim.getAgentPosition(pid)
                pos = np.repeat(np.array([[x, y]], dtype=np.float32), repeats=self.seq_length, axis=0)
                seq[:, pid, :] = pos
                continue

            pos = np.array([(t[2], t[3]) for t in traj_list], dtype=np.float32)

            if pos.shape[0] >= self.seq_length:
                pos = pos[-self.seq_length:]
            else:
                pad = np.repeat(pos[0:1], repeats=(self.seq_length - pos.shape[0]), axis=0)
                pos = np.concatenate([pad, pos], axis=0)

            seq[:, pid, :] = pos

        return seq

    def _build_social_inputs(self):
        PedsList = [list(range(self.maxNumPeds)) for _ in range(self.seq_length)]
        lookup = {j: j for j in range(self.maxNumPeds)}
        attention_weights = np.ones((self.seq_length, self.maxNumPeds), dtype=np.float32)
        return PedsList, lookup, attention_weights

    def _clip_delta(self, x: float) -> float:
        return float(x) if float(x) >= self.delta_min else float(self.delta_min)

    def _clip_ell(self, x: float) -> float:
        return float(x) if float(x) >= self.ell_min else float(self.ell_min)

    def _clip_tau(self, x: float) -> float:
        return float(x) if float(x) >= self.tau_min else float(self.tau_min)

    def _clip_sigma(self, x: float) -> float:
        x = float(x)
        return x if x >= self.sigma_min else float(self.sigma_min)

    def _clip_nonneg(self, x: float) -> float:
        x = float(x)
        return x if x >= 0.0 else 0.0

    @torch.no_grad()
    def predict_params_from_env(self, env) -> dict:
        seq_np = self._extract_seq_from_env(env)

        grid_list = getSequenceGridMask(
            seq_np,
            self.scene_dimensions,
            self.neighborhood_size,
            self.grid_size,
            using_cuda=(self.device.type == "cuda"),
            is_occupancy=False,
        )

        traj_tensor = torch.from_numpy(seq_np).to(self.device)
        PedsList, lookup, attention_weights = self._build_social_inputs()

        n_use = min(env.num_humans, self.maxNumPeds)

        if self.mode == "6d":
            h = torch.zeros(self.maxNumPeds, self.rnn_size, device=self.device)
            c = torch.zeros(self.maxNumPeds, self.rnn_size, device=self.device)

            pred_cont_seq, pred_group_seq, _, _ = self.model_6d(
                traj_tensor, grid_list, h, c, PedsList, lookup, attention_weights
            )
            pred_cont = pred_cont_seq[-1]               # [maxNumPeds, 5]
            pred_group_logits = pred_group_seq[-1]      # [maxNumPeds, C]
            pred_group = torch.argmax(pred_group_logits, dim=1)  # [maxNumPeds]

            pred_cont_np = pred_cont[:n_use].detach().cpu().numpy()
            pred_group_np = pred_group[:n_use].detach().cpu().numpy()

            predicted_params = {}
            for pid in range(n_use):
                v = pred_cont_np[pid]
                g_class = int(pred_group_np[pid])

                if self.use_predicted_group:
                    g_val = None if g_class <= 0 else g_class
                else:
                    g_val = None

                delta = self._clip_delta(v[0])
                ell = self._clip_ell(v[1])
                tau = self._clip_tau(v[2])
                rho = self._clip_nonneg(v[3])
                sigma = self._clip_sigma(v[4])

                predicted_params[pid] = {
                    # paper keys
                    "delta": delta,
                    "ell": ell,
                    "tau": tau,
                    "rho": rho,
                    "sigma": sigma,
                    "g": g_val,

                    # minimal legacy aliases to avoid KeyError in older code
                    "comfort_distance": delta,
                    "preferred_lateral_passing_distance": ell,
                    "reaction_time": tau,
                    "aggressiveness": rho,
                    "decision_uncertainty": sigma,
                    "group": g_val,
                }

            return predicted_params

        # legacy mode: produce paper keys by mapping from your existing 10D predictions
        h_cont = torch.zeros(self.maxNumPeds, self.rnn_size, device=self.device)
        c_cont = torch.zeros(self.maxNumPeds, self.rnn_size, device=self.device)
        h_cat = torch.zeros(self.maxNumPeds, self.rnn_size, device=self.device)
        c_cat = torch.zeros(self.maxNumPeds, self.rnn_size, device=self.device)

        out_cont, _, _ = self.model_cont(
            traj_tensor, grid_list, h_cont, c_cont, PedsList, lookup, attention_weights
        )
        out_cat, _, _ = self.model_cat(
            traj_tensor, grid_list, h_cat, c_cat, PedsList, lookup, attention_weights
        )

        pred_cont = out_cont[-1]                         # [maxNumPeds, 9]
        pred_cat_logits = out_cat[-1]                    # [maxNumPeds, C]
        pred_cat = torch.argmax(pred_cat_logits, dim=1)  # [maxNumPeds]

        # reconstruct the old 10D for mapping only
        pred_full = torch.cat(
            (pred_cont[:, :4], pred_cat.unsqueeze(1).float(), pred_cont[:, 4:]),
            dim=1
        )

        pred_np = pred_full[:n_use].detach().cpu().numpy()

        predicted_params = {}
        for pid in range(n_use):
            v = pred_np[pid]
            g_class = int(v[4])
            if self.use_predicted_group:
                g_val = None if g_class <= 0 else g_class
            else:
                g_val = None

            # Map old 10D into paper 6D (matches how the 6D trainer derived labels)
            delta = self._clip_delta(v[0])     # comfort_distance
            tau = self._clip_tau(v[1])         # reaction_time
            ell = self._clip_ell(v[6])         # preferred_lateral_passing_distance
            rho = self._clip_nonneg(v[5])      # risk_tolerance 
            sigma = self._clip_sigma(v[9])     # decision_uncertainty

            predicted_params[pid] = {
                "delta": delta,
                "ell": ell,
                "tau": tau,
                "rho": rho,
                "sigma": sigma,
                "g": g_val,

                "comfort_distance": self._clip_nonneg(v[0]),
                "reaction_time": self._clip_tau(v[1]),
                "aggressiveness": self._clip_nonneg(v[2]),
                "time_urgency": self._clip_nonneg(v[3]),
                "group": g_val,
                "risk_tolerance": self._clip_nonneg(v[5]),
                "preferred_lateral_passing_distance": self._clip_nonneg(v[6]),
                "attentiveness": self._clip_nonneg(v[7]),
                "preferred_moving_speed": self._clip_nonneg(v[8]),
                "decision_uncertainty": self._clip_nonneg(v[9]),
            }

        return predicted_params
