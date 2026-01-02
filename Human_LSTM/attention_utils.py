import torch
import numpy as np


def compute_attention_weights(traj_pad: torch.Tensor,
                              mask: torch.Tensor,
                              scale: float = 0.5) -> np.ndarray:

    seq_len, M, _ = traj_pad.shape
    device = traj_pad.device

    INF = 1e5
    d_min = torch.full((seq_len, M), INF, device=device)

    for t in range(seq_len):
        valid = mask[t]                    
        if valid.sum() <= 1:
            continue                        
        pos   = traj_pad[t, valid]           
        dist  = torch.cdist(pos, pos, p=2)  
        dist.fill_diagonal_(INF)             
        closest = dist.min(dim=1).values     
        d_min[t, valid] = closest

    w = torch.exp(-(d_min / scale).clamp(min=0))
    w[~mask] = 0.0
    return w.cpu().numpy()
