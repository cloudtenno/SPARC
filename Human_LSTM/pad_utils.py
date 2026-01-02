import torch

def pad_agents(traj, max_agents):
    seq_len, n_i, _ = traj.size()
    padded_traj = torch.zeros(seq_len, max_agents, 2,
                              dtype=traj.dtype, device=traj.device)
    mask = torch.zeros(seq_len, max_agents,
                       dtype=torch.bool, device=traj.device)

    padded_traj[:, :n_i, :] = traj
    mask[:, :n_i] = True
    return padded_traj, mask


def pad_targets(target, max_agents, out_dim):
    n_i = target.size(0)
    padded_tgt = torch.zeros(max_agents, out_dim,
                             dtype=target.dtype, device=target.device)
    padded_tgt[:n_i, :] = target
    return padded_tgt
