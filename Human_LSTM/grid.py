import numpy as np
import torch

def getGridMask(frame, dimensions, neighborhood_size, grid_size, is_occupancy=False):
    num_agents = frame.shape[0]
    if is_occupancy:
        grid_mask = np.zeros((num_agents, grid_size**2))
    else:
        grid_mask = np.zeros((num_agents, num_agents, grid_size**2))
    
    half_neigh = neighborhood_size / 2.0

    for i in range(num_agents):
        x_i, y_i = frame[i, 0], frame[i, 1]
        x_min = x_i - half_neigh
        x_max = x_i + half_neigh
        y_min = y_i - half_neigh
        y_max = y_i + half_neigh

        for j in range(num_agents):
            if i == j:
                continue
            x_j, y_j = frame[j, 0], frame[j, 1]
            if x_j < x_min or x_j > x_max or y_j < y_min or y_j > y_max:
                continue

            rel_x = (x_j - x_min) / neighborhood_size
            rel_y = (y_j - y_min) / neighborhood_size

            cell_x = int(np.floor(rel_x * grid_size))
            cell_y = int(np.floor(rel_y * grid_size))
            cell_x = min(max(cell_x, 0), grid_size - 1)
            cell_y = min(max(cell_y, 0), grid_size - 1)
            cell_index = cell_x + cell_y * grid_size

            if is_occupancy:
                grid_mask[i, cell_index] = 1
            else:
                grid_mask[i, j, cell_index] = 1
    return grid_mask

def getSequenceGridMask(sequence, dimensions, neighborhood_size, grid_size, using_cuda, is_occupancy=False):
    seq_length = sequence.shape[0]
    grid_masks = []
    for i in range(seq_length):
        frame = sequence[i] 
        mask = getGridMask(frame, dimensions, neighborhood_size, grid_size, is_occupancy)
        mask_tensor = torch.tensor(mask, dtype=torch.float)
        if using_cuda:
            mask_tensor = mask_tensor.cuda()
        grid_masks.append(mask_tensor)
    return grid_masks
