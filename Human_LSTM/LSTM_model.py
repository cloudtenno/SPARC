# ------------------------- LSTM_model.py (DROP-IN) -------------------------
import torch
import torch.nn as nn

############################################
# Shared Backbone (same I/O contract)
############################################
class SharedBackbone(nn.Module):
    def __init__(self, input_size, rnn_size, grid_size, embedding_size,
                 maxNumPeds, seq_length, gru=False, dropout=0.5,
                 use_cuda=False):
        super().__init__()
        self.input_size = input_size
        self.rnn_size = rnn_size
        self.grid_size = grid_size
        self.embedding_size = embedding_size
        self.maxNumPeds = maxNumPeds
        self.seq_length = seq_length
        self.gru = gru
        self.use_cuda = use_cuda

        self.cell = nn.LSTMCell(3 * embedding_size, rnn_size)
        if gru:
            self.cell = nn.GRUCell(3 * embedding_size, rnn_size)

        self.input_embedding_layer = nn.Linear(input_size, embedding_size)
        self.tensor_embedding_layer = nn.Linear(grid_size * grid_size * rnn_size, embedding_size)

        # attention_weights is a scalar per-agent per-timestep, embedded to embedding_size
        self.attention_weights_layer = nn.Linear(1, embedding_size)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def getSocialTensor(self, grid, hidden_states):
        num_nodes = grid.size(0)
        social = torch.zeros(
            num_nodes,
            self.grid_size * self.grid_size,
            self.rnn_size,
            device=hidden_states.device
        )
        for node in range(num_nodes):
            # grid[node]: [num_nodes, grid^2]
            # grid[node].t(): [grid^2, num_nodes]
            social[node] = torch.mm(grid[node].t(), hidden_states)
        return social.view(num_nodes, -1)

    def forward(self, input_data, grids,
                hidden_states, cell_states, PedsList,
                look_up, attention_weights):
       
        num_nodes = len(look_up)
        outputs = torch.zeros(
            self.seq_length * num_nodes,
            self.rnn_size,
            device=input_data.device
        )

        for t, frame in enumerate(input_data):
            nodeIDs = [int(n) for n in PedsList[t]]
            if not nodeIDs:
                continue

            idxs = torch.tensor(
                [look_up[x] for x in nodeIDs],
                device=hidden_states.device,
                dtype=torch.long
            )

            nodes_current = frame[idxs, :] 
            grid_current = grids[t]     

            # attention_weights[t] might be torch or numpy; normalize to torch on device
            if torch.is_tensor(attention_weights):
                w_t = attention_weights[t]
                weights_current = w_t[idxs].reshape(-1, 1).float().to(hidden_states.device)
            else:
                w_t = attention_weights[t]
                weights_current = torch.tensor(
                    w_t[idxs.cpu().numpy()].reshape(-1, 1),
                    dtype=torch.float,
                    device=hidden_states.device
                )

            h_cur = hidden_states.index_select(0, idxs)
            if self.gru:
                c_cur = None
            else:
                c_cur = cell_states.index_select(0, idxs)

            social = self.getSocialTensor(grid_current, h_cur)

            inp = self.dropout(self.relu(self.input_embedding_layer(nodes_current)))
            soc = self.dropout(self.relu(self.tensor_embedding_layer(social)))
            attn = self.dropout(self.relu(self.attention_weights_layer(weights_current)))

            concat = torch.cat((inp, soc, attn), 1)

            if self.gru:
                h_new = self.cell(concat, h_cur)
            else:
                h_new, c_new = self.cell(concat, (h_cur, c_cur))

            out_idx = t * num_nodes + idxs
            outputs[out_idx] = h_new

            hidden_states = hidden_states.index_copy(0, idxs, h_new)
            if not self.gru:
                cell_states = cell_states.index_copy(0, idxs, c_new)

        return outputs.view(self.seq_length, num_nodes, self.rnn_size), hidden_states, cell_states


class SocialModel(nn.Module):
    def __init__(self, input_size, output_size, rnn_size, grid_size,
                 embedding_size, maxNumPeds, seq_length,
                 gru=False, dropout=0.5, use_cuda=False):
        super().__init__()
        self.backbone = SharedBackbone(
            input_size, rnn_size, grid_size, embedding_size,
            maxNumPeds, seq_length, gru, dropout, use_cuda
        )
        self.fc = nn.Linear(rnn_size, output_size)

    def forward(self, *args, **kwargs):
        backbone_out, h, c = self.backbone(*args, **kwargs)
        return self.fc(backbone_out), h, c

class SocialModel6D(nn.Module):
    def __init__(self, input_size, cont_dim, num_group_classes, rnn_size, grid_size,
                 embedding_size, maxNumPeds, seq_length,
                 gru=False, dropout=0.5, use_cuda=False):
        super().__init__()
        self.backbone = SharedBackbone(
            input_size, rnn_size, grid_size, embedding_size,
            maxNumPeds, seq_length, gru, dropout, use_cuda
        )
        self.head_cont = nn.Linear(rnn_size, cont_dim)
        self.head_group = nn.Linear(rnn_size, num_group_classes)

    def forward(self, *args, **kwargs):
        backbone_out, h, c = self.backbone(*args, **kwargs)
        cont = self.head_cont(backbone_out)
        group_logits = self.head_group(backbone_out) 
        return cont, group_logits, h, c
