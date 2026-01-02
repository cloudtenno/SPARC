import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split

from LSTM_model import SocialModel6D
from grid import getSequenceGridMask
from data_processing import load_processed_data
from pad_utils import pad_agents, pad_targets
from attention_utils import compute_attention_weights

cfg = {
    "base_dir": "/mnt/d/Research_Project_Current/Human_Reactive/dataset",
    "num_random_samples_per_run": 100,
    "seq_length": 20,
    "train_ratio": 0.80,

    "input_size": 2,

    "cont_dim": 5,
    
    "rnn_size": 256,
    "embedding_size": 128,
    "neighborhood_size": 10.0,
    "grid_size": 10,
    "maxNumPeds": 20,
    "gru": False,

    "batch_size": 256,
    "num_epochs": 30,
    "learning_rate": 1e-3,
    "use_cuda": True,
    "patience": 5,

    "lambda_group_ce": 1.0,
}

device = torch.device("cuda" if cfg["use_cuda"] and torch.cuda.is_available() else "cpu")
print("Using device:", device)

print("Loading dataset ...")
samples, targets_10d, agent_to_idx = load_processed_data(
    cfg["base_dir"],
    cfg["seq_length"],
    cfg["num_random_samples_per_run"],
)
samples, targets_10d = samples.to(device), targets_10d.to(device)

group_labels = targets_10d[..., 4].long()
num_group_classes = int(group_labels.max().item()) + 1
print("Inferred num_group_classes:", num_group_classes)

dataset = TensorDataset(samples, targets_10d)
train_size = int(cfg["train_ratio"] * len(dataset))
test_size = len(dataset) - train_size
train_set, test_set = random_split(dataset, [train_size, test_size])
print(f"Total {len(dataset)}   train {train_size}   test {test_size}")

train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True)
test_loader = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False)

model = SocialModel6D(
    input_size=cfg["input_size"],
    cont_dim=cfg["cont_dim"],
    num_group_classes=num_group_classes,
    rnn_size=cfg["rnn_size"],
    grid_size=cfg["grid_size"],
    embedding_size=cfg["embedding_size"],
    maxNumPeds=cfg["maxNumPeds"],
    seq_length=cfg["seq_length"],
    gru=cfg["gru"],
    dropout=0.5,
    use_cuda=cfg["use_cuda"],
).to(device)

optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])

mse_loss = nn.MSELoss(reduction="none")           
ce_loss = nn.CrossEntropyLoss(reduction="none") 

scene_dims = [10.0, 10.0]

best_val_loss = float("inf")
patience_ctr = 0
patience = cfg["patience"]

def build_paper_targets_from_10d(hp_10d: torch.Tensor):
    delta = hp_10d[:, 0]
    tau = hp_10d[:, 1]
    aggressiveness = hp_10d[:, 2]
    group = hp_10d[:, 4].long()
    risk_tolerance = hp_10d[:, 5]
    ell = hp_10d[:, 6]
    attentiveness = hp_10d[:, 7]
    sigma = hp_10d[:, 9]

    rho = aggressiveness * risk_tolerance * attentiveness
    cont = torch.stack([delta, ell, tau, rho, sigma], dim=1)
    return cont, group

try:
    for epoch in range(1, cfg["num_epochs"] + 1):
        model.train()
        running_loss = 0.0
        num_batches = len(train_loader)

        for batch_idx, (traj_batch, hp10_batch) in enumerate(train_loader, start=1):
            tic = time.time()
            B = traj_batch.size(0)

            batch_loss = 0.0

            for i in range(B):
                traj_i = traj_batch[i]    
                hp10_i = hp10_batch[i]

                traj_pad, mask = pad_agents(traj_i, cfg["maxNumPeds"])

                cont_i, group_i = build_paper_targets_from_10d(hp10_i)

                cont_pad = pad_targets(cont_i, cfg["maxNumPeds"], cfg["cont_dim"])

                group_pad = torch.zeros(cfg["maxNumPeds"], dtype=torch.long, device=device)
                n_agents_i = min(group_i.size(0), cfg["maxNumPeds"])
                group_pad[:n_agents_i] = group_i[:n_agents_i]

                grid_list = getSequenceGridMask(
                    traj_pad.cpu().numpy(),
                    scene_dims,
                    cfg["neighborhood_size"],
                    cfg["grid_size"],
                    using_cuda=cfg["use_cuda"],
                    is_occupancy=False,
                )

                PedsList = [list(range(cfg["maxNumPeds"]))] * cfg["seq_length"]
                lookup = {j: j for j in range(cfg["maxNumPeds"])}

                attn_w = compute_attention_weights(traj_pad, mask, scale=0.5)

                h0 = torch.zeros(cfg["maxNumPeds"], cfg["rnn_size"], device=device)
                c0 = torch.zeros_like(h0)

                pred_cont_seq, pred_group_seq, _, _ = model(
                    traj_pad, grid_list, h0, c0, PedsList, lookup, attn_w
                )

                pred_cont_last = pred_cont_seq[-1]      
                pred_group_last = pred_group_seq[-1]    
                mask_last = mask[-1]                   

                loss_cont = mse_loss(pred_cont_last, cont_pad).mean(-1)
                loss_cont = loss_cont[mask_last].mean()

                loss_group = ce_loss(pred_group_last, group_pad)   
                loss_group = loss_group[mask_last].mean()

                loss = loss_cont + cfg["lambda_group_ce"] * loss_group
                batch_loss += loss

            batch_loss = batch_loss / B

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            running_loss += batch_loss.item()

            pct = 100.0 * batch_idx / num_batches
            toc = (time.time() - tic) * 1000.0
            print(
                f"[Epoch {epoch:02d}/{cfg['num_epochs']}] "
                f"Batch {batch_idx:04d}/{num_batches} ({pct:6.2f}%) "
                f"Loss {batch_loss:.4f}  {toc:.0f} ms"
            )

        avg_train_loss = running_loss / num_batches
        print(f">> Epoch {epoch} mean train loss: {avg_train_loss:.4f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for traj_batch, hp10_batch in test_loader:
                B = traj_batch.size(0)
                batch_l = 0.0

                for i in range(B):
                    traj_i = traj_batch[i]
                    hp10_i = hp10_batch[i]

                    traj_pad, mask = pad_agents(traj_i, cfg["maxNumPeds"])
                    cont_i, group_i = build_paper_targets_from_10d(hp10_i)

                    cont_pad = pad_targets(cont_i, cfg["maxNumPeds"], cfg["cont_dim"])

                    group_pad = torch.zeros(cfg["maxNumPeds"], dtype=torch.long, device=device)
                    n_agents_i = min(group_i.size(0), cfg["maxNumPeds"])
                    group_pad[:n_agents_i] = group_i[:n_agents_i]

                    grid_list = getSequenceGridMask(
                        traj_pad.cpu().numpy(),
                        scene_dims,
                        cfg["neighborhood_size"],
                        cfg["grid_size"],
                        using_cuda=cfg["use_cuda"],
                        is_occupancy=False,
                    )

                    PedsList = [list(range(cfg["maxNumPeds"]))] * cfg["seq_length"]
                    lookup = {j: j for j in range(cfg["maxNumPeds"])}
                    attn_w = compute_attention_weights(traj_pad, mask, scale=0.5)

                    h0 = torch.zeros(cfg["maxNumPeds"], cfg["rnn_size"], device=device)
                    c0 = torch.zeros_like(h0)

                    pred_cont_seq, pred_group_seq, _, _ = model(
                        traj_pad, grid_list, h0, c0, PedsList, lookup, attn_w
                    )

                    pred_cont_last = pred_cont_seq[-1]
                    pred_group_last = pred_group_seq[-1]
                    mask_last = mask[-1]

                    l_cont = mse_loss(pred_cont_last, cont_pad).mean(-1)
                    l_cont = l_cont[mask_last].mean()

                    l_group = ce_loss(pred_group_last, group_pad)
                    l_group = l_group[mask_last].mean()

                    l = l_cont + cfg["lambda_group_ce"] * l_group
                    batch_l += l

                val_loss += (batch_l / B).item()

        avg_val_loss = val_loss / len(test_loader)
        print(f">> Epoch {epoch} validation loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_ctr = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_group_classes": num_group_classes,
                    "cfg": cfg,
                },
                "best_model_6d.pth",
            )
            print("Saved best_model_6d.pth")
        else:
            patience_ctr += 1
            print(f"No improvement for {patience_ctr}/{patience} epochs")
            if patience_ctr >= patience:
                print(f"Early stopping: no improvement in validation loss for {patience} epochs.")
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "num_group_classes": num_group_classes,
                        "cfg": cfg,
                    },
                    "early_stopping_6d.pth",
                )
                print("Saved early_stopping_6d.pth")
                break

        ckpt_name = f"checkpoint_6d_epoch_{epoch}.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "num_group_classes": num_group_classes,
                "cfg": cfg,
            },
            ckpt_name,
        )
        print("Saved checkpoint for epoch", epoch)

except KeyboardInterrupt:
    print("\nKeyboardInterrupt detected. Saving keyboard_interrupt_6d.pth ...")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_group_classes": num_group_classes,
            "cfg": cfg,
        },
        "keyboard_interrupt_6d.pth",
    )
    print("Saved keyboard_interrupt_6d.pth. Exiting now.")
