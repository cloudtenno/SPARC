# ---------------------- LSTM_Model_eval.py (DROP-IN) ----------------------
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import argparse

from grid import getSequenceGridMask
from LSTM_model import SocialModel6D
from data_processing import load_processed_data
from pad_utils import pad_agents, pad_targets
from attention_utils import compute_attention_weights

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

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--base_dir", type=str,
                        default="/mnt/d/Research_Project_Current/Human_Reactive/dataset")
    parser.add_argument("--num_random_samples_per_run", type=int, default=100)
    parser.add_argument("--seq_length", type=int, default=20)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--input_size", type=int, default=2)
    parser.add_argument("--cont_dim", type=int, default=5)

    parser.add_argument("--rnn_size", type=int, default=256)
    parser.add_argument("--embedding_size", type=int, default=128)
    parser.add_argument("--neighborhood_size", type=float, default=10.0)
    parser.add_argument("--grid_size", type=int, default=10)
    parser.add_argument("--maxNumPeds", type=int, default=20)
    parser.add_argument("--gru", action="store_false")
    parser.add_argument("--use_cuda", action="store_true")

    parser.add_argument("--checkpoint", type=str, default="best_model_6d.pth")

    args = parser.parse_args()
    device = torch.device("cuda" if args.use_cuda and torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading dataset ...")
    samples, targets_10d, _ = load_processed_data(
        args.base_dir, args.seq_length, args.num_random_samples_per_run
    )
    samples, targets_10d = samples.to(device), targets_10d.to(device)

    group_labels = targets_10d[..., 4].long()
    num_group_classes = int(group_labels.max().item()) + 1
    print("Inferred num_group_classes:", num_group_classes)

    full_dataset = TensorDataset(samples, targets_10d)
    total_samples = len(full_dataset)
    train_size = int(args.train_ratio * total_samples)
    test_size = total_samples - train_size
    _, test_dataset = random_split(full_dataset, [train_size, test_size])
    print(f"Total samples: {total_samples}, Test samples: {test_size}")

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = SocialModel6D(
        input_size=args.input_size,
        cont_dim=args.cont_dim,
        num_group_classes=num_group_classes,
        rnn_size=args.rnn_size,
        grid_size=args.grid_size,
        embedding_size=args.embedding_size,
        maxNumPeds=args.maxNumPeds,
        seq_length=args.seq_length,
        gru=args.gru,
        dropout=0.5,
        use_cuda=args.use_cuda,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        if "num_group_classes" in ckpt:
            print("Checkpoint num_group_classes:", ckpt["num_group_classes"])
    else:
        model.load_state_dict(ckpt)

    model.eval()

    mse_loss = nn.MSELoss(reduction="none")
    ce_loss = nn.CrossEntropyLoss(reduction="none")

    scene_dimensions = [10.0, 10.0]

    total_loss = 0.0
    total_loss_cont = 0.0
    total_loss_group = 0.0
    total_cat_correct = 0
    total_cat_count = 0

    with torch.no_grad():
        for batch_idx, (traj_batch, hp10_batch) in enumerate(test_loader, start=1):
            B = traj_batch.size(0)
            batch_l = 0.0
            batch_l_cont = 0.0
            batch_l_group = 0.0

            for i in range(B):
                traj_i = traj_batch[i]
                hp10_i = hp10_batch[i]

                traj_pad, mask = pad_agents(traj_i, args.maxNumPeds)
                cont_i, group_i = build_paper_targets_from_10d(hp10_i)

                cont_pad = pad_targets(cont_i, args.maxNumPeds, args.cont_dim)

                group_pad = torch.zeros(args.maxNumPeds, dtype=torch.long, device=device)
                n_agents_i = min(group_i.size(0), args.maxNumPeds)
                group_pad[:n_agents_i] = group_i[:n_agents_i]

                grid_list = getSequenceGridMask(
                    traj_pad.cpu().numpy(),
                    scene_dimensions,
                    args.neighborhood_size,
                    args.grid_size,
                    using_cuda=args.use_cuda,
                    is_occupancy=False,
                )
                PedsList = [list(range(args.maxNumPeds)) for _ in range(args.seq_length)]
                lookup = {j: j for j in range(args.maxNumPeds)}
                attn_w = compute_attention_weights(traj_pad, mask, scale=0.5)

                h0 = torch.zeros(args.maxNumPeds, args.rnn_size, device=device)
                c0 = torch.zeros_like(h0)

                pred_cont_seq, pred_group_seq, _, _ = model(
                    traj_pad, grid_list, h0, c0, PedsList, lookup, attn_w
                )
                pred_cont = pred_cont_seq[-1]
                pred_group = pred_group_seq[-1]
                mask_last = mask[-1]

                l_cont = mse_loss(pred_cont, cont_pad).mean(-1)
                l_cont = l_cont[mask_last].mean()

                l_group = ce_loss(pred_group, group_pad)
                l_group = l_group[mask_last].mean()

                l = l_cont + l_group
                batch_l += l
                batch_l_cont += l_cont
                batch_l_group += l_group

                pred_class = torch.argmax(pred_group, dim=1)
                total_cat_correct += (pred_class[mask_last] == group_pad[mask_last]).sum().item()
                total_cat_count += int(mask_last.sum().item())

            batch_l = batch_l / B
            batch_l_cont = batch_l_cont / B
            batch_l_group = batch_l_group / B

            total_loss += batch_l.item()
            total_loss_cont += batch_l_cont.item()
            total_loss_group += batch_l_group.item()

            print(
                f"Batch [{batch_idx}/{len(test_loader)}] "
                f"Loss {batch_l.item():.4f}  "
                f"Cont {batch_l_cont.item():.4f}  "
                f"Group {batch_l_group.item():.4f}"
            )

    avg_loss = total_loss / len(test_loader)
    avg_loss_cont = total_loss_cont / len(test_loader)
    avg_loss_group = total_loss_group / len(test_loader)
    acc = (total_cat_correct / max(1, total_cat_count)) * 100.0

    print(f"Test Loss: {avg_loss:.4f}")
    print(f"  Continuous (5D) MSE part: {avg_loss_cont:.4f}")
    print(f"  Group CE part: {avg_loss_group:.4f}")
    print(f"Group Accuracy (masked): {acc:.2f}%")

    # Random sample inspection
    random_index = np.random.randint(0, len(test_dataset))
    sample_traj, sample_hp10 = test_dataset[random_index]
    sample_traj = sample_traj.to(device)
    sample_hp10 = sample_hp10.to(device)

    traj_pad, mask = pad_agents(sample_traj, args.maxNumPeds)
    cont_tgt, group_tgt = build_paper_targets_from_10d(sample_hp10)

    grid_list = getSequenceGridMask(
        traj_pad.cpu().numpy(),
        scene_dimensions,
        args.neighborhood_size,
        args.grid_size,
        using_cuda=args.use_cuda,
        is_occupancy=False,
    )
    PedsList = [list(range(args.maxNumPeds)) for _ in range(args.seq_length)]
    lookup = {j: j for j in range(args.maxNumPeds)}
    attn_w = compute_attention_weights(traj_pad, mask, scale=0.5)

    h0 = torch.zeros(args.maxNumPeds, args.rnn_size, device=device)
    c0 = torch.zeros_like(h0)

    with torch.no_grad():
        pred_cont_seq, pred_group_seq, _, _ = model(
            traj_pad, grid_list, h0, c0, PedsList, lookup, attn_w
        )
        pred_cont = pred_cont_seq[-1]
        pred_group = pred_group_seq[-1]
        pred_group_id = torch.argmax(pred_group, dim=1)

    n_agents = min(cont_tgt.size(0), args.maxNumPeds)
    print("Random test sample index:", random_index)
    print("Predicted (delta, ell, tau, rho, sigma, group) for first n agents:")
    pred_6d = torch.cat([pred_cont[:n_agents], pred_group_id[:n_agents].unsqueeze(1).float()], dim=1)
    tgt_6d = torch.cat([cont_tgt[:n_agents], group_tgt[:n_agents].unsqueeze(1).float()], dim=1)
    print(pred_6d.detach().cpu().numpy())
    print("Target:")
    print(tgt_6d.detach().cpu().numpy())

if __name__ == "__main__":
    main()
