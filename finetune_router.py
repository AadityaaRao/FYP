"""
Quick fine-tune of ONLY the Task Planner routing head.
Takes ~2 minutes on GPU.  No Phi-2, no CLIP, no videos needed.

Usage:
    python finetune_router.py \
        --csv_path "/home/nmit/Desktop/Abhijith FYP/train.csv" \
        --checkpoint "./models/vqa_model_generative.pt"
"""

import argparse, os, torch, pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# ── Question type → task label ──
TASK_TYPE_MAP = {
    "CW": 0, "CH": 0,          # Causal → Action
    "TN": 1, "TP": 1, "TC": 1, # Temporal → Tracking
    "DC": 2, "DL": 2, "DO": 2, # Descriptive → Scene
}

class QuestionTypeDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.questions = df["question"].astype(str).tolist()
        self.labels = [TASK_TYPE_MAP.get(str(t), 2) for t in df["type"]]
        print(f"Loaded {len(self.questions)} questions")
        # Print distribution
        from collections import Counter
        dist = Counter(self.labels)
        print(f"  Action: {dist[0]}, Tracking: {dist[1]}, Scene: {dist[2]}")

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        return self.questions[idx], self.labels[idx]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--checkpoint", default="./models/vqa_model_generative.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── 1. Load DistilBERT (frozen — just for encoding questions) ──
    print("Loading DistilBERT...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    bert = AutoModel.from_pretrained("distilbert-base-uncased").to(device).eval()
    for p in bert.parameters():
        p.requires_grad = False

    # ── 2. Load the existing checkpoint ──
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # ── 3. Rebuild ONLY the task_planner head ──
    task_planner = nn.Sequential(
        nn.Linear(768, 512), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(512, 3),
    ).to(device)

    # Load existing weights (even though they're broken, start from them)
    planner_state = {}
    for k, v in ckpt["vqaguider"].items():
        if k.startswith("task_planner."):
            planner_state[k.replace("task_planner.", "")] = v
    if planner_state:
        task_planner.load_state_dict(planner_state)
        print("Loaded existing task_planner weights")

    # ── 4. Pre-encode ALL questions with DistilBERT ──
    print("Pre-encoding all questions with DistilBERT...")
    dataset = QuestionTypeDataset(args.csv_path)

    all_feats = []
    all_labels = []
    bs = 128
    for i in tqdm(range(0, len(dataset), bs), desc="Encoding"):
        batch_q = [dataset.questions[j] for j in range(i, min(i + bs, len(dataset)))]
        batch_l = [dataset.labels[j] for j in range(i, min(i + bs, len(dataset)))]
        with torch.no_grad():
            enc = tokenizer(batch_q, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            out = bert(**enc)
            feats = out.last_hidden_state[:, 0, :]  # CLS token
        all_feats.append(feats.cpu())
        all_labels.extend(batch_l)

    all_feats = torch.cat(all_feats, dim=0)  # (N, 768)
    all_labels = torch.tensor(all_labels, dtype=torch.long)  # (N,)
    print(f"Encoded {all_feats.shape[0]} questions → {all_feats.shape}")

    # ── 5. Train the task_planner ──
    N = len(all_feats)
    val_n = int(0.1 * N)
    train_n = N - val_n
    indices = torch.randperm(N)
    train_idx, val_idx = indices[:train_n], indices[train_n:]

    optimizer = torch.optim.Adam(task_planner.parameters(), lr=args.lr)
    task_planner.train()

    print(f"\n{'='*50}")
    print(f"  Training Task Planner ({sum(p.numel() for p in task_planner.parameters()):,} params)")
    print(f"  {train_n} train / {val_n} val samples")
    print(f"{'='*50}\n")

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        # Shuffle training indices
        perm = train_idx[torch.randperm(len(train_idx))]
        total_loss = 0
        correct = 0
        total = 0

        for i in range(0, len(perm), args.batch_size):
            batch_idx = perm[i:i + args.batch_size]
            feats = all_feats[batch_idx].to(device)
            labels = all_labels[batch_idx].to(device)

            logits = task_planner(feats)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += len(labels)

        train_acc = correct / total * 100

        # Validation
        task_planner.eval()
        with torch.no_grad():
            val_feats = all_feats[val_idx].to(device)
            val_labels = all_labels[val_idx].to(device)
            val_logits = task_planner(val_feats)
            val_loss = F.cross_entropy(val_logits, val_labels).item()
            val_correct = (val_logits.argmax(dim=-1) == val_labels).sum().item()
            val_acc = val_correct / len(val_labels) * 100
        task_planner.train()

        saved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Update the checkpoint with new task_planner weights
            for k, v in task_planner.state_dict().items():
                ckpt["vqaguider"][f"task_planner.{k}"] = v
            torch.save(ckpt, args.checkpoint)
            saved = f" ✅ Saved ({val_acc:.1f}%)"

        print(f"Epoch {epoch+1:2d}/{args.epochs} │ "
              f"Train: {train_acc:.1f}% │ Val: {val_acc:.1f}% │ "
              f"Loss: {total_loss / (total // args.batch_size):.4f}{saved}")

    print(f"\n{'='*50}")
    print(f"Done! Best val accuracy: {best_val_acc:.1f}%")
    print(f"Updated checkpoint: {args.checkpoint}")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()
