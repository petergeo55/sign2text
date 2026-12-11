"""Train a small PyTorch classifier on the recorded landmarks and report test accuracy."""
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from hands import N_FEATURES, ROOT

SEED, EPOCHS, BATCH, LR = 42, 60, 64, 1e-3
MODEL = ROOT / "models" / "sign_mlp.pt"


class SignNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x)


def augment(x):
    """Small noise + scale jitter so the model doesn't memorise one exact pose."""
    return x * (1 + 0.05 * torch.randn(len(x), 1)) + 0.02 * torch.randn_like(x)


def main():
    torch.manual_seed(SEED)
    raw = np.loadtxt(ROOT / "data" / "samples.csv", delimiter=",", dtype=str)
    labels = sorted({str(c) for c in raw[:, 0]})  # plain str so torch.load(weights_only) accepts it
    y = np.array([labels.index(c) for c in raw[:, 0]])
    X = raw[:, 1:].astype(np.float32)
    # shortcut: random frame split; frames of one recording are similar, so this is optimistic.
    # Upgrade: record a second session and use it as the test set.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_te = torch.tensor(X_tr), torch.tensor(X_te)
    y_tr, y_te = torch.tensor(y_tr), torch.tensor(y_te)

    model = SignNet(len(labels))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(augment(X_tr[idx])), y_tr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(X_te).argmax(1) == y_te).float().mean().item()
        history.append(round(acc, 4))
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}: test acc {acc:.4f}")

    with torch.no_grad():
        pred = model(X_te).argmax(1).numpy()
    correct = int((pred == y_te.numpy()).sum())
    results = {
        "classes": labels, "samples": len(X), "train": len(X_tr), "test": len(X_te),
        "test_accuracy": round(correct / len(X_te), 4), "correct": correct,
        "accuracy_per_epoch": history,
        "confusion_matrix": confusion_matrix(y_te.numpy(), pred).tolist(),
        "report": classification_report(y_te.numpy(), pred, target_names=labels, output_dict=True),
    }
    MODEL.parent.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "labels": labels}, MODEL)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Test accuracy: {results['test_accuracy']:.2%} ({correct}/{len(X_te)}), "
          f"{len(labels)} letters, {len(X)} samples")


if __name__ == "__main__":
    main()
