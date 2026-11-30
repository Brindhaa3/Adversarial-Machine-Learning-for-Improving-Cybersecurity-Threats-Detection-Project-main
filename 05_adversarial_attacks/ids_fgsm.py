"""Intrusion detection on NSL-KDD (normal vs attack) with an FGSM robustness test.

Run from the folder that contains KDDTrain+.txt and KDDTest+.txt:
    python ids_fgsm.py
Or give the data folder:
    python ids_fgsm.py path/to/02_data
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

FEATURES = """duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot
num_failed_logins logged_in num_compromised root_shell su_attempted num_root num_file_creations
num_shells num_access_files num_outbound_cmds is_host_login is_guest_login count srv_count
serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate
srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate
dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate
dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate""".split()
COLUMNS = FEATURES + ["attack", "difficulty"]          # the raw files have 43 values per row
CATEGORICAL = ["protocol_type", "service", "flag"]
BINARY = ["land", "logged_in", "root_shell", "is_host_login", "is_guest_login"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
EPSILONS = [0.01, 0.05, 0.1]
SEED = 42


def load(path):
    df = pd.read_csv(path, header=None)
    assert df.shape[1] == len(COLUMNS), f"expected {len(COLUMNS)} columns, got {df.shape[1]}"
    df.columns = COLUMNS
    y = (df["attack"] != "normal").astype(int).to_numpy()   # normal = 0, attack = 1
    return df[FEATURES], y                                  # attack and difficulty are NOT inputs


class Net(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_inputs, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.layers(x)


def fgsm(model, X, y, eps, mask):
    """x_adv = x + eps * sign(dLoss/dx), changing only the masked (continuous) features."""
    X = X.clone().detach().requires_grad_(True)
    loss = nn.functional.cross_entropy(model(X), y)
    grad, = torch.autograd.grad(loss, X)
    X_adv = X.detach() + eps * grad.sign() * mask
    # keep changed values between the training minimum (0) and maximum (1)
    return torch.where(mask.bool(), X_adv.clamp(0, 1), X.detach())


def train(X, y, mask, adv_eps=None, epochs=10, batch=256):
    torch.manual_seed(SEED)
    model = Net(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(batch):     # mini-batches
            xb, yb = X[idx], y[idx]
            x_adv = fgsm(model, xb, yb, adv_eps, mask) if adv_eps else None
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(xb), yb)
            if adv_eps:                                     # adversarial training
                loss = (loss + nn.functional.cross_entropy(model(x_adv), yb)) / 2
            loss.backward()
            opt.step()
    return model.eval()


def predict(model, X):
    with torch.no_grad():
        return model(X).argmax(1).numpy()


def score(name, data, y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"model": name, "test_data": data,
            "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "missed_attacks": fn, "false_alarms": fp}


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    train_df, y_train = load(folder / "KDDTrain+.txt")
    test_df, y_test = load(folder / "KDDTest+.txt")

    # fit on training data only, then reuse on test data
    prep = ColumnTransformer(
        [("num", MinMaxScaler(), NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)], sparse_threshold=0)
    A_train = prep.fit_transform(train_df).astype(np.float32)
    A_test = prep.transform(test_df).astype(np.float32)

    mask = torch.zeros(A_train.shape[1])
    for i, col in enumerate(NUMERIC):
        if col not in BINARY:
            mask[i] = 1

    Xtr, Xte = torch.from_numpy(A_train), torch.from_numpy(A_test)
    ytr, yte = torch.tensor(y_train), torch.tensor(y_test)

    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1).fit(A_train, y_train)
    normal_nn = train(Xtr, ytr, mask)
    robust_nn = train(Xtr, ytr, mask, adv_eps=0.1)
    nets = {"Neural network": normal_nn, "Adversarially trained NN": robust_nn}

    rows = [score("Random Forest", "clean", y_test, rf.predict(A_test))]
    rows += [score(n, "clean", y_test, predict(m, Xte)) for n, m in nets.items()]
    for eps in EPSILONS:
        # white-box: each network is attacked using its own gradients
        for name, model in nets.items():
            adv = fgsm(model, Xte, yte, eps, mask)
            rows.append(score(name, f"FGSM eps={eps}", y_test, predict(model, adv)))
        # transfer: Random Forest has no gradients, so use examples made from the normal network
        adv = fgsm(normal_nn, Xte, yte, eps, mask).numpy()
        rows.append(score("Random Forest", f"transfer FGSM eps={eps}", y_test, rf.predict(adv)))

    print(f"Train rows: {len(y_train)}  Test rows: {len(y_test)}  Inputs: {A_train.shape[1]}")
    results = pd.DataFrame(rows)
    print(results.round(4).to_string(index=False))
    results.round(4).to_csv("results.csv", index=False)


if __name__ == "__main__":
    main()
