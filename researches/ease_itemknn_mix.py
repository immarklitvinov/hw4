import gc
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import tqdm

DATA_DIR = "."
K = 20
LAMBDA = 250.0
TAU = 60.0
TOPN_KNN = 200
MIN_ITEM_INTER = 5
ALPHA = 0.6
BATCH = 1024
DEVICE = "mps"
RECENT_DAYS = 30


def build_matrices(train, max_train_ts):
    item_counts = train["item_id"].value_counts()
    keep_items = item_counts[item_counts >= MIN_ITEM_INTER].index

    t = (
        train[train["item_id"].isin(keep_items)]
        .groupby(["user_id", "item_id"], as_index=False)["timestamp"]
        .max()
    )

    user_codes, user_uniques = pd.factorize(t["user_id"])
    item_codes, item_uniques = pd.factorize(t["item_id"])
    n_u, n_i = len(user_uniques), len(item_uniques)

    X = sp.csr_matrix(
        (np.ones(len(t), dtype=np.float32), (user_codes, item_codes)),
        shape=(n_u, n_i),
    )

    age_days = (
        ((max_train_ts - t["timestamp"]).dt.total_seconds() / 86400.0)
        .to_numpy()
        .astype(np.float32)
    )
    weights = np.exp(-age_days / np.float32(TAU)).astype(np.float32)
    X_score = sp.csr_matrix((weights, (user_codes, item_codes)), shape=(n_u, n_i))

    user_id_to_idx = {u: i for i, u in enumerate(user_uniques)}
    idx_to_item = np.asarray(item_uniques)

    print(f"X: {n_u:,} users x {n_i:,} items   nnz: {X.nnz:,}")
    return X, X_score, user_id_to_idx, idx_to_item


def train_ease(X):
    t0 = time.time()
    G_np = (X.T @ X).toarray().astype(np.float32, copy=False)
    diag_idx = np.diag_indices_from(G_np)
    G_np[diag_idx] += np.float32(LAMBDA)
    print(f"G built     {time.time() - t0:6.1f}s")

    G = torch.from_numpy(G_np).to(DEVICE)
    del G_np
    gc.collect()

    L = torch.linalg.cholesky(G)
    del G
    torch.mps.synchronize()
    print(f"cholesky    {time.time() - t0:6.1f}s")

    I = torch.eye(L.shape[0], dtype=torch.float32, device=DEVICE)
    P = torch.cholesky_solve(I, L)
    del L, I
    torch.mps.synchronize()

    d = torch.diagonal(P).clone()
    P.div_(d.unsqueeze(0))
    P.neg_()
    P.fill_diagonal_(0.0)

    B = P.cpu().numpy()
    del P, d
    torch.mps.empty_cache()
    print(f"B ready     {time.time() - t0:6.1f}s   mem={B.nbytes / 1e9:.2f} GB")
    return B


def topn_rowwise(mat: sp.csr_matrix, n: int) -> sp.csr_matrix:
    mat = mat.tocsr()
    new_data, new_idx, new_ptr = [], [], [0]
    for r in range(mat.shape[0]):
        s, e = mat.indptr[r], mat.indptr[r + 1]
        if e - s <= n:
            new_data.append(mat.data[s:e])
            new_idx.append(mat.indices[s:e])
        else:
            rd = mat.data[s:e]
            top = np.argpartition(-rd, n)[:n]
            new_data.append(rd[top])
            new_idx.append(mat.indices[s:e][top])
        new_ptr.append(new_ptr[-1] + len(new_idx[-1]))
    return sp.csr_matrix(
        (np.concatenate(new_data), np.concatenate(new_idx), np.array(new_ptr)),
        shape=mat.shape,
    )


def train_itemknn(X):
    t0 = time.time()
    C = (X.T @ X).tocsr()
    deg = np.asarray(C.diagonal()).astype(np.float32)
    inv_sqrt_deg = 1.0 / np.sqrt(deg + 1e-9)
    rows, cols = C.nonzero()
    data = C.data * inv_sqrt_deg[rows] * inv_sqrt_deg[cols]
    sim = sp.csr_matrix((data, (rows, cols)), shape=C.shape)
    sim.setdiag(0)
    sim.eliminate_zeros()
    del C, rows, cols, data
    print(f"sim built   {time.time() - t0:6.1f}s   nnz: {sim.nnz:,}")

    sim_top = topn_rowwise(sim, TOPN_KNN)
    del sim
    gc.collect()
    print(f"sim_top     {time.time() - t0:6.1f}s   nnz: {sim_top.nnz:,}")
    return sim_top


def minmax_rows(M: np.ndarray) -> np.ndarray:
    row_min = M.min(axis=1, keepdims=True)
    M -= row_min
    row_max = M.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    M /= row_max
    return M


def score_batch(rows, X, X_score, B, sim_top, alpha):
    Xb_dec = X_score[rows]
    Xb_bin = X[rows]
    s_ease = (Xb_dec @ B).astype(np.float32)
    s_knn = (Xb_bin @ sim_top).toarray().astype(np.float32)
    minmax_rows(s_ease)
    minmax_rows(s_knn)
    blended = alpha * s_ease + (1.0 - alpha) * s_knn
    seen_r, seen_c = Xb_bin.nonzero()
    blended[seen_r, seen_c] = -np.inf
    return blended


def recommend(
    test_user_ids,
    test_user_rows,
    warm_mask,
    X,
    X_score,
    B,
    sim_top,
    idx_to_item,
    fallback_items,
    alpha,
):
    out_items = np.empty((len(test_user_ids), K), dtype=np.int64)
    warm_idx = np.where(warm_mask)[0]

    t0 = time.time()
    for bs in tqdm.tqdm(range(0, len(warm_idx), BATCH)):
        sel = warm_idx[bs : bs + BATCH]
        rows = test_user_rows[sel]
        blended = score_batch(rows, X, X_score, B, sim_top, alpha)

        topk = np.argpartition(-blended, K, axis=1)[:, :K]
        ridx = np.arange(blended.shape[0])[:, None]
        topk_sc = blended[ridx, topk]
        order = np.argsort(-topk_sc, axis=1)
        topk_sorted = topk[ridx, order]
        topk_sc_sorted = topk_sc[ridx, order]

        items_b = idx_to_item[topk_sorted]
        no_signal = topk_sc_sorted[:, 0] == -np.inf
        if no_signal.any():
            items_b[no_signal] = fallback_items
        out_items[sel] = items_b

    out_items[~warm_mask] = fallback_items
    print(f"recs done in {time.time() - t0:.1f}s")
    return out_items


def main():
    train = pd.read_parquet(
        f"{DATA_DIR}/train.pq",
        columns=["user_id", "item_id", "timestamp"],
    )
    test_users = pd.read_csv(f"{DATA_DIR}/test_users.csv")
    test_user_ids = test_users["user_id"].to_numpy()
    max_train_ts = train["timestamp"].max()
    print(
        "train:",
        train.shape,
        "  test_users:",
        len(test_user_ids),
        "  max ts:",
        max_train_ts,
    )

    recent_cutoff = max_train_ts - pd.Timedelta(days=RECENT_DAYS)
    recent_pop = (
        train[train["timestamp"] > recent_cutoff]["item_id"]
        .value_counts()
        .head(K)
        .index.tolist()
    )
    fallback_items = np.array(recent_pop, dtype=np.int64)

    X, X_score, user_id_to_idx, idx_to_item = build_matrices(train, max_train_ts)

    B = train_ease(X)
    sim_top = train_itemknn(X)

    test_user_rows = np.fromiter(
        (user_id_to_idx.get(u, -1) for u in test_user_ids),
        dtype=np.int64,
        count=len(test_user_ids),
    )
    warm_mask = test_user_rows >= 0
    print("cold test users:", (~warm_mask).sum())

    out_items = recommend(
        test_user_ids,
        test_user_rows,
        warm_mask,
        X,
        X_score,
        B,
        sim_top,
        idx_to_item,
        fallback_items,
        ALPHA,
    )

    sub = pd.DataFrame(
        {
            "user_id": np.repeat(test_user_ids, K),
            "item_id": out_items.reshape(-1),
        }
    )
    assert (sub.groupby("user_id").size() == K).all()
    assert set(sub["user_id"].unique()) == set(test_user_ids)

    out_name = f"submission_mix_a{int(ALPHA * 100):02d}.csv"
    sub.to_csv(out_name, index=False)
    print("saved", out_name, sub.shape)


if __name__ == "__main__":
    main()
