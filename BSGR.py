import os
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
import numpy as np
from W_Construct import ancher_W
from data_loader import load_mat
from sklearn import metrics
import warnings
import time
import argparse
from config import get_config
warnings.filterwarnings("ignore",category=Warning)


def initialize_q_v_u(K, n_min, n_max):
    """
    Initialize q, v, u for Sinkhorn DB-OT, given kernel K and column bounds.
    K: (n, c)
    n_min, n_max: float or ndarray (c,)
    """
    n, c = K.shape
    delta = 1e-8
    s = np.sum(K, axis=0)  # (c,) column sums

    n_min = np.full(c, n_min) if np.isscalar(n_min) else n_min
    n_max = np.full(c, n_max) if np.isscalar(n_max) else n_max

    q = np.maximum(n_min / (s + delta), 1.0)
    v = np.minimum(n_max / (s + delta), 1.0)

    Kvq = K @ (q * v)  # (n,)
    u = 1.0 / (Kvq + delta)

    return u, q, v
def sinkhorn_knopp_entropy(U, n_min, n_max, epsilon=0.001, max_iter=500, tol=1e-6, verbose=False):

    K = np.exp(U/ epsilon)  # Gibbs kernel

    u, q, v = initialize_q_v_u(K, n_min, n_max)

    for it in range(max_iter):
        u_prev = u.copy()

        # Update u: row normalization
        Kvq = K @ (q * v)
        u = 1.0 / (Kvq)

        # Update q: enforce lower bound
        Ku = u @ K
        q = np.maximum(n_min / (Ku * v ), 1)

        # Update v: enforce upper bound
        KTu = K.T @ u
        KTuq = KTu * q
        v = np.minimum(n_max / (KTuq), 1)

        # Convergence check
        delta = np.linalg.norm(u - u_prev, 1)
        if verbose:
            print(f"Iter {it+1}: Δu = {delta:.2e}")
        if delta < tol:
            break
    # Final transport plan (i.e., assignment matrix)
    F = (u[:, None] * K) * (q * v)[None, :]
    return F

def discrete_rounding(F_soft, n_min, n_max):

    n, c = F_soft.shape
    labels = np.argmax(F_soft, axis=1)
    counts = np.bincount(labels, minlength=c)

    for cls in range(c):
        while counts[cls] > n_max:
            idx = np.where(labels == cls)[0]
            i = idx[np.argmin(F_soft[idx, cls])]
            F_soft[i, cls] = -np.inf
            labels[i] = np.argmax(F_soft[i])
            counts = np.bincount(labels, minlength=c)

    for cls in range(c):
        while counts[cls] < n_min:
            donor = np.argmax(counts)
            if counts[donor] <= n_min or donor == cls:
                break
            idx = np.where(labels == donor)[0]
            i = idx[np.argmax(F_soft[idx, cls])]
            labels[i] = cls
            counts = np.bincount(labels, minlength=c)

    F_hard = np.zeros_like(F_soft)
    F_hard[np.arange(n), labels] = 1
    return F_hard

def SGR(W,n_iter,n_max,n_min,epsilon):
    U = np.linalg.svd(W, full_matrices=False)[2][:c].T
    F,U,s,OBJ = opt(W,U,n_iter,n_max,n_min,epsilon)
    y_pred = np.argmax(F,axis=1)+1
    return y_pred,F,U,s,OBJ

def opt(W, U, NITER,n_max,n_min,epsilon):
    s=3
    OBJ = []
    obj = 0
    for Iter in range(NITER):
        obj_prev = obj
    #update F
        H = 2*s*U.T@W.T
        F = sinkhorn_knopp_entropy(H.T,n_min,n_max,epsilon)
        F = discrete_rounding(F, n_min, n_max)
    #update U
        H1 = 2*s*F.T@W
        U1, _, VT = np.linalg.svd(H1, full_matrices=False)
        U = VT.T @ U1.T  # (m x c)

    #update s
        numerator = np.trace(F.T @ W @ U)  # Tr(F^T B U)
        denominator = np.trace(U @ F.T @ F @ U.T)  # Tr(U^T F^T F U)

        if denominator < 1e-8:
            denominator = 1e-8

        s = numerator / denominator
        obj = np.square(np.linalg.norm(W-s*F@U.T))
        OBJ.append(obj)
        if np.abs(obj_prev - obj)<1e-8:
            break
    return F,U,s,OBJ

def acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max())+1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    from scipy.optimize import linear_sum_assignment as linear_assignment
    r_ind,c_ind = linear_assignment(w.max() - w)
    return sum([w[i, j] for i, j in zip(r_ind,c_ind)]) * 1.0 / y_pred.size

def purity_score(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true==labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels)+1]), axis=0)
    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred==cluster], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred==cluster] = winner

    return metrics.accuracy_score(y_true, y_voted_labels)
from sklearn.metrics.cluster import contingency_matrix
def F_score(labels_true, labels_pred):
    cm = contingency_matrix(labels_true, labels_pred)

    tp = np.sum(cm * (cm - 1)) / 2

    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)

    fp = np.sum(col_sum * (col_sum - 1)) / 2 - tp
    fn = np.sum(row_sum * (row_sum - 1)) / 2 - tp

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)

    return 2 * precision * recall / (precision + recall + 1e-12)
def NE(y_pred):
    n = len(y_pred)
    ar, num = np.unique(y_pred, return_counts=True)
    c = len(ar)
    ne = 0
    for i in range(c):
        ne = ne + (num[i]/n)*np.log(num[i]/n)
    return (-1/np.log(c))*ne

def parse_args():
    parser = argparse.ArgumentParser(description="SAGC clustering")

    parser.add_argument(
        "--dataset",
        type=str,
        default="MPEG7"
    )

    # Optional overrides; None means use config.py.
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--anchor_ratio", type=int, default=None)
    parser.add_argument("--anchor_neighbors", type=int, default=None)
    parser.add_argument("--normalization", type=bool, default=None)

    return parser.parse_args()

if __name__=="__main__":

    args = parse_args()

    overrides = {
        "data_path": args.data_path,
        "epsilon": args.epsilon,
        "anchor_ratio": args.anchor_ratio,
        "anchor_neighbors": args.anchor_neighbors,
        "normalization": args.normalization,
    }

    config = get_config(
        args.dataset,
        overrides=overrides
    )

    X, GT = load_mat(config["data_path"])
    GT = GT.reshape(np.max(GT.shape), )
    n_cluster = len(np.unique(GT))
    N = X.shape[0]
    GT = GT.reshape(np.max(GT.shape), )
    c = n_cluster
    if config["normalization"]:
        for j in range(N):
            X[j, :] = (X[j, :] - np.mean(X[j, :])) / np.std(X[j, :])
    m = int(config["anchor_ratio"]*c)
    k = int(config["anchor_neighbors"])
    epsilon = config["epsilon"]

    Max_list = [np.ceil(1.0 * N / c), np.floor(1.5 * N / c), np.floor(2.0 * N / c), np.floor(2.5 * N / c),
                np.floor(5.0 * N / c)]
    Min_list = [np.floor(0.8 * N / c), np.floor(0.6 * N / c), np.floor(0.4 * N / c), np.floor(0.2 * N / c)]
    print(Max_list)
    print(Min_list)
    print(np.unique(GT, return_counts=True)[1])
    ACC_res = []
    NMI_res = []
    Purtiy_res = []
    ARI_res = []
    F1_res = []
    W = ancher_W(X, m, k)
    for i in range(5):
        for j in range(4):
            t1 = time.time()
            y_pred,F,U,s,OBJ= SGR(W,10,Max_list[i],Min_list[j],epsilon)
            print(OBJ)
            t2 = time.time()
            print(t2-t1)
            print(np.unique(y_pred, return_counts=True)[1])
            print(NE(y_pred))
            ACC = acc(GT,y_pred)
            NMI = metrics.normalized_mutual_info_score(GT,y_pred)
            Purity = purity_score(GT,y_pred)
            ARI = metrics.adjusted_rand_score(GT, y_pred)
            print('clustering accuracy: {}, NMI: {}, Purity: {},ARI:{}'.format(ACC,NMI,Purity,ARI))

