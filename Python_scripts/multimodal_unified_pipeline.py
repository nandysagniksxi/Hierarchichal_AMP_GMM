import numpy as np
import importlib
from scipy.linalg import block_diag
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ---------------------------
# Project modules (loaded via importlib for robustness)
# ---------------------------
pca_pack = importlib.import_module("pca_pack")
emp_bayes = importlib.import_module("emp_bayes_data")
amp = importlib.import_module("amp_data_pipeline")
preprocessing = importlib.import_module("preprocessing")

min_epochs_for_es = 500    # must run at least this many epochs
target_val_nll    = 0.7   # must achieve at least this good a best val NLL

# =============================================================================
# Helpers
# =============================================================================

# ---------------------------
# Training utilities / helpers
# ---------------------------
def _cosine_with_warmup(optimizer, warmup_steps=200, total_steps=2000, min_lr=0.0):
    """Cosine LR schedule with linear warmup. Call .step() every epoch/step."""
    def lr_lambda(step):
        if step < warmup_steps:
            return max(step / max(1, warmup_steps), 1e-8)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr + 0.5 * (1.0 - min_lr) * (1.0 + np.cos(np.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def _maybe_class_weights(y_idx: np.ndarray, num_classes: int, kind: str = "inv_freq"):
    """Return class weights tensor (num_classes,) or None."""
    if y_idx is None:
        return None
    counts = np.bincount(y_idx, minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    if kind == "inv_freq":
        w = 1.0 / counts
    elif kind == "balanced":
        w = len(y_idx) / (num_classes * counts)
    else:
        return None
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)

def _sharpen_rows(P: torch.Tensor, alpha: float) -> torch.Tensor:
    """Row-wise P^alpha with renormalization. alpha>1 makes distributions peakier."""
    if alpha is None or alpha == 1.0:
        return P
    Q = torch.clamp(P, min=1e-12) ** alpha
    return Q / (Q.sum(dim=1, keepdim=True) + 1e-12)

def _softmax_with_temperature(logits: torch.Tensor, tau: float) -> torch.Tensor:
    if tau is None or tau == 1.0:
        return torch.softmax(logits, dim=1)
    return torch.softmax(logits / max(tau, 1e-8), dim=1)

def _temp_scale_probs(probs: np.ndarray, T: float) -> np.ndarray:
    """Post-hoc calibration in prob space: p^(1/T) then renorm (heuristic)."""
    if T is None or abs(T - 1.0) < 1e-8:
        return probs
    q = np.power(np.clip(probs, 1e-12, 1.0), 1.0 / T)
    q /= q.sum(axis=1, keepdims=True) + 1e-12
    return q

def extract_normalized_U(pca_model, X_list):
    """
    Compute column-wise L2-normalized (and n-rescaled) left factors U for each view.

    Parameters
    ----------
    pca_model : object
        Holds PCA results with attribute `pca_results[k].U` for each modality k.
    X_list : list of ndarray
        List of data blocks (only used for length).

    Returns
    -------
    list of ndarray
        Each entry is (n_samples, r_k) with columns normalized to have norm n.
    """
    out = []
    for k in range(len(X_list)):
        U = pca_model.pca_results[k].U
        n = U.shape[0]
        out.append(U / np.sqrt((U**2).sum(axis=0)) * np.sqrt(n))
    return out


def extract_normalized_V(pca_model, X_list):
    """
    Compute column-wise L2-normalized (and p-rescaled) right factors V for each view.

    Parameters
    ----------
    pca_model : object
        Holds PCA results with attribute `pca_results[k].V` for each modality k.
    X_list : list of ndarray
        List of data blocks (only used for length).

    Returns
    -------
    list of ndarray
        Each entry is (p_k, r_k) with columns normalized to have norm p_k.
    """
    out = []
    for k in range(len(X_list)):
        V = pca_model.pca_results[k].V
        p = V.shape[0]
        out.append(V / np.sqrt((V**2).sum(axis=0)) * np.sqrt(p))
    return out


def _reconstruct_Uhat_from_VD(X_list, V_dict, D_dict, n):
    """
    Back-project U^ to test/train data using {V, D} from AMP.

    U^ = X * A * (A^T A)^+ where A = (1/n) * V * D

    Parameters
    ----------
    X_list : list of ndarray
        Data blocks (n_samples_test, p_k).
    V_dict : dict[int -> ndarray]
        Denoised loadings per view, shape (p_k, r_k).
    D_dict : dict[int -> ndarray]
        Signal diagonal per view, shape (r_k, r_k).
    n : int
        Training sample size used during AMP (for the 1/n scaling).

    Returns
    -------
    dict[int -> ndarray]
        Map view index -> U_hat (n_test, r_k).
    """
    U_hat = {}
    for k, Xk in enumerate(X_list):
        V_k = V_dict[k]
        D_k = D_dict[k]
        A_k = (1.0 / n) * V_k @ D_k
        AtA_inv = np.linalg.pinv(A_k.T @ A_k)
        U_hat[k] = Xk @ A_k @ AtA_inv
    return U_hat


def _build_S_block_HD(mods_hd, V_dict, D_dict, n):
    """
    Build block-diagonal S for HD modalities:
    S_k = D_k^{-1} ( (1/n) V_k^T V_k )^{+} D_k^{-1}

    Parameters
    ----------
    mods_hd : list[int]
        Indices of HD modalities in a cluster.
    V_dict : dict[int -> ndarray]
    D_dict : dict[int -> ndarray]
    n : int

    Returns
    -------
    ndarray
        Block-diagonal S (sum r_k, sum r_k); empty 0x0 if no blocks.
    """
    blocks = []
    for k in mods_hd:
        V_k = V_dict[k]
        D_k = D_dict[k]
        D_inv = np.linalg.inv(D_k)
        Sigma_k = (1.0 / n) * (V_k.T @ V_k)
        S_k = D_inv @ np.linalg.pinv(Sigma_k) @ D_inv
        blocks.append(S_k)
    return block_diag(*blocks) if blocks else np.zeros((0, 0))


def _transform_lowdim_to_Uhat(pca_model_low, X_ld_list):
    """
    Map LD blocks to U-space using stored feature indices, means, and L matrices.

    For each LD modality j:
      - select stored feature subset (indices_[j])
      - center with stored means (means_[j])
      - map to U via pinv(L_matrices_[j])

    Parameters
    ----------
    pca_model_low : object or None
        Low-dim model with `indices_`, `means_`, `L_matrices_` lists.
    X_ld_list : list[ndarray] or None
        Test-time LD blocks aligned with the lists above.

    Returns
    -------
    list[ndarray]
        Each U_ld_j has shape (n_samples, r_j).
    """
    if pca_model_low is None or X_ld_list is None:
        return []
    U_hat_ld = []
    for j, A in enumerate(X_ld_list):
        ind = pca_model_low.indices_[j]
        mean_A = pca_model_low.means_[j]
        L = pca_model_low.L_matrices_[j]
        A_sel = A[:, ind]
        A_sel_centered = A_sel - mean_A
        U_ld = A_sel_centered @ np.linalg.pinv(L)
        U_hat_ld.append(U_ld)
    return U_hat_ld

# =============================================================================
# Nonlinear supervised heads
# =============================================================================

class ResBlock(nn.Module):
    def __init__(self, d, dropout=0.2):
        super().__init__()
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 4*d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4*d, d),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return x + self.ff(x)

class ResMLPRegressor(nn.Module):
    """Residual MLP for scalar regression."""
    def __init__(self, input_dim, hidden_dim=256, n_blocks=3, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )
    def forward(self, x):
        h = self.inp(x)
        h = self.blocks(h)
        return self.out(h)

class ResMLPClassifier(nn.Module):
    """Residual MLP for multiclass classification."""
    def __init__(self, input_dim, hidden_dim=128, num_classes=8, n_blocks=5, dropout=0.5):
        super().__init__()
        self.inp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes),
        )
    def forward(self, x):
        h = self.inp(x)
        h = self.blocks(h)
        return self.out(h)  # logits



# =============================================================================
# Nonlinear training (cluster-wise mixture of experts)
# =============================================================================
def train_nonlinear_regressor(
    pipeline, X_hd, X_ld, y,
    *,
    epochs: int = 5000,
    lr: float = 1e-3,
    hidden_dim: int = 256,
    n_blocks: int = 3,
    dropout: float = 0.2,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    cosine_total_steps: int = None,   # if None -> no scheduler
    cosine_warmup_steps: int = 200,
    p_sharpen_alpha: float = 1.0,     # >1.0 makes P more peaky
    seed: int = 42,
    print_every: int = 100,
):
    """
    Cluster-wise nonlinear regressor f_c(Z_c) mixed via P_c to predict y.
    Adds AdamW, optional cosine schedule, grad clip, and P-sharpening.

    Returns
    -------
    models, y_hat : dict[int->nn.Module], np.ndarray
    """
    torch.manual_seed(seed); np.random.seed(seed)

    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_u = pipeline.cluster_model_u
    labels_all = cluster_u.cluster_labels
    priors = cluster_u.cluster_priors
    n_train = X_hd[0].shape[0]
    m_hd = len(X_hd)
    m_ld = len(X_ld) if X_ld is not None else 0

    # U^ (raw)
    U_hat_hd = _reconstruct_Uhat_from_VD(X_hd, V_dict, D_dict, n_train)
    U_hat_ld_list = _transform_lowdim_to_Uhat(getattr(pipeline, "pca_model_low", None), X_ld)

    # LD M/S
    M_ld_list = []
    if m_ld:
        for j in range(m_ld):
            L = pipeline.pca_model_low.pca_results[j].sample_aligns
            M_ld_list.append(np.diag(L) if L.ndim == 1 else L)

    # Build cluster inputs
    cluster_inputs = {}
    for c in np.unique(labels_all):
        mods_hd = [k for k in range(m_hd) if labels_all[k] == c]
        mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == c]
        U_parts = []
        if mods_hd: U_parts.extend([U_hat_hd[k] for k in mods_hd])
        if mods_ld: U_parts.extend([U_hat_ld_list[j] for j in mods_ld])
        if not U_parts: 
            continue
        Uc = np.hstack(U_parts)

        # M,S per member
        M_blocks, S_parts = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k = V_dict[k]; D_k = D_dict[k]
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
            S_parts.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
        for j in mods_ld:
            M_blocks.append(M_ld_list[j])
            S_parts.append(np.eye(M_ld_list[j].shape[0]))

        M_cluster = block_diag(*M_blocks) if M_blocks else np.zeros((0, 0))
        S_cluster = block_diag(*S_parts) if S_parts else np.zeros((0, 0))

        Zc, pic = priors[c]
        P = emp_bayes._get_P(Uc, Zc, M_cluster, np.linalg.pinv(S_cluster), pic)
        cluster_inputs[c] = {
            "P": torch.tensor(P, dtype=torch.float32),
            "Z": torch.tensor(Zc, dtype=torch.float32),
        }

    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    # Models, opt, sched
    cluster_models = {
        c: ResMLPRegressor(inp["Z"].shape[1], hidden_dim=hidden_dim, n_blocks=n_blocks, dropout=dropout)
        for c, inp in cluster_inputs.items()
    }
    opts = {
        c: AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for c, model in cluster_models.items()
    }
    scheds = {
        c: _cosine_with_warmup(opts[c], warmup_steps=cosine_warmup_steps,
                               total_steps=(epochs if cosine_total_steps is None else cosine_total_steps))
        for c in cluster_models
    } if cosine_total_steps is not None else {}

    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        for opt in opts.values(): opt.zero_grad()
        E_sum = torch.zeros_like(y_tensor)

        for c, inp in cluster_inputs.items():
            # sharpen input mixture P if requested
            P_c = _sharpen_rows(inp["P"], p_sharpen_alpha)
            fZ = cluster_models[c](inp["Z"])
            E_sum = E_sum + P_c @ fZ

        loss = loss_fn(E_sum, y_tensor)
        loss.backward()

        # grad clip + step (+ sched)
        for c, opt in opts.items():
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(cluster_models[c].parameters(), grad_clip)
            opt.step()
            if scheds:
                scheds[c].step()

        if print_every and (ep % print_every == 0):
            print(f"[NonlinearReg-HD+LD] Ep {ep}, MSE {loss.item():.4f}", flush=True)

    pipeline.cluster_models_nonlinear = cluster_models
    pipeline.y_pred_nonlinear = E_sum.detach().cpu().numpy().flatten()
    return cluster_models, pipeline.y_pred_nonlinear



def train_nonlinear_classifier(
    pipeline, X_hd, X_ld, y_cls, num_classes,
    *,
    epochs: int = 1000,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    n_blocks: int = 4,
    dropout: float = 0.6,
    weight_decay: float = 8e-4,
    grad_clip: float = 1.0,
    cosine_total_steps: int = None,   # if None -> no scheduler
    cosine_warmup_steps: int = 100,
    class_weight_mode: str = "balanced",  # None | "inv_freq" | "balanced"
    softmax_tau: float = 0.7,        # <1.0 = sharper posteriors
    p_sharpen_alpha: float = 1.5,    # >1.0 makes mixture weights peakier
    val_frac: float = 0.1,           # early stopping split
    early_stop_patience: int = 20,
    seed: int = 42,
    print_every: int = 100,
    calibrate_T: float = 1.0,        # final probability temperature (>1 smoother)
):
    """
    Cluster-wise nonlinear classifier f_c(Z_c) mixed via P_c.
    Adds AdamW, cosine LR, grad-clip, class weights, softmax temp, P-sharpening,
    lightweight early stopping, and optional post-hoc prob temperature scaling.
    """
    torch.manual_seed(seed); np.random.seed(seed)

    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_u = pipeline.cluster_model_u
    labels_all = cluster_u.cluster_labels
    priors = cluster_u.cluster_priors
    n_train = X_hd[0].shape[0]
    m_hd = len(X_hd); m_ld = len(X_ld) if X_ld is not None else 0

    U_hat_hd = _reconstruct_Uhat_from_VD(X_hd, V_dict, D_dict, n_train)
    U_hat_ld_list = _transform_lowdim_to_Uhat(getattr(pipeline, "pca_model_low", None), X_ld)

    # LD M
    M_ld_list = []
    if m_ld:
        for j in range(m_ld):
            L = pipeline.pca_model_low.pca_results[j].sample_aligns
            M_ld_list.append(np.diag(L) if L.ndim == 1 else L)

    # Build cluster inputs
    cluster_inputs = {}
    for c in np.unique(labels_all):
        mods_hd = [k for k in range(m_hd) if labels_all[k] == c]
        mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == c]
        U_parts = []
        if mods_hd: U_parts.extend([U_hat_hd[k] for k in mods_hd])
        if mods_ld: U_parts.extend([U_hat_ld_list[j] for j in mods_ld])
        if not U_parts: 
            continue
        Uc = np.hstack(U_parts)

        M_blocks, S_blocks = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k = V_dict[k]; D_k = D_dict[k]
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
            S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
        for j in mods_ld:
            M_blocks.append(M_ld_list[j])
            S_blocks.append(np.eye(M_ld_list[j].shape[0]))

        M_cluster = block_diag(*M_blocks)
        S_cluster = block_diag(*S_blocks)
        Zc, pic = priors[c]
        P = emp_bayes._get_P(Uc, Zc, M_cluster, np.linalg.pinv(S_cluster), pic)
        cluster_inputs[c] = {"P": torch.tensor(P, dtype=torch.float32),
                             "Z": torch.tensor(Zc, dtype=torch.float32)}

    # labels / class weights
    y_t = torch.tensor(y_cls, dtype=torch.long)
    cw = _maybe_class_weights(y_cls, num_classes, class_weight_mode)
    if cw is not None:
        cw = cw.to(torch.float32)

    # models, opt, sched
    cluster_models = {
        c: ResMLPClassifier(inp["Z"].shape[1], hidden_dim=hidden_dim, num_classes=num_classes,
                            n_blocks=n_blocks, dropout=dropout)
        for c, inp in cluster_inputs.items()
    }
    opts = {c: AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            for c, model in cluster_models.items()}
    scheds = {
        c: _cosine_with_warmup(opts[c], warmup_steps=cosine_warmup_steps,
                               total_steps=(epochs if cosine_total_steps is None else cosine_total_steps))
        for c in cluster_models
    } if cosine_total_steps is not None else {}

    # simple early stopping (on running avg of loss using a 10% split masking)
    n = y_t.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)
    n_val = max(1, int(val_frac * n))
    trn_idx, val_idx = train_test_split(n, test_size=n_val, random_state=seed, stratify=y_cls)
    val_idx = torch.tensor(idx[:n_val], dtype=torch.long)
    trn_idx = torch.tensor(idx[n_val:], dtype=torch.long)

    best_val = float("inf"); best_state = {c: None for c in cluster_models}; patience = 0

    eps = 1e-8
    for ep in range(epochs):
        # ---- train
        for opt in opts.values(): opt.zero_grad()
        probs_sum = None

        for c, inp in cluster_inputs.items():
            logits = cluster_models[c](inp["Z"])                          # (n, C)
            probs  = _softmax_with_temperature(logits, softmax_tau)       # temp-softmax
            P_c    = _sharpen_rows(inp["P"], p_sharpen_alpha)             # P^alpha
            mix    = P_c @ probs                                          # (n, C)
            probs_sum = mix if probs_sum is None else probs_sum + mix

        probs_sum = probs_sum / (probs_sum.sum(dim=1, keepdims=True) + eps)

        # weighted NLL on train subset
        trn_probs = probs_sum[trn_idx]
        trn_y     = y_t[trn_idx]
        nll = -torch.log(trn_probs.gather(1, trn_y.view(-1, 1)) + eps).squeeze(1)
        if cw is not None:
            nll = nll * cw[trn_y]
        loss = nll.mean()
        loss.backward()

        for c, opt in opts.items():
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(cluster_models[c].parameters(), grad_clip)
            opt.step()
            if scheds:
                scheds[c].step()

        # ---- val loss
        with torch.no_grad():
            val_probs = probs_sum[val_idx]
            val_y     = y_t[val_idx]
            val_nll   = -torch.log(val_probs.gather(1, val_y.view(-1, 1)) + eps).mean().item()

        if print_every and (ep % print_every == 0):
            print(f"[NonlinearCls-HD+LD] Ep {ep} | train NLL {loss.item():.4f} | val NLL {val_nll:.4f}", flush=True)

       # ---- update best & patience
        if val_nll < best_val - 1e-6:
            best_val = val_nll
            patience = 0
            # save the best weights
            best_state = {
                c: {k: v.cpu().clone() for k, v in cluster_models[c].state_dict().items()}
                for c in cluster_models
            }
        else:
            patience += 1

        # ---- stop only if: (1) we've run long enough, (2) we've reached the target NLL,
        # and (3) we've had no improvement for 'early_stop_patience' epochs
        if ((ep + 1) >= min_epochs_for_es) and (best_val <= target_val_nll) and (patience >= early_stop_patience):
            if print_every:
                print(f"Early stopping at epoch {ep} "
                    f"(best val NLL={best_val:.4f}; patience={patience})")
            break

    # restore best
    for c in cluster_models:
        if best_state[c] is not None:
            cluster_models[c].load_state_dict(best_state[c])

    # final probs (full set) from best
    with torch.no_grad():
        probs_sum = None
        for c, inp in cluster_inputs.items():
            logits = cluster_models[c](inp["Z"])
            probs  = _softmax_with_temperature(logits, softmax_tau)
            P_c    = _sharpen_rows(inp["P"], p_sharpen_alpha)
            mix    = P_c @ probs
            probs_sum = mix if probs_sum is None else probs_sum + mix
        probs_sum = probs_sum / (probs_sum.sum(dim=1, keepdims=True) + 1e-8)

    y_pred = probs_sum.argmax(dim=1).cpu().numpy()
    y_proba = probs_sum.cpu().numpy()

    # optional post-hoc temperature scaling in prob space (kept simple since we don't mix logits)
    y_proba = _temp_scale_probs(y_proba, calibrate_T)

    pipeline.cluster_models_classifier = cluster_models
    pipeline.y_pred_cls = y_pred
    pipeline.y_pred_proba = y_proba
    return cluster_models, y_pred, y_proba


# =============================================================================
# Pipeline Base (kept to reuse _post_amp_supervised)
# =============================================================================
class _PipelineBase:
    """Base class holding common state and the post-AMP supervised training hook."""
    def __init__(self):
        self.pca_model = None
        self.pca_model_low = None
        self.cluster_model_u = None
        self.cluster_model_v = None
        self.amp_results = None
        self.y_train = None
        self.task = "regression"          # or "classification"
        self.relation = "linear"          # for regression
        self.classifier_type = "linear"   # or "nonlinear"
        self._label_encoder = None
        self.num_classes = None
        self.classes_ = None
        self.m_hd = None
        self.m_ld = None

    def _post_amp_supervised(self, X_hd, X_ld=None):
        """
        After AMP, denoise per-cluster U (HD+LD) and fit a supervised head.

        - Regression: fits linear beta (if self.relation == 'linear') or trains
          nonlinear mixture (if 'non-linear').
        - Classification: fits multinomial LR (if classifier_type == 'linear')
          or trains nonlinear mixture of experts.

        Populates `self.amp_results` with fitted heads.
        """
        if self.y_train is None:
            return

        m_hd = len(X_hd)
        m_ld = len(X_ld) if X_ld is not None else 0

        V_dict = self.amp_results["V_denoised"]
        D_dict = self.amp_results["signal_diag_dict"]
        cluster_model_u = self.cluster_model_u
        labels_all = cluster_model_u.cluster_labels
        cluster_denoisers = cluster_model_u.cluster_denoisers

        n_train = X_hd[0].shape[0]

        # U_hat for HD and LD (raw, then denoise by cluster)
        U_hat_hd = _reconstruct_Uhat_from_VD(X_hd, V_dict, D_dict, n_train)
        U_hat_ld_list = _transform_lowdim_to_Uhat(self.pca_model_low, X_ld)

        U_denoised_hd, U_denoised_ld = {}, {}
        for cid in np.unique(labels_all):
            mods_hd = [k for k in range(m_hd) if labels_all[k] == cid]
            mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == cid]
            if not mods_hd and not mods_ld:
                continue

            U_parts = []
            if mods_hd: U_parts += [U_hat_hd[k] for k in mods_hd]
            if mods_ld: U_parts += [U_hat_ld_list[j] for j in mods_ld]
            U_concat = np.hstack(U_parts)

            # M,S blocks: HD -> I ; LD -> L (diag if vector) and S=I
            M_blocks, S_blocks = [], []
            for k in mods_hd:
                M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
                V_k = V_dict[k]
                D_k = D_dict[k]
                D_inv = np.linalg.inv(D_k)
                Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
                S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
            for j in mods_ld:
                L = self.pca_model_low.pca_results[j].sample_aligns
                M_blocks.append(np.diag(L) if L.ndim == 1 else L)
                S_blocks.append(np.eye(L.shape[0]))

            M_c = block_diag(*M_blocks) if M_blocks else np.zeros((0, 0))
            S_c = block_diag(*S_blocks) if S_blocks else np.zeros((0, 0))

            U_den = cluster_denoisers[cid]["denoise"](U_concat, M_c, S_c)

            # split back to per-modality
            widths = ([U_hat_hd[k].shape[1] for k in mods_hd] +
                      [U_hat_ld_list[j].shape[1] for j in mods_ld])
            edges = np.cumsum([0] + widths)
            cursor = 0
            for k in mods_hd:
                s, e = edges[cursor], edges[cursor + 1]; cursor += 1
                U_denoised_hd[k] = U_den[:, s:e]
            for j in mods_ld:
                s, e = edges[cursor], edges[cursor + 1]; cursor += 1
                U_denoised_ld[j] = U_den[:, s:e]

        # Assemble features in deterministic order
        parts = [U_denoised_hd[k] for k in sorted(U_denoised_hd.keys())]
        parts += [U_denoised_ld[j] for j in sorted(U_denoised_ld.keys())]
        U_all = np.hstack(parts) if parts else None
        if U_all is None:
            raise RuntimeError("No denoised features assembled for supervised head.")

        if self.task == "regression":
            if self.relation == "linear":
                beta = np.linalg.pinv(U_all) @ self.y_train
                self.amp_results["beta_hat"] = beta
            else:
                models, y_pred = train_nonlinear_regressor(self, X_hd, X_ld, self.y_train)
                self.amp_results["cluster_models_nonlinear"] = models
                self.amp_results["y_pred_nonlinear"] = y_pred
            return

        # classification
        if self._label_encoder is None:
            if not np.issubdtype(np.array(self.y_train).dtype, np.integer):
                self._label_encoder = LabelEncoder()
                y_cls = self._label_encoder.fit_transform(self.y_train)
                self.classes_ = self._label_encoder.classes_
                self.num_classes = len(self.classes_)
            else:
                y_cls = np.asarray(self.y_train, dtype=int)
                self.num_classes = int(np.max(y_cls) + 1)
                self.classes_ = np.arange(self.num_classes)
        else:
            y_cls = self._label_encoder.transform(self.y_train)

        if self.classifier_type == "linear":
            clf = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=2000)
            clf.fit(U_all, y_cls)
            self.amp_results["classifier"] = clf
        else:
            models, y_pred, y_proba = train_nonlinear_classifier(self, X_hd, X_ld, y_cls, self.num_classes)
            self.amp_results["cluster_models_classifier"] = models
            self.amp_results["y_pred_cls"] = y_pred
            self.amp_results["y_pred_proba"] = y_proba

# =============================================================================
# Unified Pipeline (HD+LD clustering + AMP)
# =============================================================================

# Prefer canonical helpers if available; otherwise wrapper fallback inside *_hd functions.
try:
    from complete_pipeline import extract_normalized_U as _extract_normalized_U
    from complete_pipeline import extract_normalized_V as _extract_normalized_V
except Exception:
    _extract_normalized_U = None
    _extract_normalized_V = None


def _extract_normalized_U_hd(pca_model_hd, X_list_hd):
    """
    Wrapper around project helper `extract_normalized_U` if present.
    Otherwise, attempts to use attributes on `pca_model_hd.pca_results[k]`.
    """
    if _extract_normalized_U is not None:
        return _extract_normalized_U(pca_model_hd, X_list_hd)

    U_list = []
    for k in range(len(X_list_hd)):
        pr = pca_model_hd.pca_results[k]
        for attr in ["U_norm", "U_normalized", "U"]:
            if hasattr(pr, attr):
                U = getattr(pr, attr)
                # Ensure columns have norm n
                n = U.shape[0]
                U_list.append(U / np.sqrt((U**2).sum(axis=0)) * np.sqrt(n))
                break
        else:
            raise RuntimeError(
                "No extract_normalized_U helper found and could not infer U from pca_results."
            )
    return U_list


def _extract_normalized_V_hd(pca_model_hd, X_list_hd):
    """
    Wrapper around project helper `extract_normalized_V` if present.
    Otherwise, attempts to use attributes on `pca_model_hd.pca_results[k]`.
    """
    if _extract_normalized_V is not None:
        return _extract_normalized_V(pca_model_hd, X_list_hd)

    V_list = []
    for k in range(len(X_list_hd)):
        pr = pca_model_hd.pca_results[k]
        for attr in ["V_norm", "V_normalized", "V"]:
            if hasattr(pr, attr):
                V = getattr(pr, attr)
                p = V.shape[0]
                V_list.append(V / np.sqrt((V**2).sum(axis=0)) * np.sqrt(p))
                break
        else:
            raise RuntimeError(
                "No extract_normalized_V helper found and could not infer V from pca_results."
            )
    return V_list


class MultimodalClusterAllUPipeline(_PipelineBase):
    """
    Full pipeline:
      1) PCA for HD; optional LowDim loadings for LD
      2) Cluster ALL modalities (HD + LD) using normalized U
      3) Build ClusterEmpiricalBayes for U over ALL (HD + LD)
      4) Build ClusterEmpiricalBayes for V over HD only (per modality)
      5) Run AMP and optionally fit a supervised head
    """
    def __init__(self):
        super().__init__()
        self.pca_hd = None
        self.pca_ld = None
        self.cluster_labels_U_all = None  # length m_hd + m_ld
        self.nsupp_ratio = 1.0
        self.num_epoch = 1000
        self.lr = 1e-3
        self.hidden_dim = 256

    # -------------------- STEP 1: PCA (HD) --------------------
    def fit_pca_highdim(self, X_list_hd, K_list_hd, preprocess=False):
        """
        Fit MultiModalityPCA on HD blocks (optionally normalize with diagnostics).

        Parameters
        ----------
        X_list_hd : list[ndarray]
        K_list_hd : list[int]
        preprocess : bool, optional
            If True, apply variance normalization before PCA.

        Returns
        -------
        self
        """
        if preprocess:
            print("Preprocessing HD modalities (normalizing variance)...", flush=True)
            diag = preprocessing.MultiModalityPCADiagnostics()
            X_list_hd = diag.normalize_obs(X_list_hd, K_list_hd)

        print("Fitting PCA for HD modalities...", flush=True)
        self.pca_hd = pca_pack.MultiModalityPCA()
        self.pca_hd.fit(X_list_hd, K_list_hd, plot_residual=False)

        # counts & aliases for downstream utilities
        self.m_hd = len(X_list_hd)
        self.pca_model = self.pca_hd
        return self

    # -------------------- STEP 2: PCA-like (LD) --------------------
    def fit_lowdim(self, A_list_ld=None, top_features=None):
        """
        Fit LowDimModalityLoadings for LD blocks. If None, disables LD path.

        Parameters
        ----------
        A_list_ld : list[ndarray] or None
            LD blocks; if None, LD branch is disabled.
        top_features : int or None
            Optional top-feature selector for LD fitting.

        Returns
        -------
        self
        """
        if A_list_ld is None:
            self.pca_ld = None
            self.m_ld = 0
            self.pca_model_low = None
            return self

        print("Fitting LowDimModalityLoadings for LD modalities...", flush=True)
        ld = preprocessing.LowDimModalityLoadings(top_features=top_features)
        ld.fit(A_list_ld)
        self.pca_ld = ld
        self.m_ld = len(A_list_ld)
        self.pca_model_low = self.pca_ld
        return self

    # -------------------- STEP 3: Cluster ALL (U) --------------------
    def cluster_all_modalities(self, X_list_hd, method="hss", num_clusters=None, threshold=None):
        """
        Cluster modalities using normalized U across HD+LD.

        Returns
        -------
        np.ndarray (m_hd + m_ld,)
            Cluster labels (LD appended after HD).
        """
        if self.pca_hd is None:
            raise RuntimeError("Call fit_pca_highdim first.")

        U_norm_hd = _extract_normalized_U_hd(self.pca_hd, X_list_hd)

        U_norm_ld = []
        if self.pca_ld is not None:
            for j in self.pca_ld.pca_results.keys():
                U_ld = self.pca_ld.pca_results[j].X  # LD 'U' representations
                U_norm_ld.append(U_ld)

        U_all = U_norm_hd + U_norm_ld
        m_hd = len(U_norm_hd)
        m_ld = len(U_norm_ld)

        if len(U_all) == 0:
            raise ValueError("No modalities found to cluster.")

        print("Clustering modalities (HD + LD) ...", flush=True)
        from hierarchical_clustering_modalities import ModalityClusterer
        cl = ModalityClusterer(U_all)
        _ = cl.compute_similarity_matrix(method, epsilon=0.1, sigma=1.0)
        labels = np.asarray(cl.cluster_modalities(method, num_clusters=num_clusters, threshold=threshold))

        if labels.shape[0] != (m_hd + m_ld):
            raise ValueError(
                f"cluster_labels_U length mismatch: got {labels.shape[0]}, expected {m_hd + m_ld}"
            )

        self.cluster_labels_U_all = labels
        print(f"Cluster labels (HD first, then LD): {labels}", flush=True)
        return labels

    # -------------------- STEP 4: Build EB models --------------------
    def build_cluster_models(self, X_list_hd, print_priors=True):
        """
        Build ClusterEmpiricalBayes models:
          - U model over HD+LD, using `self.cluster_labels_U_all`
          - V model over HD only, per-modality

        Returns
        -------
        self
        """
        if self.pca_hd is None:
            raise RuntimeError("PCA (HD) must be done first.")
        if self.cluster_labels_U_all is None:
            raise RuntimeError("Run cluster_all_modalities first.")

        m_hd = len(X_list_hd)
        m_ld = len(self.pca_ld.pca_results) if self.pca_ld is not None else 0

        # U over ALL
        U_norm_hd = _extract_normalized_U_hd(self.pca_hd, X_list_hd)
        M_u_hd = [np.diag(self.pca_hd.pca_results[k].sample_aligns) for k in range(m_hd)]
        S_u_hd = [np.diag(1 - self.pca_hd.pca_results[k].sample_aligns**2) for k in range(m_hd)]

        U_norm_ld, M_u_ld, S_u_ld = [], [], []
        if self.pca_ld is not None:
            for j in self.pca_ld.pca_results.keys():
                pr_ld = self.pca_ld.pca_results[j]
                U_ld = pr_ld.X
                sa = pr_ld.sample_aligns
                U_norm_ld.append(U_ld)
                if sa.ndim == 1:
                    M_u_ld.append(np.diag(sa))
                    L = sa.shape[0]
                else:
                    M_u_ld.append(sa)
                    L = sa.shape[0]
                S_u_ld.append(np.eye(L))  # LD S = I

        U_all = U_norm_hd + U_norm_ld
        M_all = M_u_hd + M_u_ld
        S_all = S_u_hd + S_u_ld

        print("Fitting cluster-wise EB model for U (HD + LD) ...", flush=True)
        self.cluster_model_u = emp_bayes.ClusterEmpiricalBayes(U_all, M_all, S_all, self.cluster_labels_U_all)
        self.cluster_model_u.estimate_cluster_priors(nsupp_ratio=self.nsupp_ratio)

        if print_priors and getattr(self.cluster_model_u, "cluster_priors", None):
            for c, (Z, pi) in self.cluster_model_u.cluster_priors.items():
                print(f"\n=== cluster_model_u : Cluster {c} ===", flush=True)
                print(f"Z shape: {Z.shape} | pi len: {len(pi)} | sum(pi)={pi.sum():.6f}", flush=True)
                print("Z (first 5 rows):\n", Z[:5], flush=True)
                print("pi (first 10):\n", pi[:10], flush=True)

        # V over HD only
        V_norm_hd = _extract_normalized_V_hd(self.pca_hd, X_list_hd)
        M_v_hd = [np.diag(self.pca_hd.pca_results[k].feature_aligns) for k in range(m_hd)]
        S_v_hd = [np.diag(1 - self.pca_hd.pca_results[k].feature_aligns**2) for k in range(m_hd)]
        labels_V = np.arange(m_hd)

        print("Fitting per-modality EB model for V (HD only) ...", flush=True)
        self.cluster_model_v = emp_bayes.ClusterEmpiricalBayes(V_norm_hd, M_v_hd, S_v_hd, labels_V)
        self.cluster_model_v.estimate_cluster_priors(nsupp_ratio=self.nsupp_ratio)

        if print_priors and getattr(self.cluster_model_v, "cluster_priors", None):
            for c, (Z, pi) in self.cluster_model_v.cluster_priors.items():
                print(f"\n=== cluster_model_v : Cluster {c} ===", flush=True)
                print(f"Z shape: {Z.shape} | pi len: {len(pi)} | sum(pi)={pi.sum():.6f}", flush=True)
                print("Z (first 5 rows):\n", Z[:5], flush=True)
                print("pi (first 10):\n", pi[:10], flush=True)

        # keep aliases in sync
        self.pca_model = self.pca_hd
        self.pca_model_low = self.pca_ld
        return self

    # -------------------- STEP 5: Run AMP --------------------
    def run_amp(self, X_list_hd, amp_iters=20, muteu=False, mutev=False):
        """
        Run the AMP routine that consumes:
          - pca_model_hd
          - cluster_model_u (HD+LD)
          - cluster_model_v (HD-only)
          - pca_model_ld (optional)

        Also trains the supervised head if `self.y_train` is set.
        """
        if self.pca_hd is None or self.cluster_model_u is None or self.cluster_model_v is None:
            raise RuntimeError("PCA and cluster models must be prepared before AMP.")

        print("Running AMP denoising (HD + LD) ...", flush=True)
        self.amp_results = amp.ebamp_cluster_U_all_modalities(
            pca_model_hd=self.pca_hd,
            cluster_model_u=self.cluster_model_u,
            cluster_model_v=self.cluster_model_v,
            pca_model_ld=self.pca_ld,
            amp_iters=amp_iters,
            muteu=muteu,
            mutev=mutev,
        )
        self.amp_results["cluster_model_u"] = self.cluster_model_u

        # Supervised head now receives BOTH lists
        if self.y_train is not None:
            print("Training supervised head (HD + LD) ...", flush=True)
            X_list_ld = None if self.pca_ld is None else [p.X for p in self.pca_ld.pca_results.values()]
            self._post_amp_supervised(X_list_hd, X_list_ld)
        return self.amp_results

# =============================================================================
# Prediction utilities (HD+LD)
# =============================================================================
def predict_from_test_data_all(pipeline, X_test_hd, X_test_ld=None):
    """
    REGRESSION prediction using HD+LD (to match training).

    Returns
    -------
    (dict, dict, np.ndarray or None)
        - U_denoised_dict_hd : dict for HD
        - U_denoised_dict_ld : dict for LD (indices 0..m_ld-1)
        - y_pred (linear) or y_pred_nonlinear (nonlinear); None if head not present
    """
    if pipeline.amp_results is None:
        raise RuntimeError("Run pipeline.denoise_amp(...) first.")
    if pipeline.task != "regression":
        raise RuntimeError("Pipeline task is not 'regression'.")

    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_model_u = pipeline.amp_results["cluster_model_u"]
    labels_all = cluster_model_u.cluster_labels
    cluster_denoisers = cluster_model_u.cluster_denoisers

    m_hd = pipeline.m_hd
    m_ld = pipeline.m_ld
    n_train = list(pipeline.pca_model.pca_results.values())[0].U.shape[0]

    # U^hat for test
    U_hat_hd = _reconstruct_Uhat_from_VD(X_test_hd, V_dict, D_dict, n_train)
    U_hat_ld_list = _transform_lowdim_to_Uhat(getattr(pipeline, "pca_model_low", None), X_test_ld)

    # per-cluster denoising (HD+LD)
    U_denoised_hd, U_denoised_ld = {}, {}
    for cid in np.unique(labels_all):
        mods_hd = [k for k in range(m_hd) if labels_all[k] == cid]
        mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == cid]
        if not mods_hd and not mods_ld: 
            continue
        U_parts = []
        if mods_hd: U_parts += [U_hat_hd[k] for k in mods_hd]
        if mods_ld: U_parts += [U_hat_ld_list[j] for j in mods_ld]
        U_concat = np.hstack(U_parts)

        # M,S
        M_blocks, S_blocks = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k = V_dict[k]
            D_k = D_dict[k]
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
            S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
        for j in mods_ld:
            L = pipeline.pca_model_low.pca_results[j].sample_aligns
            M_blocks.append(np.diag(L) if L.ndim == 1 else L)
            S_blocks.append(np.eye(L.shape[0]))

        M_c = block_diag(*M_blocks) if M_blocks else np.zeros((0, 0))
        S_c = block_diag(*S_blocks) if S_blocks else np.zeros((0, 0))
        U_den = cluster_denoisers[cid]["denoise"](U_concat, M_c, S_c)

        widths = ([U_hat_hd[k].shape[1] for k in mods_hd] +
                  [U_hat_ld_list[j].shape[1] for j in mods_ld])
        edges = np.cumsum([0] + widths)
        cursor = 0
        for k in mods_hd:
            s, e = edges[cursor], edges[cursor + 1]; cursor += 1
            U_denoised_hd[k] = U_den[:, s:e]
        for j in mods_ld:
            s, e = edges[cursor], edges[cursor + 1]; cursor += 1
            U_denoised_ld[j] = U_den[:, s:e]

    # Predict
    if pipeline.relation == "linear" and ("beta_hat" in pipeline.amp_results):
        U_all = np.hstack([U_denoised_hd[k] for k in sorted(U_denoised_hd)] +
                          [U_denoised_ld[j] for j in sorted(U_denoised_ld)])
        y_pred = U_all @ pipeline.amp_results["beta_hat"]
        return U_denoised_hd, U_denoised_ld, y_pred

    if pipeline.relation == "non-linear" and ("cluster_models_nonlinear" in pipeline.amp_results):
        cluster_models = pipeline.amp_results["cluster_models_nonlinear"]
        cluster_priors = cluster_model_u.cluster_priors
        n_test = X_test_hd[0].shape[0]
        y_sum = torch.zeros((n_test, 1), dtype=torch.float32)
        for cid in np.unique(labels_all):
            mods_hd = [k for k in range(m_hd) if labels_all[k] == cid]
            mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == cid]
            if not mods_hd and not mods_ld: continue
            Uc = np.hstack(
                ([U_hat_hd[k] for k in mods_hd] if mods_hd else []) +
                ([U_hat_ld_list[j] for j in mods_ld] if mods_ld else [])
            )
            M_blocks, S_blocks = [], []
            for k in mods_hd:
                M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
                V_k = V_dict[k]
                D_k = D_dict[k]
                D_inv = np.linalg.inv(D_k)
                Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
                S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
            for j in mods_ld:
                L = pipeline.pca_model_low.pca_results[j].sample_aligns
                M_blocks.append(np.diag(L) if L.ndim == 1 else L)
                S_blocks.append(np.eye(L.shape[0]))
            M_c = block_diag(*M_blocks)
            S_c = block_diag(*S_blocks)

            Zc, pic = cluster_priors[cid]
            P_test = emp_bayes._get_P(Uc, Zc, M_c, np.linalg.pinv(S_c), pic)
            with torch.no_grad():
                fZ = cluster_models[cid](torch.tensor(Zc, dtype=torch.float32))
            y_sum += torch.tensor(P_test, dtype=torch.float32) @ fZ
        return U_denoised_hd, U_denoised_ld, y_sum.numpy().flatten()

    return U_denoised_hd, U_denoised_ld, None


def predict_celltypes_from_test_data_all(pipeline, X_test_hd, X_test_ld=None):
    """
    CLASSIFICATION prediction using HD+LD (to match training).

    Returns
    -------
    (dict, dict, np.ndarray, np.ndarray)
        - U_denoised_dict_hd, U_denoised_dict_ld
        - y_pred (mapped back to original labels if encoder used)
        - proba (n_test x C)
    """
    if pipeline.amp_results is None:
        raise RuntimeError("Run pipeline.denoise_amp(...) first.")
    if pipeline.task != "classification":
        raise RuntimeError("Pipeline task is not 'classification'.")

    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_model_u = pipeline.amp_results["cluster_model_u"]
    labels_all = cluster_model_u.cluster_labels
    cluster_denoisers = cluster_model_u.cluster_denoisers

    m_hd = pipeline.m_hd
    m_ld = pipeline.m_ld
    n_train = list(pipeline.pca_model.pca_results.values())[0].U.shape[0]

    U_hat_hd = _reconstruct_Uhat_from_VD(X_test_hd, V_dict, D_dict, n_train)
    U_hat_ld_list = _transform_lowdim_to_Uhat(getattr(pipeline, "pca_model_low", None), X_test_ld)

    # Denoise HD+LD per cluster
    U_denoised_hd, U_denoised_ld = {}, {}
    for cid in np.unique(labels_all):
        mods_hd = [k for k in range(m_hd) if labels_all[k] == cid]
        mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == cid]
        if not mods_hd and not mods_ld: continue
        U_parts = []
        if mods_hd: U_parts += [U_hat_hd[k] for k in mods_hd]
        if mods_ld: U_parts += [U_hat_ld_list[j] for j in mods_ld]
        U_concat = np.hstack(U_parts)

        M_blocks, S_blocks = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k = V_dict[k]
            D_k = D_dict[k]
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
            S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
        for j in mods_ld:
            L = pipeline.pca_model_low.pca_results[j].sample_aligns
            M_blocks.append(np.diag(L) if L.ndim == 1 else L)
            S_blocks.append(np.eye(L.shape[0]))

        M_c = block_diag(*M_blocks) if M_blocks else np.zeros((0, 0))
        S_c = block_diag(*S_blocks) if S_blocks else np.zeros((0, 0))
        U_den = cluster_denoisers[cid]["denoise"](U_concat, M_c, S_c)

        widths = ([U_hat_hd[k].shape[1] for k in mods_hd] +
                  [U_hat_ld_list[j].shape[1] for j in mods_ld])
        edges = np.cumsum([0] + widths)
        cursor = 0
        for k in mods_hd:
            s, e = edges[cursor], edges[cursor+1]; cursor += 1
            U_denoised_hd[k] = U_den[:, s:e]
        for j in mods_ld:
            s, e = edges[cursor], edges[cursor+1]; cursor += 1
            U_denoised_ld[j] = U_den[:, s:e]

    # Predict
    if pipeline.classifier_type == "linear":
        clf = pipeline.amp_results.get("classifier", None)
        if clf is None:
            raise RuntimeError("No linear classifier attached to amp_results.")
        U_all = np.hstack([U_denoised_hd[k] for k in sorted(U_denoised_hd)] +
                          [U_denoised_ld[j] for j in sorted(U_denoised_ld)])
        proba = clf.predict_proba(U_all)
        y_idx = clf.predict(U_all)
        y_pred = pipeline._label_encoder.inverse_transform(y_idx) if pipeline._label_encoder is not None else y_idx
        return U_denoised_hd, U_denoised_ld, y_pred, proba

    # nonlinear (mixture experts over clusters) using HD+LD
    if "cluster_models_classifier" not in pipeline.amp_results:
        raise RuntimeError("No nonlinear classifier models found in amp_results.")
    cluster_models = pipeline.amp_results["cluster_models_classifier"]
    cluster_priors = cluster_model_u.cluster_priors

    probs_sum = None
    for cid in np.unique(labels_all):
        mods_hd = [k for k in range(m_hd) if labels_all[k] == cid]
        mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == cid]
        if not mods_hd and not mods_ld: continue

        Uc = np.hstack(
            ([U_hat_hd[k] for k in mods_hd] if mods_hd else []) +
            ([U_hat_ld_list[j] for j in mods_ld] if mods_ld else [])
        )

        # Build M,S to compute P_test
        M_blocks, S_blocks = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k = V_dict[k]
            D_k = D_dict[k]
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
            S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
        for j in mods_ld:
            L = pipeline.pca_model_low.pca_results[j].sample_aligns
            M_blocks.append(np.diag(L) if L.ndim == 1 else L)
            S_blocks.append(np.eye(L.shape[0]))

        M_c = block_diag(*M_blocks)
        S_c = block_diag(*S_blocks)

        Zc, pic = cluster_priors[cid]
        P_test = emp_bayes._get_P(Uc, Zc, M_c, np.linalg.pinv(S_c), pic)

        with torch.no_grad():
            logits = cluster_models[cid](torch.tensor(Zc, dtype=torch.float32))
            probs = F.softmax(logits, dim=1)
            mix = torch.tensor(P_test, dtype=torch.float32) @ probs
        probs_sum = mix if probs_sum is None else probs_sum + mix

    probs_sum = probs_sum / (probs_sum.sum(dim=1, keepdims=True) + 1e-8)
    y_idx = probs_sum.argmax(dim=1).cpu().numpy()
    proba = probs_sum.cpu().numpy()
    y_pred = pipeline._label_encoder.inverse_transform(y_idx) if pipeline._label_encoder is not None else y_idx
    return U_denoised_hd, U_denoised_ld, y_pred, proba
