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
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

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
def _sharpen_rows(P: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha == 1.0:
        return P
    Q = P.clamp_min(1e-12).pow(alpha)
    return Q / (Q.sum(dim=1, keepdims=True) + 1e-12)

def _softmax_temperature_np(logits: np.ndarray, tau: float) -> np.ndarray:
    # not used by RFs; here for parity if needed
    L = logits / max(tau, 1e-12)
    L -= L.max(axis=1, keepdims=True)
    P = np.exp(L); P /= P.sum(axis=1, keepdims=True) + 1e-12
    return P

def _temp_scale_probs(P: np.ndarray, T: float) -> np.ndarray:
    if T == 1.0:
        return P
    Q = np.power(np.clip(P, 1e-12, 1), 1.0 / T)
    Q /= Q.sum(axis=1, keepdims=True) + 1e-12
    return Q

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

def train_rf_regressor(
    pipeline, X_hd, X_ld, y,
    *,
    n_estimators: int = 600,
    max_depth=None,
    min_samples_leaf: int = 1,
    max_features="auto",       # or "sqrt"
    p_sharpen_alpha: float = 1.0,
    calibrate_T: float = 1.0,  # kept for API symmetry (unused here)
    seed: int = 42,
    verbose: bool = True,
):
    """
    Cluster-wise RandomForest regressors f_c(Z_c) mixed via P_c to predict y.
    Mirrors the neural regressor interface but trains each RF in one shot.
    """
    rng = np.random.RandomState(seed)

    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_u = pipeline.cluster_model_u
    labels_all = cluster_u.cluster_labels
    priors = cluster_u.cluster_priors
    n_train = X_hd[0].shape[0]
    m_hd = len(X_hd)
    m_ld = len(X_ld) if X_ld is not None else 0

    # Reconstruct embeddings (same as your NN version)
    U_hat_hd = _reconstruct_Uhat_from_VD(X_hd, V_dict, D_dict, n_train)
    U_hat_ld_list = _transform_lowdim_to_Uhat(getattr(pipeline, "pca_model_low", None), X_ld)

    M_ld_list = []
    if m_ld:
        for j in range(m_ld):
            L = pipeline.pca_model_low.pca_results[j].sample_aligns
            M_ld_list.append(np.diag(L) if L.ndim == 1 else L)

    # Build cluster inputs (Z_c, P_c)
    cluster_inputs = {}
    for c in np.unique(labels_all):
        mods_hd = [k for k in range(m_hd) if labels_all[k] == c]
        mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == c]
        parts = []
        if mods_hd: parts.extend([U_hat_hd[k] for k in mods_hd])
        if mods_ld: parts.extend([U_hat_ld_list[j] for j in mods_ld])
        if not parts:
            continue
        Uc = np.hstack(parts)

        M_blocks, S_blocks = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k, D_k = V_dict[k], D_dict[k]
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
            S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
        for j in mods_ld:
            M_blocks.append(M_ld_list[j])
            S_blocks.append(np.eye(M_ld_list[j].shape[0]))

        M_cluster = block_diag(*M_blocks) if M_blocks else np.zeros((0, 0))
        S_cluster = block_diag(*S_blocks) if S_blocks else np.zeros((0, 0))

        Zc, pic = priors[c]
        P = emp_bayes._get_P(Uc, Zc, M_cluster, np.linalg.pinv(S_cluster), pic)
        cluster_inputs[c] = {
            "P": torch.tensor(P, dtype=torch.float32),
            "Z": np.asarray(Zc, dtype=np.float32),
        }

    y = np.asarray(y, dtype=np.float32).reshape(-1)

    # ---- Train one RF per cluster
    cluster_models = {}
    preds_sum = np.zeros_like(y, dtype=np.float64)

    for c, inp in cluster_inputs.items():
        Z = inp["Z"]
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=seed + int(c),
            n_jobs=-1,
        )
        rf.fit(Z, y)
        fZ = rf.predict(Z).astype(np.float64)            # (n,)
        P_c = _sharpen_rows(inp["P"], p_sharpen_alpha)   # torch (n,n)
        fZ_t = torch.from_numpy(fZ.astype(np.float32)).to(dtype=P_c.dtype, device=P_c.device)
        preds_sum += (P_c @ fZ_t.view(-1,1)).squeeze(1).cpu().numpy()
        cluster_models[c] = rf

    pipeline.cluster_models_nonlinear = cluster_models
    pipeline.y_pred_nonlinear = preds_sum.astype(np.float32)
    if verbose:
        mse = float(np.mean((preds_sum - y) ** 2))
        print(f"[RFReg-HD+LD] train MSE: {mse:.4f}")
    return cluster_models, pipeline.y_pred_nonlinear

def train_rf_classifier(
    pipeline, X_hd, X_ld, y_cls, num_classes,
    *,
    n_estimators: int = 800,
    max_depth=None,
    min_samples_leaf: int = 1,
    max_features="sqrt",
    class_weight_mode: str = "balanced",   # None | "inv_freq" | "balanced"
    p_sharpen_alpha: float = 1.5,
    calibrate_T: float = 1.0,              # simple temperature scaling in prob space
    seed: int = 42,
    verbose: bool = True,
):
    """
    Cluster-wise RandomForest classifiers f_c(Z_c) producing class probabilities,
    mixed via P_c and optionally temperature-scaled.
    """
    y_cls = np.asarray(y_cls, dtype=int)
    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_u = pipeline.cluster_model_u
    labels_all = cluster_u.cluster_labels
    priors = cluster_u.cluster_priors
    n_train = X_hd[0].shape[0]
    m_hd = len(X_hd); m_ld = len(X_ld) if X_ld is not None else 0

    # Embeddings
    U_hat_hd = _reconstruct_Uhat_from_VD(X_hd, V_dict, D_dict, n_train)
    U_hat_ld_list = _transform_lowdim_to_Uhat(getattr(pipeline, "pca_model_low", None), X_ld)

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
        parts = []
        if mods_hd: parts.extend([U_hat_hd[k] for k in mods_hd])
        if mods_ld: parts.extend([U_hat_ld_list[j] for j in mods_ld])
        if not parts:
            continue
        Uc = np.hstack(parts)

        M_blocks, S_blocks = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k, D_k = V_dict[k], D_dict[k]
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
                             "Z": np.asarray(Zc, dtype=np.float32)}

    # class weights
    cw = None
    if class_weight_mode in ("balanced", "inv_freq"):
        if class_weight_mode == "balanced":
            cw = "balanced"   # use sklearn's built-in
        else:
            # inverse frequency as explicit dict
            classes = np.arange(num_classes)
            freqs = np.bincount(y_cls, minlength=num_classes).astype(float)
            inv = (1.0 / np.clip(freqs, 1, None))
            inv *= num_classes / inv.sum()
            cw = {int(k): float(v) for k, v in enumerate(inv)}

    # ---- Train one RF per cluster
    cluster_models = {}
    probs_sum = None
    for c, inp in cluster_inputs.items():
        Z = inp["Z"]
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            class_weight=cw,
            random_state=seed + int(c),
            n_jobs=-1,
        )
        rf.fit(Z, y_cls)
        P_c = _sharpen_rows(inp["P"], p_sharpen_alpha)            # torch (n,n)
        pc = rf.predict_proba(Z)                                   # (n, K_c) but sklearn ensures full K if all seen
        # ensure (n, num_classes)
        if pc.shape[1] != num_classes:
            # align columns
            full = np.zeros((pc.shape[0], num_classes), dtype=np.float64)
            seen = rf.classes_.astype(int)
            full[:, seen] = pc
            pc = full
        pc_t = torch.from_numpy(pc.astype(np.float32)).to(dtype=P_c.dtype, device=P_c.device)
        mix = (P_c @ pc_t).cpu().numpy()                 # (n, K)
        probs_sum = mix if probs_sum is None else (probs_sum + mix)

        cluster_models[c] = rf

    # normalize across classes and (optional) temperature scaling
    probs_sum = probs_sum / (probs_sum.sum(axis=1, keepdims=True) + 1e-12)
    probs_sum = _temp_scale_probs(probs_sum, calibrate_T)

    y_pred = probs_sum.argmax(axis=1)
    pipeline.cluster_models_classifier = cluster_models
    pipeline.y_pred_cls = y_pred
    pipeline.y_pred_proba = probs_sum

    if verbose:
        acc = float((y_pred == y_cls).mean())
        print(f"[RFCls-HD+LD] train Acc: {acc:.4f}")
    return cluster_models, y_pred, probs_sum


class _PipelineBase:
    """Base class holding common state and the post-AMP supervised training hook.

    Supports:
      - Regression:      "linear" | "rf"
      - Classification:  "linear" | "rf"
    """
    def __init__(self):
        self.pca_model = None
        self.pca_model_low = None
        self.cluster_model_u = None
        self.cluster_model_v = None
        self.amp_results = None
        self.y_train = None
        self.task = "regression"          # or "classification"
        self.relation = "linear"          # "linear" or "rf"
        self.classifier_type = "linear"   # "linear" or "rf"
        self._label_encoder = None
        self.num_classes = None
        self.classes_ = None
        self.m_hd = None
        self.m_ld = None

    def _post_amp_supervised(self, X_hd, X_ld=None):
        """
        After AMP, denoise per-cluster U (HD+LD) and fit a supervised head.

        - Regression:
            "linear" -> OLS on concatenated denoised factors
            "rf"     -> Random-Forest mixture of experts
        - Classification:
            "linear" -> multinomial logistic regression
            "rf"     -> Random-Forest mixture of experts

        Populates `self.amp_results` with fitted heads/predictions.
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

        # ----------------------
        # Regression branch
        # ----------------------
        if self.task == "regression":
            rel = (self.relation or "linear").lower()
            if rel == "linear":
                beta = np.linalg.pinv(U_all) @ self.y_train
                self.amp_results["beta_hat"] = beta
                return
            elif rel == "rf":
                models, y_pred = train_rf_regressor(self, X_hd, X_ld, self.y_train)
                self.amp_results["cluster_models_rf_regressor"] = models
                self.amp_results["y_pred_rf"] = y_pred
                return
            else:
                raise ValueError(f"Unknown regression relation: {self.relation!r}")

        # ----------------------
        # Classification branch
        # ----------------------
        # Prepare integer labels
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

        ctype = (self.classifier_type or "linear").lower()
        if ctype == "linear":
            clf = LogisticRegression(
                multi_class="multinomial", solver="lbfgs", max_iter=2000
            )
            clf.fit(U_all, y_cls)
            self.amp_results["classifier"] = clf
        elif ctype == "rf":
            models, y_pred, y_proba = train_rf_classifier(
                self, X_hd, X_ld, y_cls, self.num_classes
            )
            self.amp_results["cluster_models_rf_classifier"] = models
            self.amp_results["y_pred_cls"] = y_pred
            self.amp_results["y_pred_proba"] = y_proba
        else:
            raise ValueError(f"Unknown classifier_type: {self.classifier_type!r}")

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
        - y_pred (linear or rf); None if head not present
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
            V_k = V_dict[k]; D_k = D_dict[k]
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

    # ----- Predict
    # Linear head
    if pipeline.relation == "linear" and ("beta_hat" in pipeline.amp_results):
        U_all = np.hstack([U_denoised_hd[k] for k in sorted(U_denoised_hd)] +
                          [U_denoised_ld[j] for j in sorted(U_denoised_ld)])
        y_pred = U_all @ pipeline.amp_results["beta_hat"]
        return U_denoised_hd, U_denoised_ld, y_pred

    # RF mixture-of-experts head
    if pipeline.relation == "rf" and ("cluster_models_rf_regressor" in pipeline.amp_results):
        cluster_models = pipeline.amp_results["cluster_models_rf_regressor"]
        cluster_priors = cluster_model_u.cluster_priors

        n_test = X_test_hd[0].shape[0]
        y_sum = np.zeros((n_test,), dtype=np.float64)

        for cid in np.unique(labels_all):
            mods_hd = [k for k in range(m_hd) if labels_all[k] == cid]
            mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == cid]
            if not mods_hd and not mods_ld:
                continue

            # Build Uc (test) and P_test
            Uc = np.hstack(
                ([U_hat_hd[k] for k in mods_hd] if mods_hd else []) +
                ([U_hat_ld_list[j] for j in mods_ld] if mods_ld else [])
            )
            M_blocks, S_blocks = [], []
            for k in mods_hd:
                M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
                V_k = V_dict[k]; D_k = D_dict[k]
                D_inv = np.linalg.inv(D_k)
                Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
                S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
            for j in mods_ld:
                L = pipeline.pca_model_low.pca_results[j].sample_aligns
                M_blocks.append(np.diag(L) if L.ndim == 1 else L)
                S_blocks.append(np.eye(L.shape[0]))

            M_c = block_diag(*M_blocks) if M_blocks else np.zeros((0, 0))
            S_c = block_diag(*S_blocks) if S_blocks else np.zeros((0, 0))

            Zc, pic = cluster_priors[cid]
            P_test = emp_bayes._get_P(Uc, Zc, M_c, np.linalg.pinv(S_c), pic)

            # f_c(Zc) from RF regressor trained on (Zc, y_train)
            rf = cluster_models[cid]
            fZ = rf.predict(Zc).astype(np.float64)                    # shape (n_train_protos,)
            P_t  = torch.tensor(P_test, dtype=torch.float32)
            fZ_t = torch.from_numpy(fZ.astype(np.float32))
            y_sum += (P_t @ fZ_t.view(-1,1)).squeeze(1).cpu().numpy()
            

        return U_denoised_hd, U_denoised_ld, y_sum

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
        if not mods_hd and not mods_ld:
            continue

        U_parts = []
        if mods_hd: U_parts += [U_hat_hd[k] for k in mods_hd]
        if mods_ld: U_parts += [U_hat_ld_list[j] for j in mods_ld]
        U_concat = np.hstack(U_parts)

        M_blocks, S_blocks = [], []
        for k in mods_hd:
            M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
            V_k = V_dict[k]; D_k = D_dict[k]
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

    # ----- Predict
    # Linear multinomial LR head
    if pipeline.classifier_type == "linear":
        clf = pipeline.amp_results.get("classifier", None)
        if clf is None:
            raise RuntimeError("No linear classifier attached to amp_results.")
        U_all = np.hstack([U_denoised_hd[k] for k in sorted(U_denoised_hd)] +
                          [U_denoised_ld[j] for j in sorted(U_denoised_ld)])
        proba = clf.predict_proba(U_all)
        y_idx = clf.predict(U_all)
        y_pred = (pipeline._label_encoder.inverse_transform(y_idx)
                  if pipeline._label_encoder is not None else y_idx)
        return U_denoised_hd, U_denoised_ld, y_pred, proba

    # RF mixture-of-experts head
    if pipeline.classifier_type == "rf":
        if "cluster_models_rf_classifier" not in pipeline.amp_results:
            raise RuntimeError("No RF classifier models found in amp_results.")
        cluster_models = pipeline.amp_results["cluster_models_rf_classifier"]
        cluster_priors = cluster_model_u.cluster_priors
        K = pipeline.num_classes

        probs_sum = None
        for cid in np.unique(labels_all):
            mods_hd = [k for k in range(m_hd) if labels_all[k] == cid]
            mods_ld = [j for j in range(m_ld) if labels_all[m_hd + j] == cid]
            if not mods_hd and not mods_ld:
                continue

            # Build Uc (test) and P_test
            Uc = np.hstack(
                ([U_hat_hd[k] for k in mods_hd] if mods_hd else []) +
                ([U_hat_ld_list[j] for j in mods_ld] if mods_ld else [])
            )

            M_blocks, S_blocks = [], []
            for k in mods_hd:
                M_blocks.append(np.eye(U_hat_hd[k].shape[1]))
                V_k = V_dict[k]; D_k = D_dict[k]
                D_inv = np.linalg.inv(D_k)
                Sigma_k = (1.0 / n_train) * (V_k.T @ V_k)
                S_blocks.append(D_inv @ np.linalg.pinv(Sigma_k) @ D_inv)
            for j in mods_ld:
                L = pipeline.pca_model_low.pca_results[j].sample_aligns
                M_blocks.append(np.diag(L) if L.ndim == 1 else L)
                S_blocks.append(np.eye(L.shape[0]))

            M_c = block_diag(*M_blocks) if M_blocks else np.zeros((0, 0))
            S_c = block_diag(*S_blocks) if S_blocks else np.zeros((0, 0))

            Zc, pic = cluster_priors[cid]
            P_test = emp_bayes._get_P(Uc, Zc, M_c, np.linalg.pinv(S_c), pic)   # (n_test, n_protos)

            # f_c(Zc): RF predict_proba on the prototypes Zc
            rf = cluster_models[cid]
            pc = rf.predict_proba(Zc)                                          # (n_protos, K_seen)

            # align to full K classes if RF didn't see all classes
            if pc.shape[1] != K:
                full = np.zeros((pc.shape[0], K), dtype=np.float64)
                seen = rf.classes_.astype(int)
                full[:, seen] = pc
                pc = full

            P_t  = torch.tensor(P_test, dtype=torch.float32)
            pc_t = torch.from_numpy(pc.astype(np.float32))
            mix = (P_t @ pc_t).cpu().numpy()         # (n_test, K)
            probs_sum = mix if probs_sum is None else (probs_sum + mix)

        probs_sum = probs_sum / (probs_sum.sum(axis=1, keepdims=True) + 1e-12)
        y_idx = probs_sum.argmax(axis=1)
        y_pred = (pipeline._label_encoder.inverse_transform(y_idx)
                  if pipeline._label_encoder is not None else y_idx)
        return U_denoised_hd, U_denoised_ld, y_pred, probs_sum

    raise RuntimeError(f"Unknown classifier_type: {pipeline.classifier_type!r}")