import numpy as np
import importlib
from scipy.linalg import block_diag
import torch
import torch.nn as nn
from numpy.linalg import slogdet, inv
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky

# Dynamically import required modules
pca_pack = importlib.import_module("pca_pack")
emp_bayes = importlib.import_module("emp_bayes")
amp = importlib.import_module("amp")
preprocessing = importlib.import_module("preprocessing")
clusterer = importlib.import_module("preprocessing")

from emp_bayes import ClusterParametricEBPipeline

def extract_normalized_U(pca_model, X_list):
    """
    Extracts and normalizes the left singular vectors (U) for each modality
    from a fitted MultiModalityPCA object.

    Parameters
    ----------
    pca_model : MultiModalityPCA
        Fitted PCA model containing PCA results.
    X_list : list of ndarray
        List of original modality matrices.

    Returns
    -------
    normalized_U_list : list of ndarray
        List of normalized U_k matrices for each modality.
    """
    normalized_U_list = []
    for k in range(len(X_list)):
        U_k = pca_model.pca_results[k].U
        n = U_k.shape[0]
        U_k_normalized = U_k / np.sqrt((U_k**2).sum(axis=0)) * np.sqrt(n)
        normalized_U_list.append(U_k_normalized)
    return normalized_U_list

def extract_normalized_V(pca_model, X_list):
    """
    Extracts and normalizes the right singular vectors (V) for each modality
    from a fitted MultiModalityPCA object.

    Parameters
    ----------
    pca_model : MultiModalityPCA
        Fitted PCA model containing PCA results.
    X_list : list of ndarray
        List of original modality matrices.

    Returns
    -------
    normalized_U_list : list of ndarray
        List of normalized U_k matrices for each modality.
    """
    normalized_V_list = []
    for k in range(len(X_list)):
        V_k = pca_model.pca_results[k].V
        p = V_k.shape[0]
        V_k_normalized = V_k / np.sqrt((V_k**2).sum(axis=0)) * np.sqrt(p)
        normalized_V_list.append(V_k_normalized)
    return normalized_V_list

def _psd_clip(A, floor=1e-10):
    A = 0.5*(A + A.T)
    evals, evecs = np.linalg.eigh(A)
    evals = np.maximum(evals, floor)
    return (evecs * evals) @ evecs.T

def gmm_obs_likelihood_params(mk, Ck, M, S):
    """
    For component k, observed x ~ N(M m_k, S + M C_k M^T).
    Returns mean and covariance in observed space.
    """
    mean_obs = M @ mk
    cov_obs  = _psd_clip(S + M @ Ck @ M.T)
    return mean_obs, cov_obs


# === Nonlinear Regression Modules ===
class TwoLayerNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)

def gmm_responsibilities(X, M, S, m_prior, cov_prior, weights):
    """
    Responsibilities with explicit inverses, matching your style:
      log r_i(k)  log w_k - 0.5[ log|£_k| + (x_i - ¼_k)^T £_k^{-1} (x_i - ¼_k) ]
    where ¼_k = M m_k and £_k = S + M C_k M^T.
    Returns R: (N, K).
    """
    N, d = X.shape
    K = m_prior.shape[0]
    logits = np.zeros((N, K), dtype=np.float64)

    for k in range(K):
        mu_k = M @ m_prior[k]                                 # (d,)
        Sig_k = S + M @ cov_prior[k] @ M.T                    # (d,d)
        sign, logabs = np.linalg.slogdet(Sig_k)               # log|£_k|
        inv_S = np.linalg.inv(Sig_k)
        diff  = X - mu_k
        quad  = np.einsum("ni,ij,nj->n", diff, inv_S, diff)   # (N,)
        logits[:, k] = np.log(weights[k] + 1e-32) - 0.5*(logabs + quad)

    logits -= logits.max(axis=1, keepdims=True)
    W = np.exp(np.clip(logits, -700, 700))
    W /= W.sum(axis=1, keepdims=True)
    return W  # (N, K)

def gmm_linear_gaussian_posterior(X, M, S, m_prior, cov_prior, weights, return_gmms=True):
    """
    LinearGaussian posterior for a GMM prior without inverting C_k or S.

    Model:
      z ~ sum_k w_k N(m_k, C_k),     x | z ~ N(M z, S)

    Per-component conditioning (Schur/Kalman form):
      £_{k|x}   = C_k - C_k M^T (S + M C_k M^T)^{-1} M C_k
      ¼_{k|x_i} = m_k + C_k M^T (S + M C_k M^T)^{-1} (x_i - M m_k)

    Returns
    -------
    R    : (N, K)      responsibilities p(k | x_i)
    MU   : (N, K, d)   posterior means E[z | x_i, k]
    SIG  : (K, d, d)   posterior covariances Cov[z | x, k] (independent of i)
    GMMS : list(GaussianMixture) of length N (only if return_gmms=True)
           Each GMMS[i] encodes p(z | x_i) with weights R[i], means MU[i], covs SIG.
    """
    X = np.asarray(X, dtype=np.float64)          # (N, p)
    M = np.asarray(M, dtype=np.float64)          # (p, d)
    S = np.asarray(S, dtype=np.float64)          # (p, p)

    N, p = X.shape
    K, d = m_prior.shape[0], M.shape[1]

    # --- Responsibilities in observed space (must include -0.5 log|.| term) ---
    R = gmm_responsibilities(X, M, S, m_prior, cov_prior, weights)  # (N, K)

    # --- Posterior means & covariances via Schur/Kalman identities (no inv(Ck), inv(S)) ---
    MU  = np.zeros((N, K, d), dtype=np.float64)
    SIG = np.zeros((K, d, d),   dtype=np.float64)

    for k in range(K):
        m_k   = np.asarray(m_prior[k],   dtype=np.float64)   # (d,)
        C_k   = np.asarray(cov_prior[k], dtype=np.float64)   # (d, d)

        # Observed-space covariance & its inverse (this inverse is unavoidable here)
        Sigma_obs_k     = S + M @ C_k @ M.T                  # (p, p)
        Sigma_obs_k_inv = np.linalg.inv(Sigma_obs_k)         # (p, p)

        # Kalman gain: K_k = C_k M^T (S + M C_k M^T)^{-1}
        K_k = C_k @ M.T @ Sigma_obs_k_inv                    # (d, p)

        # Posterior covariance: £_{k|x}
        SIG[k] = C_k - K_k @ M @ C_k                         # (d, d)

        # Innovation for all samples: v_i = x_i - M m_k
        innovation = X - (M @ m_k)                           # (N, p)

        # Posterior means for all samples: ¼_{k|x_i} = m_k + K_k v_i
        MU[:, k, :] = m_k + innovation @ K_k.T               # (N, d)

    return R, MU, SIG


# If your posterior helper lives elsewhere, import from there:
# from emp_bayes import gmm_linear_gaussian_posterior_nchol

def _build_posterior_gmm(weights, means, covs, random_state=None):
    """
    Build a sklearn GaussianMixture for a *single sample's* posterior p(z | x_i):
      - weights: (K,)
      - means:   (K, d)   [MU[i, :, :]]
      - covs:    (K, d, d)  [SIG shared across i in that cluster]
    We set parameters directly (no fit), and add precisions_cholesky_ so .sample() works.
    """
    gmm = GaussianMixture(n_components=len(weights), covariance_type='full', random_state=random_state)
    gmm.weights_     = np.asarray(weights, dtype=np.float64)
    gmm.means_       = np.asarray(means,   dtype=np.float64)
    gmm.covariances_ = np.asarray(covs,    dtype=np.float64)

    # make sklearn happy if you call .sample() / .score_samples()
    try:
        gmm.precisions_cholesky_ = _compute_precision_cholesky(gmm.covariances_, 'full')
    except Exception:
        # Older/newer sklearn may tuck this helper elsewhere; sampling might still work without it,
        # but score_samples() will fail. For sampling robustness, you can compute your own cholesky
        # and set precisions_cholesky_ here if needed.
        pass

    # Flag as already "converged"; we never call fit()
    gmm.converged_ = True
    return gmm

def train_nonlinear_regressor(
    pipeline,
    X_list: list[np.ndarray],
    y: np.ndarray,
    *,
    epochs: int = 2000,
    lr: float = 1e-3,
    hidden_dim: int = 32,
    mc_samples: int = 8,
    device: str = "cpu",
    seed: int | None = None,
    gmm_posterior_fn=None,  # pass your gmm_linear_gaussian_posterior if not in global scope
):
    """
    Train cluster-specific nets f_¸_c by Monte Carlo using **sklearn posterior GMM samplers**.

    Objective (per sample i):
    minimize
    $$
      \sum_i \big(y_i - \mathbb{E}[\,f_\theta(Z)\mid \hat U_i\,]\big)^2,
    $$
    where the expectation is under the GMM posterior $p(z\mid \hat U_i)$ defined by your EB prior
    and the linearGaussian likelihood.

    Parameters
    ----------
    pipeline : object
        Holds AMP results and cluster EB models: expects
        - pipeline.amp_results["V_denoised"], ["signal_diag_dict"]
        - pipeline.cluster_model_u with .cluster_labels and .cluster_priors or .cluster_models
    X_list : list of (n, p_k)
        Test (or train) matrices per modality, used to reconstruct $\hat U$.
    y : (n,) or (n,1)
        Supervised targets.
    epochs : int
    lr : float
    hidden_dim : int
    mc_samples : int
        Monte Carlo samples per posterior GMM (typical 416).
    device : {"cpu","cuda"}
    seed : int | None
    gmm_posterior_fn : callable or None
        If None, expects `gmm_linear_gaussian_posterior` to be available in scope.

    Returns
    -------
    cluster_models_nonlinear : dict[int -> nn.Module]
    y_pred_nonlinear         : (n,) Monte Carlo posterior expectations of the trained ensemble
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if gmm_posterior_fn is None:
        # Use a globally available symbol if the caller didn't pass one.
        gmm_posterior_fn = gmm_linear_gaussian_posterior

    # --- unpack AMP & clustering
    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_u = pipeline.cluster_model_u
    labels    = cluster_u.cluster_labels

    # --- reconstruct U_hat per modality
    # U_hat_k = X_k A_k (A_k^T A_k)^{-1}, with A_k = (1/n) V_k D_k  (shapes: X_k n×p_k, V_k p_k×r_k, D_k r_k×r_k)
    n = X_list[0].shape[0]
    U_hat: dict[int, np.ndarray] = {}
    for k, X_k in enumerate(X_list):
        V_k = V_dict[k][:, :, -1]                 # (p_k, r_k)
        D_k = D_dict[k]                           # (r_k, r_k)
        A_k = (1.0 / n) * V_k @ D_k               # (p_k, r_k)
        AtA_inv = np.linalg.inv(A_k.T @ A_k)      # (r_k, r_k)
        U_hat[k] = X_k @ A_k @ AtA_inv            # (n, r_k)

    # --- cluster inputs + posterior params (R, MU, SIG)
    cluster_inputs: dict[int, dict[str, np.ndarray | int]] = {}
    for c in np.unique(labels):
        mods = [k for k in range(len(X_list)) if labels[k] == c]
        Uc   = np.hstack([U_hat[k] for k in mods])          # (n, d_c)
        d_c  = Uc.shape[1]

        # Likelihood blocks for cluster (M = I; S = block_diag S_k)
        S_blocks = []
        for k in mods:
            V_k = V_dict[k][:, :, -1]                       # (p_k, r_k)
            D_k = D_dict[k]                                 # (r_k, r_k)
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n) * (V_k.T @ V_k)             # (r_k, r_k)
            S_blocks.append(D_inv @ np.linalg.inv(Sigma_k) @ D_inv)
        S_cluster = block_diag(*S_blocks)                   # (d_c, d_c)

        # Prior (GMM in latent/prior space)
        if hasattr(cluster_u, "cluster_priors") and c in cluster_u.cluster_priors:
            m_prior, cov_prior, weights = cluster_u.cluster_priors[c]["prior"]
        else:
            eb = cluster_u.cluster_models[c]
            m_prior, cov_prior, weights = eb.m_prior, eb.cov_prior, eb.weights

        # Posterior in prior space given Uc and (M=I, S=S_cluster):
        # R: (n, K_c), MU: (n, K_c, d_c), SIG: (K_c, d_c, d_c)
        R, MU, SIG = gmm_posterior_fn(Uc, np.eye(d_c), S_cluster, m_prior, cov_prior, weights)

        cluster_inputs[c] = {"R_np": R, "MU_np": MU, "SIG_np": SIG, "d": d_c}

    # --- define per-cluster models/optimizers
    cluster_models = {c: TwoLayerNN(inp["d"], hidden_dim).to(device) for c, inp in cluster_inputs.items()}
    optimizers     = {c: torch.optim.Adam(model.parameters(), lr=lr) for c, model in cluster_models.items()}
    loss_fn = nn.MSELoss()
    y_tensor = torch.as_tensor(y, dtype=torch.float32, device=device).reshape(-1, 1)

    # --- training loop (no batching): build a posterior GMM per sample, sample, evaluate, average
    for ep in range(epochs):
        for opt in optimizers.values():
            opt.zero_grad()

        E_sum = torch.zeros_like(y_tensor, device=device)  # (n,1)

        for c, inp in cluster_inputs.items():
            model = cluster_models[c]
            R_np   = inp["R_np"]    # (n, K_c)
            MU_np  = inp["MU_np"]   # (n, K_c, d_c)
            SIG_np = inp["SIG_np"]  # (K_c, d_c, d_c)
            d_c    = inp["d"]

            E_c = torch.zeros((n, 1), dtype=torch.float32, device=device)

            for i in range(n):
                gmm_i = _build_posterior_gmm(
                    weights = R_np[i],          # (K_c,)
                    means   = MU_np[i],         # (K_c, d_c)
                    covs    = SIG_np,           # (K_c, d_c, d_c)
                    random_state = None if seed is None else (seed + i)
                )
                Zi, _ = gmm_i.sample(mc_samples)           # (mc_samples, d_c)
                with torch.no_grad():                       # no grad through sampling
                    Zi_t = torch.as_tensor(Zi, dtype=torch.float32, device=device)
                    fi   = model(Zi_t).mean(dim=0, keepdim=True)  # (1,1)
                E_c[i:i+1, :] = fi

            E_sum += E_c

        loss = loss_fn(E_sum, y_tensor)
        loss.backward()
        for opt in optimizers.values():
            opt.step()

        if ep % 100 == 0:
            print(f"[Nonlinear-GMM/sklearn] epoch {ep:4d} | loss {loss.item():.6f}", flush=True)

    # outputs
    pipeline.cluster_models_nonlinear = cluster_models
    pipeline.y_pred_nonlinear = E_sum.detach().cpu().numpy().ravel()
    return pipeline.cluster_models_nonlinear, pipeline.y_pred_nonlinear


# =========================================================
# MultimodalPCAPipeline  (uses provided cluster labels for U)
# =========================================================
class MultimodalPCAPipeline:
    """
    Full pipeline for multimodal PCA denoising using AMP + GMM EB.
    """

    def __init__(self):
        self.pca_model = None
        self.cluster_model_u = None
        self.cluster_model_v = None
        self.amp_results = None
        self.y_train = None
        self.relation = "linear"

    def denoise_amp(self, X_list, K_list, cluster_labels_U,
                    amp_iters=10, muteu=False, mutev=False, preprocess=False):
        if preprocess:
            diagnostic_tool = preprocessing.MultiModalityPCADiagnostics()
            X_preprocessed = diagnostic_tool.normalize_obs(X_list, K_list)

        # PCA
        self.pca_model = pca_pack.MultiModalityPCA()
        if preprocess:
            self.pca_model.fit(X_preprocessed, K_list, plot_residual=False)
        else:
            self.pca_model.fit(X_list, K_list, plot_residual=False)

        # Build normalized PCs
        U_norm = extract_normalized_U(self.pca_model, X_list)
        V_norm = extract_normalized_V(self.pca_model, X_list)

        # M/S for V and U
        M_v = [np.diag(self.pca_model.pca_results[k].feature_aligns) for k in range(len(X_list))]
        S_v = [np.diag(1 - self.pca_model.pca_results[k].feature_aligns**2) for k in range(len(X_list))]
        M_u = [np.diag(self.pca_model.pca_results[k].sample_aligns) for k in range(len(X_list))]
        S_u = [np.diag(1 - self.pca_model.pca_results[k].sample_aligns**2) for k in range(len(X_list))]

        # V: each modality is its own cluster
        cluster_labels_V = np.arange(len(X_list))

        # --- GMM-based EB cluster models ---
        self.cluster_model_u = ClusterParametricEBPipeline(
            covariance_mode='full', choose_comp=False, n_components=5,
            max_iter=500, reg_covar=1e-6, psd_floor=1e-10, random_state=0
        ).fit(U_norm, M_u, S_u, cluster_labels_U)

        self.cluster_model_v = ClusterParametricEBPipeline(
            covariance_mode='full', choose_comp=False, n_components=5,
            max_iter=500, reg_covar=1e-6, psd_floor=1e-10, random_state=0
        ).fit(V_norm, M_v, S_v, cluster_labels_V)

        # AMP
        self.amp_results = amp.ebamp_multimodal(
            self.pca_model, self.cluster_model_v, self.cluster_model_u,
            amp_iters=amp_iters, muteu=muteu, mutev=mutev
        )

        # Optional regression on U_denoised
        if getattr(self, "y_train", None) is not None:
            V_dict = self.amp_results["V_denoised"]
            D_dict = self.amp_results["signal_diag_dict"]
            cluster_labels_u = self.cluster_model_u.cluster_labels
            cluster_denoisers = self.cluster_model_u.cluster_denoisers

            m = len(X_list)
            n = X_list[0].shape[0]
            U_hat = {}

            # raw U from test-time projection
            for k in range(m):
                V_k = V_dict[k][:, :, -1]
                D_k = D_dict[k]
                A_k = (1.0 / n) * V_k @ D_k
                AtA_inv = np.linalg.inv(A_k.T @ A_k)
                U_hat[k] = X_list[k] @ A_k @ AtA_inv

            # cluster denoise
            U_denoised = {}
            for cid in np.unique(cluster_labels_u):
                mods = [k for k in range(m) if cluster_labels_u[k] == cid]
                uden = cluster_denoisers[cid]["denoise"]
                U_concat = np.hstack([U_hat[k] for k in mods])
                M_cluster = np.eye(U_concat.shape[1])
                S_blocks = []
                for k in mods:
                    V_k = V_dict[k][:, :, -1]
                    D_k = D_dict[k]
                    D_inv = np.linalg.inv(D_k)
                    Sigma_k = (1 / n) * (V_k.T @ V_k)
                    Sigma_k_inv = np.linalg.inv(Sigma_k)
                    S_blocks.append(D_inv @ Sigma_k_inv @ D_inv)
                S_cluster = block_diag(*S_blocks)
                Uc_hat = uden(U_concat, M_cluster, S_cluster)

                widths = [U_hat[k].shape[1] for k in mods]
                starts = np.cumsum([0] + widths[:-1])
                for k, s, e in zip(mods, starts, np.cumsum(widths)):
                    U_denoised[k] = Uc_hat[:, s:e]

            if self.relation == "linear":
                U_all = np.hstack([U_denoised[k] for k in sorted(U_denoised.keys())])
                y = self.y_train
                beta_hat = np.linalg.pinv(U_all) @ y
                self.amp_results["beta_hat"] = beta_hat
            elif self.relation == "non-linear":
                # You already have train_nonlinear_regressor() elsewhere.
                models, y_pred = train_nonlinear_regressor(self, X_list, self.y_train)
                self.amp_results["cluster_models_nonlinear"] = models
                self.amp_results["y_pred_nonlinear"] = y_pred

        return self.amp_results


# =======================================================================
# MultimodalPCAPipelineClustering (computes clusters from U automatically)
# =======================================================================
class MultimodalPCAPipelineClustering:
    """
    Same pipeline, but clusters modalities in U automatically.
    """

    def __init__(self):
        self.pca_model = None
        self.cluster_model_u = None
        self.cluster_model_v = None
        self.amp_results = None
        self.y_train = None
        self.relation = "linear"

    def denoise_amp(
        self, X_list, K_list,
        cluster_labels_U=None, compute_clusters=True, num_clusters=None,
        threshold=None, amp_iters=10, muteu=False, mutev=False, preprocess=False, similarity_method="hss"
    ):
        # Preprocess (optional)
        if preprocess:
            diagnostic_tool = preprocessing.MultiModalityPCADiagnostics()
            X_list = diagnostic_tool.normalize_obs(X_list, K_list)

        # PCA
        self.pca_model = pca_pack.MultiModalityPCA()
        self.pca_model.fit(X_list, K_list, plot_residual=False)

        # Build normalized PCs
        U_norm = extract_normalized_U(self.pca_model, X_list)
        V_norm = extract_normalized_V(self.pca_model, X_list)

        # Clustering
        if compute_clusters:
            from hierarchical_clustering_modalities import ModalityClusterer
            clusterer_obj = ModalityClusterer(U_norm)
            _ = clusterer_obj.compute_similarity_matrix(similarity_method, epsilon=0.1, sigma=1.0)
            cluster_labels_U = clusterer_obj.cluster_modalities(
                similarity_method, num_clusters=num_clusters, threshold=threshold
            )
        elif cluster_labels_U is None:
            raise ValueError("Either enable compute_clusters or provide cluster_labels_U.")

        # M/S for V and U
        M_v = [np.diag(p.feature_aligns) for p in self.pca_model.pca_results.values()]
        S_v = [np.diag(1 - p.feature_aligns**2) for p in self.pca_model.pca_results.values()]
        M_u = [np.diag(p.sample_aligns) for p in self.pca_model.pca_results.values()]
        S_u = [np.diag(1 - p.sample_aligns**2) for p in self.pca_model.pca_results.values()]

        # V clusters: one per modality
        cluster_labels_V = np.arange(len(X_list))

        # --- GMM-based EB cluster models ---
        self.cluster_model_u = ClusterParametricEBPipeline(
            covariance_mode='full', choose_comp=False, n_components=5,
            max_iter=500, reg_covar=1e-6, psd_floor=1e-10, random_state=0
        ).fit(U_norm, M_u, S_u, cluster_labels_U)

        self.cluster_model_v = ClusterParametricEBPipeline(
            covariance_mode='full', choose_comp=False, n_components=5,
            max_iter=500, reg_covar=1e-6, psd_floor=1e-10, random_state=0
        ).fit(V_norm, M_v, S_v, cluster_labels_V)

        # AMP
        self.amp_results = amp.ebamp_multimodal(
            self.pca_model, self.cluster_model_v, self.cluster_model_u,
            amp_iters=amp_iters, muteu=muteu, mutev=mutev
        )

        # Optional regression identical to class above
        if getattr(self, "y_train", None) is not None:
            V_dict = self.amp_results["V_denoised"]
            D_dict = self.amp_results["signal_diag_dict"]
            cluster_labels_u = self.cluster_model_u.cluster_labels
            cluster_denoisers = self.cluster_model_u.cluster_denoisers

            m = len(X_list)
            n = X_list[0].shape[0]
            U_hat = {}

            for k in range(m):
                V_k = V_dict[k][:, :, -1]
                D_k = D_dict[k]
                A_k = (1.0 / n) * V_k @ D_k
                AtA_inv = np.linalg.inv(A_k.T @ A_k)
                U_hat[k] = X_list[k] @ A_k @ AtA_inv

            U_denoised = {}
            for cid in np.unique(cluster_labels_u):
                mods = [k for k in range(m) if cluster_labels_u[k] == cid]
                uden = cluster_denoisers[cid]["denoise"]
                U_concat = np.hstack([U_hat[k] for k in mods])
                M_cluster = np.eye(U_concat.shape[1])
                S_blocks = []
                for k in mods:
                    V_k = V_dict[k][:, :, -1]
                    D_k = D_dict[k]
                    D_inv = np.linalg.inv(D_k)
                    Sigma_k = (1 / n) * (V_k.T @ V_k)
                    Sigma_k_inv = np.linalg.inv(Sigma_k)
                    S_blocks.append(D_inv @ Sigma_k_inv @ D_inv)
                S_cluster = block_diag(*S_blocks)
                Uc_hat = uden(U_concat, M_cluster, S_cluster)

                widths = [U_hat[k].shape[1] for k in mods]
                starts = np.cumsum([0] + widths[:-1])
                for k, s, e in zip(mods, starts, np.cumsum(widths)):
                    U_denoised[k] = Uc_hat[:, s:e]

            if self.relation == "linear":
                U_all = np.hstack([U_denoised[k] for k in sorted(U_denoised.keys())])
                y = self.y_train
                beta_hat = np.linalg.pinv(U_all) @ y
                self.amp_results["beta_hat"] = beta_hat
            elif self.relation == "non-linear":
                models, y_pred = train_nonlinear_regressor(self, X_list, self.y_train)
                self.amp_results["cluster_models_nonlinear"] = models
                self.amp_results["y_pred_nonlinear"] = y_pred

        return self.amp_results


# =========================================================
# MultimodalPCAPipelineSimulation (quiet version)
# =========================================================
class MultimodalPCAPipelineSimulation:
    """
    Same as MultimodalPCAPipeline but without prints.
    """

    def __init__(self):
        self.pca_model = None
        self.cluster_model_u = None
        self.cluster_model_v = None
        self.amp_results = None
        self.y_train = None
        self.relation = "linear"

    def denoise_amp(self, X_list, K_list, cluster_labels_U,
                    amp_iters=10, muteu=False, mutev=False, preprocess=False):
        if preprocess:
            diagnostic_tool = preprocessing.MultiModalityPCADiagnostics()
            X_preprocessed = diagnostic_tool.normalize_obs(X_list, K_list)

        self.pca_model = pca_pack.MultiModalityPCA()
        if preprocess:
            self.pca_model.fit(X_preprocessed, K_list, plot_residual=False)
        else:
            self.pca_model.fit(X_list, K_list, plot_residual=False)

        U_norm = extract_normalized_U(self.pca_model, X_list)
        V_norm = extract_normalized_V(self.pca_model, X_list)

        M_v = [np.diag(self.pca_model.pca_results[k].feature_aligns) for k in range(len(X_list))]
        S_v = [np.diag(1 - self.pca_model.pca_results[k].feature_aligns**2) for k in range(len(X_list))]
        M_u = [np.diag(self.pca_model.pca_results[k].sample_aligns) for k in range(len(X_list))]
        S_u = [np.diag(1 - self.pca_model.pca_results[k].sample_aligns**2) for k in range(len(X_list))]

        cluster_labels_V = np.arange(len(X_list))

        # --- GMM-based EB cluster models ---
        self.cluster_model_u = ClusterParametricEBPipeline(
            covariance_mode='full', choose_comp=False, n_components=5,
            max_iter=500, reg_covar=1e-6, psd_floor=1e-10, random_state=0
        ).fit(U_norm, M_u, S_u, cluster_labels_U)

        self.cluster_model_v = ClusterParametricEBPipeline(
            covariance_mode='full', choose_comp=False, n_components=5,
            max_iter=500, reg_covar=1e-6, psd_floor=1e-10, random_state=0
        ).fit(V_norm, M_v, S_v, cluster_labels_V)

        self.amp_results = amp.ebamp_multimodal(
            self.pca_model, self.cluster_model_v, self.cluster_model_u,
            amp_iters=amp_iters, muteu=muteu, mutev=mutev
        )

        if getattr(self, "y_train", None) is not None:
            V_dict = self.amp_results["V_denoised"]
            D_dict = self.amp_results["signal_diag_dict"]
            cluster_labels_u = self.cluster_model_u.cluster_labels
            cluster_denoisers = self.cluster_model_u.cluster_denoisers

            m = len(X_list)
            n = X_list[0].shape[0]
            U_hat = {}

            for k in range(m):
                V_k = V_dict[k][:, :, -1]
                D_k = D_dict[k]
                A_k = (1.0 / n) * V_k @ D_k
                AtA_inv = np.linalg.inv(A_k.T @ A_k)
                U_hat[k] = X_list[k] @ A_k @ AtA_inv

            U_denoised = {}
            for cid in np.unique(cluster_labels_u):
                mods = [k for k in range(m) if cluster_labels_u[k] == cid]
                uden = cluster_denoisers[cid]["denoise"]
                U_concat = np.hstack([U_hat[k] for k in mods])
                M_cluster = np.eye(U_concat.shape[1])
                S_blocks = []
                for k in mods:
                    V_k = V_dict[k][:, :, -1]
                    D_k = D_dict[k]
                    D_inv = np.linalg.inv(D_k)
                    Sigma_k = (1 / n) * (V_k.T @ V_k)
                    Sigma_k_inv = np.linalg.inv(Sigma_k)
                    S_blocks.append(D_inv @ Sigma_k_inv @ D_inv)
                S_cluster = block_diag(*S_blocks)
                Uc_hat = uden(U_concat, M_cluster, S_cluster)

                widths = [U_hat[k].shape[1] for k in mods]
                starts = np.cumsum([0] + widths[:-1])
                for k, s, e in zip(mods, starts, np.cumsum(widths)):
                    U_denoised[k] = Uc_hat[:, s:e]

            if self.relation == "linear":
                U_all = np.hstack([U_denoised[k] for k in sorted(U_denoised.keys())])
                y = self.y_train
                beta_hat = np.linalg.pinv(U_all) @ y
                self.amp_results["beta_hat"] = beta_hat
            elif self.relation == "non-linear":
                models, y_pred = train_nonlinear_regressor(self, X_list, self.y_train)
                self.amp_results["cluster_models_nonlinear"] = models
                self.amp_results["y_pred_nonlinear"] = y_pred

        return self.amp_results
    

def predict_from_test_data(
    X_test,
    amp_results,
    n,
    relation="linear",
    *,
    mc_samples=16,
    device="cpu",
    seed=None,
    gmm_posterior_fn=None  # pass your gmm_linear_gaussian_posterior (no-chol) if not globally available
):
    """
    Given test data X_test and AMP results, reconstruct and denoise the U matrices,
    then generate predicted responses y_hat.

    Nonlinear branch now uses the *GMM posterior* p(z | U_hat) and estimates
    E[f_theta(Z) | U_hat] via Monte Carlo samples drawn from a per-sample sklearn GMM.

    Parameters
    ----------
    X_test : list of (n, p_k)
    amp_results : dict
        Output from ebamp_multimodal(); must contain:
          - "V_denoised": dict[k] -> (p_k, r_k, T)
          - "signal_diag_dict": dict[k] -> (r_k, r_k)
          - "cluster_model_u"
          - optionally "beta_hat" (for linear) or "cluster_models_nonlinear" (for non-linear)
    n : int
        Training sample size (used in reconstructing U_hat).
    relation : {"linear","non-linear"}
    mc_samples : int
        Monte Carlo samples per posterior GMM (non-linear branch).
    device : {"cpu","cuda"}
    seed : int | None
        Random seed for reproducibility.
    gmm_posterior_fn : callable
        Function computing posterior params: R, MU, SIG = gmm_posterior_fn(Uc, M, S, m_prior, cov_prior, weights)

    Returns
    -------
    U_denoised_dict : dict[k] -> (n, r_k)
    y_pred : ndarray (n,)   (linear or non-linear)
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    if gmm_posterior_fn is None:
        # Expect a globally available helper:
        # from emp_bayes import gmm_linear_gaussian_posterior
        gmm_posterior_fn = gmm_linear_gaussian_posterior  # noqa: F821 (assumed present in your codebase)

    V_dict = amp_results["V_denoised"]
    D_dict = amp_results["signal_diag_dict"]
    cluster_model_u = amp_results["cluster_model_u"]
    cluster_labels_u = cluster_model_u.cluster_labels
    cluster_denoisers = cluster_model_u.cluster_denoisers

    m = len(X_test)
    U_hat_dict = {}

    # ---- Step 1: Compute raw U_hat_k
    for k in range(m):
        V_k = V_dict[k][:, :, -1]           # (p_k, r_k)
        D_k = D_dict[k]                     # (r_k, r_k) (diagonal in your pipeline)
        A_k = (1.0 / n) * V_k @ D_k         # (p_k, r_k)
        X_k = X_test[k]                     # (n, p_k)
        AtA_inv = np.linalg.inv(A_k.T @ A_k)
        U_hat_k = X_k @ A_k @ AtA_inv       # (n, r_k)
        U_hat_dict[k] = U_hat_k

    # ---- Step 2: Cluster-wise denoising with the (parametric) EB model
    U_denoised_dict = {}
    for cluster_id in np.unique(cluster_labels_u):
        modalities = [k for k in range(m) if cluster_labels_u[k] == cluster_id]
        u_denoiser = cluster_denoisers[cluster_id]["denoise"]

        # cluster inputs
        U_concat = np.hstack([U_hat_dict[k] for k in modalities])  # (n, d_c)
        d_c = U_concat.shape[1]
        M_cluster = np.eye(d_c)
        S_blocks = []
        for k in modalities:
            V_k = V_dict[k][:, :, -1]                 # (p_k, r_k)
            D_k = D_dict[k]                           # (r_k, r_k)
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n) * (V_k.T @ V_k)       # (r_k, r_k)
            S_blocks.append(D_inv @ np.linalg.inv(Sigma_k) @ D_inv)
        S_cluster = block_diag(*S_blocks)             # (d_c, d_c)

        # denoise
        U_denoised_concat = u_denoiser(U_concat, M_cluster, S_cluster)

        # split back
        sizes = [U_hat_dict[k].shape[1] for k in modalities]
        starts = np.cumsum([0] + sizes[:-1])
        for k, s in zip(modalities, starts):
            e = s + U_hat_dict[k].shape[1]
            U_denoised_dict[k] = U_denoised_concat[:, s:e]

    # ---- Prediction
    if relation == "linear" and "beta_hat" in amp_results:
        beta_hat = amp_results["beta_hat"]                   # (sum r_k, ) or (sum r_k, 1)
        U_concat_pred = np.hstack([U_denoised_dict[k] for k in sorted(U_denoised_dict.keys())])
        y_pred = (U_concat_pred @ beta_hat).reshape(-1)
        return U_denoised_dict, y_pred

    elif relation == "non-linear" and "cluster_models_nonlinear" in amp_results:
        # cluster-specific neural nets
        cluster_models = amp_results["cluster_models_nonlinear"]

        y_pred_sum = torch.zeros((X_test[0].shape[0], 1), dtype=torch.float32, device=device)

        for c in np.unique(cluster_labels_u):
            mods = [k for k in range(m) if cluster_labels_u[k] == c]
            # build cluster U (use raw U_hat for posterior; denoised is for final prediction path)
            Uc = np.hstack([U_hat_dict[k] for k in mods])       # (n, d_c)
            d_c = Uc.shape[1]

            # likelihood blocks for this cluster
            S_blocks = []
            for k in mods:
                V_k = V_dict[k][:, :, -1]
                D_k = D_dict[k]
                D_inv = np.linalg.inv(D_k)
                Sigma_k = (1.0 / n) * (V_k.T @ V_k)
                S_blocks.append(D_inv @ np.linalg.inv(Sigma_k) @ D_inv)
            S_cluster = block_diag(*S_blocks)                   # (d_c, d_c)

            # GMM prior for this cluster
            if hasattr(cluster_model_u, "cluster_priors") and c in cluster_model_u.cluster_priors:
                m_prior, cov_prior, weights = cluster_model_u.cluster_priors[c]["prior"]
            else:
                eb = cluster_model_u.cluster_models[c]
                m_prior, cov_prior, weights = eb.m_prior, eb.cov_prior, eb.weights

            # Posterior params in prior space given Uc and (M=I, S=S_cluster)
            # R: (n, K_c), MU: (n, K_c, d_c), SIG: (K_c, d_c, d_c)
            R, MU, SIG = gmm_posterior_fn(Uc, np.eye(d_c), S_cluster, m_prior, cov_prior, weights)

            # Monte Carlo estimate of E[f_theta(Z)|U_hat] using sklearn posterior GMM per sample
            model = cluster_models[c].to(device).eval()
            E_c = torch.zeros((Uc.shape[0], 1), dtype=torch.float32, device=device)

            for i in range(Uc.shape[0]):
                gmm_i = _build_posterior_gmm(
                    weights=R[i],      # (K_c,)
                    means=MU[i],       # (K_c, d_c)
                    covs=SIG,          # (K_c, d_c, d_c)
                    random_state=None if seed is None else (seed + i)
                )
                Zi, _ = gmm_i.sample(mc_samples)  # (mc_samples, d_c)
                with torch.no_grad():
                    Zi_t = torch.tensor(Zi, dtype=torch.float32, device=device)
                    fi = model(Zi_t).mean(dim=0, keepdim=True)  # (1,1)
                E_c[i:i+1, :] = fi

            y_pred_sum += E_c

        y_pred = y_pred_sum.cpu().numpy().reshape(-1)
        return U_denoised_dict, y_pred

    else:
        # No predictor available for the requested relation
        return U_denoised_dict, None


