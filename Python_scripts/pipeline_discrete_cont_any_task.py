import numpy as np
import importlib
from scipy.linalg import block_diag
import torch
import torch.nn as nn
import torch.nn.functional as F

# Dynamically import your project modules
pca_pack = importlib.import_module("pca_pack")
emp_bayes = importlib.import_module("emp_bayes")
amp = importlib.import_module("amp")
preprocessing = importlib.import_module("preprocessing")

# Optional utilities
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

# ----------------------------
# Helpers: normalized factors
# ----------------------------
def extract_normalized_U(pca_model, X_list):
    """Column-normalize U_k to ||col|| = sqrt(n) for each modality."""
    normalized_U_list = []
    for k in range(len(X_list)):
        U_k = pca_model.pca_results[k].U
        n = U_k.shape[0]
        U_k_normalized = U_k / np.sqrt((U_k**2).sum(axis=0)) * np.sqrt(n)
        normalized_U_list.append(U_k_normalized)
    return normalized_U_list

def extract_normalized_V(pca_model, X_list):
    """Column-normalize V_k to ||col|| = sqrt(p_k) for each modality."""
    normalized_V_list = []
    for k in range(len(X_list)):
        V_k = pca_model.pca_results[k].V
        p = V_k.shape[0]
        V_k_normalized = V_k / np.sqrt((V_k**2).sum(axis=0)) * np.sqrt(p)
        normalized_V_list.append(V_k_normalized)
    return normalized_V_list

# ----------------------------
# Nonlinear regression (kept)
# ----------------------------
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

def _reconstruct_Uhat_from_VD(X_list, V_dict, D_dict, n):
    """Compute U_hat_k = X_k A_k (A_k^T A_k)^+ with A_k = (1/n) V_k D_k using final AMP iterate."""
    U_hat = {}
    for k, Xk in enumerate(X_list):
        V_k = V_dict[k][:, :, -1]               # final AMP iterate
        D_k = D_dict[k]
        A_k = (1.0 / n) * V_k @ D_k
        AtA = A_k.T @ A_k
        AtA_inv = np.linalg.pinv(AtA)          # numerically safer than inv
        U_hat[k] = Xk @ A_k @ AtA_inv
    return U_hat

def _build_S_block_for_modalities(mods, V_dict, D_dict, n):
    """Build block-diagonal S for a cluster from per-modality (V_k, D_k)."""
    S_blocks = []
    for k in mods:
        V_k = V_dict[k][:, :, -1]
        D_k = D_dict[k]
        # If truly D^{-1/2} is intended, replace with np.diag(1/np.sqrt(np.diag(D_k))).
        D_inv = np.linalg.inv(D_k)
        Sigma_k = (1.0 / n) * (V_k.T @ V_k)
        Sigma_k_inv = np.linalg.pinv(Sigma_k)
        S_k = D_inv @ Sigma_k_inv @ D_inv
        S_blocks.append(S_k)
    return block_diag(*S_blocks)

def train_nonlinear_regressor(pipeline, X_list, y, epochs=2000, lr=1e-3, hidden_dim=32):
    """Cluster-specific two-layer nets trained by EB-weighted MSE on mixture expectations."""
    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_u = pipeline.cluster_model_u
    labels = cluster_u.cluster_labels
    priors = cluster_u.cluster_priors

    n = X_list[0].shape[0]
    U_hat = _reconstruct_Uhat_from_VD(X_list, V_dict, D_dict, n)

    # assemble cluster-specific inputs
    cluster_inputs = {}
    for c in np.unique(labels):
        mods = [k for k in range(len(X_list)) if labels[k] == c]
        Uc = np.hstack([U_hat[k] for k in mods])                       # (n, d_c)
        Zc, pic = priors[c]                                            # (m_c, d_c), (m_c,)
        S_cluster = _build_S_block_for_modalities(mods, V_dict, D_dict, n)
        M_cluster = np.eye(Uc.shape[1])
        covInv = np.linalg.pinv(S_cluster)
        P = emp_bayes._get_P(Uc, Zc, M_cluster, covInv, pic)           # (n, m_c)
        cluster_inputs[c] = {"P": torch.tensor(P, dtype=torch.float32),
                             "Z": torch.tensor(Zc, dtype=torch.float32)}

    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    cluster_models = {c: TwoLayerNN(cluster_inputs[c]["Z"].shape[1], hidden_dim) for c in cluster_inputs}
    optimizers = {c: torch.optim.Adam(cluster_models[c].parameters(), lr=lr) for c in cluster_models}
    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        for opt in optimizers.values():
            opt.zero_grad()

        E_sum = torch.zeros_like(y_tensor)
        for c, inp in cluster_inputs.items():
            fZ = cluster_models[c](inp["Z"])            # (m_c, 1)
            E_c = inp["P"] @ fZ                         # (n, 1)
            E_sum = E_sum + E_c

        loss = loss_fn(E_sum, y_tensor)
        loss.backward()
        for opt in optimizers.values():
            opt.step()

        if ep % 100 == 0:
            print(f"[NonlinearReg] Ep {ep}, MSE {loss.item():.4f}", flush=True)

    pipeline.cluster_models_nonlinear = cluster_models
    pipeline.y_pred_nonlinear = E_sum.detach().cpu().numpy().flatten()
    return pipeline.cluster_models_nonlinear, pipeline.y_pred_nonlinear

# ---------------------------------------
# Nonlinear classifier (mixture-of-experts)
# ---------------------------------------
class TwoLayerNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):  # logits
        return self.net(x)

def train_nonlinear_classifier(pipeline, X_list, y_cls, num_classes,
                               epochs=1000, lr=1e-3, hidden_dim=64, print_every=100):
    """
    Train cluster-specific classifiers f_theta_c on Z_c. Per-cell class probs are the EB mixture:
       probs(i, :) = sum_c P_c(i, :) @ softmax(f_theta_c(Z_c))
    Loss = average NLL of the mixture (mixture-of-experts NLL).
    """
    V_dict = pipeline.amp_results["V_denoised"]
    D_dict = pipeline.amp_results["signal_diag_dict"]
    cluster_u = pipeline.cluster_model_u
    labels = cluster_u.cluster_labels
    priors = cluster_u.cluster_priors

    n = X_list[0].shape[0]
    U_hat = _reconstruct_Uhat_from_VD(X_list, V_dict, D_dict, n)

    # Build posterior weights per cluster
    cluster_inputs = {}
    for c in np.unique(labels):
        mods = [k for k in range(len(X_list)) if labels[k] == c]
        Uc = np.hstack([U_hat[k] for k in mods])                       # (n, d_c)
        Zc, pic = priors[c]                                            # (m_c, d_c), (m_c,)
        S_cluster = _build_S_block_for_modalities(mods, V_dict, D_dict, n)
        M_cluster = np.eye(Uc.shape[1])
        covInv = np.linalg.pinv(S_cluster)
        P = emp_bayes._get_P(Uc, Zc, M_cluster, covInv, pic)           # (n, m_c)
        cluster_inputs[c] = {"P": torch.tensor(P, dtype=torch.float32),
                             "Z": torch.tensor(Zc, dtype=torch.float32)}

    y_t = torch.tensor(y_cls, dtype=torch.long)
    cluster_models = {
        c: TwoLayerNNClassifier(cluster_inputs[c]["Z"].shape[1], hidden_dim, num_classes)
        for c in cluster_inputs
    }
    opts = {c: torch.optim.Adam(cluster_models[c].parameters(), lr=lr) for c in cluster_models}
    eps = 1e-8

    for ep in range(epochs):
        for opt in opts.values():
            opt.zero_grad()

        probs_sum = None  # (n, C)
        for c, inp in cluster_inputs.items():
            logits_c = cluster_models[c](inp["Z"])          # (m_c, C)
            probs_c  = F.softmax(logits_c, dim=1)           # (m_c, C)
            mix_c    = inp["P"] @ probs_c                   # (n, C)
            probs_sum = mix_c if probs_sum is None else probs_sum + mix_c

        probs_sum = probs_sum / (probs_sum.sum(dim=1, keepdims=True) + eps)
        logp = torch.log(torch.gather(probs_sum, 1, y_t.view(-1, 1)) + eps).squeeze(1)
        loss = -logp.mean()
        loss.backward()
        for opt in opts.values():
            opt.step()

        if print_every and (ep % print_every == 0):
            print(f"[NonlinearCls] Ep {ep}, NLL {loss.item():.4f}", flush=True)

    # store results & train predictions
    with torch.no_grad():
        probs_sum = None
        for c, inp in cluster_inputs.items():
            logits_c = cluster_models[c](inp["Z"])
            probs_c  = F.softmax(logits_c, dim=1)
            mix_c    = inp["P"] @ probs_c
            probs_sum = mix_c if probs_sum is None else probs_sum + mix_c
        probs_sum = probs_sum / (probs_sum.sum(dim=1, keepdims=True) + eps)
        y_pred = probs_sum.argmax(dim=1).cpu().numpy()
        y_pred_proba = probs_sum.cpu().numpy()

    pipeline.cluster_models_classifier = cluster_models
    pipeline.y_pred_cls = y_pred
    pipeline.y_pred_proba = y_pred_proba
    return cluster_models, y_pred, y_pred_proba

# ----------------------------
# Core pipeline base mixin
# ----------------------------
class _PipelineBase:
    def __init__(self):
        self.pca_model = None
        self.cluster_model_u = None
        self.cluster_model_v = None
        self.amp_results = None
        self.y_train = None       # can be numeric (regression) OR labels (classification)
        self.relation = "linear"  # kept for regression
        # classification flags
        self.task = "regression"          # "regression" | "classification"
        self.classifier_type = "linear"   # "linear" | "nonlinear"
        self._label_encoder = None        # set when classification with string labels
        self.num_classes = None
        self.classes_ = None

    def _post_amp_supervised(self, X_list):
        """After AMP, run supervised head (regression or classification)."""
        if not (hasattr(self, "y_train") and self.y_train is not None):
            return

        V_dict = self.amp_results["V_denoised"]
        D_dict = self.amp_results["signal_diag_dict"]
        cluster_model_u = self.cluster_model_u
        cluster_labels_u = cluster_model_u.cluster_labels
        cluster_denoisers = cluster_model_u.cluster_denoisers

        m = len(X_list)
        n = X_list[0].shape[0]
        # Reconstruct U_hat from denoised V,D
        U_hat_dict = _reconstruct_Uhat_from_VD(X_list, V_dict, D_dict, n)

        # Denoise U by clusters
        U_denoised_dict = {}
        for cluster_id in np.unique(cluster_labels_u):
            modalities = [k for k in range(m) if cluster_labels_u[k] == cluster_id]
            u_denoiser = cluster_denoisers[cluster_id]["denoise"]
            U_concat = np.hstack([U_hat_dict[k] for k in modalities])
            M_cluster = np.eye(U_concat.shape[1])
            S_cluster = _build_S_block_for_modalities(modalities, V_dict, D_dict, n)
            U_denoised_concat = u_denoiser(U_concat, M_cluster, S_cluster)
            split_sizes = [U_hat_dict[k].shape[1] for k in modalities]
            starts = np.cumsum([0] + split_sizes[:-1]); ends = np.cumsum(split_sizes)
            for k, s, e in zip(modalities, starts, ends):
                U_denoised_dict[k] = U_denoised_concat[:, s:e]

        # --- Regression branch (unchanged) ---
        if self.task == "regression":
            if self.relation == "linear":
                U_concat = np.hstack([U_denoised_dict[k] for k in sorted(U_denoised_dict.keys())])
                y = self.y_train
                beta_hat = np.linalg.pinv(U_concat) @ y
                self.amp_results["beta_hat"] = beta_hat
            elif self.relation == "non-linear":
                models, y_pred = train_nonlinear_regressor(self, X_list, self.y_train)
                self.amp_results["cluster_models_nonlinear"] = models
                self.amp_results["y_pred_nonlinear"] = y_pred
            return

        # --- Classification branch ---
        # Encode labels if needed
        if self._label_encoder is None:
            # accept strings or ints; make ints if strings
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
            # Multinomial logistic regression on concatenated denoised U
            U_concat = np.hstack([U_denoised_dict[k] for k in sorted(U_denoised_dict.keys())])
            clf = LogisticRegression(
                multi_class='multinomial', solver='lbfgs',
                max_iter=2000, C=1.0
            )
            clf.fit(U_concat, y_cls)
            self.amp_results["classifier"] = clf
        else:
            # Nonlinear EB mixture classifier
            models, y_pred, y_proba = train_nonlinear_classifier(
                self, X_list, y_cls, num_classes=self.num_classes
            )
            self.amp_results["cluster_models_classifier"] = models
            self.amp_results["y_pred_cls"] = y_pred
            self.amp_results["y_pred_proba"] = y_proba

# --------------------------------
# Pipelines (three variants)
# --------------------------------
class MultimodalPCAPipeline(_PipelineBase):
    """AMP denoising with user-provided U-cluster labels."""
    def __init__(self):
        super().__init__()

    def denoise_amp(self, X_list, K_list, cluster_labels_U,
                    amp_iters=10, muteu=False, mutev=False, preprocess=False):
        if preprocess:
            print("\n=== Step 1: Preprocessing ===")
            diagnostic_tool = preprocessing.MultiModalityPCADiagnostics()
            X_list = diagnostic_tool.normalize_obs(X_list, K_list)

        print("\n=== Step 2: PCA ===")
        self.pca_model = pca_pack.MultiModalityPCA()
        self.pca_model.fit(X_list, K_list, plot_residual=False)

        print("\n=== Step 3: Empirical Bayes models ===")
        U_norm = extract_normalized_U(self.pca_model, X_list)
        V_norm = extract_normalized_V(self.pca_model, X_list)
        M_v = [np.diag(self.pca_model.pca_results[k].feature_aligns) for k in range(len(X_list))]
        S_v = [np.diag(1 - self.pca_model.pca_results[k].feature_aligns**2) for k in range(len(X_list))]
        M_u = [np.diag(self.pca_model.pca_results[k].sample_aligns) for k in range(len(X_list))]
        S_u = [np.diag(1 - self.pca_model.pca_results[k].sample_aligns**2) for k in range(len(X_list))]
        cluster_labels_V = np.arange(len(X_list))

        self.cluster_model_u = emp_bayes.ClusterEmpiricalBayes(U_norm, M_u, S_u, cluster_labels_U)
        self.cluster_model_v = emp_bayes.ClusterEmpiricalBayes(V_norm, M_v, S_v, cluster_labels_V)
        self.cluster_model_u.estimate_cluster_priors()
        self.cluster_model_v.estimate_cluster_priors()

        print("\n=== Step 4: AMP ===")
        self.amp_results = amp.ebamp_multimodal(
            self.pca_model, self.cluster_model_v, self.cluster_model_u,
            amp_iters=amp_iters, muteu=muteu, mutev=mutev
        )
        # Keep references for prediction utilities
        self.amp_results["cluster_model_u"] = self.cluster_model_u

        print("\n=== Step 5: Supervised head ===")
        self._post_amp_supervised(X_list)
        print("\n=== Done ===")
        return self.amp_results

class MultimodalPCAPipelineClustering(_PipelineBase):
    """AMP denoising with automatic U-cluster discovery."""
    def __init__(self):
        super().__init__()

    def denoise_amp(self, X_list, K_list,
                    cluster_labels_U=None, compute_clusters=True, num_clusters=None,
                    threshold=None, amp_iters=10, muteu=False, mutev=False,
                    preprocess=False, similarity_method="hss"):
        if preprocess:
            print("\n=== Step 1: Preprocessing ===")
            diagnostic_tool = preprocessing.MultiModalityPCADiagnostics()
            X_list = diagnostic_tool.normalize_obs(X_list, K_list)

        print("\n=== Step 2: PCA ===")
        self.pca_model = pca_pack.MultiModalityPCA()
        self.pca_model.fit(X_list, K_list, plot_residual=False)

        print("\n=== Step 3: Clustering (U) ===")
        U_norm = extract_normalized_U(self.pca_model, X_list)
        V_norm = extract_normalized_V(self.pca_model, X_list)
        if compute_clusters:
            from hierarchical_clustering_modalities import ModalityClusterer
            clusterer_obj = ModalityClusterer(U_norm)
            _ = clusterer_obj.compute_similarity_matrix(similarity_method, epsilon=0.1, sigma=1.0)
            cluster_labels_U = clusterer_obj.cluster_modalities(
                similarity_method, num_clusters=num_clusters, threshold=threshold
            )
            print("Cluster Labels for U:", cluster_labels_U, flush=True)
        elif cluster_labels_U is None:
            raise ValueError("Either enable compute_clusters or provide cluster_labels_U.")

        print("\n=== Step 4: EB models ===")
        M_v = [np.diag(p.feature_aligns) for p in self.pca_model.pca_results.values()]
        S_v = [np.diag(1 - p.feature_aligns**2) for p in self.pca_model.pca_results.values()]
        M_u = [np.diag(p.sample_aligns) for p in self.pca_model.pca_results.values()]
        S_u = [np.diag(1 - p.sample_aligns**2) for p in self.pca_model.pca_results.values()]
        self.cluster_model_u = emp_bayes.ClusterEmpiricalBayes(U_norm, M_u, S_u, cluster_labels_U)
        self.cluster_model_v = emp_bayes.ClusterEmpiricalBayes(V_norm, M_v, S_v, np.arange(len(X_list)))
        self.cluster_model_u.estimate_cluster_priors()
        self.cluster_model_v.estimate_cluster_priors()

        print("\n=== Step 5: AMP ===")
        self.amp_results = amp.ebamp_multimodal(
            self.pca_model, self.cluster_model_v, self.cluster_model_u,
            amp_iters=amp_iters, muteu=muteu, mutev=mutev
        )
        self.amp_results["cluster_model_u"] = self.cluster_model_u

        print("\n=== Step 6: Supervised head ===")
        self._post_amp_supervised(X_list)
        print("\n=== Done ===")
        return self.amp_results

class MultimodalPCAPipelineSimulation(_PipelineBase):
    """AMP denoising for sims (quiet)."""
    def __init__(self):
        super().__init__()

    def denoise_amp(self, X_list, K_list, cluster_labels_U,
                    amp_iters=10, muteu=False, mutev=False, preprocess=False):
        if preprocess:
            diagnostic_tool = preprocessing.MultiModalityPCADiagnostics()
            X_list = diagnostic_tool.normalize_obs(X_list, K_list)

        self.pca_model = pca_pack.MultiModalityPCA()
        self.pca_model.fit(X_list, K_list, plot_residual=False)

        U_norm = extract_normalized_U(self.pca_model, X_list)
        V_norm = extract_normalized_V(self.pca_model, X_list)
        M_v = [np.diag(self.pca_model.pca_results[k].feature_aligns) for k in range(len(X_list))]
        S_v = [np.diag(1 - self.pca_model.pca_results[k].feature_aligns**2) for k in range(len(X_list))]
        M_u = [np.diag(self.pca_model.pca_results[k].sample_aligns) for k in range(len(X_list))]
        S_u = [np.diag(1 - self.pca_model.pca_results[k].sample_aligns**2) for k in range(len(X_list))]

        cluster_labels_V = np.arange(len(X_list))
        self.cluster_model_u = emp_bayes.ClusterEmpiricalBayes(U_norm, M_u, S_u, cluster_labels_U)
        self.cluster_model_v = emp_bayes.ClusterEmpiricalBayes(V_norm, M_v, S_v, cluster_labels_V)
        self.cluster_model_u.estimate_cluster_priors()
        self.cluster_model_v.estimate_cluster_priors()

        self.amp_results = amp.ebamp_multimodal(
            self.pca_model, self.cluster_model_v, self.cluster_model_u,
            amp_iters=amp_iters, muteu=muteu, mutev=mutev
        )
        self.amp_results["cluster_model_u"] = self.cluster_model_u

        self._post_amp_supervised(X_list)
        return self.amp_results

# --------------------------------
# Prediction utilities
# --------------------------------
def predict_from_test_data(X_test, amp_results, n, relation="linear"):
    """
    Regression path (kept): returns (U_denoised_dict, y_pred) or (U_denoised_dict, y_pred_nonlinear).
    """
    V_dict = amp_results["V_denoised"]
    D_dict = amp_results["signal_diag_dict"]
    cluster_model_u = amp_results["cluster_model_u"]
    cluster_labels_u = cluster_model_u.cluster_labels
    cluster_denoisers = cluster_model_u.cluster_denoisers

    m = len(X_test)
    # Step 1: U_hat_k
    U_hat_dict = {}
    for k in range(m):
        V_k = V_dict[k][:, :, -1]
        D_k = D_dict[k]
        A_k = (1.0 / n) * V_k @ D_k
        AtA_inv = np.linalg.pinv(A_k.T @ A_k)
        U_hat_dict[k] = X_test[k] @ A_k @ AtA_inv

    # Step 2: denoise by clusters
    U_denoised_dict = {}
    for cluster_id in np.unique(cluster_labels_u):
        modalities = [k for k in range(m) if cluster_labels_u[k] == cluster_id]
        u_denoiser = cluster_denoisers[cluster_id]["denoise"]
        U_concat = np.hstack([U_hat_dict[k] for k in modalities])
        M_cluster = np.eye(U_concat.shape[1])
        # S block
        S_blocks = []
        for k in modalities:
            V_k = V_dict[k][:, :, -1]
            D_k = D_dict[k]
            D_inv = np.linalg.inv(D_k)
            Sigma_k = (1.0 / n) * (V_k.T @ V_k)
            Sigma_k_inv = np.linalg.pinv(Sigma_k)
            S_k = D_inv @ Sigma_k_inv @ D_inv
            S_blocks.append(S_k)
        S_cluster = block_diag(*S_blocks)
        U_denoised_concat = u_denoiser(U_concat, M_cluster, S_cluster)
        split_sizes = [U_hat_dict[k].shape[1] for k in modalities]
        starts = np.cumsum([0] + split_sizes[:-1]); ends = np.cumsum(split_sizes)
        for k, s, e in zip(modalities, starts, ends):
            U_denoised_dict[k] = U_denoised_concat[:, s:e]

    # Predict
    if relation == "linear" and "beta_hat" in amp_results:
        beta_hat = amp_results["beta_hat"]
        U_concat_pred = np.hstack([U_denoised_dict[k] for k in sorted(U_denoised_dict.keys())])
        y_pred = U_concat_pred @ beta_hat
        return U_denoised_dict, y_pred
    elif relation == "non-linear" and "cluster_models_nonlinear" in amp_results:
        cluster_models = amp_results["cluster_models_nonlinear"]
        cluster_priors = cluster_model_u.cluster_priors
        cluster_labels = cluster_model_u.cluster_labels
        n_samples = X_test[0].shape[0]
        y_pred_sum = torch.zeros((n_samples, 1), dtype=torch.float32)
        for c in np.unique(cluster_labels):
            mods = [k for k in range(m) if cluster_labels[k] == c]
            Uc = np.hstack([U_hat_dict[k] for k in mods])
            Zc, pic = cluster_priors[c]
            # S cluster
            S_blocks = []
            for k in mods:
                V_k = V_dict[k][:, :, -1]
                D_k = D_dict[k]
                D_inv = np.linalg.inv(D_k)
                Sigma_k = (1.0 / n) * (V_k.T @ V_k)
                Sigma_k_inv = np.linalg.pinv(Sigma_k)
                S_k = D_inv @ Sigma_k_inv @ D_inv
                S_blocks.append(S_k)
            S_cluster = block_diag(*S_blocks)
            M_cluster = np.eye(Uc.shape[1])
            covInv = np.linalg.pinv(S_cluster)
            P_test = emp_bayes._get_P(Uc, Zc, M_cluster, covInv, pic)
            model = cluster_models[c]
            with torch.no_grad():
                fZ = model(torch.tensor(Zc, dtype=torch.float32))
            E_c = torch.tensor(P_test, dtype=torch.float32) @ fZ
            y_pred_sum = y_pred_sum + E_c
        y_pred_nonlinear = y_pred_sum.numpy().flatten()
        return U_denoised_dict, y_pred_nonlinear
    else:
        return U_denoised_dict, None

def predict_celltypes_from_test_data(X_test, amp_results, n, classifier_type="linear"):
    """
    Classification path: returns (U_denoised_dict, y_pred, proba).
    - linear: uses stored sklearn LogisticRegression on concatenated denoised U
    - nonlinear: EB mixture over cluster probabilities
    """
    V_dict = amp_results["V_denoised"]
    D_dict = amp_results["signal_diag_dict"]
    cluster_model_u = amp_results["cluster_model_u"]
    cluster_labels_u = cluster_model_u.cluster_labels
    cluster_denoisers = cluster_model_u.cluster_denoisers

    m = len(X_test)
    # Step 1: U_hat_k
    U_hat_dict = {}
    for k in range(m):
        V_k = V_dict[k][:, :, -1]
        D_k = D_dict[k]
        A_k = (1.0 / n) * V_k @ D_k
        AtA_inv = np.linalg.pinv(A_k.T @ A_k)
        U_hat_dict[k] = X_test[k] @ A_k @ AtA_inv

    # Step 2: denoise by clusters
    U_denoised_dict = {}
    for cluster_id in np.unique(cluster_labels_u):
        modalities = [k for k in range(m) if cluster_labels_u[k] == cluster_id]
        u_denoiser = cluster_denoisers[cluster_id]["denoise"]
        U_concat = np.hstack([U_hat_dict[k] for k in modalities])
        M_cluster = np.eye(U_concat.shape[1])
        S_cluster = _build_S_block_for_modalities(modalities, V_dict, D_dict, n)
        U_denoised_concat = u_denoiser(U_concat, M_cluster, S_cluster)
        split_sizes = [U_hat_dict[k].shape[1] for k in modalities]
        starts = np.cumsum([0] + split_sizes[:-1]); ends = np.cumsum(split_sizes)
        for k, s, e in zip(modalities, starts, ends):
            U_denoised_dict[k] = U_denoised_concat[:, s:e]

    # Predict
    if classifier_type == "linear":
        clf = amp_results.get("classifier", None)
        if clf is None:
            raise RuntimeError("No linear classifier found in amp_results.")
        U_concat = np.hstack([U_denoised_dict[k] for k in sorted(U_denoised_dict.keys())])
        proba = clf.predict_proba(U_concat)
        y_pred = clf.predict(U_concat)
        return U_denoised_dict, y_pred, proba
    else:
        # Nonlinear mixture over clusters
        cluster_models = amp_results["cluster_models_classifier"]
        cluster_priors = cluster_model_u.cluster_priors
        labels = cluster_model_u.cluster_labels
        probs_sum = None
        for c in np.unique(labels):
            mods = [k for k in range(m) if labels[k] == c]
            Uc = np.hstack([U_hat_dict[k] for k in mods])
            Zc, pic = cluster_priors[c]
            S_cluster = _build_S_block_for_modalities(mods, V_dict, D_dict, n)
            M_cluster = np.eye(Uc.shape[1])
            covInv = np.linalg.pinv(S_cluster)
            P_test = emp_bayes._get_P(Uc, Zc, M_cluster, covInv, pic)  # (n_test, m_c)

            model = cluster_models[c]
            with torch.no_grad():
                logits = model(torch.tensor(Zc, dtype=torch.float32))   # (m_c, C)
                probs  = F.softmax(logits, dim=1)                       # (m_c, C)
                mix    = torch.tensor(P_test, dtype=torch.float32) @ probs  # (n_test, C)
            probs_sum = mix if probs_sum is None else probs_sum + mix

        probs_sum = probs_sum / (probs_sum.sum(dim=1, keepdims=True) + 1e-8)
        y_pred = probs_sum.argmax(dim=1).cpu().numpy()
        proba = probs_sum.cpu().numpy()
        return U_denoised_dict, y_pred, proba
