# compare_prediction_perf_all_methods.py
import sys
import os
import numpy as np
import pandas as pd
import importlib
import warnings

warnings.filterwarnings("default")
warnings.filterwarnings("ignore", category=DeprecationWarning)

from sklearn.decomposition import TruncatedSVD
from scipy.sparse.linalg import svds
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------
# Modern rpy2 conversion setup (global)
# ---------------------------
try:
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri, pandas2ri, default_converter

    _converter = default_converter + numpy2ri.converter + pandas2ri.converter
    ro.conversion.set_conversion(_converter)
except Exception:
    # rpy2 not needed unless DISCO is used; fail silently if unavailable at import time
    pass


def rget(x, key):
    """Get element `key` from an R list, robust to rinterface/robjects types."""
    if hasattr(x, "rx2"):
        return x.rx2(key)
    try:
        names = list(x.names)
        idx = names.index(key)
        return x[idx]
    except Exception:
        return x[key]


def set_global_seeds(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_modules():
    # Ensure the custom modules directory is on the path (absolute)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(os.path.join(script_dir, "../Python_scripts"))

    # Dynamically import AMP-related modules
    global amp, pca_pack, preprocessing, emp_bayes, hierarchical, pipeline
    amp = importlib.import_module("amp")
    pca_pack = importlib.import_module("pca_pack")
    preprocessing = importlib.import_module("preprocessing")
    emp_bayes = importlib.import_module("emp_bayes")
    hierarchical = importlib.import_module("hierarchical_clustering_modalities")
    pipeline = importlib.import_module("complete_pipeline")

    importlib.reload(amp)
    importlib.reload(pca_pack)
    importlib.reload(preprocessing)
    importlib.reload(emp_bayes)
    importlib.reload(hierarchical)
    importlib.reload(pipeline)

    # Expose frequently used AMP functions / classes
    global ebamp_multimodal, MultiModalityPCA, MultiModalityPCADiagnostics
    global ClusterEmpiricalBayes, ModalityClusterer
    global MultimodalPCAPipeline, MultimodalPCAPipelineClustering

    ebamp_multimodal = amp.ebamp_multimodal
    MultiModalityPCA = pca_pack.MultiModalityPCA
    MultiModalityPCADiagnostics = preprocessing.MultiModalityPCADiagnostics
    ClusterEmpiricalBayes = emp_bayes.ClusterEmpiricalBayes
    ModalityClusterer = hierarchical.ModalityClusterer
    MultimodalPCAPipeline = pipeline.MultimodalPCAPipelineSimulation
    MultimodalPCAPipelineClustering = pipeline.MultimodalPCAPipelineClusteringSimulation

    # Multimodal methods (AJIVE, MCCA, GCCA, DISCO, MFA, HPCA)
    global AJIVEReconstructor, MCCA_denoiser, GCCA_denoiser, DISCO_denoiser, MFA_denoiser, HPCA_denoiser
    multimodal_methods = importlib.import_module("other_multimodal_with_pred")
    importlib.reload(multimodal_methods)

    # Optionally pass rget helper into the module namespace (if it wants to use it)
    try:
        setattr(multimodal_methods, "rget", rget)
    except Exception:
        pass

    AJIVEReconstructor = multimodal_methods.AJIVEReconstructor
    MCCA_denoiser      = multimodal_methods.MCCAJointIndividual
    GCCA_denoiser      = multimodal_methods.GCCAJointIndividual
    DISCO_denoiser     = multimodal_methods.DISCO_SCA
    MFA_denoiser       = multimodal_methods.MFAJointIndividual
    HPCA_denoiser      = multimodal_methods.HPCA


def generate_rademacher(shape):
    return np.random.choice([-1, 1], size=shape)


def reconstruction_error(U_est, U_true):
    P_est = U_est @ U_est.T
    P_true = U_true @ U_true.T
    return np.linalg.norm(P_est - P_true, "fro") ** 2 / (U_true.shape[0] ** 2)


def run_prediction_experiment(n, p_list, r_list, num_trials, amp_iters):
    """
    Simulate num_trials datasets at sample size n and compare
    nonlinear-NN prediction MSE of denoised embeddings from:
      " AMP (clustered) " AJIVE " MCCA " GCCA " DISCO " MFA " HPCA
    """
    mse_amp_clustered = []
    mse_ajive = []
    mse_mcca = []
    mse_gcca = []
    mse_disco = []
    mse_mfa = []
    mse_hpca = []

    for trial in range(num_trials):
        print(f"\n=== Trial {trial+1}/{num_trials} for n={n} ===", flush=True)

        # 1) Simulate latent U's
        U1 = generate_rademacher((n, r_list[0]))
        U2 = np.hstack([U1[:, :r_list[0]], generate_rademacher((n, max(0, r_list[1] - r_list[0])))])
        U3 = generate_rademacher((n, r_list[2]))

        # 2) Simulate V's and singular values
        V1 = generate_rademacher((p_list[0], r_list[0]))
        V2 = generate_rademacher((p_list[1], r_list[1]))
        V3 = generate_rademacher((p_list[2], r_list[2]))
        D1 = np.diag([5 * (i + 1) for i in range(r_list[0])])
        D2 = np.diag([5 * (i + 1) for i in range(r_list[1])])
        D3 = np.diag([5 * (i + 1) for i in range(r_list[2])])

        # 3) Generate noise and data matrices X1, X2, X3
        Z1 = np.random.randn(n, p_list[0]) / np.sqrt(n)
        Z2 = np.random.randn(n, p_list[1]) / np.sqrt(n)
        Z3 = np.random.randn(n, p_list[2]) / np.sqrt(n)
        X1 = (1 / n) * U1 @ D1 @ V1.T + Z1
        X2 = (1 / n) * U2 @ D2 @ V2.T + Z2
        X3 = (1 / n) * U3 @ D3 @ V3.T + Z3
        Xs = [X1, X2, X3]
        K_list = r_list

        # 4) Simulate nonlinear response y_train
        beta = generate_rademacher(sum(r_list))
        beta1 = beta[:r_list[0]]
        beta2 = beta[r_list[0] : r_list[0] + r_list[1]]
        beta3 = beta[-r_list[2] :]

        lin_part    = U3 @ beta3
        quad_input  = (U1 @ beta1) + (U2 @ beta2)
        nonlin_part = quad_input ** 2
        noise = 0.1 * np.random.randn(n)
        y_train = nonlin_part + lin_part + noise

        # 5) Generate test data analogously
        n_test = max(1, n // 10)
        U1_t = generate_rademacher((n_test, r_list[0]))
        U2_t = np.hstack([U1_t[:, :r_list[0]], generate_rademacher((n_test, max(0, r_list[1] - r_list[0])))])
        U3_t = generate_rademacher((n_test, r_list[2]))

        Z1_t = np.random.randn(n_test, p_list[0]) / np.sqrt(n)
        Z2_t = np.random.randn(n_test, p_list[1]) / np.sqrt(n)
        Z3_t = np.random.randn(n_test, p_list[2]) / np.sqrt(n)
        X1_t = (1 / n) * U1_t @ D1 @ V1.T + Z1_t
        X2_t = (1 / n) * U2_t @ D2 @ V2.T + Z2_t
        X3_t = (1 / n) * U3_t @ D3 @ V3.T + Z3_t
        Xs_test = [X1_t, X2_t, X3_t]

        lin_part_t   = U3_t @ beta3
        quad_input_t = (U1_t @ beta1) + (U2_t @ beta2)
        nonlin_t     = quad_input_t ** 2
        y_test = nonlin_t + lin_part_t + 0.1 * np.random.randn(n_test)

        # --- AMP (clustered) ---
        amp_cluster = MultimodalPCAPipelineClustering()
        amp_cluster.y_train = y_train
        amp_cluster.relation = "non-linear"
        amp_cluster.denoise_amp(Xs, K_list, compute_clusters=True, num_clusters=2, amp_iters=amp_iters)
        _, y_pred_amp = pipeline.predict_from_test_data(Xs_test, amp_cluster.amp_results, n, relation="non-linear")
        mse_amp_clustered.append(np.mean((y_test - y_pred_amp) ** 2))

        # --- AJIVE ---
        ajive = AJIVEReconstructor(rank_list=r_list, joint_rank=min(r_list))
        ajive.U_denoised_, ajive.V_denoised_, model_ajive, _ = ajive.fit(Xs, y_train=y_train, predict_train=True)
        ajive.ajive_model.fit(Xs_test)
        joint_scores_t = ajive.ajive_model.joint_scores_
        U_deno_test = []
        for i, X_t in enumerate(Xs_test):
            J_i_t = joint_scores_t @ joint_scores_t.T @ X_t
            X_resid_t = X_t - J_i_t
            r_i = r_list[i]
            U_i_t, S_i_t, Vt_i_t = svds(X_resid_t, k=r_i)
            idx = np.argsort(-S_i_t)
            U_i_t, S_i_t, Vt_i_t = U_i_t[:, idx], S_i_t[idx], Vt_i_t[idx, :]
            X_approx_t = J_i_t + (U_i_t @ np.diag(S_i_t) @ Vt_i_t)
            U_approx_t, _, _ = np.linalg.svd(X_approx_t, full_matrices=False)
            U_den_t = U_approx_t[:, :r_i]
            U_deno_test.append(U_den_t)
        U_concat_test_ajive = np.hstack(U_deno_test)
        scaler_ajive = StandardScaler().fit(np.hstack(list(ajive.U_denoised_.values())))
        U_concat_test_ajive_scaled = scaler_ajive.transform(U_concat_test_ajive)
        with torch.no_grad():
            y_pred_ajive = model_ajive(torch.tensor(U_concat_test_ajive_scaled, dtype=torch.float32))
        y_pred_ajive = y_pred_ajive.cpu().numpy().flatten()
        mse_ajive.append(np.mean((y_test - y_pred_ajive) ** 2))

        # --- MCCA ---
        mcca = MCCA_denoiser(individual_ranks=r_list, joint_rank=min(r_list))
        mcca.U_denoised_, mcca.V_denoised_, model_mcca, _ = mcca.fit(Xs, y_train=y_train, predict_train=True)
        mcca_test = MCCA_denoiser(individual_ranks=r_list, joint_rank=min(r_list))
        mcca_test.fit(Xs_test)
        U_deno_test = []
        for i, X_t in enumerate(Xs_test):
            J_i_t = mcca_test.joint_scores_[i] @ mcca_test.joint_loadings_[i].T
            R_i_t = X_t - J_i_t
            r_i = r_list[i]
            if r_i > 0:
                U_i_t, S_i_t, Vt_i_t = svds(R_i_t, k=r_i)
                idx = np.argsort(-S_i_t)
                U_i_t, S_i_t, Vt_i_t = U_i_t[:, idx], S_i_t[idx], Vt_i_t[idx, :]
                X_approx_t = J_i_t + (U_i_t @ np.diag(S_i_t) @ Vt_i_t)
                U_approx_t, _, _ = np.linalg.svd(X_approx_t, full_matrices=False)
                U_den_t = U_approx_t[:, :r_i]
            else:
                U_den_t = np.zeros((n_test, 0))
            U_deno_test.append(U_den_t)
        U_concat_test_mcca = np.hstack(U_deno_test)
        scaler_mcca = StandardScaler().fit(np.hstack(list(mcca.U_denoised_.values())))
        U_concat_test_mcca_scaled = scaler_mcca.transform(U_concat_test_mcca)
        with torch.no_grad():
            y_pred_mcca = model_mcca(torch.tensor(U_concat_test_mcca_scaled, dtype=torch.float32))
        y_pred_mcca = y_pred_mcca.cpu().numpy().flatten()
        mse_mcca.append(np.mean((y_test - y_pred_mcca) ** 2))

        # --- GCCA ---
        gcca = GCCA_denoiser(individual_ranks=r_list, joint_rank=min(r_list))
        gcca.U_denoised_, gcca.V_denoised_, model_gcca, _ = gcca.fit(Xs, y_train=y_train, predict_train=True)
        gcca_test = GCCA_denoiser(individual_ranks=r_list, joint_rank=min(r_list))
        gcca_test.fit(Xs_test)
        U_deno_test = []
        for i, X_t in enumerate(Xs_test):
            J_i_t = gcca_test.joint_scores_[i] @ gcca_test.joint_scores_[i].T @ X_t
            R_i_t = X_t - J_i_t
            r_i = r_list[i]
            if r_i > 0:
                U_i_t, S_i_t, Vt_i_t = svds(R_i_t, k=r_i)
                idx = np.argsort(-S_i_t)
                U_i_t, S_i_t, Vt_i_t = U_i_t[:, idx], S_i_t[idx], Vt_i_t[idx, :]
                X_approx_t = J_i_t + (U_i_t @ np.diag(S_i_t) @ Vt_i_t)
                U_approx_t, _, _ = np.linalg.svd(X_approx_t, full_matrices=False)
                U_den_t = U_approx_t[:, :r_i]
            else:
                U_den_t = np.zeros((n_test, 0))
            U_deno_test.append(U_den_t)
        U_concat_test_gcca = np.hstack(U_deno_test)
        scaler_gcca = StandardScaler().fit(np.hstack(list(gcca.U_denoised_.values())))
        U_concat_test_gcca_scaled = scaler_gcca.transform(U_concat_test_gcca)
        with torch.no_grad():
            y_pred_gcca = model_gcca(torch.tensor(U_concat_test_gcca_scaled, dtype=torch.float32))
        y_pred_gcca = y_pred_gcca.cpu().numpy().flatten()
        mse_gcca.append(np.mean((y_test - y_pred_gcca) ** 2))

        # --- DISCO ---
        disco_train = DISCO_denoiser(n_components=min(r_list), individual_ranks=r_list)
        U_deno_train_dict, V_deno_train_dict, model_disco, _ = disco_train.fit(
            Xs, y_train=y_train, predict_train=True
        )
        U_blocks_train = [U_deno_train_dict[i] for i in range(len(Xs))]
        U_concat_train = np.hstack(U_blocks_train)
        scaler_disco = StandardScaler().fit(U_concat_train)

        disco_test = DISCO_denoiser(n_components=min(r_list), individual_ranks=r_list)
        U_deno_test_dict, _ = disco_test.fit(Xs_test)
        U_blocks_test = [U_deno_test_dict[i] for i in range(len(Xs_test))]
        U_concat_test = np.hstack(U_blocks_test)
        U_concat_test_scaled = scaler_disco.transform(U_concat_test)
        with torch.no_grad():
            y_pred_disco = model_disco(torch.tensor(U_concat_test_scaled, dtype=torch.float32)).cpu().numpy().flatten()
        mse_disco.append(np.mean((y_test - y_pred_disco) ** 2))

        # --- MFA ---
        mfa_train = MFA_denoiser(individual_ranks=r_list, joint_rank=min(r_list))
        U_deno_train_dict, V_deno_train_dict, model_mfa, _ = mfa_train.fit(
            Xs, y_train=y_train, predict_train=True
        )
        U_blocks_train = [U_deno_train_dict[i] for i in range(len(Xs))]
        U_concat_train = np.hstack(U_blocks_train)
        scaler_mfa = StandardScaler().fit(U_concat_train)

        mfa_test = MFA_denoiser(individual_ranks=r_list, joint_rank=min(r_list))
        U_deno_test_dict, _ = mfa_test.fit(Xs_test)
        U_blocks_test = [U_deno_test_dict[i] for i in range(len(Xs_test))]
        U_concat_test = np.hstack(U_blocks_test)
        U_concat_test_scaled = scaler_mfa.transform(U_concat_test)
        with torch.no_grad():
            y_pred_mfa = model_mfa(torch.tensor(U_concat_test_scaled, dtype=torch.float32)).cpu().numpy().flatten()
        mse_mfa.append(np.mean((y_test - y_pred_mfa) ** 2))

        # --- HPCA ---
        hpca_train = HPCA_denoiser(joint_rank=min(r_list), individual_ranks=r_list)
        U_deno_train_dict, V_deno_train_dict, model_hpca, _ = hpca_train.fit(
            Xs, y_train=y_train, predict_train=True
        )
        U_blocks_train = [U_deno_train_dict[i] for i in range(len(Xs))]
        U_concat_train = np.hstack(U_blocks_train)
        scaler_hpca = StandardScaler().fit(U_concat_train)

        hpca_test = HPCA_denoiser(joint_rank=min(r_list), individual_ranks=r_list)
        U_deno_test_dict, _ = hpca_test.fit(Xs_test)
        U_blocks_test = [U_deno_test_dict[i] for i in range(len(Xs_test))]
        U_concat_test = np.hstack(U_blocks_test)
        U_concat_test_scaled = scaler_hpca.transform(U_concat_test)
        with torch.no_grad():
            y_pred_hpca = model_hpca(torch.tensor(U_concat_test_scaled, dtype=torch.float32)).cpu().numpy().flatten()
        mse_hpca.append(np.mean((y_test - y_pred_hpca) ** 2))

    return {
        "AMP_clustered": np.mean(mse_amp_clustered),
        "AJIVE": np.mean(mse_ajive),
        "MCCA": np.mean(mse_mcca),
        "GCCA": np.mean(mse_gcca),
        "DISCO": np.mean(mse_disco),
        "MFA": np.mean(mse_mfa),
        "HPCA": np.mean(mse_hpca),
    }


def main():
    if len(sys.argv) != 2:
        print("Usage: python compare_prediction_perf_all_methods.py <n>", flush=True)
        sys.exit(1)

    n = int(sys.argv[1])

    # Optional: deterministic runs
    set_global_seeds(42)

    # 1) Dynamically load all custom modules
    load_modules()

    gamma_list = [0.25, 0.25, 0.5]
    r_list     = [1, 2, 1]
    p_list     = [int(g * n) for g in gamma_list]

    print(f">>> Running prediction comparison for n={n}", flush=True)
    results = run_prediction_experiment(
        n=n,
        p_list=p_list,
        r_list=r_list,
        num_trials=30,
        amp_iters=15
    )
    print(">>> Results (avg test MSE per method):", results, flush=True)

    # 2) Save to CSV
    df_out = pd.DataFrame([{"n": n, **results}])
    os.makedirs("Results/prediction_comparison_oth_methods_nl", exist_ok=True)
    out_path = f"Results/prediction_comparison_oth_methods_nl/pred_comp_n_{n}.csv"
    df_out.to_csv(out_path, index=False)
    print(f">>> Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
