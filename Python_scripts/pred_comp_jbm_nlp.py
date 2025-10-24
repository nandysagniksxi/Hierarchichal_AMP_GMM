# compare_prediction_perf_all_methods.py

# compare_prediction_perf_all_methods.py

import sys
import os
import numpy as np
import pandas as pd
import importlib    

os.environ["TMPDIR"] = "/project/sagnik/tmp"

from sklearn.preprocessing import StandardScaler

# 1) Add your scripts directory
sys.path.append('../Python_scripts')

from sklearn.preprocessing import StandardScaler

# 2) Dynamically import & reload the module
_other = importlib.import_module("Other_prediction_meth")
importlib.reload(_other)

# 3) Grab the functions / class you need
run_jafar        = _other.run_jafar
run_bsfp         = _other.run_bsfp
run_bsfp_on_data = _other.run_bsfp_on_data
run_bsfp_predict = _other.run_bsfp_predict
MultiViewCV      = _other.MultiViewCV

def load_modules():
    """Ensure all AMP‐related and multimodal methods are on the namespace."""

    # 2) Dynamically import AMP‐related modules
    global amp, pca_pack, preprocessing, emp_bayes, hierarchical, pipeline
    amp            = importlib.import_module("amp")
    pca_pack       = importlib.import_module("pca_pack")
    preprocessing  = importlib.import_module("preprocessing")
    emp_bayes      = importlib.import_module("emp_bayes")
    hierarchical   = importlib.import_module("hierarchical_clustering_modalities")
    pipeline       = importlib.import_module("complete_pipeline")

    # 3) Reload them to pick up any changes
    for mod in (amp, pca_pack, preprocessing, emp_bayes, hierarchical, pipeline):
        importlib.reload(mod)

    # 4) Expose key AMP classes/functions
    global ebamp_multimodal, MultiModalityPCA, MultiModalityPCADiagnostics
    global ClusterEmpiricalBayes, ModalityClusterer
    global MultimodalPCAPipeline, MultimodalPCAPipelineClustering

    ebamp_multimodal              = amp.ebamp_multimodal
    MultiModalityPCA              = pca_pack.MultiModalityPCA
    MultiModalityPCADiagnostics   = preprocessing.MultiModalityPCADiagnostics
    ClusterEmpiricalBayes         = emp_bayes.ClusterEmpiricalBayes
    ModalityClusterer             = hierarchical.ModalityClusterer
    MultimodalPCAPipeline         = pipeline.MultimodalPCAPipelineSimulation
    MultimodalPCAPipelineClustering = pipeline.MultimodalPCAPipelineClusteringSimulation

def generate_rademacher(shape):
    return np.random.choice([-1, 1], size=shape)

def run_prediction_experiment(n, p_list, r_list, num_trials, amp_iters):
    results = {
        'AMP_clustered': [], 
        'JAFAR': [], 
        #'BSFP': [], 
        #'MultiViewCV': []
        'MultiViewCV_ridge': [],
        'MultiViewCV_lasso': []
    }

    for t in range(num_trials):
        print(f"\n=== Trial {t+1}/{num_trials} for n={n} ===", flush=True)

        # 1) Simulate latent U’s
        U1 = generate_rademacher((n, r_list[0]))
        U2 = np.hstack([U1[:, :r_list[0]], generate_rademacher((n, r_list[1] - r_list[0]))])
        U3 = generate_rademacher((n, r_list[2]))

        U_true = [U1, U2, U3]

        beta = generate_rademacher(sum(r_list))

        # # introduce correlation between U1 and U2 first column
        # eps = np.random.randn(n)
        # U2_col0 = rho * U1[:, 0] + np.sqrt(1 - rho**2) * eps
        # U2_col0 = U2_col0.reshape(-1, 1)
        # if r_list[1] > 1:
        #     U2_rest = generate_rademacher((n, r_list[1] - 1))
        #     U2 = np.hstack([U2_col0, U2_rest])
        # else:
        #     U2 = U2_col0
        # U3 = generate_rademacher((n, r_list[2]))

        #U_true = [U1, U2, U3]

        # 2) Simulate V’s and singular values
        V1 = generate_rademacher((p_list[0], r_list[0]))
        V2 = generate_rademacher((p_list[1], r_list[1]))
        V3 = generate_rademacher((p_list[2], r_list[2]))
        D1 = np.diag([2 * (i+1) for i in range(r_list[0])])
        D2 = np.diag([2 * (i+1) for i in range(r_list[1])])
        D3 = np.diag([2 * (i+1) for i in range(r_list[2])])

        # 3) Generate noise and data matrices X1, X2, X3
        Z1 = np.random.randn(n, p_list[0]) / np.sqrt(n)
        Z2 = np.random.randn(n, p_list[1]) / np.sqrt(n)
        Z3 = np.random.randn(n, p_list[2]) / np.sqrt(n)
        X1 = (1/n) * U1 @ D1 @ V1.T + Z1
        X2 = (1/n) * U2 @ D2 @ V2.T + Z2
        X3 = (1/n) * U3 @ D3 @ V3.T + Z3
        Xs = [X1, X2, X3]

        scalers = []
        Xs_scaled = []

        for Xi in Xs:
            scaler = StandardScaler()
            Xi_scaled = scaler.fit_transform(Xi)   # center & scale each column
            Xs_scaled.append(Xi_scaled)
            scalers.append(scaler)                # save if you need to transform test‐side

        Xs_t = [X1.T, X2.T, X3.T]
        K_list = r_list

        U_concat = np.hstack(U_true)
        #noise = 0.01 * np.random.randn(n)
        noise = 0.5 * np.random.randn(n)
        y_train = U_concat @ beta + noise

        # # 4) Simulate nonlinear response y_train
        # beta = generate_rademacher(sum(r_list))
        # beta1 = beta[:r_list[0]]
        # beta2 = beta[r_list[0] : r_list[0] + r_list[1]]
        # beta3 = beta[-r_list[2] :]

        # lin_part    = U3 @ beta3
        # quad_input  = (U1 @ beta1) + (U2 @ beta2)
        # nonlin_part = quad_input ** 2
        # noise = 0.1 * np.random.randn(n)
        # y_train = nonlin_part + lin_part + noise

        # 5) Generate test data analogously
        n_test = n // 10
        U1_t = generate_rademacher((n_test, r_list[0]))
        U2_t = np.hstack([U1_t[:, :r_list[0]], generate_rademacher((n_test, r_list[1] - r_list[0]))])
        U3_t = generate_rademacher((n_test, r_list[2]))

        U_test = [U1_t, U2_t, U3_t]

        # U2_t_col0 = rho * U1_t[:, 0] + np.sqrt(1 - rho**2) * np.random.randn(n_test)
        # U2_t_col0 = U2_t_col0.reshape(-1, 1)
        # if r_list[1] > 1:
        #     U2_t = np.hstack([U2_t_col0, generate_rademacher((n_test, r_list[1] - 1))])
        # else:
        #     U2_t = U2_t_col0
        # U3_t = generate_rademacher((n_test, r_list[2]))
        # U_test = [U1_t, U2_t, U3_t]

        Z1_t = np.random.randn(n_test, p_list[0]) / np.sqrt(n)
        Z2_t = np.random.randn(n_test, p_list[1]) / np.sqrt(n)
        Z3_t = np.random.randn(n_test, p_list[2]) / np.sqrt(n)
        X1_t = (1/n) * U1_t @ D1 @ V1.T + Z1_t
        X2_t = (1/n) * U2_t @ D2 @ V2.T + Z2_t
        X3_t = (1/n) * U3_t @ D3 @ V3.T + Z3_t
        Xs_test = [X1_t, X2_t, X3_t]
        Xs_test_scaled = [scalers[i].transform(Xi_test) 
                  for i, Xi_test in enumerate(Xs_test)]
        Xs_test_t = [X1_t.T, X2_t.T, X3_t.T]

        #y_test = np.hstack(U_test) @ beta + 0.01 * np.random.randn(n_test)
        y_test = np.hstack(U_test) @ beta + 0.5 * np.random.randn(n_test)

        # lin_part_t   = U3_t @ beta3
        # quad_input_t = (U1_t @ beta1) + (U2_t @ beta2)
        # nonlin_t     = quad_input_t ** 2
        # y_test = nonlin_t + lin_part_t + 0.1 * np.random.randn(n_test)

        # --- AMP (clustered) ---
        print("Running AMP…")
        amp_cluster = MultimodalPCAPipelineClustering()
        amp_cluster.y_train = y_train
        amp_cluster.relation = "non-linear"
        amp_cluster.denoise_amp(Xs, K_list, compute_clusters=True, num_clusters=2, amp_iters=amp_iters)
        _, y_pred_amp = pipeline.predict_from_test_data(Xs_test, amp_cluster.amp_results, n, relation="non-linear")
        results['AMP_clustered'].append(np.mean((y_test - y_pred_amp) ** 2))
        print("AMP MSE:", np.mean((y_test - y_pred_amp) ** 2))

        # --- MultiViewCV (Ridge-based multiview via R) ---
        print("Running MVCV with ridge…")
        mvcv_ridge = MultiViewCV(rhos=[0.01, 0.05, 0.1, 0.5, 1.0], nfolds=10, seed=42, type_alg="ridge")
        mvcv_ridge.fit(X_list=Xs, y=y_train)
        _, mse_mvcv_ridge = mvcv_ridge.fit_predict(Xs, y_train, Xs_test, y_test)
        results['MultiViewCV_ridge'].append(mse_mvcv_ridge)
        print("MVCV MSE Ridge:", mse_mvcv_ridge)

        # --- MultiViewCV (LASSO-based multiview via R) ---
        print("Running MVCV with lasso…")
        mvcv_lasso = MultiViewCV(rhos=[0.01, 0.05, 0.1, 0.5, 1.0], nfolds=10, seed=42, type_alg="lasso")
        mvcv_lasso.fit(X_list=Xs, y=y_train)
        _, mse_mvcv_lasso = mvcv_lasso.fit_predict(Xs, y_train, Xs_test, y_test)
        results['MultiViewCV_lasso'].append(mse_mvcv_lasso)
        print("MVCV MSE LASSO:", mse_mvcv_lasso)

        # # --- MultiViewCV (Ridge-based multiview via R) ---
        # print("Running MVCV…")
        # mvcv = MultiViewCV(rhos=[0.01, 0.05, 0.1, 0.5, 1.0], nfolds=10, seed=42)
        # mvcv.fit(X_list=Xs, y=y_train)
        # _, mse_mvcv = mvcv.fit_predict(Xs, y_train, Xs_test, y_test)
        # results['MultiViewCV'].append(mse_mvcv)
        # print("MVCV MSE:", mse_mvcv)

        # --- JAFAR ---
        print("Running JAFAR…")
        out_jafar = run_jafar(
            X_list=Xs, y_train=y_train,
            X_list_test=Xs_test,
            nMCMC=2000, nBurnIn=500, nThin=1,
            Kmax=5, Kmax_m=[3,3,3], K0 = 5, K0_m = [3,3,3],seed=123
        )
        y_jafar = out_jafar['y_test_pred'].mean(axis=1)
        results['JAFAR'].append(np.mean((y_test - y_jafar) ** 2))
        print("JAFAR MSE:", np.mean((y_test - y_jafar) ** 2))


        # --- BSFP ---
        # Use [joint_rank] + r_list for bsfp
        # print("Running BSFP…")
        # bsfp_out = run_bsfp_on_data(
        #     X_list=Xs_t, y_train=y_train,
        #     ranks=[1] + r_list,
        #     s2nX=[1.0, 1.0, 1.0], s2nY=1.0,
        #     response="continuous", sparsity=False,
        #     nsample=1000, iters_burnin=list(range(501,1001)), seed=123
        # )
        # bsfp_pred = run_bsfp_predict(
        #     bsfp_fit=bsfp_out['fit'],
        #     test_data=Xs_test_t,
        #     Y_test=y_test,
        #     nsample=1000, progress=False
        # )
        # # bsfp.predict returns a dict; extract EY.draw (list of draws)
        # EY = np.vstack([np.asarray(d).ravel() for d in bsfp_pred['EY.draw']])
        # y_bsfp = EY.mean(axis=0)
        # results['BSFP'].append(np.mean((y_test - y_bsfp) ** 2))
        # print("BSFP MSE:", np.mean((y_test - y_bsfp) ** 2))


    # average across trials
    return {method: np.mean(mses) for method, mses in results.items()}

def main():
    if len(sys.argv) != 2:
        print("Usage: python ... <n>"); sys.exit(1)
    n = int(sys.argv[1])
    load_modules()

    # define dims
    gamma = [2.75, 3.0, 1.25]
    r_list = [1, 2, 1]
    p_list = [int(g * n) for g in gamma]

    print(f"Running comparison for n={n}")
    res = run_prediction_experiment(n, p_list, r_list, num_trials=30, amp_iters=15)
    print("Results:", res)

    df = pd.DataFrame([{"n": n, **res}])
    os.makedirs("Results", exist_ok=True)
    out = f"Results/jafar_pred_both_meth/pred_comp_n_{n}.csv"
    df.to_csv(out, index=False)
    print("Saved to", out)


if __name__ == "__main__":
    main()