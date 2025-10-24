import os
import numpy as np
import pandas as pd

# rpy2 imports
import rpy2.robjects as ro
from rpy2.robjects import r, pandas2ri, numpy2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import vectors


# Activate NumPy↔R and pandas↔R converters
numpy2ri.activate()
pandas2ri.activate()

def _source_jafar_R_files():
    """
    Source all of the JAFAR R scripts from the hard‐coded folder "Python_scripts/"
    (which is assumed to live in the notebook’s cwd). After this call,
    functions like gibbs_JAFAR_CUSP, jafar_preprocess_X, etc. will exist in R.
    """
    # Here we hardcode the path to the R‐scripts directory:
    r_dir = "/home/sagnik/Research/Hierarchical_AMP/Python_scripts"

    r_files = [
        "JAFAR_D-CUSP_gibbs_sampler.R",
        "JAFAR_D-CUSP_initialization.R",
        "JAFAR_D-CUSP_preprocessing.R",
        "JAFAR_D-CUSP_updates.R",
        "JAFAR_D-CUSP_postprocessing.R",
        "JAFAR_D-CUSP_predictions.R",
        "JAFAR_D-CUSP_plots.R"
    ]

    for fname in r_files:
        r_path = os.path.join(r_dir, fname)
        if not os.path.isfile(r_path):
            raise FileNotFoundError(f"Missing expected R file: {r_path}")
        ro.r(f'source("{r_path}")')

    # Verify that key R functions are now available:
    for fun in ["gibbs_JAFAR_CUSP", "jafar_preprocess_X", "y_pred_JAFAR", "coeff_JAFAR", "postprocess_JAFAR"]:
        if fun not in ro.r("ls()"):
            raise RuntimeError(f"R function '{fun}' not found after sourcing.")

# Source immediately on import
_source_jafar_R_files()

# Load any additional R packages that JAFAR relies on (some functions expect these to be attached):
_ro = ro.r
_ro('library(truncnorm)')
_ro('library(Hmisc)')
_ro('library(stats)')
_ro('library(caret)')         # for preProcess, etc.
_ro('library(Rcpp)')
_ro('library(infinitefactor)')
_ro('library(knitr)')
_ro('library(rstudioapi)')
_ro('library(ggplot2)')
_ro('library(reshape2)')
_ro('library(scales)')
_ro('library(fields)')
_ro('library(svMisc)')
_ro('library(MASS)')


# JAFAR from David Dunson's paper

def run_jafar(
    X_list,
    y_train,
    X_list_test=None,
    nMCMC=1000,
    nBurnIn=500,
    nThin=10,
    Kmax=30,
    Kmax_m=None,
    K0=None,
    K0_m=None,
    seed=123
):
    """
    Runs JAFAR (D-CUSP) by calling the R functions from Python.  Each modality in X_list is 
    first wrapped as a pandas DataFrame so that its R equivalent has valid column names.
    
    Returns a dictionary with:
      - 'ris_MCMC'        : the raw R object returning MCMC samples from gibbs_JAFAR_CUSP
      - 'y_train_pred'    : NumPy array of in-sample predictions
      - 'y_test_pred'     : NumPy array of out-of-sample predictions (or None if no test set)
      - 'coeff'           : pandas DataFrame of inferred regression coefficients
      - 'shared_loadings' : NumPy array of rotated shared loadings (or None)
    """
    # Ensure modality dimensions are consistent:
    M = len(X_list)
    n = X_list[0].shape[0]
    for Xi in X_list:
        if Xi.shape[0] != n:
            raise ValueError("All X_list modalities must have the same number of rows")

    if Kmax_m is None:
        Kmax_m = [20] * M
    elif len(Kmax_m) != M:
        raise ValueError("Length of Kmax_m must equal the number of modalities M")

    # ──────────────── Convert each X_list[i] to a pandas DataFrame with column names ────────────────
    # This guarantees that, when rpy2 converts to R, each matrix has valid dimnames.
    dfs_train = []
    for i, Xi in enumerate(X_list):
        p_i = Xi.shape[1]
        colnames = [f"V{j+1}" for j in range(p_i)]
        df = pd.DataFrame(Xi, columns=colnames)
        dfs_train.append(df)

    # Package them into an R list (ListVector) of data.frames
    with localconverter(ro.default_converter + pandas2ri.converter):
        r_matrices_train = [ro.conversion.py2rpy(df) for df in dfs_train]
    r_X_list = vectors.ListVector({ f"x{i+1}": r_matrices_train[i] for i in range(M) })

    # ──────────────── Do the same for the test set, if provided ────────────────
    if X_list_test is not None:
        dfs_test = []
        for i, Xti in enumerate(X_list_test):
            p_i = Xti.shape[1]
            colnames = [f"V{j+1}" for j in range(p_i)]
            df_t = pd.DataFrame(Xti, columns=colnames)
            dfs_test.append(df_t)

        with localconverter(ro.default_converter + pandas2ri.converter):
            r_matrices_test = [ro.conversion.py2rpy(df_t) for df_t in dfs_test]
        r_X_list_test = vectors.ListVector({ f"x{i+1}": r_matrices_test[i] for i in range(M) })
    else:
        r_X_list_test = ro.NULL

    # ──────────────── Call the R preprocessing function jafar_preprocess_X ────────────────
    # We pass in the “copula = FALSE” flag (BooleanVector of length 1)
    r_copula = ro.BoolVector([False])
    if r_X_list_test is not ro.NULL:
        preprocess_res = ro.globalenv["jafar_preprocess_X"](r_X_list, r_X_list_test, r_copula)
        r_Zm      = preprocess_res.rx2("Z_m")
        r_Zm_test = preprocess_res.rx2("Z_m_test")

        for i in range(M):
            # extract the i‐th element (an R matrix)
            r_Zm_i = r_Zm_test.rx2(i+1)   # rx2(1) is [[1]], rx2(2) is [[2]], etc.
            with localconverter(ro.default_converter + numpy2ri.converter):
                Zm_i_np = np.array(r_Zm_i)
            print(f"DEBUG: modality {i+1}, Z_m[[{i+1}]] has shape {Zm_i_np.shape}")
    else:
        preprocess_res = ro.globalenv["jafar_preprocess_X"](r_X_list, ro.NULL, r_copula)
        r_Zm      = preprocess_res.rx2("Z_m")
        r_Zm_test = ro.NULL

        with localconverter(ro.default_converter + numpy2ri.converter):
            Zm_np = np.array(r_Zm)

        print("DEBUG: Z_m (NumPy) has shape", Zm_np.shape)

    # ──────────────── Prepare arguments for gibbs_JAFAR_CUSP ────────────────
    is_binary = bool(np.all(np.logical_or(y_train == 0, y_train == 1)))
    r_binary  = ro.BoolVector([is_binary])
    r_n       = ro.IntVector([n])
    r_M       = ro.IntVector([M])
    p_m       = [X_list[i].shape[1] for i in range(M)]
    r_p_m     = ro.IntVector(p_m)
    r_seed    = ro.IntVector([seed])
    r_nMCMC   = ro.IntVector([nMCMC])
    r_nBurnIn = ro.IntVector([nBurnIn])
    r_nThin   = ro.IntVector([nThin])
    r_Kmax    = ro.IntVector([Kmax])
    r_Kmax_m  = ro.IntVector(Kmax_m)
    r_K0  = ro.IntVector([K0])
    r_K0_m  = ro.IntVector(K0_m)
    r_y_train = ro.FloatVector(y_train)

    # ──────────────── Call the Gibbs sampler in R ────────────────
    gibbs_fun  = ro.globalenv["gibbs_JAFAR_CUSP"]

    print("DEBUG: M (num modalities) =", M)
    print("DEBUG: Kmax             =", Kmax,      type(Kmax))
    print("DEBUG: Kmax_m (length)   =", Kmax_m,     "length =", len(Kmax_m))
    print("DEBUG: y_train length    =", len(y_train))
    
    r_ris_MCMC = gibbs_fun(
    r_y_train,   # 1: y
    r_Zm,        # 2: X_m (the preprocessed Z_m list)
    r_n,         # 3: n
    r_M,         # 4: M
    r_p_m,       # 5: p_m
    r_binary,    # 6: binary_y
    r_seed,      # 7: seed
    r_nMCMC,     # 8: nMCMC
    r_nBurnIn,   # 9: nBurnIn
    r_nThin,     # 10: nThin
    r_Kmax,      # 11: Kmax
    r_Kmax_m,     # 12: Kmax_m
    r_K0,        # 13: K0
    r_K0_m       # 14: K0_m
    # (any further hyper‐parameters would come after these)
)

    # ──────────────── Extract train‐set predictions via y_pred_JAFAR ────────────────
    y_pred_fun   = ro.globalenv["y_pred_JAFAR"]
    r_y_pred_trn = y_pred_fun(r_Zm, r_ris_MCMC)
    with localconverter(ro.default_converter + numpy2ri.converter):
        y_train_pred = np.array(r_y_pred_trn)

    # ──────────────── If test set was provided, extract out‐of‐sample predictions ────────────────
    if (X_list_test is not None) and (r_Zm_test is not ro.NULL):
        r_y_pred_t = y_pred_fun(r_Zm_test, r_ris_MCMC)
        with localconverter(ro.default_converter + numpy2ri.converter):
            y_test_pred = np.array(r_y_pred_t)
    else:
        y_test_pred = None

    # ──────────────── Extract regression coefficients via coeff_JAFAR (an R data.frame) ────────────────
    coeff_fun = ro.globalenv["coeff_JAFAR"]
    r_coeff   = coeff_fun(r_ris_MCMC)
    # Directly convert the R data.frame into a pandas DataFrame:
    with localconverter(ro.default_converter + pandas2ri.converter):
        coeff_df = ro.conversion.rpy2py(r_coeff)

    # ──────────────── Postprocess shared loadings, if any ────────────────
    post_fun   = ro.globalenv["postprocess_JAFAR"]
    r_post     = post_fun(r_ris_MCMC)
    shared_ld  = None
    if "rotated_shared_loadings" in list(r_post.names):
        # Convert that R matrix to numpy:
        with localconverter(ro.default_converter + numpy2ri.converter):
            shared_ld = np.array(r_post.rx2("rotated_shared_loadings"))

    return {
        "ris_MCMC"        : r_ris_MCMC,
        "y_train_pred"    : y_train_pred,
        "y_test_pred"     : y_test_pred,
        "coeff"           : coeff_df,
        "shared_loadings" : shared_ld
    }