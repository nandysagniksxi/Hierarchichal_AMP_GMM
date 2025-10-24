import os
import numpy as np
import pandas as pd

# rpy2 imports
import rpy2.robjects as ro
from rpy2.robjects import r, pandas2ri, numpy2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects import vectors
from rpy2.robjects.vectors import FloatVector, IntVector, StrVector, BoolVector, ListVector
from rpy2.robjects import default_converter
from rpy2.robjects import globalenv

from rpy2.robjects.packages import importr

BSFP = importr("BSFP")

# Correctly cache the functions
_bsfp_data  = BSFP.bsfp_data
_bsfp_fit   = BSFP.bsfp
_bsfp_align = BSFP.match_align_bsfp
_bsfp_sum   = BSFP.summarize_factors
_bsfp_predict = BSFP.bsfp_predict


# Activate NumPy↔R and pandas↔R converters
numpy2ri.activate()
pandas2ri.activate()


# Implement JAFAR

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
_ro('library(BSFP)')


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
            #print(f"DEBUG: modality {i+1}, Z_m[[{i+1}]] has shape {Zm_i_np.shape}")
    else:
        preprocess_res = ro.globalenv["jafar_preprocess_X"](r_X_list, ro.NULL, r_copula)
        r_Zm      = preprocess_res.rx2("Z_m")
        r_Zm_test = ro.NULL

        with localconverter(ro.default_converter + numpy2ri.converter):
            Zm_np = np.array(r_Zm)

        #print("DEBUG: Z_m (NumPy) has shape", Zm_np.shape)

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

    #print("DEBUG: M (num modalities) =", M)
    #print("DEBUG: Kmax             =", Kmax,      type(Kmax))
    #print("DEBUG: Kmax_m (length)   =", Kmax_m,     "length =", len(Kmax_m))
    #print("DEBUG: y_train length    =", len(y_train))
    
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

# Run BSFP

# cache R functions once
def run_bsfp(
    p_vec,
    n,
    ranks,
    s2nX=None,
    s2nY=None,
    response="continuous",
    sparsity=False,
    nsample=2000,
    iters_burnin=None,
    seed=123
):
    """
    Runs BSFP with nninit=FALSE. Returns dict with:
      - 'summary': pandas DataFrame from summarize_factors
      - 'aligned': R object from match_align_bsfp
      - 'fit':     R object from bsfp
      - 'data':    R object data.c1
    """
    # 1) Validate
    q = len(p_vec)
    if len(ranks) != q + 1:
        raise ValueError("`ranks` must have length q+1")
    if not isinstance(iters_burnin, (list, tuple)):
        raise ValueError("`iters_burnin` must be a list of indices")

    # 2) Push scalars/vectors into R
    globalenv.update({
        "p_vec":    IntVector(p_vec),
        "n":        IntVector([n]),
        "ranks":    IntVector(ranks),
        "response": StrVector([response]),
        "sparsity": BoolVector([sparsity]),
        "nsample":  IntVector([nsample]),
        "burnin":   IntVector(iters_burnin)
    })
    ro.r(f"set.seed({seed})")
    globalenv["s2nX"] = FloatVector(s2nX) if s2nX is not None else ro.r("NULL")
    globalenv["s2nY"] = FloatVector([s2nY]) if s2nY is not None else ro.r("NULL")

    # 3) Simulate data & fit
    _bsfp_data(
        p_vec=globalenv["p_vec"], n=globalenv["n"], ranks=globalenv["ranks"],
        s2nX=globalenv["s2nX"], s2nY=globalenv["s2nY"],
        response=globalenv["response"], sparsity=globalenv["sparsity"]
    )
    fit = _bsfp_fit(
        data=BSFP.getElement(globalenv["data.c1"], "data"),
        Y=   BSFP.getElement(globalenv["data.c1"], "Y"),
        nninit=False,
        model_params=ro.r("list()"),
        ranks=globalenv["ranks"],
        nsample=globalenv["nsample"]
    )

    # 4) Align & summarize
    aligned = _bsfp_align(
        BSFP_fit=fit,
        y=BSFP.getElement(globalenv["data.c1"], "Y"),
        model_params=fit.rx2("model_params"),
        p_vec=globalenv["p_vec"],
        iters_burnin=globalenv["burnin"]
    )
    summary = _bsfp_sum(
        data=fit.rx2("data"),
        Y=fit.rx2("Y"),
        iters_burnin=globalenv["burnin"],
        aligned_results=aligned,
        ranks=fit.rx2("ranks"),
        tau2_draw=fit.rx2("tau2.draw")
    )

    # 5) Return results
    with localconverter(default_converter + pandas2ri.converter):
        summary_df = ro.conversion.rpy2py(summary)
    return {
        "summary": summary_df,
        "aligned": aligned,
        "fit":     fit,
        "data":    globalenv["data.c1"]
    }

def run_bsfp_on_data(
    X_list,
    y_train,
    ranks,
    s2nX=None,
    s2nY=None,
    response="continuous",
    sparsity=False,
    nsample=2000,
    iters_burnin=None,
    seed=123
):
    """
    Fits BSFP to user‐provided multimodal data (X_list, y_train) without simulating.
    Returns dict with 'summary', 'aligned', 'fit', 'data'.
    """
    # 1) Validate inputs
    q = len(X_list)
    if len(ranks) != q + 1:
        raise ValueError(f"'ranks' must have length {q+1}")
    if not isinstance(iters_burnin, (list, tuple)):
        raise ValueError("iters_burnin must be a list of post‐burn‐in indices")

    # 2) Push basic args
    globalenv["ranks"]    = IntVector(ranks)
    globalenv["response"] = StrVector([response])
    globalenv["sparsity"] = BoolVector([sparsity])
    globalenv["nsample"]  = IntVector([nsample])
    globalenv["burnin"]   = IntVector(iters_burnin)
    ro.r(f"set.seed({seed})")
    globalenv["s2nX"] = FloatVector(s2nX) if s2nX is not None else ro.r("NULL")
    globalenv["s2nY"] = FloatVector([s2nY]) if s2nY is not None else ro.r("NULL")

    # 3) Convert X_list → R matrix-of-lists
    with localconverter(default_converter + numpy2ri.converter):
        globalenv["data_train"] = ro.conversion.py2rpy(X_list)

    # 4) Wrap y_train
    if y_train is None:
        globalenv["Y_train_R"] = ro.r("NULL")
    else:
        globalenv[".y_raw"] = FloatVector(y_train.tolist())
        ro.r("Y_train_R <- matrix(list(.y_raw), nrow=1, ncol=1)")

    # 5) Default hyperparameters
    error_vars    = [1.0]*q
    joint_var     = 1000.0
    indiv_vars    = [1.0]*q
    beta_vars     = [1.0]*(q+2)
    response_vars = [1.0,1.0]
    model_params = ListVector({
        "error_vars":    FloatVector(error_vars),
        "joint_var":     FloatVector([joint_var]),
        "indiv_vars":    FloatVector(indiv_vars),
        "beta_vars":     FloatVector(beta_vars),
        "response_vars": FloatVector(response_vars)
    })
    globalenv["model_params_R"] = model_params

    # 6) Fit BSFP (no simulation)
    fit = _bsfp_fit(
        data         = globalenv["data_train"],
        Y            = globalenv["Y_train_R"],
        nninit       = True,
        model_params = globalenv["model_params_R"],
        ranks        = globalenv["ranks"],
        nsample      = globalenv["nsample"],
        progress     = True
    )

    # 7) Define 'r' and 'r.vec' for match_align_bsfp()
    ranks_r = list(fit.rx2("ranks"))
    globalenv["r"]     = IntVector([ranks_r[0]])
    globalenv["r.vec"] = IntVector(ranks_r[1:])

    # 8) Align posterior draws
    aligned = _bsfp_align(
        BSFP_fit      = fit,
        y             = globalenv["Y_train_R"],
        model_params  = fit.rx2("model_params"),
        p_vec         = IntVector([X.shape[0] for X in X_list]),
        iters_burnin  = globalenv["burnin"]
    )

    # 9) Summarize aligned factors
    summary = _bsfp_sum(
        data            = globalenv["data_train"],
        Y               = globalenv["Y_train_R"],
        iters_burnin    = globalenv["burnin"],
        aligned_results = aligned,
        ranks           = fit.rx2("ranks"),
        tau2_draw       = fit.rx2("tau2.draw")
    )

    # 10) Convert summary to pandas and return
    with localconverter(default_converter + pandas2ri.converter):
        summary_df = ro.conversion.rpy2py(summary)

    return {
        "summary": summary_df,
        "aligned": aligned,
        "fit":     fit,
        "data":    globalenv["data_train"]
    }


def run_bsfp_predict(
    bsfp_fit,
    test_data: list[np.ndarray],
    Y_test=None,
    model_params=None,
    nsample: int = 2000,
    progress: bool = False,
    starting_values=None
) -> dict:
    """
    Given a fitted BSFP object, run bsfp.predict on held‐out test data.
    Returns all elements from bsfp.predict(), plus original test_data/Y_test.
    """
    # 1) Push fit into R
    globalenv["bsfp_fit_R"] = bsfp_fit

    # 2) Convert test_data to R matrix-of-lists
    # with localconverter(default_converter + numpy2ri.converter):
    #     # test_data: Python list of numpy arrays -> R list of matrices
    #     globalenv["test_data_R"] = ro.conversion.py2rpy(test_data)

    with localconverter(default_converter + numpy2ri.converter):
        r_mats = [ro.conversion.py2rpy(arr) for arr in test_data]
    r_list = ListVector({str(i+1): r_mats[i] for i in range(len(r_mats))})
    globalenv["test_data_R"] = ro.r["matrix"](r_list, nrow=len(r_mats), ncol=1)

    # 3) Wrap Y_test as 1×1 list-matrix
    if Y_test is None:
        globalenv["Y_test_R"] = ro.r("NULL")
    else:
        globalenv[".Yraw"] = FloatVector([float(v) for v in Y_test])
        ro.r("Y_test_R <- matrix(list(.Yraw), nrow=1, ncol=1)")

    # 4) Push model_params
    if model_params is None:
        globalenv["model_params_R"] = ro.r("NULL")
    else:
        mp = {k: FloatVector(v) for k, v in model_params.items()}
        globalenv["model_params_R"] = ListVector(mp)

    # 5) Push nsample & progress flag
    globalenv["nsample_R"] = IntVector([nsample])
    globalenv["progress_R"] = BoolVector([progress])

    # 6) Wrap starting_values or NULL
    if starting_values is None:
        globalenv["starting_values_R"] = ro.r("NULL")
    else:
        sv = {}
        for key in ("V", "U", "W", "Vs"):
            with localconverter(default_converter + numpy2ri.converter):
                blocks = [ro.conversion.py2rpy(a) for a in starting_values[key]]
            sv[key] = ListVector({str(i+1): blocks[i] for i in range(len(blocks))})
        globalenv["starting_values_R"] = ListVector(sv)

    # 7) Call bsfp.predict
    pred_res = _bsfp_predict(
        bsfp_fit        = globalenv["bsfp_fit_R"],
        test_data       = globalenv["test_data_R"],
        Y_test          = globalenv["Y_test_R"],
        model_params    = globalenv["model_params_R"],
        nsample         = globalenv["nsample_R"],
        progress        = globalenv["progress_R"],
        starting_values = globalenv["starting_values_R"]
    )

    # 8) Convert the R names to Python str, then extract
    names = [str(n) for n in pred_res.names]
    out = {}
    for name in names:
        if name in ("test_data", "Y_test"):
            continue
        out[name] = pred_res.rx2(name)

    # 9) Echo back original inputs
    out["test_data"] = test_data
    out["Y_test"]    = Y_test

    return out


### Multiview Regression with appropriate elastic net scaling #####

class MultiViewCV:
    def __init__(self, rhos, nfolds=10, seed=None, type_alg="lasso"):
        numpy2ri.activate()
        importr("multiview")
        if seed is not None:
            ro.r(f"set.seed({int(seed)})")
        self.rhos    = np.array(rhos)
        self.nfolds  = int(nfolds)
        self.type_alg = type_alg.lower()
        if self.type_alg not in ("lasso","ridge"):
            raise ValueError("type_alg must be 'lasso' or 'ridge'")
        # map to glmnet alpha: lasso → 1, ridge → 0
        self.alpha   = 1.0 if self.type_alg=="lasso" else 0.0
        self.best_   = None
        self._fitted = False


    def fit(self, X_list, y):
        # 1) record sample size
        n = X_list[0].shape[0]
        self.n_samples = n

        # p_vec = [X.shape[1] for X in X_list]
        # pf    = FloatVector(
        #     np.concatenate([np.repeat(1.0/p, p) for p in p_vec])
        # )

        if self.type_alg == "lasso":
            pen_scalar = 1.0 / n
        else:  # ridge
            pen_scalar = 1.0 / n

        # 2) compute group‐wise penalty.factor:
        #    each view m gets weight 1/sqrt(p_m) for its p_m coeffs
        p_vec = [X.shape[1] for X in X_list]
        pf    = FloatVector(
            np.concatenate([np.repeat(pen_scalar, p) for p in p_vec])
        )

        # 3) push data to R
        with localconverter(default_converter + numpy2ri.converter):
            globalenv["x_list"]       = ListVector({f"V{i+1}": X for i, X in enumerate(X_list)})
            globalenv["y"]            = FloatVector(y)
            globalenv["penalty_factor"]= pf
            globalenv["alpha_val"] = FloatVector([self.alpha])

        best = {"rho": None, "lambda": None, "cvm": np.inf, "cv_obj": None}

        for rho in self.rhos:
            # 4) push rho and nfolds
            globalenv["rho_val"]  = FloatVector([rho])
            globalenv["nfolds"]   = IntVector([self.nfolds])

            # 5) single CV run with penalty.factor
            ro.r("""
              cvobj <- cv.multiview(
                x_list,
                y,
                family         = gaussian(),
                rho            = rho_val,
                alpha          = alpha_val,
                nfolds         = nfolds,
                penalty.factor = penalty_factor,
                standardize    = FALSE,
                intercept      = FALSE
              )
            """)

            cvobj = globalenv["cvobj"]

            # 6) pull out CV‐error and λ_min
            with localconverter(default_converter + numpy2ri.converter):
                cvm     = np.array(cvobj.rx2("cvm"))
                lam_min = float(cvobj.rx2("lambda.min")[0])

            idx = np.argmin(cvm)
            if cvm[idx] < best["cvm"]:
                best.update({
                    "rho":    rho,
                    "lambda": lam_min,
                    "cvm":    float(cvm[idx]),
                    "cv_obj": cvobj
                })

        self.best_   = best
        self._fitted = True
        return self

    def predict(self, X_list, pred_type="response"):
        if not self._fitted:
            raise RuntimeError("Call fit(...) before predict(...)")

        with localconverter(default_converter + numpy2ri.converter):
            globalenv["xnew"] = ListVector({f"V{i+1}": X_list[i]
                                            for i in range(len(X_list))})
            globalenv["ptype"] = StrVector([pred_type])

        # pass exactly the CV‐chosen, already‐scaled lambda
        globalenv["s_R"] = FloatVector([self.best_["lambda"]])
        ro.r("""
          preds <- predict(
            cvobj,
            newx = xnew,
            s    = s_R,
            type = ptype
          )
        """)
        with localconverter(default_converter + numpy2ri.converter):
            return np.array(globalenv["preds"])

    def score(self, X_list, y_true):
        y_pred = self.predict(X_list, pred_type="response").ravel()
        return float(np.mean((y_pred - y_true)**2))

    def get_params(self):
        if not self._fitted:
            raise RuntimeError("No fit found; call fit(...) first")
        return {"rho": self.best_["rho"],
                "lambda": self.best_["lambda"],
                "cvm": self.best_["cvm"]}

    def fit_predict(self, X_train, y_train, X_test, y_test):
        self.fit(X_train, y_train)
        y_pred = self.predict(X_test)
        return y_pred, self.score(X_test, y_test)




### Multiview Regression with scaling by n #####

# class MultiViewCV:
#     def __init__(self, rhos, nfolds=5, seed=None):
#         numpy2ri.activate()
#         importr("multiview")
#         if seed is not None:
#             ro.r(f"set.seed({int(seed)})")
#         self.rhos    = np.array(rhos)
#         self.nfolds  = int(nfolds)
#         self.best_   = None
#         self._fitted = False

#     def fit(self, X_list, y):
#         # 1) record sample size
#         n = X_list[0].shape[0]
#         self.n_samples = n
#         p_vec = [X.shape[1] for X in X_list]
#         pf    = FloatVector(
#             np.concatenate([np.repeat(1.0/np.sqrt(p), p) for p in p_vec])
#         )

#         # 2) push data to R
#         with localconverter(default_converter + numpy2ri.converter):
#             globalenv["x_list"] = ListVector({f"V{i+1}": X_list[i]
#                                               for i in range(len(X_list))})
#             globalenv["y"]      = FloatVector(y)
#             globalenv["penalty_factor"]= pf

#         best = {"rho": None, "lambda": None, "cvm": np.inf, "cv_obj": None}

#         for rho in self.rhos:
#             # push rho and nfolds
#             globalenv["rho_val"] = FloatVector([rho])
#             globalenv["nfolds"]  = IntVector([self.nfolds])

#             # 3) first fit a quick multiview to grab the default lambda path
#             ro.r("""
#               tmp_mod <- multiview(
#                 x_list, y,
#                 family    = gaussian(),
#                 rho       = rho_val,
#                 intercept = FALSE,
#                 penalty.factor = penalty_factor,
#                 standardize    = TRUE,
#                 intercept      = FALSE 
#               )
#             """)
#             # extract and scale that path by n
#             with localconverter(ro.default_converter):  
#                 tmp_mod_r = globalenv["tmp_mod"]

#             # now cvobj_r is a ListVector and has .rx2()
#             lam_path = np.array(tmp_mod_r.rx2("lambda"))
#             lam_path_scaled = FloatVector(lam_path * n)
#             globalenv["lam_path_R"] = lam_path_scaled

#             # 4) now run CV using the scaled lambda grid
#             ro.r("""
#               cvobj <- cv.multiview(
#                 x_list, y,
#                 family    = gaussian(),
#                 rho       = rho_val,
#                 lambda    = lam_path_R,
#                 nfolds    = nfolds,
#                 intercept = FALSE
#               )
#             """)
#             cvobj = globalenv["cvobj"]

#             # 5) pull out the CV‐optimal lambda and error
#             with localconverter(default_converter + numpy2ri.converter):
#                 cvm     = np.array(cvobj.rx2("cvm"))
#                 lam_min = float(cvobj.rx2("lambda.min")[0])

#             idx = np.argmin(cvm)
#             if cvm[idx] < best["cvm"]:
#                 best.update({
#                     "rho":    rho,
#                     "lambda": lam_min,
#                     "cvm":    float(cvm[idx]),
#                     "cv_obj": cvobj
#                 })

#         self.best_   = best
#         self._fitted = True
#         return self

#     def predict(self, X_list, pred_type="response"):
#         if not self._fitted:
#             raise RuntimeError("Call fit(...) before predict(...)")

#         with localconverter(default_converter + numpy2ri.converter):
#             globalenv["xnew"] = ListVector({f"V{i+1}": X_list[i]
#                                             for i in range(len(X_list))})
#             globalenv["ptype"] = StrVector([pred_type])

#         # pass exactly the CV‐chosen, already‐scaled lambda
#         globalenv["s_R"] = FloatVector([self.best_["lambda"]])
#         ro.r("""
#           preds <- predict(
#             cvobj,
#             newx = xnew,
#             s    = s_R,
#             type = ptype
#           )
#         """)
#         with localconverter(default_converter + numpy2ri.converter):
#             return np.array(globalenv["preds"])

#     def score(self, X_list, y_true):
#         y_pred = self.predict(X_list, pred_type="response").ravel()
#         return float(np.mean((y_pred - y_true)**2))

#     def get_params(self):
#         if not self._fitted:
#             raise RuntimeError("No fit found; call fit(...) first")
#         return {"rho": self.best_["rho"],
#                 "lambda": self.best_["lambda"],
#                 "cvm": self.best_["cvm"]}

#     def fit_predict(self, X_train, y_train, X_test, y_test):
#         self.fit(X_train, y_train)
#         y_pred = self.predict(X_test)
#         return y_pred, self.score(X_test, y_test)


# class MultiViewCV:
#     def __init__(self, rhos, nfolds=5, seed=None):
#         """
#         rhos    : list or array of candidate rho values
#         nfolds  : number of CV folds
#         seed    : optional RNG seed for R
#         """
#         numpy2ri.activate()
#         importr("multiview")                   # load the package
#         if seed is not None:
#             ro.r(f"set.seed({int(seed)})")
#         self.rhos   = np.array(rhos)
#         self.nfolds = int(nfolds)
#         self.best_  = None                     # will hold best params & model

#     def fit(self, X_list, y):
#         """
#         Grid-search over rhos, for each:
#           1. Runs cv.multiview(...) with family=gaussian() to select best lambda
#           2. Records minimum CV-error and corresponding lambda and rho
#         """
#         # push data to R
#         with localconverter(default_converter + numpy2ri.converter):
#             globalenv["x_list"] = ListVector({f"V{i+1}": X_list[i] for i in range(len(X_list))})
#             globalenv["x"]      = X_list[0]
#             globalenv["y"]      = FloatVector(y)

#         best = {"rho": None, "lambda": None, "cvm": np.inf, "cv_obj": None}

#         for rho in self.rhos:
#             globalenv["rho_val"] = FloatVector([rho])
#             globalenv["nfolds"]  = IntVector([self.nfolds])
#             # include family=gaussian()
#             ro.r("""
#               cvobj <- cv.multiview(
#                 x_list, y,
#                 family   = gaussian(),
#                 rho      = rho_val,
#                 nfolds   = nfolds,
#                 intercept = FALSE
#               )
#             """ )
#             cvobj = globalenv["cvobj"]

#             # extract lambda and cvm
#             with localconverter(default_converter + numpy2ri.converter):
#                 cvm     = np.array(cvobj.rx2("cvm"))
#                 lam_min = float(cvobj.rx2("lambda.min")[0])

#             idx = np.argmin(cvm)
#             if cvm[idx] < best["cvm"]:
#                 best.update({"rho": rho, "lambda": lam_min, "cvm": float(cvm[idx]), "cv_obj": cvobj})

#         self.best_      = best
#         self._fitted    = True
#         self._cv_object = best["cv_obj"]
#         return self

#     def predict(self, X_list, pred_type="response"):
#         """
#         Predict using best cv.multiview model (type = pred_type).
#         """
#         if not getattr(self, "_fitted", False):
#             raise RuntimeError("Call fit(...) before predict(...)")

#         with localconverter(default_converter + numpy2ri.converter):
#             globalenv["xnew"] = ListVector({f"V{i+1}": X_list[i] for i in range(len(X_list))})
#             globalenv["ptype"] = StrVector([pred_type])

#         ro.r("""
#           preds <- predict(
#             cvobj,
#             newx = xnew,
#             s    = cvobj$lambda.min,
#             type = ptype
#           )
#         """ )
#         with localconverter(default_converter + numpy2ri.converter):
#             return np.array(globalenv["preds"])

#     def score(self, X_list, y_true):
#         """
#         Compute MSE on new data.
#         """
#         y_pred = self.predict(X_list, pred_type="response").ravel()
#         return float(np.mean((y_pred - y_true)**2))

#     def get_params(self):
#         """
#         Returns dict with best 'rho', 'lambda', and CV-error 'cvm'.
#         """
#         if self.best_ is None:
#             raise RuntimeError("No fit found; call fit(...) first")
#         return {k: self.best_[k] for k in ("rho", "lambda", "cvm")}

#     def fit_predict(self, X_train, y_train, X_test, y_test):
#         """
#         Fit/train on train set, predict/score on test set.
#         Returns (y_pred, mse).
#         """
#         self.fit(X_train, y_train)
#         y_pred = self.predict(X_test, pred_type="response")
#         mse    = self.score(X_test, y_test)
#         return y_pred, mse