"""
Multi-view data integration and denoising methods:
- AJIVEReconstructor: AJIVE-based joint/individual recovery.
- MCCAJointIndividual: MCCA-based joint/individual decomposition.
- GCCAJointIndividual: GCCA-based decomposition.
- DISCO_SCA: DISCO-SCA via R multiblock package.
- MFAJointIndividual: Multiple Factor Analysis joint/individual recovery.
- HPCA: Hierarchical PCA denoising pipeline.
"""

import numpy as np
from mvlearn.decomposition import AJIVE
from mvlearn.embed import MCCA
from mvlearn.embed import GCCA
from sklearn.decomposition import TruncatedSVD
from scipy.sparse.linalg import svds
from rpy2.rinterface_lib.sexp import NULLType
from sklearn.preprocessing import StandardScaler
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import pandas as pd
import prince

from rpy2 import robjects
from rpy2.robjects import r as R
from rpy2.robjects import numpy2ri, pandas2ri, r, ListVector
from rpy2.robjects.packages import importr
from rpy2.rinterface_lib.embedded import RRuntimeError

# ---- Modern rpy2 conversion setup (replaces numpy2ri.activate()) ----
import rpy2.robjects as ro
from rpy2.robjects import default_converter, conversion
from rpy2.robjects.conversion import localconverter, rpy2py

_converter = default_converter + numpy2ri.converter + pandas2ri.converter
ro.conversion.set_conversion(_converter)
# --------------------------------------------------------------------

# Import the multiblock package
multiblock = importr('multiblock')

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


# Using AJIVE to reconstruct the matrices
class AJIVEReconstructor:
    def __init__(self, rank_list, joint_rank):
        """
        Parameters
        ----------
        rank_list : list of int
            Number of leading individual components to recover for each view.
        joint_rank : int
            Assumed rank of the joint structure across views.
        """
        self.rank_list = rank_list
        self.joint_rank = joint_rank
        self.ajive_model = AJIVE(init_signal_ranks=rank_list, joint_rank=joint_rank)

        self.joint_scores_    = None
        self.reconstructions_ = {}   # X_approx per view
        self.U_denoised_      = {}   # denoised scores per view
        self.V_denoised_      = {}   # denoised loadings per view

        # Will hold the downstream NN if trained:
        self.nn_model = None
        self.y_pred_train_nn = None

    def fit(self,
            X_list,
            y_train=None,
            predict_train=False,
            nn_hidden_dim=32,
            nn_epochs=1500,
            nn_lr=1e-3,
            batch_size=64):
        """
        Fit AJIVE, compute denoised low-rank reconstructions per view,
        and (optionally) train a single TwoLayerNN on the concatenated U_denoised_.
        """
        # === 1) Fit AJIVE and form U_denoised_ & V_denoised_ ===
        self.ajive_model.fit(X_list)
        self.joint_scores_ = self.ajive_model.joint_scores_

        n_samples = X_list[0].shape[0]

        for i, X in enumerate(X_list):
            # Compute joint component: J_i = J J^T X
            J_i = self.joint_scores_ @ self.joint_scores_.T @ X  # shape (n, p_i)

            # Residual for individual part
            X_resid = X - J_i
            r_i = self.rank_list[i]

            # Truncated SVD on residual
            U_i, S_i, Vt_i = svds(X_resid, k=r_i)
            idx = np.argsort(-S_i)
            U_i, S_i, Vt_i = U_i[:, idx], S_i[idx], Vt_i[idx, :]
            I_i = U_i @ np.diag(S_i) @ Vt_i          # shape (n, p_i)

            # Low-rank reconstruction
            X_approx = J_i + I_i
            self.reconstructions_[i] = X_approx

            # Final SVD on X_approx to get denoised factors
            U_approx, _, Vt_approx = np.linalg.svd(X_approx, full_matrices=False)
            U_denoised = U_approx[:, :r_i] * np.sqrt(n_samples)
            V_denoised = Vt_approx.T[:, :r_i] * np.sqrt(X_approx.shape[1])

            self.U_denoised_[i] = U_denoised
            self.V_denoised_[i] = V_denoised

        # If no downstream NN requested, just return U & V
        if not predict_train or y_train is None:
            return self.U_denoised_, self.V_denoised_

        # === 2) Stack all U_denoised_ horizontally ===
        U_list = [self.U_denoised_[i] for i in range(len(X_list))]
        U_concat = np.hstack(U_list)

        # 2a) Standardize for NN input
        scaler = StandardScaler()
        U_concat_scaled = scaler.fit_transform(U_concat)

        # === 3) Build PyTorch DataLoader ===
        X_tensor = torch.tensor(U_concat_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # === 4) NN ===
        input_dim = U_concat_scaled.shape[1]
        model = TwoLayerNN(input_dim, hidden_dim=nn_hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=nn_lr)
        loss_fn = nn.MSELoss()

        # === 5) Training Loop ===
        model.train()
        for epoch in range(nn_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)

            epoch_loss /= len(dataset)
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"[AJIVE-NN] Epoch {epoch+1}/{nn_epochs}, loss = {epoch_loss:.4f}")

        # === 6) Store trained model & predictions on train set ===
        model.eval()
        with torch.no_grad():
            y_pred_tensor = model(X_tensor)
        y_pred_train = y_pred_tensor.cpu().numpy().flatten()

        self.nn_model = model
        self.y_pred_train_nn = y_pred_train

        return self.U_denoised_, self.V_denoised_, model, y_pred_train


class MCCAJointIndividual:
    def __init__(self, individual_ranks, joint_rank, regs=1e-4):
        """
        individual_ranks : list of int
            r_i for each views individual rank.
        joint_rank : int
            Rank of the joint structure.
        regs : float
            Regularization for MCCA.
        """
        self.joint_rank = joint_rank
        self.individual_ranks = individual_ranks
        self.mcca = MCCA(n_components=joint_rank, regs=regs)

        # Fitted outputs
        self.joint_scores_ = None      # list of (n_samples, joint_rank) per view
        self.joint_loadings_ = None    # list of (p_i, joint_rank) per view
        self.individual_scores_ = []   # list of (n_samples, r_i) per view
        self.individual_loadings_ = [] # list of (p_i, r_i) per view
        self.reconstructions_ = {}     # X_approx per view
        self.U_denoised_ = {}          # denoised U per view
        self.V_denoised_ = {}          # denoised V per view

        # Optional downstream NN
        self.nn_model = None
        self.y_pred_train_nn = None

    def fit(self,
            Xs,
            y_train=None,
            predict_train=False,
            nn_hidden_dim=32,
            nn_epochs=1500,
            nn_lr=1e-3,
            batch_size=64):
        """
        Fit MCCA + individual SVD, compute denoised factors, and optionally train a TwoLayerNN.
        """
        # --- 1) Fit MCCA ---
        self.mcca.fit(Xs)
        self.joint_scores_   = self.mcca.transform(Xs)   # list of (n, joint_rank)
        self.joint_loadings_ = self.mcca.loadings_       # list of (p_i, joint_rank)

        n_samples = Xs[0].shape[0]

        # --- 2) Per-view decomposition ---
        self.individual_scores_.clear()
        self.individual_loadings_.clear()
        self.reconstructions_.clear()
        self.U_denoised_.clear()
        self.V_denoised_.clear()

        for i, X in enumerate(Xs):
            r_i = self.individual_ranks[i]

            # Joint component
            J_i = self.joint_scores_[i] @ self.joint_loadings_[i].T  # (n, p_i)

            # Residual for individual
            R_i = X - J_i
            if r_i > 0:
                U_indiv, S_indiv, Vt_indiv = svds(R_i, k=r_i)
                idx = np.argsort(-S_indiv)
                U_indiv = U_indiv[:, idx]
                S_indiv = S_indiv[idx]
                Vt_indiv = Vt_indiv[idx, :]

                I_i = U_indiv @ np.diag(S_indiv) @ Vt_indiv
                self.individual_scores_.append(U_indiv @ np.diag(S_indiv))
                self.individual_loadings_.append(Vt_indiv.T)
            else:
                I_i = np.zeros_like(X)
                self.individual_scores_.append(np.zeros((n_samples, 0)))
                self.individual_loadings_.append(np.zeros((X.shape[1], 0)))

            # Reconstruction
            X_approx = J_i + I_i
            self.reconstructions_[i] = X_approx

            # Denoised factors
            U_approx, _, Vt_approx = np.linalg.svd(X_approx, full_matrices=False)
            self.U_denoised_[i] = U_approx[:, :r_i] * np.sqrt(n_samples)
            self.V_denoised_[i] = Vt_approx.T[:, :r_i] * np.sqrt(X_approx.shape[1])

        if not predict_train or y_train is None:
            return self.U_denoised_, self.V_denoised_

        # --- 3) NN on stacked U ---
        U_list = [self.U_denoised_[i] for i in range(len(Xs))]
        U_concat = np.hstack(U_list)

        scaler = StandardScaler()
        U_concat_scaled = scaler.fit_transform(U_concat)

        X_tensor = torch.tensor(U_concat_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        input_dim = U_concat_scaled.shape[1]
        model = TwoLayerNN(input_dim, hidden_dim=nn_hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=nn_lr)
        loss_fn = nn.MSELoss()

        model.train()
        for epoch in range(nn_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = nn.MSELoss()(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            epoch_loss /= len(dataset)
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"[MCCA-NN] Epoch {epoch+1}/{nn_epochs}, loss = {epoch_loss:.4f}")

        model.eval()
        with torch.no_grad():
            y_pred_tensor = model(X_tensor)
        y_pred_train = y_pred_tensor.cpu().numpy().flatten()

        self.nn_model = model
        self.y_pred_train_nn = y_pred_train

        return self.U_denoised_, self.V_denoised_, model, y_pred_train

    def transform(self, Xs):
        return self.mcca.transform(Xs)

    def get_individual_components(self):
        return self.individual_scores_, self.individual_loadings_

    def get_denoised_factors(self):
        return self.U_denoised_, self.V_denoised_

    def get_reconstructions(self):
        return self.reconstructions_


class GCCAJointIndividual:
    def __init__(self, individual_ranks, joint_rank):
        """
        individual_ranks : list of int
            r_i for each views individual rank.
        joint_rank : int
            Rank of the joint structure.
        """
        self.joint_rank = joint_rank
        self.individual_ranks = individual_ranks
        self.gcca = GCCA(n_components=joint_rank)

        # Fitted outputs
        self.joint_scores_ = None
        self.joint_loadings_ = None
        self.individual_scores_ = []
        self.individual_loadings_ = []
        self.reconstructions_ = {}
        self.U_denoised_ = {}
        self.V_denoised_ = {}

        self.nn_model = None
        self.y_pred_train_nn = None

    def fit(self,
            Xs,
            y_train=None,
            predict_train=False,
            nn_hidden_dim=32,
            nn_epochs=1500,
            nn_lr=1e-3,
            batch_size=64):
        """
        Fit GCCA + individual SVD, compute denoised factors, and optionally train a TwoLayerNN.
        """
        # --- 1) Fit GCCA ---
        self.gcca.fit(Xs)
        self.joint_scores_ = self.gcca.transform(Xs)   # list of (n, joint_rank)
        self.joint_loadings_ = [None] * len(Xs)

        n_samples = Xs[0].shape[0]

        # Reset
        self.individual_scores_.clear()
        self.individual_loadings_.clear()
        self.reconstructions_.clear()
        self.U_denoised_.clear()
        self.V_denoised_.clear()

        # --- 2) Per view ---
        for i, X in enumerate(Xs):
            r_i = self.individual_ranks[i]

            self.joint_loadings_[i] = self.joint_scores_[i].T @ X
            J_i = self.joint_scores_[i] @ self.joint_scores_[i].T @ X

            R_i = X - J_i
            if r_i > 0:
                U_indiv, S_indiv, Vt_indiv = svds(R_i, k=r_i)
                idx = np.argsort(-S_indiv)
                U_indiv = U_indiv[:, idx]
                S_indiv = S_indiv[idx]
                Vt_indiv = Vt_indiv[idx, :]
                I_i = U_indiv @ np.diag(S_indiv) @ Vt_indiv
                self.individual_scores_.append(U_indiv @ np.diag(S_indiv))
                self.individual_loadings_.append(Vt_indiv.T)
            else:
                I_i = np.zeros_like(X)
                self.individual_scores_.append(np.zeros((n_samples, 0)))
                self.individual_loadings_.append(np.zeros((X.shape[1], 0)))

            X_approx = J_i + I_i
            self.reconstructions_[i] = X_approx

            U_approx, _, Vt_approx = np.linalg.svd(X_approx, full_matrices=False)
            self.U_denoised_[i] = U_approx[:, :r_i] * np.sqrt(n_samples)
            self.V_denoised_[i] = Vt_approx.T[:, :r_i] * np.sqrt(X_approx.shape[1])

        if not predict_train or y_train is None:
            return self.U_denoised_, self.V_denoised_

        U_list = [self.U_denoised_[i] for i in range(len(Xs))]
        U_concat = np.hstack(U_list)
        scaler = StandardScaler()
        U_concat_scaled = scaler.fit_transform(U_concat)

        X_tensor = torch.tensor(U_concat_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        input_dim = U_concat_scaled.shape[1]
        model = TwoLayerNN(input_dim, hidden_dim=nn_hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=nn_lr)
        loss_fn = nn.MSELoss()

        model.train()
        for epoch in range(nn_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)
            epoch_loss /= len(dataset)
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"[GCCA-NN] Epoch {epoch+1}/{nn_epochs}, loss = {epoch_loss:.4f}")

        model.eval()
        with torch.no_grad():
            y_pred_tensor = model(X_tensor)
        y_pred_train = y_pred_tensor.cpu().numpy().flatten()

        self.nn_model = model
        self.y_pred_train_nn = y_pred_train

        return self.U_denoised_, self.V_denoised_, model, y_pred_train

    def transform(self, Xs):
        return self.gcca.transform(Xs)

    def get_individual_components(self):
        return self.individual_scores_, self.individual_loadings_

    def get_denoised_factors(self):
        return self.U_denoised_, self.V_denoised_

    def get_reconstructions(self):
        return self.reconstructions_


class DISCO_SCA:
    def __init__(self, n_components, individual_ranks):
        """
        n_components : int
            Number of joint components to extract.
        individual_ranks : list of int
            r_i for each views individual rank.
        """
        self.n_components = n_components
        self.individual_ranks = individual_ranks

        # Outputs from DISCOsca
        self.T_scores_ = None           # (n_samples, n_components) joint scores
        self.P_loadings_ = None         # (sum(p_i), n_components) joint loadings
        self.comdist_ = None            # community distance matrix
        self.propExp_component_ = None  # proportion explained

        # Per-view outputs
        self.individual_scores_ = []
        self.individual_loadings_ = []
        self.reconstructions_ = {}
        self.U_denoised_ = {}
        self.V_denoised_ = {}

        # Optional downstream NN
        self.nn_model = None
        self.y_pred_train_nn = None

    def fit(self,
            Xs,
            y_train=None,
            predict_train=False,
            nn_hidden_dim=32,
            nn_epochs=1500,
            nn_lr=1e-3,
            batch_size=64):
        """
        Fit DISCOsca, extract joint + individual components, compute denoised factors,
        and optionally train a TwoLayerNN on stacked U_denoised_.
        """
        # === 1) Reduce each block via truncated SVD to dimension individual_ranks[i] ===
        Xs_reduced = []
        Jk = []
        for X, r in zip(Xs, self.individual_ranks):
            svd = TruncatedSVD(n_components=r)
            X_reduced = svd.fit_transform(X) @ svd.components_
            Xs_reduced.append(X_reduced)
            Jk.append(X_reduced.shape[1])  # number of columns after reduction

        # Concatenate reduced blocks horizontally
        DATA = np.hstack(Xs_reduced)
        col_splits = np.cumsum(Jk)[:-1]  # for splitting back later

        # Convert to R matrix and vector
        DATA_r = robjects.r.matrix(DATA, nrow=DATA.shape[0], ncol=DATA.shape[1])
        Jk_r = robjects.IntVector(Jk)

        # === 2) Run DISCOsca via rpy2 with proper conversion ===
        with conversion.localconverter(_converter):
            disco_result = rpy2py(multiblock.DISCOsca(DATA_r, max(self.n_components, 2), Jk_r))
        
        try:
            # Try calling names as a method
            names_list = list(disco_result.names())
        except TypeError:
            # If that fails, try using r.names()
            from rpy2.robjects import r
            names_list = list(r.names(disco_result))

        disco_dict = dict(zip(names_list, list(disco_result)))

        # Extract joint-rank outputs
        self.T_scores_ = np.squeeze(np.array(disco_dict['Trot_best']), axis=0)           # (n_samples, n_components)
        self.P_loadings_ = np.squeeze(np.array(disco_dict['Prot_best']), axis=0)         # (sum(p_i), n_components)
        self.comdist_ = np.array(disco_dict['comdist'])                                  # community indicator matrix
        self.propExp_component_ = np.array(disco_dict['propExp_component'])              # (n_components,)

        # Split P_loadings_ by original block sizes
        P_blocks = np.split(self.P_loadings_, col_splits, axis=0)

        n_samples = Xs_reduced[0].shape[0]

        # Clear previous contents
        self.individual_scores_.clear()
        self.individual_loadings_.clear()
        self.reconstructions_.clear()
        self.U_denoised_.clear()
        self.V_denoised_.clear()

        # === 3) For each view, compute joint + individual + denoised factors ===
        for i, Xr in enumerate(Xs_reduced):
            r_i = self.individual_ranks[i]

            # Identify joint component columns from comdist_ (where comdist_ == 1)
            joint_idx = np.where(np.all(self.comdist_ == 1, axis=0))[0][:self.n_components]

            # Extract P_joint and T_joint for view i
            P_joint = P_blocks[i][:, joint_idx]
            if P_joint.ndim == 1:
                P_joint = P_joint.reshape(-1, 1)
            T_joint = self.T_scores_[:, joint_idx]
            if T_joint.ndim == 1:
                T_joint = T_joint.reshape(-1, 1)

            # Joint component in reduced space
            J_i = T_joint @ P_joint.T  # (n_samples, p_reduced_i)

            # Individual residual
            R_i = Xr - J_i
            if r_i > 0:
                U_indiv, S_indiv, Vt_indiv = svds(R_i, k=r_i)
                idx = np.argsort(-S_indiv)
                U_indiv = U_indiv[:, idx]
                S_indiv = S_indiv[idx]
                Vt_indiv = Vt_indiv[idx, :]

                I_i = U_indiv @ np.diag(S_indiv) @ Vt_indiv
                self.individual_scores_.append(U_indiv @ np.diag(S_indiv))
                self.individual_loadings_.append(Vt_indiv.T)
            else:
                I_i = np.zeros_like(Xr)
                self.individual_scores_.append(np.zeros((n_samples, 0)))
                self.individual_loadings_.append(np.zeros((Xr.shape[1], 0)))

            # Total low-rank reconstruction in reduced space
            X_approx = J_i + I_i
            self.reconstructions_[i] = X_approx

            # Final denoised SVD
            U_approx, _, Vt_approx = np.linalg.svd(X_approx, full_matrices=False)
            self.U_denoised_[i] = U_approx[:, :r_i] * np.sqrt(n_samples)
            self.V_denoised_[i] = Vt_approx.T[:, :r_i] * np.sqrt(X_approx.shape[1])

        if not predict_train or y_train is None:
            return self.U_denoised_, self.V_denoised_

        # === 4) NN on stacked U ===
        U_list = [self.U_denoised_[i] for i in range(len(Xs))]
        U_concat = np.hstack(U_list)

        scaler = StandardScaler()
        U_concat_scaled = scaler.fit_transform(U_concat)

        X_tensor = torch.tensor(U_concat_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        input_dim = U_concat_scaled.shape[1]
        model = TwoLayerNN(input_dim, hidden_dim=nn_hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=nn_lr)
        loss_fn = nn.MSELoss()

        model.train()
        for epoch in range(nn_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)

            epoch_loss /= len(dataset)
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"[DISCO-NN] Epoch {epoch+1}/{nn_epochs}, loss = {epoch_loss:.4f}")

        model.eval()
        with torch.no_grad():
            y_pred_tensor = model(X_tensor)
        y_pred_train = y_pred_tensor.cpu().numpy().flatten()

        self.nn_model = model
        self.y_pred_train_nn = y_pred_train

        return self.U_denoised_, self.V_denoised_, model, y_pred_train

    def get_joint_components(self):
        joint_indices = np.where(np.all(self.comdist_ == 1, axis=0))[0]
        T_joint = self.T_scores_[:, joint_indices]
        P_joint = self.P_loadings_[:, joint_indices]
        return T_joint, P_joint

    def get_individual_components(self):
        return self.individual_scores_, self.individual_loadings_

    def get_denoised_factors(self):
        return self.U_denoised_, self.V_denoised_

    def get_reconstructions(self):
        return self.reconstructions_


class MFAJointIndividual:
    def __init__(self, individual_ranks, joint_rank):
        """
        individual_ranks : list of int
            Number of individual components to keep for each block.
        joint_rank : int
            Number of shared components.
        """
        self.individual_ranks = individual_ranks
        self.joint_rank = joint_rank

        # Will be filled by fit:
        self.mfa_model = None
        self.joint_scores_ = None
        self.joint_loadings_ = None
        self.U_denoised_ = {}
        self.V_denoised_ = {}
        self.reconstructions_ = {}
        self.individual_scores_ = []
        self.individual_loadings_ = []

        self.nn_model = None
        self.y_pred_train_nn = None

    def fit(self,
            Xs,
            y_train=None,
            predict_train=False,
            nn_hidden_dim=32,
            nn_epochs=1500,
            nn_lr=1e-3,
            batch_size=64):
        """
        Fit prince.MFA, extract joint + individual components, compute denoised factors,
        and optionally train a TwoLayerNN on stacked U_denoised_.
        """
        # --- 1) Standardize each block and build a MultiIndex DataFrame ---
        n_samples = Xs[0].shape[0]
        scalers = [StandardScaler().fit(X) for X in Xs]
        dfs = []
        for i, (X, scaler) in enumerate(zip(Xs, scalers), start=1):
            X_std = scaler.transform(X)
            mi = pd.MultiIndex.from_product([[f"Block{i}"], list(range(X.shape[1]))])
            dfs.append(pd.DataFrame(X_std, columns=mi))
        X_concat = pd.concat(dfs, axis=1)

        # --- 2) Fit prince.MFA ---
        group_names = [f"Block{i}" for i in range(1, len(Xs)+1)]
        self.mfa_model = prince.MFA(
            n_components=self.joint_rank,
            random_state=0
        ).fit(X_concat, groups=group_names)

        # --- 3) Extract joint scores & loadings ---
        self.joint_scores_ = self.mfa_model.row_coordinates(X_concat).values  # (n, joint_rank)
        corr_df = self.mfa_model.column_correlations  # DataFrame (sum(p_k), joint_rank)
        self.joint_loadings_ = corr_df.values

        # --- 4) Split joint loadings by block ---
        pks = [X.shape[1] for X in Xs]
        splits = np.cumsum(pks)[:-1]
        loadings_blocks = np.split(self.joint_loadings_, splits, axis=0)

        # Clear previous
        self.individual_scores_.clear()
        self.individual_loadings_.clear()
        self.reconstructions_.clear()
        self.U_denoised_.clear()
        self.V_denoised_.clear()

        # --- 5) For each block ---
        for i, (X, r_i, L_block, scaler) in enumerate(zip(Xs, self.individual_ranks, loadings_blocks, scalers)):
            # Joint component
            J_i = self.joint_scores_ @ L_block.T  # (n, p_k)

            X_std = scaler.transform(X)
            # Residual
            R_i = X_std - J_i

            if r_i > 0:
                U_full, S_full, Vt_full = np.linalg.svd(R_i, full_matrices=False)
                U_ind = U_full[:, :r_i]
                S_ind = S_full[:r_i]
                V_ind = Vt_full[:r_i, :].T
                I_i = U_ind @ np.diag(S_ind) @ Vt_full[:r_i, :]

                self.individual_scores_.append(U_ind @ np.diag(S_ind))
                self.individual_loadings_.append(V_ind)
            else:
                I_i = np.zeros_like(R_i)
                self.individual_scores_.append(np.zeros((n_samples, 0)))
                self.individual_loadings_.append(np.zeros((X.shape[1], 0)))

            # Total reconstruction
            X_approx = J_i + I_i
            self.reconstructions_[i] = X_approx

            # Final denoised SVD
            if r_i > 0:
                U_f, S_f, Vt_f = svds(X_approx, k=r_i)
                idx = np.argsort(S_f)[::-1]
                U_f = U_f[:, idx]
                Vt_f = Vt_f[idx, :]
                U_den = U_f
                V_den = Vt_f.T
            else:
                U_den = np.zeros((n_samples, 0))
                V_den = np.zeros((X.shape[1], 0))

            self.U_denoised_[i] = U_den * np.sqrt(n_samples)
            self.V_denoised_[i] = V_den * np.sqrt(X_approx.shape[1])

        if not predict_train or y_train is None:
            return self.U_denoised_, self.V_denoised_

        # --- 6) NN on stacked U ---
        U_list = [self.U_denoised_[i] for i in range(len(Xs))]
        U_concat = np.hstack(U_list)

        scaler_all = StandardScaler()
        U_concat_scaled = scaler_all.fit_transform(U_concat)

        X_tensor = torch.tensor(U_concat_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        input_dim = U_concat_scaled.shape[1]
        model = TwoLayerNN(input_dim, hidden_dim=nn_hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=nn_lr)
        loss_fn = nn.MSELoss()

        model.train()
        for epoch in range(nn_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)

            epoch_loss /= len(dataset)
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"[MFA-NN] Epoch {epoch+1}/{nn_epochs}, loss = {epoch_loss:.4f}")

        model.eval()
        with torch.no_grad():
            y_pred_tensor = model(X_tensor)
        y_pred_train = y_pred_tensor.cpu().numpy().flatten()

        self.nn_model = model
        self.y_pred_train_nn = y_pred_train

        return self.U_denoised_, self.V_denoised_, model, y_pred_train

    def get_individual_components(self):
        return self.individual_scores_, self.individual_loadings_

    def get_denoised_factors(self):
        return self.U_denoised_, self.V_denoised_

    def get_reconstructions(self):
        return self.reconstructions_


class HPCA:
    def __init__(self, joint_rank, individual_ranks):
        """
        joint_rank : int
            Number of global (shared) components.
        individual_ranks : list of int, length = number of blocks
            Number of local components per block.
        """
        self.joint_rank = joint_rank
        self.individual_ranks = individual_ranks

        # To be filled in `.fit()`
        self.scalers_ = None
        self.global_svd_ = None  # TruncatedSVD object
        self.U_denoised_ = {}    # dict: block_idx -> (n_samples, r_block)
        self.V_denoised_ = {}    # dict: block_idx -> (p_block, r_block)
        self.reconstructions_ = {}  # dict: block_idx -> (n_samples, p_block)

        # Optional downstream NN
        self.nn_model = None
        self.y_pred_train_nn = None

    def fit(self,
            Xs,
            y_train=None,
            predict_train=False,
            nn_hidden_dim=32,
            nn_epochs=1500,
            nn_lr=1e-3,
            batch_size=64):
        """
        Fit HPCA (global PCA + local SVD), compute denoised factors,
        and optionally train a TwoLayerNN on stacked U_denoised_.
        """
        # --- 1) Standardize each block ---
        self.scalers_ = [StandardScaler().fit(X) for X in Xs]
        Xs_std = [scaler.transform(X) for scaler, X in zip(self.scalers_, Xs)]
        n_samples = Xs_std[0].shape[0]

        # --- 2) Global PCA on concatenated data ---
        X_concat = np.hstack(Xs_std)
        self.global_svd_ = TruncatedSVD(n_components=self.joint_rank)
        Z = self.global_svd_.fit_transform(X_concat)   # (n_samples, joint_rank)
        L = self.global_svd_.components_.T             # (sum p_k, joint_rank)

        # --- 3) Split the global loadings L by block ---
        ps = [X.shape[1] for X in Xs_std]
        splits = np.cumsum(ps)[:-1]
        L_blocks = np.split(L, splits, axis=0)  # list of (p_k, joint_rank)

        # Clear previous outputs
        self.U_denoised_.clear()
        self.V_denoised_.clear()
        self.reconstructions_.clear()

        # --- 4) For each block ---
        for i, (X_std, r_i, Lk) in enumerate(zip(Xs_std, self.individual_ranks, L_blocks)):
            # Joint component
            Jk = Z @ Lk.T  # (n_samples, p_k)

            # Residual (individual)
            Rk = X_std - Jk

            # Individual SVD on residual
            if r_i > 0:
                U_loc, S_loc, Vt_loc = svds(Rk, k=r_i)
                idx = np.argsort(-S_loc)
                U_loc, S_loc, Vt_loc = U_loc[:, idx], S_loc[idx], Vt_loc[idx, :]
                Ik = U_loc @ np.diag(S_loc) @ Vt_loc
            else:
                Ik = np.zeros_like(Rk)

            # Total reconstruction
            Xk_approx = Jk + Ik
            self.reconstructions_[i] = Xk_approx

            # Final denoised SVD on Xk_approx
            if r_i > 0:
                U_f, S_f, Vt_f = svds(Xk_approx, k=r_i)
                idx = np.argsort(-S_f)
                U_f, S_f, Vt_f = U_f[:, idx], S_f[idx], Vt_f[idx, :]
                U_den = U_f * np.sqrt(n_samples)
                V_den = Vt_f.T * np.sqrt(Xk_approx.shape[1])
            else:
                U_den = np.zeros((n_samples, 0))
                V_den = np.zeros((Xk_approx.shape[1], 0))

            self.U_denoised_[i] = U_den
            self.V_denoised_[i] = V_den

        if not predict_train or y_train is None:
            return self.U_denoised_, self.V_denoised_

        # --- 5) NN on stacked U ---
        U_list = [self.U_denoised_[i] for i in range(len(Xs))]
        U_concat_den = np.hstack(U_list)

        scaler_all = StandardScaler()
        U_concat_scaled = scaler_all.fit_transform(U_concat_den)

        X_tensor = torch.tensor(U_concat_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        input_dim = U_concat_scaled.shape[1]
        model = TwoLayerNN(input_dim, hidden_dim=nn_hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=nn_lr)
        loss_fn = nn.MSELoss()

        model.train()
        for epoch in range(nn_epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)

            epoch_loss /= len(dataset)
            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"[HPCA-NN] Epoch {epoch+1}/{nn_epochs}, loss = {epoch_loss:.4f}")

        model.eval()
        with torch.no_grad():
            y_pred_tensor = model(X_tensor)
        y_pred_train = y_pred_tensor.cpu().numpy().flatten()

        self.nn_model = model
        self.y_pred_train_nn = y_pred_train

        return self.U_denoised_, self.V_denoised_, model, y_pred_train

    def get_denoised_factors(self):
        return self.U_denoised_, self.V_denoised_

    def get_reconstructions(self):
        return self.reconstructions_
