"""
A- and L-optimality criteria based subsampling under Generalised Linear Models (GLMs).

This Python implementation replicates the R function `ALoptimalGLMSub` from the NeEDS4BigData package.
It supports 'linear', 'logistic', and 'poisson' GLMs.

References:
- Wang et al. (2018)
- Ai et al. (2021)
- Yao et al. (2021)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from .utils import check_inputs, get_mle


def ALoptimalGLMSub(r0, rf, Y, X, N, family):
    """
    Perform A- and L-optimal subsampling under Generalised Linear Models.

    Parameters
    ----------
    r0 : int
        Initial random sample size.
    rf : list or array-like
        Final sample sizes (each >= r0).
    Y : ndarray
        Response vector (N × 1).
    X : ndarray
        Covariate matrix (N × p). First column is intercept.
    N : int
        Size of the full dataset.
    family : str
        One of {'linear', 'logistic', 'poisson'}.

    Returns
    -------
    dict
        {
            "Beta_Estimates": DataFrame of estimated model parameters,
            "Variance_Epsilon_Estimates": DataFrame of epsilon variance estimates (for linear only),
            "Sample_A-Optimality": list of sample indices (initial + A-optimal),
            "Sample_L-Optimality": list of sample indices (initial + L-optimal),
            "Subsampling_Probability": DataFrame of A- and L-optimality probabilities
        }

    Notes
    -----
    - If N does not match the size of X or Y, an error is raised.
    - If `family` is not one of the accepted types, an error is raised.
    - Missing, infinite, or NaN values in X or Y are not allowed.
    """

    Y, X, rf = check_inputs(r0, rf, Y, X, N, family)

    if family == "linear":
        return _linear_case(r0, rf, Y, X, N)
    elif family == "logistic":
        return _logistic_case(r0, rf, Y, X, N)
    elif family == "poisson":
        return _poisson_case(r0, rf, Y, X, N)
    else:
        raise ValueError("Family must be one of: 'linear', 'logistic', 'poisson'.")


# ---------------------------------------------------------------------------
# LINEAR REGRESSION CASE
# ---------------------------------------------------------------------------
def _linear_case(r0, rf, Y, X, N):
    PI_prop = np.repeat(1 / N, N)
    idx_prop = np.random.choice(N, size=r0, replace=True, p=PI_prop)
    x_prop, y_prop = X[idx_prop, :], Y[idx_prop, :]
    pinv_prop = 1 / PI_prop[idx_prop]

    beta_prop = np.linalg.solve(x_prop.T @ x_prop, x_prop.T @ y_prop)
    Xbeta = X @ beta_prop
    eps = Y - Xbeta

    PI_mVc = np.sqrt((eps ** 2).flatten() * np.sum(X ** 2, axis=1))
    PI_mVc /= np.sum(PI_mVc)
    X_inv = np.linalg.inv(X.T @ X)
    PI_mMSE = np.sqrt((eps ** 2).flatten() * np.sum((X @ X_inv) ** 2, axis=1))
    PI_mMSE /= np.sum(PI_mMSE)

    return _run_sampling_loop(X, Y, rf, r0, idx_prop, pinv_prop,
                              PI_mMSE, PI_mVc, family="linear", N=N)


# ---------------------------------------------------------------------------
# LOGISTIC REGRESSION CASE
# ---------------------------------------------------------------------------
def _logistic_case(r0, rf, Y, X, N):
    n1, n0 = np.sum(Y), N - np.sum(Y)
    PI_prop = np.repeat(1 / (2 * n0), N)
    PI_prop[Y.flatten() == 1] = 1 / (2 * n1)
    idx_prop = np.random.choice(N, size=r0, replace=True, p=PI_prop)
    x_prop, y_prop = X[idx_prop, :], Y[idx_prop, :]
    pinv_prop = 1 / PI_prop[idx_prop]
    fit = get_mle(x_prop, y_prop, pinv_prop)
    beta_prop = fit["par"]

    Xbeta = X @ beta_prop
    P = (1 - 1 / (1 + np.exp(Xbeta)))

    PI_mVc = np.sqrt(((Y.flatten() - P) ** 2) * np.sum(X ** 2, axis=1))
    PI_mVc /= np.sum(PI_mVc)

    p_prop = P[idx_prop]
    w_prop = p_prop * (1 - p_prop)
    W = np.linalg.inv(x_prop.T @ (x_prop * w_prop.flatten()[:, None] * pinv_prop[:, None]))
    PI_mMSE = np.sqrt(((Y.flatten() - P) ** 2) * np.sum((X @ W) ** 2, axis=1))
    PI_mMSE /= np.sum(PI_mMSE)

    return _run_sampling_loop(X, Y, rf, r0, idx_prop, pinv_prop,
                              PI_mMSE, PI_mVc, family="logistic", N=N)


# ---------------------------------------------------------------------------
# POISSON REGRESSION CASE
# ---------------------------------------------------------------------------
def _poisson_case(r0, rf, Y, X, N):
    PI_prop = np.repeat(1 / N, N)
    idx_prop = np.random.choice(N, size=r0, replace=True)
    x_prop, y_prop = X[idx_prop, :], Y[idx_prop, :]
    pinv_prop = 1 / PI_prop[idx_prop]

    model = sm.GLM(y_prop, x_prop, family=sm.families.Poisson())
    beta_prop = model.fit().params
    Xbeta = X @ beta_prop
    P = np.exp(Xbeta)

    PI_mVc = np.sqrt(((Y.flatten() - P) ** 2) * np.sum(X ** 2, axis=1))
    PI_mVc /= np.sum(PI_mVc)
    w_prop = P[idx_prop]
    W = np.linalg.inv(x_prop.T @ (x_prop * w_prop.flatten()[:, None] * pinv_prop[:, None]))
    PI_mMSE = np.sqrt(((Y.flatten() - P) ** 2) * np.sum((X @ W) ** 2, axis=1))
    PI_mMSE /= np.sum(PI_mMSE)

    return _run_sampling_loop(X, Y, rf, r0, idx_prop, pinv_prop,
                              PI_mMSE, PI_mVc, family="poisson", N=N)


# ---------------------------------------------------------------------------
# COMMON SAMPLING LOOP
# ---------------------------------------------------------------------------
def _run_sampling_loop(X, Y, rf, r0, idx_prop, pinv_prop,
                       PI_mMSE, PI_mVc, family, N):
    Sample_mMSE, Sample_mVc = [idx_prop], [idx_prop]
    Beta_mMSE, Beta_mVc, Var_Eps = [], [], []

    Subsampling_Methods = ["A-Optimality", "L-Optimality"]
    rf_repeated = np.tile(rf, len(Subsampling_Methods))

    Beta_Data = pd.DataFrame({
        "Method": np.repeat(Subsampling_Methods, len(rf)),
        "rf": rf_repeated
    })

    for r in rf:
        idx_mVc = np.random.choice(N, size=int(r - r0), replace=True, p=PI_mVc)
        idx_mMSE = np.random.choice(N, size=int(r - r0), replace=True, p=PI_mMSE)

        # --- L-Optimality ---
        x_mVc = np.vstack([X[idx_mVc, :], X[idx_prop, :]])
        y_mVc = np.vstack([Y[idx_mVc, :], Y[idx_prop, :]])
        pinv_mVc = np.concatenate([1 / PI_mVc[idx_mVc], pinv_prop])
        beta_mVc, var_mVc = _weighted_beta(x_mVc, y_mVc, pinv_mVc, X, Y, N, r, family)
        Sample_mVc.append(idx_mVc)
        Beta_mVc.append(beta_mVc)
        Var_Eps.append(("L-Optimality", r, var_mVc))

        # --- A-Optimality ---
        x_mMSE = np.vstack([X[idx_mMSE, :], X[idx_prop, :]])
        y_mMSE = np.vstack([Y[idx_mMSE, :], Y[idx_prop, :]])
        pinv_mMSE = np.concatenate([1 / PI_mMSE[idx_mMSE], pinv_prop])
        beta_mMSE, var_mMSE = _weighted_beta(x_mMSE, y_mMSE, pinv_mMSE, X, Y, N, r, family)
        Sample_mMSE.append(idx_mMSE)
        Beta_mMSE.append(beta_mMSE)
        Var_Eps.append(("A-Optimality", r, var_mMSE))

    Full_SP = pd.DataFrame({"A-Optimality": PI_mMSE, "L-Optimality": PI_mVc})
    beta_values = np.vstack(Beta_mMSE + Beta_mVc)
    beta_cols = [f"Beta_{j}" for j in range(X.shape[1])]
    Beta_Data = pd.concat([Beta_Data, pd.DataFrame(beta_values, columns=beta_cols)], axis=1)
    Var_Eps_Data = pd.DataFrame(Var_Eps, columns=["Method", "rf", "Var_Epsilon"])

    return {
        "Beta_Estimates": Beta_Data,
        "Variance_Epsilon_Estimates": Var_Eps_Data if family == "linear" else None,
        "Sample_A-Optimality": Sample_mMSE,
        "Sample_L-Optimality": Sample_mVc,
        "Subsampling_Probability": Full_SP,
    }


def _weighted_beta(Xr, Yr, weights, X_full, Y_full, N, r, family):
    """Weighted least-squares or GLM step depending on family."""

    if family == "linear":
        pi4 = np.sqrt(r * (weights ** -1))
        Xw, Yw = Xr / pi4[:, None], Yr / pi4[:, None]
        beta = np.linalg.solve(Xw.T @ Xw, Xw.T @ Yw)
    elif family == "logistic":
        Xw, Yw = Xr, Yr
        fit = get_mle(Xw, Yw, weights)
        beta = fit["par"]
    else:  # poisson
        Xw, Yw = Xr, Yr
        model = sm.GLM(Yw, Xw, family=sm.families.Poisson(),freq_weights=weights)
        beta = model.fit().params

    var_eps = np.sum((Y_full - X_full @ beta) ** 2) / N
    return beta.flatten(), var_eps
