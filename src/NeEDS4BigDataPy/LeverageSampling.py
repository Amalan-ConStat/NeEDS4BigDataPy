"""
Basic and shrinkage leverage sampling for Generalised Linear Models (GLMs).

This Python implementation replicates the R function `LeverageSampling` from the NeEDS4BigData package.
It supports 'linear', 'logistic', and 'poisson' GLMs.

References:
- Ma et al. (2014)
- Ma et al. (2015)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from .utils import get_mle


def LeverageSampling(rf, Y, X, N, S_alpha, family):
    """
    Perform basic and shrinkage leverage sampling under Generalised Linear Models.

    Parameters
    ----------
    rf : list or array-like
        Sample sizes.
    Y : ndarray
        Response vector (N × 1).
    X : ndarray
        Covariate matrix (N × p). First column is intercept.
    N : int
        Size of the full dataset.
    S_alpha : float
        Shrinkage factor between 0 and 1.
    family : str
        One of {'linear', 'logistic', 'poisson'}.

    Returns
    -------
    dict
        {
            "Beta_Estimates": DataFrame of estimated model parameters,
            "Variance_Epsilon_Estimates": DataFrame of epsilon variance estimates (for linear only),
            "Sample_Basic_Leverage": list of sample indices from basic leverage sampling,
            "Sample_Shrinkage_Leverage": list of sample indices from shrinkage leverage sampling,
            "Sampling_Probability": DataFrame of basic and shrinkage leverage probabilities
        }

    Notes
    -----
    - If N does not match the size of X or Y, an error is raised.
    - If `family` is not one of the accepted types, an error is raised.
    - Missing, infinite, or NaN values in X or Y are not allowed.
    - `S_alpha` must satisfy 0 < S_alpha < 1.
    """

    Y = np.asarray(Y)
    X = np.asarray(X)
    rf = np.asarray(rf)

    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    if np.any(pd.isna(rf)) or pd.isna(S_alpha) or pd.isna(N):
        raise ValueError("NA or Infinite or NAN values in the rf, S_alpha, N or family")

    if np.any(pd.isna(Y)) or np.any(pd.isna(X)):
        raise ValueError("NA or Infinite or NAN values in the Y or X")

    if N != X.shape[0] or N != Y.shape[0] or X.shape[0] != Y.shape[0]:
        raise ValueError("The big data size N is not the same as of the size of X or Y")

    if S_alpha >= 1 or S_alpha <= 0:
        raise ValueError(
            "S_alpha value for shrinkage leverage scores is not in the range of zero and one"
        )

    if family not in ["linear", "logistic", "poisson"]:
        raise ValueError("Only the regression types 'linear', 'logistic' or 'poisson' are allowed")

    if family == "linear":
        return _linear_case(rf, Y, X, N, S_alpha)
    elif family == "logistic":
        return _logistic_case(rf, Y, X, N, S_alpha)
    elif family == "poisson":
        return _poisson_case(rf, Y, X, N, S_alpha)


# ---------------------------------------------------------------------------
# LINEAR REGRESSION CASE
# ---------------------------------------------------------------------------
def _linear_case(rf, Y, X, N, S_alpha):
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    U = X @ Vt.T @ np.linalg.inv(np.diag(np.linalg.svd(X, full_matrices=False)[1]))

    PP = np.sum(U ** 2, axis=1)

    PI_blev = PP / X.shape[1]
    PI_blev = PI_blev / np.sum(PI_blev)

    PI_slev = S_alpha * PI_blev + (1 - S_alpha) * (1 / N)
    PI_slev = PI_slev / np.sum(PI_slev)

    print("Basic and shrinkage leverage probabilities calculated.\n")

    Sample_blev = []
    Sample_uwlev = []
    Sample_slev = []

    Beta_blev = []
    Beta_uwlev = []
    Beta_slev = []

    Var_blev = []
    Var_uwlev = []
    Var_slev = []

    for r in rf:
        # Basic leverage sampling
        idx_blev = np.random.choice(N, size=int(r), replace=True, p=PI_blev)

        x_blev = X[idx_blev, :]
        y_blev = Y[idx_blev, :]
        wgt = 1 / PI_blev[idx_blev]

        beta_blev = _weighted_lm(x_blev, y_blev, wgt)

        Xbeta_Final = X @ beta_blev.reshape(-1, 1)
        Var_prop = np.sum((Y - Xbeta_Final) ** 2) / N

        if np.any(pd.isna(beta_blev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_blev.append(idx_blev)
        Beta_blev.append(beta_blev)
        Var_blev.append(Var_prop)

        # Unweighted leverage sampling
        beta_uwlev = np.linalg.lstsq(x_blev, y_blev, rcond=None)[0].flatten()

        Xbeta_Final = X @ beta_uwlev.reshape(-1, 1)
        Var_prop = np.sum((Y - Xbeta_Final) ** 2) / N

        if np.any(pd.isna(beta_uwlev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_uwlev.append(idx_blev)
        Beta_uwlev.append(beta_uwlev)
        Var_uwlev.append(Var_prop)

        # Shrinkage leverage sampling
        idx_slev = np.random.choice(N, size=int(r), replace=True, p=PI_slev)

        x_slev = X[idx_slev, :]
        y_slev = Y[idx_slev, :]
        wgt = 1 / PI_slev[idx_slev]

        beta_slev = _weighted_lm(x_slev, y_slev, wgt)

        Xbeta_Final = X @ beta_slev.reshape(-1, 1)
        Var_prop = np.sum((Y - Xbeta_Final) ** 2) / N

        if np.any(pd.isna(beta_slev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_slev.append(idx_slev)
        Beta_slev.append(beta_slev)
        Var_slev.append(Var_prop)

    return _format_output(
        rf=rf,
        X=X,
        PI_blev=PI_blev,
        PI_slev=PI_slev,
        Beta_blev=Beta_blev,
        Beta_uwlev=Beta_uwlev,
        Beta_slev=Beta_slev,
        Sample_blev=Sample_blev,
        Sample_slev=Sample_slev,
        Var_blev=Var_blev,
        Var_uwlev=Var_uwlev,
        Var_slev=Var_slev,
        family="linear"
    )


# ---------------------------------------------------------------------------
# LOGISTIC REGRESSION CASE
# ---------------------------------------------------------------------------
def _logistic_case(rf, Y, X, N, S_alpha):
    r1 = int(round(np.min(rf / 2)))

    n1 = np.sum(Y)
    n0 = N - n1

    PI_prop = np.repeat(1 / (2 * n0), N)
    PI_prop[Y.flatten() == 1] = 1 / (2 * n1)

    idx_prop = np.random.choice(N, size=r1, replace=True, p=PI_prop)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]
    pinv_prop = 1 / PI_prop[idx_prop]

    fit_prop = get_mle(x_prop, y_prop, pinv_prop)
    beta_prop = fit_prop["par"]

    if np.any(pd.isna(beta_prop)):
        raise ValueError("There are NA or NaN values in the model parameters")

    Xbeta_Final = X @ beta_prop
    p_prop = 1 - 1 / (1 + np.exp(Xbeta_Final))

    w_prop = np.sqrt(p_prop * (1 - p_prop)).flatten()
    X_bar = X * w_prop[:, None]

    XX_Inv = np.linalg.inv(X_bar.T @ X_bar)

    First_term = X_bar @ XX_Inv
    PP = np.sum(First_term * X_bar, axis=1)

    PI_blev = PP / np.sum(PP)
    PI_slev = S_alpha * PI_blev + (1 - S_alpha) * (1 / N)
    PI_slev = PI_slev / np.sum(PI_slev)

    print("Basic and shrinkage leverage probabilities calculated.\n")

    Sample_blev = []
    Sample_uwlev = []
    Sample_slev = []

    Beta_blev = []
    Beta_uwlev = []
    Beta_slev = []

    for r in rf:
        # Basic leverage sampling
        idx_blev = np.random.choice(N, size=int(r), replace=True, p=PI_blev)

        x_blev = X[idx_blev, :]
        y_blev = Y[idx_blev, :]
        wgt = 1 / PI_blev[idx_blev]

        fit_blev = get_mle(x_blev, y_blev, wgt)
        beta_blev = fit_blev["par"].flatten()

        if np.any(pd.isna(beta_blev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_blev.append(idx_blev)
        Beta_blev.append(beta_blev)

        # Unweighted leverage sampling
        fit_uwlev = get_mle(x_blev, y_blev, np.repeat(N, int(r)))
        beta_uwlev = fit_uwlev["par"].flatten()

        if np.any(pd.isna(beta_uwlev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_uwlev.append(idx_blev)
        Beta_uwlev.append(beta_uwlev)

        # Shrinkage leverage sampling
        idx_slev = np.random.choice(N, size=int(r), replace=True, p=PI_slev)

        x_slev = X[idx_slev, :]
        y_slev = Y[idx_slev, :]
        wgt = 1 / PI_slev[idx_slev]

        fit_slev = get_mle(x_slev, y_slev, wgt)
        beta_slev = fit_slev["par"].flatten()

        if np.any(pd.isna(beta_slev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_slev.append(idx_slev)
        Beta_slev.append(beta_slev)

    return _format_output(
        rf=rf,
        X=X,
        PI_blev=PI_blev,
        PI_slev=PI_slev,
        Beta_blev=Beta_blev,
        Beta_uwlev=Beta_uwlev,
        Beta_slev=Beta_slev,
        Sample_blev=Sample_blev,
        Sample_slev=Sample_slev,
        family="logistic"
    )


# ---------------------------------------------------------------------------
# POISSON REGRESSION CASE
# ---------------------------------------------------------------------------
def _poisson_case(rf, Y, X, N, S_alpha):
    r1 = int(round(np.min(rf / 2)))

    PI_prop = np.repeat(1 / N, N)

    idx_prop = np.random.choice(N, size=r1, replace=True)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]

    fit_prop = sm.GLM(
        y_prop,
        x_prop,
        family=sm.families.Poisson()
    ).fit()

    beta_prop = fit_prop.params

    if np.any(pd.isna(beta_prop)):
        raise ValueError("There are NA or NaN values in the model parameters")

    Xbeta_Final = X @ beta_prop
    p_prop = np.exp(Xbeta_Final)

    w_prop = np.sqrt(p_prop).flatten()
    X_bar = X * w_prop[:, None]

    XX_Inv = np.linalg.inv(X_bar.T @ X_bar)

    First_term = X_bar @ XX_Inv
    PP = np.sum(First_term * X_bar, axis=1)

    PI_blev = PP / np.sum(PP)
    PI_slev = S_alpha * PI_blev + (1 - S_alpha) * (1 / N)
    PI_slev = PI_slev / np.sum(PI_slev)

    print("Basic and shrinkage leverage probabilities calculated.\n")

    Sample_blev = []
    Sample_uwlev = []
    Sample_slev = []

    Beta_blev = []
    Beta_uwlev = []
    Beta_slev = []

    for r in rf:
        # Basic leverage sampling
        idx_blev = np.random.choice(N, size=int(r), replace=True, p=PI_blev)

        x_blev = X[idx_blev, :]
        y_blev = Y[idx_blev, :]
        wgt = 1 / PI_blev[idx_blev]

        fit_blev = sm.GLM(
            y_blev,
            x_blev,
            family=sm.families.Poisson(),
            freq_weights=wgt
        ).fit()

        beta_blev = fit_blev.params.flatten()

        if np.any(pd.isna(beta_blev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_blev.append(idx_blev)
        Beta_blev.append(beta_blev)

        # Unweighted leverage sampling
        fit_uwlev = sm.GLM(
            y_blev,
            x_blev,
            family=sm.families.Poisson()
        ).fit()

        beta_uwlev = fit_uwlev.params.flatten()

        if np.any(pd.isna(beta_uwlev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_uwlev.append(idx_blev)
        Beta_uwlev.append(beta_uwlev)

        # Shrinkage leverage sampling
        idx_slev = np.random.choice(N, size=int(r), replace=True, p=PI_slev)

        x_slev = X[idx_slev, :]
        y_slev = Y[idx_slev, :]
        wgt = 1 / PI_slev[idx_slev]

        fit_slev = sm.GLM(
            y_slev,
            x_slev,
            family=sm.families.Poisson(),
            freq_weights=wgt
        ).fit()

        beta_slev = fit_slev.params.flatten()

        if np.any(pd.isna(beta_slev)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_slev.append(idx_slev)
        Beta_slev.append(beta_slev)

    return _format_output(
        rf=rf,
        X=X,
        PI_blev=PI_blev,
        PI_slev=PI_slev,
        Beta_blev=Beta_blev,
        Beta_uwlev=Beta_uwlev,
        Beta_slev=Beta_slev,
        Sample_blev=Sample_blev,
        Sample_slev=Sample_slev,
        family="poisson"
    )


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------------
def _weighted_lm(X, Y, weights):
    sqrt_w = np.sqrt(weights)
    Xw = X * sqrt_w[:, None]
    Yw = Y * sqrt_w[:, None]

    beta = np.linalg.lstsq(Xw, Yw, rcond=None)[0]
    return beta.flatten()


def _format_output(
    rf,
    X,
    PI_blev,
    PI_slev,
    Beta_blev,
    Beta_uwlev,
    Beta_slev,
    Sample_blev,
    Sample_slev,
    family,
    Var_blev=None,
    Var_uwlev=None,
    Var_slev=None
):
    if np.all(X[:, 0] == 1):
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(X.shape[1])]
    else:
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(1, X.shape[1] + 1)]

    Sampling_Methods = [
        "Basic Leverage",
        "Unweighted Leverage",
        "Shrinkage Leverage"
    ]

    beta_matrix = np.vstack([
        np.column_stack([rf, np.vstack(Beta_blev)]),
        np.column_stack([rf, np.vstack(Beta_uwlev)]),
        np.column_stack([rf, np.vstack(Beta_slev)])
    ])

    Beta_Data = pd.DataFrame(beta_matrix, columns=beta_cols)
    Beta_Data.insert(0, "Method", np.repeat(Sampling_Methods, len(rf)))

    Full_SP = pd.DataFrame({
        "Basic Leverage": PI_blev,
        "Shrinkage Leverage": PI_slev
    })

    output = {
        "Beta_Estimates": Beta_Data,
        "Sample_Basic_Leverage": Sample_blev,
        "Sample_Shrinkage_Leverage": Sample_slev,
        "Sampling_Probability": Full_SP
    }

    if family == "linear":
        Var_Epsilon_Data = pd.DataFrame({
            "Method": np.repeat(Sampling_Methods, len(rf)),
            "Sample": np.tile(rf, len(Sampling_Methods)),
            "Var Epsilon": np.concatenate([Var_blev, Var_uwlev, Var_slev])
        })

        output["Variance_Epsilon_Estimates"] = Var_Epsilon_Data

    print("Sampling completed.")

    return output