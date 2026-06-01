"""
A-optimality criterion based subsampling under measurement constraints for Generalised Linear Models (GLMs).

This Python implementation replicates the R function `AoptimalMCGLMSub` from the NeEDS4BigData package.
It supports 'linear', 'logistic', and 'poisson' GLMs when the response is partially unavailable
for subsampling probability evaluation.

References:
- Zhang et al. (2021)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from .utils import check_inputs, get_mle


def AoptimalMCGLMSub(r0, rf, Y, X, N, family):
    """
    Perform A-optimal subsampling under measurement constraints for Generalised Linear Models.

    Parameters
    ----------
    r0 : int
        Initial random sample size.
    rf : list or array-like
        Final sample sizes.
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
            "Subsampling_Probability": DataFrame of A-optimality probabilities
        }

    Notes
    -----
    - If N does not match the size of X or Y, an error is raised.
    - If `family` is not one of the accepted types, an error is raised.
    - Missing, infinite, or NaN values in X or Y are not allowed.
    - Each final sample size in `rf` must satisfy `2 * r0 <= rf`.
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

    idx_prop = np.random.choice(N, size=r0, replace=True)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]

    beta_prop = np.linalg.solve(x_prop.T @ x_prop, x_prop.T @ y_prop)

    if np.any(pd.isna(beta_prop)):
        raise ValueError("There are NA or NaN values in the model parameters")

    ML_Inv = np.linalg.inv(X.T @ X)

    PI_mMSE = np.sqrt(np.sum((X @ ML_Inv) ** 2, axis=1))
    PI_mMSE = PI_mMSE / np.sum(PI_mMSE)

    print("Step 1 of the algorithm completed.\n")

    Sample_mMSE = [idx_prop]
    Beta_mMSE = []
    Var_Epsilon = []

    for r in rf:
        idx_mMSE = np.random.choice(N, size=int(r), replace=True, p=PI_mMSE)

        x_mMSE = X[idx_mMSE, :]
        y_mMSE = Y[idx_mMSE, :]

        pinv_mMSE = 1 / PI_mMSE[idx_mMSE]

        pi4_r = np.sqrt(r * (pinv_mMSE ** -1))

        X_r4 = x_mMSE / pi4_r[:, None]
        Y_r4 = y_mMSE / pi4_r[:, None]

        beta_prop = np.linalg.solve(X_r4.T @ X_r4, X_r4.T @ Y_r4)

        Xbeta_Final = X @ beta_prop
        Var_prop = np.sum((Y - Xbeta_Final) ** 2) / N

        if np.any(pd.isna(beta_prop)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_mMSE.append(idx_mMSE)
        Beta_mMSE.append(beta_prop.flatten())
        Var_Epsilon.append(Var_prop)

    return _format_output(
        rf=rf,
        X=X,
        Beta_mMSE=Beta_mMSE,
        Sample_mMSE=Sample_mMSE,
        PI_mMSE=PI_mMSE,
        Var_Epsilon=Var_Epsilon,
        family="linear"
    )


# ---------------------------------------------------------------------------
# LOGISTIC REGRESSION CASE
# ---------------------------------------------------------------------------
def _logistic_case(r0, rf, Y, X, N):
    n1 = np.sum(Y)
    n0 = N - n1

    PI_prop = np.repeat(1 / (2 * n0), N)
    PI_prop[Y.flatten() == 1] = 1 / (2 * n1)

    idx_prop = np.random.choice(N, size=r0, replace=True, p=PI_prop)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]
    pinv_prop = 1 / PI_prop[idx_prop]

    fit_prop = get_mle(x_prop, y_prop, pinv_prop)
    beta_prop = fit_prop["par"]

    if np.any(pd.isna(beta_prop)):
        raise ValueError("There are NA or NaN values in the model parameters")

    Xbeta_Final = X @ beta_prop
    P_prop = 1 - 1 / (1 + np.exp(Xbeta_Final))

    p_prop = P_prop[idx_prop]
    w_prop = p_prop * (1 - p_prop)

    W_prop = r0 * np.linalg.inv(
        x_prop.T @ (x_prop * w_prop.flatten()[:, None] * pinv_prop[:, None])
    )

    PI_mMSE = (
        np.sqrt(P_prop.flatten() * (1 - P_prop.flatten()))
        * np.sqrt(np.sum((X @ W_prop) ** 2, axis=1))
    )
    PI_mMSE = PI_mMSE / np.sum(PI_mMSE)

    print("Step 1 of the algorithm completed.\n")

    Sample_mMSE = [idx_prop]
    Beta_mMSE = []

    for r in rf:
        idx_mMSE = np.random.choice(N, size=int(r), replace=True, p=PI_mMSE)

        x_mMSE = X[idx_mMSE, :]
        y_mMSE = Y[idx_mMSE, :]

        weights = 1 / PI_mMSE[idx_mMSE]

        fit_mMSE = get_mle(x_mMSE, y_mMSE, weights)
        beta_mMSE = fit_mMSE["par"]

        if np.any(pd.isna(beta_mMSE)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_mMSE.append(idx_mMSE)
        Beta_mMSE.append(beta_mMSE.flatten())

    return _format_output(
        rf=rf,
        X=X,
        Beta_mMSE=Beta_mMSE,
        Sample_mMSE=Sample_mMSE,
        PI_mMSE=PI_mMSE,
        Var_Epsilon=None,
        family="logistic"
    )


# ---------------------------------------------------------------------------
# POISSON REGRESSION CASE
# ---------------------------------------------------------------------------
def _poisson_case(r0, rf, Y, X, N):
    PI_prop = np.repeat(1 / N, N)

    idx_prop = np.random.choice(N, size=r0, replace=True)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]

    pinv_prop = 1 / PI_prop[idx_prop]

    fit_prop = sm.GLM(
        y_prop,
        x_prop,
        family=sm.families.Poisson()
    ).fit()

    beta_prop = fit_prop.params

    if np.any(pd.isna(beta_prop)):
        raise ValueError("There are NA or NaN values in the model parameters")

    P_prop = np.exp(X @ beta_prop)

    w_prop = P_prop[idx_prop]

    W_prop = r0 * np.linalg.inv(
        x_prop.T @ (x_prop * w_prop.flatten()[:, None] * pinv_prop[:, None])
    )

    PI_mMSE = np.sqrt(P_prop.flatten()) * np.sqrt(np.sum((X @ W_prop) ** 2, axis=1))
    PI_mMSE = PI_mMSE / np.sum(PI_mMSE)

    print("Step 1 of the algorithm completed.\n")

    Sample_mMSE = [idx_prop]
    Beta_mMSE = []

    for r in rf:
        idx_mMSE = np.random.choice(N, size=int(r), replace=True, p=PI_mMSE)

        x_mMSE = X[idx_mMSE, :]
        y_mMSE = Y[idx_mMSE, :]

        weights = 1 / PI_mMSE[idx_mMSE]

        fit_mMSE = sm.GLM(
            y_mMSE,
            x_mMSE,
            family=sm.families.Poisson(),
            freq_weights=weights
        ).fit()

        beta_mMSE = fit_mMSE.params

        if np.any(pd.isna(beta_mMSE)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_mMSE.append(idx_mMSE)
        Beta_mMSE.append(beta_mMSE.flatten())

    return _format_output(
        rf=rf,
        X=X,
        Beta_mMSE=Beta_mMSE,
        Sample_mMSE=Sample_mMSE,
        PI_mMSE=PI_mMSE,
        Var_Epsilon=None,
        family="poisson"
    )


# ---------------------------------------------------------------------------
# FORMAT OUTPUT
# ---------------------------------------------------------------------------
def _format_output(rf, X, Beta_mMSE, Sample_mMSE, PI_mMSE, Var_Epsilon, family):
    if np.all(X[:, 0] == 1):
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(X.shape[1])]
    else:
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(1, X.shape[1] + 1)]

    beta_matrix = np.column_stack([rf, np.vstack(Beta_mMSE)])

    Beta_Data = pd.DataFrame(beta_matrix, columns=beta_cols)
    Beta_Data.insert(0, "Method", "A-Optimality")

    Full_SP = pd.DataFrame({
        "A-Optimality": PI_mMSE
    })

    print("Step 2 of the algorithm completed.")

    output = {
        "Beta_Estimates": Beta_Data,
        "Sample_A-Optimality": Sample_mMSE,
        "Subsampling_Probability": Full_SP
    }

    if family == "linear":
        Var_Epsilon_Data = pd.DataFrame({
            "Method": "A-Optimality",
            "Sample": rf,
            "Var Epsilon": Var_Epsilon
        })

        output["Variance_Epsilon_Estimates"] = Var_Epsilon_Data

    return output