"""
Local case control sampling for logistic regression.

This Python implementation replicates the R function `LCCsampling` from the NeEDS4BigData package.
It supports logistic regression using local case control sampling.

References:
- Fithian et al. (2015)
"""

import numpy as np
import pandas as pd
from .utils import get_mle


def LCCsampling(r0, rf, Y, X, N):
    """
    Perform local case control sampling under logistic regression.

    Parameters
    ----------
    r0 : int
        Initial random sample size.
    rf : list or array-like
        Final sample sizes, each including the initial sample and the local case control sample.
    Y : ndarray
        Response vector (N × 1).
    X : ndarray
        Covariate matrix (N × p). First column is intercept.
    N : int
        Size of the full dataset.

    Returns
    -------
    dict
        {
            "Beta_Estimates": DataFrame of estimated model parameters,
            "Sample_LCC_Sampling": list of sample indices (initial + local case control samples),
            "Sampling_Probability": DataFrame of local case control sampling probabilities
        }

    Notes
    -----
    - This function is designed for logistic regression.
    - If N does not match the size of X or Y, an error is raised.
    - Missing, infinite, or NaN values in X or Y are not allowed.
    - Each final sample size in `rf` must satisfy `2 * r0 <= rf`.
    """

    Y = np.asarray(Y)
    X = np.asarray(X)
    rf = np.asarray(rf)

    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    if np.any(pd.isna(np.concatenate(([r0], rf, [N])))):
        raise ValueError("NA or Infinite or NAN values in the r0, rf or N")

    if np.any(pd.isna(Y)) or np.any(pd.isna(X)):
        raise ValueError("NA or Infinite or NAN values in the Y or X")

    if np.any((2 * r0) > rf):
        raise ValueError("2*r0 cannot be greater than rf at any point")

    if N != X.shape[0] or N != Y.shape[0] or X.shape[0] != Y.shape[0]:
        raise ValueError("The big data size N is not the same as of the size of X or Y")

    n1 = np.sum(Y)
    n0 = N - n1

    PI_prop = np.repeat(1 / (2 * n0), N)
    PI_prop[Y.flatten() == 1] = 1 / (2 * n1)

    idx_prop = np.random.choice(N, size=r0, replace=True, p=PI_prop)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]
    pinv_prop = 1 / PI_prop[idx_prop]

    fit_prop = get_mle(x_prop, y_prop, pinv_prop)
    beta_prop_start = fit_prop["par"]

    if np.any(pd.isna(beta_prop_start)):
        raise ValueError("There are NA or NaN values in the model parameters")

    Xbeta_Final = X @ beta_prop_start
    P_prop = 1 - 1 / (1 + np.exp(Xbeta_Final))

    PI_LCC = np.abs(Y.flatten() - P_prop.flatten())
    PI_LCC = PI_LCC / np.sum(PI_LCC)

    print("Step 1 of the algorithm completed.\n")

    Sample_LCC = [idx_prop]
    Beta_LCC = []

    for r in rf:
        idx_LCC = np.random.choice(N, size=int(r), replace=True, p=PI_LCC)

        x_LCC = X[idx_LCC, :]
        y_LCC = Y[idx_LCC, :]

        fit_LCC = get_mle(x_LCC, y_LCC, 1)
        beta_prop = fit_LCC["par"] + beta_prop_start

        if np.any(pd.isna(beta_prop)):
            raise ValueError("There are NA or NaN values in the model parameters")

        Sample_LCC.append(idx_LCC)
        Beta_LCC.append(beta_prop.flatten())

    return _format_output(
        rf=rf,
        X=X,
        Beta_LCC=Beta_LCC,
        Sample_LCC=Sample_LCC,
        PI_LCC=PI_LCC
    )


# ---------------------------------------------------------------------------
# FORMAT OUTPUT
# ---------------------------------------------------------------------------
def _format_output(rf, X, Beta_LCC, Sample_LCC, PI_LCC):
    if np.all(X[:, 0] == 1):
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(X.shape[1])]
    else:
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(1, X.shape[1] + 1)]

    beta_matrix = np.column_stack([rf, np.vstack(Beta_LCC)])

    Beta_Data = pd.DataFrame(beta_matrix, columns=beta_cols)
    Beta_Data.insert(0, "Method", "Local case control")

    Full_SP = pd.DataFrame({
        "Local case control": PI_LCC
    })

    print("Step 2 of the algorithm completed.")

    return {
        "Beta_Estimates": Beta_Data,
        "Sample_LCC_Sampling": Sample_LCC,
        "Sampling_Probability": Full_SP
    }