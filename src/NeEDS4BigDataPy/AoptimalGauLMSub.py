"""
A-optimality criterion based subsampling under Gaussian Linear Models.

This Python implementation replicates the R function `AoptimalGauLMSub` from the NeEDS4BigData package.
It supports Gaussian linear regression models.

References:
- Lee et al. (2021)
"""

import numpy as np
import pandas as pd

def AoptimalGauLMSub(r0, rf, Y, X, N):
    """
Perform A-optimal subsampling under Gaussian Linear Models.

Parameters
----------
r0 : int
    Initial random sample size.
rf : list or array-like
    Final sample sizes, each including the initial sample and the optimal sample.
Y : ndarray
    Response vector (N × 1).
X : ndarray
    Covariate matrix (N × p). The first column may be an intercept.
N : int
    Size of the full dataset.

Returns
-------
dict
    {
        "Beta_Estimates": DataFrame of estimated model parameters,
        "Variance_Epsilon_Estimates": DataFrame of epsilon variance estimates,
        "Sample_A-Optimality": list of sample indices (initial + A-optimal),
        "Subsampling_Probability": DataFrame of A-optimality probabilities
    }

Notes
-----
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

    PI_prop = np.repeat(1 / N, N)

    idx_prop = np.random.choice(N, size=r0, replace=True)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]

    pinv_prop = 1 / PI_prop[idx_prop]

    beta_prop = np.linalg.solve(x_prop.T @ x_prop, x_prop.T @ y_prop)

    Xbeta_Final = X @ beta_prop
    Var_prop = np.sum((Y - Xbeta_Final) ** 2) / N
    Epsilon_prop = Y - Xbeta_Final

    if np.any(pd.isna(beta_prop)):
        raise ValueError("There are NA or NaN values in the model parameters")

    Second = ((Epsilon_prop ** 2 - Var_prop) ** 2).flatten() / (4 * N ** 2 * Var_prop)

    ML_Inv = np.linalg.solve(X.T @ X, np.eye(X.shape[1]))

    PI_mMSE = np.sqrt(
        (Epsilon_prop ** 2).flatten() * np.sum((X @ ML_Inv) ** 2, axis=1) + Second
    )
    PI_mMSE = PI_mMSE / np.sum(PI_mMSE)

    print("Step 1 of the algorithm completed.\n")

    beta_mMSE = np.zeros((len(rf), X.shape[1] + 1))
    Var_Epsilon = np.zeros((len(rf), 2))

    Sample_mMSE = [idx_prop]

    beta_mMSE[:, 0] = rf
    Var_Epsilon[:, 0] = rf

    if np.all(X[:, 0] == 1):
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(X.shape[1])]
    else:
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(1, X.shape[1] + 1)]

    for i, r in enumerate(rf):
        idx_mMSE = np.random.choice(
            N, size=int(r - r0), replace=True, p=PI_mMSE
        )

        x_mMSE = X[np.concatenate([idx_mMSE, idx_prop]), :]
        y_mMSE = Y[np.concatenate([idx_mMSE, idx_prop]), :]

        pinv_mMSE = np.concatenate([
            1 / PI_mMSE[idx_mMSE],
            pinv_prop
        ])

        pi4_r = np.sqrt(r * (pinv_mMSE ** -1))

        X_r4 = x_mMSE / pi4_r[:, None]
        Y_r4 = y_mMSE / pi4_r[:, None]

        beta_prop = np.linalg.solve(X_r4.T @ X_r4, X_r4.T @ Y_r4)

        Xbeta_Final = X @ beta_prop
        Var_prop = np.sum((Y - Xbeta_Final) ** 2) / N

        Sample_mMSE.append(idx_mMSE)

        beta_mMSE[i, 1:] = beta_prop.flatten()
        Var_Epsilon[i, 1] = Var_prop

        if np.any(pd.isna(beta_prop)):
            raise ValueError("There are NA or NaN values in the model parameters")

    Full_SP = pd.DataFrame({
        "A-Optimality": PI_mMSE
    })

    Beta_Data = pd.DataFrame(beta_mMSE, columns=beta_cols)
    Beta_Data.insert(0, "Method", "A-Optimality")

    Var_Epsilon_Data = pd.DataFrame({
        "Method": "A-Optimality",
        "Sample": rf,
        "Var Epsilon": Var_Epsilon[:, 1]
    })

    print("Step 2 of the algorithm completed.")

    return {
        "Beta_Estimates": Beta_Data,
        "Variance_Epsilon_Estimates": Var_Epsilon_Data,
        "Sample_A-Optimality": Sample_mMSE,
        "Subsampling_Probability": Full_SP
    }