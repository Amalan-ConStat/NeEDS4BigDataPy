"""
Generate data for Generalised Linear Models (GLMs).

This module replicates the R functions `GenGLMdata` and `GenModelMissGLMdata`
from the NeEDS4BigData package. It supports Linear, Logistic, and Poisson
regression families, with user-specified distributions for covariates.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, uniform, expon, multivariate_normal, poisson, binom


def GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, family):
    """
    Generate big data under Generalised Linear Models.

    Parameters
    ----------
    Dist : str
        Distribution name. Options:
        - "Normal", "MVNormal", "Uniform", "Exponential"
    Dist_Par : dict
        Distribution parameters, e.g.:
        - Normal: {"Mean": 0, "Variance": 1}
        - MVNormal: {"Mean": [0, 0], "Variance": [[1, 0], [0, 1]]}
        - Uniform: {"Min": 0, "Max": 1}
        - Exponential: {"Rate": 1}
        - Linear regression requires Dist_Par["Error_Variance"]
    No_Of_Var : int
        Number of covariates.
    Beta : array-like
        Coefficient vector including intercept.
    N : int
        Number of observations.
    family : str
        Regression type: "linear", "logistic", or "poisson".

    Returns
    -------
    dict
        A dictionary with key:
        - "Complete_Data": numpy.ndarray with columns [Y, X0, X1, ..., Xp]
    """
    # --- Input checks ---
    if any(v is None for v in [Dist, Beta, No_Of_Var, N, family]):
        raise ValueError("NA or None detected in Dist, Beta, No_Of_Var, N, or family")

    if family not in ["linear", "logistic", "poisson"]:
        raise ValueError("family must be 'linear', 'logistic', or 'poisson'")

    # --- Generate covariate matrix X ---
    if family == "linear":
        if Dist not in ["Normal", "MVNormal", "Uniform"]:
            raise ValueError("Linear regression allows 'Normal', 'MVNormal', or 'Uniform' only")

    if family == "logistic":
        if Dist not in ["Exponential", "Normal", "MVNormal", "Uniform"]:
            raise ValueError("Logistic regression allows 'Exponential', 'Normal', 'MVNormal', or 'Uniform' only")

    if family == "poisson":
        if Dist not in ["Normal", "Uniform"]:
            raise ValueError("Poisson regression allows 'Normal' or 'Uniform' only")

    if Dist == "Normal":
        X = np.random.normal(loc=Dist_Par.get("Mean", 0),
                             scale=np.sqrt(Dist_Par.get("Variance", 1)),
                             size=(N, No_Of_Var))
    elif Dist == "MVNormal":
        mean = Dist_Par.get("Mean", np.zeros(No_Of_Var))
        cov = Dist_Par.get("Variance", np.eye(No_Of_Var))
        X = multivariate_normal.rvs(mean=mean, cov=cov, size=N)
    elif Dist == "Uniform":
        X = np.random.uniform(low=Dist_Par.get("Min", 0),
                              high=Dist_Par.get("Max", 1),
                              size=(N, No_Of_Var))
    elif Dist == "Exponential":
        X = np.random.exponential(scale=1 / Dist_Par.get("Rate", 1), size=(N, No_Of_Var))
    else:
        raise ValueError(f"Unsupported distribution: {Dist}")

    # --- Construct full model matrix ---
    X_full = np.column_stack((np.ones(N), X))  # Add intercept
    lin_pred = X_full @ np.asarray(Beta)

    # --- Generate response Y ---
    if family == "linear":
        err_sd = np.sqrt(Dist_Par.get("Error_Variance", 0.5))
        Y = lin_pred + np.random.normal(0, err_sd, size=N)

    elif family == "logistic":
        Pi = 1 - 1 / (1 + np.exp(lin_pred))
        Y = np.random.binomial(n=1, p=Pi, size=N)

    elif family == "poisson":
        Lambda = np.exp(lin_pred)
        Y = np.random.poisson(Lambda, size=N)

    # --- Combine and label ---
    Complete_Data = np.column_stack((Y, X_full))
    colnames = ["Y"] + [f"X{i}" for i in range(X_full.shape[1])]
    Complete_Data = pd.DataFrame(Complete_Data, columns=colnames)
    return {"Complete_Data": Complete_Data}


def GenModelMissGLMdata(N, X_Data, Misspecification, Beta, Var_Epsilon, family):
    """
    Generate GLM data under model misspecification.

    Parameters
    ----------
    N : int
        Number of observations.
    X_Data : array-like
        Covariate matrix (N x p)
    Misspecification : array-like
        Vector of misspecification values (length N)
    Beta : array-like
        Coefficients including intercept and misspecification term.
    Var_Epsilon : float or None
        Variance of residuals (for linear only).
    family : str
        "linear", "logistic", or "poisson".

    Returns
    -------
    dict
        A dictionary with key:
        - "Complete_Data": numpy.ndarray with columns [Y, X0, X1, ..., f(x)]
    """
    # --- Validation ---
    Misspecification = np.asarray(Misspecification).flatten()
    X_Data = np.asarray(X_Data)
    if X_Data.shape[0] != N or len(Misspecification) != N:
        raise ValueError("Mismatch between N, X_Data, and Misspecification lengths.")

    X_Data_Real = np.column_stack((X_Data, Misspecification))
    lin_pred = X_Data_Real @ np.asarray(Beta)

    if family == "linear":
        if Var_Epsilon is None:
            Var_Epsilon = 0.5
        Y = lin_pred + np.random.normal(0, np.sqrt(Var_Epsilon), N)

    elif family == "logistic":
        Pi = 1 - 1 / (1 + np.exp(lin_pred))
        Y = np.random.binomial(n=1, p=Pi, size=N)

    elif family == "poisson":
        Lambda = np.exp(lin_pred)
        Y = np.random.poisson(Lambda, size=N)

    else:
        raise ValueError("family must be one of 'linear', 'logistic', or 'poisson'")

    Real_Model_Data = np.column_stack((Y, X_Data_Real))
    num_X = X_Data.shape[1] - 1
    colnames = ["Y", "X0"] + [f"X{i}" for i in range(1, num_X + 1)] + ["f(x)"]

    # Apply column names using pandas
    Real_Model_Data = pd.DataFrame(Real_Model_Data, columns=colnames)
    return {"Complete_Data": Real_Model_Data}
