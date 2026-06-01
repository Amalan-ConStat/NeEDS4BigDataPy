"""
Model-robust optimal subsampling for A- and L-optimality criteria under Poisson regression.

This Python implementation replicates the R function `modelRobustPoiSub` from the NeEDS4BigData package.
It supports model-robust subsampling when more than one Poisson regression model may describe the data.

References:
- Mahendran et al. (2023)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def modelRobustPoiSub(r0, rf, Y, X, N, Apriori_probs,
                      All_Combinations, All_Covariates):
    """
    Perform model-robust A- and L-optimal subsampling under Poisson regression.

    Parameters
    ----------
    r0 : int
        Initial random sample size.
    rf : list or array-like
        Final sample sizes, each including the initial and optimal samples.
    Y : ndarray
        Response vector (N × 1).
    X : ndarray
        Covariate matrix (N × p), containing all covariates.
    N : int
        Size of the full dataset.
    Apriori_probs : list or array-like
        A priori model probabilities.
    All_Combinations : dict or list
        Candidate model set. Each model contains the covariate names used by that model.
    All_Covariates : list or array-like
        Names of all covariates in X.

    Returns
    -------
    dict
        {
            "Beta_Estimates": dictionary of DataFrames of estimated model parameters,
            "Sample_A-Optimality": dictionary of sample indices for single-model A-optimality,
            "Sample_A-Optimality_MR": dictionary of sample indices for model-robust A-optimality,
            "Sample_L-Optimality": dictionary of sample indices for single-model L-optimality,
            "Sample_L-Optimality_MR": dictionary of sample indices for model-robust L-optimality,
            "Subsampling_Probability": DataFrame of subsampling probabilities
        }

    Notes
    -----
    - This function is designed for Poisson regression.
    - If N does not match the size of X or Y, an error is raised.
    - Missing, infinite, or NaN values in X or Y are not allowed.
    - Each final sample size in `rf` must satisfy `2 * r0 <= rf`.
    - A priori model probabilities must sum to one.
    """

    Y = np.asarray(Y)
    X = np.asarray(X)
    rf = np.asarray(rf)
    Apriori_probs = np.asarray(Apriori_probs)

    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    All_Covariates = np.asarray(All_Covariates)

    if isinstance(All_Combinations, dict):
        model_names = list(All_Combinations.keys())
        model_terms = list(All_Combinations.values())
    else:
        model_terms = list(All_Combinations)
        model_names = [f"Model_{j+1}" for j in range(len(model_terms))]

    Q = len(model_terms)

    if np.any(pd.isna(np.concatenate(([r0], rf, [N], Apriori_probs)))):
        raise ValueError("NA or Infinite or NAN values in r0, rf, N or Apriori_probs")

    if np.any(pd.isna(Y)) or np.any(pd.isna(X)):
        raise ValueError("NA or Infinite or NAN values in the Y or X")

    if N != X.shape[0] or N != Y.shape[0] or X.shape[0] != Y.shape[0]:
        raise ValueError("The big data size N is not the same as of the size of X or Y")

    if np.any((2 * r0) > rf):
        raise ValueError("2*r0 cannot be greater than rf at any point")

    if len(Apriori_probs) != Q:
        raise ValueError("No of models for averaging is not equal to the a priori probabilities")

    if np.any(Apriori_probs > 1) or np.any(Apriori_probs < 0) or not np.isclose(np.sum(Apriori_probs), 1):
        raise ValueError("A priori probabilities must be between zero and one and sum to one")

    PI_prop = np.repeat(1 / N, N)
    idx_prop = np.random.choice(N, size=r0, replace=True)
    pinv_prop = 1 / PI_prop[idx_prop]

    y_prop = Y[idx_prop, :]

    x_prop = []
    beta_prop = []
    P_prop = []

    for terms in model_terms:
        cols = np.isin(All_Covariates, terms)

        x_j = X[idx_prop, :][:, cols]

        fit_j = sm.GLM(
            y_prop,
            x_j,
            family=sm.families.Poisson()
        ).fit()

        beta_j = fit_j.params.reshape(-1, 1)

        if np.any(pd.isna(beta_j)):
            raise ValueError("There are NA or NaN values in the model parameters")

        P_j = np.exp(X[:, cols] @ beta_j)

        x_prop.append(x_j)
        beta_prop.append(beta_j)
        P_prop.append(P_j)

    # Single-model and model-robust probabilities
    PI_Single_mVc = []
    PI_Single_mMSE = []

    for j, terms in enumerate(model_terms):
        cols = np.isin(All_Covariates, terms)
        X_sub = X[:, cols]
        P_j = P_prop[j]

        PI_mVc = np.sqrt(((Y - P_j) ** 2).flatten() * np.sum(X_sub ** 2, axis=1))
        PI_mVc = PI_mVc / np.sum(PI_mVc)

        w_single = P_j[idx_prop]

        W_single = np.linalg.inv(
            x_prop[j].T @ (x_prop[j] * w_single.flatten()[:, None] * pinv_prop[:, None])
        )

        PI_mMSE = np.sqrt(
            ((Y - P_j) ** 2).flatten()
            * np.sum((X_sub @ W_single) ** 2, axis=1)
        )
        PI_mMSE = PI_mMSE / np.sum(PI_mMSE)

        PI_Single_mVc.append(PI_mVc)
        PI_Single_mMSE.append(PI_mMSE)

    PI_MR_mVc = np.sum(np.column_stack(PI_Single_mVc) * Apriori_probs, axis=1)
    PI_MR_mMSE = np.sum(np.column_stack(PI_Single_mMSE) * Apriori_probs, axis=1)

    PI_MR_mVc = PI_MR_mVc / np.sum(PI_MR_mVc)
    PI_MR_mMSE = PI_MR_mMSE / np.sum(PI_MR_mMSE)

    print("Step 1 of the algorithm completed.\n")

    beta_mVc_Single = [[] for _ in range(Q)]
    beta_mMSE_Single = [[] for _ in range(Q)]
    beta_mVc_MR = [[] for _ in range(Q)]
    beta_mMSE_MR = [[] for _ in range(Q)]

    Sample_mVc_Single = [[idx_prop] for _ in range(Q)]
    Sample_mMSE_Single = [[idx_prop] for _ in range(Q)]
    Sample_mVc_MR = [[idx_prop] for _ in range(Q)]
    Sample_mMSE_MR = [[idx_prop] for _ in range(Q)]

    for r in rf:
        # L-optimality
        idx_Single_mVc = [
            np.random.choice(N, size=int(r - r0), replace=True, p=PI_Single_mVc[j])
            for j in range(Q)
        ]

        idx_MR_mVc = np.random.choice(N, size=int(r - r0), replace=True, p=PI_MR_mVc)

        for j, terms in enumerate(model_terms):
            cols = np.isin(All_Covariates, terms)

            idx_j = idx_Single_mVc[j]

            x_single = X[np.concatenate([idx_j, idx_prop]), :][:, cols]
            y_single = Y[np.concatenate([idx_j, idx_prop]), :]

            w_single = np.concatenate([
                1 / PI_Single_mVc[j][idx_j],
                pinv_prop
            ])

            fit_single = sm.GLM(
                y_single,
                x_single,
                family=sm.families.Poisson(),
                freq_weights=w_single
            ).fit()

            beta_single = fit_single.params

            x_mr = X[np.concatenate([idx_MR_mVc, idx_prop]), :][:, cols]
            y_mr = Y[np.concatenate([idx_MR_mVc, idx_prop]), :]

            w_mr = np.concatenate([
                1 / PI_MR_mVc[idx_MR_mVc],
                pinv_prop
            ])

            fit_mr = sm.GLM(
                y_mr,
                x_mr,
                family=sm.families.Poisson(),
                freq_weights=w_mr
            ).fit()

            beta_mr = fit_mr.params

            if np.any(pd.isna(beta_single)) or np.any(pd.isna(beta_mr)):
                raise ValueError("There are NA or NaN values in the model parameters")

            Sample_mVc_Single[j].append(idx_j)
            Sample_mVc_MR[j].append(idx_MR_mVc)

            beta_mVc_Single[j].append(np.concatenate(([r], beta_single.flatten())))
            beta_mVc_MR[j].append(np.concatenate(([r], beta_mr.flatten())))

        # A-optimality
        idx_Single_mMSE = [
            np.random.choice(N, size=int(r - r0), replace=True, p=PI_Single_mMSE[j])
            for j in range(Q)
        ]

        idx_MR_mMSE = np.random.choice(N, size=int(r - r0), replace=True, p=PI_MR_mMSE)

        for j, terms in enumerate(model_terms):
            cols = np.isin(All_Covariates, terms)

            idx_j = idx_Single_mMSE[j]

            x_single = X[np.concatenate([idx_j, idx_prop]), :][:, cols]
            y_single = Y[np.concatenate([idx_j, idx_prop]), :]

            w_single = np.concatenate([
                1 / PI_Single_mMSE[j][idx_j],
                pinv_prop
            ])

            fit_single = sm.GLM(
                y_single,
                x_single,
                family=sm.families.Poisson(),
                freq_weights=w_single
            ).fit()

            beta_single = fit_single.params

            x_mr = X[np.concatenate([idx_MR_mMSE, idx_prop]), :][:, cols]
            y_mr = Y[np.concatenate([idx_MR_mMSE, idx_prop]), :]

            w_mr = np.concatenate([
                1 / PI_MR_mMSE[idx_MR_mMSE],
                pinv_prop
            ])

            fit_mr = sm.GLM(
                y_mr,
                x_mr,
                family=sm.families.Poisson(),
                freq_weights=w_mr
            ).fit()

            beta_mr = fit_mr.params

            if np.any(pd.isna(beta_single)) or np.any(pd.isna(beta_mr)):
                raise ValueError("There are NA or NaN values in the model parameters")

            Sample_mMSE_Single[j].append(idx_j)
            Sample_mMSE_MR[j].append(idx_MR_mMSE)

            beta_mMSE_Single[j].append(np.concatenate(([r], beta_single.flatten())))
            beta_mMSE_MR[j].append(np.concatenate(([r], beta_mr.flatten())))

    return _format_output(
        rf=rf,
        model_terms=model_terms,
        model_names=model_names,
        PI_Single_mMSE=PI_Single_mMSE,
        PI_Single_mVc=PI_Single_mVc,
        PI_MR_mMSE=PI_MR_mMSE,
        PI_MR_mVc=PI_MR_mVc,
        beta_mMSE_Single=beta_mMSE_Single,
        beta_mVc_Single=beta_mVc_Single,
        beta_mMSE_MR=beta_mMSE_MR,
        beta_mVc_MR=beta_mVc_MR,
        Sample_mMSE_Single=Sample_mMSE_Single,
        Sample_mMSE_MR=Sample_mMSE_MR,
        Sample_mVc_Single=Sample_mVc_Single,
        Sample_mVc_MR=Sample_mVc_MR
    )


# ---------------------------------------------------------------------------
# FORMAT OUTPUT
# ---------------------------------------------------------------------------
def _format_output(
    rf,
    model_terms,
    model_names,
    PI_Single_mMSE,
    PI_Single_mVc,
    PI_MR_mMSE,
    PI_MR_mVc,
    beta_mMSE_Single,
    beta_mVc_Single,
    beta_mMSE_MR,
    beta_mVc_MR,
    Sample_mMSE_Single,
    Sample_mMSE_MR,
    Sample_mVc_Single,
    Sample_mVc_MR
):
    Q = len(model_terms)

    sp_dict = {}

    for j in range(Q):
        sp_dict[f"A-Optimality M{j+1}"] = PI_Single_mMSE[j]

    for j in range(Q):
        sp_dict[f"L-Optimality M{j+1}"] = PI_Single_mVc[j]

    sp_dict["MR A-Optimality"] = PI_MR_mMSE
    sp_dict["MR L-Optimality"] = PI_MR_mVc

    Full_SP = pd.DataFrame(sp_dict)

    methods = [
        "A-Optimality",
        "L-Optimality",
        "MR A-Optimality",
        "MR L-Optimality"
    ]

    Beta_Data = {}

    for j in range(Q):
        beta_matrix = np.vstack([
            np.vstack(beta_mMSE_Single[j]),
            np.vstack(beta_mVc_Single[j]),
            np.vstack(beta_mMSE_MR[j]),
            np.vstack(beta_mVc_MR[j])
        ])

        beta_cols = ["rf"] + [f"Beta_{k}" for k in range(len(model_terms[j]))]

        Beta_Data[model_names[j]] = pd.DataFrame(beta_matrix, columns=beta_cols)
        Beta_Data[model_names[j]].insert(
            0,
            "Method",
            np.repeat(methods, len(rf))
        )

    Sample_A = {
        model_names[j]: Sample_mMSE_Single[j]
        for j in range(Q)
    }

    Sample_A_MR = {
        model_names[j]: Sample_mMSE_MR[j]
        for j in range(Q)
    }

    Sample_L = {
        model_names[j]: Sample_mVc_Single[j]
        for j in range(Q)
    }

    Sample_L_MR = {
        model_names[j]: Sample_mVc_MR[j]
        for j in range(Q)
    }

    print("Step 2 of the algorithm completed.")

    return {
        "Beta_Estimates": Beta_Data,
        "Sample_A-Optimality": Sample_A,
        "Sample_A-Optimality_MR": Sample_A_MR,
        "Sample_L-Optimality": Sample_L,
        "Sample_L-Optimality_MR": Sample_L_MR,
        "Subsampling_Probability": Full_SP
    }