"""
Subsampling under linear regression for a potentially misspecified model.

This Python implementation replicates the R function `modelMissLinSub` from the NeEDS4BigData package.
It supports A-, L-, L1-optimality, RLmAMSE, and enhanced RLmAMSE using Log Odds and Power transformations.

The GAM component is implemented using `pygam.LinearGAM`.

References:
- Adewale et al. (2009)
- Adewale et al. (2010)
- Amalan et al. (2025)
"""

import numpy as np
import pandas as pd
from pygam import LinearGAM, s


def modelMissLinSub(r0, rf, Y, X, N, Alpha, proportion, model="Auto"):
    """
    Perform subsampling under linear regression for a potentially misspecified model.

    Parameters
    ----------
    r0 : int
        Initial random sample size.
    rf : list or array-like
        Final sample sizes, each including the initial and optimal samples.
    Y : ndarray
        Response vector (N × 1).
    X : ndarray
        Covariate matrix (N × p). First column may be intercept.
    N : int
        Size of the full dataset.
    Alpha : float or array-like
        Scaling factor(s) greater than 1 for Log Odds and Power transformations.
    proportion : float
        Proportion of the full data used to estimate AMSE components.
    model : str or pygam terms, optional
        Use "Auto" for spline terms over covariates. Custom pygam terms can also be supplied.

    Returns
    -------
    dict
        {
            "Beta_Estimates": DataFrame of estimated model parameters,
            "Variance_Epsilon_Estimates": DataFrame of epsilon variance estimates,
            "Utility_Estimates": DataFrame of A-, L-, and L1-optimality values,
            "AMSE_Estimates": DataFrame of AMSE estimates,
            "Sample_A-Optimality": list of sample indices,
            "Sample_L-Optimality": list of sample indices,
            "Sample_L1-Optimality": list of sample indices,
            "Sample_RLmAMSE": list of sample indices,
            "Sample_RLmAMSE_Log_Odds": list of sample indices for each Alpha,
            "Sample_RLmAMSE_Power": list of sample indices for each Alpha,
            "Subsampling_Probability": DataFrame of subsampling probabilities
        }

    Notes
    -----
    - This function uses `pygam.LinearGAM` to estimate the misspecification component.
    - Missing, infinite, or NaN values in X or Y are not allowed.
    - Each final sample size in `rf` must satisfy `2 * r0 <= rf`.
    - Alpha must be greater than 1.
    - proportion must satisfy 0 < proportion <= 1.
    """

    Y = np.asarray(Y)
    X = np.asarray(X)
    rf = np.asarray(rf)
    Alpha = np.atleast_1d(np.asarray(Alpha, dtype=float))

    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)

    if np.any(pd.isna(np.concatenate(([r0], rf, [N, proportion], Alpha)))):
        raise ValueError("NA or Infinite or NAN values in r0, rf, N, Alpha or proportion")

    if np.any(pd.isna(Y)) or np.any(pd.isna(X)):
        raise ValueError("NA or Infinite or NAN values in Y or X")

    if N != X.shape[0] or N != Y.shape[0] or X.shape[0] != Y.shape[0]:
        raise ValueError("The big data size N is not the same as the size of X or Y")

    if np.any((2 * r0) > rf):
        raise ValueError("2*r0 cannot be greater than rf at any point")

    if np.any(Alpha <= 1):
        raise ValueError("Scaling factor Alpha must be greater than one")

    if proportion > 1 or proportion <= 0:
        raise ValueError("proportion should be greater than zero and less than or equal to one")

    if proportion >= 0.5:
        print("50% or >=50% of the big data is used to help find AMSE for the subsamples; this could take some time.")

    idx_prop = np.random.choice(N, size=r0, replace=True)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]

    beta_prop = np.linalg.solve(x_prop.T @ x_prop, x_prop.T @ y_prop)

    Xbeta_Final = X @ beta_prop
    Var_prop = np.sum((Y - Xbeta_Final) ** 2) / N
    Epsilon_prop = Y - Xbeta_Final

    Xbeta_GAM = _fit_gam_predict(
        X_train=x_prop,
        y_train=y_prop.flatten(),
        X_full=X,
        model=model
    )

    f_estimate = Xbeta_GAM.reshape(-1, 1) - Xbeta_Final
    Var_GAM_prop = np.sum((Y - Xbeta_GAM.reshape(-1, 1)) ** 2) / N

    if proportion * N != r0:
        idx_proportion = np.random.choice(
            N, size=int(np.ceil(proportion * N)), replace=True
        )

        Y_proportion = Y[idx_proportion, :]
        X_proportion = X[idx_proportion, :]

        Xbeta_GAM_Proportion = _fit_gam_predict(
            X_train=X_proportion,
            y_train=Y_proportion.flatten(),
            X_full=X,
            model=model
        )

        beta_proportion = np.linalg.solve(
            X_proportion.T @ X_proportion,
            X_proportion.T @ Y_proportion
        )

        Xbeta_proportion = X @ beta_proportion

        Var_GAM_Full = np.sum((Y - Xbeta_GAM_Proportion.reshape(-1, 1)) ** 2) / N
        Var_Full = np.sum((Y - Xbeta_proportion) ** 2) / N
        F_Estimate_Full = Xbeta_GAM_Proportion.reshape(-1, 1) - Xbeta_proportion
    else:
        Var_GAM_Full = Var_GAM_prop
        Var_Full = Var_prop
        F_Estimate_Full = f_estimate

    # A- and L-optimality probabilities
    PI_mVc = np.sqrt((Epsilon_prop ** 2).flatten() * np.sum(X ** 2, axis=1))
    PI_mVc = PI_mVc / np.sum(PI_mVc)

    XtX_inv = np.linalg.inv(X.T @ X)
    PI_mMSE = np.sqrt(
        (Epsilon_prop ** 2).flatten() * np.sum((X @ XtX_inv) ** 2, axis=1)
    )
    PI_mMSE = PI_mMSE / np.sum(PI_mMSE)

    # L1 and RLmAMSE probabilities
    L_All, L_All_Temp = _calculate_loss_terms(
        X=X,
        x_prop=x_prop,
        f_estimate=f_estimate,
        idx_prop=idx_prop,
        Var_prop=Var_prop,
        Var_GAM_prop=Var_GAM_prop,
        N=N,
        r0=r0
    )

    L1_diff = np.abs(L_All_Temp[1] - L_All[:, 1])
    PI_L1 = (np.max(L1_diff) - L1_diff)
    PI_L1 = PI_L1 / np.sum(PI_L1)

    RL_diff = np.abs(L_All_Temp[0] - L_All[:, 0])
    PI_RLmAMSE = (np.max(RL_diff) - RL_diff)
    PI_RLmAMSE = PI_RLmAMSE / np.sum(PI_RLmAMSE)

    PI_RLmAMSE_LO = np.column_stack([
        _log_odds_transform(PI_RLmAMSE, a) for a in Alpha
    ])

    PI_RLmAMSE_Pow = np.column_stack([
        _power_transform(PI_RLmAMSE, a) for a in Alpha
    ])

    print("Step 1 of the algorithm completed.\n")

    results = _run_sampling_loop(
        r0=r0,
        rf=rf,
        Y=Y,
        X=X,
        N=N,
        Alpha=Alpha,
        idx_prop=idx_prop,
        PI_mMSE=PI_mMSE,
        PI_mVc=PI_mVc,
        PI_L1=PI_L1,
        PI_RLmAMSE=PI_RLmAMSE,
        PI_RLmAMSE_LO=PI_RLmAMSE_LO,
        PI_RLmAMSE_Pow=PI_RLmAMSE_Pow,
        Var_Full=Var_Full,
        Var_GAM_Full=Var_GAM_Full,
        F_Estimate_Full=F_Estimate_Full
    )

    return _format_output(
        rf=rf,
        X=X,
        Alpha=Alpha,
        PI_mMSE=PI_mMSE,
        PI_mVc=PI_mVc,
        PI_L1=PI_L1,
        PI_RLmAMSE=PI_RLmAMSE,
        PI_RLmAMSE_LO=PI_RLmAMSE_LO,
        PI_RLmAMSE_Pow=PI_RLmAMSE_Pow,
        **results
    )


# ---------------------------------------------------------------------------
# GAM HELPERS
# ---------------------------------------------------------------------------
def _fit_gam_predict(X_train, y_train, X_full, model="Auto"):
    X_train_gam, X_full_gam = _remove_intercept_for_gam(X_train, X_full)

    if model == "Auto":
        terms = s(0)
        for j in range(1, X_train_gam.shape[1]):
            terms += s(j)

        gam = LinearGAM(terms).fit(X_train_gam, y_train)

    else:
        gam = LinearGAM(model).fit(X_train_gam, y_train)

    return gam.predict(X_full_gam)


def _remove_intercept_for_gam(X_train, X_full):
    if np.all(X_full[:, 0] == 1):
        return X_train[:, 1:], X_full[:, 1:]
    return X_train, X_full


# ---------------------------------------------------------------------------
# LOSS AND PROBABILITY HELPERS
# ---------------------------------------------------------------------------
def _calculate_loss_terms(X, x_prop, f_estimate, idx_prop,
                          Var_prop, Var_GAM_prop, N, r0):
    Tempsy_Var_Gam_Var = Var_GAM_prop * Var_prop ** (-2)
    Var_prop_inv = Var_prop ** (-1)

    f_prop = f_estimate[idx_prop, :]
    XtX_prop = x_prop.T @ x_prop

    L_All = np.zeros((N, 2))

    for a in range(N):
        X_r0 = X[a, :].reshape(1, -1)
        XtX = XtX_prop + X_r0.T @ X_r0

        Temp_Solve = np.linalg.inv(XtX)

        Temp_Xr0_Solve = x_prop @ Temp_Solve
        Temp1 = Temp_Xr0_Solve @ x_prop.T

        L1_r0 = (1 + 1 / r0) * Tempsy_Var_Gam_Var * np.trace(Temp1)

        Temp_f_r0 = Temp1 @ f_prop
        Temp_diff = ((1 + 1 / r0) * Temp_f_r0 - f_prop)

        L2_r0 = np.sum((Var_prop_inv * Temp_diff) ** 2)

        L1_r0_1 = (1 + 1 / r0) * Var_prop_inv * np.trace(Temp1)

        L_All[a, :] = [L1_r0 + L2_r0, L1_r0_1]

    Temp1 = x_prop @ np.linalg.inv(x_prop.T @ x_prop) @ x_prop.T

    L1_r0 = Tempsy_Var_Gam_Var * np.trace(Temp1)
    Temp_diff = Temp1 @ f_prop - f_prop
    L2_r0 = np.sum((Var_prop_inv * Temp_diff) ** 2)
    L1_r0_1 = Var_prop_inv * np.trace(Temp1)

    L_All_Temp = np.array([L1_r0 + L2_r0, L1_r0_1])

    return L_All, L_All_Temp


def _log_odds_transform(prob, alpha):
    eps = 1e-12
    p = np.clip(prob, eps, 1 - eps)
    transformed = (1 + np.exp(-alpha * np.log(p / (1 - p)))) ** (-1)
    return transformed / np.sum(transformed)


def _power_transform(prob, alpha):
    transformed = prob ** alpha
    return transformed / np.sum(transformed)


# ---------------------------------------------------------------------------
# SAMPLING LOOP
# ---------------------------------------------------------------------------
def _run_sampling_loop(
    r0,
    rf,
    Y,
    X,
    N,
    Alpha,
    idx_prop,
    PI_mMSE,
    PI_mVc,
    PI_L1,
    PI_RLmAMSE,
    PI_RLmAMSE_LO,
    PI_RLmAMSE_Pow,
    Var_Full,
    Var_GAM_Full,
    F_Estimate_Full
):
    p = X.shape[1]
    n_alpha = len(Alpha)

    beta_mMSE = np.zeros((len(rf), p + 1))
    beta_mVc = np.zeros((len(rf), p + 1))
    beta_L1 = np.zeros((len(rf), p + 1))
    beta_RLmAMSE = np.zeros((len(rf), p + 1))

    beta_RLmAMSE_LO = [np.zeros((len(rf), p + 1)) for _ in range(n_alpha)]
    beta_RLmAMSE_Pow = [np.zeros((len(rf), p + 1)) for _ in range(n_alpha)]

    Utility_mMSE = np.zeros((len(rf), 4))
    Utility_mVc = np.zeros((len(rf), 4))
    Utility_L1 = np.zeros((len(rf), 4))
    Utility_RLmAMSE = np.zeros((len(rf), 4))

    Utility_RLmAMSE_LO = [np.zeros((len(rf), 4)) for _ in range(n_alpha)]
    Utility_RLmAMSE_Pow = [np.zeros((len(rf), 4)) for _ in range(n_alpha)]

    AMSE_mMSE = np.zeros((len(rf), 4))
    AMSE_mVc = np.zeros((len(rf), 4))
    AMSE_L1 = np.zeros((len(rf), 4))
    AMSE_RLmAMSE = np.zeros((len(rf), 4))

    AMSE_RLmAMSE_LO = [np.zeros((len(rf), 4)) for _ in range(n_alpha)]
    AMSE_RLmAMSE_Pow = [np.zeros((len(rf), 4)) for _ in range(n_alpha)]

    Var_Epsilon = np.zeros((len(rf), 5))
    Var_RLmAMSE_LO = np.zeros((len(rf), n_alpha))
    Var_RLmAMSE_Pow = np.zeros((len(rf), n_alpha))

    Sample_mMSE = [idx_prop]
    Sample_mVc = [idx_prop]
    Sample_L1 = [idx_prop]
    Sample_RLmAMSE = [idx_prop]
    Sample_RLmAMSE_LO = [[idx_prop] for _ in range(n_alpha)]
    Sample_RLmAMSE_Pow = [[idx_prop] for _ in range(n_alpha)]

    Var_Epsilon[:, 0] = rf

    Utility_mMSE[:, 0] = rf
    Utility_mVc[:, 0] = rf
    Utility_L1[:, 0] = rf
    Utility_RLmAMSE[:, 0] = rf

    Tempsy_Var_Gam_Var_AMSE = Var_GAM_Full * Var_Full ** (-2)
    VarFull_Inv = Var_Full ** (-1)

    probability_sets = {
        "mMSE": PI_mMSE,
        "mVc": PI_mVc,
        "L1": PI_L1,
        "RLmAMSE": PI_RLmAMSE
    }

    for i, r in enumerate(rf):
        outputs = {}

        for key, prob in probability_sets.items():
            idx = np.random.choice(N, size=int(r - r0), replace=True, p=prob)

            beta, var_eps, utility, amse = _fit_subsample(
                idx=idx,
                idx_prop=idx_prop,
                prob=prob,
                r=r,
                X=X,
                Y=Y,
                N=N,
                VarFull_Inv=VarFull_Inv,
                Tempsy_Var_Gam_Var_AMSE=Tempsy_Var_Gam_Var_AMSE,
                F_Estimate_Full=F_Estimate_Full
            )

            outputs[key] = (idx, beta, var_eps, utility, amse)

        idx, beta, var_eps, utility, amse = outputs["mMSE"]
        beta_mMSE[i, :] = np.concatenate(([r], beta))
        Var_Epsilon[i, 1] = var_eps
        Utility_mMSE[i, :] = np.concatenate(([r], utility))
        AMSE_mMSE[i, :] = np.concatenate(([r], amse))
        Sample_mMSE.append(idx)

        idx, beta, var_eps, utility, amse = outputs["mVc"]
        beta_mVc[i, :] = np.concatenate(([r], beta))
        Var_Epsilon[i, 2] = var_eps
        Utility_mVc[i, :] = np.concatenate(([r], utility))
        AMSE_mVc[i, :] = np.concatenate(([r], amse))
        Sample_mVc.append(idx)

        idx, beta, var_eps, utility, amse = outputs["L1"]
        beta_L1[i, :] = np.concatenate(([r], beta))
        Var_Epsilon[i, 3] = var_eps
        Utility_L1[i, :] = np.concatenate(([r], utility))
        AMSE_L1[i, :] = np.concatenate(([r], amse))
        Sample_L1.append(idx)

        idx, beta, var_eps, utility, amse = outputs["RLmAMSE"]
        beta_RLmAMSE[i, :] = np.concatenate(([r], beta))
        Var_Epsilon[i, 4] = var_eps
        Utility_RLmAMSE[i, :] = np.concatenate(([r], utility))
        AMSE_RLmAMSE[i, :] = np.concatenate(([r], amse))
        Sample_RLmAMSE.append(idx)

        for j in range(n_alpha):
            idx = np.random.choice(
                N, size=int(r - r0), replace=True, p=PI_RLmAMSE_LO[:, j]
            )

            beta, var_eps, utility, amse = _fit_subsample(
                idx=idx,
                idx_prop=idx_prop,
                prob=PI_RLmAMSE_LO[:, j],
                r=r,
                X=X,
                Y=Y,
                N=N,
                VarFull_Inv=VarFull_Inv,
                Tempsy_Var_Gam_Var_AMSE=Tempsy_Var_Gam_Var_AMSE,
                F_Estimate_Full=F_Estimate_Full
            )

            beta_RLmAMSE_LO[j][i, :] = np.concatenate(([r], beta))
            Var_RLmAMSE_LO[i, j] = var_eps
            Utility_RLmAMSE_LO[j][i, :] = np.concatenate(([r], utility))
            AMSE_RLmAMSE_LO[j][i, :] = np.concatenate(([r], amse))
            Sample_RLmAMSE_LO[j].append(idx)

            idx = np.random.choice(
                N, size=int(r - r0), replace=True, p=PI_RLmAMSE_Pow[:, j]
            )

            beta, var_eps, utility, amse = _fit_subsample(
                idx=idx,
                idx_prop=idx_prop,
                prob=PI_RLmAMSE_Pow[:, j],
                r=r,
                X=X,
                Y=Y,
                N=N,
                VarFull_Inv=VarFull_Inv,
                Tempsy_Var_Gam_Var_AMSE=Tempsy_Var_Gam_Var_AMSE,
                F_Estimate_Full=F_Estimate_Full
            )

            beta_RLmAMSE_Pow[j][i, :] = np.concatenate(([r], beta))
            Var_RLmAMSE_Pow[i, j] = var_eps
            Utility_RLmAMSE_Pow[j][i, :] = np.concatenate(([r], utility))
            AMSE_RLmAMSE_Pow[j][i, :] = np.concatenate(([r], amse))
            Sample_RLmAMSE_Pow[j].append(idx)

    return {
        "beta_mMSE": beta_mMSE,
        "beta_mVc": beta_mVc,
        "beta_L1": beta_L1,
        "beta_RLmAMSE": beta_RLmAMSE,
        "beta_RLmAMSE_LO": beta_RLmAMSE_LO,
        "beta_RLmAMSE_Pow": beta_RLmAMSE_Pow,
        "Utility_mMSE": Utility_mMSE,
        "Utility_mVc": Utility_mVc,
        "Utility_L1": Utility_L1,
        "Utility_RLmAMSE": Utility_RLmAMSE,
        "Utility_RLmAMSE_LO": Utility_RLmAMSE_LO,
        "Utility_RLmAMSE_Pow": Utility_RLmAMSE_Pow,
        "AMSE_mMSE": AMSE_mMSE,
        "AMSE_mVc": AMSE_mVc,
        "AMSE_L1": AMSE_L1,
        "AMSE_RLmAMSE": AMSE_RLmAMSE,
        "AMSE_RLmAMSE_LO": AMSE_RLmAMSE_LO,
        "AMSE_RLmAMSE_Pow": AMSE_RLmAMSE_Pow,
        "Var_Epsilon": Var_Epsilon,
        "Var_RLmAMSE_LO": Var_RLmAMSE_LO,
        "Var_RLmAMSE_Pow": Var_RLmAMSE_Pow,
        "Sample_mMSE": Sample_mMSE,
        "Sample_mVc": Sample_mVc,
        "Sample_L1": Sample_L1,
        "Sample_RLmAMSE": Sample_RLmAMSE,
        "Sample_RLmAMSE_LO": Sample_RLmAMSE_LO,
        "Sample_RLmAMSE_Pow": Sample_RLmAMSE_Pow
    }


def _fit_subsample(
    idx,
    idx_prop,
    prob,
    r,
    X,
    Y,
    N,
    VarFull_Inv,
    Tempsy_Var_Gam_Var_AMSE,
    F_Estimate_Full
):
    idx_all = np.concatenate([idx, idx_prop])

    x_sub = X[idx_all, :]
    y_sub = Y[idx_all, :]

    weights = np.concatenate([
        1 / prob[idx],
        np.repeat(N, len(idx_prop))
    ])

    Temp_Inv = np.linalg.inv(x_sub.T @ x_sub)
    Temp1 = x_sub @ Temp_Inv @ x_sub.T

    utility = np.array([
        VarFull_Inv * np.trace(Temp_Inv),
        VarFull_Inv * np.trace(Temp1),
        VarFull_Inv * np.trace(Temp1)
    ])

    pi4_r = np.sqrt(r * (weights ** -1))

    X_r4 = x_sub / pi4_r[:, None]
    Y_r4 = y_sub / pi4_r[:, None]

    beta = np.linalg.solve(X_r4.T @ X_r4, X_r4.T @ Y_r4).flatten()

    Xbeta_Final = X @ beta.reshape(-1, 1)
    var_eps = np.sum((Y - Xbeta_Final) ** 2) / N

    f_sub = F_Estimate_Full[idx_all, :]

    L1_r0 = Tempsy_Var_Gam_Var_AMSE * np.trace(Temp1)
    L2_r0 = np.sum((VarFull_Inv * (Temp1 @ f_sub - f_sub)) ** 2)

    amse = np.array([L1_r0, L2_r0, L1_r0 + L2_r0])

    return beta, var_eps, utility, amse


# ---------------------------------------------------------------------------
# OUTPUT FORMAT
# ---------------------------------------------------------------------------
def _format_output(
    rf,
    X,
    Alpha,
    PI_mMSE,
    PI_mVc,
    PI_L1,
    PI_RLmAMSE,
    PI_RLmAMSE_LO,
    PI_RLmAMSE_Pow,
    beta_mMSE,
    beta_mVc,
    beta_L1,
    beta_RLmAMSE,
    beta_RLmAMSE_LO,
    beta_RLmAMSE_Pow,
    Utility_mMSE,
    Utility_mVc,
    Utility_L1,
    Utility_RLmAMSE,
    Utility_RLmAMSE_LO,
    Utility_RLmAMSE_Pow,
    AMSE_mMSE,
    AMSE_mVc,
    AMSE_L1,
    AMSE_RLmAMSE,
    AMSE_RLmAMSE_LO,
    AMSE_RLmAMSE_Pow,
    Var_Epsilon,
    Var_RLmAMSE_LO,
    Var_RLmAMSE_Pow,
    Sample_mMSE,
    Sample_mVc,
    Sample_L1,
    Sample_RLmAMSE,
    Sample_RLmAMSE_LO,
    Sample_RLmAMSE_Pow
):
    method_names = (
        ["A-Optimality", "L-Optimality", "L1-Optimality", "RLmAMSE"]
        + [f"RLmAMSE Log Odds {a:g}" for a in Alpha]
        + [f"RLmAMSE Power {a:g}" for a in Alpha]
    )

    beta_matrix = np.vstack([
        beta_mMSE,
        beta_mVc,
        beta_L1,
        beta_RLmAMSE,
        *beta_RLmAMSE_LO,
        *beta_RLmAMSE_Pow
    ])

    if np.all(X[:, 0] == 1):
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(X.shape[1])]
    else:
        beta_cols = ["rf"] + [f"Beta_{j}" for j in range(1, X.shape[1] + 1)]

    Beta_Data = pd.DataFrame(beta_matrix, columns=beta_cols)
    Beta_Data.insert(0, "Method", np.repeat(method_names, len(rf)))

    utility_matrix = np.vstack([
        Utility_mMSE,
        Utility_mVc,
        Utility_L1,
        Utility_RLmAMSE,
        *Utility_RLmAMSE_LO,
        *Utility_RLmAMSE_Pow
    ])

    Utility_Data = pd.DataFrame(
        utility_matrix,
        columns=["rf", "A-Optimality", "L-Optimality", "L1-Optimality"]
    )
    Utility_Data.insert(0, "Method", np.repeat(method_names, len(rf)))

    Var_Data = pd.DataFrame(
        np.column_stack([Var_Epsilon, Var_RLmAMSE_LO, Var_RLmAMSE_Pow]),
        columns=(
            ["rf", "A-Optimality", "L-Optimality", "L1-Optimality", "RLmAMSE"]
            + [f"RLmAMSE Log Odds {a:g}" for a in Alpha]
            + [f"RLmAMSE Power {a:g}" for a in Alpha]
        )
    )

    amse_matrix = np.vstack([
        AMSE_mMSE,
        AMSE_mVc,
        AMSE_L1,
        AMSE_RLmAMSE,
        *AMSE_RLmAMSE_LO,
        *AMSE_RLmAMSE_Pow
    ])

    AMSE_Data = pd.DataFrame(
        amse_matrix,
        columns=["rf", "Variance", "Bias.2", "AMSE"]
    )
    AMSE_Data.insert(0, "Method", np.repeat(method_names, len(rf)))
    AMSE_Data[["Variance", "Bias.2", "AMSE"]] = (
        AMSE_Data[["Variance", "Bias.2", "AMSE"]].to_numpy()
        / np.tile(rf, len(method_names)).reshape(-1, 1)
    )

    sp_dict = {
        "A-Optimality": PI_mMSE,
        "L-Optimality": PI_mVc,
        "L1-Optimality": PI_L1,
        "RLmAMSE": PI_RLmAMSE
    }

    for j, a in enumerate(Alpha):
        sp_dict[f"RLmAMSE Log Odds {a:g}"] = PI_RLmAMSE_LO[:, j]

    for j, a in enumerate(Alpha):
        sp_dict[f"RLmAMSE Power {a:g}"] = PI_RLmAMSE_Pow[:, j]

    Full_SP = pd.DataFrame(sp_dict)

    print("Step 2 of the algorithm completed.")

    return {
        "Beta_Estimates": Beta_Data,
        "Variance_Epsilon_Estimates": Var_Data,
        "Utility_Estimates": Utility_Data,
        "AMSE_Estimates": AMSE_Data,
        "Sample_A-Optimality": Sample_mMSE,
        "Sample_L-Optimality": Sample_mVc,
        "Sample_L1-Optimality": Sample_L1,
        "Sample_RLmAMSE": Sample_RLmAMSE,
        "Sample_RLmAMSE_Log_Odds": Sample_RLmAMSE_LO,
        "Sample_RLmAMSE_Power": Sample_RLmAMSE_Pow,
        "Subsampling_Probability": Full_SP
    }