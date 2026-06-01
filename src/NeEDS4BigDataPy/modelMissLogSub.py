"""
Subsampling under logistic regression for a potentially misspecified model.

This Python implementation replicates the R function `modelMissLogSub` from the NeEDS4BigData package.
It supports A-, L-, L1-optimality, RLmAMSE, and enhanced RLmAMSE using Log Odds and Power transformations.

The GAM component is implemented using `pygam.LogisticGAM`.

References:
- Adewale et al. (2009)
- Adewale et al. (2010)
- Amalan et al. (2025)
"""

import numpy as np
import pandas as pd
from pygam import LogisticGAM, s
from .utils import get_mle


def modelMissLogSub(r0, rf, Y, X, N, Alpha, proportion, model="Auto"):
    """
    Perform subsampling under logistic regression for a potentially misspecified model.

    Parameters
    ----------
    r0 : int
        Initial random sample size.
    rf : list or array-like
        Final sample sizes, each including the initial and optimal samples.
    Y : ndarray
        Binary response vector (N × 1).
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

    pinv_prop = np.repeat(N, r0)
    idx_prop = _stratified_sample_indices(Y.flatten(), r0)

    x_prop = X[idx_prop, :]
    y_prop = Y[idx_prop, :]

    fit_prop = get_mle(x_prop, y_prop, pinv_prop)
    beta_prop = fit_prop["par"]

    if np.any(pd.isna(beta_prop)):
        raise ValueError("There are NA or NaN values in the model parameters")

    Xbeta_Final = X @ beta_prop
    P_prop = _sigmoid(Xbeta_Final).reshape(-1, 1)
    W_All = (P_prop * (1 - P_prop)).flatten()

    Xbeta_GAM = _fit_gam_predict(
        X_train=x_prop,
        y_train=y_prop.flatten(),
        X_full=X,
        model=model
    )

    Xbeta_Final = Xbeta_Final.reshape(-1, 1)
    Xbeta_GAM = np.asarray(Xbeta_GAM).reshape(-1, 1)
    f_estimate = Xbeta_GAM - Xbeta_Final

    if proportion * N != r0:
        n_prop = int(np.ceil(proportion * N))
        pinv_proportion = np.repeat(N, n_prop)
        idx_proportion = _stratified_sample_indices(Y.flatten(), n_prop)

        X_proportion = X[idx_proportion, :]
        Y_proportion = Y[idx_proportion, :]

        fit_prop_full = get_mle(X_proportion, Y_proportion, pinv_proportion)
        Beta_Estimate_Full = fit_prop_full["par"]

        Xbeta_proportion = X @ Beta_Estimate_Full

        Xbeta_GAM_proportion = _fit_gam_predict(
            X_train=X_proportion,
            y_train=Y_proportion.flatten(),
            X_full=X,
            model=model
        )

        Xbeta_proportion = Xbeta_proportion.reshape(-1, 1)
        Xbeta_GAM_proportion = np.asarray(Xbeta_GAM_proportion).reshape(-1, 1)
        F_Estimate_Full = Xbeta_GAM_proportion - Xbeta_proportion

    else:
        Beta_Estimate_Full = beta_prop
        F_Estimate_Full = f_estimate

    resid = Y.flatten() - P_prop.flatten()
    PI_mVc = np.sqrt((resid ** 2) * np.sum(X ** 2, axis=1))
    PI_mVc = PI_mVc / np.sum(PI_mVc)

    p_prop = P_prop[idx_prop].flatten()
    w_prop = W_All[idx_prop]

    W_prop = np.linalg.inv(
        x_prop.T @ (x_prop * w_prop[:, None] * pinv_prop[:, None])
    )

    PI_mMSE = np.sqrt((resid ** 2) * np.sum((X @ W_prop) ** 2, axis=1))
    PI_mMSE = PI_mMSE / np.sum(PI_mMSE)

    L_All, L_All_Temp = _calculate_loss_terms(
        X=X,
        x_prop=x_prop,
        idx_prop=idx_prop,
        f_estimate=f_estimate,
        beta_prop=beta_prop,
        P_prop=P_prop,
        W_All=W_All,
        r0=r0,
        N=N
    )

    L1_diff = np.abs(L_All_Temp[1] - L_All[:, 1])
    PI_L1 = np.max(L1_diff) - L1_diff
    PI_L1 = PI_L1 / np.sum(PI_L1)

    RL_diff = np.abs(L_All_Temp[0] - L_All[:, 0])
    PI_RLmAMSE = np.max(RL_diff) - RL_diff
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
        pinv_prop=pinv_prop,
        Beta_Estimate_Full=Beta_Estimate_Full,
        F_Estimate_Full=F_Estimate_Full,
        PI_mMSE=PI_mMSE,
        PI_mVc=PI_mVc,
        PI_L1=PI_L1,
        PI_RLmAMSE=PI_RLmAMSE,
        PI_RLmAMSE_LO=PI_RLmAMSE_LO,
        PI_RLmAMSE_Pow=PI_RLmAMSE_Pow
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


def _fit_gam_predict(X_train, y_train, X_full, model="Auto"):
    X_train_gam, X_full_gam = _remove_intercept_for_gam(X_train, X_full)

    if model == "Auto":
        terms = s(0)
        for j in range(1, X_train_gam.shape[1]):
            terms += s(j)
        gam = LogisticGAM(terms).fit(X_train_gam, y_train)
    else:
        gam = LogisticGAM(model).fit(X_train_gam, y_train)

    prob = gam.predict_mu(X_full_gam)
    prob = np.clip(prob, 1e-12, 1 - 1e-12)
    return np.log(prob / (1 - prob))


def _remove_intercept_for_gam(X_train, X_full):
    if np.all(X_full[:, 0] == 1):
        return X_train[:, 1:], X_full[:, 1:]
    return X_train, X_full


def _calculate_loss_terms(X, x_prop, idx_prop, f_estimate,
                          beta_prop, P_prop, W_All, r0, N):
    f_prop = f_estimate[idx_prop, :]
    p_prop = P_prop[idx_prop].reshape(-1)
    w_prop = W_All[idx_prop].reshape(-1)

    H_prop1 = x_prop.T @ (x_prop * w_prop[:, None])
    H_prop = np.linalg.inv(H_prop1)

    p_Tr = _sigmoid((X @ beta_prop).reshape(-1,1) + f_estimate.reshape(-1,1)).reshape(-1,1)
    W_Tr = (p_Tr * (1 - p_Tr)).reshape(-1)

    p_Tr_prop = p_Tr[idx_prop].reshape(-1)
    w_Tr_prop = W_Tr[idx_prop].reshape(-1)

    H_Tr_prop = x_prop.T @ (x_prop * w_Tr_prop[:, None])

    Temp_prop = (w_prop[:, None] * x_prop) @ H_prop
    b_r_prop = x_prop.T @ (p_Tr_prop - p_prop).reshape(-1, 1)

    L1_r0 = np.trace(Temp_prop @ H_Tr_prop @ Temp_prop.T)
    Temp_diff = (x_prop @ H_prop @ b_r_prop) - f_prop
    L2_r0 = np.sum((w_prop.reshape(-1, 1) * Temp_diff) ** 2)
    L1_r0_1 = np.trace(Temp_prop @ H_prop1 @ Temp_prop.T)

    L_All_Temp = np.array([L1_r0 + L2_r0, L1_r0_1])

    r0_Temp = 1 + 1 / r0
    L_All = np.zeros((N, 2))

    for a in range(N):
        X_a = X[a, :].reshape(1, -1)

        XtW_X = H_prop1 + X_a.T @ (X_a * W_All[a])
        H_r0 = np.linalg.inv(XtW_X)

        Temp1 = (w_prop[:, None] * x_prop) @ H_r0
        H_Tr0 = H_Tr_prop + X_a.T @ (X_a * W_Tr[a])

        L1_r0_a = r0_Temp * np.sum((Temp1 @ H_Tr0) * Temp1)

        XH_r0 = x_prop @ H_r0
        XH_b_r0 = XH_r0 @ b_r_prop
        diff = r0_Temp * XH_b_r0 - f_prop
        L2_r0_a = np.sum((w_prop.reshape(-1, 1) * diff) ** 2)

        L1_r0_1_a = r0_Temp * np.sum((Temp1 @ XtW_X) * Temp1)

        L_All[a, :] = [L1_r0_a + L2_r0_a, L1_r0_1_a]

    return L_All, L_All_Temp


def _run_sampling_loop(
    r0,
    rf,
    Y,
    X,
    N,
    Alpha,
    idx_prop,
    pinv_prop,
    Beta_Estimate_Full,
    F_Estimate_Full,
    PI_mMSE,
    PI_mVc,
    PI_L1,
    PI_RLmAMSE,
    PI_RLmAMSE_LO,
    PI_RLmAMSE_Pow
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

    Sample_mMSE = [idx_prop]
    Sample_mVc = [idx_prop]
    Sample_L1 = [idx_prop]
    Sample_RLmAMSE = [idx_prop]
    Sample_RLmAMSE_LO = [[idx_prop] for _ in range(n_alpha)]
    Sample_RLmAMSE_Pow = [[idx_prop] for _ in range(n_alpha)]

    for arr in [Utility_mMSE, Utility_mVc, Utility_L1, Utility_RLmAMSE]:
        arr[:, 0] = rf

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

            beta, utility, amse = _fit_logistic_subsample(
                idx=idx,
                idx_prop=idx_prop,
                prob=prob,
                X=X,
                Y=Y,
                pinv_prop=pinv_prop,
                Beta_Estimate_Full=Beta_Estimate_Full,
                F_Estimate_Full=F_Estimate_Full
            )

            outputs[key] = (idx, beta, utility, amse)

        for label, beta_arr, util_arr, amse_arr, sample_list in [
            ("mMSE", beta_mMSE, Utility_mMSE, AMSE_mMSE, Sample_mMSE),
            ("mVc", beta_mVc, Utility_mVc, AMSE_mVc, Sample_mVc),
            ("L1", beta_L1, Utility_L1, AMSE_L1, Sample_L1),
            ("RLmAMSE", beta_RLmAMSE, Utility_RLmAMSE, AMSE_RLmAMSE, Sample_RLmAMSE)
        ]:
            idx, beta, utility, amse = outputs[label]
            beta_arr[i, :] = np.concatenate(([r], beta))
            util_arr[i, :] = np.concatenate(([r], utility))
            amse_arr[i, :] = np.concatenate(([r], amse))
            sample_list.append(idx)

        for j in range(n_alpha):
            for prob_matrix, beta_list, util_list, amse_list, sample_list in [
                (PI_RLmAMSE_LO, beta_RLmAMSE_LO, Utility_RLmAMSE_LO, AMSE_RLmAMSE_LO, Sample_RLmAMSE_LO),
                (PI_RLmAMSE_Pow, beta_RLmAMSE_Pow, Utility_RLmAMSE_Pow, AMSE_RLmAMSE_Pow, Sample_RLmAMSE_Pow)
            ]:
                idx = np.random.choice(N, size=int(r - r0), replace=True, p=prob_matrix[:, j])

                beta, utility, amse = _fit_logistic_subsample(
                    idx=idx,
                    idx_prop=idx_prop,
                    prob=prob_matrix[:, j],
                    X=X,
                    Y=Y,
                    pinv_prop=pinv_prop,
                    Beta_Estimate_Full=Beta_Estimate_Full,
                    F_Estimate_Full=F_Estimate_Full
                )

                beta_list[j][i, :] = np.concatenate(([r], beta))
                util_list[j][i, :] = np.concatenate(([r], utility))
                amse_list[j][i, :] = np.concatenate(([r], amse))
                sample_list[j].append(idx)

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
        "Sample_mMSE": Sample_mMSE,
        "Sample_mVc": Sample_mVc,
        "Sample_L1": Sample_L1,
        "Sample_RLmAMSE": Sample_RLmAMSE,
        "Sample_RLmAMSE_LO": Sample_RLmAMSE_LO,
        "Sample_RLmAMSE_Pow": Sample_RLmAMSE_Pow
    }


def _fit_logistic_subsample(idx, idx_prop, prob, X, Y, pinv_prop,
                            Beta_Estimate_Full, F_Estimate_Full):
    idx_all = np.concatenate([idx, idx_prop])
    x_sub = X[idx_all, :]
    y_sub = Y[idx_all, :]

    weights = np.concatenate([1 / prob[idx], pinv_prop])

    fit = get_mle(x_sub, y_sub, weights)
    beta = fit["par"].flatten()

    Xbeta_r0 = (x_sub @ Beta_Estimate_Full).reshape(-1,1)
    p_r0 = _sigmoid(Xbeta_r0).reshape(-1,1)
    W_r0 = (p_r0 * (1 - p_r0)).reshape(-1)

    H_r0 = np.linalg.inv(x_sub.T @ (x_sub * W_r0[:, None]))
    Temp1 = (W_r0[:, None] * x_sub) @ H_r0

    Tempsy = x_sub @ H_r0 @ x_sub.T
    Tempsy1 = (W_r0[:, None] * Tempsy) * W_r0[None, :]

    utility = np.array([
        np.trace(H_r0),
        np.trace(Tempsy),
        np.trace(Tempsy1)
    ])

    f_r0 = F_Estimate_Full[idx_all, :].reshape(-1, 1)
    
    p_Tr0 = _sigmoid(Xbeta_r0 + f_r0).reshape(-1, 1)
    W_Tr0 = (p_Tr0 * (1 - p_Tr0)).reshape(-1)

    H_Tr0 = x_sub.T @ (x_sub * W_Tr0[:, None])
    b_r0 = x_sub.T @ (p_Tr0 - p_r0)

    L1_r0 = np.trace(Temp1 @ H_Tr0 @ Temp1.T)
    Temp_diff = (x_sub @ H_r0 @ b_r0) - f_r0
    L2_r0 = np.sum((W_r0.reshape(-1, 1) * Temp_diff) ** 2)

    amse = np.array([L1_r0, L2_r0, L1_r0 + L2_r0])

    return beta, utility, amse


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


def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    z = np.clip(z, -700, 700)
    return 1 / (1 + np.exp(-z))


def _log_odds_transform(prob, alpha):
    eps = 1e-12
    p = np.clip(prob, eps, 1 - eps)
    transformed = (1 + np.exp(-alpha * np.log(p / (1 - p)))) ** (-1)
    return transformed / np.sum(transformed)


def _power_transform(prob, alpha):
    transformed = prob ** alpha
    return transformed / np.sum(transformed)


def _stratified_sample_indices(response, n_total):
    response = np.asarray(response).flatten()

    ind_0 = np.where(response == 0)[0]
    ind_1 = np.where(response == 1)[0]

    p_0 = len(ind_0) / len(response)
    n_0 = int(round(n_total * p_0))
    n_1 = n_total - n_0

    samp_0 = np.random.choice(ind_0, size=n_0, replace=False)
    samp_1 = np.random.choice(ind_1, size=n_1, replace=False)

    return np.sort(np.concatenate([samp_0, samp_1]))
