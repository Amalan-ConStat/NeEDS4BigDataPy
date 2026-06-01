import numpy as np
import statsmodels.api as sm

def check_inputs(r0, rf, Y, X, N, family):
    """Validate inputs and standardise arrays."""
    if any(pd_val in [None, np.nan] for pd_val in [r0, N]) or family not in ["linear", "logistic", "poisson"]:
        raise ValueError("Invalid inputs: NA, NaN or unsupported family type.")
    Y = np.asarray(Y).reshape(-1, 1)
    X = np.asarray(X)
    rf = np.asarray(rf, dtype=int)
    if (N != X.shape[0]) or (N != Y.shape[0]):
        raise ValueError("N does not match size of X or Y.")
    if np.any(np.isnan(X)) or np.any(np.isnan(Y)):
        raise ValueError("Missing or NaN values in X or Y.")
    if np.any(2 * r0 > rf):
        raise ValueError("2*r0 cannot be greater than rf.")
    return Y, X, rf

def get_mle(x, y, w, max_iter=200, tol=1e-6):
    """Weighted logistic regression via Newton–Raphson."""
    x = np.asarray(x)
    y = np.asarray(y).flatten()
    w = np.asarray(w).flatten()

    beta = np.zeros(x.shape[1])
    for i in range(max_iter):
        pr = 1 - 1 / (1 + np.exp(x @ beta))
        W = (pr * (1 - pr) * w)[:, None]
        H = x.T @ (W * x)
        S = np.sum((y - pr)[:, None] * w[:, None] * x, axis=0)

        try:
            delta = np.linalg.solve(H, S)
        except np.linalg.LinAlgError:
            raise ValueError("Singular Hessian matrix; cannot converge.")
        
        beta_new = beta + delta
        if np.sum((beta_new - beta) ** 2) < tol:
            return {"par": beta_new, "message": "Successful convergence", "iter": i + 1}
        beta = beta_new
    raise ValueError("Maximum iterations reached without convergence.")

def stratified_sample_indices(response, n_total):
    """Stratified sampling indices for binary response (0/1)."""
    response = np.asarray(response).flatten()
    ind_0 = np.where(response == 0)[0]
    ind_1 = np.where(response == 1)[0]
    p_0 = len(ind_0) / len(response)
    n_0 = round(n_total * p_0)
    n_1 = n_total - n_0
    samp_ind_0 = np.random.choice(ind_0, size=n_0, replace=False)
    samp_ind_1 = np.random.choice(ind_1, size=n_1, replace=False)
    return np.sort(np.concatenate([samp_ind_0, samp_ind_1]))
