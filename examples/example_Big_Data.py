import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from NeEDS4BigDataPy import GenGLMdata, GenModelMissGLMdata

# Example 1: Linear regression -----------------------------------------
No_Of_Var = 2
Beta = np.array([-1, 2, 1])
N = 5000

Dist = "MVNormal"
Dist_Par = {
    "Mean": np.repeat(0, No_Of_Var),
    "Variance": np.diag(np.repeat(2, No_Of_Var)),
    "Error_Variance": 0.5
}
family = "linear"

Results = GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, family)
print("Linear example columns:", Results["Complete_Data"].columns)
print(Results["Complete_Data"].head())

# Example 2: Logistic regression ---------------------------------------
Dist = "Normal"
Dist_Par = {"Mean": 0, "Variance": 1}
family = "logistic"

Results = GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, family)
print("\nLogistic example columns:", Results["Complete_Data"].columns)
print(Results["Complete_Data"].head())

# Example 3: Poisson regression ----------------------------------------
Dist = "Uniform"
Dist_Par = {"Min": 0, "Max": 1}
family = "poisson"

Results = GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, family)
print("\nPoisson example columns:", Results["Complete_Data"].columns)
print(Results["Complete_Data"].head())

# --- GenModelMissGLMdata ---
Beta = np.array([-1, 0.75, 0.75, 1])
Var_Epsilon = 0.5
family = "linear"
N = 10000

# Generate X_1 (two uniform covariates)
X_1 = np.random.uniform(-1, 1, size=(N, 2))

# Compute misspecification term
Temp = np.prod(X_1, axis=1)
Misspecification = (Temp - np.mean(Temp)) / np.sqrt(np.mean(Temp**2) - np.mean(Temp)**2)

# Combine with intercept
X_Data = np.column_stack((np.ones(N), X_1))  # Equivalent to cbind(X0=1, X_1)

# --- Example 1: Linear regression with misspecification ---
Results = GenModelMissGLMdata(N, X_Data, Misspecification, Beta, Var_Epsilon, family="linear")
print("Linear example columns:", Results["Complete_Data"].columns)
print(Results["Complete_Data"].head())

# --- Example 2: Logistic regression with misspecification ---
Results = GenModelMissGLMdata(N, X_Data, Misspecification, Beta, Var_Epsilon=None, family="logistic")
print("\nLogistic example columns:", Results["Complete_Data"].columns)
print(Results["Complete_Data"].head())

# --- Example 3: Poisson regression with misspecification ---
Results = GenModelMissGLMdata(N, X_Data, Misspecification, Beta, Var_Epsilon=None, family="poisson")
print("\nPoisson example columns:", Results["Complete_Data"].columns)
print(Results["Complete_Data"].head())