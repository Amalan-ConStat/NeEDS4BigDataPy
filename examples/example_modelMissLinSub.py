import numpy as np
import pandas as pd

from NeEDS4BigDataPy import modelMissLinSub
from NeEDS4BigDataPy import plot_Beta
from NeEDS4BigDataPy import plot_AMSE

np.random.seed(123)

Beta = np.array([-1, 0.75, 0.75, 1]).reshape(-1, 1)
Var_Epsilon = 0.5
N = 10000

X_1 = np.random.uniform(-1, 1, size=(N, 2))

Temp = np.prod(X_1, axis=1)
Misspecification = (Temp - np.mean(Temp)) / np.sqrt(np.mean(Temp ** 2) - np.mean(Temp) ** 2)

X_Data = np.column_stack([
    np.ones(N),
    X_1
])

epsilon = np.random.normal(0, np.sqrt(Var_Epsilon), size=(N, 1))

X_beta = X_Data @ Beta[:3]
Y = X_beta + Beta[3] * Misspecification.reshape(-1, 1) + epsilon

Original_Data = pd.DataFrame(
    np.column_stack([Y, X_Data]),
    columns=["Y", "X0", "X1", "X2"]
)

r0 = 100
rf = np.tile(np.array([6, 9, 12]) * 100, 100)

Results = modelMissLinSub(
    r0=r0,
    rf=rf,
    Y=np.asarray(Original_Data.iloc[:, [0]]),
    X=np.asarray(Original_Data.iloc[:, 1:]),
    N=N,
    Alpha=10,
    proportion=0.5
)

print(Results["Beta_Estimates"].head())
print(Results["Variance_Epsilon_Estimates"].head())
print(Results["Utility_Estimates"].head())
print(Results["AMSE_Estimates"].head())
print(Results["Subsampling_Probability"].head())
plot_Beta(Results)
plot_AMSE(Results)