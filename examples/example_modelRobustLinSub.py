import numpy as np
import pandas as pd
from itertools import combinations

from NeEDS4BigDataPy import modelRobustLinSub
from NeEDS4BigDataPy import plot_Beta

# Example data
np.random.seed(123)

N = 10000

X1 = np.random.normal(0, 1, N)
X2 = np.random.normal(0, 1, N)
X3 = np.random.normal(0, 1, N)

X0 = np.ones(N)

Y = (
    -1
    + 2 * X1
    + 1 * X2
    + 0.5 * X3
    + 0.3 * X1 ** 2
    + np.random.normal(0, np.sqrt(0.5), N)
)

Original_Data = pd.DataFrame({
    "Y": Y,
    "X0": X0,
    "X1": X1,
    "X2": X2,
    "X3": X3
})

# Add squared terms
No_of_Variables = 3
Squared_Terms = [f"X{i}^2" for i in range(1, No_of_Variables + 1)]

for i in range(1, No_of_Variables + 1):
    Original_Data[f"X{i}^2"] = Original_Data[f"X{i}"] ** 2

All_Covariates = list(Original_Data.columns[1:])

# Candidate models
All_Models = {}

base_terms = ["X0"] + [f"X{i}" for i in range(1, No_of_Variables + 1)]
All_Models["Model_1"] = base_terms

term_no = 2
for k in range(1, len(Squared_Terms) + 1):
    for combo in combinations(Squared_Terms, k):
        All_Models[f"Model_{term_no}"] = base_terms + list(combo)
        term_no += 1

# Keep a smaller subset, similar to the R example
selected_names = ["Model_1", "Model_2", "Model_3", "Model_4"]
All_Models = {name: All_Models[name] for name in selected_names}

r0 = 300
rf = np.tile(np.array([6, 9, 12]) * 100, 100)

Apriori_probs = np.repeat(1 / len(All_Models), len(All_Models))

Results = modelRobustLinSub(
    r0=r0,
    rf=rf,
    Y=np.asarray(Original_Data.iloc[:, [0]]),
    X=np.asarray(Original_Data.iloc[:, 1:]),
    N=len(Original_Data),
    Apriori_probs=Apriori_probs,
    All_Combinations=All_Models,
    All_Covariates=All_Covariates
)

print(Results["Beta_Estimates"]["Model_1"].head())
print(Results["Variance_Epsilon_Estimates"].head())
print(Results["Subsampling_Probability"].head())
Results_Plot = plot_Beta(Results)
