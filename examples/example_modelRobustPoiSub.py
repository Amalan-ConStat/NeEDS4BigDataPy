import numpy as np
import pandas as pd
from itertools import combinations

from NeEDS4BigDataPy import modelRobustPoiSub
from NeEDS4BigDataPy import plot_Beta

np.random.seed(123)

N = 10000

X1 = np.random.normal(0, 1, N)
X2 = np.random.normal(0, 1, N)
X3 = np.random.normal(0, 1, N)

eta = -1 + 0.5 * X1 + 0.5 * X2 + 0.3 * X3
mu = np.exp(eta)

Y = np.random.poisson(mu, N)

Original_Data = pd.DataFrame({
    "Y": Y,
    "X1": X1,
    "X2": X2,
    "X3": X3
})

No_of_Variables = 3
Squared_Terms = [f"X{i}^2" for i in range(1, No_of_Variables + 1)]

for i in range(1, No_of_Variables + 1):
    Original_Data[f"X{i}^2"] = Original_Data[f"X{i}"] ** 2

All_Covariates = list(Original_Data.columns[1:])

base_terms = [f"X{i}" for i in range(1, No_of_Variables + 1)]

All_Models = {}
All_Models["Model_1"] = base_terms

term_no = 2
for k in range(1, len(Squared_Terms) + 1):
    for combo in combinations(Squared_Terms, k):
        All_Models[f"Model_{term_no}"] = base_terms + list(combo)
        term_no += 1

All_Models = {
    "Model_1": All_Models["Model_1"],
    "Model_2": All_Models["Model_2"],
    "Model_3": All_Models["Model_3"],
    "Model_4": All_Models["Model_4"]
}

r0 = 300
rf = np.tile(np.array([6, 9, 12]) * 100, 100)

Apriori_probs = np.repeat(1 / len(All_Models), len(All_Models))

Results = modelRobustPoiSub(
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
print(Results["Subsampling_Probability"].head())
Results_Plot = plot_Beta(Results)