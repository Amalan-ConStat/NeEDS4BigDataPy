import numpy as np
from NeEDS4BigDataPy import LeverageSampling
from NeEDS4BigDataPy import GenGLMdata
from NeEDS4BigDataPy import plot_Beta

# LeverageSampling
# ------------------ Linear example ------------------
Dist = "Normal"
Dist_Par = {"Mean": 0, "Variance": 1, "Error_Variance": 0.5}
No_Of_Var = 2
Beta = np.array([-1, 2, 1])
N = 10000
Family = "linear"

Full_Data = GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, Family)
Original_Data = Full_Data["Complete_Data"]

rf = np.tile(np.array([6, 9, 12]) * 100, 100)

Results = LeverageSampling(
    rf=rf,
    Y=np.asarray(Original_Data.iloc[:, [0]]),
    X=np.asarray(Original_Data.iloc[:, 1:]),
    N=len(Original_Data),
    S_alpha=0.95,
    family="linear"
)

print(Results["Beta_Estimates"].head())
print(Results["Variance_Epsilon_Estimates"].head())
print(Results["Sampling_Probability"].head())
plot_Beta(Results)

# ------------------ Logistic example ------------------
Dist = "Normal"
Dist_Par = {"Mean": 0, "Variance": 1}
No_Of_Var = 2
Beta = np.array([-1, 2, 1])
N = 10000
Family = "logistic"

Full_Data = GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, Family)
Original_Data = Full_Data["Complete_Data"]

rf = np.tile(np.array([6, 9, 12]) * 100, 100)

Results = LeverageSampling(
    rf=rf,
    Y=np.asarray(Original_Data.iloc[:, [0]]),
    X=np.asarray(Original_Data.iloc[:, 1:]),
    N=len(Original_Data),
    S_alpha=0.95,
    family="logistic"
)

print(Results["Beta_Estimates"].head())
print(Results["Sampling_Probability"].head())
plot_Beta(Results)

# ------------------ Poisson example ------------------
Dist = "Normal"
Dist_Par = {"Mean": 0, "Variance": 1}
No_Of_Var = 2
Beta = np.array([-1, 0.5, 0.5])
N = 10000
Family = "poisson"

Full_Data = GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, Family)
Original_Data = Full_Data["Complete_Data"]

rf = np.tile(np.array([6, 9, 12]) * 100, 100)

Results = LeverageSampling(
    rf=rf,
    Y=np.asarray(Original_Data.iloc[:, [0]]),
    X=np.asarray(Original_Data.iloc[:, 1:]),
    N=len(Original_Data),
    S_alpha=0.95,
    family="poisson"
)

print(Results["Beta_Estimates"].head())
print(Results["Sampling_Probability"].head())
plot_Beta(Results)