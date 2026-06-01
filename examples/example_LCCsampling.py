import numpy as np
from NeEDS4BigDataPy import LCCsampling
from NeEDS4BigDataPy import GenGLMdata
from NeEDS4BigDataPy import plot_Beta

# LCCsampling

Dist = "Normal"
Dist_Par = {"Mean": 0, "Variance": 1}
No_Of_Var = 2
Beta = np.array([-1, 2, 1])
N = 10000
Family = "logistic"

Full_Data = GenGLMdata(Dist, Dist_Par, No_Of_Var, Beta, N, Family)
Original_Data = Full_Data["Complete_Data"]

r0 = 300
rf = np.tile(np.array([6, 9, 12]) * 100, 100)

Results = LCCsampling(
    r0=r0,
    rf=rf,
    Y=np.asarray(Original_Data.iloc[:, [0]]),
    X=np.asarray(Original_Data.iloc[:, 1:]),
    N=len(Original_Data)
)

print(Results["Beta_Estimates"].head())
print(Results["Sampling_Probability"].head())
plot_Beta(Results)
