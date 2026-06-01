from setuptools import setup

setup(
    name="NeEDS4BigData",
    version="1.0.1",
    py_modules=["ALoptimalGLMSub", "AoptimalGauLMSub","AoptimalMCGLMSub",
                "LeverageSampling","LCCsampling",
                "modelRobustLinSub","modelRobustLogSub","modelRobustPoiSub",
                "modelMissLinSub","modelMissLogSub","modelMissPoiSub",
                "plot_Beta","plot_AMSE",
                "utils"],
    install_requires=["numpy", "pandas", "statsmodels","pygam","matplotlib"],
    author="Amalan Mahendran",
    description="Python implementation of subsampling methods for big data under GLMs from NeEDS4BigData.",
    python_requires=">=3.9",
)
