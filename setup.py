from setuptools import setup, find_packages

setup(
    name="fber",
    version="0.2.0",
    description="Fourier-Bound Expert Routing for Closed-Form Neural Networks",
    author="Prakateessh",
    packages=find_packages(exclude=["tests", "scripts"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.2.0",
        "pandas>=1.3.0",
    ],
)
