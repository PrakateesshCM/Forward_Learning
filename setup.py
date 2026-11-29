from setuptools import setup, find_packages

setup(
    name="fber",
    version="0.1.0",
    description="Fourier-Bound Expert Routing for Closed-Form Neural Networks",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
    ],
)