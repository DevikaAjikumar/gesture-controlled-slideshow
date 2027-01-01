from setuptools import setup

# This repository's root directory *is* the ss26_gesture_ml_core package (setup.py
# lives next to layers.py, models.py, etc.), so plain find_packages() never
# discovers the root-level modules as part of a package - it only finds the
# Examples/ subdirectory. Explicitly mapping the package to "." makes
# `pip install .` / `pip install git+https://...` actually install an
# importable ss26_gesture_ml_core module instead of empty metadata.
setup(
    name="ss26_gesture_ml_core",
    version="0.1.0",
    description="Custom Machine Learning Framework for Gesture Detection",
    package_dir={"ss26_gesture_ml_core": "."},
    packages=["ss26_gesture_ml_core", "ss26_gesture_ml_core.Examples"],
    install_requires=[
        "numpy",
        "matplotlib",
        "seaborn",
    ],
    python_requires=">=3.6",
)