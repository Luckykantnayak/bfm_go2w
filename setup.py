"""Installation script for the 'legged_gym' python package."""

from setuptools import setup, find_packages

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    "isaacgym",
    "matplotlib",
    "tensorboard",
    "torch>=1.4.0",
    "torchvision>=0.5.0",
    "numpy>=1.16.4,<=1.22.4",
    "setuptools==59.5.0",
    "gym>=0.17.1",
    "GitPython",
]

# Installation operation
setup(
    name="legged_gym",
    version="1.0.0",
    author="Lucky Kant Nayak",
    packages=find_packages(),
    author_email="nayakluckykan01@gmail.com",
    description="Isaac Gym environments for Legged Robots",
    install_requires=INSTALL_REQUIRES,
)
