
from setuptools import setup, find_packages


setup(
    name="parking_env",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "gymnasium",
        "numpy",
        "matplotlib",
        "shapely"
    ]
)
