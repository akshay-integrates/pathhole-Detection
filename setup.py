#!/usr/bin/env python3
"""Setup script for PotholeVision."""

from setuptools import setup, find_packages

setup(
    name="potholevision",
    version="0.1.0",
    description="AI-powered pothole detection using deep learning",
    author="PotholeVision Team",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "ultralytics>=8.0.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "pandas>=2.0.0",
        "click>=8.0.0",
        "gpxpy>=1.6.0",
        "folium>=0.14.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "mypy>=1.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "potholevision=potholevision.cli:main",
        ],
    },
    python_requires=">=3.8",
    license="AGPL-3.0",
)