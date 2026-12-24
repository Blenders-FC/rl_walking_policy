from glob import glob
import os
from setuptools import find_packages, setup

package_name = "rl_walking_policy"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "numpy"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="BlendersFC",
    maintainer_email="blendersfc@example.com",
    description="Simulation-only NumPy deployment of the pretrained OP3 PPO walking policy.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "op3_ppo_walking = rl_walking_policy.node:main",
            "download_op3_walk_policy = rl_walking_policy.download:main",
        ],
    },
)
