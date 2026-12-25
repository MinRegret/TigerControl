# sets up package

import setuptools

# 0.xx = alpha, 1.xx = beta, >2.xx = full release
version = '0.1'

setuptools.setup(
    name='tigercontrol',
    url='https://github.com/MinRegret/tigercontrol',
    author='Google AI Princeton',
    author_email='johnolof@gmail.com',
    packages=setuptools.find_packages(include=["tigercontrol", "tigercontrol.*"]),
    install_requires=open('requirements.txt').read().splitlines(),
    version=version,
    license='Apache License 2.0',
    description='Princeton control framework',
    long_description=open('README.md').read(),
	classifiers=[
		"Programming Language :: Python :: 3",
		"License :: OSI Approved :: Apache Software License",
		"Operating System :: OS Independent",
	],
)