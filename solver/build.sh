#!/bin/bash
# Compiles the C++ part. Needs clang++ (set CXX for another compiler).
cd "$(dirname "$0")" && "${CXX:-clang++}" -O3 -march=native -ffast-math -fhonor-nans -std=c++17 -shared -fPIC core.cpp -o core.so -lpthread
