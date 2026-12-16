@echo off
title QuantShelby C++17 OpenMP Native Engine Builder
cd /d "%~dp0"

echo [1/2] Compiling quant_core.cpp -> quant_core.dll (C++17 + OpenMP + O3)...
where g++ >nul 2>&1
if not errorlevel 1 (
    g++ -O3 -ffast-math -shared -fopenmp -std=c++17 quant_core.cpp -o quant_core.dll
    if errorlevel 1 (
        echo [ERROR] g++ compilation failed.
        pause
        exit /b 1
    )
    echo [OK] Built quant_core.dll via MinGW-w64 g++!
) else (
    where cl >nul 2>&1
    if not errorlevel 1 (
        cl /O2 /openmp /std:c++17 /LD quant_core.cpp /Fe:quant_core.dll
        echo [OK] Built quant_core.dll via MSVC!
    ) else (
        echo [WARN] Neither g++ (MinGW-w64/MSYS2) nor MSVC cl.exe found in PATH.
        echo        QuantShelby will automatically use its NumPy vectorized fallback.
        pause
        exit /b 0
    )
)

echo [2/2] Running C++17 Zero-Copy Benchmark on 218 F&O Stocks...
python -c "import numpy as np, cpp_bridge; assert cpp_bridge.CPP_ENABLED; c=np.cumprod(1+np.random.default_rng(1).normal(0,0.015,(218,120)),axis=1)*1000; out,lbl,ms=cpp_bridge.run_batch_alpha_scan_fast(c,c*1.01,c*0.99,np.full_like(c,5e5)); print('C++17 LIVE:', lbl, '| Shape:', out.shape)"
pause
