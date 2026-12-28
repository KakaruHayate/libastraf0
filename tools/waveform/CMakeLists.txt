cmake_minimum_required(VERSION 3.18)
project(astraf0_speed_comparison LANGUAGES CXX)

# One baseline frontend for all native backends. Only this benchmark needs FFT.
set(POCKETFFT_DIR "${CMAKE_CURRENT_BINARY_DIR}/pocketfft" CACHE PATH "Folder with pocketfft_hdronly.h")
if(NOT EXISTS "${POCKETFFT_DIR}/pocketfft_hdronly.h")
    file(MAKE_DIRECTORY "${POCKETFFT_DIR}")
    file(DOWNLOAD
        "https://raw.githubusercontent.com/mreineck/pocketfft/32424d2067c2e8043dc646a4e49754b2b40cc549/pocketfft_hdronly.h"
        "${POCKETFFT_DIR}/pocketfft_hdronly.h"
        EXPECTED_HASH SHA256=901be067f22067a4336c5ac3cb072dcc0e6eff516ae70e442ea7c5c36432462b
        TLS_VERIFY ON)
endif()

add_library(bench_mel SHARED mel.cpp)
target_include_directories(bench_mel SYSTEM PRIVATE "${POCKETFFT_DIR}")
target_compile_features(bench_mel PRIVATE cxx_std_17)
target_compile_definitions(bench_mel PRIVATE POCKETFFT_NO_MULTITHREADING POCKETFFT_CACHE_SIZE=1)
set_target_properties(bench_mel PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
