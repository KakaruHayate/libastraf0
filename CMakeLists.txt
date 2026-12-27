cmake_minimum_required(VERSION 3.16)
project(libastraf0 VERSION 0.1.1 LANGUAGES CXX)

include(GNUInstallDirs)
option(BUILD_SHARED_LIBS "Build the shared library" ON)
option(ASTRAF0_AVX2 "Include runtime-dispatched AVX2 and FMA kernels on x86-64" ON)
option(ASTRAF0_CLI "Build the raw Mel to CSV example" ON)
option(ASTRAF0_BENCHMARK "Build the CPU benchmark" ON)

find_package(Threads REQUIRED)
add_library(astraf0 src/astraf0.cpp src/model.cpp src/kernels.cpp)
target_link_libraries(astraf0 PRIVATE Threads::Threads)
add_library(astraf0::astraf0 ALIAS astraf0)
target_include_directories(astraf0 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(astraf0 PRIVATE cxx_std_17)
set_target_properties(astraf0 PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(astraf0 PRIVATE ASTRAF0_BUILD PUBLIC ASTRAF0_SHARED)
endif()

if(ASTRAF0_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|X86_64)$"
   AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64"
   AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "ARM" AND (MSVC OR CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    target_sources(astraf0 PRIVATE src/avx2.cpp)
    target_compile_definitions(astraf0 PRIVATE ASTRAF0_AVX2)
    if(MSVC)
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
endif()

if(APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

if(ASTRAF0_CLI)
    add_executable(astraf0_cli examples/cli.cpp)
    target_compile_features(astraf0_cli PRIVATE cxx_std_17)
    target_link_libraries(astraf0_cli PRIVATE astraf0)
    install(TARGETS astraf0_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT cli)
endif()

if(ASTRAF0_BENCHMARK)
    add_executable(astraf0_bench tools/benchmark.cpp)
    target_compile_features(astraf0_bench PRIVATE cxx_std_17)
    target_link_libraries(astraf0_bench PRIVATE astraf0)
    install(TARGETS astraf0_bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

install(TARGETS astraf0 EXPORT astraf0Targets)
install(EXPORT astraf0Targets FILE astraf0Targets.cmake NAMESPACE astraf0::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/astraf0)
install(FILES cmake/astraf0Config.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/astraf0)
install(FILES include/astraf0.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES models/astraf0.onnx models/astraf0-q8.onnx models/LICENSE
        DESTINATION ${CMAKE_INSTALL_DATADIR}/astraf0/models)
install(FILES LICENSE README.md README.zh-CN.md DESTINATION ${CMAKE_INSTALL_DATADIR}/astraf0)
install(FILES docs/build.md docs/build.zh-CN.md docs/integration.md docs/integration.zh-CN.md
        DESTINATION ${CMAKE_INSTALL_DATADIR}/astraf0/docs)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        enable_language(C)
        add_executable(astraf0_test tests/api.c)
        set_target_properties(astraf0_test PROPERTIES LINKER_LANGUAGE CXX)
        target_link_libraries(astraf0_test PRIVATE astraf0)
        foreach(model astraf0 astraf0-q8)
            add_test(NAME ${model} COMMAND astraf0_test ${CMAKE_CURRENT_SOURCE_DIR}/models/${model}.onnx ${model})
            set_tests_properties(${model} PROPERTIES TIMEOUT 120)
        endforeach()
    endif()
endif()
