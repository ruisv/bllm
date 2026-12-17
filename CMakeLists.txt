cmake_minimum_required(VERSION 3.22)
project(bllm LANGUAGES CXX VERSION 0.11.1)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)

option(BLLM_BUILD_EXAMPLES "Build the example programs" ON)
option(BLLM_BUILD_PYTHON   "Build the nanobind Python bindings" OFF)
option(BLLM_INSTALL_PYTHON "Install the Python package into site-packages (for conda/pip)" OFF)

# BLLM is the self-built native engine driving `.hbm` graphs straight on a BPU graph runtime —
# bpurt, its own, with the vendor's hbDNN/hbUCP (the runtime bcdl/vision uses) for files bpurt
# refuses — plus, for string I/O, the C++ tokenizer. The old libxlm (OE-LLM SDK) backend was
# removed after native proved a validated superset (tag `v-libxlm-final`, the design notes);
# nothing here probes for the SDK anymore.
#
# Off-board (a Mac checkout) the runtime isn't found: we still configure, so editors and
# `cmake --build` on the docs/tests keep working.
find_package(Hobot QUIET)       # hbDNN / hbUCP / HBRT4
find_package(Tokenizers QUIET)  # HuggingFace `tokenizers` (Rust) via tokenizers-cpp

# ── native backend ───────────────────────────────────────────────────────────
# The model classes (NativeEngine, VisionTower, BeingHStack, …) are header-only so
# the CLI, the Python module and bllm-serve share one implementation with no ABI to
# keep. Two things underneath them are not: `model.json` parsing, and the graph layer
# (`native_graph.h`) over the two runtimes, which is a thin stable wrapper with nothing
# worth inlining and was being recompiled into every translation unit. Downstream links ONE
# thing and gets the include dirs, both runtimes, the tokenizer and the fp16 flag.
#
# bpurt is required wherever the native backend is built: it is the default runtime, and its
# BPU memory and load readers are what bllm.bpu_memory() and bllm-bpu-mem report. It is a
# shared library by necessity (one copy per process holds the BPU), installed on its own;
# its package also carries bputop.
set(BLLM_HAVE_NATIVE OFF)
set(BLLM_HAVE_TOKENIZERS OFF)
if(Hobot_FOUND)
  find_package(bpurt 0.2 REQUIRED)  # bpurt::bpurt — BLLM's own BPU graph runtime
  find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp)
  if(NOT NLOHMANN_JSON_INCLUDE_DIR)
    message(STATUS "BLLM: nlohmann/json.hpp not found — native backend skipped")
  else()
    add_library(bllm_native src/model_config.cc src/native_graph.cc src/runtime.cc
                            src/cpu_ops_loader.cc)
    target_include_directories(bllm_native PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    target_include_directories(bllm_native PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR} src)
    target_link_libraries(bllm_native PUBLIC bpurt::bpurt hobot::dnn)
    # dladdr() for runtimeInfo(); a separate libdl on glibc < 2.34.
    target_link_libraries(bllm_native PRIVATE ${CMAKE_DL_LIBS})
    # NativeHybridEngine embeds an fp16 embedding table and converts with __fp16.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
      target_compile_options(bllm_native PUBLIC -march=armv8.2-a+fp16)
    endif()
    if(Tokenizers_FOUND)
      target_link_libraries(bllm_native PUBLIC tokenizers::tokenizers)
      target_compile_definitions(bllm_native PUBLIC BLLM_HAVE_TOKENIZERS)
      set(BLLM_HAVE_TOKENIZERS ON)
    else()
      message(STATUS "BLLM: tokenizers-cpp not found — native backend speaks token ids "
                     "only (no NativeLlm/NativeVlm; set -DTOKENIZERS_ROOT)")
    endif()
    # ALIAS is build-tree only; EXPORT_NAME is what makes `bllm::native` resolve
    # for a downstream find_package(bllm).
    set_target_properties(bllm_native PROPERTIES EXPORT_NAME native)
    add_library(bllm::native ALIAS bllm_native)
    set(BLLM_HAVE_NATIVE ON)
    message(STATUS "BLLM: native backend enabled: bpurt, libdnn for what bpurt refuses "
                   "(tokenizer: ${BLLM_HAVE_TOKENIZERS})")
  endif()
endif()

# ── CPU kernels (libbllm_cpu_ops.so) ─────────────────────────────────────────
# Loaded by libdnn, never linked: see src/cpu_ops/plugin.cc. Models on bpurt do not use it
# (bpurt has kernels of its own, the same arithmetic); it is for files bpurt refuses and for
# BLLM_RUNTIME=dnn. Building it takes the runtime's kernel headers (ude/, hbtl/), which the
# board image does not carry — they are in the OpenExplorer hbdk4_runtime_aarch64 wheel,
# under hbdk4/runtime/.../include. Without them the rest of BLLM builds the same and libdnn's
# own kernels are used; the conda package ships the library built.
set(BLLM_HBTL_INCLUDE_DIR "" CACHE PATH "directory holding the hobot kernel headers ude/ and hbtl/")
if(BLLM_HAVE_NATIVE)
  find_path(BLLM_HBTL_INCLUDE hbtl/internal/Dispatch/Dispatcher.h
    HINTS "${BLLM_HBTL_INCLUDE_DIR}" NO_DEFAULT_PATH)
  find_library(HOBOT_HBTL_LIB NAMES hbtl HINTS "${HOBOT_LIB_DIR}" PATHS "${HOBOT_SYSTEM_LIB_DIR}")
  if(BLLM_HBTL_INCLUDE AND HOBOT_HBTL_LIB)
    find_package(Threads REQUIRED)
    add_library(bllm_cpu_ops MODULE src/cpu_ops/plugin.cc)
    target_include_directories(bllm_cpu_ops PRIVATE src)
    target_include_directories(bllm_cpu_ops SYSTEM PRIVATE "${BLLM_HBTL_INCLUDE}")
    target_compile_options(bllm_cpu_ops PRIVATE -O3 -march=armv8.2-a -fvisibility=hidden)
    target_link_libraries(bllm_cpu_ops PRIVATE hobot::dnn "${HOBOT_HBTL_LIB}" Threads::Threads)
    # now: a symbol this runtime lacks fails the load, which the runtime logs and survives,
    # instead of the first call. nodelete: its worker threads outlive any dlclose.
    target_link_options(bllm_cpu_ops PRIVATE -Wl,-z,now -Wl,-z,nodelete -Wl,--no-undefined
                        -Wl,--allow-shlib-undefined)
    # where enableCpuOps() looks in the build tree: ../lib from the examples, and beside the
    # extension module for an in-tree `import bllm`
    set_target_properties(bllm_cpu_ops PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
    if(BLLM_BUILD_PYTHON)
      add_custom_command(TARGET bllm_cpu_ops POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:bllm_cpu_ops> "${CMAKE_CURRENT_SOURCE_DIR}/python/bllm/")
    endif()
    install(TARGETS bllm_cpu_ops LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
    # the kernel against the runtime's own, on the board (tests/test_cpu_ops.py runs it)
    add_executable(cpu_ops_vs_stock tests/cpu_ops_vs_stock.cc)
    target_include_directories(cpu_ops_vs_stock SYSTEM PRIVATE "${BLLM_HBTL_INCLUDE}")
    target_link_libraries(cpu_ops_vs_stock PRIVATE hobot::dnn "${HOBOT_HBTL_LIB}" ${CMAKE_DL_LIBS})
    target_link_options(cpu_ops_vs_stock PRIVATE -Wl,--allow-shlib-undefined)
    message(STATUS "BLLM: CPU kernels enabled (libbllm_cpu_ops.so)")
  else()
    message(STATUS "BLLM: CPU kernels skipped — set -DBLLM_HBTL_INCLUDE_DIR to build them")
  endif()
endif()

if(NOT BLLM_HAVE_NATIVE)
  message(WARNING "BLLM: the native backend isn't buildable here — headers only. "
                  "This is expected on a dev host; build on the board.")
endif()

# ── examples / python ────────────────────────────────────────────────────────
if(BLLM_BUILD_EXAMPLES AND BLLM_HAVE_NATIVE)
  add_subdirectory(examples)
endif()

if(BLLM_BUILD_PYTHON)
  if(NOT BLLM_HAVE_NATIVE)
    message(FATAL_ERROR "BLLM_BUILD_PYTHON needs the native backend (board only).")
  endif()
  add_subdirectory(python)
endif()

# ── install / export (downstream: find_package(bllm)) ────────────────────────
include(CMakePackageConfigHelpers)
set(BLLM_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/bllm)

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(BLLM_HAVE_NATIVE)
  install(TARGETS bllm_native EXPORT bllmTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(EXPORT bllmTargets NAMESPACE bllm:: DESTINATION ${BLLM_CMAKE_DIR})
endif()

# The exported target names hobot::dnn / tokenizers::tokenizers, so a consumer needs
# the Find modules that create them (bpurt::bpurt comes from bpurt's own package).
install(FILES
  cmake/FindHobot.cmake
  cmake/FindTokenizers.cmake
  DESTINATION ${BLLM_CMAKE_DIR})

configure_package_config_file(
  cmake/bllmConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/bllmConfig.cmake"
  INSTALL_DESTINATION ${BLLM_CMAKE_DIR})
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/bllmConfigVersion.cmake"
  COMPATIBILITY SameMinorVersion)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/bllmConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/bllmConfigVersion.cmake"
  DESTINATION ${BLLM_CMAKE_DIR})
