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

# BLLM is the self-built native engine driving `.hbm` graphs straight on hbDNN/hbUCP —
# the same runtime bcdl/vision uses — plus, for string I/O, the C++ tokenizer. The old
# libxlm (OE-LLM SDK) backend was removed after native proved a validated superset (tag
# `v-libxlm-final`, the design notes); nothing here probes for the SDK anymore.
#
# Off-board (a Mac checkout) the runtime isn't found: we still configure, so editors and
# `cmake --build` on the docs/tests keep working.
find_package(Hobot QUIET)       # hbDNN / hbUCP / HBRT4
find_package(Tokenizers QUIET)  # HuggingFace `tokenizers` (Rust) via tokenizers-cpp

# ── native backend ───────────────────────────────────────────────────────────
# The model classes (NativeEngine, VisionTower, BeingHStack, …) are header-only so
# the CLI, the Python module and bllm-serve share one implementation with no ABI to
# keep. Two things underneath them are not: `model.json` parsing, and the hbDNN/hbUCP
# graph layer (`native_graph.h`), which is a thin stable wrapper with nothing worth
# inlining and was being recompiled into every translation unit. Downstream links ONE
# thing and gets the include dirs, the hobot runtime, the tokenizer and the fp16 flag.
set(BLLM_HAVE_NATIVE OFF)
set(BLLM_HAVE_TOKENIZERS OFF)
if(Hobot_FOUND)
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
    target_link_libraries(bllm_native PUBLIC hobot::dnn)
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
    message(STATUS "BLLM: native hbDNN backend enabled (tokenizer: ${BLLM_HAVE_TOKENIZERS})")
  endif()
endif()

# ── CPU kernels (libbllm_cpu_ops.so) ─────────────────────────────────────────
# Loaded by the hobot runtime, never linked: see src/cpu_ops/plugin.cc. Building it takes
# the runtime's kernel headers (ude/, hbtl/), which the board image does not carry — they are
# in the OpenExplorer hbdk4_runtime_aarch64 wheel, under hbdk4/runtime/.../include. Without
# them the rest of BLLM builds the same and the runtime's own kernels are used; the conda
# package ships the library built.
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

# ── bllm::rt — our own BPU graph runtime ────────────────────────────────────
# Parses `.hbm` files and runs their graphs through libbpu, the board's user-space driver
# library, with no libdnn / libhbrt4 underneath (include/bllm/rt.h). Its own target: the
# rest of BLLM does not use it yet. libbpu's header and library ship with the board image.
option(BLLM_BUILD_RT "Build the bllm::rt BPU runtime and its board tests" ON)
if(BLLM_BUILD_RT)
  set(BLLM_BPU_ROOT "/usr/hobot" CACHE PATH "directory holding include/hb_bpu.h and lib/libbpu.so")
  find_path(BLLM_BPU_INCLUDE hb_bpu.h HINTS "${BLLM_BPU_ROOT}/include")
  find_library(BLLM_BPU_LIB NAMES bpu HINTS "${BLLM_BPU_ROOT}/lib")
  if(BLLM_BPU_INCLUDE AND BLLM_BPU_LIB)
    find_package(Threads REQUIRED)
    add_library(bllm_rt src/rt/hbm_file.cc src/rt/descriptor.cc src/rt/bpu.cc src/rt/model.cc
                        src/rt/graph.cc)
    target_include_directories(bllm_rt PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    target_include_directories(bllm_rt PRIVATE src)
    target_include_directories(bllm_rt SYSTEM PRIVATE "${BLLM_BPU_INCLUDE}")
    target_link_libraries(bllm_rt PUBLIC "${BLLM_BPU_LIB}" Threads::Threads)
    # The MatMul kernel is the one libbllm_cpu_ops.so carries; compiled the same way, it
    # gives the same bits, so graphs agree with libdnn + that plugin exactly.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
      target_compile_options(bllm_rt PRIVATE -O3 -march=armv8.2-a)
    endif()
    add_library(bllm::rt ALIAS bllm_rt)

    # the descriptor builder, without a BPU (tests/rt_desc_dump.cc)
    add_executable(rt_desc_dump tests/rt_desc_dump.cc)
    target_include_directories(rt_desc_dump PRIVATE src)
    target_link_libraries(rt_desc_dump PRIVATE bllm_rt)
    # against libdnn on the board: bit-exactness, timing, soak, priority (tests/rt_compare.cc)
    if(Hobot_FOUND)
      add_executable(rt_compare tests/rt_compare.cc)
      target_include_directories(rt_compare PRIVATE src)   # the module's test hooks
      target_include_directories(rt_compare SYSTEM PRIVATE "${BLLM_BPU_INCLUDE}")
      target_link_libraries(rt_compare PRIVATE bllm_rt hobot::dnn)
    endif()
    message(STATUS "BLLM: bllm::rt enabled (libbpu: ${BLLM_BPU_LIB})")
  else()
    message(STATUS "BLLM: bllm::rt skipped — libbpu not found (set -DBLLM_BPU_ROOT)")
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
# the Find modules that create them.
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
