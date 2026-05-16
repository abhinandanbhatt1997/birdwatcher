# CMakeLists.txt
# Builds libtcopt.so — the TCOpt native bridge for AvianScope.
#
# Location: app/src/main/cpp/CMakeLists.txt
# Referenced from app/build.gradle via externalNativeBuild.cmake.path

cmake_minimum_required(VERSION 3.22.1)

project(avianscope_tcopt VERSION 1.0.0 LANGUAGES CXX)

# ── C++17 required for structured bindings (auto [i,j]) ──────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Compiler flags ────────────────────────────────────────────────────────────
# -O2:          optimise path-finding loops (the greedy O(n^3) inner loop)
# -ffast-math:  safe here — we only do log/prod, no NaN-sensitivity
# -DNDEBUG:     strip assert() in release
add_compile_options(
    -O2
    -ffast-math
    -DNDEBUG
    -Wall
    -Wno-unused-parameter   # JNI stubs have unused jobject params
)

# ── Source files ──────────────────────────────────────────────────────────────
# tcopt_core.h and tcopt_policy_stub.h are header-only.
# tcopt_bridge.cpp is the only translation unit.
add_library(
    tcopt
    SHARED
    tcopt_bridge.cpp
)

# ── Include paths ─────────────────────────────────────────────────────────────
target_include_directories(tcopt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}          # for tcopt_core.h, tcopt_policy_stub.h
)

# ── Android system libraries ──────────────────────────────────────────────────
find_library(log-lib log)     # __android_log_print
find_library(android-lib android)  # future: AAssetManager if we load policy weights

target_link_libraries(tcopt
    ${log-lib}
    ${android-lib}
)

# ── ABI filter: only build for arm64-v8a (Pixel 7 Pro) ───────────────────────
# armeabi-v7a kept as fallback; x86_64 for emulator testing.
# Set in build.gradle: abiFilters "arm64-v8a", "x86_64"
# CMake itself doesn't set the ABI — Gradle's externalNativeBuild handles that.

# ── Verify headers exist at configure time ────────────────────────────────────
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tcopt_core.h")
    message(FATAL_ERROR "tcopt_core.h not found in ${CMAKE_CURRENT_SOURCE_DIR}")
endif()
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tcopt_policy_stub.h")
    message(FATAL_ERROR "tcopt_policy_stub.h not found in ${CMAKE_CURRENT_SOURCE_DIR}")
endif()
