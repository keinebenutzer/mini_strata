# cmake/gemma4_fwd_target.cmake - the Phase-2 Gemma 4 CPU bridge target (strata-gemma4fwd).
#
# engine/CMakeLists.txt is NOT modified by the phase-2 work: the engine target `strata` (and strata-gemma4)
# only exist in a GPU build (strata_gpu_engine() is gated on STRATA_ENABLE_CUDA / STRATA_ENABLE_HIP), so a
# CPU-only build gets its gemma4 forward target through this file, pulled in at the end of project() via
#
#   cmake -S engine -B build-gemma-cpu2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF \
#        -DCMAKE_PROJECT_INCLUDE=$PWD/engine/cmake/gemma4_fwd_target.cmake
#
# CMAKE_PROJECT_INCLUDE runs at the end of EVERY project() call (the vendored ggml subproject has its own),
# hence the guard below; the target is added exactly once, in the top-level project only.
if(NOT DEFINED STRATA_GEMMA4_FWD_TARGET_ADDED AND CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(STRATA_GEMMA4_FWD_TARGET_ADDED 1)
  if(NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
    # the same entry point strata switches to for a gemma4 model, built without a GPU backend: gemma4_main.cpp
    # (load + placement + the fwd bridge) with the thin strata-gemma4 wrapper main().  strata_artifact is the
    # header-only GGUF reader, strata_quant the scalar dequantizer the reference forward runs on.
    add_executable(strata-gemma4fwd src/gemma4/gemma4_main.cpp src/gemma4/gemma4_cli.cpp)
    target_include_directories(strata-gemma4fwd PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(strata-gemma4fwd PRIVATE strata_artifact strata_quant)
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(strata-gemma4fwd PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endif()
endif()
