cmake_minimum_required(VERSION 3.20)
project(psmt2d_fwd CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PSMT2D_ENABLE_MKL "Enable Intel MKL PARDISO backend when available" ON)
option(PSMT2D_ENABLE_UMFPACK "Enable SuiteSparse UMFPACK backend when available" ON)
option(PSMT2D_ENABLE_MUMPS "Enable MUMPS (ZMUMPS) backend when available" ON)
set(PSMT2D_DEFAULT_SOLVER "" CACHE STRING "Optional default sparse solver backend (pardiso|mumps|umfpack|eigen)")

if(NOT DEFINED MKL_ROOT)
  if(DEFINED ENV{MKLROOT} AND NOT "$ENV{MKLROOT}" STREQUAL "")
    set(_MKL_DEFAULT "$ENV{MKLROOT}")
  elseif(DEFINED ENV{CONDA_PREFIX} AND NOT "$ENV{CONDA_PREFIX}" STREQUAL "")
    set(_MKL_DEFAULT "$ENV{CONDA_PREFIX}")
  else()
    set(_MKL_DEFAULT "/opt/miniconda3")
  endif()
  set(MKL_ROOT "${_MKL_DEFAULT}" CACHE PATH "Prefix containing Intel MKL (mkl_rt)")
endif()

set(MUMPS_ROOT "" CACHE PATH "Optional prefix containing MUMPS (zmumps_c.h and libzmumps_seq)")
set(SUITESPARSE_ROOT "" CACHE PATH "Optional prefix containing SuiteSparse (umfpack.h and libumfpack)")

if(NOT EIGEN_INCLUDE_DIR)
  find_package(Eigen3 QUIET NO_MODULE)
  if(Eigen3_FOUND AND TARGET Eigen3::Eigen)
    get_target_property(_EIGEN3_INC Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    list(GET _EIGEN3_INC 0 EIGEN_INCLUDE_DIR)
  else()
    find_path(EIGEN_INCLUDE_DIR Eigen/Sparse
      HINTS /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3
            "${MKL_ROOT}/include/eigen3" "${MKL_ROOT}/Library/include/eigen3"
            "$ENV{CONDA_PREFIX}/include/eigen3" "$ENV{CONDA_PREFIX}/Library/include/eigen3"
      REQUIRED)
  endif()
endif()

set(_PSMT2D_EXTRA_LIBS "")
set(_PSMT2D_EXTRA_INCS "")
set(_PSMT2D_EXTRA_DEFS "")
set(_PSMT2D_RPATHS "")
set(_PSMT2D_ENABLED_BACKENDS "")

# Target architecture normalization (macOS arm64 vs x86_64 validation).
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
  list(GET CMAKE_OSX_ARCHITECTURES 0 _PSMT2D_TARGET_ARCH)
else()
  set(_PSMT2D_TARGET_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(_PSMT2D_TARGET_ARCH STREQUAL "aarch64")
  set(_PSMT2D_TARGET_ARCH "arm64")
endif()

function(_psmt2d_lib_matches_arch lib_path out_var)
  if(NOT APPLE)
    set(${out_var} TRUE PARENT_SCOPE)
    return()
  endif()
  get_filename_component(_real_lib "${lib_path}" REALPATH)
  execute_process(
    COMMAND lipo -archs "${_real_lib}"
    OUTPUT_VARIABLE _lipo_archs
    RESULT_VARIABLE _lipo_rc
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_lipo_rc EQUAL 0 AND _lipo_archs MATCHES "(^|[ \t])${_PSMT2D_TARGET_ARCH}($|[ \t])")
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

# Detect canonical libomp.dylib path pulled in (directly or via 1-hop sibling deps) on macOS.
function(_psmt2d_detect_omp_runtime lib_path out_omp)
  set(_found_omp "")
  if(APPLE)
    get_filename_component(_real_lib "${lib_path}" REALPATH)
    get_filename_component(_lib_dir "${lib_path}" DIRECTORY)
    set(_scan_list "${_real_lib}")
    execute_process(
      COMMAND otool -L "${_real_lib}"
      OUTPUT_VARIABLE _otool_out
      RESULT_VARIABLE _otool_rc
      ERROR_QUIET)
    if(_otool_rc EQUAL 0)
      string(REPLACE "\n" ";" _lines "${_otool_out}")
      foreach(_ln IN LISTS _lines)
        if(_ln MATCHES "^[ \t]+([^ \t]+\\.dylib)")
          set(_dep "${CMAKE_MATCH_1}")
          if(_dep MATCHES "libomp\\.dylib$")
            string(REPLACE "@rpath" "${_lib_dir}" _dep_res "${_dep}")
            string(REPLACE "@loader_path" "${_lib_dir}" _dep_res "${_dep_res}")
            if(EXISTS "${_dep_res}")
              get_filename_component(_found_omp "${_dep_res}" REALPATH)
              break()
            endif()
          elseif(_dep MATCHES "^@rpath/(.+\\.dylib)$")
            set(_sib "${_lib_dir}/${CMAKE_MATCH_1}")
            if(EXISTS "${_sib}")
              list(APPEND _scan_list "${_sib}")
            endif()
          endif()
        endif()
      endforeach()
      if(NOT _found_omp)
        list(REMOVE_DUPLICATES _scan_list)
        foreach(_sib IN LISTS _scan_list)
          if(_sib STREQUAL _real_lib)
            continue()
          endif()
          execute_process(
            COMMAND otool -L "${_sib}"
            OUTPUT_VARIABLE _sib_out
            RESULT_VARIABLE _sib_rc
            ERROR_QUIET)
          if(_sib_rc EQUAL 0)
            string(REPLACE "\n" ";" _sib_lines "${_sib_out}")
            foreach(_sln IN LISTS _sib_lines)
              if(_sln MATCHES "^[ \t]+([^ \t]*libomp\\.dylib)")
                set(_sdep "${CMAKE_MATCH_1}")
                string(REPLACE "@rpath" "${_lib_dir}" _sdep "${_sdep}")
                string(REPLACE "@loader_path" "${_lib_dir}" _sdep "${_sdep}")
                if(EXISTS "${_sdep}")
                  get_filename_component(_found_omp "${_sdep}" REALPATH)
                  break()
                endif()
              endif()
            endforeach()
          endif()
          if(_found_omp)
            break()
          endif()
        endforeach()
      endif()
    endif()
  endif()
  set(${out_omp} "${_found_omp}" PARENT_SCOPE)
endfunction()

set(_PSMT2D_HAS_MKL_CAND FALSE)
set(_PSMT2D_HAS_UMF_CAND FALSE)
set(_PSMT2D_HAS_MUMPS_CAND FALSE)
set(_PSMT2D_OMP_MKL "")
set(_PSMT2D_OMP_UMF "")
set(_PSMT2D_OMP_MUMPS "")

# 1. Optional Intel MKL PARDISO backend
if(PSMT2D_ENABLE_MKL)
  find_library(MKL_RT_LIB NAMES mkl_rt mkl_rt.2
    HINTS "${MKL_ROOT}/lib" "${MKL_ROOT}/lib/intel64" "${MKL_ROOT}/Library/lib"
          /opt/intel/oneapi/mkl/latest/lib/intel64 /opt/intel/oneapi/mkl/latest/lib
          /usr/lib/x86_64-linux-gnu /opt/miniconda3/lib /usr/local/lib)
  if(MKL_RT_LIB)
    _psmt2d_lib_matches_arch("${MKL_RT_LIB}" _MKL_ARCH_OK)
    if(_MKL_ARCH_OK)
      set(_PSMT2D_HAS_MKL_CAND TRUE)
      _psmt2d_detect_omp_runtime("${MKL_RT_LIB}" _PSMT2D_OMP_MKL)
    else()
      message(STATUS "psmt2d_fwd: skipping MKL (${MKL_RT_LIB}) — incompatible with target arch ${_PSMT2D_TARGET_ARCH}")
    endif()
  else()
    message(STATUS "psmt2d_fwd: Intel MKL not found; building without PARDISO backend")
  endif()
endif()

# 2. Optional SuiteSparse UMFPACK backend
if(PSMT2D_ENABLE_UMFPACK)
  find_path(UMFPACK_INCLUDE_DIR umfpack.h
    HINTS "${SUITESPARSE_ROOT}/include/suitesparse" "${SUITESPARSE_ROOT}/include"
          /opt/homebrew/opt/suite-sparse/include/suitesparse
          /opt/homebrew/include/suitesparse /usr/local/include/suitesparse
          /usr/include/suitesparse /opt/miniconda3/include/suitesparse)
  find_library(UMFPACK_LIB NAMES umfpack
    HINTS "${SUITESPARSE_ROOT}/lib"
          /opt/homebrew/opt/suite-sparse/lib /opt/homebrew/lib
          /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
  if(UMFPACK_INCLUDE_DIR AND UMFPACK_LIB)
    _psmt2d_lib_matches_arch("${UMFPACK_LIB}" _UMF_ARCH_OK)
    if(_UMF_ARCH_OK)
      set(_PSMT2D_HAS_UMF_CAND TRUE)
      _psmt2d_detect_omp_runtime("${UMFPACK_LIB}" _PSMT2D_OMP_UMF)
    else()
      message(STATUS "psmt2d_fwd: skipping UMFPACK (${UMFPACK_LIB}) — incompatible with target arch ${_PSMT2D_TARGET_ARCH}")
    endif()
  endif()
endif()

# 3. Optional MUMPS (ZMUMPS) backend
if(PSMT2D_ENABLE_MUMPS)
  find_path(MUMPS_INCLUDE_DIR zmumps_c.h
    HINTS "${MUMPS_ROOT}/include"
          /opt/homebrew/include /usr/local/include /usr/include)
  find_library(ZMUMPS_LIB NAMES zmumps_seq zmumps
    HINTS "${MUMPS_ROOT}/lib"
          /opt/homebrew/lib /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
  if(MUMPS_INCLUDE_DIR AND ZMUMPS_LIB)
    _psmt2d_lib_matches_arch("${ZMUMPS_LIB}" _MUMPS_ARCH_OK)
    if(_MUMPS_ARCH_OK)
      set(_PSMT2D_HAS_MUMPS_CAND TRUE)
      _psmt2d_detect_omp_runtime("${ZMUMPS_LIB}" _PSMT2D_OMP_MUMPS)
    else()
      message(STATUS "psmt2d_fwd: skipping MUMPS (${ZMUMPS_LIB}) — incompatible with target arch ${_PSMT2D_TARGET_ARCH}")
    endif()
  endif()
endif()

# Guard against linking two distinct libomp.dylib runtimes into libpsmt2d_fwd.dylib on macOS
# (which aborts at runtime with OMP: Error #15). Respect PSMT2D_DEFAULT_SOLVER if requested.
if(APPLE AND _PSMT2D_HAS_UMF_CAND AND _PSMT2D_HAS_MUMPS_CAND)
  if(_PSMT2D_OMP_UMF AND _PSMT2D_OMP_MUMPS AND NOT (_PSMT2D_OMP_UMF STREQUAL _PSMT2D_OMP_MUMPS))
    if(PSMT2D_DEFAULT_SOLVER STREQUAL "mumps")
      message(STATUS "psmt2d_fwd: disabling UMFPACK to avoid dual libomp.dylib conflict with requested MUMPS "
                     "(${_PSMT2D_OMP_UMF} vs ${_PSMT2D_OMP_MUMPS})")
      set(_PSMT2D_HAS_UMF_CAND FALSE)
    else()
      message(STATUS "psmt2d_fwd: disabling MUMPS to avoid dual libomp.dylib conflict with UMFPACK "
                     "(${_PSMT2D_OMP_MUMPS} vs ${_PSMT2D_OMP_UMF}); pass -DPSMT2D_DEFAULT_SOLVER=mumps to prefer MUMPS")
      set(_PSMT2D_HAS_MUMPS_CAND FALSE)
    endif()
  endif()
endif()

if(_PSMT2D_HAS_MKL_CAND)
  get_filename_component(_MKL_LIB_DIR "${MKL_RT_LIB}" DIRECTORY)
  list(APPEND _PSMT2D_EXTRA_LIBS "${MKL_RT_LIB}")
  list(APPEND _PSMT2D_EXTRA_DEFS PSMT2D_HAS_PARDISO)
  list(APPEND _PSMT2D_RPATHS "${_MKL_LIB_DIR}")
  list(APPEND _PSMT2D_ENABLED_BACKENDS "pardiso")
  message(STATUS "psmt2d_fwd: enabled PARDISO backend (${MKL_RT_LIB})")
endif()

if(_PSMT2D_HAS_UMF_CAND)
  get_filename_component(_UMF_LIB_DIR "${UMFPACK_LIB}" DIRECTORY)
  list(APPEND _PSMT2D_EXTRA_INCS "${UMFPACK_INCLUDE_DIR}")
  list(APPEND _PSMT2D_EXTRA_LIBS "${UMFPACK_LIB}")
  list(APPEND _PSMT2D_EXTRA_DEFS PSMT2D_HAS_UMFPACK)
  list(APPEND _PSMT2D_RPATHS "${_UMF_LIB_DIR}")
  list(APPEND _PSMT2D_ENABLED_BACKENDS "umfpack")
  message(STATUS "psmt2d_fwd: enabled UMFPACK backend (${UMFPACK_LIB})")
endif()

if(_PSMT2D_HAS_MUMPS_CAND)
  get_filename_component(_MUMPS_LIB_DIR "${ZMUMPS_LIB}" DIRECTORY)
  list(APPEND _PSMT2D_EXTRA_INCS "${MUMPS_INCLUDE_DIR}")
  list(APPEND _PSMT2D_EXTRA_LIBS "${ZMUMPS_LIB}")
  list(APPEND _PSMT2D_EXTRA_DEFS PSMT2D_HAS_MUMPS)
  list(APPEND _PSMT2D_RPATHS "${_MUMPS_LIB_DIR}")
  list(APPEND _PSMT2D_ENABLED_BACKENDS "mumps")
  message(STATUS "psmt2d_fwd: enabled MUMPS backend (${ZMUMPS_LIB})")
endif()

list(APPEND _PSMT2D_ENABLED_BACKENDS "eigen")
message(STATUS "psmt2d_fwd: target arch = ${_PSMT2D_TARGET_ARCH}, active solver backends = ${_PSMT2D_ENABLED_BACKENDS}")

if(PSMT2D_DEFAULT_SOLVER)
  list(APPEND _PSMT2D_EXTRA_DEFS "PSMT2D_DEFAULT_SOLVER_NAME=\"${PSMT2D_DEFAULT_SOLVER}\"")
endif()

find_package(Threads REQUIRED)

add_library(psmt2d_fwd SHARED
  src/mesh_and_material.cpp
  src/mesh_geometry.cpp
  src/forward_solve.cpp
  src/adjoint_tangent.cpp
  src/tangent_jvp.cpp
  src/sparse_solver_backends.cpp
  src/c_api.cpp)

target_include_directories(psmt2d_fwd
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${EIGEN_INCLUDE_DIR}" ${_PSMT2D_EXTRA_INCS})

target_compile_definitions(psmt2d_fwd PRIVATE ${_PSMT2D_EXTRA_DEFS})
target_link_libraries(psmt2d_fwd PRIVATE ${_PSMT2D_EXTRA_LIBS} Threads::Threads)

if(MSVC)
  message(FATAL_ERROR "psmt2d_fwd requires a POSIX environment (Linux, macOS, or WSL2); native Windows MSVC is not supported.")
else()
  target_compile_options(psmt2d_fwd PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -Wextra)
  target_compile_definitions(psmt2d_fwd PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG> $<$<NOT:$<CONFIG:Debug>>:EIGEN_NO_DEBUG>)
  list(REMOVE_DUPLICATES _PSMT2D_RPATHS)
  if(_PSMT2D_RPATHS)
    set_target_properties(psmt2d_fwd PROPERTIES
      BUILD_RPATH "${_PSMT2D_RPATHS}"
      INSTALL_RPATH "${_PSMT2D_RPATHS}")
  endif()
endif()

include(GNUInstallDirs)
install(TARGETS psmt2d_fwd LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES include/psmt2d/psmt2d_c_api.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/psmt2d")
