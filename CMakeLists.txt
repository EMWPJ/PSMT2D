cmake_minimum_required(VERSION 3.20)
project(psmt2d_mgopt VERSION 1.0.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(DEFINED ENV{MKLROOT} AND NOT "$ENV{MKLROOT}" STREQUAL "")
  set(_MKL_DEFAULT "$ENV{MKLROOT}")
elseif(DEFINED ENV{CONDA_PREFIX} AND NOT "$ENV{CONDA_PREFIX}" STREQUAL "")
  set(_MKL_DEFAULT "$ENV{CONDA_PREFIX}")
else()
  set(_MKL_DEFAULT "/opt/miniconda3")
endif()
set(MKL_ROOT "${_MKL_DEFAULT}" CACHE PATH "Prefix containing Intel MKL (mkl_rt)")

find_package(Eigen3 3.4 QUIET NO_MODULE)
if(Eigen3_FOUND AND TARGET Eigen3::Eigen)
  get_target_property(_EIGEN3_INC Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  list(GET _EIGEN3_INC 0 _EIGEN3_INC_FIRST)
  set(EIGEN_INCLUDE_DIR "${_EIGEN3_INC_FIRST}" CACHE PATH "Eigen include directory")
  message(STATUS "Found Eigen3 ${Eigen3_VERSION} at ${EIGEN_INCLUDE_DIR}")
else()
  find_path(EIGEN_INCLUDE_DIR Eigen/SparseCholesky
    HINTS /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3
          "${MKL_ROOT}/include/eigen3" "${MKL_ROOT}/Library/include/eigen3"
          "$ENV{CONDA_PREFIX}/include/eigen3" "$ENV{CONDA_PREFIX}/Library/include/eigen3"
    REQUIRED)
  message(STATUS "Found Eigen3 headers at ${EIGEN_INCLUDE_DIR}")
endif()

include(GNUInstallDirs)
add_subdirectory(psmt2d_fwd)
add_subdirectory(inv2d)
add_dependencies(inv2d_cli psmt2d_fwd)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME inv2d_unit_tests
           COMMAND inv2d_unit_tests
                   "${CMAKE_SOURCE_DIR}/examples/m1_commemi2d1/coarse.mesh"
                   "${CMAKE_SOURCE_DIR}/examples/m1_commemi2d1/fine.mesh"
                   "${CMAKE_SOURCE_DIR}/examples/m1_commemi2d1/obs.dat")
  add_test(NAME inv2d_regularization_unit
           COMMAND inv2d_regularization_unit
                   "${CMAKE_SOURCE_DIR}/examples/m1_commemi2d1/coarse.mesh"
                   "${CMAKE_SOURCE_DIR}/examples/m1_commemi2d1/obs.dat")
endif()
