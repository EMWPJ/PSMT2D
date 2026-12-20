cmake_minimum_required(VERSION 3.20)
project(inv2d CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(DEFINED EIGEN_INCLUDE_DIR AND EIGEN_INCLUDE_DIR)
  set(INV2D_EIGEN "${EIGEN_INCLUDE_DIR}")
else()
  find_package(Eigen3 QUIET NO_MODULE)
  if(Eigen3_FOUND AND TARGET Eigen3::Eigen)
    get_target_property(_INV2D_EIGEN_INC Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
    list(GET _INV2D_EIGEN_INC 0 INV2D_EIGEN)
  else()
    find_path(INV2D_EIGEN Eigen/SparseCholesky
      HINTS /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3
            "${MKL_ROOT}/include/eigen3" "${MKL_ROOT}/Library/include/eigen3"
            "$ENV{CONDA_PREFIX}/include/eigen3" "$ENV{CONDA_PREFIX}/Library/include/eigen3"
      REQUIRED)
  endif()
endif()

add_library(inv2d STATIC
  src/constrained.cpp
  src/constrained_model_metric.cpp
  src/constrained_feasible_arc.cpp
  src/constrained_joint.cpp
  src/arc_qcqp.cpp
  src/bounds.cpp
  src/phase.cpp
  src/misfit.cpp
  src/modem.cpp
  src/adaptive.cpp
  src/search_metric.cpp
  src/survey.cpp
  src/control.cpp
  src/load.cpp
  src/coarse_joint_step.cpp
  src/current_coarse_step.cpp
  src/gradient.cpp
  src/field.cpp
  src/ps_control.cpp
  src/ps_control_regularization.cpp
  src/ps_control_consistency.cpp
  src/ps_regularization.cpp
  src/hp3_certificate.cpp
  src/model_term.cpp
  src/hessian.cpp
  src/soft_l1.cpp
  src/forward_packet.cpp
  src/forward.cpp
  src/forward_material.cpp
  src/forward_sigma_deriv.cpp
  src/forward_session.cpp
  src/forward_session_deriv.cpp
  src/forward_gradients.cpp
  src/optimize.cpp
  src/optimize_linesearch.cpp
  src/meshio.cpp
  src/invert_io.cpp
  src/invert_policy.cpp
  src/invert_postfit.cpp
  src/invert_objective.cpp
  src/invert_objective_data.cpp
  src/invert_coarse.cpp
  src/invert_coarse_background.cpp
  src/invert_handoff_io.cpp
  src/invert.cpp
  src/imprint.cpp
  src/curvature.cpp
  src/cutcell.cpp
  src/lattice.cpp
  src/lattice_invert.cpp
  src/rect_cells.cpp
  src/rect_cell_quadrature.cpp
  src/rect_q1.cpp
  src/piecewise.cpp
  src/piecewise_invert.cpp
  src/levelset_invert.cpp
  src/dp1.cpp
  src/dp1_topology.cpp
  src/dp1_invert.cpp
  src/dp1_invert_io.cpp
  src/amr_auto_mesh.cpp
  src/amr_refine.cpp
  src/amr_mgopt_invert.cpp
  src/nested_mgopt_utils.cpp
  src/nested_mgopt_regularization.cpp
  src/nested_mgopt_coarse.cpp
  src/nested_mgopt_fine.cpp
  src/nested_mgopt_vcycle.cpp
  src/nested_mgopt_invert.cpp)

target_include_directories(inv2d PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${INV2D_EIGEN}")

find_package(Threads REQUIRED)

if(MSVC)
  message(FATAL_ERROR "inv2d requires POSIX dlopen (Linux/macOS/WSL2); native MSVC is not supported.")
else()
  target_compile_options(inv2d PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -Wextra)
  target_compile_definitions(inv2d PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG> $<$<NOT:$<CONFIG:Debug>>:EIGEN_NO_DEBUG>)
  target_link_libraries(inv2d PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
endif()

add_executable(inv2d_cli src/main.cpp)
target_link_libraries(inv2d_cli PRIVATE inv2d)
set_target_properties(inv2d_cli PROPERTIES OUTPUT_NAME inv2d)

add_executable(inv2d_synth src/synth.cpp)
target_link_libraries(inv2d_synth PRIVATE inv2d)
set_target_properties(inv2d_synth PROPERTIES OUTPUT_NAME inv2d_synth)

add_executable(inv2d_imprint src/imprint_main.cpp)
target_link_libraries(inv2d_imprint PRIVATE inv2d)

add_executable(inv2d_regularization_unit src/regularization_unit_cli.cpp)
target_link_libraries(inv2d_regularization_unit PRIVATE inv2d)

add_executable(inv2d_unit_tests src/unit_tests.cpp)
target_link_libraries(inv2d_unit_tests PRIVATE inv2d)

include(GNUInstallDirs)
install(TARGETS inv2d_cli inv2d_synth inv2d_imprint inv2d_regularization_unit
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
