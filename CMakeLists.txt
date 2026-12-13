cmake_minimum_required(VERSION 3.24)
project(svz VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 99)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/utf-8)
endif()

# ---------------------------------------------------------------------------
# Third-party: libsoxr (resampling)
# ---------------------------------------------------------------------------
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WITH_OPENMP OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/soxr EXCLUDE_FROM_ALL)
set_target_properties(soxr PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# svz_core: the deliverable DLL (pure C ABI surface)
# ---------------------------------------------------------------------------
file(GLOB_RECURSE SVZ_CORE_SOURCES CONFIGURE_DEPENDS core/*.cpp core/*.hpp)

add_library(svz_core SHARED ${SVZ_CORE_SOURCES})
target_compile_definitions(svz_core PRIVATE SVZ_EXPORTS)
target_include_directories(svz_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/core
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/json/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/dr_libs
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/soxr/src
)
target_link_libraries(svz_core PRIVATE soxr)
if(WIN32)
  target_link_directories(svz_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib)
  target_link_libraries(svz_core PRIVATE onnxruntime dxgi)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(svz_core PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(svz_core PRIVATE atomic)
  endif()
endif()

# ---------------------------------------------------------------------------
# ONNX Runtime runtime-distribution selection.
#
# Link time always uses the CPU import library in third_party/onnxruntime (or
# the resolved libonnxruntime.so* on Linux).
# The EP-enabled onnxruntime shared library is a runtime swap: SVZ_ORT_RUNTIME
# picks which distribution's runtime libraries get copied next to the outputs,
# and the code resolves EP entry points at runtime (GetProcAddress on Windows,
# dlopen/dlsym on Linux) in core/backend/ort_session_host.cpp, so a single
# binary serves CPU / DirectML (Windows) / CUDA / OpenVINO.
#
#   AUTO     - DirectML on Windows (.venv/onnxruntime-directml) or CUDA on Linux
#   DML      - Windows only: DirectML hard requirement
#   CUDA     - onnxruntime-{win,linux}-x64-gpu extracted under third_party/ort_runtimes/gpu
#   OPENVINO - onnxruntime-openvino EP wheel (third_party/ort_runtimes/openvino_ep)
#              + OpenVINO runtime wheel   (third_party/ort_runtimes/openvino_rt)
#   NONE     - copy nothing; the process must find onnxruntime on its own
# ---------------------------------------------------------------------------
set(SVZ_ORT_RUNTIME "AUTO" CACHE STRING
    "Runtime ORT distribution copied next to outputs: AUTO|DML|CUDA|OPENVINO|NONE")
set_property(CACHE SVZ_ORT_RUNTIME PROPERTY STRINGS AUTO DML CUDA OPENVINO NONE)
set(SVZ_ORT_RUNTIME_DIR "" CACHE PATH
    "Directory containing the chosen runtime's onnxruntime shared library (overrides search)")
if(NOT SVZ_ORT_RUNTIME_DIR AND SVZ_ORT_CAPI_DLL)
  get_filename_component(SVZ_ORT_RUNTIME_DIR "${SVZ_ORT_CAPI_DLL}" DIRECTORY)
endif()

set(_ort_root "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ort_runtimes")
set(_ort_runtime_dir "")
if(WIN32)
  if(SVZ_ORT_RUNTIME STREQUAL "NONE")
  elseif(SVZ_ORT_RUNTIME_DIR)
    set(_ort_runtime_dir "${SVZ_ORT_RUNTIME_DIR}")
  else()
    if(SVZ_ORT_RUNTIME STREQUAL "CUDA")
      # GitHub zip extracts to <toolkit>/lib; the self-contained pip wheel
      # (bundles cublas/cudnn) extracts to onnxruntime/capi.
      foreach(_d "${_ort_root}/gpu/lib"
                 "${_ort_root}/gpu/onnxruntime/capi"
                 "${_ort_root}/onnxruntime-win-x64-gpu-1.24.4/lib")
        if(EXISTS "${_d}/onnxruntime.dll")
          set(_ort_runtime_dir "${_d}")
          break()
        endif()
      endforeach()
      if(NOT _ort_runtime_dir)
        message(FATAL_ERROR
          "SVZ_ORT_RUNTIME=CUDA but no CUDA onnxruntime.dll found. Extract "
          "onnxruntime-win-x64-gpu-*.zip into ${_ort_root}/gpu/ or set SVZ_ORT_RUNTIME_DIR.")
      endif()
    elseif(SVZ_ORT_RUNTIME STREQUAL "OPENVINO")
      file(GLOB_RECURSE _ov_ort LIST_DIRECTORIES false
           "${_ort_root}/openvino_ep/onnxruntime/capi/onnxruntime.dll")
      if(NOT _ov_ort)
        message(FATAL_ERROR
          "SVZ_ORT_RUNTIME=OPENVINO but the EP wheel is not extracted to "
          "${_ort_root}/openvino_ep/ (expected onnxruntime/capi/onnxruntime.dll).")
      endif()
      set(_ort_runtime_dir "${_ort_root}/openvino_ep")
    else()  # AUTO / DML
      set(_d "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Lib/site-packages/onnxruntime/capi")
      if(EXISTS "${_d}/onnxruntime.dll")
        set(_ort_runtime_dir "${_d}")
      elseif(SVZ_ORT_RUNTIME STREQUAL "DML")
        message(FATAL_ERROR "SVZ_ORT_RUNTIME=DML but ${_d}/onnxruntime.dll was not found.")
      endif()
    endif()
  endif()

  set(SVZ_ORT_RUNTIME_DLLS "")
  if(_ort_runtime_dir AND NOT SVZ_ORT_RUNTIME STREQUAL "NONE")
    if(SVZ_ORT_RUNTIME STREQUAL "OPENVINO")
      # EP wheel (onnxruntime.dll + providers) plus the separately distributed
      # OpenVINO runtime (openvino.dll, plugins, tbb) from the second wheel.
      file(GLOB_RECURSE SVZ_ORT_RUNTIME_DLLS LIST_DIRECTORIES false
           "${_ort_runtime_dir}/*.dll" "${_ort_root}/openvino_rt/*.dll")
      file(GLOB_RECURSE _ov_plugins LIST_DIRECTORIES false
           "${_ort_runtime_dir}/plugins.xml" "${_ort_root}/openvino_rt/plugins.xml")
      list(APPEND SVZ_ORT_RUNTIME_DLLS ${_ov_plugins})
    else()
      # CUDA zip keeps onnxruntime.dll + providers + cublas/cudnn side by side.
      file(GLOB SVZ_ORT_RUNTIME_DLLS LIST_DIRECTORIES false "${_ort_runtime_dir}/*.dll")
    endif()
    list(LENGTH SVZ_ORT_RUNTIME_DLLS _n_dlls)
    message(STATUS "SVZ_ORT_RUNTIME=${SVZ_ORT_RUNTIME} -> ${_ort_runtime_dir} (${_n_dlls} dlls)")
  endif()

  if(SVZ_ORT_RUNTIME_DLLS)
    add_custom_command(TARGET svz_core POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              ${SVZ_ORT_RUNTIME_DLLS} $<TARGET_FILE_DIR:svz_core>)
  endif()
else()
  # POSIX / Linux runtime selection
  if(SVZ_ORT_RUNTIME STREQUAL "DML")
    message(FATAL_ERROR "SVZ_ORT_RUNTIME=DML is Windows-only.")
  elseif(SVZ_ORT_RUNTIME STREQUAL "NONE")
  elseif(SVZ_ORT_RUNTIME_DIR)
    set(_ort_runtime_dir "${SVZ_ORT_RUNTIME_DIR}")
  else()
    if(SVZ_ORT_RUNTIME STREQUAL "OPENVINO")
      file(GLOB_RECURSE _ov_ort LIST_DIRECTORIES false
           "${_ort_root}/openvino_ep/onnxruntime/capi/libonnxruntime.so*")
      if(NOT _ov_ort)
        message(FATAL_ERROR
          "SVZ_ORT_RUNTIME=OPENVINO but the EP wheel is not extracted to "
          "${_ort_root}/openvino_ep/ (expected onnxruntime/capi/libonnxruntime.so*).")
      endif()
      set(_ort_runtime_dir "${_ort_root}/openvino_ep/onnxruntime/capi")
    else()  # AUTO / CUDA
      file(GLOB _venv_capi "${CMAKE_CURRENT_SOURCE_DIR}/.venv/lib/python*/site-packages/onnxruntime/capi")
      set(_search_dirs
        "${_ort_root}/gpu/lib"
        "${_ort_root}/gpu/onnxruntime/capi"
        "${_ort_root}/onnxruntime-linux-x64-gpu-1.24.4/lib"
        ${_venv_capi}
      )
      if(SVZ_ORT_RUNTIME STREQUAL "AUTO")
        list(APPEND _search_dirs
          "${_ort_root}/cpu/lib"
          "${_ort_root}/onnxruntime-linux-x64-1.24.4/lib"
        )
      endif()
      foreach(_d ${_search_dirs})
        file(GLOB _ort_so "${_d}/libonnxruntime.so" "${_d}/libonnxruntime.so.*")
        if(_ort_so)
          set(_ort_runtime_dir "${_d}")
          break()
        endif()
      endforeach()
      if(SVZ_ORT_RUNTIME STREQUAL "CUDA" AND NOT _ort_runtime_dir)
        message(FATAL_ERROR
          "SVZ_ORT_RUNTIME=CUDA but no CUDA libonnxruntime.so* found. Extract "
          "onnxruntime-linux-x64-gpu-*.tgz or onnxruntime-gpu wheel into ${_ort_root}/gpu/ "
          "or set SVZ_ORT_RUNTIME_DIR.")
      endif()
    endif()
  endif()

  # Resolve link-time libonnxruntime.so*
  set(_ort_link_lib "")
  foreach(_ld "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib" "${_ort_runtime_dir}")
    if(_ld AND EXISTS "${_ld}")
      if(EXISTS "${_ld}/libonnxruntime.so")
        set(_ort_link_lib "${_ld}/libonnxruntime.so")
        break()
      endif()
      file(GLOB _ort_vers "${_ld}/libonnxruntime.so.*")
      if(_ort_vers)
        list(SORT _ort_vers)
        list(GET _ort_vers 0 _ort_link_lib)
        break()
      endif()
    endif()
  endforeach()
  if(NOT _ort_link_lib)
    find_library(SVZ_ORT_LINK_LIB NAMES onnxruntime)
    if(SVZ_ORT_LINK_LIB)
      set(_ort_link_lib "${SVZ_ORT_LINK_LIB}")
    endif()
  endif()
  if(NOT _ort_link_lib)
    message(FATAL_ERROR
      "Could not find libonnxruntime.so* to link svz_core. Populate "
      "third_party/onnxruntime/lib or third_party/ort_runtimes/gpu or set SVZ_ORT_RUNTIME_DIR.")
  endif()
  message(STATUS "SVZ_ORT_LINK_LIB -> ${_ort_link_lib}")
  target_link_libraries(svz_core PRIVATE "${_ort_link_lib}")

  if(_ort_runtime_dir AND NOT SVZ_ORT_RUNTIME STREQUAL "NONE")
    message(STATUS "SVZ_ORT_RUNTIME=${SVZ_ORT_RUNTIME} -> ${_ort_runtime_dir}")
    add_custom_command(TARGET svz_core POST_BUILD
      COMMAND ${CMAKE_COMMAND}
              -DDIR_SRC=${_ort_runtime_dir}
              -DDIR_DST=$<TARGET_FILE_DIR:svz_core>
              -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_so_dir.cmake)
    if(SVZ_ORT_RUNTIME STREQUAL "OPENVINO" AND EXISTS "${_ort_root}/openvino_rt")
      add_custom_command(TARGET svz_core POST_BUILD
        COMMAND ${CMAKE_COMMAND}
                -DDIR_SRC=${_ort_root}/openvino_rt
                -DDIR_DST=$<TARGET_FILE_DIR:svz_core>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_so_dir.cmake)
    endif()
  endif()

  if(NOT APPLE)
    set_target_properties(svz_core PROPERTIES
      BUILD_RPATH "$ORIGIN"
      INSTALL_RPATH "$ORIGIN"
    )
  endif()
endif()

# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------
if(WIN32)
  set(_svz_copy_runtime_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_dlls_dir.cmake")
else()
  set(_svz_copy_runtime_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_so_dir.cmake")
endif()

add_executable(cli_offline_demo examples/cli_offline_demo.c)
target_link_libraries(cli_offline_demo PRIVATE svz_core)
target_include_directories(cli_offline_demo PRIVATE include)
set_target_properties(cli_offline_demo PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples)
# keep the demo self-contained: all runtime libs next to the exe
add_custom_command(TARGET cli_offline_demo POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:svz_core> $<TARGET_FILE_DIR:cli_offline_demo>
  COMMAND ${CMAKE_COMMAND} -DDIR_SRC=$<TARGET_FILE_DIR:svz_core>
          -DDIR_DST=$<TARGET_FILE_DIR:cli_offline_demo>
          -P ${_svz_copy_runtime_script})

# M3 realtime streaming simulation (GUI audio-callback analogue).
add_executable(gui_realtime_sim examples/gui_realtime_sim.c)
target_link_libraries(gui_realtime_sim PRIVATE svz_core)
if(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(gui_realtime_sim PRIVATE Threads::Threads m)
endif()
target_include_directories(gui_realtime_sim PRIVATE include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/dr_libs)
set_target_properties(gui_realtime_sim PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples)
add_custom_command(TARGET gui_realtime_sim POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:svz_core> $<TARGET_FILE_DIR:gui_realtime_sim>
  COMMAND ${CMAKE_COMMAND} -DDIR_SRC=$<TARGET_FILE_DIR:svz_core>
          -DDIR_DST=$<TARGET_FILE_DIR:gui_realtime_sim>
          -P ${_svz_copy_runtime_script})

# ---------------------------------------------------------------------------
# Tests (DSP golden alignment + C ABI lifecycle)
# ---------------------------------------------------------------------------
enable_testing()
add_executable(test_dsp_alignment tests/test_dsp_alignment.cpp)
target_link_libraries(test_dsp_alignment PRIVATE svz_core soxr)
target_sources(test_dsp_alignment PRIVATE
  core/dsp/resampler.cpp core/dsp/stft.cpp core/dsp/mel_fbank.cpp)
target_include_directories(test_dsp_alignment PRIVATE
  core third_party/dr_libs third_party/json/include
  third_party/soxr/src)
add_test(NAME dsp_alignment COMMAND test_dsp_alignment
  ${CMAKE_CURRENT_SOURCE_DIR}/verify_dml/golden)

add_executable(test_c_abi_lifecycle tests/test_c_abi_lifecycle.c)
target_link_libraries(test_c_abi_lifecycle PRIVATE svz_core)
target_include_directories(test_c_abi_lifecycle PRIVATE include)
add_test(NAME c_abi_lifecycle COMMAND test_c_abi_lifecycle)

if(UNIX AND NOT APPLE)
  foreach(_t cli_offline_demo gui_realtime_sim test_dsp_alignment test_c_abi_lifecycle)
    set_target_properties(${_t} PROPERTIES
      BUILD_RPATH "$ORIGIN;$ORIGIN/.."
      INSTALL_RPATH "$ORIGIN;$ORIGIN/.."
    )
  endforeach()
endif()
