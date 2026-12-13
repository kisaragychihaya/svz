# copy_so_dir.cmake — copy runtime *.so* from DIR_SRC into DIR_DST (skipping
# Python pybind modules) and ensure libonnxruntime.so.1 symlink exists.
# Invoked via: cmake -DDIR_SRC=<src> -DDIR_DST=<dst> -P copy_so_dir.cmake
file(GLOB _sos "${DIR_SRC}/*.so" "${DIR_SRC}/*.so.*")
foreach(_s ${_sos})
  get_filename_component(_name "${_s}" NAME)
  if(_name MATCHES "^onnxruntime_pybind11_state")
    continue()
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                  "${_s}" "${DIR_DST}/${_name}")
endforeach()

if(NOT EXISTS "${DIR_DST}/libonnxruntime.so.1")
  file(GLOB _ort_ver "${DIR_DST}/libonnxruntime.so.1.*")
  if(_ort_ver)
    list(SORT _ort_ver)
    list(GET _ort_ver 0 _ort_first)
    get_filename_component(_ort_name "${_ort_first}" NAME)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E create_symlink
                    "${_ort_name}" "${DIR_DST}/libonnxruntime.so.1")
  endif()
endif()
