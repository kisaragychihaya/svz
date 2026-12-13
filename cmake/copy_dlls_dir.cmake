# copy_dlls_dir.cmake — copy every *.dll from DIR_SRC into DIR_DST.
# Invoked via: cmake -DDIR_SRC=<src> -DDIR_DST=<dst> -P copy_dlls_dir.cmake
file(GLOB _dlls "${DIR_SRC}/*.dll")
foreach(_d ${_dlls})
  execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                  "${_d}" "${DIR_DST}")
endforeach()
