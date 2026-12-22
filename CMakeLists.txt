# The Windows DLLs, which are still in C. The layer is built with cargo.
cmake_minimum_required(VERSION 3.20)
project(neuralscale-bridges NONE)

include(GNUInstallDirs)
set(NEURALSCALE_MINGW_CC "x86_64-w64-mingw32-gcc" CACHE STRING "MinGW C compiler")
set(NEURALSCALE_DATADIR "${CMAKE_INSTALL_FULL_DATADIR}/neuralscale" CACHE PATH "Where the DLLs go")

set(_bdir "${CMAKE_CURRENT_SOURCE_DIR}/bridges")
set(_bout "${CMAKE_CURRENT_BINARY_DIR}/dll")
set(_bflags -O2 -shared -Wall -Wno-unused-function -Wno-unused-parameter -static-libgcc
            -I${_bdir})
# name : source : .def. The aliases below are copies of the same DLL under the other names
# games look for.
set(_bridges
  "amd_fidelityfx_vk:wl_ffx_bridge.c:wl_ffx_bridge.def:-lm"
  "libxess:wl_xess_bridge.c:libxess.def:-lm"
  "ffx_fsr3upscaler_x64:wl_fsr23_bridge.c:ffx_fsr3upscaler_x64.def:-lm"
  "ffx_fsr2_api_x64:wl_fsr23_bridge.c:ffx_fsr2_api_x64.def:-lm"
  "nvngx:wl_ngx_bridge.c:nvngx.def:-lm"
  "nvapi64:wl_nvapi_shim.c:nvapi64.def:")
set(_bridge_outputs)
foreach(_b IN LISTS _bridges)
  string(REPLACE ":" ";" _parts "${_b}")
  list(GET _parts 0 _name)
  list(GET _parts 1 _src)
  list(GET _parts 2 _def)
  list(GET _parts 3 _libs)
  add_custom_command(OUTPUT "${_bout}/${_name}.dll"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_bout}"
    COMMAND ${NEURALSCALE_MINGW_CC} ${_bflags} "${_bdir}/${_src}" "${_bdir}/${_def}" ${_libs}
            -o "${_bout}/${_name}.dll"
    DEPENDS "${_bdir}/${_src}" "${_bdir}/${_def}"
    VERBATIM)
  list(APPEND _bridge_outputs "${_bout}/${_name}.dll")
endforeach()
add_custom_target(neuralscale_bridges ALL DEPENDS ${_bridge_outputs})

install(DIRECTORY "${_bout}/" DESTINATION "${NEURALSCALE_DATADIR}/dll")
foreach(_alias IN ITEMS amd_fidelityfx_dx12 amd_fidelityfx_upscaler_vk amd_fidelityfx_upscaler_dx12
                        amd_fidelityfx_loader_dx12)
  install(FILES "${_bout}/amd_fidelityfx_vk.dll" DESTINATION "${NEURALSCALE_DATADIR}/dll"
          RENAME "${_alias}.dll")
endforeach()
foreach(_alias IN ITEMS _nvngx nvngx_dlss)
  install(FILES "${_bout}/nvngx.dll" DESTINATION "${NEURALSCALE_DATADIR}/dll" RENAME "${_alias}.dll")
endforeach()
