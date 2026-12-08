cmake_minimum_required(VERSION 3.20)
project(neuralscale C)

include(GNUInstallDirs)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_ns_npu_default ON)
else()
  set(_ns_npu_default OFF)
endif()

option(NEURALSCALE_QNN "Build the Hexagon NPU code (aarch64 only)" ${_ns_npu_default})
option(NEURALSCALE_BRIDGES "Build the Windows bridge DLLs with a MinGW compiler" OFF)
set(NEURALSCALE_MINGW_CC "x86_64-w64-mingw32-gcc" CACHE STRING "MinGW C compiler for the bridge DLLs")
set(NEURALSCALE_LIBNAME "VkLayer_steamling_neuralscale" CACHE STRING "Layer library name, without lib and .so")
set(NEURALSCALE_DATADIR "${CMAKE_INSTALL_FULL_DATADIR}/neuralscale" CACHE PATH "Where the shaders, weights and DLLs go")

if(NEURALSCALE_QNN AND NOT _ns_npu_default)
  message(FATAL_ERROR "NEURALSCALE_QNN needs an aarch64 build: an x86 process can't reach the DSP")
endif()

find_package(Threads REQUIRED)

add_library(neuralscale_layer SHARED
  layer/fsr4_layer.c
  layer/fsr4_pipeline.c
  layer/fsr412_lite.c
  layer/fsr411_full_gpu.c
  layer/fsr3_gpu.c
  layer/sgsr2_gpu.c
  layer/fsr4_qnn.c
)
set_target_properties(neuralscale_layer PROPERTIES OUTPUT_NAME "${NEURALSCALE_LIBNAME}")

# compat/ stands in for the few Android headers the layer includes. The Android Vulkan
# structs stay compiled in; the layer only uses them when the driver offers
# VK_ANDROID_external_memory_android_hardware_buffer, which no Linux driver does.
target_include_directories(neuralscale_layer PRIVATE layer layer/compat)
target_compile_definitions(neuralscale_layer PRIVATE
  VK_USE_PLATFORM_ANDROID_KHR=1
  NEURALSCALE_DATADIR="${NEURALSCALE_DATADIR}"
  $<$<NOT:$<BOOL:${NEURALSCALE_QNN}>>:NEURALSCALE_NO_NPU>
)
target_compile_options(neuralscale_layer PRIVATE
  -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-missing-field-initializers
  -fvisibility=hidden
)
target_link_options(neuralscale_layer PRIVATE -Wl,--no-undefined -Wl,-z,defs)
target_link_libraries(neuralscale_layer PRIVATE Threads::Threads ${CMAKE_DL_LIBS} m)

install(TARGETS neuralscale_layer LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

# Explicit layer: it only loads when VK_INSTANCE_LAYERS names it, which the launcher does for
# the games you turn it on for.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(NEURALSCALE_JSON_SUFFIX "aarch64")
else()
  set(NEURALSCALE_JSON_SUFFIX "${CMAKE_SYSTEM_PROCESSOR}")
endif()
set(NEURALSCALE_LIBRARY_PATH "${CMAKE_INSTALL_FULL_LIBDIR}/lib${NEURALSCALE_LIBNAME}.so")
configure_file(layer/neuralscale_layer.json.in
  "${CMAKE_CURRENT_BINARY_DIR}/VkLayer_steamling_neuralscale.${NEURALSCALE_JSON_SUFFIX}.json" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/VkLayer_steamling_neuralscale.${NEURALSCALE_JSON_SUFFIX}.json"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/vulkan/explicit_layer.d)

install(DIRECTORY assets/ DESTINATION "${NEURALSCALE_DATADIR}")

if(NEURALSCALE_BRIDGES)
  set(_bdir "${CMAKE_CURRENT_SOURCE_DIR}/bridges")
  set(_bout "${CMAKE_CURRENT_BINARY_DIR}/dll")
  # The bridges include "../fsr4npu/fsr4_seam_proto.h", upstream's folder name for layer/.
  # Rather than edit that line, give the compiler a fsr4npu folder one level up from an
  # include dir.
  set(_binc "${CMAKE_CURRENT_BINARY_DIR}/bridge-include")
  file(MAKE_DIRECTORY "${_binc}/here")
  file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}/layer" "${_binc}/fsr4npu" SYMBOLIC)
  set(_bflags -O2 -shared -Wall -Wno-unused-function -Wno-unused-parameter -static-libgcc
              -I${_bdir} -I${_binc}/here -I${CMAKE_CURRENT_SOURCE_DIR}/layer)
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
endif()
