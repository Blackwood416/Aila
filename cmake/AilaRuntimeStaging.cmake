include_guard(GLOBAL)

# ============================================================
# Windows runtime DLL lookup, post-build staging, and release
# packaging target. Included from root CMakeLists.txt on WIN32.
# ============================================================

get_filename_component(AILA_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(AILA_COMPILER_VERSION_ROOT "${AILA_COMPILER_BIN_DIR}/.." ABSOLUTE)
get_filename_component(AILA_COMPILER_VERSION "${AILA_COMPILER_VERSION_ROOT}" NAME)
get_filename_component(AILA_COMPILER_COMPONENT_ROOT "${AILA_COMPILER_VERSION_ROOT}/.." ABSOLUTE)
get_filename_component(AILA_ONEAPI_INSTALL_ROOT "${AILA_COMPILER_COMPONENT_ROOT}/.." ABSOLUTE)
set(AILA_ONEAPI_SHARED_BIN_DIR "${AILA_ONEAPI_INSTALL_ROOT}/${AILA_COMPILER_VERSION}/bin")
file(GLOB AILA_ONEAPI_SHARED_HWLOC_DLLS LIST_DIRECTORIES FALSE
    "${AILA_ONEAPI_SHARED_BIN_DIR}/libhwloc-*.dll")
if(NOT IS_DIRECTORY "${AILA_ONEAPI_SHARED_BIN_DIR}" OR NOT AILA_ONEAPI_SHARED_HWLOC_DLLS)
    message(FATAL_ERROR
        "Resolved oneAPI shared runtime directory is invalid: ${AILA_ONEAPI_SHARED_BIN_DIR}")
endif()

get_filename_component(AILA_TBB_ROOT "${TBB_DIR}/../../.." ABSOLUTE)
set(AILA_TBB_BIN_DIR "${AILA_TBB_ROOT}/bin")

if(NOT EXISTS "${AILA_TBB_BIN_DIR}/tbb12.dll")
    message(FATAL_ERROR "Resolved TBB runtime directory is invalid: ${AILA_TBB_BIN_DIR}")
endif()

set(AILA_RUNTIME_SOURCE_DIRS
    "${AILA_ONEAPI_SHARED_BIN_DIR}"
    "${AILA_COMPILER_BIN_DIR}"
    "${AILA_TBB_BIN_DIR}"
)

get_filename_component(AILA_LINKER_BIN_DIR "${CMAKE_LINKER}" DIRECTORY)
if(EXISTS "${AILA_LINKER_BIN_DIR}/msvcp140.dll")
    get_filename_component(AILA_MSVC_DIR "${AILA_LINKER_BIN_DIR}/../../../../../.." ABSOLUTE)
    get_filename_component(AILA_MSVC_TOOLS_VERSION "${AILA_LINKER_BIN_DIR}/../../.." NAME)
    string(REGEX MATCH "^[0-9]+\\.[0-9]+" AILA_MSVC_VERSION_PREFIX "${AILA_MSVC_TOOLS_VERSION}")

    if(AILA_MSVC_VERSION_PREFIX)
        file(GLOB AILA_MSVC_REDIST_DIRS "${AILA_MSVC_DIR}/Redist/MSVC/${AILA_MSVC_VERSION_PREFIX}*/x64/Microsoft.VC*.CRT")
    endif()
    if(NOT AILA_MSVC_REDIST_DIRS)
        file(GLOB AILA_MSVC_REDIST_DIRS "${AILA_MSVC_DIR}/Redist/MSVC/*/x64/Microsoft.VC*.CRT")
    endif()
    if(AILA_MSVC_REDIST_DIRS)
        list(SORT AILA_MSVC_REDIST_DIRS)
        list(REVERSE AILA_MSVC_REDIST_DIRS)
        list(GET AILA_MSVC_REDIST_DIRS 0 AILA_MSVC_RUNTIME_DIR)
    else()
        set(AILA_MSVC_RUNTIME_DIR "${AILA_LINKER_BIN_DIR}")
    endif()
    list(APPEND AILA_RUNTIME_SOURCE_DIRS "${AILA_MSVC_RUNTIME_DIR}")
endif()
list(REMOVE_DUPLICATES AILA_RUNTIME_SOURCE_DIRS)

aila_select_runtime_dlls(
    OUTPUT_FILES AILA_SELECTED_RUNTIME_DLLS
    DIRECTORIES ${AILA_RUNTIME_SOURCE_DIRS}
)

set(AILA_RUNTIME_SEARCH_DIRS)
set(AILA_RUNTIME_OVERLAY_SOURCE_DLLS)
set(AILA_RUNTIME_LOOKUP_DIR "${CMAKE_CURRENT_BINARY_DIR}/runtime_dependency_lookup")
foreach(AILA_RUNTIME_SOURCE_DIR IN LISTS AILA_RUNTIME_SOURCE_DIRS)
    file(GLOB AILA_RUNTIME_SOURCE_DLLS LIST_DIRECTORIES FALSE
        "${AILA_RUNTIME_SOURCE_DIR}/*.dll")
    list(SORT AILA_RUNTIME_SOURCE_DLLS CASE INSENSITIVE)
    set(AILA_RUNTIME_SELECTED_FROM_DIR)
    foreach(AILA_RUNTIME_SOURCE_DLL IN LISTS AILA_RUNTIME_SOURCE_DLLS)
        list(FIND AILA_SELECTED_RUNTIME_DLLS "${AILA_RUNTIME_SOURCE_DLL}" AILA_RUNTIME_SELECTED_INDEX)
        if(NOT AILA_RUNTIME_SELECTED_INDEX EQUAL -1)
            list(APPEND AILA_RUNTIME_SELECTED_FROM_DIR "${AILA_RUNTIME_SOURCE_DLL}")
        endif()
    endforeach()

    list(LENGTH AILA_RUNTIME_SOURCE_DLLS AILA_RUNTIME_SOURCE_COUNT)
    list(LENGTH AILA_RUNTIME_SELECTED_FROM_DIR AILA_RUNTIME_SELECTED_COUNT)
    if(AILA_RUNTIME_SOURCE_COUNT GREATER 0 AND
            AILA_RUNTIME_SELECTED_COUNT EQUAL AILA_RUNTIME_SOURCE_COUNT)
        list(APPEND AILA_RUNTIME_SEARCH_DIRS "${AILA_RUNTIME_SOURCE_DIR}")
    elseif(AILA_RUNTIME_SELECTED_COUNT GREATER 0)
        list(APPEND AILA_RUNTIME_OVERLAY_SOURCE_DLLS ${AILA_RUNTIME_SELECTED_FROM_DIR})
    endif()
endforeach()
list(REMOVE_DUPLICATES AILA_RUNTIME_SEARCH_DIRS)
list(REMOVE_DUPLICATES AILA_RUNTIME_OVERLAY_SOURCE_DLLS)

if(AILA_RUNTIME_OVERLAY_SOURCE_DLLS)
    set(AILA_RUNTIME_LOOKUP_STAMP "${AILA_RUNTIME_LOOKUP_DIR}/.ready")
    set(AILA_PREPARE_RUNTIME_LOOKUP_TEMPLATE [=[
set(source_dlls [==[@AILA_RUNTIME_OVERLAY_SOURCE_DLLS@]==])
set(lookup_dir [==[@AILA_RUNTIME_LOOKUP_DIR@]==])
set(stamp_path [==[@AILA_RUNTIME_LOOKUP_STAMP@]==])
file(REMOVE_RECURSE "${lookup_dir}")
file(MAKE_DIRECTORY "${lookup_dir}")
foreach(source_dll IN LISTS source_dlls)
    if(NOT EXISTS "${source_dll}")
        message(FATAL_ERROR "Selected runtime DLL no longer exists: ${source_dll}")
    endif()
    get_filename_component(source_name "${source_dll}" NAME)
    execute_process(
        COMMAND "@CMAKE_COMMAND@" -E copy_if_different
            "${source_dll}" "${lookup_dir}/${source_name}"
        COMMAND_ERROR_IS_FATAL ANY
    )
endforeach()
file(WRITE "${stamp_path}" "ready\n")
]=])
    string(CONFIGURE "${AILA_PREPARE_RUNTIME_LOOKUP_TEMPLATE}" AILA_PREPARE_RUNTIME_LOOKUP_SCRIPT @ONLY)
    file(GENERATE
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/prepare_runtime_dependency_lookup.cmake"
        CONTENT "${AILA_PREPARE_RUNTIME_LOOKUP_SCRIPT}"
    )
    add_custom_command(
        OUTPUT "${AILA_RUNTIME_LOOKUP_STAMP}"
        COMMAND "${CMAKE_COMMAND}" -P
            "${CMAKE_CURRENT_BINARY_DIR}/prepare_runtime_dependency_lookup.cmake"
        DEPENDS
            "${CMAKE_CURRENT_BINARY_DIR}/prepare_runtime_dependency_lookup.cmake"
            ${AILA_RUNTIME_OVERLAY_SOURCE_DLLS}
        COMMENT "Preparing conflict-free runtime DLL lookup directory"
        VERBATIM
    )
    add_custom_target(AilaRuntimeDependencyLookup
        DEPENDS "${AILA_RUNTIME_LOOKUP_STAMP}")
    list(APPEND AILA_RUNTIME_SEARCH_DIRS "${AILA_RUNTIME_LOOKUP_DIR}")
endif()

set(AILA_ONEAPI_RUNTIME_ROOT_DLLS)
foreach(AILA_SELECTED_RUNTIME_DLL IN LISTS AILA_SELECTED_RUNTIME_DLLS)
    get_filename_component(AILA_SELECTED_RUNTIME_NAME "${AILA_SELECTED_RUNTIME_DLL}" NAME)
    string(TOLOWER "${AILA_SELECTED_RUNTIME_NAME}" AILA_SELECTED_RUNTIME_KEY)
    if(NOT AILA_SELECTED_RUNTIME_KEY MATCHES
            "^(sycl[0-9]+|ur_loader|ur_loader_shared|ur_win_proxy_loader|ur_adapter_opencl|ur_adapter_level_zero|ur_adapter_level_zero_v2|umf|xptifw|sycl-jit|opencl|intelocl64|common_clang64|libmmd.*|libhwloc-.*|tbb12|tbbbind|tbbbind_2_0|tbbbind_2_5|tbbmalloc|tbbmalloc_proxy|tcm|concrt140|msvcp140.*|vccorlib140|vcruntime140.*)\\.dll$")
        continue()
    endif()

    get_filename_component(AILA_SELECTED_RUNTIME_DIR "${AILA_SELECTED_RUNTIME_DLL}" DIRECTORY)
    list(FIND AILA_RUNTIME_SEARCH_DIRS "${AILA_SELECTED_RUNTIME_DIR}" AILA_RUNTIME_DIRECT_DIR_INDEX)
    if(AILA_RUNTIME_DIRECT_DIR_INDEX EQUAL -1)
        list(APPEND AILA_ONEAPI_RUNTIME_ROOT_DLLS
            "${AILA_RUNTIME_LOOKUP_DIR}/${AILA_SELECTED_RUNTIME_NAME}")
    else()
        list(APPEND AILA_ONEAPI_RUNTIME_ROOT_DLLS "${AILA_SELECTED_RUNTIME_DLL}")
    endif()
endforeach()
list(REMOVE_DUPLICATES AILA_ONEAPI_RUNTIME_ROOT_DLLS)

set(AILA_COPY_RUNTIME_DEPENDENCIES_TEMPLATE [=[
set(target_path "${TARGET_PATH}")
set(target_dir "${TARGET_DIR}")
set(target_kind "${TARGET_KIND}")

set(search_dirs [==[@AILA_RUNTIME_SEARCH_DIRS@]==])
set(extra_root_dlls [==[@AILA_ONEAPI_RUNTIME_ROOT_DLLS@]==])
if(HOST_ONLY)
    set(extra_root_dlls)
endif()

set(search_dll_names)
foreach(search_dir IN LISTS search_dirs)
    if(NOT IS_DIRECTORY "${search_dir}")
        message(FATAL_ERROR "Runtime dependency search directory does not exist: ${search_dir}")
    endif()
    file(GLOB search_dlls LIST_DIRECTORIES FALSE "${search_dir}/*.dll")
    foreach(search_dll IN LISTS search_dlls)
        get_filename_component(search_name "${search_dll}" NAME)
        string(TOLOWER "${search_name}" search_key)
        list(FIND search_dll_names "${search_key}" duplicate_index)
        if(NOT duplicate_index EQUAL -1)
            message(FATAL_ERROR
                "Runtime dependency search directories contain duplicate basename '${search_name}'.")
        endif()
        list(APPEND search_dll_names "${search_key}")
    endforeach()
endforeach()

set(pre_exclude_regexes "api-ms-win-.*" "ext-ms-.*")
if(NOT HOST_ONLY)
    # ze_loader.dll is installed by the Intel GPU driver. Level Zero SDK archives
    # ship include/ and lib/ only (no bin/), and a 32-bit cmake.exe such as the one
    # bundled with Visual Studio Build Tools cannot see the 64-bit system copy in
    # C:\Windows\System32 because of WOW64 redirection. Excluding the driver-owned
    # loader from GPU targets keeps runtime dependency resolution from aborting the
    # build; HOST_ONLY targets keep the strict GPU-runtime check below.
    list(APPEND pre_exclude_regexes "^[Zz][Ee]_[Ll][Oo][Aa][Dd][Ee][Rr]\\.[Dd][Ll][Ll]$")
endif()
set(common_dependency_args
    DIRECTORIES ${search_dirs}
    PRE_EXCLUDE_REGEXES ${pre_exclude_regexes}
    POST_EXCLUDE_REGEXES ".*[Ww][Ii][Nn][Dd][Oo][Ww][Ss][/\\][Ss][Yy][Ss][Tt][Ee][Mm]32[/\\].*"
)

set(resolved_deps)
set(unresolved_deps)
if(target_kind STREQUAL "EXECUTABLE")
    file(GET_RUNTIME_DEPENDENCIES
        EXECUTABLES "${target_path}"
        RESOLVED_DEPENDENCIES_VAR target_resolved_deps
        UNRESOLVED_DEPENDENCIES_VAR target_unresolved_deps
        ${common_dependency_args}
    )
elseif(target_kind STREQUAL "LIBRARY")
    file(GET_RUNTIME_DEPENDENCIES
        LIBRARIES "${target_path}"
        RESOLVED_DEPENDENCIES_VAR target_resolved_deps
        UNRESOLVED_DEPENDENCIES_VAR target_unresolved_deps
        ${common_dependency_args}
    )
else()
    message(FATAL_ERROR "Unsupported target kind: ${target_kind}")
endif()
list(APPEND resolved_deps ${target_resolved_deps})
list(APPEND unresolved_deps ${target_unresolved_deps})

if(extra_root_dlls)
    file(GET_RUNTIME_DEPENDENCIES
        LIBRARIES ${extra_root_dlls}
        RESOLVED_DEPENDENCIES_VAR extra_resolved_deps
        UNRESOLVED_DEPENDENCIES_VAR extra_unresolved_deps
        ${common_dependency_args}
    )
    list(APPEND resolved_deps ${extra_root_dlls} ${extra_resolved_deps})
    list(APPEND unresolved_deps ${extra_unresolved_deps})
endif()

list(REMOVE_DUPLICATES resolved_deps)

foreach(dep IN LISTS resolved_deps)
    if(HOST_ONLY)
        get_filename_component(host_dependency_name "${dep}" NAME)
        string(TOLOWER "${host_dependency_name}" host_dependency_name)
        if(host_dependency_name MATCHES "(sycl|dnnl|onednn|ze_loader|ur_adapter|ur_loader)")
            message(FATAL_ERROR "Host-only package depends on GPU runtime: ${dep}")
        endif()
    endif()
    if(EXISTS "${dep}")
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${dep}" "${target_dir}"
            COMMAND_ERROR_IS_FATAL ANY
        )
    endif()
endforeach()

if(unresolved_deps)
    list(SORT unresolved_deps)
    list(REMOVE_DUPLICATES unresolved_deps)
    message(FATAL_ERROR "Unresolved runtime dependencies for ${target_path}: ${unresolved_deps}")
endif()
]=])
string(CONFIGURE "${AILA_COPY_RUNTIME_DEPENDENCIES_TEMPLATE}" AILA_COPY_RUNTIME_DEPENDENCIES_SCRIPT @ONLY)
file(GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
    CONTENT "${AILA_COPY_RUNTIME_DEPENDENCIES_SCRIPT}"
)

function(copy_runtime_dependencies target target_kind)
    if(TARGET AilaRuntimeDependencyLookup)
        add_dependencies(${target} AilaRuntimeDependencyLookup)
    endif()
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND}
            "-DTARGET_PATH=$<TARGET_FILE:${target}>"
            "-DTARGET_DIR=$<TARGET_FILE_DIR:${target}>"
            "-DTARGET_KIND=${target_kind}"
            -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
        COMMENT "Copying runtime DLLs for ${target}"
        VERBATIM
    )
endfunction()

copy_runtime_dependencies(Aila EXECUTABLE)

set(AILA_RELEASE_BIN_DIR "${CMAKE_BINARY_DIR}/Release/bin")
set(AILA_RELEASE_RUNTIME_DIR "${AILA_RELEASE_BIN_DIR}/aila_runtime")
set(AILA_RELEASE_INCLUDE_DIR "${CMAKE_BINARY_DIR}/Release/include")
set(AILA_RELEASE_LIB_DIR "${CMAKE_BINARY_DIR}/Release/lib")

add_custom_target(release
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${AILA_RELEASE_BIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AILA_RELEASE_RUNTIME_DIR}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AILA_RELEASE_RUNTIME_DIR}/licenses/soxr"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AILA_RELEASE_RUNTIME_DIR}/licenses/stb"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${AILA_RELEASE_INCLUDE_DIR}" "${AILA_RELEASE_LIB_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:AilaShared>" "${AILA_RELEASE_BIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:AilaInference>" "${AILA_RELEASE_BIN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_LINKER_FILE:AilaInference>" "${AILA_RELEASE_LIB_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/include/aila_inference.h" "${AILA_RELEASE_INCLUDE_DIR}"
    COMMAND ${CMAKE_COMMAND}
        "-DTARGET_PATH=$<TARGET_FILE:AilaInference>"
        "-DTARGET_DIR=${AILA_RELEASE_BIN_DIR}"
        "-DTARGET_KIND=LIBRARY"
        "-DHOST_ONLY=ON"
        -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:Aila>" "${AILA_RELEASE_RUNTIME_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:AilaWorker>" "${AILA_RELEASE_RUNTIME_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/third_party/soxr/LICENCE" "${AILA_RELEASE_RUNTIME_DIR}/licenses/soxr/"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/third_party/soxr/COPYING.LGPL" "${AILA_RELEASE_RUNTIME_DIR}/licenses/soxr/"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROJECT_SOURCE_DIR}/third_party/stb/LICENSE" "${AILA_RELEASE_RUNTIME_DIR}/licenses/stb/"
    COMMAND ${CMAKE_COMMAND}
        "-DTARGET_PATH=$<TARGET_FILE:Aila>"
        "-DTARGET_DIR=${AILA_RELEASE_RUNTIME_DIR}"
        "-DTARGET_KIND=EXECUTABLE"
        -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
    COMMAND ${CMAKE_COMMAND}
        "-DTARGET_PATH=$<TARGET_FILE:AilaWorker>"
        "-DTARGET_DIR=${AILA_RELEASE_RUNTIME_DIR}"
        "-DTARGET_KIND=EXECUTABLE"
        -P "${CMAKE_CURRENT_BINARY_DIR}/copy_runtime_dependencies.cmake"
    COMMENT "Staging release binaries and third-party licenses in ${AILA_RELEASE_BIN_DIR}"
    VERBATIM
)
add_dependencies(release Aila AilaShared AilaInference AilaWorker soxr)
