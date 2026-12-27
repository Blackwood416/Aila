cmake_minimum_required(VERSION 3.24)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(ROOT_CMAKE "${REPO_ROOT}/CMakeLists.txt")

if(NOT EXISTS "${ROOT_CMAKE}")
    message(FATAL_ERROR "Root CMakeLists.txt not found: ${ROOT_CMAKE}")
endif()

file(READ "${ROOT_CMAKE}" CMAKE_CONTENT)

function(aila_fail msg)
    message(FATAL_ERROR "LayeredSublibsTopologyTests FAIL: ${msg}")
endfunction()

function(aila_assert_matches haystack pattern msg)
    if(NOT haystack MATCHES "${pattern}")
        aila_fail("${msg}")
    endif()
endfunction()

function(aila_assert_not_matches haystack pattern msg)
    if(haystack MATCHES "${pattern}")
        aila_fail("${msg}")
    endif()
endfunction()

# Extract all add_library(<name> ...) or add_executable(<name> ...) calls for target_name.
function(aila_extract_target_sources out_var kind target_name)
    if(kind STREQUAL "LIBRARY")
        set(pattern "add_library\\([ \t\r\n]*${target_name}[ \t\r\n]+[^)]*\\)")
    else()
        set(pattern "add_executable\\([ \t\r\n]*${target_name}[ \t\r\n]+[^)]*\\)")
    endif()
    string(REGEX MATCHALL "${pattern}" matches "${CMAKE_CONTENT}")
    list(LENGTH matches match_count)
    if(NOT match_count GREATER 0)
        aila_fail("Expected ${kind} target '${target_name}' to be defined in CMakeLists.txt")
    endif()
    set(joined "")
    foreach(m IN LISTS matches)
        string(APPEND joined "${m}\n")
    endforeach()
    set(${out_var} "${joined}" PARENT_SCOPE)
endfunction()

# Extract all target_link_libraries(<target_name> ...) calls.
function(aila_extract_target_links out_var target_name)
    string(REGEX MATCHALL
        "target_link_libraries\\([ \t\r\n]*${target_name}[ \t\r\n]+[^)]*\\)"
        matches "${CMAKE_CONTENT}")
    set(joined "")
    foreach(m IN LISTS matches)
        string(APPEND joined "${m}\n")
    endforeach()
    set(${out_var} "${joined}" PARENT_SCOPE)
endfunction()

# 1. Verify all layered sub-libraries exist with expected ownership.
aila_extract_target_sources(trace_profile_def LIBRARY AilaTraceProfile)
aila_assert_matches("${trace_profile_def}" "src/core/ExecutionTrace\\.cpp"
    "AilaTraceProfile must own src/core/ExecutionTrace.cpp")
aila_assert_matches("${trace_profile_def}" "src/base/Profiling\\.cpp"
    "AilaTraceProfile must own src/base/Profiling.cpp")
aila_assert_matches("${trace_profile_def}" "src/base/LargePages\\.cpp"
    "AilaTraceProfile must own src/base/LargePages.cpp")

aila_extract_target_sources(sycl_ctx_def LIBRARY AilaSyclContext)
aila_assert_matches("${sycl_ctx_def}" "src/core/ContextAurex\\.cpp"
    "AilaSyclContext must own src/core/ContextAurex.cpp")
aila_assert_matches("${sycl_ctx_def}" "src/core/InterGpuTransport\\.cpp"
    "AilaSyclContext must own src/core/InterGpuTransport.cpp")

aila_extract_target_sources(inf_core_def LIBRARY AilaInferenceCore)
aila_assert_matches("${inf_core_def}" "src/inference/Session\\.cpp"
    "AilaInferenceCore must own src/inference/Session.cpp")
aila_assert_matches("${inf_core_def}" "src/inference/Request\\.cpp"
    "AilaInferenceCore must own src/inference/Request.cpp")
aila_assert_matches("${inf_core_def}" "src/inference/Scheduler\\.cpp"
    "AilaInferenceCore must own src/inference/Scheduler.cpp")

aila_extract_target_sources(chat_jinja_def LIBRARY AilaChatJinja)
aila_assert_matches("${chat_jinja_def}" "\\$\\{CHAT_SOURCES\\}"
    "AilaChatJinja must own CHAT_SOURCES")
aila_assert_matches("${chat_jinja_def}" "\\$\\{JINJA_SOURCES\\}"
    "AilaChatJinja must own JINJA_SOURCES")

aila_extract_target_sources(ipc_def LIBRARY AilaIpcTransport)
aila_assert_matches("${ipc_def}" "src/ipc/IpcProtocol\\.cpp"
    "AilaIpcTransport must own src/ipc/IpcProtocol.cpp")
aila_assert_matches("${ipc_def}" "src/ipc/Win32Pipe\\.cpp"
    "AilaIpcTransport must own src/ipc/Win32Pipe.cpp")

aila_extract_target_sources(host_rt_def LIBRARY AilaHostRuntime)
aila_assert_matches("${host_rt_def}" "src/runtime/RuntimeDirectory\\.cpp"
    "AilaHostRuntime must own src/runtime/RuntimeDirectory.cpp")
aila_assert_matches("${host_rt_def}" "src/runtime/ChildEnvironment\\.cpp"
    "AilaHostRuntime must own src/runtime/ChildEnvironment.cpp")
aila_assert_matches("${host_rt_def}" "src/runtime/WorkerProcess\\.cpp"
    "AilaHostRuntime must own src/runtime/WorkerProcess.cpp")
aila_assert_matches("${host_rt_def}" "src/runtime/V1MediaRpc\\.cpp"
    "AilaHostRuntime must own src/runtime/V1MediaRpc.cpp")

aila_extract_target_sources(dflash_draft_def LIBRARY AilaDFlash2Draft)
aila_assert_matches("${dflash_draft_def}" "src/models/DFlash2DraftModel\\.cpp"
    "AilaDFlash2Draft must own src/models/DFlash2DraftModel.cpp")

# 2. Verify CORE_OPS_SOURCES contains zero files under src/models/.
string(REGEX MATCH "set\\(CORE_OPS_SOURCES[^)]*\\)" core_ops_block "${CMAKE_CONTENT}")
if(core_ops_block STREQUAL "")
    aila_fail("CORE_OPS_SOURCES block not found")
endif()
aila_assert_not_matches("${core_ops_block}" "src/models/"
    "CORE_OPS_SOURCES must not contain any files under src/models/")

# 3. Verify AilaDFlash2DraftTests links AilaDFlash2Draft and does not pull in Qwen35/Qwen4Exp.
aila_extract_target_links(dflash_test_links AilaDFlash2DraftTests)
aila_assert_matches("${dflash_test_links}" "AilaDFlash2Draft"
    "AilaDFlash2DraftTests must link AilaDFlash2Draft")
aila_assert_not_matches("${dflash_test_links}" "AilaModelQwen35"
    "AilaDFlash2DraftTests must not link AilaModelQwen35")
aila_assert_not_matches("${dflash_test_links}" "AilaModelQwen4Exp"
    "AilaDFlash2DraftTests must not link AilaModelQwen4Exp")
aila_assert_not_matches("${dflash_test_links}" "AilaDFlash2Runtime"
    "AilaDFlash2DraftTests must not link AilaDFlash2Runtime")

# 4. Verify Qwen4Exp targets do not compile src/core/ExecutionTrace.cpp directly.
foreach(q4e_target IN ITEMS
    AilaQwen4ExpMoeBench
    AilaQwen4ExpGdnBench
    AilaQwen4ExpDecodeMoeBench
    AilaQwen4ExpModuleTests)
    aila_extract_target_sources(q4e_def EXECUTABLE ${q4e_target})
    aila_assert_not_matches("${q4e_def}" "src/core/ExecutionTrace\\.cpp"
        "${q4e_target} must not compile src/core/ExecutionTrace.cpp directly")
endforeach()

# 5. Verify CPU-only AilaQwen4ExpModelSpecTests does not link AilaSyclOptions.
aila_extract_target_links(q4e_spec_links AilaQwen4ExpModelSpecTests)
aila_assert_not_matches("${q4e_spec_links}" "AilaSyclOptions"
    "AilaQwen4ExpModelSpecTests must not link AilaSyclOptions")
aila_assert_matches("${q4e_spec_links}" "AilaCore"
    "AilaQwen4ExpModelSpecTests must link AilaCore")

# 6. Verify the 8 GPU test/probe/adapter targets link AilaSyclContext and have no direct src/ files.
foreach(gpu_target IN ITEMS
    AilaBnb4BitLinearKernelTests
    AilaQsaAttentionProbe
    AilaH2DBandwidthProbe
    AilaInterGpuTransportTests
    AilaKernelSubmitProbe
    AilaConvOpsKernelTests
    AilaDiffusionGemmaNf4InferRefAdapter
    AilaQwen4ExpInferRefAdapter)
    aila_extract_target_sources(gpu_def EXECUTABLE ${gpu_target})
    aila_assert_not_matches("${gpu_def}" "src/"
        "${gpu_target} must not list direct src/ files")
    aila_extract_target_links(gpu_links ${gpu_target})
    aila_assert_matches("${gpu_links}" "AilaSyclContext"
        "${gpu_target} must link AilaSyclContext")
endforeach()

# 7. Verify Linux AilaShared links AilaEngine with PIC static sub-libraries (not LIB_SOURCES).
aila_assert_not_matches("${CMAKE_CONTENT}"
    "add_library\\(AilaShared[ \t\r\n]+SHARED[ \t\r\n]+\\$\\{LIB_SOURCES\\}"
    "Linux AilaShared must not compile LIB_SOURCES directly")
aila_extract_target_links(shared_links AilaShared)
aila_assert_matches("${shared_links}" "AilaEngine"
    "Linux AilaShared must link AilaEngine")

# 8. Verify AilaVisionDecodeObjects stays a host-only PIC OBJECT library.
aila_extract_target_sources(vision_def LIBRARY AilaVisionDecodeObjects)
aila_assert_matches("${vision_def}" "OBJECT"
    "AilaVisionDecodeObjects must remain an OBJECT library")

# 9. Verify Request.cpp retains /fp:precise and -fno-fast-math guards, and
#    Qwen4ExpCpuExpertOps.cpp retains AVX2/FMA flags.
aila_assert_matches("${CMAKE_CONTENT}"
    "set_property\\(SOURCE src/inference/Request\\.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:precise\\)"
    "src/inference/Request.cpp must retain /fp:precise on MSVC")
aila_assert_matches("${CMAKE_CONTENT}"
    "set_property\\(SOURCE src/inference/Request\\.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-fast-math\\)"
    "src/inference/Request.cpp must retain -fno-fast-math on Linux")
aila_assert_matches("${CMAKE_CONTENT}"
    "src/ops/Qwen4ExpCpuExpertOps\\.cpp PROPERTIES COMPILE_FLAGS \"/arch:AVX2\""
    "src/ops/Qwen4ExpCpuExpertOps.cpp must retain /arch:AVX2 on MSVC")
aila_assert_matches("${CMAKE_CONTENT}"
    "src/ops/Qwen4ExpCpuExpertOps\\.cpp PROPERTIES COMPILE_FLAGS \"-mavx2 -mfma\""
    "src/ops/Qwen4ExpCpuExpertOps.cpp must retain -mavx2 -mfma on Linux")

# 10. Verify no non-proxy target compiles owned sub-library src/ files directly.
# Strip out the two Windows /MT proxy targets (AilaShared under WIN32 and AilaLegacyTextSessionTests),
# then verify each owned file appears in add_library/add_executable exactly once.
string(REGEX REPLACE
    "add_library\\(AilaShared SHARED[ \t\r\n]+src/proxy/[^)]*\\)"
    "/*WIN32_PROXY_AILA_SHARED*/"
    NON_PROXY_CMAKE "${CMAKE_CONTENT}")
string(REGEX REPLACE
    "add_executable\\(AilaLegacyTextSessionTests[^)]*\\)"
    "/*WIN32_PROXY_LEGACY_SESSION_TESTS*/"
    NON_PROXY_CMAKE "${NON_PROXY_CMAKE}")

string(REGEX MATCHALL "(add_library|add_executable)\\([^)]*\\)" TARGET_DEFS "${NON_PROXY_CMAKE}")
set(ALL_TARGET_DEFS "")
foreach(td IN LISTS TARGET_DEFS)
    string(APPEND ALL_TARGET_DEFS "${td}\n")
endforeach()

foreach(owned_src IN ITEMS
    src/core/ExecutionTrace.cpp
    src/base/Profiling.cpp
    src/base/LargePages.cpp
    src/core/ContextAurex.cpp
    src/core/InterGpuTransport.cpp
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
    src/ipc/IpcProtocol.cpp
    src/ipc/Win32Pipe.cpp
    src/runtime/RuntimeDirectory.cpp
    src/runtime/ChildEnvironment.cpp
    src/runtime/WorkerProcess.cpp
    src/runtime/V1MediaRpc.cpp
    src/models/DFlash2DraftModel.cpp
    src/api/aila_api.cpp)
    string(REPLACE "." "\\." owned_regex "${owned_src}")
    string(REGEX MATCHALL "${owned_regex}" hits "${ALL_TARGET_DEFS}")
    list(LENGTH hits hit_count)
    if(NOT hit_count EQUAL 1)
        aila_fail("Owned file '${owned_src}' must appear in exactly 1 non-proxy target definition, found ${hit_count}")
    endif()
endforeach()

message(STATUS "LayeredSublibsTopologyTests PASS")
