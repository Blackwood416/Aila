cmake_minimum_required(VERSION 3.24)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(ROOT_CMAKE "${REPO_ROOT}/CMakeLists.txt")
set(COMPILER_OPTS_CMAKE "${REPO_ROOT}/cmake/AilaCompilerOptions.cmake")
set(HOST_TARGETS_CMAKE "${REPO_ROOT}/cmake/AilaHostTargets.cmake")
set(LIBRARIES_CMAKE "${REPO_ROOT}/cmake/AilaLibraries.cmake")
set(TEST_HELPERS_CMAKE "${REPO_ROOT}/cmake/AilaTestHelpers.cmake")
set(TESTS_CMAKE "${REPO_ROOT}/tests/CMakeLists.txt")
set(SERVER_CMAKE "${REPO_ROOT}/tools/server/CMakeLists.txt")

foreach(f IN ITEMS
    "${ROOT_CMAKE}"
    "${COMPILER_OPTS_CMAKE}"
    "${HOST_TARGETS_CMAKE}"
    "${LIBRARIES_CMAKE}"
    "${TEST_HELPERS_CMAKE}"
    "${TESTS_CMAKE}"
    "${SERVER_CMAKE}")
    if(NOT EXISTS "${f}")
        message(FATAL_ERROR "Expected CMake file not found: ${f}")
    endif()
endforeach()

file(READ "${ROOT_CMAKE}" ROOT_CONTENT)
file(READ "${COMPILER_OPTS_CMAKE}" COMPILER_OPTS_CONTENT)
file(READ "${HOST_TARGETS_CMAKE}" HOST_TARGETS_CONTENT)
file(READ "${LIBRARIES_CMAKE}" LIBRARIES_CONTENT)
file(READ "${TEST_HELPERS_CMAKE}" TEST_HELPERS_CONTENT)
file(READ "${TESTS_CMAKE}" TESTS_CONTENT)
file(READ "${SERVER_CMAKE}" SERVER_CONTENT)

set(COMBINED_CMAKE "${ROOT_CONTENT}\n${COMPILER_OPTS_CONTENT}\n${LIBRARIES_CONTENT}\n${TESTS_CONTENT}")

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

# Extract all add_library(<name> ...), add_executable(<name> ...), or helper calls for target_name.
function(aila_extract_target_block out_var content pattern target_name)
    string(REGEX MATCHALL "${pattern}" matches "${content}")
    list(LENGTH matches match_count)
    if(NOT match_count GREATER 0)
        aila_fail("Expected definition for target '${target_name}' matching pattern")
    endif()
    set(joined "")
    foreach(m IN LISTS matches)
        string(APPEND joined "${m}\n")
    endforeach()
    set(${out_var} "${joined}" PARENT_SCOPE)
endfunction()

function(aila_extract_target_sources out_var kind target_name)
    if(kind STREQUAL "LIBRARY")
        set(pattern "add_library\\([ \t\r\n]*${target_name}[ \t\r\n]+[^)]*\\)")
    else()
        set(pattern "(add_executable|aila_add_host_test|aila_add_gpu_test)\\([ \t\r\n]*${target_name}[ \t\r\n]+[^)]*\\)")
    endif()
    aila_extract_target_block(result "${COMBINED_CMAKE}" "${pattern}" "${target_name}")
    set(${out_var} "${result}" PARENT_SCOPE)
endfunction()

function(aila_extract_target_links out_var target_name)
    string(REGEX MATCHALL
        "(target_link_libraries|aila_add_host_test|aila_add_gpu_test)\\([ \t\r\n]*${target_name}[ \t\r\n]+[^)]*\\)"
        matches "${COMBINED_CMAKE}")
    set(joined "")
    foreach(m IN LISTS matches)
        string(APPEND joined "${m}\n")
    endforeach()
    set(${out_var} "${joined}" PARENT_SCOPE)
endfunction()

# 0. Verify modular root CMakeLists.txt & shared host target invariants.
file(STRINGS "${ROOT_CMAKE}" ROOT_LINES)
list(LENGTH ROOT_LINES ROOT_LINE_COUNT)
if(NOT ROOT_LINE_COUNT LESS 300)
    aila_fail("Root CMakeLists.txt must be under 300 lines, found ${ROOT_LINE_COUNT}")
endif()
string(REGEX REPLACE "#[^\n]*" "" COMBINED_NO_COMMENTS "${COMBINED_CMAKE}\n${HOST_TARGETS_CONTENT}")
aila_assert_not_matches("${COMBINED_NO_COMMENTS}" "(^|[^A-Za-z0-9_])include_directories\\("
    "CMake modules must contain zero global include_directories() calls")
aila_assert_not_matches("${COMBINED_NO_COMMENTS}" "CMAKE_CXX_FLAGS.*(-ffast-math|-O3)"
    "CMake modules must not mutate CMAKE_CXX_FLAGS with -ffast-math or -O3")
aila_assert_matches("${ROOT_CONTENT}" "set\\(AILA_PUBLIC_ABI_VERSION \"1\"\\)"
    "Root CMakeLists.txt must preserve set(AILA_PUBLIC_ABI_VERSION \"1\") for build-linux.sh")
aila_assert_not_matches("${ROOT_CONTENT}" "(/fp:precise|-fno-fast-math)"
    "Root CMakeLists.txt must contain zero manual /fp:precise or -fno-fast-math opt-outs")
aila_assert_not_matches("${TESTS_CONTENT}" "(/fp:precise|-fno-fast-math)"
    "tests/CMakeLists.txt must contain zero manual /fp:precise or -fno-fast-math opt-outs")
aila_assert_matches("${SERVER_CONTENT}" "cmake/AilaHostTargets\\.cmake"
    "tools/server/CMakeLists.txt must include cmake/AilaHostTargets.cmake")
foreach(server_factory IN ITEMS
    aila_define_simdjson_target
    aila_define_ipc_protocol_target
    aila_define_inference_client_target
    aila_define_chat_target
    aila_define_inference_worker_core_target
    aila_define_fake_inference_worker_target
    aila_define_portable_host_tests)
    aila_assert_matches("${SERVER_CONTENT}" "${server_factory}\\("
        "tools/server/CMakeLists.txt must call ${server_factory}()")
endforeach()
aila_assert_matches("${TESTS_CONTENT}" "aila_define_portable_host_tests\\("
    "tests/CMakeLists.txt must call aila_define_portable_host_tests()")
aila_assert_matches("${HOST_TARGETS_CONTENT}" "function\\(aila_define_portable_host_tests\\)"
    "cmake/AilaHostTargets.cmake must define aila_define_portable_host_tests()")
file(READ "${REPO_ROOT}/tools/server/build.ps1" SERVER_BUILD_PS1_CONTENT)
foreach(portable_host_test IN ITEMS
    AilaChatTests
    AilaKvQuantPolicyTests
    AilaModelQuantPolicyTests
    AilaInferenceProtocolTests
    AilaRuntimeFaultTests
    AilaResourceConfigTests)
    aila_assert_matches("${SERVER_BUILD_PS1_CONTENT}" "'${portable_host_test}'"
        "tools/server/build.ps1 must build ${portable_host_test} so Assert-ServerHeaderDependencies and CTest succeed")
endforeach()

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
aila_assert_matches("${sycl_ctx_def}" "src/core/pipeline/StageChannel\\.cpp"
    "AilaSyclContext must own src/core/pipeline/StageChannel.cpp")

aila_extract_target_sources(inf_core_def LIBRARY AilaInferenceCore)
aila_assert_matches("${inf_core_def}" "src/inference/Session\\.cpp"
    "AilaInferenceCore must own src/inference/Session.cpp")
aila_assert_matches("${inf_core_def}" "src/inference/Request\\.cpp"
    "AilaInferenceCore must own src/inference/Request.cpp")
aila_assert_matches("${inf_core_def}" "src/inference/Scheduler\\.cpp"
    "AilaInferenceCore must own src/inference/Scheduler.cpp")

aila_assert_matches("${LIBRARIES_CONTENT}" "aila_define_chat_target\\([^)]*TARGET_NAME[ \t\r\n]+AilaChatJinja"
    "AilaChatJinja must be defined via aila_define_chat_target")
aila_assert_matches("${LIBRARIES_CONTENT}" "aila_define_ipc_transport_target\\([^)]*TARGET_NAME[ \t\r\n]+AilaIpcTransport"
    "AilaIpcTransport must be defined via aila_define_ipc_transport_target")
aila_assert_matches("${LIBRARIES_CONTENT}" "aila_define_host_runtime_target\\([^)]*TARGET_NAME[ \t\r\n]+AilaHostRuntime"
    "AilaHostRuntime must be defined via aila_define_host_runtime_target")
aila_assert_matches("${HOST_TARGETS_CONTENT}" "src/ipc/IpcProtocol\\.cpp"
    "AilaHostTargets must own src/ipc/IpcProtocol.cpp")
aila_assert_matches("${HOST_TARGETS_CONTENT}" "src/ipc/Win32Pipe\\.cpp"
    "AilaHostTargets must own src/ipc/Win32Pipe.cpp")
aila_assert_matches("${HOST_TARGETS_CONTENT}" "src/runtime/RuntimeDirectory\\.cpp"
    "AilaHostTargets must own src/runtime/RuntimeDirectory.cpp")
aila_assert_matches("${HOST_TARGETS_CONTENT}" "src/runtime/ChildEnvironment\\.cpp"
    "AilaHostTargets must own src/runtime/ChildEnvironment.cpp")
aila_assert_matches("${HOST_TARGETS_CONTENT}" "src/runtime/WorkerProcess\\.cpp"
    "AilaHostTargets must own src/runtime/WorkerProcess.cpp")
aila_assert_matches("${HOST_TARGETS_CONTENT}" "src/runtime/V1MediaRpc\\.cpp"
    "AilaHostTargets must own src/runtime/V1MediaRpc.cpp")

aila_extract_target_sources(dflash_draft_def LIBRARY AilaDFlash2Draft)
aila_assert_matches("${dflash_draft_def}" "src/models/speculative/DFlash2DraftModel\\.cpp"
    "AilaDFlash2Draft must own src/models/speculative/DFlash2DraftModel.cpp")

# 2. Verify CORE_OPS_SOURCES contains zero files under src/models/.
string(REGEX MATCH "set\\(CORE_OPS_SOURCES[^)]*\\)" core_ops_block "${LIBRARIES_CONTENT}")
if(core_ops_block STREQUAL "")
    aila_fail("CORE_OPS_SOURCES block not found")
endif()
aila_assert_not_matches("${core_ops_block}" "src/models/"
    "CORE_OPS_SOURCES must not contain any files under src/models/")
aila_assert_not_matches("${core_ops_block}" "src/ops/(qwen4_exp|mistral_large5|muse_glimmer|dory2|audio)/"
    "CORE_OPS_SOURCES must not contain family-private ops under src/ops/{qwen4_exp,mistral_large5,muse_glimmer,dory2,audio}/")
aila_extract_target_sources(ops_q4e_def LIBRARY AilaOpsQwen4Exp)
aila_assert_matches("${ops_q4e_def}" "OPS_QWEN4EXP_SOURCES"
    "AilaOpsQwen4Exp must own OPS_QWEN4EXP_SOURCES")
aila_extract_target_sources(model_dory2_def LIBRARY AilaModelDory2)
aila_assert_matches("${model_dory2_def}" "MODEL_DORY2_SOURCES"
    "AilaModelDory2 must own MODEL_DORY2_SOURCES")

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
    AilaStageChannelTests
    AilaKernelSubmitProbe
    AilaConvOpsKernelTests
    AilaDiffusionGemmaNf4InferRefAdapter
    AilaQwen4ExpInferRefAdapter)
    aila_extract_target_sources(gpu_def EXECUTABLE ${gpu_target})
    string(REGEX MATCH "SOURCES[ 	
]+(.*)(DEFINES|INCLUDES|COMPILE_OPTIONS|LIBS|LABELS|TIMEOUT|WORKING_DIRECTORY|SKIP_RETURN_CODE|ARGS|ENVIRONMENT|DEPENDS|NO_REGISTER|HOST_ONLY|ENABLE_SYCL_PCH|LINK_LEVEL_ZERO|EXCLUDE_FROM_ALL)" gpu_sources_match "${gpu_def}")
    if(gpu_sources_match STREQUAL "")
        set(gpu_sources_section "${gpu_def}")
    else()
        set(gpu_sources_section "${CMAKE_MATCH_1}")
    endif()
    aila_assert_not_matches("${gpu_sources_section}" "(^|[ 	
\"/])src/"
        "${gpu_target} must not list direct src/ files")
    aila_extract_target_links(gpu_links ${gpu_target})
    aila_assert_matches("${gpu_links}" "AilaSyclContext"
        "${gpu_target} must link AilaSyclContext")
endforeach()

# 7. Verify Linux AilaShared links AilaEngine with PIC static sub-libraries (not LIB_SOURCES).
aila_assert_not_matches("${LIBRARIES_CONTENT}"
    "add_library\\(AilaShared[ \t\r\n]+SHARED[ \t\r\n]+\\$\\{LIB_SOURCES\\}"
    "Linux AilaShared must not compile LIB_SOURCES directly")
aila_extract_target_links(shared_links AilaShared)
aila_assert_matches("${shared_links}" "AilaEngine"
    "Linux AilaShared must link AilaEngine")

# 8. Verify AilaVisionDecodeObjects stays a host-only PIC OBJECT library.
aila_extract_target_sources(vision_def LIBRARY AilaVisionDecodeObjects)
aila_assert_matches("${vision_def}" "OBJECT"
    "AilaVisionDecodeObjects must remain an OBJECT library")

# 9. Verify AilaPreciseFpOptions / AilaHostOptions enforce precise FP,
#    AilaSyclKernelOptions is PRIVATE on AilaSyclContext (never leaks fast-math via PUBLIC),
#    non-PCH GPU tests receive AilaPreciseFpOptions, and Qwen4ExpCpuExpertOps.cpp retains AVX2/FMA flags.
aila_assert_matches("${COMPILER_OPTS_CONTENT}" "/fp:precise"
    "AilaPreciseFpOptions must set /fp:precise on MSVC")
aila_assert_matches("${COMPILER_OPTS_CONTENT}" "-fno-fast-math"
    "AilaPreciseFpOptions must set -fno-fast-math on non-MSVC")
aila_assert_not_matches("${COMPILER_OPTS_CONTENT}" "target_link_options\\(AilaHostOptions[^)]*-fno-sycl"
    "AilaHostOptions must not set -fno-sycl in INTERFACE_LINK_OPTIONS (leaks through STATIC PRIVATE deps into SYCL links)")
aila_assert_matches("${LIBRARIES_CONTENT}"
    "target_link_libraries\\(AilaSyclContext[ 	
]+PUBLIC[^)]*AilaSyclOptions"
    "AilaSyclContext must link AilaSyclOptions PUBLIC")
aila_assert_not_matches("${LIBRARIES_CONTENT}"
    "target_link_libraries\\(AilaSyclContext[ 	
]+PUBLIC[^)]*AilaSyclKernelOptions"
    "AilaSyclContext must not link AilaSyclKernelOptions PUBLIC (prevents leaking -ffast-math)")
aila_assert_matches("${LIBRARIES_CONTENT}"
    "target_link_libraries\\(AilaSyclContext[ 	
]+PRIVATE[ 	
]+AilaSyclKernelOptions\\)"
    "AilaSyclContext must link AilaSyclKernelOptions PRIVATE")
aila_assert_matches("${TEST_HELPERS_CONTENT}" "AilaPreciseFpOptions"
    "aila_add_gpu_test must link AilaPreciseFpOptions for non-PCH GPU reference tests")
aila_assert_matches("${TEST_HELPERS_CONTENT}" "AilaSyclKernelOptions"
    "aila_add_gpu_test must link AilaSyclKernelOptions for PCH GPU kernel targets")
aila_extract_target_links(inf_core_links AilaInferenceCore)
aila_assert_matches("${inf_core_links}" "AilaHostOptions"
    "AilaInferenceCore must link AilaHostOptions for precise floating point")
aila_assert_matches("${LIBRARIES_CONTENT}"
    "src/ops/qwen4_exp/Qwen4ExpCpuExpertOps\\.cpp PROPERTIES COMPILE_FLAGS \"/arch:AVX2\""
    "src/ops/qwen4_exp/Qwen4ExpCpuExpertOps.cpp must retain /arch:AVX2 on MSVC")
aila_assert_matches("${LIBRARIES_CONTENT}"
    "src/ops/qwen4_exp/Qwen4ExpCpuExpertOps\\.cpp PROPERTIES COMPILE_FLAGS \"-mavx2 -mfma\""
    "src/ops/qwen4_exp/Qwen4ExpCpuExpertOps.cpp must retain -mavx2 -mfma on Linux")

# 10. Verify no non-proxy target compiles owned sub-library src/ files directly.
# Strip out the two Windows /MT proxy targets (AilaShared under WIN32 and AilaLegacyTextSessionTests),
# then verify each owned file appears in add_library/add_executable/helper definitions at most once
# (and exactly once for directly defined sub-libraries).
string(REGEX REPLACE
    "add_library\\(AilaShared SHARED[ \t\r\n]+src/proxy/[^)]*\\)"
    "/*WIN32_PROXY_AILA_SHARED*/"
    NON_PROXY_CMAKE "${LIBRARIES_CONTENT}\n${TESTS_CONTENT}")
string(REGEX REPLACE
    "aila_add_host_test\\(AilaLegacyTextSessionTests[^)]*\\)"
    "/*WIN32_PROXY_LEGACY_SESSION_TESTS*/"
    NON_PROXY_CMAKE "${NON_PROXY_CMAKE}")

string(REGEX MATCHALL "(add_library|add_executable|aila_add_host_test|aila_add_gpu_test)\\([^)]*\\)" TARGET_DEFS "${NON_PROXY_CMAKE}")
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
    src/core/pipeline/StageChannel.cpp
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
    src/models/speculative/DFlash2DraftModel.cpp
    src/api/aila_api.cpp)
    string(REPLACE "." "\\." owned_regex "${owned_src}")
    string(REGEX MATCHALL "${owned_regex}" hits "${ALL_TARGET_DEFS}")
    list(LENGTH hits hit_count)
    if(NOT hit_count EQUAL 1)
        aila_fail("Owned file '${owned_src}' must appear in exactly 1 non-proxy target definition, found ${hit_count}")
    endif()
endforeach()

foreach(factory_owned_src IN ITEMS
    src/ipc/IpcProtocol.cpp
    src/ipc/Win32Pipe.cpp
    src/runtime/RuntimeDirectory.cpp
    src/runtime/ChildEnvironment.cpp
    src/runtime/WorkerProcess.cpp
    src/runtime/V1MediaRpc.cpp)
    string(REPLACE "." "\\." owned_regex "${factory_owned_src}")
    string(REGEX MATCHALL "${owned_regex}" hits "${ALL_TARGET_DEFS}")
    list(LENGTH hits hit_count)
    if(NOT hit_count EQUAL 0)
        aila_fail("Factory-owned file '${factory_owned_src}' must not be compiled directly outside AilaHostTargets.cmake, found ${hit_count}")
    endif()
endforeach()

# 11. Verify standalone server target layering and link boundaries in tools/server/CMakeLists.txt.
string(REGEX REPLACE "#[^\n]*" "" SERVER_NO_COMMENTS "${SERVER_CONTENT}")

aila_assert_not_matches("${SERVER_NO_COMMENTS}" "AilaServerChat([^A-Za-z0-9_]|$)"
    "tools/server/CMakeLists.txt must not reference the legacy fused AilaServerChat target")

aila_extract_target_block(server_trace_profile_def "${SERVER_NO_COMMENTS}"
    "add_library\\([ \t\r\n]*AilaServerTraceProfile[ \t\r\n]+[^)]*\\)" AilaServerTraceProfile)
aila_assert_matches("${server_trace_profile_def}" "src/base/Profiling\\.cpp"
    "AilaServerTraceProfile must own src/base/Profiling.cpp")
string(REGEX MATCHALL "target_link_libraries\\([ \t\r\n]*AilaServerTraceProfile[ \t\r\n]+[^)]*\\)"
    server_trace_profile_links_list "${SERVER_NO_COMMENTS}")
string(JOIN "\n" server_trace_profile_links ${server_trace_profile_links_list})
aila_assert_not_matches("${server_trace_profile_links}" "AilaServerClient"
    "AilaServerTraceProfile must not link AilaServerClient")
aila_assert_not_matches("${server_trace_profile_links}" "AilaServerChatCodec"
    "AilaServerTraceProfile must not link AilaServerChatCodec")
aila_assert_not_matches("${server_trace_profile_links}" "JsonCpp"
    "AilaServerTraceProfile must not link JsonCpp")

aila_extract_target_block(server_chat_jinja_def "${SERVER_NO_COMMENTS}"
    "aila_define_chat_target\\([^)]*TARGET_NAME[ \t\r\n]+AilaServerChatJinja[^)]*\\)" AilaServerChatJinja)
aila_assert_not_matches("${server_chat_jinja_def}" "EXTRA_SOURCES"
    "AilaServerChatJinja must not pass EXTRA_SOURCES")
aila_assert_matches("${server_chat_jinja_def}" "LINK_LIBRARIES[ \t\r\n]+AilaServerSimdjson"
    "AilaServerChatJinja must link AilaServerSimdjson")
aila_assert_not_matches("${server_chat_jinja_def}" "AilaServerClient"
    "AilaServerChatJinja must not link AilaServerClient")
aila_assert_not_matches("${server_chat_jinja_def}" "JsonCpp"
    "AilaServerChatJinja must not link JsonCpp")
string(REGEX MATCHALL "target_link_libraries\\([ \t\r\n]*AilaServerChatJinja[ \t\r\n]+[^)]*\\)"
    server_chat_jinja_extra_links_list "${SERVER_NO_COMMENTS}")
string(JOIN "\n" server_chat_jinja_extra_links ${server_chat_jinja_extra_links_list})
aila_assert_not_matches("${server_chat_jinja_extra_links}" "AilaServerClient"
    "AilaServerChatJinja must not link AilaServerClient via target_link_libraries")
aila_assert_not_matches("${server_chat_jinja_extra_links}" "JsonCpp"
    "AilaServerChatJinja must not link JsonCpp via target_link_libraries")

aila_extract_target_block(server_chat_codec_def "${SERVER_NO_COMMENTS}"
    "add_library\\([ \t\r\n]*AilaServerChatCodec[ \t\r\n]+[^)]*\\)" AilaServerChatCodec)
foreach(codec_src IN ITEMS
    src/server/ServerJson.cpp
    src/server/ChatCodec.cpp
    src/server/ChatRequestParser.cpp
    src/server/ChatOutputStream.cpp
    src/utils/Tokenizer.cpp)
    string(REPLACE "." "\\." codec_src_regex "${codec_src}")
    aila_assert_matches("${server_chat_codec_def}" "${codec_src_regex}"
        "AilaServerChatCodec must own ${codec_src}")
endforeach()
aila_extract_target_block(server_chat_codec_links "${SERVER_NO_COMMENTS}"
    "target_link_libraries\\([ \t\r\n]*AilaServerChatCodec[ \t\r\n]+[^)]*\\)" AilaServerChatCodec)
foreach(codec_dep IN ITEMS
    AilaServerChatJinja
    AilaServerTraceProfile
    AilaServerClient
    JsonCpp::JsonCpp
    AilaServerBuildOptions)
    aila_assert_matches("${server_chat_codec_links}" "${codec_dep}"
        "AilaServerChatCodec must link ${codec_dep}")
endforeach()

aila_extract_target_block(server_portable_tests_def "${SERVER_NO_COMMENTS}"
    "aila_define_portable_host_tests\\([^)]*\\)" aila_define_portable_host_tests)
aila_assert_matches("${server_portable_tests_def}" "CHAT_TARGET[ \t\r\n]+AilaServerChatJinja([^A-Za-z0-9_]|$)"
    "tools/server/CMakeLists.txt aila_define_portable_host_tests() must pass CHAT_TARGET AilaServerChatJinja")

aila_extract_target_block(server_fake_worker_def "${SERVER_NO_COMMENTS}"
    "aila_define_fake_inference_worker_target\\([^)]*TARGET_NAME[ \t\r\n]+AilaFakeInferenceWorker[^)]*\\)" AilaFakeInferenceWorker)
aila_assert_matches("${server_fake_worker_def}" "EXTRA_LINK_LIBRARIES[ \t\r\n]+AilaServerTraceProfile([^A-Za-z0-9_]|$)"
    "AilaFakeInferenceWorker must link AilaServerTraceProfile via EXTRA_LINK_LIBRARIES")
aila_assert_not_matches("${server_fake_worker_def}" "AilaServerChat([^A-Za-z0-9_]|$)"
    "AilaFakeInferenceWorker must not link AilaServerChat")
aila_assert_not_matches("${server_fake_worker_def}" "AilaServerChatCodec"
    "AilaFakeInferenceWorker must not link AilaServerChatCodec")
aila_assert_not_matches("${server_fake_worker_def}" "AilaServerClient"
    "AilaFakeInferenceWorker must not link AilaServerClient")
aila_assert_not_matches("${server_fake_worker_def}" "JsonCpp"
    "AilaFakeInferenceWorker must not link JsonCpp")
string(REGEX MATCHALL "target_link_libraries\\([ \t\r\n]*AilaFakeInferenceWorker[ \t\r\n]+[^)]*\\)"
    server_fake_worker_extra_links_list "${SERVER_NO_COMMENTS}")
string(JOIN "\n" server_fake_worker_extra_links ${server_fake_worker_extra_links_list})
aila_assert_not_matches("${server_fake_worker_extra_links}" "AilaServerChat([^A-Za-z0-9_]|$)"
    "AilaFakeInferenceWorker must not link AilaServerChat via target_link_libraries")
aila_assert_not_matches("${server_fake_worker_extra_links}" "AilaServerChatCodec"
    "AilaFakeInferenceWorker must not link AilaServerChatCodec via target_link_libraries")
aila_assert_not_matches("${server_fake_worker_extra_links}" "AilaServerClient"
    "AilaFakeInferenceWorker must not link AilaServerClient via target_link_libraries")
aila_assert_not_matches("${server_fake_worker_extra_links}" "JsonCpp"
    "AilaFakeInferenceWorker must not link JsonCpp via target_link_libraries")

message(STATUS "LayeredSublibsTopologyTests PASS")
