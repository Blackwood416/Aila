cmake_minimum_required(VERSION 3.24)

# Keep this a separate host-only project: the repository's top-level project
# selects the oneAPI compiler and owns the independently built Worker.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL" CACHE STRING "Server CRT linkage")
project(AilaServer LANGUAGES CXX)

if(WIN32)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        message(FATAL_ERROR "AilaServer requires ordinary Windows MSVC (cl.exe).")
    endif()
    if(NOT CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreadedDLL")
        message(FATAL_ERROR "The pinned server dependencies require /MD.")
    endif()
elseif(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "AilaServer supports Windows (MSVC) and Linux (GCC/Clang).")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "AilaServer requires a 64-bit toolchain.")
endif()

function(aila_detect_msvc_include_prefix)
    # Some MSVC installations emit UTF-8 even when CMake's ENCODING AUTO
    # selects the ANSI code page. Ninja compares raw bytes, so do not decode
    # the compiler's localized /showIncludes prefix or assume VSLANG works.
    set(probe_dir "${CMAKE_BINARY_DIR}/CMakeFiles/AilaShowIncludes")
    file(MAKE_DIRECTORY "${probe_dir}")
    file(WRITE "${probe_dir}/aila_server_include_probe.hpp" "#pragma once\n")
    file(WRITE "${probe_dir}/aila_server_include_probe.cpp"
        "#include \"aila_server_include_probe.hpp\"\nint aila_server_include_probe() { return 0; }\n")
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" /nologo /TP /c /std:c++17 /MD /utf-8
            /showIncludes /Foaila_server_include_probe.obj aila_server_include_probe.cpp
        WORKING_DIRECTORY "${probe_dir}"
        OUTPUT_VARIABLE probe_stdout
        ERROR_VARIABLE probe_stderr
        RESULT_VARIABLE probe_result
        TIMEOUT 20
        ENCODING NONE)
    file(WRITE "${probe_dir}/stdout.bin" "${probe_stdout}")
    file(WRITE "${probe_dir}/stderr.bin" "${probe_stderr}")
    if(NOT probe_result STREQUAL "0")
        message(FATAL_ERROR "MSVC /showIncludes probe failed (${probe_result}); see ${probe_dir}.")
    endif()
    # Match only our known header, with a drive-qualified or UNC path. Keep
    # the exact prefix whitespace, including the first include-depth indent.
    if(NOT "${probe_stdout}" MATCHES "(^|\n)([^\r\n]*[ \t])(([A-Za-z]:[/\\\\]|\\\\\\\\)[^\r\n]*aila_server_include_probe\\.hpp)\r?(\n|$)")
        message(FATAL_ERROR "Cannot identify MSVC /showIncludes output; see ${probe_dir}/stdout.bin.")
    endif()
    set(probe_prefix "${CMAKE_MATCH_2}")
    string(SHA256 probe_hash "${probe_prefix}")
    file(WRITE "${probe_dir}/prefix.bin" "${probe_prefix}")
    # CMake 4.x Ninja generator requires CMAKE_CL_SHOWINCLUDES_PREFIX to be valid UTF-8
    # (non-UTF-8 MBCS bytes such as CP936 cause CMakeFiles/rules.ninja to be omitted).
    file(READ "${probe_dir}/prefix.bin" probe_hex HEX)
    string(TOLOWER "${probe_hex}" probe_hex)
    if(NOT probe_hex MATCHES "^([0-7][0-9a-f]|(c[2-9a-f]|d[0-9a-f])[89ab][0-9a-f]|e[0-9a-f][89ab][0-9a-f][89ab][0-9a-f]|f[0-4][89ab][0-9a-f][89ab][0-9a-f][89ab][0-9a-f])*$")
        message(FATAL_ERROR
            "MSVC /showIncludes emitted non-UTF-8 bytes (${probe_hex}) under the active console code page. "
            "Run 'chcp 65001' before manual cmake/ninja commands, or build via tools/server/build.ps1.")
    endif()
    file(WRITE "${probe_dir}/prefix.sha256" "${probe_hash}\n")
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "${probe_prefix}" PARENT_SCOPE)
    set(CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "${probe_prefix}" PARENT_SCOPE)
    set(AILA_SERVER_MSVC_DEPS_PREFIX_SHA256 "${probe_hash}" PARENT_SCOPE)
    message(STATUS "MSVC /showIncludes raw prefix SHA256: ${probe_hash}")
endfunction()

if(MSVC AND CMAKE_GENERATOR MATCHES "^Ninja")
    aila_detect_msvc_include_prefix()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Release" CACHE STRING "Server configurations" FORCE)
elseif(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Server configuration" FORCE)
elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR "The pinned server dependencies support Release builds only.")
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

get_filename_component(AILA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
file(READ "${AILA_REPO_ROOT}/VERSION.txt" AILA_VERSION_RAW)
string(STRIP "${AILA_VERSION_RAW}" AILA_PUBLIC_API_VERSION)
if(NOT AILA_PUBLIC_API_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "Invalid VERSION.txt file contents: '${AILA_PUBLIC_API_VERSION}'")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${AILA_REPO_ROOT}/VERSION.txt")
string(REPLACE "." "\\." AILA_VERSION_REGEX "${AILA_PUBLIC_API_VERSION}")

set(AILA_WORKER_BUILD_ID "" CACHE STRING "Exact build identity of the external Worker")
if(NOT AILA_WORKER_BUILD_ID MATCHES "^aila-${AILA_VERSION_REGEX}-abi1-([0-9a-f]+)$")
    message(FATAL_ERROR "AILA_WORKER_BUILD_ID must match aila-${AILA_PUBLIC_API_VERSION}-abi1-<40-hex-commit>.")
endif()
string(LENGTH "${CMAKE_MATCH_1}" AILA_WORKER_COMMIT_LENGTH)
if(NOT AILA_WORKER_COMMIT_LENGTH EQUAL 40)
    message(FATAL_ERROR "AILA_WORKER_BUILD_ID must contain the full 40-character Worker commit.")
endif()

set(AILA_FAKE_WORKER_PATH "" CACHE FILEPATH "External AilaFakeInferenceWorker.exe for pipe tests")
if(WIN32)
if(NOT IS_ABSOLUTE "${AILA_FAKE_WORKER_PATH}" OR
   NOT EXISTS "${AILA_FAKE_WORKER_PATH}" OR IS_DIRECTORY "${AILA_FAKE_WORKER_PATH}")
    message(FATAL_ERROR "AILA_FAKE_WORKER_PATH must name an existing absolute Worker executable.")
endif()
if(AILA_FAKE_WORKER_PATH MATCHES "[\";\r\n]")
    message(FATAL_ERROR "AILA_FAKE_WORKER_PATH cannot contain quotes, semicolons or line breaks.")
endif()
file(TO_CMAKE_PATH "${AILA_FAKE_WORKER_PATH}" AILA_FAKE_WORKER_PATH)
endif()
find_package(Threads REQUIRED)
if(NOT WIN32)
    # Linux: system JsonCpp/zlib/libuuid, pinned and patched Drogon/Trantor
    # from tools/server/dependencies-linux.sh.
    find_package(Trantor 1.5.24 EXACT CONFIG REQUIRED)
    find_package(Drogon 1.9.11 EXACT CONFIG REQUIRED)
    add_library(AilaServerJsonCpp INTERFACE)
    target_link_libraries(AilaServerJsonCpp INTERFACE Jsoncpp_lib)
    add_library(JsonCpp::JsonCpp ALIAS AilaServerJsonCpp)
else()
find_package(jsoncpp 1.9.6 EXACT CONFIG REQUIRED)
find_package(ZLIB 1.3.1 EXACT REQUIRED)
find_package(Trantor 1.5.24 EXACT CONFIG REQUIRED)
find_package(Drogon 1.9.11 EXACT CONFIG REQUIRED)
# JsonCpp's namespace target is an imported interface, not a static-library
# alias. Check its concrete target as well as the public forwarding interface.
if(NOT TARGET JsonCpp::JsonCpp)
    message(FATAL_ERROR "Missing pinned dependency target: JsonCpp::JsonCpp")
endif()
get_target_property(jsoncpp_link JsonCpp::JsonCpp INTERFACE_LINK_LIBRARIES)
if(NOT jsoncpp_link STREQUAL "jsoncpp_static")
    message(FATAL_ERROR "JsonCpp::JsonCpp must forward to the pinned jsoncpp_static target.")
endif()
foreach(dependency IN ITEMS jsoncpp_static Trantor::Trantor Drogon::Drogon)
    if(NOT TARGET ${dependency})
        message(FATAL_ERROR "Missing pinned dependency target: ${dependency}")
    endif()
    get_target_property(dependency_type ${dependency} TYPE)
    if(NOT dependency_type STREQUAL "STATIC_LIBRARY")
        message(FATAL_ERROR "The server requires static ${dependency} with the /MD runtime.")
    endif()
endforeach()
endif()

add_library(AilaServerBuildOptions INTERFACE)
target_compile_features(AilaServerBuildOptions INTERFACE cxx_std_17)
if(MSVC)
target_compile_definitions(AilaServerBuildOptions INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(AilaServerBuildOptions INTERFACE /W4 /utf-8 /EHsc /fp:precise /bigobj)
else()
target_compile_options(AilaServerBuildOptions INTERFACE -Wall -Wextra -fno-fast-math)
endif()
if(DEFINED AILA_SERVER_MSVC_DEPS_PREFIX_SHA256)
    # Ninja does not include msvc_deps_prefix in its command hash. Changing a
    # bad prefix alone leaves existing zero-dependency objects "up to date".
    # Put the measured prefix in each command's identity to rebuild those
    # objects once, and again if the compiler's output locale ever changes.
    target_compile_definitions(AilaServerBuildOptions INTERFACE
        AILA_SERVER_MSVC_DEPS_PREFIX_SHA256="${AILA_SERVER_MSVC_DEPS_PREFIX_SHA256}")
endif()

include("${AILA_REPO_ROOT}/cmake/AilaHostTargets.cmake")

aila_define_simdjson_target(
    REPO_ROOT "${AILA_REPO_ROOT}"
    TARGET_NAME AilaServerSimdjson
    OPTIONS_TARGET AilaServerBuildOptions
    OPTIONS_VISIBILITY PUBLIC
)

aila_define_ipc_protocol_target(
    REPO_ROOT "${AILA_REPO_ROOT}"
    TARGET_NAME AilaServerProtocol
    SIMDJSON_TARGET AilaServerSimdjson
    OPTIONS_TARGET AilaServerBuildOptions
    OPTIONS_VISIBILITY PUBLIC
)

aila_define_inference_client_target(
    REPO_ROOT "${AILA_REPO_ROOT}"
    TARGET_NAME AilaServerClient
    PROTOCOL_TARGET AilaServerProtocol
    OPTIONS_TARGET AilaServerBuildOptions
    OPTIONS_VISIBILITY PUBLIC
)

add_library(AilaServerTraceProfile STATIC
    "${AILA_REPO_ROOT}/src/base/Profiling.cpp")
target_include_directories(AilaServerTraceProfile PUBLIC
    "${AILA_REPO_ROOT}/include"
    "${AILA_REPO_ROOT}/src")
target_link_libraries(AilaServerTraceProfile PUBLIC AilaServerBuildOptions Threads::Threads)

aila_define_chat_target(
    REPO_ROOT "${AILA_REPO_ROOT}"
    TARGET_NAME AilaServerChatJinja
    LINK_LIBRARIES AilaServerSimdjson
    OPTIONS_TARGET AilaServerBuildOptions
    OPTIONS_VISIBILITY PUBLIC
)

add_library(AilaServerChatCodec STATIC
    "${AILA_REPO_ROOT}/src/server/ServerJson.cpp"
    "${AILA_REPO_ROOT}/src/server/ChatCodec.cpp"
    "${AILA_REPO_ROOT}/src/server/ChatRequestParser.cpp"
    "${AILA_REPO_ROOT}/src/server/ChatOutputStream.cpp"
    "${AILA_REPO_ROOT}/src/utils/Tokenizer.cpp")
target_link_libraries(AilaServerChatCodec PUBLIC
    AilaServerChatJinja
    AilaServerTraceProfile
    AilaServerClient
    JsonCpp::JsonCpp
    AilaServerBuildOptions)
if(WIN32)
    target_link_libraries(AilaServerChatCodec PRIVATE bcrypt)
else()
    find_package(OpenSSL COMPONENTS Crypto QUIET)
    if(TARGET OpenSSL::Crypto)
        target_link_libraries(AilaServerChatCodec PRIVATE OpenSSL::Crypto)
        target_compile_definitions(AilaServerChatCodec PRIVATE AILA_HAS_OPENSSL_SHA256=1)
        message(STATUS "AilaServerChatCodec SHA-256 backend: OpenSSL::Crypto")
    else()
        # Official build scripts may set -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON to keep
        # Drogon/Trantor TLS disabled; still locate libcrypto directly for EVP SHA-256.
        find_path(AILA_CRYPTO_INCLUDE_DIR NAMES openssl/evp.h)
        find_library(AILA_CRYPTO_LIBRARY NAMES crypto)
        if(AILA_CRYPTO_INCLUDE_DIR AND AILA_CRYPTO_LIBRARY)
            target_include_directories(AilaServerChatCodec PRIVATE "${AILA_CRYPTO_INCLUDE_DIR}")
            target_link_libraries(AilaServerChatCodec PRIVATE "${AILA_CRYPTO_LIBRARY}")
            target_compile_definitions(AilaServerChatCodec PRIVATE AILA_HAS_OPENSSL_SHA256=1)
            message(STATUS "AilaServerChatCodec SHA-256 backend: libcrypto (${AILA_CRYPTO_LIBRARY})")
        else()
            message(STATUS "AilaServerChatCodec SHA-256 backend: scalar fallback")
        endif()
    endif()
endif()

set(AILA_WEBUI_INPUT_DIR "${AILA_REPO_ROOT}/src/server/webui")
set(AILA_WEBUI_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GLOB AILA_WEBUI_KATEX_FONTS CONFIGURE_DEPENDS "${AILA_WEBUI_INPUT_DIR}/vendor/katex/fonts/*.woff2")
set(AILA_WEBUI_ASSETS
    "${AILA_WEBUI_INPUT_DIR}/index.html"
    "${AILA_WEBUI_INPUT_DIR}/app.css"
    "${AILA_WEBUI_INPUT_DIR}/i18n.js"
    "${AILA_WEBUI_INPUT_DIR}/markdown.js"
    "${AILA_WEBUI_INPUT_DIR}/extras.js"
    "${AILA_WEBUI_INPUT_DIR}/monitor.js"
    "${AILA_WEBUI_INPUT_DIR}/app.js"
    "${AILA_WEBUI_INPUT_DIR}/vendor/katex/katex.min.css"
    "${AILA_WEBUI_INPUT_DIR}/vendor/katex/katex.min.js"
    ${AILA_WEBUI_KATEX_FONTS}
    "${AILA_REPO_ROOT}/assets/logo.svg"
    "${AILA_REPO_ROOT}/assets/banner.svg")
set(AILA_WEBUI_GENERATED_HPP "${AILA_WEBUI_OUTPUT_DIR}/WebUiAssets.hpp")
set(AILA_WEBUI_GENERATED_CPP "${AILA_WEBUI_OUTPUT_DIR}/WebUiAssets.cpp")

add_custom_command(
    OUTPUT "${AILA_WEBUI_GENERATED_HPP}" "${AILA_WEBUI_GENERATED_CPP}"
    COMMAND "${CMAKE_COMMAND}"
        "-DINPUT_DIR=${AILA_WEBUI_INPUT_DIR}"
        "-DOUTPUT_DIR=${AILA_WEBUI_OUTPUT_DIR}"
        "-DLOGO_PATH=${AILA_REPO_ROOT}/assets/logo.svg"
        "-DBANNER_PATH=${AILA_REPO_ROOT}/assets/banner.svg"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/EmbedWebUi.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/EmbedWebUi.cmake" ${AILA_WEBUI_ASSETS}
    COMMENT "Embedding offline WebUI assets into AilaServer"
    VERBATIM)

add_library(AilaServerCore STATIC
    "${AILA_REPO_ROOT}/src/server/ServerConfig.cpp"
    "${AILA_REPO_ROOT}/src/server/ServerSecurityPolicy.cpp"
    "${AILA_REPO_ROOT}/src/server/ServerConfigStore.cpp"
    "${AILA_REPO_ROOT}/src/server/ServerCliResolver.cpp"
    "${AILA_REPO_ROOT}/src/server/ServerLog.cpp"
    "${AILA_REPO_ROOT}/src/server/ServerTelemetryCollector.cpp"
    "${AILA_REPO_ROOT}/src/server/WorkerPool.cpp"
    "${AILA_REPO_ROOT}/src/server/SessionStateStore.cpp"
    "${AILA_REPO_ROOT}/src/server/RuntimeLifecycleController.cpp"
    "${AILA_REPO_ROOT}/src/server/ModelWeightPrefetcher.cpp"
    "${AILA_REPO_ROOT}/src/server/RequestRunner.cpp"
    "${AILA_REPO_ROOT}/src/server/HttpRouteRegistry.cpp"
    "${AILA_REPO_ROOT}/src/server/SystemTelemetry.cpp"
    "${AILA_REPO_ROOT}/src/server/MediaWorkerClient.cpp"
    "${AILA_REPO_ROOT}/src/server/MediaJobTracker.cpp"
    "${AILA_REPO_ROOT}/src/server/HttpMediaParsers.cpp"
    "${AILA_REPO_ROOT}/src/server/EnvCatalog.cpp"
    "${AILA_REPO_ROOT}/src/utils/ModelSpec.cpp")
target_link_libraries(AilaServerCore PUBLIC AilaServerChatCodec Drogon::Drogon)

add_executable(AilaServer
    "${AILA_REPO_ROOT}/src/server/ServerMain.cpp"
    "${AILA_REPO_ROOT}/src/server/HttpServer.cpp"
    "${AILA_WEBUI_GENERATED_HPP}"
    "${AILA_WEBUI_GENERATED_CPP}")
target_include_directories(AilaServer PRIVATE "${AILA_WEBUI_OUTPUT_DIR}")
target_compile_definitions(AilaServer PRIVATE AILA_WORKER_BUILD_ID="${AILA_WORKER_BUILD_ID}")
target_link_libraries(AilaServer PRIVATE AilaServerCore AilaServerTui)

enable_testing()
aila_define_portable_host_tests(
    REPO_ROOT "${AILA_REPO_ROOT}"
    OPTIONS_TARGET AilaServerBuildOptions
    CHAT_TARGET AilaServerChatJinja
    PROTOCOL_TARGET AilaServerProtocol
)
if(WIN32)
# Exercises the pinned Windows Trantor poller.
add_executable(AilaServerChannelTests "${AILA_REPO_ROOT}/tests/server/ChannelTests.cpp")
target_link_libraries(AilaServerChannelTests PRIVATE AilaServerBuildOptions Trantor::Trantor)
add_test(NAME AilaServerChannelTests COMMAND AilaServerChannelTests)
set_tests_properties(AilaServerChannelTests PROPERTIES LABELS "cpu;server;transport" TIMEOUT 30)
endif()

add_executable(AilaServerChatTests "${AILA_REPO_ROOT}/tests/server/ChatCodecTests.cpp")
target_link_libraries(AilaServerChatTests PRIVATE AilaServerChatCodec)
add_test(NAME AilaServerChatTests COMMAND AilaServerChatTests)
set_tests_properties(AilaServerChatTests PROPERTIES LABELS "cpu;server;chat" TIMEOUT 60)

add_executable(AilaServerClientTests "${AILA_REPO_ROOT}/tests/runtime/InferenceClientTests.cpp")
target_link_libraries(AilaServerClientTests PRIVATE AilaServerClient)
add_test(NAME AilaServerClientTests COMMAND AilaServerClientTests)
set_tests_properties(AilaServerClientTests PROPERTIES LABELS "cpu;server;ipc" TIMEOUT 90)

add_executable(AilaServerPipeTests "${AILA_REPO_ROOT}/tests/runtime/InferencePipeTests.cpp")
target_compile_definitions(AilaServerPipeTests PRIVATE
    AILA_BUILD_ID="${AILA_WORKER_BUILD_ID}")
if(WIN32)
    target_compile_definitions(AilaServerPipeTests PRIVATE
        AILA_FAKE_INFERENCE_WORKER_PATH="${AILA_FAKE_WORKER_PATH}")
else()
    target_compile_definitions(AilaServerPipeTests PRIVATE
        AILA_FAKE_INFERENCE_WORKER_PATH="$<TARGET_FILE:AilaFakeInferenceWorker>")
endif()
target_link_libraries(AilaServerPipeTests PRIVATE AilaServerClient)
add_test(NAME AilaServerPipeTests COMMAND AilaServerPipeTests)
set_tests_properties(AilaServerPipeTests PROPERTIES LABELS "cpu;server;ipc" TIMEOUT 90)

add_executable(AilaServerV4Tests "${AILA_REPO_ROOT}/tests/server/ServerV4Tests.cpp")
target_link_libraries(AilaServerV4Tests PRIVATE AilaServerCore)
add_test(NAME AilaServerV4Tests COMMAND AilaServerV4Tests)
set_tests_properties(AilaServerV4Tests PROPERTIES LABELS "cpu;server;v4" TIMEOUT 30)

add_executable(AilaMediaJobTrackerTests "${AILA_REPO_ROOT}/tests/server/MediaJobTrackerTests.cpp")
target_include_directories(AilaMediaJobTrackerTests PRIVATE "${AILA_REPO_ROOT}/src")
target_link_libraries(AilaMediaJobTrackerTests PRIVATE AilaServerCore)
add_test(NAME AilaMediaJobTrackerTests COMMAND AilaMediaJobTrackerTests)
set_tests_properties(AilaMediaJobTrackerTests PROPERTIES LABELS "cpu;server" TIMEOUT 30)

add_library(AilaServerTui STATIC
    "${AILA_REPO_ROOT}/src/server/TuiDashboard.cpp"
    "${AILA_REPO_ROOT}/src/server/TuiPrimitives.cpp"
    "${AILA_REPO_ROOT}/src/server/TuiRenderers.cpp"
    "${AILA_REPO_ROOT}/src/server/TuiSnapshotModel.cpp"
    "${AILA_REPO_ROOT}/src/server/TuiAppLoop.cpp"
    "${AILA_REPO_ROOT}/src/server/TuiHttpClient.cpp")
target_include_directories(AilaServerTui PUBLIC "${AILA_REPO_ROOT}/src")
target_link_libraries(AilaServerTui PUBLIC AilaServerBuildOptions JsonCpp::JsonCpp Threads::Threads)
if(WIN32)
    target_link_libraries(AilaServerTui PUBLIC ws2_32)
endif()

add_executable(AilaTuiPreview "${AILA_REPO_ROOT}/tools/server/TuiPreviewMain.cpp")
target_link_libraries(AilaTuiPreview PRIVATE AilaServerTui)

add_executable(AilaTuiDashboardTests "${AILA_REPO_ROOT}/tests/server/TuiDashboardTests.cpp")
target_link_libraries(AilaTuiDashboardTests PRIVATE AilaServerTui)
add_test(NAME AilaTuiDashboardTests COMMAND AilaTuiDashboardTests)
set_tests_properties(AilaTuiDashboardTests PROPERTIES LABELS "cpu;server;tui" TIMEOUT 30)

if(NOT WIN32)
    # Host-only fake inference Worker: exercises the POSIX pipe transport and
    # the whole HTTP stack without a GPU. Its identity matches the real Worker.
    aila_define_inference_worker_core_target(
        REPO_ROOT "${AILA_REPO_ROOT}"
        TARGET_NAME AilaServerWorkerCore
        PROTOCOL_TARGET AilaServerProtocol
        OPTIONS_TARGET AilaServerBuildOptions
        OPTIONS_VISIBILITY PUBLIC
    )
    aila_define_fake_inference_worker_target(
        REPO_ROOT "${AILA_REPO_ROOT}"
        TARGET_NAME AilaFakeInferenceWorker
        WORKER_CORE_TARGET AilaServerWorkerCore
        EXTRA_LINK_LIBRARIES AilaServerTraceProfile
        BUILD_ID "${AILA_WORKER_BUILD_ID}"
        OPTIONS_TARGET AilaServerBuildOptions
    )
    add_dependencies(AilaServerPipeTests AilaFakeInferenceWorker)
endif()

message(STATUS "AilaServer external Worker identity: ${AILA_WORKER_BUILD_ID}")
message(STATUS "AilaServer fake Worker: ${AILA_FAKE_WORKER_PATH}")
