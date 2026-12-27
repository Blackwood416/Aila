include_guard(GLOBAL)

# ============================================================
# Toolchain-neutral host target factories shared by both root
# CMakeLists.txt (IntelLLVM) and tools/server/CMakeLists.txt
# (MSVC / GCC / Clang).
# ============================================================

set(AILA_HOST_SIMDJSON_SOURCES
    third_party/simdjson/simdjson.cpp
)

set(AILA_HOST_IPC_TRANSPORT_SOURCES
    src/ipc/IpcProtocol.cpp
    src/ipc/Win32Pipe.cpp
)

set(AILA_HOST_INFERENCE_PROTOCOL_SOURCES
    src/ipc/InferenceProtocol.cpp
    src/ipc/SharedMemorySegment.cpp
)

set(AILA_HOST_RUNTIME_SOURCES
    src/runtime/RuntimeDirectory.cpp
    src/runtime/ChildEnvironment.cpp
    src/runtime/WorkerProcess.cpp
    src/runtime/V1MediaRpc.cpp
)

set(AILA_HOST_INFERENCE_CLIENT_SOURCES
    src/runtime/InferenceClient.cpp
    src/runtime/InferencePipeTransport.cpp
)

set(AILA_HOST_WORKER_CORE_SOURCES
    src/worker/InferenceWorker.cpp
)

set(AILA_HOST_INFERENCE_CORE_SOURCES
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
)

set(AILA_HOST_CHAT_SOURCES
    src/chat/AssistantOutputParser.cpp
    src/chat/BuiltinTemplates.cpp
    src/chat/ChatFormatter.cpp
    src/chat/ChatJson.cpp
    src/chat/ChatStreamJson.cpp
    src/chat/ChatSessionState.cpp
    src/chat/ChatTemplateEngine.cpp
    src/chat/StructuredStreamParser.cpp
    src/chat/ToolPolicy.cpp
)

set(AILA_HOST_JINJA_SOURCES
    src/templates/jinja/lexer.cpp
    src/templates/jinja/parser.cpp
    src/templates/jinja/runtime.cpp
    src/templates/jinja/jinja_string.cpp
    src/templates/jinja/jinja_unicode.cpp
    src/templates/jinja/value.cpp
)

set(AILA_HOST_FAKE_WORKER_SOURCES
    tests/runtime/FakeInferenceWorkerMain.cpp
    src/worker/InferenceWorkerMain.cpp
)

function(_aila_prefix_sources out_var repo_root)
    set(prefixed)
    foreach(rel_src IN LISTS ARGN)
        if(IS_ABSOLUTE "${rel_src}")
            list(APPEND prefixed "${rel_src}")
        else()
            list(APPEND prefixed "${repo_root}/${rel_src}")
        endif()
    endforeach()
    set(${out_var} "${prefixed}" PARENT_SCOPE)
endfunction()

function(aila_define_simdjson_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;OPTIONS_TARGET;OPTIONS_VISIBILITY"
        ""
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_simdjson_target requires REPO_ROOT, TARGET_NAME, and OPTIONS_TARGET.")
    endif()
    if(NOT ARG_OPTIONS_VISIBILITY)
        set(ARG_OPTIONS_VISIBILITY PRIVATE)
    endif()

    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${AILA_HOST_SIMDJSON_SOURCES})
    add_library("${ARG_TARGET_NAME}" STATIC ${sources})
    target_include_directories("${ARG_TARGET_NAME}" SYSTEM PUBLIC "${ARG_REPO_ROOT}/third_party/simdjson")
    target_link_libraries("${ARG_TARGET_NAME}" ${ARG_OPTIONS_VISIBILITY} "${ARG_OPTIONS_TARGET}")
endfunction()

function(aila_define_ipc_transport_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;SIMDJSON_TARGET;OPTIONS_TARGET;OPTIONS_VISIBILITY"
        ""
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_SIMDJSON_TARGET OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_ipc_transport_target requires REPO_ROOT, TARGET_NAME, SIMDJSON_TARGET, and OPTIONS_TARGET.")
    endif()
    if(NOT ARG_OPTIONS_VISIBILITY)
        set(ARG_OPTIONS_VISIBILITY PRIVATE)
    endif()

    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${AILA_HOST_IPC_TRANSPORT_SOURCES})
    add_library("${ARG_TARGET_NAME}" STATIC ${sources})
    target_include_directories("${ARG_TARGET_NAME}" PUBLIC
        "${ARG_REPO_ROOT}/include"
        "${ARG_REPO_ROOT}/src"
    )
    target_link_libraries("${ARG_TARGET_NAME}" PUBLIC "${ARG_SIMDJSON_TARGET}" Threads::Threads)
    target_link_libraries("${ARG_TARGET_NAME}" ${ARG_OPTIONS_VISIBILITY} "${ARG_OPTIONS_TARGET}")
endfunction()

function(aila_define_host_runtime_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;IPC_TRANSPORT_TARGET;SIMDJSON_TARGET;OPTIONS_TARGET;OPTIONS_VISIBILITY"
        ""
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_IPC_TRANSPORT_TARGET OR NOT ARG_SIMDJSON_TARGET OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_host_runtime_target requires REPO_ROOT, TARGET_NAME, IPC_TRANSPORT_TARGET, SIMDJSON_TARGET, and OPTIONS_TARGET.")
    endif()
    if(NOT ARG_OPTIONS_VISIBILITY)
        set(ARG_OPTIONS_VISIBILITY PRIVATE)
    endif()

    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${AILA_HOST_RUNTIME_SOURCES})
    add_library("${ARG_TARGET_NAME}" STATIC ${sources})
    target_include_directories("${ARG_TARGET_NAME}" PUBLIC
        "${ARG_REPO_ROOT}/include"
        "${ARG_REPO_ROOT}/src"
    )
    target_link_libraries("${ARG_TARGET_NAME}" PUBLIC
        "${ARG_IPC_TRANSPORT_TARGET}"
        "${ARG_SIMDJSON_TARGET}"
        Threads::Threads
    )
    target_link_libraries("${ARG_TARGET_NAME}" ${ARG_OPTIONS_VISIBILITY} "${ARG_OPTIONS_TARGET}")
endfunction()

function(aila_define_ipc_protocol_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;OPTIONS_TARGET;OPTIONS_VISIBILITY;IPC_TRANSPORT_TARGET;SIMDJSON_TARGET"
        ""
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_ipc_protocol_target requires REPO_ROOT, TARGET_NAME, and OPTIONS_TARGET.")
    endif()
    if(NOT ARG_OPTIONS_VISIBILITY)
        set(ARG_OPTIONS_VISIBILITY PRIVATE)
    endif()

    set(rel_sources ${AILA_HOST_INFERENCE_PROTOCOL_SOURCES})
    if(NOT ARG_IPC_TRANSPORT_TARGET)
        if(NOT ARG_SIMDJSON_TARGET)
            message(FATAL_ERROR "aila_define_ipc_protocol_target requires IPC_TRANSPORT_TARGET or SIMDJSON_TARGET.")
        endif()
        list(PREPEND rel_sources ${AILA_HOST_IPC_TRANSPORT_SOURCES})
    endif()

    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${rel_sources})
    add_library("${ARG_TARGET_NAME}" STATIC ${sources})
    target_include_directories("${ARG_TARGET_NAME}" PUBLIC
        "${ARG_REPO_ROOT}/include"
        "${ARG_REPO_ROOT}/src"
    )
    if(ARG_IPC_TRANSPORT_TARGET)
        target_link_libraries("${ARG_TARGET_NAME}" PUBLIC "${ARG_IPC_TRANSPORT_TARGET}" Threads::Threads)
    else()
        target_link_libraries("${ARG_TARGET_NAME}" PUBLIC "${ARG_SIMDJSON_TARGET}" Threads::Threads)
    endif()
    target_link_libraries("${ARG_TARGET_NAME}" ${ARG_OPTIONS_VISIBILITY} "${ARG_OPTIONS_TARGET}")
    if(UNIX AND NOT APPLE)
        target_link_libraries("${ARG_TARGET_NAME}" PUBLIC rt)
    endif()
endfunction()

function(aila_define_inference_client_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;PROTOCOL_TARGET;OPTIONS_TARGET;OPTIONS_VISIBILITY;HOST_RUNTIME_TARGET"
        ""
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_PROTOCOL_TARGET OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_inference_client_target requires REPO_ROOT, TARGET_NAME, PROTOCOL_TARGET, and OPTIONS_TARGET.")
    endif()
    if(NOT ARG_OPTIONS_VISIBILITY)
        set(ARG_OPTIONS_VISIBILITY PRIVATE)
    endif()

    set(rel_sources ${AILA_HOST_INFERENCE_CLIENT_SOURCES})
    if(NOT ARG_HOST_RUNTIME_TARGET)
        # Reconciles root and server client source lists: always includes
        # RuntimeDirectory.cpp, ChildEnvironment.cpp, WorkerProcess.cpp, V1MediaRpc.cpp.
        list(APPEND rel_sources ${AILA_HOST_RUNTIME_SOURCES})
    endif()

    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${rel_sources})
    add_library("${ARG_TARGET_NAME}" STATIC ${sources})
    target_include_directories("${ARG_TARGET_NAME}" PUBLIC
        "${ARG_REPO_ROOT}/include"
        "${ARG_REPO_ROOT}/src"
    )
    target_link_libraries("${ARG_TARGET_NAME}" PUBLIC "${ARG_PROTOCOL_TARGET}" Threads::Threads)
    if(ARG_HOST_RUNTIME_TARGET)
        target_link_libraries("${ARG_TARGET_NAME}" PUBLIC "${ARG_HOST_RUNTIME_TARGET}")
    endif()
    target_link_libraries("${ARG_TARGET_NAME}" ${ARG_OPTIONS_VISIBILITY} "${ARG_OPTIONS_TARGET}")
endfunction()

function(aila_define_inference_worker_core_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;PROTOCOL_TARGET;OPTIONS_TARGET;OPTIONS_VISIBILITY"
        ""
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_PROTOCOL_TARGET OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_inference_worker_core_target requires REPO_ROOT, TARGET_NAME, PROTOCOL_TARGET, and OPTIONS_TARGET.")
    endif()
    if(NOT ARG_OPTIONS_VISIBILITY)
        set(ARG_OPTIONS_VISIBILITY PRIVATE)
    endif()

    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${AILA_HOST_WORKER_CORE_SOURCES})
    add_library("${ARG_TARGET_NAME}" STATIC ${sources})
    target_include_directories("${ARG_TARGET_NAME}" PUBLIC
        "${ARG_REPO_ROOT}/include"
        "${ARG_REPO_ROOT}/src"
    )
    target_link_libraries("${ARG_TARGET_NAME}" PUBLIC "${ARG_PROTOCOL_TARGET}" Threads::Threads)
    target_link_libraries("${ARG_TARGET_NAME}" ${ARG_OPTIONS_VISIBILITY} "${ARG_OPTIONS_TARGET}")
endfunction()

function(aila_define_chat_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;OPTIONS_TARGET;OPTIONS_VISIBILITY"
        "EXTRA_SOURCES;LINK_LIBRARIES;COMPILE_DEFINITIONS"
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_chat_target requires REPO_ROOT, TARGET_NAME, and OPTIONS_TARGET.")
    endif()
    if(NOT ARG_OPTIONS_VISIBILITY)
        set(ARG_OPTIONS_VISIBILITY PRIVATE)
    endif()

    set(rel_sources ${ARG_EXTRA_SOURCES} ${AILA_HOST_CHAT_SOURCES} ${AILA_HOST_JINJA_SOURCES})
    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${rel_sources})
    add_library("${ARG_TARGET_NAME}" STATIC ${sources})
    target_include_directories("${ARG_TARGET_NAME}" PUBLIC
        "${ARG_REPO_ROOT}/include"
        "${ARG_REPO_ROOT}/src"
    )
    target_include_directories("${ARG_TARGET_NAME}" PRIVATE
        "${ARG_REPO_ROOT}/src/templates/jinja"
    )
    if(ARG_COMPILE_DEFINITIONS)
        target_compile_definitions("${ARG_TARGET_NAME}" PRIVATE ${ARG_COMPILE_DEFINITIONS})
    endif()
    target_link_libraries("${ARG_TARGET_NAME}" PUBLIC ${ARG_LINK_LIBRARIES} Threads::Threads)
    target_link_libraries("${ARG_TARGET_NAME}" ${ARG_OPTIONS_VISIBILITY} "${ARG_OPTIONS_TARGET}")
endfunction()

function(aila_define_fake_inference_worker_target)
    cmake_parse_arguments(PARSE_ARGV 0 ARG
        ""
        "REPO_ROOT;TARGET_NAME;WORKER_CORE_TARGET;INFERENCE_CORE_TARGET;OPTIONS_TARGET;BUILD_ID"
        "EXTRA_LINK_LIBRARIES"
    )
    if(NOT ARG_REPO_ROOT OR NOT ARG_TARGET_NAME OR NOT ARG_WORKER_CORE_TARGET OR NOT ARG_OPTIONS_TARGET)
        message(FATAL_ERROR "aila_define_fake_inference_worker_target requires REPO_ROOT, TARGET_NAME, WORKER_CORE_TARGET, and OPTIONS_TARGET.")
    endif()

    set(rel_sources ${AILA_HOST_FAKE_WORKER_SOURCES})
    if(NOT ARG_INFERENCE_CORE_TARGET)
        list(APPEND rel_sources
            src/core/ExecutionTrace.cpp
            ${AILA_HOST_INFERENCE_CORE_SOURCES}
        )
    endif()

    _aila_prefix_sources(sources "${ARG_REPO_ROOT}" ${rel_sources})
    add_executable("${ARG_TARGET_NAME}" ${sources})
    target_include_directories("${ARG_TARGET_NAME}" PRIVATE
        "${ARG_REPO_ROOT}/include"
        "${ARG_REPO_ROOT}/src"
    )
    if(ARG_BUILD_ID)
        target_compile_definitions("${ARG_TARGET_NAME}" PRIVATE AILA_BUILD_ID="${ARG_BUILD_ID}")
    endif()
    target_link_libraries("${ARG_TARGET_NAME}" PRIVATE
        "${ARG_WORKER_CORE_TARGET}"
        ${ARG_INFERENCE_CORE_TARGET}
        ${ARG_EXTRA_LINK_LIBRARIES}
        "${ARG_OPTIONS_TARGET}"
    )
    if(WIN32)
        target_link_libraries("${ARG_TARGET_NAME}" PRIVATE bcrypt winmm)
    endif()
endfunction()
