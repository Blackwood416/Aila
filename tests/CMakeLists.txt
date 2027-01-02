# ============================================================
# Unit tests, GPU kernel/model suites, probes, and benchmarks.
# Outputs executables into ${CMAKE_BINARY_DIR} so Windows DLL
# staging and build scripts find them at the build root.
# ============================================================
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

set(AILA_REPO_ROOT "${PROJECT_SOURCE_DIR}")

# ============================================================
# Host-only CPU & chat tests
# ============================================================
aila_define_portable_host_tests(
    REPO_ROOT "${AILA_REPO_ROOT}"
    OPTIONS_TARGET AilaHostOptions
    CHAT_TARGET AilaChatJinja
    PROTOCOL_TARGET AilaInferenceProtocol
)

aila_add_host_test(AilaRequestStateTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/RequestStateTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaInferenceCore
    LABELS "cpu;inference"
    TIMEOUT 30
)

aila_add_host_test(AilaHostSamplingTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/HostSamplingTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;ops"
    TIMEOUT 30
)

aila_add_host_test(AilaSchedulerTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/SchedulerTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaInferenceCore
    LABELS "cpu;inference"
    TIMEOUT 60
)

aila_add_host_test(AilaSessionBatchTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/SessionBatchTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaInferenceCore
    LABELS "cpu;inference;batch"
    TIMEOUT 30
)

aila_add_host_test(AilaSessionMemoryTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/SessionMemoryTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;inference"
    TIMEOUT 30
)

aila_add_host_test(AilaPipelinePlanTests
    SOURCES "${AILA_REPO_ROOT}/tests/core/PipelinePlanTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;core;pipeline"
    TIMEOUT 30
)

aila_add_host_test(AilaParallelStageLoadTests
    SOURCES "${AILA_REPO_ROOT}/tests/core/ParallelStageLoadTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;core;pipeline"
    TIMEOUT 30
)

aila_add_host_test(AilaMoeCachePolicyTests
    SOURCES "${AILA_REPO_ROOT}/tests/memory/MoeCachePolicyTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;memory;moe_cache"
    TIMEOUT 30
)

aila_add_host_test(AilaBatchSlotManagerTests
    SOURCES "${AILA_REPO_ROOT}/tests/memory/BatchSlotManagerTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;memory;batch"
    TIMEOUT 30
)

aila_add_gpu_test(AilaMoeCacheGpuTests
    SOURCES "${AILA_REPO_ROOT}/tests/memory/MoeCacheGpuTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaMoeCache
    LABELS "gpu;memory;moe_cache;gpu_smoke"
    TIMEOUT 60
)

aila_add_host_test(AilaDeferredLoggingTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/DeferredLoggingTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaTraceProfile
    LABELS "cpu;inference"
    TIMEOUT 30
)

aila_add_host_test(AilaQwen4ExpModelSpecTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpModelSpecTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCore
    LABELS "cpu;modelspec"
    TIMEOUT 60
)

aila_add_host_test(AilaQwen4ExpPromptLookupTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpPromptLookupTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;models"
    TIMEOUT 30
)

aila_add_host_test(AilaYolo26ModelSpecTests
    SOURCES "${AILA_REPO_ROOT}/tests/vision/Yolo26ModelSpecTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCore
    LABELS "cpu;modelspec;vision"
    TIMEOUT 30
)

aila_add_host_test(AilaExecutionPolicyTests
    SOURCES "${AILA_REPO_ROOT}/tests/utils/ExecutionPolicyTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;utils"
    TIMEOUT 60
)

aila_add_host_test(AilaSuffixDrafterTests
    SOURCES
        "${AILA_REPO_ROOT}/tests/models/SuffixDrafterTests.cpp"
        "${AILA_REPO_ROOT}/src/models/speculative/SuffixDrafter.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;models"
    TIMEOUT 30
)

aila_add_host_test(AilaBackendCapabilityTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/BackendCapabilityTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCore AilaSyclOptions
    NO_HOST_OPTIONS
    LABELS "cpu;models"
    TIMEOUT 60
)

aila_add_host_test(AilaTokenizerRegressionTests
    SOURCES "${AILA_REPO_ROOT}/tests/utils/TokenizerRegressionTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCore
    LABELS "cpu;tokenizer"
    TIMEOUT 30
)

aila_add_host_test(AilaAudioPreprocessorTests
    SOURCES "${AILA_REPO_ROOT}/tests/audio/AudioPreprocessorTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCore
    LABELS "cpu;audio"
    TIMEOUT 60
)

aila_add_host_test(AilaTtsSamplingRngTests
    SOURCES "${AILA_REPO_ROOT}/tests/audio/TtsSamplingRngTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/src"
    LABELS "cpu;audio"
    TIMEOUT 30
)

aila_add_host_test(AilaQwen35VisionWeightsTests
    SOURCES "${AILA_REPO_ROOT}/tests/vision/Qwen35VisionWeightsTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LABELS "cpu;vision"
    TIMEOUT 30
)

# CPU-only coverage for the shared image decoder used by the vision encoders
# (stb_image on non-Windows, see src/vision/ImageDecode.cpp).
aila_add_host_test(AilaVisionDecodeTests
    SOURCES "${AILA_REPO_ROOT}/tests/vision/ImageDecodeTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCore
    LABELS "cpu;vision"
    TIMEOUT 60
)

aila_add_host_test(AilaIpcProtocolTests
    SOURCES "${AILA_REPO_ROOT}/tests/runtime/IpcProtocolTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaIpcTransport
    LABELS "cpu;ipc"
    TIMEOUT 30
)

aila_add_host_test(AilaChildEnvironmentTests
    SOURCES "${AILA_REPO_ROOT}/tests/runtime/ChildEnvironmentTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaHostRuntime
    LABELS "cpu;ipc"
    TIMEOUT 30
)

aila_add_host_test(AilaV1MediaRpcTests
    SOURCES "${AILA_REPO_ROOT}/tests/runtime/V1MediaRpcTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaHostRuntime
    LABELS "cpu;ipc"
    TIMEOUT 30
)

aila_add_host_test(AilaInferenceWorkerTests
    SOURCES "${AILA_REPO_ROOT}/tests/runtime/InferenceWorkerTests.cpp"
    LIBS AilaInferenceWorkerCore AilaInferenceCore
    LABELS "cpu;inference;ipc"
    TIMEOUT 90
)

aila_add_host_test(AilaExecutionTraceTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/ExecutionTraceTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaTraceProfile
    LABELS "cpu;inference;diagnostics"
    TIMEOUT 30
)

# ============================================================
# GPU inference, session, and batching tests
# ============================================================
aila_add_gpu_test(AilaExecutionResourcesTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/ExecutionResourcesTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference"
    TIMEOUT 300
)

aila_add_gpu_test(AilaLoraExecutionTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/LoraExecutionTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaCoreOps
    NO_REGISTER
)
add_test(NAME AilaLoraExecutionFusedTests COMMAND AilaLoraExecutionTests fused)
add_test(NAME AilaLoraExecutionDnnlTests COMMAND AilaLoraExecutionTests dnnl)
set_tests_properties(AilaLoraExecutionFusedTests AilaLoraExecutionDnnlTests PROPERTIES
    LABELS "gpu;inference;lora" RESOURCE_LOCK aila_gpu TIMEOUT 120)

# Explicit --write/--compare inputs prevent a test from generating its own oracle.
aila_add_gpu_test(AilaLayerReferenceTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/LayerReferenceTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference;reference"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

set(_batch_link_Qwen3Batch AilaModelDense)
set(_batch_link_HybridBatch AilaModelQwen35)
set(_batch_link_BatchInference AilaLib)
set(_batch_link_DecodeRowProjection AilaCoreOps)
foreach(batchTarget IN ITEMS Qwen3Batch HybridBatch BatchInference DecodeRowProjection)
    aila_add_gpu_test(Aila${batchTarget}Tests
        SOURCES "${AILA_REPO_ROOT}/tests/inference/${batchTarget}Tests.cpp"
        DEFINES AILA_STATIC_LIB
        LIBS ${_batch_link_${batchTarget}}
        LABELS "gpu;inference;batch"
        SKIP_RETURN_CODE 77
        TIMEOUT 600
    )
endforeach()

aila_add_gpu_test(AilaModelAllocationTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/ModelAllocationTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference"
    SKIP_RETURN_CODE 77
    TIMEOUT 1200
)

aila_add_gpu_test(AilaQwen3SessionTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/Qwen3SessionTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

aila_add_gpu_test(AilaQwen3SchedulerTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/Qwen3SchedulerTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

aila_add_gpu_test(AilaQwen35SessionTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/Qwen35SessionTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)
add_test(NAME AilaQwen35Bf16SessionTests COMMAND AilaQwen35SessionTests --storage bf16)
set_tests_properties(AilaQwen35Bf16SessionTests PROPERTIES
    LABELS "gpu;inference" RESOURCE_LOCK aila_gpu SKIP_RETURN_CODE 77 TIMEOUT 600)

aila_add_gpu_test(AilaQwen4ExpSessionTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/Qwen4ExpSessionTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference;qwen4_exp"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

aila_add_gpu_test(AilaQwen4ExpPpTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpPpTests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaLib
    LABELS "gpu;inference;qwen4_exp"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

aila_add_gpu_test(AilaQwen35GroupedBf16Tests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/Qwen35GroupedBf16Tests.cpp"
    DEFINES AILA_STATIC_LIB
    LIBS AilaModelQwen35
    NO_REGISTER
)

# ============================================================
# Script / CMake tests
# ============================================================
find_program(AILA_PWSH_EXECUTABLE NAMES pwsh)
if(AILA_PWSH_EXECUTABLE)
    add_test(NAME AilaQwen35GroupedBf16Tests
        COMMAND "${AILA_PWSH_EXECUTABLE}" -NoProfile -File
            "${AILA_REPO_ROOT}/tests/inference/Qwen35GroupedBf16Tests.ps1"
            -Executable "$<TARGET_FILE:AilaQwen35GroupedBf16Tests>"
            -OutputRoot "${PROJECT_BINARY_DIR}/Testing/Temporary")
    set_tests_properties(AilaQwen35GroupedBf16Tests PROPERTIES
        LABELS "gpu;inference" RESOURCE_LOCK aila_gpu TIMEOUT 600)
    add_test(NAME AilaTokenTraceComparisonTests
        COMMAND "${AILA_PWSH_EXECUTABLE}" -NoProfile -File
            "${AILA_REPO_ROOT}/tests/inference/TokenTraceComparisonTests.ps1")
    set_tests_properties(AilaTokenTraceComparisonTests PROPERTIES LABELS "cpu;inference" TIMEOUT 120)
endif()

add_test(
    NAME AilaRuntimeDllSelectionCMakeTests
    COMMAND ${CMAKE_COMMAND} -P "${AILA_REPO_ROOT}/tests/cmake/RuntimeDllSelectionTests.cmake"
)
set_tests_properties(AilaRuntimeDllSelectionCMakeTests PROPERTIES LABELS "cpu;cmake" TIMEOUT 60)

add_test(
    NAME AilaLayeredSublibsTopologyCMakeTests
    COMMAND ${CMAKE_COMMAND} -P "${AILA_REPO_ROOT}/tests/cmake/LayeredSublibsTopologyTests.cmake"
)
set_tests_properties(AilaLayeredSublibsTopologyCMakeTests PROPERTIES LABELS "cpu;cmake" TIMEOUT 60)

# ============================================================
# GPU kernel tests, probes, adapters, and benchmarks
# ============================================================
aila_add_gpu_test(AilaBnb4BitLinearKernelTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/Bnb4BitLinearKernelTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;ops;gpu_smoke"
    TIMEOUT 180
)
add_test(NAME AilaBnb4BitLinearKernelRealFixtureTests
    COMMAND AilaBnb4BitLinearKernelTests --real-only)
set_tests_properties(AilaBnb4BitLinearKernelRealFixtureTests PROPERTIES
    LABELS "gpu;ops" RESOURCE_LOCK aila_gpu SKIP_RETURN_CODE 77 TIMEOUT 180)

aila_add_gpu_test(AilaQsaAttentionProbe
    SOURCES "${AILA_REPO_ROOT}/tests/ops/QsaAttentionProbe.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

if(AILA_LEVEL_ZERO_INCLUDE_DIR AND AILA_LEVEL_ZERO_LOADER_LIBRARY)
    aila_add_gpu_test(AilaH2DBandwidthProbe
        SOURCES "${AILA_REPO_ROOT}/tests/ops/H2DBandwidthProbe.cpp"
        INCLUDES
            "${AILA_REPO_ROOT}"
            "${AILA_REPO_ROOT}/src"
            "${AILA_REPO_ROOT}/third_party/simdjson"
            "${AILA_LEVEL_ZERO_INCLUDE_DIR}"
        LIBS AilaSyclContext
        LINK_LEVEL_ZERO
        ENABLE_SYCL_PCH
        NO_REGISTER
    )

    aila_add_host_test(AilaMultiGpuProbe
        SOURCES "${AILA_REPO_ROOT}/tools/diagnostics/MultiGpuProbe.cpp"
        INCLUDES "${AILA_LEVEL_ZERO_INCLUDE_DIR}"
        LIBS "${AILA_LEVEL_ZERO_LOADER_LIBRARY}"
        NO_REGISTER
    )
    if(WIN32)
        set_property(TARGET AilaMultiGpuProbe PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
        target_link_libraries(AilaMultiGpuProbe PRIVATE psapi)
    else()
        target_link_libraries(AilaMultiGpuProbe PRIVATE Threads::Threads)
    endif()
endif()

aila_add_gpu_test(AilaInterGpuTransportTests
    SOURCES "${AILA_REPO_ROOT}/tests/core/InterGpuTransportTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LABELS "gpu;core;gpu_smoke"
    TIMEOUT 180
)

aila_add_gpu_test(AilaStageChannelTests
    SOURCES "${AILA_REPO_ROOT}/tests/core/StageChannelTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LABELS "gpu;core;pipeline;gpu_smoke"
    TIMEOUT 180
)

aila_add_gpu_test(AilaKernelSubmitProbe
    SOURCES "${AILA_REPO_ROOT}/tests/ops/KernelSubmitProbe.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaConvOpsKernelTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/ConvOpsKernelTests.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;ops;gpu_smoke"
    TIMEOUT 120
)

aila_add_gpu_test(AilaYolo26InferRefAdapter
    SOURCES "${AILA_REPO_ROOT}/tests/inferref/Yolo26InferRefAdapter.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaDiffusionGemmaNf4InferRefAdapter
    SOURCES "${AILA_REPO_ROOT}/tests/inferref/DiffusionGemmaNf4InferRefAdapter.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpInferRefAdapter
    SOURCES "${AILA_REPO_ROOT}/tests/inferref/Qwen4ExpInferRefAdapter.cpp"
    INCLUDES "${AILA_REPO_ROOT}" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaSyclContext
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpKernelTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/Qwen4ExpKernelTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaOpsQwen4Exp
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;ops;qwen4_exp"
    TIMEOUT 300
)

aila_add_gpu_test(AilaGdnChunkTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/GdnChunkTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    ARGS --all
    LABELS "gpu;ops;qwen4_exp"
    TIMEOUT 90
)

aila_add_gpu_test(AilaQwen4ExpMoeBench
    SOURCES "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_moe_bench.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpGdnBench
    SOURCES
        "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_gdn_bench.cpp"
        "${AILA_REPO_ROOT}/perf/qwen4exp/GdnPrefillVariant.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpDecodeMoeBench
    SOURCES
        "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_decode_moe_bench.cpp"
        "${AILA_REPO_ROOT}/perf/qwen4exp/MoeDecodeVariant.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpPrefillSupplyBench
    SOURCES "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_prefill_supply_bench.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpPrefillBlockBench
    SOURCES "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_prefill_block_bench.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpDecodeMiscBench
    SOURCES
        "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_decode_misc_bench.cpp"
        "${AILA_REPO_ROOT}/perf/qwen4exp/HcDecodeVariant.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaOpsQwen4Exp
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpCpuMoePrefillBench
    SOURCES "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_cpu_moe_prefill_bench.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaOpsQwen4Exp TBB::tbb
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpHostReadBench
    SOURCES "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_hostread_bench.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

aila_add_gpu_test(AilaQwen4ExpArenaDmaBench
    SOURCES "${AILA_REPO_ROOT}/perf/qwen4exp/q4e_arena_dma_bench.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    NO_REGISTER
)

# ============================================================
# Model family & operator GPU tests
# ============================================================
aila_add_gpu_test(AilaDFlash2DraftTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/DFlash2DraftTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaDFlash2Draft
    LABELS "gpu;models;dflash2"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

aila_add_gpu_test(AilaDFlash2Qwen35E2ETests
    SOURCES "${AILA_REPO_ROOT}/tests/models/DFlash2Qwen35E2ETests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaDFlash2Runtime
    LABELS "gpu;models;dflash2;qwen35"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

aila_add_gpu_test(AilaDFlash2Qwen4E2ETests
    SOURCES "${AILA_REPO_ROOT}/tests/models/DFlash2Qwen4E2ETests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaDFlash2Runtime
    LABELS "gpu;models;dflash2;qwen4_exp"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

aila_add_gpu_test(AilaMuseGlimmerW4A8PrefillTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/MuseGlimmerW4A8PrefillTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaModelDense
    LABELS "gpu;models;muse_glimmer"
    TIMEOUT 180
)

aila_add_gpu_test(AilaMuseGlimmerTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/MuseGlimmerTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaModelDense
    LABELS "gpu;models;muse_glimmer"
    TIMEOUT 300
)
add_test(NAME AilaMuseGlimmerRealFixtureTests
    COMMAND AilaMuseGlimmerTests --real-only)
set_tests_properties(AilaMuseGlimmerRealFixtureTests PROPERTIES
    LABELS "gpu;models;muse_glimmer" RESOURCE_LOCK aila_gpu SKIP_RETURN_CODE 77 TIMEOUT 300)

aila_add_host_test(AilaMuseGlimmerModelSpecTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/MuseGlimmerModelSpecTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCore
    LABELS "cpu;modelspec;muse_glimmer"
    TIMEOUT 60
)

aila_add_gpu_test(AilaMuseGlimmerSessionTests
    SOURCES "${AILA_REPO_ROOT}/tests/inference/MuseGlimmerSessionTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaLib
    LABELS "gpu;inference;muse_glimmer"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

aila_add_gpu_test(AilaMuseGlimmerPpTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/MuseGlimmerPpTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaLib
    LABELS "gpu;models;muse_glimmer"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

aila_add_gpu_test(AilaDFlash2MuseGlimmerTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/DFlash2MuseGlimmerTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaDFlash2Draft simdjson
    LABELS "gpu;models;dflash2;muse_glimmer"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

aila_add_gpu_test(AilaMuseGlimmerDflash2E2ETests
    SOURCES "${AILA_REPO_ROOT}/tests/models/MuseGlimmerDflash2E2ETests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaLib
    LABELS "gpu;models;dflash2;muse_glimmer"
    SKIP_RETURN_CODE 77
    TIMEOUT 600
)

aila_add_gpu_test(AilaMuseGlimmerVisionEncoderTests
    SOURCES "${AILA_REPO_ROOT}/tests/vision/MuseGlimmerVisionEncoderTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaVisionMuseGlimmer simdjson
    LABELS "gpu;vision;muse_glimmer"
    RESOURCE_LOCK aila_gpu
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

aila_add_gpu_test(AilaMistralLarge5Tests
    SOURCES "${AILA_REPO_ROOT}/tests/models/MistralLarge5Tests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaModelMistral5
    LABELS "gpu;models;mistral5"
    TIMEOUT 300
)
if(NOT MSVC)
    target_compile_options(AilaMistralLarge5Tests PRIVATE -mavx2 -mfma)
endif()
add_test(NAME AilaMistralLarge5RealFixtureTests
    COMMAND AilaMistralLarge5Tests --real-only)
set_tests_properties(AilaMistralLarge5RealFixtureTests PROPERTIES
    LABELS "gpu;models;mistral5" RESOURCE_LOCK aila_gpu SKIP_RETURN_CODE 77 TIMEOUT 300)

aila_add_gpu_test(AilaQwen4ExpModuleTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpModuleTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaModelQwen4Exp
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;models;qwen4_exp"
    TIMEOUT 300
)
add_test(NAME AilaQwen4ExpVisionTextReplayTests COMMAND AilaQwen4ExpModuleTests --vision-text-replay-only)
set_tests_properties(AilaQwen4ExpVisionTextReplayTests PROPERTIES
    ENVIRONMENT "AILA_Q4E_VISION_TEXT_REPLAY=1"
    LABELS "gpu;models;qwen4_exp" RESOURCE_LOCK aila_gpu TIMEOUT 120)

aila_add_gpu_test(AilaQwen4ExpGenerationTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpGenerationTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaLib
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;models;qwen4_exp;h6"
    TIMEOUT 120
)
if(NOT MSVC)
    target_compile_options(AilaQwen4ExpGenerationTests PRIVATE -mavx2 -mfma)
endif()

aila_add_gpu_test(AilaQwen4ExpToleranceTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpToleranceTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaLib
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;models;qwen4_exp;tolerance"
    TIMEOUT 180
)
if(NOT MSVC)
    target_compile_options(AilaQwen4ExpToleranceTests PRIVATE -mavx2 -mfma)
endif()

aila_add_gpu_test(AilaQwen4ExpCpuExpertTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/Qwen4ExpCpuExpertTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaOpsQwen4Exp
    LABELS "gpu;ops;qwen4_exp;h2a"
    TIMEOUT 120
)
if(MSVC)
    target_compile_options(AilaQwen4ExpCpuExpertTests PRIVATE /arch:AVX2)
else()
    target_compile_options(AilaQwen4ExpCpuExpertTests PRIVATE -mavx2 -mfma)
endif()

aila_add_gpu_test(AilaQwen4ExpGpuQ8Tests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/Qwen4ExpGpuQ8Tests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaOpsQwen4Exp
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;ops;qwen4_exp;q8"
    SKIP_RETURN_CODE 77
    TIMEOUT 120
)
add_test(NAME AilaQwen4ExpGpuQ8FastTests COMMAND AilaQwen4ExpGpuQ8Tests)
set_tests_properties(AilaQwen4ExpGpuQ8FastTests PROPERTIES
    ENVIRONMENT "AILA_Q4E_GPU_Q8_FAST_RTE=1"
    LABELS "gpu;ops;qwen4_exp;q8" RESOURCE_LOCK aila_gpu SKIP_RETURN_CODE 77 TIMEOUT 120)

aila_add_gpu_test(AilaMoeExpertXmxTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/MoeExpertXmxTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaCoreOps
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;ops;qwen4_exp;prefill_xmx"
    TIMEOUT 300
)

aila_add_host_test(AilaQwen4ExpExpertReaderTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpExpertReaderTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaModelQwen4ExpArena
    NO_HOST_OPTIONS
    LABELS "cpu;models;qwen4_exp;h4"
    TIMEOUT 120
)

aila_add_gpu_test(AilaQwen4ExpHostArenaTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpHostArenaTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaModelQwen4ExpArena
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;models;qwen4_exp;arena"
    TIMEOUT 120
)

aila_add_gpu_test(AilaQwen4ExpAdaptiveCacheTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpAdaptiveCacheTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaModelQwen4ExpArena
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;models;qwen4_exp;cache"
    TIMEOUT 300
)
add_test(NAME AilaQwen4ExpAdaptiveCacheStressTests COMMAND AilaQwen4ExpAdaptiveCacheTests --stress)
set_tests_properties(AilaQwen4ExpAdaptiveCacheStressTests PROPERTIES
    LABELS "gpu;models;qwen4_exp;cache;stress" RESOURCE_LOCK aila_gpu TIMEOUT 300)

aila_add_gpu_test(AilaQwen4ExpArenaVerifyTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/Qwen4ExpArenaVerifyTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src" "${AILA_REPO_ROOT}/third_party/simdjson"
    LIBS AilaModelQwen4ExpArena
    LINK_LEVEL_ZERO
    ENABLE_SYCL_PCH
    LABELS "gpu;models;qwen4_exp;verify"
    TIMEOUT 300
)
if(NOT MSVC)
    target_compile_options(AilaQwen4ExpArenaVerifyTests PRIVATE -mavx2 -mfma)
endif()

aila_add_gpu_test(AilaDiffusionGemmaModelSpecTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/DiffusionGemmaModelSpecTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LABELS "gpu;models;ops"
    TIMEOUT 120
)

aila_add_gpu_test(AilaDiffusionGemmaFusionTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/DiffusionGemmaFusionTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LABELS "gpu;ops"
    TIMEOUT 120
)

aila_add_gpu_test(AilaDiffusionGemmaVisionTests
    SOURCES "${AILA_REPO_ROOT}/tests/vision/DiffusionGemmaVisionTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaModelDiffusion
    LABELS "gpu;vision"
    SKIP_RETURN_CODE 77
    TIMEOUT 180
)

aila_add_gpu_test(AilaProjectionTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/ProjectionTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LABELS "gpu;ops"
    TIMEOUT 120
)

aila_add_gpu_test(AilaMaskBannedLogitsTests
    SOURCES "${AILA_REPO_ROOT}/tests/ops/MaskBannedLogitsTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LABELS "gpu;ops"
    TIMEOUT 120
)

aila_add_gpu_test(AilaEnvUtilsTests
    SOURCES "${AILA_REPO_ROOT}/tests/utils/EnvUtilsTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LABELS "gpu;utils"
    TIMEOUT 60
)

aila_add_gpu_test(AilaSafeTensorsTests
    SOURCES "${AILA_REPO_ROOT}/tests/utils/SafeTensorsTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LABELS "gpu;utils"
    TIMEOUT 60
)

aila_add_gpu_test(AilaMimiEncoderTests
    SOURCES "${AILA_REPO_ROOT}/tests/audio/MimiEncoderTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaModelAudio simdjson
    WORKING_DIRECTORY "${AILA_REPO_ROOT}"
    LABELS "gpu;audio"
    SKIP_RETURN_CODE 77
    TIMEOUT 180
)

aila_add_gpu_test(AilaTTSVoiceCloneAlignmentTests
    SOURCES "${AILA_REPO_ROOT}/tests/audio/TTSVoiceCloneAlignmentTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaLib simdjson
    WORKING_DIRECTORY "${AILA_REPO_ROOT}"
    LABELS "gpu;audio"
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

aila_add_gpu_test(AilaVoxCPM2LayerTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/VoxCPM2LayerTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaModelAudio
    NO_REGISTER
)

aila_add_gpu_test(AilaVoxCPM2EngineTests
    SOURCES "${AILA_REPO_ROOT}/tests/models/VoxCPM2EngineTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaModelAudio
    NO_REGISTER
)

aila_add_gpu_test(AilaVoxCPM2Tts
    SOURCES "${AILA_REPO_ROOT}/tools/audio/voxcpm2_tts.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/src"
    LIBS AilaModelAudio
    EXCLUDE_FROM_ALL
    NO_REGISTER
)
if(WIN32)
    target_link_libraries(AilaVoxCPM2Tts PRIVATE shell32)
endif()

aila_add_gpu_test(AilaLoraLoaderTests
    SOURCES "${AILA_REPO_ROOT}/tests/lora/LoraLoaderTests.cpp"
    DEFINES AILA_STATIC_LIB
    INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
    LIBS AilaCoreOps
    LABELS "gpu;lora"
    TIMEOUT 60
)

# ============================================================
# Windows IPC, ABI, proxy, and fake-worker tests
# ============================================================
if(WIN32)
    aila_add_host_test(AilaInferenceClientTests
        SOURCES "${AILA_REPO_ROOT}/tests/runtime/InferenceClientTests.cpp"
        LIBS AilaInferenceClient
        LABELS "cpu;inference;ipc"
        TIMEOUT 90
    )

    aila_add_gpu_test(AilaQwen3IpcSessionTests
        SOURCES "${AILA_REPO_ROOT}/tests/inference/Qwen3IpcSessionTests.cpp"
        DEFINES AILA_STATIC_LIB AILA_IPC_WORKER_PATH="$<TARGET_FILE:AilaWorker>"
        LIBS AilaLib AilaInferenceClient AilaBuildIdentity
        DEPENDS AilaWorker
        LABELS "gpu;inference;ipc"
        SKIP_RETURN_CODE 77
        TIMEOUT 600
    )
    add_test(NAME AilaQwen35IpcSessionTests COMMAND AilaQwen3IpcSessionTests --backend qwen35_nf4)
    add_test(NAME AilaQwen35Bf16IpcSessionTests COMMAND AilaQwen3IpcSessionTests --backend qwen35_bf16)
    set_tests_properties(AilaQwen35IpcSessionTests AilaQwen35Bf16IpcSessionTests PROPERTIES
        LABELS "gpu;inference;ipc" RESOURCE_LOCK aila_gpu SKIP_RETURN_CODE 77 TIMEOUT 600)

    foreach(fixture IN ITEMS IpcBenchmark)
        aila_add_host_test(Aila${fixture}
            SOURCES "${AILA_REPO_ROOT}/tests/inference/${fixture}.cpp"
            DEFINES AILA_STATIC_LIB AILA_IPC_WORKER_PATH="$<TARGET_FILE:AilaWorker>"
            LIBS AilaCore AilaInferenceClient AilaBuildIdentity
            DEPENDS AilaWorker
            NO_REGISTER
        )
    endforeach()

    aila_define_fake_inference_worker_target(
        REPO_ROOT "${AILA_REPO_ROOT}"
        TARGET_NAME AilaFakeInferenceWorker
        WORKER_CORE_TARGET AilaInferenceWorkerCore
        INFERENCE_CORE_TARGET AilaInferenceCore
        EXTRA_LINK_LIBRARIES AilaIpcTransport AilaBuildIdentity
        OPTIONS_TARGET AilaHostOptions
    )

    aila_add_host_test(AilaInferenceCHeaderTests
        SOURCES
            "${AILA_REPO_ROOT}/tests/runtime/InferenceCHeaderTests.c"
            "${AILA_REPO_ROOT}/tests/runtime/InferenceCHeaderMain.cpp"
        LIBS AilaInference
        LABELS "cpu;inference;abi"
        TIMEOUT 15
    )

    aila_add_gpu_test(AilaInferenceCApiGpuTests
        SOURCES "${AILA_REPO_ROOT}/tests/inference/InferenceCApiTests.cpp"
        HOST_ONLY
        LIBS AilaInference AilaInferenceClient AilaBuildIdentity
        DEPENDS AilaWorker
        LABELS "gpu;inference;abi;ipc"
        SKIP_RETURN_CODE 77
        TIMEOUT 600
    )

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME AilaInferenceCApiTests COMMAND ${Python3_EXECUTABLE}
            "${AILA_REPO_ROOT}/tests/runtime/inference_c_api_tests.py"
            --dll "$<TARGET_FILE:AilaInference>" --worker "$<TARGET_FILE:AilaFakeInferenceWorker>")
        set_tests_properties(AilaInferenceCApiTests PROPERTIES LABELS "cpu;inference;abi;ipc" TIMEOUT 90)

        add_test(NAME AilaLegacyTextApiTests COMMAND ${Python3_EXECUTABLE}
            "${AILA_REPO_ROOT}/tests/runtime/legacy_text_api_tests.py"
            --dll "$<TARGET_FILE:AilaShared>" --worker "$<TARGET_FILE:AilaFakeInferenceWorker>")
        set_tests_properties(AilaLegacyTextApiTests PROPERTIES LABELS "cpu;inference;abi;ipc" TIMEOUT 120)
    endif()

    _aila_prefix_sources(AILA_LEGACY_CHAT_SOURCES "${AILA_REPO_ROOT}" ${AILA_HOST_CHAT_SOURCES} ${AILA_HOST_JINJA_SOURCES})
    aila_add_host_test(AilaLegacyTextSessionTests
        SOURCES
            "${AILA_REPO_ROOT}/tests/runtime/LegacyTextSessionTests.cpp"
            "${AILA_REPO_ROOT}/src/proxy/LegacyTextSession.cpp"
            "${AILA_REPO_ROOT}/src/proxy/LegacyInferenceBridge.cpp"
            "${AILA_REPO_ROOT}/src/proxy/ProxyLogging.cpp"
            "${AILA_REPO_ROOT}/src/utils/Tokenizer.cpp"
            "${AILA_REPO_ROOT}/src/utils/ModelSpec.cpp"
            "${AILA_REPO_ROOT}/src/base/Profiling.cpp"
            ${AILA_LEGACY_CHAT_SOURCES}
        DEFINES AILA_STATIC_LIB
        INCLUDES
            "${AILA_REPO_ROOT}/include"
            "${AILA_REPO_ROOT}/src"
            "${AILA_REPO_ROOT}/src/templates/jinja"
        LIBS simdjson_proxy AilaBuildIdentity Threads::Threads
        STATIC_CRT
        LABELS "cpu;inference;abi"
        TIMEOUT 30
    )

    aila_add_host_test(AilaInferencePipeTests
        SOURCES "${AILA_REPO_ROOT}/tests/runtime/InferencePipeTests.cpp"
        DEFINES AILA_FAKE_INFERENCE_WORKER_PATH="$<TARGET_FILE:AilaFakeInferenceWorker>"
        LIBS AilaInferenceClient AilaBuildIdentity
        DEPENDS AilaFakeInferenceWorker
        LABELS "cpu;inference;ipc"
        TIMEOUT 90
    )

    aila_add_host_test(AilaWorkerDispatcherTests
        SOURCES
            "${AILA_REPO_ROOT}/tests/runtime/WorkerDispatcherTests.cpp"
            "${AILA_REPO_ROOT}/src/worker/WorkerDispatcher.cpp"
        INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
        LIBS AilaIpcTransport
        LABELS "cpu;ipc"
        TIMEOUT 30
    )

    aila_add_host_test(AilaFakeWorker
        SOURCES "${AILA_REPO_ROOT}/tests/runtime/FakeWorkerMain.cpp"
        INCLUDES "${AILA_REPO_ROOT}/src"
        LIBS AilaIpcTransport
        NO_REGISTER
    )

    aila_add_host_test(AilaRuntimeIsolationTests
        SOURCES "${AILA_REPO_ROOT}/tests/runtime/RuntimeIsolationTests.cpp"
        DEFINES AILA_FAKE_WORKER_PATH=\"$<TARGET_FILE:AilaFakeWorker>\"
        INCLUDES "${AILA_REPO_ROOT}/src"
        LIBS AilaHostRuntime
        DEPENDS AilaFakeWorker
        LABELS "cpu;ipc;runtime"
        TIMEOUT 60
    )

    aila_add_host_test(AilaProxyAbiTests
        SOURCES "${AILA_REPO_ROOT}/tests/runtime/ProxyAbiTests.cpp"
        DEFINES
            AILA_STATIC_LIB
            AILA_PROXY_DLL_PATH="$<TARGET_FILE:AilaShared>"
            AILA_FAKE_WORKER_PATH="$<TARGET_FILE:AilaFakeWorker>"
        INCLUDES "${AILA_REPO_ROOT}/include"
        LIBS AilaBuildIdentity
        DEPENDS AilaShared AilaFakeWorker
        STATIC_CRT
        LABELS "cpu;abi;runtime"
        TIMEOUT 60
    )

    aila_add_host_test(AilaProxyLoggingTests
        SOURCES
            "${AILA_REPO_ROOT}/tests/runtime/ProxyLoggingTests.cpp"
            "${AILA_REPO_ROOT}/src/proxy/ProxyLogging.cpp"
        DEFINES AILA_STATIC_LIB
        INCLUDES "${AILA_REPO_ROOT}/include" "${AILA_REPO_ROOT}/src"
        STATIC_CRT
        LABELS "cpu;runtime"
        TIMEOUT 30
    )
endif()

if(CMAKE_GENERATOR MATCHES "Ninja" AND Git_FOUND)
    add_test(
        NAME AilaBuildIdentityCMakeTests
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
            "-DBINARY_DIR=${PROJECT_BINARY_DIR}"
            "-DGIT_EXECUTABLE=${GIT_EXECUTABLE}"
            "-DWORKER_FILE=$<TARGET_FILE:AilaWorker>"
            -P "${AILA_REPO_ROOT}/tests/runtime/BuildIdentityCMakeTests.cmake"
    )
    set_tests_properties(AilaBuildIdentityCMakeTests PROPERTIES LABELS "cpu;cmake" TIMEOUT 60)
endif()
