include_guard(GLOBAL)

# ============================================================
# Source file lists
# ============================================================

# Core CPU-only library sources (no SYCL / GPU runtime dependency).
# Trace/profiling/large-pages live in AilaTraceProfile; chat/jinja live in AilaChatJinja.
set(CORE_CPU_SOURCES
    src/engine/AsrText.cpp
    src/utils/Tokenizer.cpp
    src/utils/ModelSpec.cpp
    src/utils/MemoryMappedFile.cpp
    src/utils/ForceAlignerPostProcess.cpp
    src/utils/Sha256.cpp
    src/vision/DetectionRenderer.cpp
    src/audio/AudioPreprocessor.cpp
)

# Core SYCL/Aurex operator sources (shared generic primitives + MoE/GDN/speculative tap helpers;
# family-private ops live in AilaOpsQwen4Exp, AilaModelDense, AilaModelMistral5, AilaDFlash2Draft, AilaModelAudio)
set(CORE_OPS_SOURCES
    src/memory/KVCache.cpp
    src/utils/SafeTensors.cpp
    src/lora/LoraLoader.cpp
    src/lora/LoraApplier.cpp
    src/ops/LoraRuntime.cpp
    src/ops/Linear.cpp
    src/ops/Bnb4BitLinear.cpp
    src/ops/MlxAffineLinear.cpp
    src/ops/MlxAffineCpuOps.cpp
    src/ops/Projection.cpp
    src/ops/NormOps.cpp
    src/ops/AttentionOps.cpp
    src/ops/ElementwiseOps.cpp
    src/ops/VisionOps.cpp
    src/ops/SamplingOps.cpp
    src/ops/Transpose.cpp
    src/ops/ConvOps.cpp
    src/ops/moe/MoeRouterOps.cpp
    src/ops/moe/MoeDecodeOps.cpp
    src/ops/moe/MoePrefillOps.cpp
    src/ops/moe/MoeExpertXmx.cpp
    src/ops/gdn/GatedDeltaNetOps.cpp
    src/ops/gdn/GdnChunkOps.cpp
    src/ops/speculative/DFlash2Ops.cpp
)

# Qwen4Exp family-private operator sources (decoupled from AilaCoreOps so non-Q4E targets avoid Q4E op bloat)
set(OPS_QWEN4EXP_SOURCES
    src/ops/qwen4_exp/HyperConnectionOps.cpp
    src/ops/qwen4_exp/QsaIndexerOps.cpp
    src/ops/qwen4_exp/QsaKvStreamOps.cpp
    src/ops/qwen4_exp/Qwen4ExpCpuExpertOps.cpp
    src/ops/qwen4_exp/Qwen4ExpCpuExpertOpsAvx512.cpp
)

# Shared MoE expert cache & Host Arena storage substrate (zero src/ops or src/models deps)
set(MOE_CACHE_SOURCES
    src/memory/moe_cache/HostSlotArena.cpp
    src/memory/moe_cache/DeviceSlotPool.cpp
)

# Family-scoped model & engine source lists (acyclic DAG)
set(MODEL_DENSE_SOURCES
    src/ops/muse_glimmer/MuseGlimmerOps.cpp
    src/ops/muse_glimmer/MuseGlimmerL0Ops.cpp
    src/ops/muse_glimmer/MuseGlimmerBnb4L0Ops.cpp
    src/ops/muse_glimmer/MuseGlobalKvInt8.cpp
    src/ops/muse_glimmer/MuseKvqsa13Global.cpp
    src/ops/muse_glimmer/MusePrefillAttnXmx.cpp
    src/models/qwen3/Qwen3Backend.cpp
    src/models/muse_glimmer/MuseGlimmerBackend.cpp
    src/models/muse_glimmer/MuseGlimmerBnb4Backend.cpp
    src/models/muse_glimmer/MuseGlimmerL0Decode.cpp
    src/models/muse_glimmer/MuseGlimmerOneDnnPrefill.cpp
    src/models/muse_glimmer/MusePrefixCache.cpp
)

set(MODEL_MISTRAL5_SOURCES
    src/ops/mistral_large5/MistralLarge5Ops.cpp
    src/ops/mistral_large5/MistralLarge5L0Ops.cpp
    src/ops/mistral_large5/MistralLarge5CpuExpertOps.cpp
    src/models/mistral_large5/MistralLarge5ExpertCache.cpp
    src/models/mistral_large5/MistralLarge5Backend.cpp
)

set(MODEL_DORY2_SOURCES
    src/ops/dory2/Dory2Ops.cpp
    src/ops/dory2/Dory2L0Ops.cpp
    src/models/dory2/Dory2Backend.cpp
    src/models/dory2/Dory2L0Decode.cpp
)

set(VISION_QWEN35_SOURCES
    src/vision/Qwen35VisionEncoder.cpp
)

set(VISION_MUSE_GLIMMER_SOURCES
    src/vision/MuseGlimmerVisionEncoder.cpp
)

set(MODEL_QWEN35_SOURCES
    src/models/qwen35/Qwen35HybridBackend.cpp
)

set(MODEL_QWEN4EXP_ARENA_SOURCES
    src/models/qwen4_exp/Qwen4ExpExpertExecutor.cpp
    src/models/qwen4_exp/Qwen4ExpExpertReader.cpp
    src/models/qwen4_exp/Qwen4ExpHostArena.cpp
    src/models/qwen4_exp/Qwen4ExpAdaptiveCache.cpp
)

set(MODEL_QWEN4EXP_SOURCES
    src/models/qwen4_exp/Qwen4ExpPle.cpp
    src/models/qwen4_exp/Qwen4ExpLoader.cpp
    src/models/qwen4_exp/Qwen4ExpSession.cpp
    src/models/qwen4_exp/Qwen4ExpMoeDispatch.cpp
    src/models/qwen4_exp/Qwen4ExpForward.cpp
    src/models/qwen4_exp/Qwen4ExpL0Decode.cpp
    src/models/qwen4_exp/Qwen4ExpMtpDraft.cpp
    src/models/qwen4_exp/Qwen4ExpMtpRuntime.cpp
    src/models/qwen4_exp/Qwen4ExpPrefill.cpp
)

set(MODEL_AUDIO_SOURCES
    src/models/audio/Qwen3ASRBackend.cpp
    src/models/audio/Qwen3ForceAlignerBackend.cpp
    src/models/audio/Qwen3TTSBackend.cpp
    src/audio/Qwen3ASRAudioEncoder.cpp
    src/audio/SpeakerEncoder.cpp
    src/audio/GpuSpeakerEncoder.cpp
    src/audio/MimiEncoder.cpp
    src/ops/audio/VoxCPM2Ops.cpp
    src/models/audio/voxcpm2/VoxCPM2Layers.cpp
    src/models/audio/voxcpm2/VoxCPM2DiT.cpp
    src/models/audio/voxcpm2/VoxCPM2LocEnc.cpp
    src/models/audio/voxcpm2/VoxCPM2FSQ.cpp
    src/audio/VoxCPM2AudioVAE.cpp
    src/models/audio/voxcpm2/VoxCPM2Engine.cpp
)

set(MODEL_DIFFUSION_SOURCES
    src/models/diffusion_gemma/DiffusionGemmaBnb4Backend.cpp
    src/generation/DiffusionGemmaGenerator.cpp
    src/vision/Gemma4VisionEncoder.cpp
    src/vision/Yolo26Detector.cpp
)

# Engine orchestration sources (Session/Request/Scheduler live in AilaInferenceCore;
# public C API wrapper src/api/aila_api.cpp lives in AilaApiObjects).
set(ENGINE_SOURCES
    src/engine/BackendFactory.cpp
    src/lifecycle/ModelLifecycle.cpp
    src/engine/EngineLoad.cpp
    src/engine/EngineContext.cpp
    src/engine/EngineGeneration.cpp
    src/engine/EngineAudio.cpp
    src/engine/EngineAudioCache.cpp
    src/engine/EngineBenchmark.cpp
    src/engine/EngineDetection.cpp
    src/inference/Model.cpp
    src/profile/Device.cpp
    src/bench/Benchmark.cpp
)

set(CLI_SOURCES
    src/cli/CLI.cpp
)

set(SOXR_SOURCES
    third_party/soxr/soxr.c
    third_party/soxr/data-io.c
    third_party/soxr/dbesi0.c
    third_party/soxr/filter.c
    third_party/soxr/cr.c
    third_party/soxr/cr32.c
    third_party/soxr/cr64.c
    third_party/soxr/fft4g32.c
    third_party/soxr/fft4g64.c
    third_party/soxr/vr32.c
)

# ============================================================
# External & Third-Party Dependencies
# ============================================================

# Optional Level Zero SDK support for device-polled host USM. The Context API
# fails closed at runtime when this is unavailable.
set(AILA_LEVEL_ZERO_ROOT "" CACHE PATH "Level Zero SDK root")
if(WIN32)
    file(GLOB AILA_LEVEL_ZERO_SDK_CANDIDATES LIST_DIRECTORIES true
        "C:/Program Files/LevelZeroSDK/*")
    list(SORT AILA_LEVEL_ZERO_SDK_CANDIDATES COMPARE NATURAL ORDER DESCENDING)
endif()
find_path(AILA_LEVEL_ZERO_INCLUDE_DIR
    NAMES level_zero/ze_api.h
    HINTS
        "${AILA_LEVEL_ZERO_ROOT}"
        "$ENV{LEVEL_ZERO_ROOT}"
        "$ENV{ZE_ROOT}"
        ${AILA_LEVEL_ZERO_SDK_CANDIDATES}
    PATH_SUFFIXES include
)
find_library(AILA_LEVEL_ZERO_LOADER_LIBRARY
    NAMES ze_loader
    HINTS
        "${AILA_LEVEL_ZERO_ROOT}"
        "$ENV{LEVEL_ZERO_ROOT}"
        "$ENV{ZE_ROOT}"
        ${AILA_LEVEL_ZERO_SDK_CANDIDATES}
    PATH_SUFFIXES lib
)
if(AILA_LEVEL_ZERO_INCLUDE_DIR AND AILA_LEVEL_ZERO_LOADER_LIBRARY)
    add_library(AilaLevelZero INTERFACE)
    target_include_directories(AilaLevelZero INTERFACE
        "${AILA_LEVEL_ZERO_INCLUDE_DIR}")
    target_compile_definitions(AilaLevelZero INTERFACE AILA_HAS_LEVEL_ZERO=1)
    target_link_libraries(AilaLevelZero INTERFACE
        "${AILA_LEVEL_ZERO_LOADER_LIBRARY}")
    message(STATUS "Level Zero SDK: ${AILA_LEVEL_ZERO_LOADER_LIBRARY}")
else()
    message(STATUS
        "Level Zero SDK not found; alloc_host_uncached will fail closed")
endif()

set(AUREX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(AUREX_BUILD_BENCH OFF CACHE BOOL "" FORCE)
set(AUREX_BUILD_ONEDNN_BENCH OFF CACHE BOOL "" FORCE)
set(AUREX_SYCL_AOT_DG2 ${AILA_SYCL_AOT_DG2} CACHE BOOL "" FORCE)
set(AUREX_SYCL_NO_RDC ${AILA_SYCL_NO_RDC} CACHE BOOL "" FORCE)
set(AUREX_SYCL_DEVICE_CODE_SPLIT "${AILA_SYCL_DEVICE_CODE_SPLIT}" CACHE STRING "" FORCE)
set(AUREX_SYCL_MAX_PARALLEL_LINK_JOBS "${AILA_SYCL_MAX_PARALLEL_LINK_JOBS}" CACHE STRING "" FORCE)
if(AILA_LEVEL_ZERO_INCLUDE_DIR AND AILA_LEVEL_ZERO_LOADER_LIBRARY)
    set(AUREX_L0_INCLUDE_DIR "${AILA_LEVEL_ZERO_INCLUDE_DIR}" CACHE PATH "" FORCE)
    set(AUREX_L0_LOADER_LIB "${AILA_LEVEL_ZERO_LOADER_LIBRARY}" CACHE FILEPATH "" FORCE)
endif()
set(AILA_AUREX_DIR "${PROJECT_SOURCE_DIR}/../Aurex" CACHE PATH
    "Path to sibling Aurex source directory")
if(NOT EXISTS "${AILA_AUREX_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "Aurex source directory not found at '${AILA_AUREX_DIR}'. "
        "Clone Aurex as a sibling directory (../Aurex) or pass -DAILA_AUREX_DIR=<path>.")
endif()
add_subdirectory("${AILA_AUREX_DIR}" "${PROJECT_BINARY_DIR}/aurex_build" EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)
find_package(TBB CONFIG REQUIRED)

aila_define_simdjson_target(
    REPO_ROOT "${PROJECT_SOURCE_DIR}"
    TARGET_NAME simdjson
    OPTIONS_TARGET AilaHostOptions
)

add_library(soxr STATIC ${SOXR_SOURCES})
target_include_directories(soxr PUBLIC "${PROJECT_SOURCE_DIR}/third_party/soxr")
target_compile_definitions(soxr PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX SOXR_LIB=1)
set_target_properties(soxr PROPERTIES LINKER_LANGUAGE CXX)
if(WIN32)
    target_compile_options(soxr PRIVATE
        -fno-sycl
        -Wno-unused-command-line-argument)
endif()

if(WIN32)
    aila_define_simdjson_target(
        REPO_ROOT "${PROJECT_SOURCE_DIR}"
        TARGET_NAME simdjson_proxy
        OPTIONS_TARGET AilaHostOptions
    )
    set_target_properties(simdjson_proxy PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# ============================================================
# Split Static Libraries (acyclic DAG):
#   AilaTraceProfile -> AilaCore / AilaSyclContext / AilaInferenceCore
#   AilaChatJinja -> AilaCore
#   AilaCore + AilaSyclContext -> AilaCoreOps -> Family Models / AilaDFlash2Draft
#   Family Models + AilaDFlash2Draft -> AilaDFlash2Runtime -> AilaEngine -> AilaLib
# AilaLib remains an aggregate INTERFACE library for backwards compatibility.
# ============================================================
add_library(AilaTraceProfile STATIC
    src/core/ExecutionTrace.cpp
    src/base/Profiling.cpp
    src/base/LargePages.cpp
)
target_compile_definitions(AilaTraceProfile PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaTraceProfile PRIVATE AilaHostOptions)
target_link_libraries(AilaTraceProfile PUBLIC simdjson Threads::Threads)
target_include_directories(AilaTraceProfile PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

aila_define_chat_target(
    REPO_ROOT "${PROJECT_SOURCE_DIR}"
    TARGET_NAME AilaChatJinja
    LINK_LIBRARIES simdjson
    COMPILE_DEFINITIONS AILA_STATIC_LIB
    OPTIONS_TARGET AilaHostOptions
)

add_library(AilaCore STATIC ${CORE_CPU_SOURCES})
# The image decoder holds STB_IMAGE_IMPLEMENTATION, so it is compiled exactly
# once, as a host-only (-fno-sycl) PIC object library embedded in AilaCore.
# This keeps stb_image out of every SYCL translation unit and out of the
# dynamic symbol table of libAilaShared.so.
add_library(AilaVisionDecodeObjects OBJECT src/vision/ImageDecode.cpp)
target_compile_definitions(AilaVisionDecodeObjects PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaVisionDecodeObjects PRIVATE AilaHostOptions)
set_target_properties(AilaVisionDecodeObjects PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(AilaVisionDecodeObjects PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)
target_include_directories(AilaVisionDecodeObjects SYSTEM PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/stb"
)
target_sources(AilaCore PRIVATE $<TARGET_OBJECTS:AilaVisionDecodeObjects>)
target_compile_definitions(AilaCore PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaCore PRIVATE AilaHostOptions)
target_link_libraries(AilaCore PUBLIC AilaTraceProfile AilaChatJinja soxr Threads::Threads)
if(WIN32)
    target_link_libraries(AilaCore PUBLIC windowscodecs ole32)
endif()
target_include_directories(AilaCore PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)
target_include_directories(AilaCore SYSTEM PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/dr_libs"
)

add_library(AilaSyclContext STATIC
    src/core/ContextAurex.cpp
    src/core/InterGpuTransport.cpp
    src/core/pipeline/StageChannel.cpp
)
target_compile_definitions(AilaSyclContext PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaSyclContext PUBLIC AilaTraceProfile Aurex::aurex AilaSyclOptions)
target_link_libraries(AilaSyclContext PRIVATE AilaSyclKernelOptions)
if(TARGET AilaLevelZero)
    target_link_libraries(AilaSyclContext PUBLIC AilaLevelZero)
endif()
target_include_directories(AilaSyclContext PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaInferenceCore STATIC
    src/inference/Session.cpp
    src/inference/Request.cpp
    src/inference/Scheduler.cpp
)
target_compile_definitions(AilaInferenceCore PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaInferenceCore PRIVATE AilaHostOptions)
target_link_libraries(AilaInferenceCore PUBLIC AilaTraceProfile Threads::Threads)
target_include_directories(AilaInferenceCore PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaCoreOps STATIC ${CORE_OPS_SOURCES})
target_compile_definitions(AilaCoreOps PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaCoreOps PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaCoreOps PUBLIC AilaCore AilaSyclContext TBB::tbb)
if(NOT WIN32)
    target_link_libraries(AilaCoreOps PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()
target_include_directories(AilaCoreOps PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)
add_library(AilaOpsQwen4Exp STATIC ${OPS_QWEN4EXP_SOURCES})
target_compile_definitions(AilaOpsQwen4Exp PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaOpsQwen4Exp PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaOpsQwen4Exp PUBLIC AilaCoreOps)
target_include_directories(AilaOpsQwen4Exp PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

if(MSVC)
    set_source_files_properties(src/ops/qwen4_exp/Qwen4ExpCpuExpertOps.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX2")
    set_source_files_properties(src/ops/qwen4_exp/Qwen4ExpCpuExpertOpsAvx512.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX512")
    set_source_files_properties(src/ops/mistral_large5/MistralLarge5CpuExpertOps.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX2")
    set_source_files_properties(src/ops/MlxAffineCpuOps.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX2")
else()
    set_source_files_properties(src/ops/qwen4_exp/Qwen4ExpCpuExpertOps.cpp PROPERTIES COMPILE_FLAGS "-mavx2 -mfma")
    set_source_files_properties(src/ops/qwen4_exp/Qwen4ExpCpuExpertOpsAvx512.cpp PROPERTIES COMPILE_FLAGS "-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vbmi -mavx512vnni -mfma")
    set_source_files_properties(src/ops/mistral_large5/MistralLarge5CpuExpertOps.cpp PROPERTIES COMPILE_FLAGS "-mavx2 -mfma")
    set_source_files_properties(src/ops/MlxAffineCpuOps.cpp PROPERTIES COMPILE_FLAGS "-mavx2 -mfma")
endif()

add_library(AilaVisionMuseGlimmer STATIC ${VISION_MUSE_GLIMMER_SOURCES})
target_compile_definitions(AilaVisionMuseGlimmer PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaVisionMuseGlimmer PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaVisionMuseGlimmer PUBLIC AilaCoreOps)
target_include_directories(AilaVisionMuseGlimmer PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModelDense STATIC ${MODEL_DENSE_SOURCES})
target_compile_definitions(AilaModelDense PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelDense PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelDense PUBLIC AilaCoreOps AilaVisionMuseGlimmer)
if(AILA_ENABLE_ONEDNN_PREFILL)
    set(AILA_ONEDNN_ROOT "" CACHE PATH "oneDNN installation root (e.g. Intel oneAPI dnnl/latest)")
    if(WIN32 AND NOT AILA_ONEDNN_ROOT AND EXISTS "C:/Program Files (x86)/Intel/oneAPI/dnnl/latest")
        set(AILA_ONEDNN_ROOT "C:/Program Files (x86)/Intel/oneAPI/dnnl/latest")
    endif()
    find_path(AILA_ONEDNN_INCLUDE_DIR NAMES oneapi/dnnl/dnnl.hpp HINTS "${AILA_ONEDNN_ROOT}" PATH_SUFFIXES include)
    find_library(AILA_ONEDNN_LIB NAMES dnnl HINTS "${AILA_ONEDNN_ROOT}" PATH_SUFFIXES lib)
    if(AILA_ONEDNN_INCLUDE_DIR AND AILA_ONEDNN_LIB)
        message(STATUS "Aila: oneDNN prefill ENABLED (${AILA_ONEDNN_LIB})")
        target_compile_definitions(AilaModelDense PRIVATE AILA_HAS_ONEDNN_PREFILL=1)
        target_include_directories(AilaModelDense PRIVATE "${AILA_ONEDNN_INCLUDE_DIR}")
        target_link_libraries(AilaModelDense PUBLIC "${AILA_ONEDNN_LIB}")
    else()
        message(WARNING "AILA_ENABLE_ONEDNN_PREFILL=ON but oneDNN not found; building without it")
    endif()
endif()
target_include_directories(AilaModelDense PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaVisionQwen35 STATIC ${VISION_QWEN35_SOURCES})
target_compile_definitions(AilaVisionQwen35 PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaVisionQwen35 PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaVisionQwen35 PUBLIC AilaCoreOps)
target_include_directories(AilaVisionQwen35 PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModelQwen35 STATIC ${MODEL_QWEN35_SOURCES})
target_compile_definitions(AilaModelQwen35 PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelQwen35 PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelQwen35 PUBLIC AilaCoreOps AilaVisionQwen35)
target_include_directories(AilaModelQwen35 PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaMoeCache STATIC ${MOE_CACHE_SOURCES})
target_compile_definitions(AilaMoeCache PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaMoeCache PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaMoeCache PUBLIC AilaCore AilaSyclContext)
target_include_directories(AilaMoeCache PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModelQwen4ExpArena STATIC ${MODEL_QWEN4EXP_ARENA_SOURCES})
target_compile_definitions(AilaModelQwen4ExpArena PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelQwen4ExpArena PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelQwen4ExpArena PUBLIC AilaOpsQwen4Exp AilaMoeCache)
target_include_directories(AilaModelQwen4ExpArena PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModelQwen4Exp STATIC ${MODEL_QWEN4EXP_SOURCES})
target_compile_definitions(AilaModelQwen4Exp PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelQwen4Exp PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelQwen4Exp PUBLIC AilaModelQwen4ExpArena AilaVisionQwen35)
target_include_directories(AilaModelQwen4Exp PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModelAudio STATIC ${MODEL_AUDIO_SOURCES})
target_compile_definitions(AilaModelAudio PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelAudio PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelAudio PUBLIC AilaCoreOps)
target_include_directories(AilaModelAudio PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)
target_include_directories(AilaModelAudio PRIVATE
    "${PROJECT_SOURCE_DIR}/src/utils"
)

add_library(AilaModelDiffusion STATIC ${MODEL_DIFFUSION_SOURCES})
target_compile_definitions(AilaModelDiffusion PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelDiffusion PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelDiffusion PUBLIC AilaCoreOps)
target_include_directories(AilaModelDiffusion PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModelMistral5 STATIC ${MODEL_MISTRAL5_SOURCES})
target_compile_definitions(AilaModelMistral5 PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelMistral5 PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelMistral5 PUBLIC AilaCoreOps AilaMoeCache)
target_include_directories(AilaModelMistral5 PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModelDory2 STATIC ${MODEL_DORY2_SOURCES})
target_compile_definitions(AilaModelDory2 PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaModelDory2 PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaModelDory2 PUBLIC AilaCoreOps)
target_include_directories(AilaModelDory2 PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaDFlash2Draft STATIC
    src/ops/speculative/DFlash2L0Ops.cpp
    src/models/speculative/DFlash2DraftModel.cpp
)
target_compile_definitions(AilaDFlash2Draft PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaDFlash2Draft PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaDFlash2Draft PUBLIC AilaCoreOps AilaModelDense)
target_include_directories(AilaDFlash2Draft PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaDFlash2Runtime STATIC
    src/models/speculative/DFlash2Runtime.cpp
)
target_compile_definitions(AilaDFlash2Runtime PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaDFlash2Runtime PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaDFlash2Runtime PUBLIC AilaDFlash2Draft AilaModelDense AilaModelQwen35 AilaModelQwen4Exp)
target_include_directories(AilaDFlash2Runtime PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

# Public C API wrapper compiled once as a host-only (-fno-sycl) object library
# (PIC on Linux) so both AilaEngine (for static consumers such as Windows
# AilaWorker) and Linux AilaShared (guaranteeing default-visibility C API
# symbol exports without whole-archiving AilaEngine) share the exact object.
add_library(AilaApiObjects OBJECT src/api/aila_api.cpp)
target_compile_definitions(AilaApiObjects PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaApiObjects PRIVATE AilaHostOptions)
if(NOT WIN32)
    set_target_properties(AilaApiObjects PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
target_include_directories(AilaApiObjects PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/src/audio"
)

add_library(AilaEngine STATIC ${ENGINE_SOURCES})
target_sources(AilaEngine PRIVATE $<TARGET_OBJECTS:AilaApiObjects>)
target_compile_definitions(AilaEngine PRIVATE AILA_STATIC_LIB)
target_link_libraries(AilaEngine PRIVATE AilaSyclKernelOptions)
target_link_libraries(AilaEngine PUBLIC
    AilaInferenceCore
    AilaModelDense
    AilaModelQwen35
    AilaDFlash2Runtime
    AilaModelQwen4Exp
    AilaModelAudio
    AilaModelDiffusion
    AilaModelMistral5
    AilaModelDory2
)
target_include_directories(AilaEngine PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)

add_library(AilaModels ALIAS AilaEngine)

add_library(AilaLib INTERFACE)
target_link_libraries(AilaLib INTERFACE AilaEngine)

# ============================================================
# Bundled SYCL PCH (must remain in root directory scope)
# ============================================================
aila_configure_sycl_pch()
set(AILA_CORE_OPS_SYCL_PCH_SOURCES ${CORE_OPS_SOURCES})
list(REMOVE_ITEM AILA_CORE_OPS_SYCL_PCH_SOURCES
    src/ops/MlxAffineCpuOps.cpp
)
aila_enable_sycl_pch(AilaCoreOps SOURCES ${AILA_CORE_OPS_SYCL_PCH_SOURCES})

set(AILA_OPS_QWEN4EXP_SYCL_PCH_SOURCES ${OPS_QWEN4EXP_SOURCES})
list(REMOVE_ITEM AILA_OPS_QWEN4EXP_SYCL_PCH_SOURCES
    src/ops/qwen4_exp/Qwen4ExpCpuExpertOps.cpp
    src/ops/qwen4_exp/Qwen4ExpCpuExpertOpsAvx512.cpp
)
aila_enable_sycl_pch(AilaOpsQwen4Exp SOURCES ${AILA_OPS_QWEN4EXP_SYCL_PCH_SOURCES})

aila_enable_sycl_pch(AilaMoeCache SOURCES ${MOE_CACHE_SOURCES})
aila_enable_sycl_pch(AilaModelDense SOURCES ${MODEL_DENSE_SOURCES})

set(AILA_MODEL_MISTRAL5_SYCL_PCH_SOURCES ${MODEL_MISTRAL5_SOURCES})
list(REMOVE_ITEM AILA_MODEL_MISTRAL5_SYCL_PCH_SOURCES
    src/ops/mistral_large5/MistralLarge5CpuExpertOps.cpp
)
aila_enable_sycl_pch(AilaModelMistral5 SOURCES ${AILA_MODEL_MISTRAL5_SYCL_PCH_SOURCES})
aila_enable_sycl_pch(AilaModelDory2 SOURCES ${MODEL_DORY2_SOURCES})
aila_enable_sycl_pch(AilaVisionQwen35 SOURCES ${VISION_QWEN35_SOURCES})
aila_enable_sycl_pch(AilaModelQwen35 SOURCES ${MODEL_QWEN35_SOURCES})

set(AILA_QWEN4EXP_ARENA_SYCL_PCH_SOURCES ${MODEL_QWEN4EXP_ARENA_SOURCES})
list(REMOVE_ITEM AILA_QWEN4EXP_ARENA_SYCL_PCH_SOURCES
    src/models/qwen4_exp/Qwen4ExpExpertReader.cpp
)
aila_enable_sycl_pch(AilaModelQwen4ExpArena SOURCES ${AILA_QWEN4EXP_ARENA_SYCL_PCH_SOURCES})

aila_enable_sycl_pch(AilaModelQwen4Exp SOURCES ${MODEL_QWEN4EXP_SOURCES})
aila_enable_sycl_pch(AilaModelAudio SOURCES ${MODEL_AUDIO_SOURCES})
aila_enable_sycl_pch(AilaModelDiffusion SOURCES ${MODEL_DIFFUSION_SOURCES})
aila_enable_sycl_pch(AilaDFlash2Draft SOURCES src/ops/speculative/DFlash2L0Ops.cpp src/models/speculative/DFlash2DraftModel.cpp)
aila_enable_sycl_pch(AilaEngine SOURCES ${ENGINE_SOURCES})

# ============================================================
# Host-only IPC transport, runtime, protocol, client & worker core
# ============================================================
aila_define_ipc_transport_target(
    REPO_ROOT "${PROJECT_SOURCE_DIR}"
    TARGET_NAME AilaIpcTransport
    SIMDJSON_TARGET simdjson
    OPTIONS_TARGET AilaHostOptions
)

aila_define_host_runtime_target(
    REPO_ROOT "${PROJECT_SOURCE_DIR}"
    TARGET_NAME AilaHostRuntime
    IPC_TRANSPORT_TARGET AilaIpcTransport
    SIMDJSON_TARGET simdjson
    OPTIONS_TARGET AilaHostOptions
)

aila_define_ipc_protocol_target(
    REPO_ROOT "${PROJECT_SOURCE_DIR}"
    TARGET_NAME AilaInferenceProtocol
    IPC_TRANSPORT_TARGET AilaIpcTransport
    OPTIONS_TARGET AilaHostOptions
)

aila_define_inference_worker_core_target(
    REPO_ROOT "${PROJECT_SOURCE_DIR}"
    TARGET_NAME AilaInferenceWorkerCore
    PROTOCOL_TARGET AilaInferenceProtocol
    OPTIONS_TARGET AilaHostOptions
)

if(WIN32)
    aila_define_inference_client_target(
        REPO_ROOT "${PROJECT_SOURCE_DIR}"
        TARGET_NAME AilaInferenceClient
        PROTOCOL_TARGET AilaInferenceProtocol
        HOST_RUNTIME_TARGET AilaHostRuntime
        OPTIONS_TARGET AilaHostOptions
    )

    # Public asynchronous token ABI uses the same CRT as InferenceClient.
    # The old MT proxy remains a separate DLL with its unchanged ABI.
    add_library(AilaInference SHARED src/runtime/AilaInferenceApi.cpp)
    target_compile_definitions(AilaInference PRIVATE AILA_INFERENCE_BUILDING_DLL)
    target_include_directories(AilaInference PUBLIC "${PROJECT_SOURCE_DIR}/include")
    target_link_libraries(AilaInference PRIVATE AilaHostOptions AilaInferenceClient AilaBuildIdentity)
else()
    set_target_properties(
        aurex
        simdjson
        soxr
        AilaTraceProfile
        AilaChatJinja
        AilaCore
        AilaSyclContext
        AilaMoeCache
        AilaCoreOps
        AilaOpsQwen4Exp
        AilaInferenceCore
        AilaModelDense
        AilaVisionQwen35
        AilaVisionMuseGlimmer
        AilaModelQwen35
        AilaModelQwen4ExpArena
        AilaModelQwen4Exp
        AilaModelAudio
        AilaModelDiffusion
        AilaModelMistral5
        AilaModelDory2
        AilaDFlash2Draft
        AilaDFlash2Runtime
        AilaEngine
        AilaIpcTransport
        AilaHostRuntime
        AilaInferenceProtocol
        AilaInferenceWorkerCore
        PROPERTIES POSITION_INDEPENDENT_CODE ON
    )
endif()

# ============================================================
# Shared Library: AilaShared
# ============================================================
if(WIN32)
    add_library(AilaShared SHARED
        src/proxy/AilaProxyApi.cpp
        src/proxy/ProxyEngine.cpp
        src/proxy/ProxyLogging.cpp
        src/proxy/LegacyTextSession.cpp
        src/proxy/LegacyInferenceBridge.cpp
        src/utils/Tokenizer.cpp
        src/utils/ModelSpec.cpp
        src/base/Profiling.cpp
        ${AILA_HOST_CHAT_SOURCES}
        ${AILA_HOST_JINJA_SOURCES}
        src/runtime/RuntimeDirectory.cpp
        src/runtime/ChildEnvironment.cpp
        src/runtime/WorkerProcess.cpp
        src/runtime/V1MediaRpc.cpp
        src/ipc/IpcProtocol.cpp
        src/ipc/Win32Pipe.cpp
    )
    target_link_libraries(AilaShared PRIVATE AilaHostOptions simdjson_proxy AilaBuildIdentity Threads::Threads)
    target_include_directories(AilaShared PRIVATE "${PROJECT_SOURCE_DIR}/src/templates/jinja")
    set_target_properties(AilaShared PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
    # Link AilaShared directly against the PIC AilaEngine static library chain
    # instead of recompiling all sources a second time. Passing AilaApiObjects
    # directly ensures all AILA_API (visibility("default")) C API symbols from
    # src/api/aila_api.cpp are exported in libAilaShared.so.
    add_library(AilaShared SHARED $<TARGET_OBJECTS:AilaApiObjects>)
    target_link_libraries(AilaShared PUBLIC AilaEngine)
    target_link_libraries(AilaShared PRIVATE Threads::Threads)
endif()
target_compile_definitions(AilaShared PRIVATE AILA_BUILDING_DLL)
target_include_directories(AilaShared PUBLIC
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src"
)
set_target_properties(AilaShared PROPERTIES OUTPUT_NAME "AilaShared")

# ============================================================
# Executable: Aila
# ============================================================
add_executable(Aila src/main.cpp ${CLI_SOURCES})
target_compile_definitions(Aila PRIVATE AILA_STATIC_LIB)
target_include_directories(Aila PRIVATE "${PROJECT_SOURCE_DIR}/src/audio")
target_link_libraries(Aila PRIVATE AilaLib AilaSyclKernelOptions)
aila_enable_sycl_pch(Aila SOURCES src/main.cpp ${CLI_SOURCES})

# ============================================================
# Executable: AilaWorker
# ============================================================
if(WIN32)
    add_executable(AilaWorker
        src/worker/WorkerMain.cpp
        src/worker/CApiWorkerEngine.cpp
        src/worker/WorkerDispatcher.cpp
        src/worker/InferenceWorkerMain.cpp
        src/worker/SharedInferenceEngine.cpp
    )
    target_compile_definitions(AilaWorker PRIVATE AILA_STATIC_LIB)
    target_include_directories(AilaWorker PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_SOURCE_DIR}/src"
    )
    target_link_directories(AilaWorker PRIVATE "${AILA_COMPILER_ROOT}/lib")
    target_link_libraries(AilaWorker PRIVATE AilaLib AilaPreciseFpOptions simdjson AilaBuildIdentity AilaInferenceWorkerCore AilaIpcTransport bcrypt)
else()
    # Linux isolated inference Worker for AilaServer: IPC v2 over inherited
    # POSIX pipe descriptors. The legacy v1 whole-request protocol is Windows-only.
    add_executable(AilaWorker
        src/worker/WorkerMain.cpp
        src/worker/InferenceWorkerMain.cpp
        src/worker/SharedInferenceEngine.cpp
    )
    target_compile_definitions(AilaWorker PRIVATE AILA_STATIC_LIB)
    target_include_directories(AilaWorker PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_SOURCE_DIR}/src"
    )
    target_link_libraries(AilaWorker PRIVATE
        AilaLib AilaPreciseFpOptions simdjson AilaBuildIdentity AilaInferenceWorkerCore AilaIpcTransport Threads::Threads)
    message(STATUS "AilaWorker build identity: ${AILA_BUILD_ID}")
endif()
