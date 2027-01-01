#include "utils/ModelSpec.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using aila::modelspec::ClassifyValidatedModelSpec;
using aila::modelspec::ModelQuantValidationOptions;
using aila::modelspec::QuantizationTier;
using aila::modelspec::ValidateModelSpecForLoad;
using aila::modelspec::ValidateSharedModelSpec;

int gFailures = 0;

void Expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++gFailures;
    }
}

ModelSpec MakeSpec(ModelFamily family, const std::string& modelType = "") {
    ModelSpec spec;
    spec.family = family;
    spec.model_type = modelType;
    return spec;
}

QuantizationConfig MakeBnbNf4(const std::string& computeDtype = "float16",
                              const std::string& quantType = "nf4",
                              const std::string& storage = "uint8") {
    QuantizationConfig q;
    q.quant_method = "bitsandbytes";
    q.load_in_4bit = true;
    q.bnb_4bit_quant_type = quantType;
    q.bnb_4bit_compute_dtype = computeDtype;
    q.bnb_4bit_quant_storage = storage;
    return q;
}

QuantizationConfig MakeMlxAffine(int bits, int groupSize) {
    QuantizationConfig q;
    q.quant_method = "mlx_affine";
    q.mode = "affine";
    q.bits = bits;
    q.group_size = groupSize;
    q.load_in_4bit = (bits == 4);
    q.load_in_8bit = (bits == 8);
    return q;
}

QuantizationConfig MakeMlxMxfp4() {
    QuantizationConfig q;
    q.quant_method = "mlx_mxfp4";
    q.mode = "mxfp4";
    q.bits = 4;
    q.group_size = 32;
    q.load_in_4bit = true;
    return q;
}

void TestBnb4MetadataEnforcement() {
    const ModelQuantValidationOptions opts{};
    std::string err;
    QuantizationTier tier = QuantizationTier::None;

    // 1. Valid BNB4 NF4 with empty or uint8 storage and float16 compute.
    {
        auto spec = MakeSpec(ModelFamily::Qwen3Dense, "qwen3");
        spec.quantization = MakeBnbNf4("float16", "nf4", "");
        Expect(ValidateModelSpecForLoad(spec, opts, &err), "Qwen3Dense BNB4 empty storage should pass: " + err);
        Expect(ClassifyValidatedModelSpec(spec, opts, &tier, &err) && tier == QuantizationTier::BnbNf4,
               "Qwen3Dense BNB4 should classify as BnbNf4");
    }

    // 2. Reject non-NF4 quant_type (e.g. fp4 or empty).
    for (const char* badType : {"fp4", ""}) {
        auto spec = MakeSpec(ModelFamily::Qwen3Dense, "qwen3");
        spec.quantization = MakeBnbNf4("float16", badType, "uint8");
        Expect(!ValidateModelSpecForLoad(spec, opts, &err),
               std::string("BNB4 quant_type=") + badType + " must be rejected");
        Expect(!ClassifyValidatedModelSpec(spec, opts, &tier, &err) && tier == QuantizationTier::None,
               std::string("ClassifyValidatedModelSpec must reject BNB4 quant_type=") + badType);
    }

    // 3. Reject non-uint8 quant_storage.
    {
        auto spec = MakeSpec(ModelFamily::Qwen3Dense, "qwen3");
        spec.quantization = MakeBnbNf4("float16", "nf4", "float32");
        Expect(!ValidateModelSpecForLoad(spec, opts, &err), "BNB4 non-uint8 storage must be rejected");
    }

    // 4. Reject bfloat16 compute on Qwen3Dense, Qwen3ASR, Qwen3ForceAligner; allow on DiffusionGemma, Qwen4Exp, Qwen35Hybrid.
    for (ModelFamily fam : {ModelFamily::Qwen3Dense, ModelFamily::Qwen3ASR, ModelFamily::Qwen3ForceAligner}) {
        auto spec = MakeSpec(fam);
        spec.quantization = MakeBnbNf4("bfloat16");
        Expect(!ValidateModelSpecForLoad(spec, opts, &err),
               "bfloat16 compute dtype must be rejected for Qwen3Dense/ASR/ForceAligner");
    }
    for (ModelFamily fam : {ModelFamily::DiffusionGemma, ModelFamily::Qwen4Exp, ModelFamily::Qwen35Hybrid}) {
        auto spec = MakeSpec(fam);
        spec.quantization = MakeBnbNf4("bfloat16");
        Expect(ValidateModelSpecForLoad(spec, opts, &err),
               "bfloat16 compute dtype must be accepted for DiffusionGemma/Qwen4Exp/Qwen35Hybrid: " + err);
    }
}

void TestMlxAffineBounds() {
    const ModelQuantValidationOptions opts{};
    std::string err;
    QuantizationTier tier = QuantizationTier::None;

    // Qwen3Dense & Qwen35Hybrid: bits in {2,3,4,5,6,8}, group_size in {32,64,128}.
    for (int bits : {2, 3, 4, 5, 6, 8}) {
        for (int gs : {32, 64, 128}) {
            auto q3 = MakeSpec(ModelFamily::Qwen3Dense, "qwen3");
            q3.quantization = MakeMlxAffine(bits, gs);
            Expect(ValidateModelSpecForLoad(q3, opts, &err), "Qwen3Dense MLX valid bits/gs should pass: " + err);

            auto q35 = MakeSpec(ModelFamily::Qwen35Hybrid, "qwen3_5");
            q35.quantization = MakeMlxAffine(bits, gs);
            Expect(ValidateModelSpecForLoad(q35, opts, &err), "Qwen35Hybrid MLX valid bits/gs should pass: " + err);
        }
    }

    // Invalid group_size (16, 256) rejected.
    for (int badGs : {16, 256}) {
        auto q3 = MakeSpec(ModelFamily::Qwen3Dense, "qwen3");
        q3.quantization = MakeMlxAffine(4, badGs);
        Expect(!ValidateModelSpecForLoad(q3, opts, &err), "MLX invalid group_size must be rejected");
        Expect(!ClassifyValidatedModelSpec(q3, opts, &tier, &err) && tier == QuantizationTier::None,
               "ClassifyValidatedModelSpec must reject invalid MLX group_size");
    }

    // Qwen4Exp & MuseGlimmer: strictly bits == 4 && group_size == 64.
    for (ModelFamily fam : {ModelFamily::Qwen4Exp, ModelFamily::MuseGlimmer}) {
        auto ok = MakeSpec(fam);
        ok.quantization = MakeMlxAffine(4, 64);
        Expect(ValidateModelSpecForLoad(ok, opts, &err), "Qwen4Exp/MuseGlimmer MLX 4-bit g64 must pass: " + err);
        Expect(ValidateSharedModelSpec(ok, fam, false, opts, &err),
               "ValidateSharedModelSpec Qwen4Exp/MuseGlimmer MLX 4-bit g64 must pass: " + err);

        auto badBits = MakeSpec(fam);
        badBits.quantization = MakeMlxAffine(8, 64);
        Expect(!ValidateModelSpecForLoad(badBits, opts, &err), "Qwen4Exp/MuseGlimmer MLX 8-bit must be rejected");
        Expect(!ValidateSharedModelSpec(badBits, fam, false, opts, &err),
               "ValidateSharedModelSpec must reject Qwen4Exp/MuseGlimmer MLX 8-bit");

        auto badGs = MakeSpec(fam);
        badGs.quantization = MakeMlxAffine(4, 32);
        Expect(!ValidateModelSpecForLoad(badGs, opts, &err), "Qwen4Exp/MuseGlimmer MLX g32 must be rejected");
        Expect(!ValidateSharedModelSpec(badGs, fam, false, opts, &err),
               "ValidateSharedModelSpec must reject Qwen4Exp/MuseGlimmer MLX g32");
    }

    // Dory2: group_size == 64 (valid bits), reject group_size == 32 or 128.
    {
        auto d2Ok = MakeSpec(ModelFamily::Dory2, "dory2");
        d2Ok.quantization = MakeMlxAffine(4, 64);
        Expect(ValidateModelSpecForLoad(d2Ok, opts, &err), "Dory2 MLX g64 must pass: " + err);

        auto d2Bad = MakeSpec(ModelFamily::Dory2, "dory2");
        d2Bad.quantization = MakeMlxAffine(4, 128);
        Expect(!ValidateModelSpecForLoad(d2Bad, opts, &err), "Dory2 MLX g128 must be rejected");
    }
}

void TestExactHybridSpecsAndLinearDeltaGate() {
    std::string err;
    const ModelQuantValidationOptions allowDelta{true};
    const ModelQuantValidationOptions denyDelta{false};

    // Non-exact Qwen35Hybrid spec rejected for unquantized, BNB4, and MLX affine.
    {
        auto badQ35 = MakeSpec(ModelFamily::Qwen35Hybrid, "qwen3_5");
        badQ35.qwen35_text.hidden_size = 1234;
        Expect(!ValidateModelSpecForLoad(badQ35, allowDelta, &err),
               "Non-exact unquantized Qwen35Hybrid must be rejected");

        badQ35.quantization = MakeBnbNf4("float16");
        Expect(!ValidateModelSpecForLoad(badQ35, allowDelta, &err),
               "Non-exact BNB4 Qwen35Hybrid must be rejected");

        badQ35.quantization = MakeMlxAffine(4, 64);
        Expect(!ValidateModelSpecForLoad(badQ35, allowDelta, &err),
               "Non-exact MLX Qwen35Hybrid must be rejected");
    }

    // allowQwen35LinearDelta == false rejects quantized Qwen35Hybrid (and shared-model Qwen35Hybrid).
    {
        auto q35Bnb = MakeSpec(ModelFamily::Qwen35Hybrid, "qwen3_5");
        q35Bnb.quantization = MakeBnbNf4("float16");
        Expect(ValidateModelSpecForLoad(q35Bnb, allowDelta, &err), "Exact Qwen35Hybrid BNB4 with delta=1 must pass");
        Expect(!ValidateModelSpecForLoad(q35Bnb, denyDelta, &err), "Exact Qwen35Hybrid BNB4 with delta=0 must fail");

        auto q35Mlx = MakeSpec(ModelFamily::Qwen35Hybrid, "qwen3_5");
        q35Mlx.quantization = MakeMlxAffine(4, 64);
        Expect(ValidateModelSpecForLoad(q35Mlx, allowDelta, &err), "Exact Qwen35Hybrid MLX with delta=1 must pass");
        Expect(!ValidateModelSpecForLoad(q35Mlx, denyDelta, &err), "Exact Qwen35Hybrid MLX with delta=0 must fail");

        auto q35Bf16 = MakeSpec(ModelFamily::Qwen35Hybrid, "qwen3_5");
        Expect(!ValidateSharedModelSpec(q35Bf16, ModelFamily::Qwen35Hybrid, true, denyDelta, &err),
               "Shared-model Qwen35Hybrid BF16 with delta=0 must fail");
    }

    // Non-exact Qwen4Exp spec rejected for both BNB4 and MLX affine.
    {
        auto badQ4 = MakeSpec(ModelFamily::Qwen4Exp, "qwen4_moe");
        badQ4.qwen4exp_text.hidden_size = 2048; // mismatch with 48 layers (80B has 2560, 35B has 40 layers)
        badQ4.quantization = MakeBnbNf4("float16");
        Expect(!ValidateModelSpecForLoad(badQ4, allowDelta, &err), "Non-exact Qwen4Exp BNB4 must be rejected");

        badQ4.quantization = MakeMlxAffine(4, 64);
        Expect(!ValidateModelSpecForLoad(badQ4, allowDelta, &err), "Non-exact Qwen4Exp MLX must be rejected");
    }
}

void TestAudioAndVisionFamilies() {
    const ModelQuantValidationOptions opts{};
    std::string err;
    QuantizationTier tier = QuantizationTier::None;

    // Qwen3ASR & Qwen3ForceAligner: unquantized and BNB4 NF4 float16 allowed; BNB4 bf16 & MLX rejected.
    for (ModelFamily fam : {ModelFamily::Qwen3ASR, ModelFamily::Qwen3ForceAligner}) {
        auto dense = MakeSpec(fam, "qwen3_asr");
        Expect(ClassifyValidatedModelSpec(dense, opts, &tier, &err) && tier == QuantizationTier::Unquantized,
               "Unquantized ASR/ForceAligner must pass");

        auto bnb = MakeSpec(fam, "qwen3_asr");
        bnb.quantization = MakeBnbNf4("float16");
        Expect(ClassifyValidatedModelSpec(bnb, opts, &tier, &err) && tier == QuantizationTier::BnbNf4,
               "BNB4 float16 ASR/ForceAligner must pass");

        auto mlx = MakeSpec(fam, "qwen3_asr");
        mlx.quantization = MakeMlxAffine(4, 64);
        Expect(!ValidateModelSpecForLoad(mlx, opts, &err), "MLX ASR/ForceAligner must be rejected");
    }

    // Qwen3TTS, VoxCPM2, Yolo26: unquantized allowed; any quantization rejected.
    for (ModelFamily fam : {ModelFamily::Qwen3TTS, ModelFamily::VoxCPM2, ModelFamily::Yolo26}) {
        auto dense = MakeSpec(fam);
        Expect(ClassifyValidatedModelSpec(dense, opts, &tier, &err) && tier == QuantizationTier::Unquantized,
               "Unquantized TTS/VoxCPM2/Yolo26 must pass");

        auto bnb = MakeSpec(fam);
        bnb.quantization = MakeBnbNf4("float16");
        Expect(!ValidateModelSpecForLoad(bnb, opts, &err), "Quantized BNB4 TTS/VoxCPM2/Yolo26 must be rejected");

        auto mlx = MakeSpec(fam);
        mlx.quantization = MakeMlxAffine(4, 64);
        Expect(!ValidateModelSpecForLoad(mlx, opts, &err), "Quantized MLX TTS/VoxCPM2/Yolo26 must be rejected");
    }
}

void TestQuantizedOnlyFamiliesAndErrorText() {
    const ModelQuantValidationOptions opts{};
    std::string err;

    // Quantized-only families must reject unquantized checkpoints.
    for (ModelFamily fam : {ModelFamily::Qwen4Exp, ModelFamily::MuseGlimmer,
                            ModelFamily::MistralLarge5, ModelFamily::DiffusionGemma}) {
        auto dense = MakeSpec(fam);
        Expect(!ValidateModelSpecForLoad(dense, opts, &err),
               "Unquantized checkpoint on quantized-only family must be rejected");
    }

    // MistralLarge5 MXFP4 accepted; MXFP4 on non-MistralLarge5 rejected.
    {
        auto ml5 = MakeSpec(ModelFamily::MistralLarge5, "mistral_large5");
        ml5.quantization = MakeMlxMxfp4();
        QuantizationTier tier = QuantizationTier::None;
        Expect(ClassifyValidatedModelSpec(ml5, opts, &tier, &err) && tier == QuantizationTier::MlxMxfp4,
               "MistralLarge5 MXFP4 must pass");

        auto q3Mxfp4 = MakeSpec(ModelFamily::Qwen3Dense, "qwen3");
        q3Mxfp4.quantization = MakeMlxMxfp4();
        Expect(!ValidateModelSpecForLoad(q3Mxfp4, opts, &err), "MXFP4 on Qwen3Dense must be rejected");
    }

    // Unknown family rejected.
    {
        auto unknown = MakeSpec(ModelFamily::Unknown, "mystery");
        Expect(!ValidateModelSpecForLoad(unknown, opts, &err), "Unknown family must be rejected");
    }

    // Updated non-stale BNB4 error message lists Qwen4Exp, DiffusionGemma, Qwen3ASR, Qwen3ForceAligner.
    {
        auto ttsBnb = MakeSpec(ModelFamily::Qwen3TTS, "qwen3_tts");
        ttsBnb.quantization = MakeBnbNf4("float16");
        err.clear();
        Expect(!ValidateModelSpecForLoad(ttsBnb, opts, &err), "Qwen3TTS BNB4 must fail");
        Expect(err.find("Qwen4Exp") != std::string::npos &&
               err.find("DiffusionGemma") != std::string::npos &&
               err.find("Qwen3ASR") != std::string::npos &&
               err.find("Qwen3ForceAligner") != std::string::npos,
               "BNB4 unsupported-family error text must list all supported families, got: " + err);
    }

    // Updated non-stale MLX affine error message lists Dory2.
    {
        auto dgMlx = MakeSpec(ModelFamily::DiffusionGemma, "diffusion_gemma");
        dgMlx.quantization = MakeMlxAffine(4, 64);
        err.clear();
        Expect(!ValidateModelSpecForLoad(dgMlx, opts, &err), "DiffusionGemma MLX must fail");
        Expect(err.find("Dory2") != std::string::npos,
               "MLX affine unsupported-family error text must list Dory2, got: " + err);
    }
}

} // namespace

int main() {
    TestBnb4MetadataEnforcement();
    TestMlxAffineBounds();
    TestExactHybridSpecsAndLinearDeltaGate();
    TestAudioAndVisionFamilies();
    TestQuantizedOnlyFamiliesAndErrorText();

    if (gFailures > 0) {
        std::cerr << "ModelQuantPolicyTests FAILED with " << gFailures << " failure(s).\n";
        return 1;
    }
    std::cout << "ModelQuantPolicyTests PASS\n";
    return 0;
}
