#!/usr/bin/env python3
"""Zero-GPU unit tests for scripts/verify.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import verify

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


class VerifyModelInferenceTests(unittest.TestCase):
    def test_infer_all_model_families_including_dflash2_disambiguation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = {
                "q3": ({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}, "qwen3"),
                "q35": ({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}, "qwen35"),
                "q4": ({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]}, "qwen4_exp"),
                "mg": ({"model_type": "muse_glimmer", "architectures": ["MuseGlimmerForConditionalGeneration"]}, "muse_glimmer"),
                "ml5": ({"model_type": "mistral_large5", "architectures": ["MistralLarge5ForConditionalGeneration"]}, "mistral_large5"),
                "d2_mt": ({"model_type": "dory2", "architectures": ["Dory2ForCausalLM"]}, "dory2"),
                "d2_arch": ({"model_type": "custom", "architectures": ["Dory2ForCausalLM"]}, "dory2"),
                # DFlash2 uses model_type="qwen3" but architecture="DFlash2DraftModel"
                "df2": ({"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]}, "dflash2"),
            }
            for sub, (cfg, expected) in cases.items():
                mdir = root / sub
                _write_json(mdir / "config.json", cfg)
                self.assertEqual(verify.infer_model_family(mdir), expected)

            vox = root / "vox"
            vox.mkdir()
            (vox / "audiovae.pth").write_bytes(b"fake")
            (vox / "model.safetensors").write_bytes(b"fake")
            self.assertEqual(verify.infer_model_family(vox), "voxcpm2")

            vox_sidecar = root / "VoxCPM2-aila"
            vox_sidecar.mkdir()
            (vox_sidecar / "vae_f32.safetensors").write_bytes(b"fake")
            self.assertIsNone(verify.infer_model_family(vox_sidecar))

            yolo = root / "yolo"
            yolo.mkdir()
            (yolo / "yolo26n.safetensors").write_bytes(b"fake")
            self.assertEqual(verify.infer_model_family(yolo), "yolo26")


class VerifyEnvAndPlanningTests(unittest.TestCase):
    def test_build_gpu_env_enforces_sycl_cache_and_warmup_policy(self) -> None:
        env = verify.build_gpu_env({"SYCL_CACHE_PERSISTENT": "1", "AILA_INIT_WARMUP": "0"}, gpu_mask="0,1")
        self.assertEqual(env["SYCL_CACHE_PERSISTENT"], "0")
        self.assertEqual(env["UR_L0_USE_COPY_ENGINE"], "1")
        self.assertEqual(env["ZE_AFFINITY_MASK"], "0,1")
        self.assertNotIn("AILA_INIT_WARMUP", env)

        kept = verify.build_gpu_env({"SYCL_CACHE_PERSISTENT": "1", "AILA_KEEP_SYCL_CACHE_PERSISTENT": "1"})
        self.assertEqual(kept["SYCL_CACHE_PERSISTENT"], "1")

        with self.assertRaises(ValueError):
            verify.build_gpu_env({}, extra_env={"AILA_INIT_WARMUP": "0"})

    def test_plan_steps_for_qwen4_exp_and_muse_glimmer(self) -> None:
        bdir = Path("/tmp/build-aot")
        sdir = Path("/tmp/build-server")
        mdir = Path("/tmp/fake-model")

        fast_steps = verify.plan_steps("qwen4_exp", "fast", bdir, sdir, None, is_win=False)
        self.assertEqual(len(fast_steps), 6)
        self.assertTrue(any("--all" in s.cmd for s in fast_steps if "AilaGdnChunkTests" in s.name))

        real_steps = verify.plan_steps("qwen4_exp", "real", bdir, sdir, mdir, is_win=False)
        self.assertEqual(len(real_steps), 4)
        self.assertEqual(real_steps[0].env_overrides.get("AILA_QWEN4EXP_MODEL_DIR"), str(mdir))

        mg_server = verify.plan_steps("muse_glimmer", "server", bdir, sdir, mdir, is_win=True)
        self.assertEqual(len(mg_server), 1)
        self.assertEqual(mg_server[0].meta["context"], 4096)
        self.assertEqual(mg_server[0].meta["batch"], 2)
        self.assertTrue(mg_server[0].meta["server_bin"].endswith("AilaServer.exe"))

    def test_dry_run_cli_with_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "MuseGlimmer"
            _write_json(mdir / "config.json", {"model_type": "muse_glimmer"})
            manifest = root / "models.json"
            _write_json(manifest, {"models": {"muse_glimmer": str(mdir)}})
            report = root / "out.json"

            rc = verify.main([
                "run",
                "--family", "muse_glimmer",
                "--tier", "all",
                "--models-file", str(manifest),
                "--output", str(report),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])
            self.assertGreaterEqual(len(data["results"]), 4)
            self.assertTrue(all(r["status"] == "DRY_RUN" for r in data["results"]))

    def test_plan_steps_and_dry_run_for_dory2(self) -> None:
        bdir = Path("/tmp/build-aot")
        sdir = Path("/tmp/build-server")
        mdir = Path("/tmp/fake-dory2")

        spec = verify.FAMILY_SPECS["dory2"]
        self.assertEqual(spec.modality, "llm")
        self.assertEqual(spec.env_vars, ("AILA_DORY2_MODEL_DIR",))
        self.assertEqual(spec.default_context, 2048)
        self.assertEqual(spec.default_batch, 1)
        self.assertFalse(spec.supports_server_batch)
        self.assertEqual(spec.fast_targets, ("AilaSessionMemoryTests",))
        self.assertEqual(spec.real_targets, ("Aila",))

        fast_steps = verify.plan_steps("dory2", "fast", bdir, sdir, None, is_win=False)
        self.assertEqual([s.name for s in fast_steps], ["dory2:fast:AilaSessionMemoryTests"])

        all_steps = verify.plan_steps("dory2", "all", bdir, sdir, mdir, is_win=False)
        self.assertEqual(
            [s.kind for s in all_steps],
            ["exec", "cli_smoke", "server_batch", "bench"],
        )
        server_step = [s for s in all_steps if s.kind == "server_batch"][0]
        self.assertEqual(server_step.meta["context"], 2048)
        self.assertEqual(server_step.meta["batch"], 1)
        self.assertFalse(server_step.meta["supports_server_batch"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dory_dir = root / "Dory2-4B"
            _write_json(dory_dir / "config.json", {"model_type": "dory2", "architectures": ["Dory2ForCausalLM"]})
            manifest = root / "models.json"
            _write_json(manifest, {"models": {"dory2": str(dory_dir)}})
            report = root / "dory2-out.json"

            rc = verify.main([
                "run",
                "--family", "dory2",
                "--tier", "all",
                "--models-file", str(manifest),
                "--output", str(report),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])
            self.assertEqual(len(data["results"]), 4)
            self.assertTrue(all(r["status"] == "DRY_RUN" for r in data["results"]))

    def test_infer_model_quant_and_mlx_step_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q3_mlx = root / "q3_mlx"
            _write_json(q3_mlx / "config.json", {"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}})
            q4_nf4 = root / "q4_nf4"
            _write_json(q4_nf4 / "config.json", {
                "model_type": "qwen4_moe",
                "quantization_config": {"quant_method": "bitsandbytes", "bnb_4bit_quant_type": "nf4"},
            })
            q3_dense = root / "q3_dense"
            _write_json(q3_dense / "config.json", {"model_type": "qwen3"})

            self.assertEqual(verify.infer_model_quant(q3_mlx), "mlx")
            self.assertEqual(verify.infer_model_quant(q4_nf4), "bnb_nf4")
            self.assertEqual(verify.infer_model_quant(q3_dense), "dense")

            q3_nf4 = root / "q3_nf4"
            _write_json(q3_nf4 / "config.json", {
                "model_type": "qwen3",
                "quantization_config": {"quant_method": "bitsandbytes", "bnb_4bit_quant_type": "nf4"},
            })
            q35_dense = root / "q35_dense"
            _write_json(q35_dense / "config.json", {"model_type": "qwen3_5"})
            q35_nf4 = root / "q35_nf4"
            _write_json(q35_nf4 / "config.json", {
                "model_type": "qwen3_5",
                "quantization_config": {"quant_method": "bitsandbytes", "bnb_4bit_quant_type": "nf4"},
            })
            q35_mlx = root / "q35_mlx"
            _write_json(q35_mlx / "config.json", {"model_type": "qwen3_5", "quantization": {"group_size": 64, "bits": 4}})

            bdir = Path("/tmp/build-aot")
            sdir = Path("/tmp/build-server")
            # Qwen3SessionTests is NF4-only; dense and MLX fall back to cli_smoke
            mlx_steps = verify.plan_steps("qwen3", "real", bdir, sdir, q3_mlx, is_win=False)
            self.assertEqual([s.kind for s in mlx_steps], ["cli_smoke"])
            dense_steps = verify.plan_steps("qwen3", "real", bdir, sdir, q3_dense, is_win=False)
            self.assertEqual([s.kind for s in dense_steps], ["cli_smoke"])
            nf4_steps = verify.plan_steps("qwen3", "real", bdir, sdir, q3_nf4, is_win=False)
            self.assertTrue(any("AilaQwen3SessionTests" in s.name for s in nf4_steps))

            # Qwen35SessionTests passes --storage bf16 for dense, --storage nf4 for NF4, and skips MLX
            q35_dense_steps = verify.plan_steps("qwen35", "real", bdir, sdir, q35_dense, is_win=False)
            q35_dense_sess = [s for s in q35_dense_steps if "AilaQwen35SessionTests" in s.name]
            self.assertEqual(len(q35_dense_sess), 1)
            self.assertIn("--storage", q35_dense_sess[0].cmd)
            self.assertIn("bf16", q35_dense_sess[0].cmd)

            q35_nf4_steps = verify.plan_steps("qwen35", "real", bdir, sdir, q35_nf4, is_win=False)
            q35_nf4_sess = [s for s in q35_nf4_steps if "AilaQwen35SessionTests" in s.name]
            self.assertEqual(len(q35_nf4_sess), 1)
            self.assertIn("nf4", q35_nf4_sess[0].cmd)

            q35_mlx_steps = verify.plan_steps("qwen35", "real", bdir, sdir, q35_mlx, is_win=False)
            self.assertEqual([s.kind for s in q35_mlx_steps], ["cli_smoke"])

    def test_default_build_dir_matches_aila_profiles(self) -> None:
        self.assertEqual(verify.default_build_dir("dev", is_win=True), "build-dev")
        self.assertEqual(verify.default_build_dir("dev-aot", is_win=True), "build-aot")
        self.assertEqual(verify.default_build_dir("release", is_win=True), "build-release")
        self.assertEqual(verify.default_build_dir("dev", is_win=False), "build-dg2")
        self.assertEqual(verify.default_build_dir("dev-aot", is_win=False), "build-dg2")
        self.assertEqual(verify.default_build_dir("release", is_win=False), "build-dg2-release")

    def test_yolo26_smoke_writes_valid_bmp_and_guards_non_windows(self) -> None:
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bmp = root / "test.bmp"
            verify._write_synthetic_bmp(bmp, 64, 64)
            raw = bmp.read_bytes()
            self.assertEqual(raw[:2], b"BM")
            self.assertEqual(len(raw), 54 + 64 * 64 * 3)

            step = verify.VerificationStep(
                name="yolo26:real:smoke",
                family="yolo26",
                tier="real",
                kind="yolo26_smoke",
                cmd=[str(root / "AilaYolo26Tests.exe"), "--model", str(root)],
            )
            with mock.patch.object(verify, "IS_WIN", False):
                res = verify._run_yolo26_smoke(step, {}, root)
            self.assertEqual(res.status, "FAIL")
            self.assertIn("Windows WIC", res.detail)

            fake_exe = root / "AilaYolo26Tests.exe"
            fake_exe.write_bytes(b"stub")
            captured = {}
            def fake_run(cmd, **_kwargs):
                captured["cmd"] = cmd
                return mock.Mock(returncode=0, stdout="ok", stderr="")
            with mock.patch.object(verify, "IS_WIN", True), mock.patch.object(verify.subprocess, "run", side_effect=fake_run):
                res = verify._run_yolo26_smoke(step, {}, root)
            self.assertEqual(res.status, "PASS")
            self.assertTrue(captured["cmd"][-1].endswith(".bmp"))
            self.assertTrue(Path(captured["cmd"][-1]).read_bytes().startswith(b"BM"))

    def test_all_registered_fast_targets_exist_in_cmake(self) -> None:
        cm = (REPO_ROOT / "tests" / "CMakeLists.txt").read_text(encoding="utf-8")
        for fam, spec in verify.FAMILY_SPECS.items():
            for tgt in spec.fast_targets:
                self.assertIn(tgt, cm, f"fast_target {tgt} for family {fam} missing from tests/CMakeLists.txt")

    def test_is_health_ready_matches_aila_server_contract(self) -> None:
        self.assertTrue(verify.is_health_ready(200, {"status": "ok", "initializing": False}))
        self.assertTrue(verify.is_health_ready(200, {"status": "degraded", "initializing": False}))
        self.assertTrue(verify.is_health_ready(200, {"ready": True}))
        self.assertFalse(verify.is_health_ready(200, {"status": "ok", "initializing": True}))
        self.assertFalse(verify.is_health_ready(503, {"status": "initializing", "initializing": True}))

    def test_parse_bench_metrics_parses_aila_bench_table(self) -> None:
        sample = """
========================================
  Benchmark Results
  Decode mode: greedy
========================================
  test          tokens         tok/s        ms/tok        ms/run        stddev
  --------------------------------------------------------------------------
  pp               512       7464.34          0.13         68.59          0.00
  tg                64        287.20          3.48        222.84          0.00
  ttft             513             -             -         72.07             -
========================================
"""
        m = verify.parse_bench_metrics(sample)
        self.assertAlmostEqual(m["prefill_tok_s"], 7464.34)
        self.assertAlmostEqual(m["decode_tok_s"], 287.20)
        self.assertAlmostEqual(m["ttft_ms"], 72.07)

    def test_no_personal_paths_in_verify_files(self) -> None:
        for rel in ("scripts/verify.py", "scripts/verify-models.example.json"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("D:/QwenModels", txt)
            self.assertNotIn("D:/OtherModels", txt)
            self.assertNotIn("build-refactor", txt)



    def test_production_timing_strips_diagnostics_and_parsers_work(self) -> None:
        env = verify.build_gpu_env(
            {
                "AILA_DEBUG_TOKEN_IDS": "1",
                "AILA_PROFILE_STEPS": "1",
                "AILA_Q4E_WORK_SUMMARY": "1",
                "AILA_Q4E_HOTSET_PROFILE": "keep.profile",
                "UR_LOG_LEVEL": "debug",
            },
            production_timing=True,
        )
        self.assertNotIn("AILA_DEBUG_TOKEN_IDS", env)
        self.assertNotIn("AILA_PROFILE_STEPS", env)
        self.assertNotIn("AILA_Q4E_WORK_SUMMARY", env)
        self.assertNotIn("UR_LOG_LEVEL", env)
        self.assertEqual(env["AILA_Q4E_HOTSET_PROFILE"], "keep.profile")
        self.assertEqual(verify.parse_int_list(["1024,2048", "4096"]), [1024, 2048, 4096])
        self.assertEqual(verify.parse_env_overrides(["A=1", "B=x=y"]), {"A": "1", "B": "x=y"})

    def test_infer_int4sym_and_muse_glimmer_pp_vision_planning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "Muse-INT4Sym"
            _write_json(mdir / "config.json", {
                "model_type": "muse_glimmer",
                "quantization_config": {"quant_method": "aila_int4sym"},
            })
            self.assertEqual(verify.infer_model_quant(mdir), "int4sym")
            bdir = Path(tmp) / "build-aot"
            sdir = Path(tmp) / "build-server"
            real_steps = verify.plan_steps(
                "muse_glimmer", "real", bdir, sdir, mdir,
                pp_devices="0,1", pp_split="26,26",
                dflash2_model=Path(tmp) / "draft", dflash2_quant="int4sym-all",
                kvqsa_model=Path(tmp) / "kvqsa", kvqsa_topk=256,
                vision=True, is_win=True,
            )
            kinds = [s.kind for s in real_steps]
            self.assertEqual(kinds, ["cli_smoke", "cli_vision_smoke"])
            self.assertIn("--pp-devices", real_steps[0].cmd)
            self.assertIn("--dflash2-quant", real_steps[0].cmd)
            self.assertEqual(real_steps[0].env_overrides.get("AILA_MUSE_KVQSA_TOPK"), "256")
            self.assertEqual(real_steps[1].env_overrides.get("AILA_MUSE_VISION"), "1")

            srv_steps = verify.plan_steps(
                "muse_glimmer", "server", bdir, sdir, mdir,
                batch=8, decode_batch_size=4,
                context_probe=[2048, 6000], cancel_recover=True,
                pp_devices="0,1", pp_split="30,22", is_win=True,
            )
            self.assertEqual(len(srv_steps), 1)
            meta = srv_steps[0].meta
            self.assertEqual(meta["batch"], 8)
            self.assertEqual(meta["decode_batch_size"], 4)
            self.assertEqual(meta["context_probe"], [2048, 6000])
            self.assertTrue(meta["cancel_recover"])
            self.assertGreaterEqual(meta["context"], 6000 + 32 + 512)

    def test_prefill_and_decode_ladder_parsers_and_planning(self) -> None:
        bdir = Path("/tmp/build-aot")
        sdir = Path("/tmp/build-server")
        mdir = Path("/tmp/fake-q4e")
        steps = verify.plan_steps(
            "qwen4_exp", "bench", bdir, sdir, mdir,
            prefill_ladder=[1024, 2048], prefill_chunk=8192,
            decode_ladder=[128, 256], decode_profile=True, is_win=False,
        )
        self.assertEqual([s.kind for s in steps], ["prefill_ladder", "decode_ladder"])
        self.assertEqual(steps[0].env_overrides.get("AILA_Q35_PREFILL_CHUNK"), "8192")
        self.assertEqual(steps[1].env_overrides.get("AILA_Q4E_WORK_SUMMARY"), "1")

        prefill_log = (
            "[GenerateMessages] Full prefill: 1024 tokens\n"
            "[GenerateMessages] Prompt=1024 Generated=1 in 500.0 ms\n"
        )
        gm = verify.parse_generate_messages_metrics(prefill_log)
        self.assertEqual(gm["prefill_tokens"], 1024.0)
        self.assertEqual(gm["wall_ms"], 500.0)
        marg = verify.compute_prefill_marginal([
            {"tokens": 1000, "wall_ms": 600.0},
            {"tokens": 2000, "wall_ms": 1100.0},
        ])
        self.assertAlmostEqual(marg["marginal_ms_per_tok"], 0.5)
        self.assertAlmostEqual(marg["marginal_tok_s"], 2000.0)
        self.assertAlmostEqual(marg["fixed_ms"], 100.0)

        decode_log = """Engine ready!
[Q4E AdaptiveWork] pos=0 count=64 submitted_ms=120.0 router_wait_ms=1.0 cpu_compute_ms=2.0 cpu_join_ms=0.5 hits=10 misses=2
[Q4E AdaptiveWork] pos=64 count=1 submitted_ms=20.0 router_wait_ms=1.0 cpu_compute_ms=3.0 cpu_join_ms=0.5 hits=8 misses=2
[Q4E AdaptiveWork] pos=65 count=1 submitted_ms=30.0 router_wait_ms=2.0 cpu_compute_ms=4.0 cpu_join_ms=0.5 hits=9 misses=1
[GenerateMessages] Prompt=64 Generated=2 in 175.0 ms
"""
        prof = verify.parse_decode_profile_log(decode_log)
        self.assertEqual(prof["decode_steps"], 2)
        self.assertAlmostEqual(prof["prefill_ms"], 120.0)
        self.assertAlmostEqual(prof["mean_ms_per_tok"], 25.0)
        self.assertAlmostEqual(prof["tok_s"], 40.0)
        self.assertAlmostEqual(prof["hit_rate_pct"], 85.0)


if __name__ == "__main__":
    unittest.main()
