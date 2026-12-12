import pytest

import funding_entity_extractor.cli as cli_mod
from funding_entity_extractor.cli import build_parser, main
from funding_entity_extractor.profiles import INKLING_MODEL_REPO, LEGACY_LLAMA_BRANCH


def test_parser_prog_and_single_entrypoint():
    p = build_parser()
    assert p.prog == "funding-entity-parse"
    assert not hasattr(cli_mod, "inkling_main")


def test_parser_serve_defaults():
    p = build_parser()
    args = p.parse_args(["serve"])
    assert args.command == "serve"
    assert args.profile == "inkling-2-mini"
    assert args.base_model == INKLING_MODEL_REPO
    assert not hasattr(args, "lora_repo")
    assert not hasattr(args, "max_lora_rank")
    assert not hasattr(args, "max_loras")
    assert args.served_name == "inkling-2-mini"
    assert args.port == 8000
    assert args.gpu_memory_utilization == 0.92
    assert args.max_model_len == 24576


def test_parser_serve_passthrough_after_double_dash():
    p = build_parser()
    args = p.parse_args(["serve", "--port", "9001", "--", "--enforce-eager"])
    assert args.port == 9001
    assert args.passthrough == ["--enforce-eager"]


def test_parser_run_required_args():
    p = build_parser()
    args = p.parse_args(["run", "--input", "in.parquet", "--output", "out.parquet"])
    assert args.command == "run"
    assert args.profile == "inkling-2-mini"
    assert args.backend == "offline"
    assert args.input == "in.parquet"
    assert args.output == "out.parquet"
    assert args.vllm_url == "http://localhost:8000"
    assert args.served_name == "inkling-2-mini"
    assert args.request_timeout == 300.0
    assert args.concurrency == 256
    assert args.max_tokens == 4096
    assert args.max_model_len == 24576
    assert args.max_input_chars == 0


def test_run_dispatch_calls_run_extraction(monkeypatch, tmp_path):
    """`main` for the run subcommand should dispatch to a run_extraction func."""
    called = {}

    def _fake_run(cfg):
        called["cfg"] = cfg
        return 0

    monkeypatch.setattr("funding_entity_extractor.cli.run_extraction", _fake_run)
    rc = main([
        "run",
        "--input", str(tmp_path / "in.parquet"),
        "--output", str(tmp_path / "out.parquet"),
        "--vllm-url", "http://localhost:9999",
    ])
    assert rc == 0
    assert called["cfg"].input == str(tmp_path / "in.parquet")
    assert called["cfg"].vllm_url == "http://localhost:9999"


def test_serve_dispatch_calls_run_serve(monkeypatch):
    called = {}

    def _fake_serve(cfg):
        called["cfg"] = cfg
        return 0

    monkeypatch.setattr("funding_entity_extractor.cli.run_serve", _fake_serve)
    rc = main(["serve", "--port", "8765"])
    assert rc == 0
    assert called["cfg"].port == 8765


def test_parser_defaults_and_serve_dispatch(monkeypatch):
    p = build_parser(default_profile="inkling-2-mini", prog="funding-entity-parse")
    s_args = p.parse_args(["serve"])
    assert s_args.profile == "inkling-2-mini"
    assert s_args.base_model == INKLING_MODEL_REPO
    assert not hasattr(s_args, "lora_repo")
    assert s_args.served_name == "inkling-2-mini"
    assert s_args.max_model_len == 24576
    assert s_args.max_num_seqs == 1024
    assert s_args.max_num_batched_tokens == 16384
    assert s_args.enable_prefix_caching is True
    assert s_args.dspark_mtp is True
    assert s_args.cudagraph_mode == "AUTO"
    assert s_args.language_model_only is True
    assert s_args.reasoning_parser == "inkling"

    r_args = p.parse_args(["run", "--input", "in.parquet", "--output", "out.parquet"])
    assert r_args.profile == "inkling-2-mini"
    assert r_args.backend == "offline"
    assert r_args.max_input_chars == 0
    assert r_args.max_model_len == 24576
    assert r_args.max_num_batched_tokens == 16384
    assert r_args.enable_prefix_caching is True

    called = {}

    def _fake_serve(cfg):
        called["cfg"] = cfg
        return 0

    monkeypatch.setattr("funding_entity_extractor.cli.run_serve", _fake_serve)
    rc = main([
        "serve",
        "--no-dspark-mtp",
        "--no-enable-prefix-caching",
        "--max-num-seqs", "128",
    ])
    assert rc == 0
    assert not hasattr(called["cfg"], "lora_repo")
    assert called["cfg"].enable_prefix_caching is False
    assert called["cfg"].max_num_seqs == 128
    assert called["cfg"].speculative_config is None


def test_funding_entity_parse_defaults_and_eval_subcommand(monkeypatch, tmp_path):
    from types import SimpleNamespace

    captured = {}

    def _fake_run(cfg):
        captured["run_cfg"] = cfg
        return 0

    monkeypatch.setattr("funding_entity_extractor.cli.run_extraction", _fake_run)
    rc = main([
        "run",
        "--input", str(tmp_path / "in.parquet"),
        "--output", str(tmp_path / "out.parquet"),
        "--loop-guard",
        "--http-micro-batch-size", "16",
        "--metrics-json", str(tmp_path / "metrics.json"),
    ])
    assert rc == 0
    cfg = captured["run_cfg"]
    assert cfg.profile == "inkling-2-mini"
    assert cfg.backend == "offline"
    assert cfg.served_name == "inkling-2-mini"
    assert cfg.request_timeout == 300.0
    assert cfg.max_input_chars is None
    assert cfg.max_model_len == 24576
    assert cfg.http_micro_batch_size == 16
    assert cfg.metrics_json_path == str(tmp_path / "metrics.json")
    assert cfg.engine.loop_guard.enabled is True

    def _fake_eval(eval_cfg):
        captured["eval_cfg"] = eval_cfg
        return SimpleNamespace(exit_code=4)

    monkeypatch.setattr("funding_entity_extractor.cli.run_eval_suite", _fake_eval)
    rc_eval = main([
        "eval",
        "--splits-dir", str(tmp_path / "splits"),
        "--eval-dir", str(tmp_path / "eval_out"),
        "--evaluate-script", str(tmp_path / "evaluate.py"),
        "--baseline", f"tinker_v5={tmp_path / 'base'}",
        "--report-json", str(tmp_path / "report.json"),
        "--dspark-mtp",
        "--enforce-eager",
    ])
    assert rc_eval == 4
    ecfg = captured["eval_cfg"]
    assert ecfg.profile == "inkling-2-mini"
    assert ecfg.backend == "offline"
    assert ecfg.baselines == {"tinker_v5": tmp_path / "base"}
    assert ecfg.engine.enforce_eager is True
    assert ecfg.engine.speculative.num_speculative_tokens == 7


def test_cli_llama_profile_exits_with_deprecation_message(capsys):
    with pytest.raises(SystemExit) as exc_run:
        main([
            "run",
            "--profile", "llama-3.1-8b-lora",
            "--input", "in.parquet",
            "--output", "out.parquet",
        ])
    assert exc_run.value.code == 2
    err_run = capsys.readouterr().err
    assert LEGACY_LLAMA_BRANCH in err_run
    assert "inkling-2-mini" in err_run

    with pytest.raises(SystemExit) as exc_serve:
        main(["serve", "--profile", "llama-3.1-8b-lora"])
    assert exc_serve.value.code == 2
    err_serve = capsys.readouterr().err
    assert LEGACY_LLAMA_BRANCH in err_serve
    assert "inkling-2-mini" in err_serve

    with pytest.raises(SystemExit) as exc_eval:
        main([
            "eval",
            "--profile", "LLAMA-3.1-8b-lora",
            "--splits-dir", "splits",
            "--eval-dir", "out",
        ])
    assert exc_eval.value.code == 2
    err_eval = capsys.readouterr().err
    assert LEGACY_LLAMA_BRANCH in err_eval

    with pytest.raises(SystemExit) as exc_lora:
        main(["serve", "--lora-repo", "org/adapter"])
    assert exc_lora.value.code == 2


def test_cli_gpu_replicas_flag_populates_engine_spec(monkeypatch, tmp_path):
    from types import SimpleNamespace

    captured = {}

    def _fake_run(cfg):
        captured["run_cfg"] = cfg
        return 0

    def _fake_eval(eval_cfg):
        captured["eval_cfg"] = eval_cfg
        return SimpleNamespace(exit_code=0)

    def _fake_serve(serve_cfg):
        captured["serve_cfg"] = serve_cfg
        return 0

    monkeypatch.setattr("funding_entity_extractor.cli.run_extraction", _fake_run)
    monkeypatch.setattr("funding_entity_extractor.cli.run_eval_suite", _fake_eval)
    monkeypatch.setattr("funding_entity_extractor.cli.run_serve", _fake_serve)

    assert (
        main([
            "run",
            "--input", str(tmp_path / "in.parquet"),
            "--output", str(tmp_path / "out.parquet"),
            "--gpu-replicas", "2",
        ])
        == 0
    )
    assert captured["run_cfg"].engine.gpu_replicas == 2

    assert (
        main([
            "eval",
            "--splits-dir", str(tmp_path / "splits"),
            "--eval-dir", str(tmp_path / "eval_out"),
            "--gpu-replicas", "2",
        ])
        == 0
    )
    assert captured["eval_cfg"].engine.gpu_replicas == 2

    assert main(["serve", "--gpu-replicas", "2"]) == 0
    assert captured["serve_cfg"].engine.gpu_replicas == 2
