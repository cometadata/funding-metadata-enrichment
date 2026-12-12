"""Stage, smoke-test, and verify Inkling 2 Mini funding-extraction releases on Hugging Face Hub.

Supports all three release formats:
1. Native Tinker LoRA branch (`stage-adapter-branch`): uploads the 434-tensor Tinker LoRA export
   onto a dedicated branch while tagging and preserving `main`.
2. Standard Hugging Face PEFT release (`build-peft` / `publish-peft`): converts the 434-tensor
   Tinker export bit-for-bit into the 386-tensor `peft==0.22.0` / `transformers==5.24.1` layout.
3. Standalone `1 x 32` UE8M0 MXFP8 vLLM checkpoint (`submit-vllm-job` / `wait-job` / `verify-remote`):
   merges all 217 LoRA updates on an `rtx-pro-6000` Hugging Face Job, verifies `vllm serve` against
   Tinker reference predictions across all test suites, and commits atomically to `main`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import fcntl
import gzip
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unicodedata
import zipfile
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import prepare
import train
from export_vllm import BASE, BASE_REV, MODEL, digest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen3.5-9b-non-thinking"))
from funding_reward import SYSTEM_PROMPT, USER_TEMPLATE

VLLM_IMAGE = "vllm/vllm-openai@sha256:3f80650e404965216b36042caca709598d4163342366d86c4247a06541eca81d"
VLLM_URL = "http://127.0.0.1:8106/v1"
DEFAULT_VARIANT_REPO = "cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-variant"
DEFAULT_PEFT_REPO = "cometadata/funding-extraction-inkling-2-mini-grpo-mixed-reward-multiformat-multilingual-peft"
FIELDS = ("award_ids", "funding_scheme", "award_title")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

CLOUD_TRANSFER_WORKER = r'''
import hashlib
import json
import os
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

import pyrage
from huggingface_hub import CommitOperationAdd, HfApi

MODEL = os.environ["RELEASE_REPO"]
TARGET_REVISION = os.environ["TARGET_REVISION"]
PARENT_COMMIT = os.environ["PARENT_COMMIT"]
WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
WEIGHT_BYTES = int(os.environ["EXPECTED_ADAPTER_BYTES"])
DIGESTS = {
    WEIGHTS: os.environ["EXPECTED_ADAPTER_SHA"],
    CONFIG: os.environ["EXPECTED_CONFIG_SHA"],
}


def run(directory):
    identity = pyrage.x25519.Identity.from_str(os.environ.pop("EXPORT_IDENTITY"))
    urls = json.loads(os.environ.pop("EXPORT_URLS"))
    if set(urls) != {name + ".age" for name in DIGESTS}:
        raise ValueError("Unexpected Tinker export inventory")
    for name, expected in DIGESTS.items():
        encrypted = directory / (name + ".age")
        output = directory / name
        with urllib.request.urlopen(urls[encrypted.name], timeout=300) as source:
            with encrypted.open("wb") as dest:
                shutil.copyfileobj(source, dest, length=8 * 1024 * 1024)
        pyrage.decrypt_file(str(encrypted), str(output), [identity])
        encrypted.unlink()
        with output.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Digest mismatch for {name}")

    adapter = directory / WEIGHTS
    with adapter.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    header.pop("__metadata__", None)
    config = json.loads((directory / CONFIG).read_bytes())
    if adapter.stat().st_size != WEIGHT_BYTES or len(header) != 434 or config["r"] != 64:
        raise ValueError("Unexpected adapter structure")

    api = HfApi()
    commit = api.create_commit(
        repo_id=MODEL,
        revision=TARGET_REVISION,
        parent_commit=PARENT_COMMIT,
        operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=directory / n) for n in DIGESTS],
        commit_message="Upload verified Tinker LoRA adapter",
    )
    info = api.model_info(MODEL, revision=commit.oid, files_metadata=True)
    remote = next(f for f in info.siblings if f.rfilename == WEIGHTS)
    if remote.size != WEIGHT_BYTES or remote.lfs.sha256 != DIGESTS[WEIGHTS]:
        raise ValueError("Hub weight verification failed")
    print(f"Verified Hub commit {commit.oid} on {TARGET_REVISION}, {len(header)} tensors, {remote.size} bytes", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        run(Path(d))
'''


def extract_fields(entities) -> dict[str, set]:
    if not isinstance(entities, list):
        raise ValueError("Expected a JSON array")

    def norm(val):
        return " ".join(unicodedata.normalize("NFKC", val).casefold().split()) if val else ""

    values: dict[str, set] = {key: set() for key in ("funder_name", *FIELDS)}
    for entity in entities:
        if not isinstance(entity, dict):
            raise ValueError("Expected object element in JSON array")
        name = entity["funder_name"]
        if name is not None and not isinstance(name, str):
            raise ValueError("Invalid funder name")
        owner = norm(name)
        if owner:
            values["funder_name"].add(owner)
        if not isinstance(entity["awards"], list):
            raise ValueError("Invalid awards")
        for award in entity["awards"]:
            if not isinstance(award, dict):
                raise ValueError("Invalid award object")
            for key in FIELDS:
                texts = award[key]
                if not isinstance(texts, list):
                    raise ValueError(f"Invalid award field {key}")
                coerced = []
                for item in texts:
                    if isinstance(item, str):
                        coerced.append(item)
                    elif isinstance(item, (int, float)) and not isinstance(item, bool):
                        coerced.append(str(item))
                    else:
                        raise ValueError(f"Invalid item in {key}: {type(item).__name__}")
                values[key].update((owner, norm(s)) for s in coerced if s)
    return values


def compare_field_sets(actual: list, expected: list) -> dict[str, float | None]:
    rows = [(extract_fields(a), extract_fields(b)) for a, b in zip(actual, expected, strict=True)]
    result = {}
    for field in rows[0][0]:
        hits = sum(len(a[field] & b[field]) for a, b in rows)
        total = sum(len(a[field]) + len(b[field]) for a, b in rows)
        result[field] = round(2 * hits / total, 4) if total else None
    return result


def build_smoke_rows(
    eval_dir: Path,
    splits_dir: Path = prepare.DEFAULT_SPLITS,
    *,
    per_suite: int = 8,
) -> list[dict]:
    def messages(statement: str) -> list[dict]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(funding_statement=statement)},
        ]

    example = "RLK, TD and JG were partially supported by NSF 0856285."
    rows = [{"key": "card", "messages": messages(example)}]
    seen_text = {example}
    active_suites = [s for s in prepare.ALL_TESTS if (eval_dir / s / "predictions.jsonl").is_file()]
    if not active_suites:
        raise ValueError(f"No evaluated test suites found under {eval_dir}")

    for suite in active_suites:
        predictions = {p["row_key"]: p for p in prepare.records(eval_dir / suite / "predictions.jsonl")}
        candidates = sorted(
            prepare.records(splits_dir / prepare.test_name(suite)),
            key=lambda r: hashlib.sha256(r["row_key"].encode()).digest(),
        )
        buckets: dict[str, list[dict]] = {}
        for row in candidates:
            if 30 <= len(row["funding_statement"]) <= 1600:
                buckets.setdefault(row["statement_language"], []).append(row)
        selected = 0
        while selected < per_suite:
            if not any(buckets.values()):
                raise ValueError(f"Insufficient distinct inputs for {suite}")
            for bucket in buckets.values():
                if not bucket or selected == per_suite:
                    continue
                row = bucket.pop(0)
                statement = row["funding_statement"]
                if statement in seen_text:
                    continue
                prediction = predictions[row["row_key"]]
                if prediction.get("parse_error") is not None:
                    continue
                try:
                    extract_fields(prediction["predicted_funders"])
                    extract_fields(row["funders"])
                except ValueError:
                    continue
                seen_text.add(statement)
                rows.append({
                    "key": row["row_key"],
                    "suite": suite,
                    "language": row["statement_language"],
                    "messages": messages(statement),
                    "gold": row["funders"],
                    "reference": prediction["predicted_funders"],
                })
                selected += 1
    return rows


def _query_vllm(row: dict) -> list:
    payload = {
        "model": "funding",
        "messages": row["messages"],
        "temperature": 0,
        "max_tokens": 8192,
        "seed": 42,
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    request = Request(
        VLLM_URL + "/chat/completions",
        json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=1200) as stream:
        choice = json.load(stream)["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Incomplete response for {row['key']}")
    return json.loads(choice["message"]["content"])


def serve_and_verify_vllm(rows: list[dict], model_dir: Path = MODEL) -> dict:
    command = [
        "vllm",
        "serve",
        str(model_dir),
        "--served-model-name",
        "funding",
        "--port",
        "8106",
        "--host",
        "127.0.0.1",
        "--reasoning-parser",
        "inkling",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "24",
        "--enforce-eager",
        "--language-model-only",
    ]
    server = subprocess.Popen(command, start_new_session=True)
    try:
        for _ in range(300):
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited during startup ({server.returncode})")
            try:
                with urlopen(VLLM_URL + "/models", timeout=5) as stream:
                    assert json.load(stream)["data"][0]["id"] == "funding"
                break
            except URLError:
                time.sleep(3)
        else:
            raise TimeoutError("vLLM startup timed out")
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            actual = list(pool.map(_query_vllm, rows))
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(45)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()

    anchor = extract_fields(actual[0])
    if ("nsf", "0856285") not in anchor["award_ids"]:
        raise ValueError("Published example did not preserve the NSF award identifier")
    actual = actual[1:]
    refs = [row["reference"] for row in rows[1:]]
    gold = [row["gold"] for row in rows[1:]]
    source = compare_field_sets(refs, gold)
    merged = compare_field_sets(actual, gold)
    agreement = compare_field_sets(actual, refs)
    result = {
        "rows": len(actual),
        "languages": len({row["language"] for row in rows[1:]}),
        "exact": sum(extract_fields(a) == extract_fields(b) for a, b in zip(actual, refs)),
        "source_vs_gold": source,
        "merged_vs_gold": merged,
        "merged_vs_source": agreement,
        "vllm": version("vllm"),
        "image": VLLM_IMAGE,
    }
    print("SMOKE " + json.dumps(result), flush=True)
    for key in ("funder_name", "award_ids"):
        if agreement[key] < 0.80 or merged[key] + 0.08 < source[key]:
            raise ValueError(f"Merged output diverged on {key}: {result}")
    return result


def run_gpu_vllm_worker() -> None:
    """Entrypoint executed inside the `rtx-pro-6000` Hugging Face Job container."""
    import torch
    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

    from export_vllm import convert

    repo = os.environ["RELEASE_REPO"]
    source_rev = os.environ["RELEASE_SOURCE_REV"]
    target_main_parent = os.environ["TARGET_MAIN_PARENT"]
    expected_adapter_sha = os.environ["EXPECTED_ADAPTER_SHA"]
    expected_config_sha = os.environ["EXPECTED_CONFIG_SHA"]
    doc_names = tuple(json.loads(os.environ.get("RELEASE_DOCS", '["evaluation.json"]')))

    torch.set_float32_matmul_precision("highest")
    base = Path(
        snapshot_download(
            BASE,
            revision=BASE_REV,
            ignore_patterns=[".eval_results/*", ".gitattributes", "README.md"],
        )
    )
    staged = Path(
        snapshot_download(
            repo,
            revision=source_rev,
            allow_patterns=["adapter*", "README.md", *doc_names],
        )
    )
    convert(
        base,
        staged,
        MODEL,
        expected_adapter_sha=expected_adapter_sha,
        expected_config_sha=expected_config_sha,
        bundle_native_tokenizer=True,
        register_native_auto_map=False,
    )
    for name in doc_names:
        if (staged / name).is_file():
            shutil.copyfile(staged / name, MODEL / name)

    rows = json.loads(gzip.decompress(base64.b64decode(os.environ["SMOKE_DATA"])))
    result = serve_and_verify_vllm(rows, MODEL)

    if (staged / "README.md").is_file():
        text = (staged / "README.md").read_text(encoding="utf-8")
        text = text.replace("base_model_relation: adapter", "base_model_relation: finetune")
        text = text.replace("  - lora\n", "  - vllm\n  - mxfp8\n")
        (MODEL / "README.md").write_text(text, encoding="utf-8")

    ops = [CommitOperationAdd(str(p.relative_to(MODEL)), p) for p in sorted(MODEL.rglob("*")) if p.is_file()]
    commit = HfApi().create_commit(
        repo_id=repo,
        revision="main",
        parent_commit=target_main_parent,
        create_pr=False,
        operations=ops,
        commit_message=f"Release merged 1x32 MXFP8 vLLM checkpoint ({result['exact']}/{result['rows']} exact smoke parity)",
    )
    print(f"Published verified vLLM checkpoint {commit.oid} to {repo}@main", flush=True)


def stage_adapter_branch(
    *,
    token: str,
    repo: str,
    branch: str,
    run_dir: Path,
    docs_dir: Path | None = None,
    tag_previous: str | None = None,
) -> dict:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    receipt = json.loads((run_dir / "adapter.json").read_bytes())
    expected_sha = receipt["files"]["adapter_model.safetensors"]["sha256"]
    expected_cfg_sha = receipt["files"]["adapter_config.json"]["sha256"]
    expected_bytes = receipt["files"]["adapter_model.safetensors"]["bytes"]
    state_path = receipt["state_path"]

    local_cfg = run_dir / "adapter" / "adapter_config.json"
    local_weights = run_dir / "adapter" / "adapter_model.safetensors"
    if digest(local_cfg) != expected_cfg_sha:
        raise ValueError("Local adapter_config.json SHA-256 mismatch")
    if local_weights.stat().st_size != expected_bytes or digest(local_weights) != expected_sha:
        raise ValueError("Local adapter_model.safetensors SHA-256 or size mismatch")

    api = HfApi(token=token)
    main_info = api.model_info(repo, revision="main", files_metadata=True)
    main_parent = main_info.sha

    if tag_previous:
        api.create_tag(
            repo_id=repo,
            tag=tag_previous,
            revision=main_parent,
            tag_message=f"Preserve {main_parent} before {branch} update",
            exist_ok=True,
        )

    api.create_branch(repo_id=repo, branch=branch, revision=main_parent, exist_ok=True)
    branch_info = api.model_info(repo, revision=branch, files_metadata=True)
    existing_files = {item.rfilename: item for item in branch_info.siblings}

    doc_files: list[Path] = []
    if docs_dir and docs_dir.is_dir():
        doc_files = [
            p for p in sorted(docs_dir.iterdir()) if p.is_file() and p.name in {
                "README.md", "evaluation.json", "permissive-evaluation.json", "strict-evaluation.json"
            }
        ]
    allowed = {".gitattributes", *ADAPTER_FILES, *(p.name for p in doc_files)}
    ops: list = [CommitOperationDelete(name) for name in sorted(existing_files) if name not in allowed]
    ops.extend(CommitOperationAdd(p.name, p) for p in doc_files)
    ops.append(CommitOperationAdd("adapter_config.json", local_cfg))

    doc_commit = api.create_commit(
        repo_id=repo,
        revision=branch,
        parent_commit=branch_info.sha,
        operations=ops,
        commit_message=f"Stage model card, evaluations, and adapter config on {branch}",
    )

    after_files = {item.rfilename: item for item in api.model_info(repo, revision=branch, files_metadata=True).siblings}
    remote_w = after_files.get("adapter_model.safetensors")
    if not (remote_w and remote_w.size == expected_bytes and remote_w.lfs and remote_w.lfs.sha256 == expected_sha):
        try:
            import pyrage
            import tinker

            train.install_free_tier_hooks(tinker)
            with (run_dir / "tinker.lock").open("w") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                service = tinker.ServiceClient()
                rest = tinker.RestClient()
                export_path = None
                status = "errored"
                try:
                    trainer = service.create_training_client_from_state(
                        state_path, user_metadata={"purpose": f"hf-{branch}-export"}
                    ).result()
                    identity = pyrage.x25519.Identity.generate()
                    export_path = trainer.save_weights_external(
                        f"hf-{branch}",
                        ttl_seconds=7200,
                        age_encryption_recipients=[str(identity.to_public())],
                    ).result().path
                    signed = rest.get_external_weights_urls(export_path).result()
                    job = api.run_job(
                        namespace="cometadata",
                        name=f"transfer-{branch}",
                        image="python:3.12-slim",
                        flavor="cpu-basic",
                        timeout="30m",
                        attempts=1,
                        command=[
                            "sh",
                            "-ceu",
                            'pip -q install huggingface-hub==2.4.0 pyrage==1.4.0; exec python -u -c "$1"',
                            "export",
                            CLOUD_TRANSFER_WORKER,
                        ],
                        secrets={
                            "EXPORT_URLS": json.dumps(signed.urls),
                            "EXPORT_IDENTITY": str(identity),
                            "HF_TOKEN": token,
                        },
                        env={
                            "RELEASE_REPO": repo,
                            "TARGET_REVISION": branch,
                            "PARENT_COMMIT": doc_commit.oid,
                            "EXPECTED_ADAPTER_SHA": expected_sha,
                            "EXPECTED_CONFIG_SHA": expected_cfg_sha,
                            "EXPECTED_ADAPTER_BYTES": str(expected_bytes),
                            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                        },
                    )
                    while True:
                        stage = api.inspect_job(job_id=job.id, namespace="cometadata").status.stage
                        if stage == "COMPLETED":
                            break
                        if stage in ("ERROR", "CANCELED"):
                            raise RuntimeError(f"Cloud transfer job {job.id} ended with {stage}")
                        time.sleep(10)
                    status = "success"
                finally:
                    try:
                        if export_path is not None:
                            rest.delete_checkpoint_from_tinker_path(export_path).result()
                    finally:
                        service.close(status).result()
        except Exception:
            latest = api.model_info(repo, revision=branch)
            api.create_commit(
                repo_id=repo,
                revision=branch,
                parent_commit=latest.sha,
                operations=[CommitOperationAdd("adapter_model.safetensors", local_weights)],
                commit_message="Upload verified local Tinker LoRA adapter",
            )

    final_branch = api.model_info(repo, revision=branch, files_metadata=True)
    final_w = {item.rfilename: item for item in final_branch.siblings}["adapter_model.safetensors"]
    if final_w.size != expected_bytes or not final_w.lfs or final_w.lfs.sha256 != expected_sha:
        raise ValueError("Remote adapter_model.safetensors verification failed")
    return {
        "repo": repo,
        "adapter_branch": branch,
        "source_commit": final_branch.sha,
        "target_main_parent": main_parent,
        "adapter_sha256": expected_sha,
        "config_sha256": expected_cfg_sha,
        "adapter_bytes": expected_bytes,
    }


def _bundle_vllm_worker() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("export_vllm.py", "tokenization_h200k_native.py", "release_hub.py", "prepare.py", "train.py", "evaluate.py", "make_variants.py"):
            if (HERE / name).is_file():
                archive.write(HERE / name, name)
    return base64.b64encode(buf.getvalue()).decode()


def submit_vllm_job(
    *,
    token: str,
    meta: dict,
    eval_dir: Path,
    splits_dir: Path = prepare.DEFAULT_SPLITS,
    minutes: int = 65,
) -> dict:
    from huggingface_hub import HfApi

    rows = build_smoke_rows(eval_dir, splits_dir)
    smoke_b64 = base64.b64encode(gzip.compress(json.dumps(rows).encode())).decode()
    if len(smoke_b64) >= 90_000:
        raise ValueError(f"SMOKE_DATA base64 exceeds safe env var budget ({len(smoke_b64)} bytes)")

    api = HfApi(token=token)
    unpack = (
        "import os,zipfile,io,base64;"
        "zipfile.ZipFile(io.BytesIO(base64.b64decode(os.environ['WORKER']))).extractall('/tmp/funding-job')"
    )
    command = [
        "bash",
        "-ceu",
        'python3 -c "$1"; cd /tmp/funding-job; exec python3 -u release_hub.py gpu-worker',
        "funding",
        unpack,
    ]
    job = api.run_job(
        image=VLLM_IMAGE,
        command=command,
        namespace="cometadata",
        flavor="rtx-pro-6000",
        timeout=f"{minutes}m",
        attempts=1,
        name="export-inkling-multilingual-vllm",
        env={
            "WORKER": _bundle_vllm_worker(),
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "VLLM_LOGGING_LEVEL": "WARNING",
            "RELEASE_REPO": meta["repo"],
            "RELEASE_SOURCE_REV": meta["source_commit"],
            "TARGET_MAIN_PARENT": meta["target_main_parent"],
            "EXPECTED_ADAPTER_SHA": meta["adapter_sha256"],
            "EXPECTED_CONFIG_SHA": meta["config_sha256"],
            "RELEASE_DOCS": json.dumps(["evaluation.json", "permissive-evaluation.json", "strict-evaluation.json"]),
        },
        secrets={
            "HF_TOKEN": token,
            "SMOKE_DATA": smoke_b64,
        },
    )
    return {"job_id": job.id, "url": f"https://huggingface.co/jobs/cometadata/{job.id}", **meta}


def verify_remote_release(token: str, repo: str, adapter_branch: str | None = None, previous_tag: str | None = None) -> dict:
    from huggingface_hub import HfApi, ModelCard, hf_hub_download

    api = HfApi(token=token)
    refs = api.list_repo_refs(repo, repo_type="model")
    branches = {b.name: b.target_commit for b in refs.branches}
    tags = {t.name: t.target_commit for t in refs.tags}

    main_sha = branches["main"]
    main_info = api.model_info(repo, revision=main_sha, files_metadata=True)
    main_files = {f.rfilename: f for f in main_info.siblings}
    expected_shards = {f"model-{i:05d}-of-00025.safetensors" for i in range(1, 26)}
    if not expected_shards.issubset(main_files):
        raise ValueError("Missing one or more of the 25 MXFP8 safetensors shards on main")

    live_card = Path(hf_hub_download(repo, "README.md", revision=main_sha, token=token))
    ModelCard.load(live_card).validate(repo_type="model")

    live_cfg = json.loads(Path(hf_hub_download(repo, "config.json", revision=main_sha, token=token)).read_text())
    qcfg = live_cfg.get("quantization_config", {})
    if qcfg.get("weight_block_size") != [1, 32] or qcfg.get("scale_fmt") != "ue8m0":
        raise ValueError(f"Unexpected quantization_config on main: {qcfg}")

    out = {
        "repo": repo,
        "private": main_info.private,
        "main_commit": main_sha,
        "main_file_count": len(main_files),
        "main_total_weight_bytes": sum(main_files[s].size for s in expected_shards),
    }
    if adapter_branch:
        b_info = api.model_info(repo, revision=adapter_branch, files_metadata=True)
        b_w = {f.rfilename: f for f in b_info.siblings}["adapter_model.safetensors"]
        out["adapter_branch"] = adapter_branch
        out["adapter_commit"] = b_info.sha
        out["adapter_sha256"] = b_w.lfs.sha256
        out["adapter_bytes"] = b_w.size
    if previous_tag:
        if previous_tag not in tags:
            raise ValueError(f"Missing expected tag {previous_tag}")
        out["previous_tag"] = previous_tag
        out["previous_commit"] = api.model_info(repo, revision=previous_tag).sha
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_smoke = sub.add_parser("smoke-check")
    p_smoke.add_argument("--eval-dir", type=Path, required=True)
    p_smoke.add_argument("--splits-dir", type=Path, default=prepare.DEFAULT_SPLITS)

    p_peft = sub.add_parser("build-peft")
    p_peft.add_argument("--adapter-dir", type=Path, required=True)
    p_peft.add_argument("--output", type=Path, required=True)

    p_stage = sub.add_parser("stage-adapter-branch")
    p_stage.add_argument("--repo", default=DEFAULT_VARIANT_REPO)
    p_stage.add_argument("--branch", default="tinker-adapter-v5")
    p_stage.add_argument("--run-dir", type=Path, default=train.DEFAULT_RUN)
    p_stage.add_argument("--docs-dir", type=Path, default=None)
    p_stage.add_argument("--tag-previous", default=None)
    p_stage.add_argument("--output-meta", type=Path, required=True)

    p_submit = sub.add_parser("submit-vllm-job")
    p_submit.add_argument("--source-meta", type=Path, required=True)
    p_submit.add_argument("--eval-dir", type=Path, required=True)
    p_submit.add_argument("--splits-dir", type=Path, default=prepare.DEFAULT_SPLITS)
    p_submit.add_argument("--minutes", type=int, default=65)
    p_submit.add_argument("--output-job", type=Path, required=True)

    p_verify = sub.add_parser("verify-remote")
    p_verify.add_argument("--repo", default=DEFAULT_VARIANT_REPO)
    p_verify.add_argument("--adapter-branch", default="tinker-adapter-v5")
    p_verify.add_argument("--previous-tag", default=None)

    sub.add_parser("gpu-worker")

    args = parser.parse_args()
    if args.action == "gpu-worker":
        run_gpu_vllm_worker()
        return

    if args.action == "smoke-check":
        rows = build_smoke_rows(args.eval_dir, args.splits_dir)
        smoke_b64 = base64.b64encode(gzip.compress(json.dumps(rows).encode())).decode()
        langs = sorted({r["language"] for r in rows[1:]})
        print(f"Smoke check OK: {len(rows) - 1} rows across {len(langs)} languages ({len(smoke_b64)} bytes)", flush=True)
        return

    if args.action == "build-peft":
        import export_peft

        converted = export_peft.convert_tinker_to_peft(args.adapter_dir, args.output)
        bitwise = export_peft.verify_peft_tensors_bitwise(args.adapter_dir, args.output)
        print(json.dumps({**converted, **bitwise}, indent=2), flush=True)
        return

    train.ensure_credentials_quietly()
    token = os.environ.get("HF_TOKEN") or sys.stdin.readline().strip()
    if not token:
        raise ValueError("HF_TOKEN not found in environment, ~/.cache/huggingface/token, or stdin")

    if args.action == "stage-adapter-branch":
        meta = stage_adapter_branch(
            token=token,
            repo=args.repo,
            branch=args.branch,
            run_dir=args.run_dir,
            docs_dir=args.docs_dir,
            tag_previous=args.tag_previous,
        )
        args.output_meta.parent.mkdir(parents=True, exist_ok=True)
        args.output_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2), flush=True)
    elif args.action == "submit-vllm-job":
        meta = json.loads(args.source_meta.read_bytes())
        job_info = submit_vllm_job(
            token=token,
            meta=meta,
            eval_dir=args.eval_dir,
            splits_dir=args.splits_dir,
            minutes=args.minutes,
        )
        args.output_job.parent.mkdir(parents=True, exist_ok=True)
        args.output_job.write_text(json.dumps(job_info, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(job_info, indent=2), flush=True)
    elif args.action == "verify-remote":
        print(
            json.dumps(
                verify_remote_release(
                    token,
                    args.repo,
                    adapter_branch=args.adapter_branch,
                    previous_tag=args.previous_tag,
                ),
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
