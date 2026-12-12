"""Export and verify the selected free-tier Inkling 2 Mini Tinker LoRA adapter as local safetensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import prepare
import train

FILES = ("adapter_config.json", "adapter_model.safetensors")
EXPECTED_RANK = 64
EXPECTED_TENSORS = 434


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_tinker_adapter(directory: Path) -> dict:
    config = json.loads((directory / FILES[0]).read_bytes())
    if config.get("r") != EXPECTED_RANK:
        raise ValueError(f"Expected Inkling LoRA rank {EXPECTED_RANK}, found {config.get('r')}")
    from safetensors import safe_open

    with safe_open(directory / FILES[1], framework="np") as adapter:
        tensors = len(adapter.keys())
    if tensors != EXPECTED_TENSORS:
        raise ValueError(f"Expected {EXPECTED_TENSORS} Inkling adapter tensors, found {tensors}")
    return {
        "rank": config["r"],
        "lora_alpha": config.get("lora_alpha"),
        "tensors": tensors,
        "files": {
            name: {
                "bytes": (directory / name).stat().st_size,
                "sha256": digest(directory / name),
            }
            for name in FILES
        },
    }


def export_selected_adapter(run_dir: Path = train.DEFAULT_RUN) -> dict:
    """Download, decrypt, and verify the winning Tinker LoRA adapter into `run_dir / 'adapter'`."""
    import pyrage
    import tinker

    train.ensure_credentials_quietly()
    train.install_free_tier_hooks(tinker)

    selected = json.loads((run_dir / "selected.json").read_bytes())
    destination = run_dir / "adapter"
    receipt = run_dir / "adapter.json"
    if destination.exists():
        verified = verify_tinker_adapter(destination)
        if receipt.is_file():
            saved = json.loads(receipt.read_bytes())
            for key in ("state_path", "sampler_path", "rank", "tensors", "files"):
                if saved.get(key) != {**selected, **verified}.get(key):
                    raise ValueError(f"Existing adapter receipt differs from selected checkpoint: {destination}")
        print(f"Verified existing adapter at {destination}", flush=True)
        return {**selected, **verified}

    service = tinker.ServiceClient()
    rest = tinker.RestClient()
    status = "errored"
    export_path = None
    try:
        trainer = service.create_training_client_from_state(
            selected["state_path"],
            user_metadata={"purpose": "export multilingual funding adapter"},
        ).result()
        identity = pyrage.x25519.Identity.generate()
        export_path = trainer.save_weights_external(
            "local-export",
            ttl_seconds=7200,
            age_encryption_recipients=[str(identity.to_public())],
        ).result().path
        signed = rest.get_external_weights_urls(export_path).result()
        if set(signed.urls) != {name + ".age" for name in FILES}:
            raise ValueError("Unexpected Tinker export file inventory")

        with tempfile.TemporaryDirectory(dir=run_dir, prefix=".adapter-") as work:
            directory = Path(work) / "adapter"
            directory.mkdir()
            for name in FILES:
                print(f"Downloading {name}", flush=True)
                try:
                    with urlopen(signed.urls[name + ".age"], timeout=300) as source:
                        expected_bytes = int(source.headers.get("Content-Length", 0))
                        if expected_bytes > shutil.disk_usage(directory).free:
                            raise OSError("Insufficient local disk space")
                        with (directory / name).open("xb") as target:
                            pyrage.decrypt_io(source, target, [identity])
                except Exception as exc:
                    raise RuntimeError(f"Could not save {name} ({type(exc).__name__})") from None

            result = {**selected, **verify_tinker_adapter(directory)}
            receipt_tmp = Path(work) / "receipt.json"
            receipt_tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            receipt_tmp.replace(receipt)
            directory.replace(destination)

        status = "success"
        print(f"Saved {result['tensors']} tensors to {destination}", flush=True)
        return result
    finally:
        try:
            if export_path is not None:
                rest.delete_checkpoint_from_tinker_path(export_path).result()
        finally:
            service.close(status).result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=train.DEFAULT_RUN,
        help="Run directory containing selected.json (writes adapter/ and adapter.json).",
    )
    args = parser.parse_args()
    export_selected_adapter(args.run_dir)


if __name__ == "__main__":
    main()
