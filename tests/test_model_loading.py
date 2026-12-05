"""Model loading must reject executable metadata before touching optional ML libraries."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pii_guard.detectors.base import DetectorError
from pii_guard.detectors.model_loading import PINNED_MODELS, load_local_model


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    (tmp_path / "encoder_config").mkdir()
    for filename, config in {
        "config.json": {"model_type": "extractor", "model_name": "remote/encoder"},
        "encoder_config/config.json": {"model_type": "deberta-v2"},
        "tokenizer_config.json": {"tokenizer_class": "DebertaV2Tokenizer"},
        "tokenizer.json": {},
    }.items():
        (tmp_path / filename).write_text(json.dumps(config))
    (tmp_path / "model.safetensors").write_bytes(b"not executed")
    return tmp_path


def block_neural_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    original = builtins.__import__

    def checked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"gliner2", "transformers", "torch", "huggingface_hub", "safetensors"}:
            pytest.fail(f"Invalid snapshot reached a neural library import: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)


@pytest.mark.parametrize("filename", ["config.json", "encoder_config/config.json", "tokenizer_config.json"])
@pytest.mark.parametrize("mapping", [{"auto_map": {"AutoModel": "evil.Model"}}, {"nested": [{"auto_map": {}}]}])
def test_dynamic_mapping_rejected_before_imports(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch, filename: str, mapping: dict[str, object]
) -> None:
    path = snapshot / filename
    config = json.loads(path.read_text())
    config.update(mapping)
    path.write_text(json.dumps(config))
    block_neural_imports(monkeypatch)
    with pytest.raises(DetectorError, match="dynamic code"):
        load_local_model(str(snapshot))


@pytest.mark.parametrize(
    ("filename", "updates", "message"),
    [
        ("encoder_config/config.json", {"model_type": "custom"}, "DeBERTa-v2 encoder"),
        ("config.json", {"architecture": "boundary"}, "span snapshots"),
        ("tokenizer_config.json", {"tokenizer_class": "CustomTokenizer"}, "native DeBERTa-v2 tokenizer"),
        ("tokenizer_config.json", {"tokenizer_file": "https://example.invalid/asset"}, "redirect"),
    ],
)
def test_custom_architectures_and_tokenizer_redirects_are_rejected(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch, filename: str, updates: dict[str, object], message: str
) -> None:
    path = snapshot / filename
    config = json.loads(path.read_text())
    config.update(updates)
    path.write_text(json.dumps(config))
    block_neural_imports(monkeypatch)
    with pytest.raises(DetectorError, match=message):
        load_local_model(str(snapshot))


def test_no_remote_dispatch_for_unknown_or_missing_pinned_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pii_guard.detectors.model_loading.MODEL_CACHE", tmp_path)
    block_neural_imports(monkeypatch)
    with pytest.raises(DetectorError, match="arbitrary Hub IDs"):
        load_local_model("unknown/remote")
    with pytest.raises(DetectorError, match=r"download_benchmark_models\.py --model pii"):
        load_local_model("fastino/gliner2-privacy-filter-PII-multi")


def test_pinned_cache_requires_matching_source_revision(snapshot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pii_guard.detectors.model_loading.MODEL_CACHE", snapshot.parent)
    monkeypatch.setitem(PINNED_MODELS, "test/pinned", (snapshot.name, "a" * 40))
    (snapshot / "benchmark-source.json").write_text(json.dumps({"repo_id": "test/pinned", "revision": "b" * 40}))
    block_neural_imports(monkeypatch)
    with pytest.raises(DetectorError, match="pinned model revision"):
        load_local_model("test/pinned")


def install_fake_libraries(monkeypatch: pytest.MonkeyPatch, events: list[object]) -> object:
    class Config:
        def __init__(self, **kwargs: object) -> None:
            self.values = kwargs

    class Encoder:
        def __init__(self, config: Config) -> None:
            events.append(("encoder", config.values))

        def float(self) -> Encoder:
            return self

    class Model:
        def __init__(self, config: Config, **kwargs: Any) -> None:
            self.config = config
            events.append(("model", config.values))
            self._load_encoder(config.values["model_name"], kwargs["encoder_config"])

        def _load_encoder(self, *args: object) -> None:
            pytest.fail("Unsafe upstream encoder loader was called")

        def load_state_dict(self, state: object) -> None:
            events.append(("weights", state))

        def eval(self) -> None:
            events.append("eval")

    class Tokenizer:
        @staticmethod
        def from_pretrained(path: str, **kwargs: object) -> object:
            events.append(("tokenizer", path, kwargs))
            return object()

    state = object()

    def load_file(path: str, **kwargs: object) -> object:
        events.append(("safetensors", path, kwargs))
        return state

    def reconcile(model: object, weights: object) -> None:
        assert weights is state
        events.append("reconcile")

    for name, module in {
        "gliner2": SimpleNamespace(GLiNER2=Model),
        "gliner2.configuration": SimpleNamespace(ExtractorConfig=Config),
        "gliner2.models.loading": SimpleNamespace(reconcile_encoder_embeddings=reconcile),
        "safetensors.torch": SimpleNamespace(load_file=load_file),
        "transformers": SimpleNamespace(DebertaV2Config=Config, DebertaV2Model=Encoder, DebertaV2Tokenizer=Tokenizer),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state


@pytest.mark.parametrize("use_pinned_cache", [False, True])
def test_native_local_construction_never_calls_upstream_loader(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch, use_pinned_cache: bool
) -> None:
    events: list[Any] = []
    state = install_fake_libraries(monkeypatch, events)
    model_name = str(snapshot)
    if use_pinned_cache:
        model_name = "fastino/gliner2-privacy-filter-PII-multi"
        _, revision = PINNED_MODELS[model_name]
        # Map the known cache name to the fixture without touching the actual
        # project's downloaded snapshots.
        monkeypatch.setattr("pii_guard.detectors.model_loading.MODEL_CACHE", snapshot.parent)
        monkeypatch.setitem(PINNED_MODELS, model_name, (snapshot.name, revision))
        (snapshot / "benchmark-source.json").write_text(json.dumps({"repo_id": model_name, "revision": revision}))
    model = load_local_model(model_name)
    assert model.name_or_path == str(snapshot)
    assert events[0] == (
        "tokenizer",
        str(snapshot),
        {
            "local_files_only": True,
            "token": False,
            "trust_remote_code": False,
            "tokenizer_file": str(snapshot / "tokenizer.json"),
        },
    )
    assert events[1][1]["model_name"] == str(snapshot)
    assert events[2] == ("encoder", {"model_type": "deberta-v2"})
    assert events[3:] == [
        ("safetensors", str(snapshot / "model.safetensors"), {"device": "cpu"}),
        "reconcile",
        ("weights", state),
        "eval",
    ]


def test_corrupt_safetensors_failure_is_typed_without_library_message(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_libraries(monkeypatch, [])

    def broken_weights(*args: object, **kwargs: object) -> object:
        raise ValueError("untrusted library message")

    monkeypatch.setattr(sys.modules["safetensors.torch"], "load_file", broken_weights)
    with pytest.raises(DetectorError, match="could not load the native local snapshot") as error:
        load_local_model(str(snapshot))
    assert "untrusted library message" not in str(error.value)
    assert isinstance(error.value.__cause__, ValueError)


def test_corrupt_config_and_missing_weights_fail_closed(snapshot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    block_neural_imports(monkeypatch)
    (snapshot / "config.json").write_text("not JSON")
    with pytest.raises(DetectorError, match="valid local JSON"):
        load_local_model(str(snapshot))
    (snapshot / "model.safetensors").unlink()
    (snapshot / "pytorch_model.bin").write_bytes(b"pickle must never be loaded")
    with pytest.raises(DetectorError, match=r"model\.safetensors"):
        load_local_model(str(snapshot))
