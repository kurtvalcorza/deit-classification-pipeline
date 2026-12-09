"""The pinned conversion keeps the Hub checkpoint's transformers 4.x tensor names; it must load through
``ViTForImageClassification.from_pretrained`` (which maps them onto the 5.x modules), strictly, and without
the pickle ever reaching ``from_pretrained``.

The fixtures write full-size random DeiT-Small weights under their 4.x names (derived from the installed
model's names by the 5.x -> 4.x rename below; under transformers 4.x the rename changes nothing), so they run
offline under either major version.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import load_file, save_file  # noqa: E402

from deit_classification_pipeline import pipeline as pipeline_module  # noqa: E402
from deit_classification_pipeline.pipeline import (  # noqa: E402
    CONVERTED_WEIGHTS_FILE,
    MANIFEST_NAME,
    MODEL_ID,
    WEIGHTS_FILE,
    DeiTPipeline,
)
from test_pipeline import _labels_with_groups  # noqa: E402

# transformers 5.x ViT parameter names -> the 4.x names the Hub checkpoint (and its conversion) carries.
_RENAMES_TO_4X = (
    (r"^vit\.layers\.(\d+)\.attention\.q_proj\.", r"vit.encoder.layer.\1.attention.attention.query."),
    (r"^vit\.layers\.(\d+)\.attention\.k_proj\.", r"vit.encoder.layer.\1.attention.attention.key."),
    (r"^vit\.layers\.(\d+)\.attention\.v_proj\.", r"vit.encoder.layer.\1.attention.attention.value."),
    (r"^vit\.layers\.(\d+)\.attention\.o_proj\.", r"vit.encoder.layer.\1.attention.output.dense."),
    (r"^vit\.layers\.(\d+)\.mlp\.fc1\.", r"vit.encoder.layer.\1.intermediate.dense."),
    (r"^vit\.layers\.(\d+)\.mlp\.fc2\.", r"vit.encoder.layer.\1.output.dense."),
    (r"^vit\.layers\.(\d+)\.(layernorm_before|layernorm_after)\.", r"vit.encoder.layer.\1.\2."),
)


def _to_4x(name: str) -> str:
    for pattern, replacement in _RENAMES_TO_4X:
        name = re.sub(pattern, replacement, name)
    return name


def _legacy_state(model) -> dict:
    state = {_to_4x(name): value for name, value in model.state_dict().items()}
    assert len(state) == len(model.state_dict())
    assert not any(name.startswith("vit.layers.") for name in state)
    assert "vit.encoder.layer.0.attention.attention.query.weight" in state
    return state


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    """A config.json plus a 4.x-named full-size conversion whose digest is pinned for the test."""
    torch.manual_seed(0)
    model = pipeline_module.build_model()
    model.config.architectures = ["ViTForImageClassification"]
    model.config.id2label = dict(enumerate(_labels_with_groups()))
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    model.config.save_pretrained(tmp_path)
    state = _legacy_state(model)

    def write(tensors) -> None:
        target = tmp_path / CONVERTED_WEIGHTS_FILE
        pipeline_module._write_converted(tensors, target)
        monkeypatch.setattr(pipeline_module, "CONVERTED_SHA256", _sha(target))

    write(state)
    return model, state, write


def test_a_4x_named_conversion_loads_through_from_pretrained(tmp_path, snapshot):
    model, _state, _write = snapshot
    loaded = pipeline_module._load_pretrained(tmp_path)
    reference = model.state_dict()
    assert set(loaded.state_dict()) == set(reference)
    assert all(torch.equal(value, reference[name]) for name, value in loaded.state_dict().items())
    assert ".load-" not in loaded.config._name_or_path
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".load-")]  # staging removed


def test_the_loader_refuses_unexpected_missing_and_unpinned_tensors(tmp_path, snapshot, monkeypatch):
    _model, state, write = snapshot
    pipeline_module._load_pretrained(tmp_path)  # the unmodified conversion loads
    write({**state, "vit.extra.weight": torch.zeros(2)})
    with pytest.raises(RuntimeError, match="unexpected_keys.*vit.extra.weight"):
        pipeline_module._load_pretrained(tmp_path)
    write({name: value for name, value in state.items() if name != "classifier.bias"})
    with pytest.raises(RuntimeError, match="missing_keys.*classifier.bias"):
        pipeline_module._load_pretrained(tmp_path)
    write({**state, "classifier.bias": torch.zeros(3)})
    with pytest.raises(RuntimeError):
        pipeline_module._load_pretrained(tmp_path)
    write(state)
    monkeypatch.setattr(pipeline_module, "CONVERTED_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="!= pinned"):
        pipeline_module._load_pretrained(tmp_path)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".load-")]


def test_the_pickle_never_reaches_from_pretrained(tmp_path, snapshot, monkeypatch):
    from transformers import ViTForImageClassification

    _model, state, _write = snapshot
    torch.save(state, tmp_path / WEIGHTS_FILE)  # a pickle beside the conversion, as in a staged snapshot
    original = ViTForImageClassification.from_pretrained
    seen = []

    def spy(path, *args, **kwargs):
        seen.append((sorted(p.name for p in Path(path).iterdir()), kwargs))
        return original(path, *args, **kwargs)

    def refuse(*_args, **_kwargs):
        raise AssertionError("torch.load called on the serving path")

    monkeypatch.setattr(ViTForImageClassification, "from_pretrained", spy)
    monkeypatch.setattr(torch, "load", refuse)
    pipeline_module._load_pretrained(tmp_path)
    assert len(seen) == 1
    files, kwargs = seen[0]
    assert files == ["model.safetensors"]
    assert kwargs["use_safetensors"] is True and kwargs["local_files_only"] is True
    assert kwargs["trust_remote_code"] is False and kwargs["output_loading_info"] is True


def test_conversion_of_a_4x_named_pickle_keeps_names_and_is_strict(tmp_path, snapshot, pinned, monkeypatch):
    _model, state, _write = snapshot
    (tmp_path / CONVERTED_WEIGHTS_FILE).unlink()
    reference = tmp_path.parent / f"{tmp_path.name}-reference.safetensors"
    pipeline_module._write_converted(state, reference)

    def stage(tensors) -> None:
        torch.save(tensors, tmp_path / WEIGHTS_FILE)
        files = [
            {"path": name, "bytes": (tmp_path / name).stat().st_size, "sha256": _sha(tmp_path / name)}
            for name in ("config.json", WEIGHTS_FILE)
        ]
        manifest = {"modelId": MODEL_ID, "revision": pinned, "files": files}
        (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        monkeypatch.setattr(pipeline_module, "SOURCE_WEIGHTS_SHA256", files[1]["sha256"])

    stage(state)
    monkeypatch.setattr(pipeline_module, "CONVERTED_SHA256", _sha(reference))
    result = pipeline_module.convert_checkpoint(tmp_path)
    assert result["converted"]["sha256"] == _sha(reference) and result["tensors"] == len(state)
    assert set(load_file(str(tmp_path / CONVERTED_WEIGHTS_FILE))) == set(state)  # 4.x names kept
    (tmp_path / CONVERTED_WEIGHTS_FILE).unlink()
    extra = {**state, "vit.extra.weight": torch.zeros(2)}
    stage(extra)
    odd = tmp_path.parent / f"{tmp_path.name}-odd.safetensors"
    pipeline_module._write_converted(extra, odd)
    monkeypatch.setattr(pipeline_module, "CONVERTED_SHA256", _sha(odd))  # digest matches, strictness must not
    with pytest.raises(RuntimeError, match="unexpected_keys"):
        pipeline_module.convert_checkpoint(tmp_path)
    assert not (tmp_path / CONVERTED_WEIGHTS_FILE).exists() and not list(tmp_path.glob("*.partial"))


SMALL = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "image_size": 32,
    "patch_size": 8,
}


def _adapter(seed: int) -> DeiTPipeline:
    torch.manual_seed(seed)
    model = pipeline_module.build_model(**SMALL)
    pipe = DeiTPipeline.from_components(model, class_names=pipeline_module.imagenet_labels(model))
    pipe.reinitialised = pipeline_module._rehead(pipe.model, 2)
    pipe.class_names = ("frog", "truck")
    return pipe


@pytest.mark.parametrize("frozen", [False, True])
def test_an_adapter_written_with_4x_names_reloads(tmp_path, frozen):
    pipe = _adapter(seed=0)
    pipe.adapted = True
    pipe.frozen_prefixes = ("vit.",) if frozen else ()
    native = tmp_path / "native.safetensors"
    pipe.save_artifact(native)
    from safetensors import safe_open

    with safe_open(str(native), framework="pt") as handle:
        metadata = handle.metadata()
    legacy = tmp_path / "legacy.safetensors"
    save_file({_to_4x(k): v for k, v in load_file(str(native)).items()}, str(legacy), metadata=metadata)
    for artifact in (native, legacy):
        fresh = _adapter(seed=0 if frozen else 7)  # a full adapter must overwrite every weight
        fresh.apply_artifact(artifact)
        assert all(torch.equal(v, fresh.model.state_dict()[k]) for k, v in pipe.model.state_dict().items())
