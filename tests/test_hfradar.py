import hfradar

INFO = {"id": "a/b", "tags": ["license:mit"], "downloads": 1500000, "likes": 12,
        "safetensors": {"total": 1_000_000_000},
        "siblings": [{"rfilename": "model.safetensors", "size": 2 * 1024**3},
                     {"rfilename": "pytorch_model.bin", "size": 1024**3},
                     {"rfilename": "README.md", "size": 10}]}


def test_human_and_short():
    assert hfradar.human(2048) == "2.0 KB"
    assert hfradar.short(1_500_000) == "1.5M"


def test_license_and_weights():
    assert hfradar.license_of(INFO) == "mit"
    assert hfradar.license_of({}) == "sin licencia declarada"
    assert hfradar.weights_size(INFO) == {".safetensors": 2 * 1024**3, ".bin": 1024**3}


def test_vram(monkeypatch, capsys):
    monkeypatch.setattr(hfradar, "fetch", lambda *a, **k: INFO)
    assert hfradar.main(["vram", "a/b"]) == 0
    assert "fp16/bf16" in capsys.readouterr().out


def test_vram_sin_params(monkeypatch):
    monkeypatch.setattr(hfradar, "fetch", lambda *a, **k: {"id": "x"})
    assert hfradar.main(["vram", "x"]) == 1
