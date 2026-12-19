import sys
import types

from voicedeid.metrics import EcapaEmbedder


def test_ecapa_loader_uses_copy_strategy_without_symlinks(monkeypatch, tmp_path):
    calls = {}

    class LocalStrategy:
        COPY = object()

    class EncoderClassifier:
        @classmethod
        def from_hparams(cls, **kwargs):
            calls.update(kwargs)
            return object()

    torch_module = types.ModuleType("torch")
    speechbrain_module = types.ModuleType("speechbrain")
    inference_module = types.ModuleType("speechbrain.inference")
    speaker_module = types.ModuleType("speechbrain.inference.speaker")
    speaker_module.EncoderClassifier = EncoderClassifier
    utils_module = types.ModuleType("speechbrain.utils")
    fetching_module = types.ModuleType("speechbrain.utils.fetching")
    fetching_module.LocalStrategy = LocalStrategy

    for name, module in {
        "torch": torch_module,
        "speechbrain": speechbrain_module,
        "speechbrain.inference": inference_module,
        "speechbrain.inference.speaker": speaker_module,
        "speechbrain.utils": utils_module,
        "speechbrain.utils.fetching": fetching_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    classifier = EcapaEmbedder(savedir=str(tmp_path / "ecapa"))._ensure()

    assert classifier is not None
    assert calls["local_strategy"] is LocalStrategy.COPY
    assert calls["savedir"] == str(tmp_path / "ecapa")
