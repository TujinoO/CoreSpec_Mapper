"""Build a CPU copy of the existing packaged V2 weights; no training or downloading."""

from pathlib import Path
import torch
from corespec_mapper.foreground_model import (
    _model_class,
    default_foreground_model_package,
)

if __name__ == "__main__":
    model = _model_class(torch)()
    state = torch.load(
        default_foreground_model_package() / "weights.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(
        {
            k.removeprefix("module."): v
            for k, v in state.get("state_dict", state).items()
        }
    )
    model.eval()
    destination = Path("tools/studio-model.onnx")
    torch.set_num_threads(4)
    with torch.no_grad():
        patch = torch.zeros(1, 3, 512, 512)
        torch.onnx.export(
            model,
            patch,
            destination,
            input_names=["x"],
            output_names=["y"],
            opset_version=17,
            dynamo=False,
        )
        import onnxruntime as ort

        arr = patch.uniform_(-1, 1)
        out = ort.InferenceSession(
            str(destination), providers=["CPUExecutionProvider"]
        ).run(None, {"x": arr.numpy()})[0]
        err = abs(model(arr).numpy() - out).max()
        print("max abs", err)
        assert err < 0.001
