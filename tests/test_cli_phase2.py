"""Colourisation and captioning through the command line (offline, CPU)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_cli_colorization_and_caption(tmp_path):
    from src.cli import main
    from src.data.sources import SyntheticSource

    ov = ["--override", f"paths.outputs={tmp_path}"]
    img = tmp_path / "bird.png"
    SyntheticSource(3, 2, 80).get_image(1).save(img)
    for task, cfg, run in (("colorization", "smoke_color.yaml", "smoke_color"), ("caption", "smoke_caption.yaml", "smoke_caption")):
        assert main(["train", "--task", task, "--config", str(ROOT / "configs" / cfg), *ov]) == 0
        ckpt = tmp_path / "runs" / run / "best.pt"
        assert ckpt.exists() and (tmp_path / "runs" / run / "metrics.json").exists()
        assert main(["evaluate", "--task", task, "--checkpoint", str(ckpt), "--split", "val"]) == 0
        assert main(["predict", "--task", task, "--image", str(img), "--checkpoint", str(ckpt),
                     "--output", str(tmp_path / f"{task}.png")]) == 0
        assert main(["compare", "--task", task, "--config", str(ROOT / "configs" / "smoke.yaml"), *ov]) == 0
    assert (tmp_path / "colorization.png").exists()
    assert main(["benchmark", "--task", "colorization", "--checkpoint", str(tmp_path / "runs" / "smoke_color" / "best.pt"),
                 *ov]) == 0
    assert main(["benchmark", "--task", "caption", "--no-blip",
                 "--checkpoint", str(tmp_path / "runs" / "smoke_caption" / "best.pt"), *ov]) == 0
