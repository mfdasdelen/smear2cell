"""Batch driver (``smear2cell-process``): slide discovery and resumable re-runs."""

import csv

import pytest
from conftest import make_blob_image
from PIL import Image

from smear2cell.pipeline.run import discover_slides


def test_discover_skips_plain_images_and_output_dir(tmp_path):
    for name in ("a.svs", "b.ndpi", "thumb.png", "label.jpg"):
        (tmp_path / name).touch()
    out = tmp_path / "out" / "thumbnails"
    out.mkdir(parents=True)
    (out / "c.svs").touch()

    found = discover_slides(tmp_path, None, recursive=True, exclude=tmp_path / "out")
    assert sorted(p.name for p in found) == ["a.svs", "b.ndpi"]

    # Plain images are still processed when asked for explicitly.
    pngs = discover_slides(tmp_path, ".png", recursive=False)
    assert [p.name for p in pngs] == ["thumb.png"]


def _summary(out_dir):
    with open(out_dir / "summary.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_rerun_with_features_encodes_existing_crops(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("yaml")
    torch = pytest.importorskip("torch")
    transforms = pytest.importorskip("torchvision.transforms")
    h5py = pytest.importorskip("h5py")

    from smear2cell.pipeline import run
    from smear2cell.pipeline.encoders import BaseCellEncoder, register_cell_encoder

    @register_cell_encoder("test-flat")
    class FlatEncoder(BaseCellEncoder):
        def _build(self, **kwargs):
            self.enc_name, self.embed_dim = "test-flat", 12
            tf = transforms.Compose([transforms.Resize((2, 2)), transforms.ToTensor()])
            return (lambda x: x.flatten(1)), tf, torch.float32

    img, _ = make_blob_image(size=(600, 800), radius=14)
    slide = tmp_path / "smear.png"
    Image.fromarray(img).save(slide)
    out = tmp_path / "out"
    base = [
        "--config", "blood", "--roi", "all", "--detector", "otsu", "--no-tissue",
        "--no-brightness", "--input", str(slide), "--out-dir", str(out),
        "--device", "cpu", "--workers", "2",
    ]

    # 1st run: crops only.
    assert run.main(base) == 0
    first = _summary(out)[0]
    assert first["status"] == "ok" and int(first["n_crops"]) > 0
    assert not (out / "features").exists()

    # 2nd run adds --extract-features: the slide is not skipped, only encoded.
    assert run.main([*base, "--extract-features", "--cell-encoder", "test-flat"]) == 0
    second = _summary(out)[0]
    assert second["status"] == "features_only"
    assert second["n_features"] == first["n_crops"]
    with h5py.File(out / "features" / "smear.h5") as f:
        assert f["features"].shape == (int(first["n_crops"]), 12)
        assert f["coords"].shape == (int(first["n_crops"]), 2)

    # 3rd run: everything exists -> skipped.
    assert run.main([*base, "--extract-features", "--cell-encoder", "test-flat"]) == 0
    assert _summary(out)[0]["status"] == "skipped"


def test_dicom_series_folders_keep_their_full_name(tmp_path):
    from smear2cell.io import slide_name

    a = tmp_path / "SM_1.2.826.0.1.3680043.8.498.111"
    b = tmp_path / "SM_1.2.826.0.1.3680043.8.498.222"
    a.mkdir()
    b.mkdir()
    assert slide_name(a) != slide_name(b) and slide_name(a) == a.name
    assert slide_name(tmp_path / "slide.v2.svs") == "slide.v2"


@pytest.mark.parametrize(
    "preset, roi, specimen, particles",
    [
        ("blood", "clinical", "pb", False),
        ("bone_marrow", "clinical", "bm", False),
        ("bone_marrow_particles", "clinical", "bm", True),
        ("cytospin", "all", "bm", False),
    ],
)
def test_bundled_presets(preset, roi, specimen, particles):
    from smear2cell.pipeline import run

    args = run.parse_args(["--config", preset, "--out-dir", "x"])
    assert (args.roi, args.specimen, args.particles, args.conf) == (roi, specimen, particles, 0.25)


def test_default_preset_and_roi_aliases(tmp_path):
    from smear2cell.pipeline import run

    args = run.parse_args(["--out-dir", "x"])                     # no --config -> blood
    assert (args.roi, args.specimen) == ("clinical", "pb")
    assert run.parse_args(["--out-dir", "x", "--roi", "off"]).roi == "all"
    cfg = tmp_path / "c.yaml"
    cfg.write_text("roi: off\n")                                 # YAML reads a bare off as False
    assert run.parse_args(["--config", str(cfg), "--out-dir", "x"]).roi == "all"
    assert not run.parse_args(["--config", "bone_marrow_particles", "--out-dir", "x",
                               "--no-particles"]).particles
