"""The report finds STORM runs, measures their drift and says what limits them."""
import numpy as np
import pytest
import tifffile

from imswitch.imcontrol.model import smlm_report as report
from imswitch.imcontrol.model.managers.rs232.virtual_smlm import SMLMSimulator
from imswitch.imcontrol.model.smlm import CSV_HEADER, LocalizationSettings, Localizer, csv_lines

SETTINGS = LocalizationSettings(psf_sigma_px=1.05, electrons_per_adu=0.5)


def _run(folder, n=1500, drift=(0.0, 0.0, 0.0), name="run"):
    simulator, localizer = SMLMSimulator(driftUmPerMin=drift), Localizer(SETTINGS)
    frames = np.stack([simulator.render({}, {1: 1000, 2: 20}.get, 10) for _ in range(n + 50)])[50:]
    folder.mkdir(parents=True)
    path = folder / f"{name}_locs.csv"
    path.write_text(CSV_HEADER + "".join(csv_lines(localizer.localize(frames), 100.0)))
    return path, frames


@pytest.fixture(scope="module")
def drifting(tmp_path_factory):
    # 1.2 µm per minute: 300 nm in the 15 s of the run, and out of focus at the end
    return _run(tmp_path_factory.mktemp("storm") / "a", drift=(1.0, -0.6, 2.4))


def test_drift_focus_and_resolution_of_a_run(drifting):
    result = report.analyse_path(drifting[0])
    numbers = result["numbers"]
    assert numbers["drift"] == pytest.approx(290, abs=30)
    assert numbers["drift_error"] < 15
    assert numbers["width_change"] > 1.2
    assert numbers["resolution_corrected"] < 0.6 * numbers["resolution"]
    text = " ".join(numbers["findings"])
    assert "Drift of" in text and "focus drifted" in text


def test_the_report_has_every_run_and_leaves_the_folders_alone(drifting, tmp_path):
    source = drifting[0].parent.parent
    before = sorted(source.rglob("*"))
    (tmp_path / "broken_locs.csv").write_text('"frame","x [nm]","y [nm]"\nno,numbers,here\n')
    code = report.main([str(source), str(tmp_path), "--out", str(tmp_path / "out"), "--corrected"])
    assert code == 0 and sorted(source.rglob("*")) == before
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert page.count("<h2>") == 1 and "data:image/png;base64," in page
    assert (tmp_path / "out" / "runs.csv").read_text(encoding="utf-8").count("\n") == 2
    corrected = report.read_table(tmp_path / "out" / "run_corrected.csv")
    raw = report.read_table(drifting[0])
    assert len(corrected["x"]) == len(raw["x"]) and np.allclose(corrected["photons"],
                                                               raw["photons"], atol=0.1)
    assert np.abs(corrected["x"] - raw["x"]).max() > 150


def test_a_raw_stack_is_localized_first(drifting, tmp_path):
    path = tmp_path / "raw.ome.tiff"
    tifffile.imwrite(path, drifting[1][:130], metadata={"axes": "TYX", "PhysicalSizeX": 0.1,
                                                        "PhysicalSizeXUnit": "µm"})
    assert list(report.find_runs(tmp_path)) == [path]
    table, n_frames, pixel_nm = report.localize_stack(path, SETTINGS)
    expected = report.read_table(drifting[0])
    assert n_frames == 130 and pixel_nm == pytest.approx(100)
    assert len(table["x"]) == (expected["frame"] <= 130).sum()


def test_other_programs_names_of_the_columns(tmp_path):
    path = tmp_path / "picasso.csv"
    path.write_text("id,frame,x [nm],y [nm],intensity [photon],uncertainty_xy [nm]\n"
                    "1,1,100.5,200.5,900,12\n2,3,101,201,800,14\n")
    table = report.read_table(path)
    assert table["x"].tolist() == [100.5, 101] and table["precision"].tolist() == [12, 14]
    with pytest.raises(ValueError, match="no column"):
        (tmp_path / "other.csv").write_text("a,b\n1,2\n")
        report.read_table(tmp_path / "other.csv")


def test_an_almost_empty_run_is_named_as_such():
    table = {"frame": np.arange(1, 20.0), "x": np.arange(19.0), "y": np.arange(19.0)}
    numbers = report.analyse(table, 1000)["numbers"]
    assert numbers["drift"] is None and "too few" in numbers["findings"][0]
