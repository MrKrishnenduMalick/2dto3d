from scripts.package_release import release_files


def test_release_package_is_single_colab_zip_without_desktop_or_notebook():
    paths = {p.relative_to(__import__('pathlib').Path(__file__).resolve().parents[1]).as_posix()
             for p in release_files()}
    assert "launch_colab.sh" in paths
    assert "requirements-colab.txt" in paths
    assert "smartdepth3d/editor/ui.py" in paths
    assert "tests/test_timeline_visuals.py" in paths
    assert "desktop.py" not in paths
    assert "run_desktop.bat" not in paths
    assert "SmartDepth3D_Colab.ipynb" not in paths
    assert not any(path.endswith(".pyc") for path in paths)
