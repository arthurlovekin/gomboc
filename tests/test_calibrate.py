import bodies.calibrate as calibrate
from bodies.calibrate import calibrate_parameters, mesh_com


def test_mesh_com_near_origin_for_sphere_like_small_d():
    com = mesh_com(c=0.275, d=0.0, n_polar=16, n_azimuth=32)
    assert abs(com[0]) < 1e-9
    assert abs(com[1]) < 1e-9
    assert abs(com[2]) < 1e-9


def test_calibrate_returns_history():
    result = calibrate_parameters(n_polar=16, n_azimuth=32)
    assert "history" in result
    assert len(result["history"]) >= 1
    assert "c" in result and "d" in result


def test_calibrate_tries_d_1e_6_before_failing(monkeypatch):
    monkeypatch.setattr(calibrate, "_mesh_convex", lambda *args, **kwargs: False)
    result = calibrate.calibrate_parameters(n_polar=8, n_azimuth=16)
    tried_d = [item["d"] for item in result["history"]]
    assert 1e-6 in tried_d
    assert result["d"] == 1e-6
    assert result.get("failed") is True
