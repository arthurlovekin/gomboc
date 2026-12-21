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
