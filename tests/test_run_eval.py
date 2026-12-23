from eval.run_eval import evaluate_controls


def test_controls_fail_as_required(tmp_path):
    result = evaluate_controls(tmp_path, n_polar=16, n_azimuth=32)
    assert result["cube"]["passed"] is False
    assert result["pyramid"]["passed"] is False
    assert result["sphere"]["passed"] is False
