from eval.score import ranks_above, score_body
from tests.score_fixtures import failing_report, octahedron, passing_report


def test_larger_range_ranks_above_smaller_range():
    small_v, small_f = octahedron(stretch_x=1.05)
    large_v, large_f = octahedron(stretch_x=1.25)
    small = score_body(passing_report(small_v, small_f), small_v, small_f)
    large = score_body(passing_report(large_v, large_f), large_v, large_f)
    assert small["certified"] is True
    assert large["certified"] is True
    assert large["range"] > small["range"]
    assert ranks_above(large, small)
    assert not ranks_above(small, large)


def test_equal_range_uses_variance_tie_break():
    vertices, faces = octahedron(stretch_x=1.25)
    report = passing_report(vertices, faces)
    left = score_body(report, vertices, faces)
    right = dict(left)
    right["variance"] = left["variance"] - 1e-6
    right["rank_key"] = (1, right["range"], right["variance"])
    assert ranks_above(left, right)


def test_every_certified_body_ranks_above_every_hard_fail():
    vertices, faces = octahedron(stretch_x=1.02)
    certified = score_body(passing_report(vertices, faces), vertices, faces)
    failed_vertices, failed_faces = octahedron(stretch_x=1.8)
    failed = score_body(
        failing_report(failed_vertices, failed_faces),
        failed_vertices,
        failed_faces,
    )
    assert certified["certified"] is True
    assert failed["hard_fail"] is True
    assert failed["range"] > certified["range"]
    assert ranks_above(certified, failed)


def test_solved_bar_requires_range_and_height_gap():
    vertices, faces = octahedron(stretch_x=1.05)
    low = score_body(passing_report(vertices, faces), vertices, faces)
    assert low["range"] < 0.10
    assert low["solved"] is False

    wide_v, wide_f = octahedron(stretch_x=1.25)
    wide_report = passing_report(wide_v, wide_f)
    wide = score_body(wide_report, wide_v, wide_f)
    assert wide["range"] >= 0.10
    assert wide["solved"] is True

    tight = passing_report(wide_v, wide_f)
    size = wide["body_size"]
    tight["clustered_equilibria"][0]["height"] = 0.50
    tight["clustered_equilibria"][1]["height"] = 0.50 + 0.009 * size
    tight_score = score_body(tight, wide_v, wide_f)
    assert tight_score["certified"] is True
    assert tight_score["solved"] is False

    ok = passing_report(wide_v, wide_f)
    ok["clustered_equilibria"][0]["height"] = 0.50
    ok["clustered_equilibria"][1]["height"] = 0.50 + 0.01 * size
    ok_score = score_body(ok, wide_v, wide_f)
    assert ok_score["solved"] is True


from tests.score_fixtures import dented_mesh


def test_failures_rank_by_residual_not_by_range():
    mild_v, mild_f = octahedron(stretch_x=1.8)
    mild_report = failing_report(mild_v, mild_f)
    mild_report["clustered_equilibria"].append(
        {
            "type": "stable",
            "mixed": False,
            "representative": mild_v[2].tolist(),
            "member_count": 1,
            "height": 0.41,
            "member_indices": [0],
        }
    )
    mild = score_body(mild_report, mild_v, mild_f)

    dent_v, dent_f = dented_mesh()
    dent_report = failing_report(
        dent_v,
        dent_f,
        convex=False,
        passed=False,
        reasons=["mesh is not convex"],
    )
    dent = score_body(dent_report, dent_v, dent_f)
    assert mild["hard_fail"] is True
    assert dent["hard_fail"] is True
    assert dent["convexity_violation"] > mild["convexity_violation"]
    assert ranks_above(mild, dent)


def test_mirror_symmetry_does_not_reject_or_reorder():
    vertices, faces = octahedron(stretch_x=1.25)
    result = score_body(passing_report(vertices, faces), vertices, faces)
    assert result["mirror_symmetry"]["detected"] is True
    assert result["certified"] is True
    assert result["hard_fail"] is False
    assert "mirror" not in " ".join(result["reasons"])

