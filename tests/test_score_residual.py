from eval.score import residual_components
from tests.score_fixtures import dented_mesh, failing_report, octahedron, passing_report


def test_stable_pass_has_zero_residual_components():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    residual = residual_components(report, 0.0)
    assert residual["convexity_violation"] == 0.0
    assert residual["equilibrium_error"] == 0.0
    assert residual["resolution_error"] == 0.0


def test_residual_orders_convexity_then_equilibria_then_resolution():
    vertices, faces = octahedron(stretch_x=1.2)
    mild = failing_report(vertices, faces)
    mild["clustered_equilibria"].append(
        {
            "type": "stable",
            "mixed": False,
            "representative": vertices[2].tolist(),
            "member_count": 1,
            "height": 0.41,
            "member_indices": [0],
        }
    )
    severe = failing_report(vertices, faces)
    severe["clustered_equilibria"].extend(
        [
            {
                "type": "stable",
                "mixed": False,
                "representative": vertices[2].tolist(),
                "member_count": 1,
                "height": 0.41,
                "member_indices": [0],
            },
            {
                "type": "unstable",
                "mixed": False,
                "representative": vertices[3].tolist(),
                "member_count": 1,
                "height": 0.69,
                "member_indices": [1],
            },
        ]
    )
    dent_vertices, dent_faces = dented_mesh()
    dent = failing_report(dent_vertices, dent_faces, convex=False)
    resolution = failing_report(vertices, faces)
    resolution["clustered_equilibria"].append(
        {
            "type": "stable",
            "mixed": False,
            "representative": vertices[2].tolist(),
            "member_count": 1,
            "height": 0.41,
            "member_indices": [0],
        }
    )
    resolution["resolution"] = {"stable": False, "history": []}

    r_mild = residual_components(mild, 0.0)
    r_severe = residual_components(severe, 0.0)
    r_dent = residual_components(dent, 0.4)
    r_res = residual_components(resolution, 0.0)

    assert r_mild["equilibrium_error"] < r_severe["equilibrium_error"]
    assert r_dent["convexity_violation"] > r_mild["convexity_violation"]
    assert r_res["resolution_error"] > 0.0
    mild_key = (
        r_mild["convexity_violation"],
        r_mild["equilibrium_error"],
        r_mild["resolution_error"],
    )
    severe_key = (
        r_severe["convexity_violation"],
        r_severe["equilibrium_error"],
        r_severe["resolution_error"],
    )
    dent_key = (
        r_dent["convexity_violation"],
        r_dent["equilibrium_error"],
        r_dent["resolution_error"],
    )
    res_key = (
        r_res["convexity_violation"],
        r_res["equilibrium_error"],
        r_res["resolution_error"],
    )
    assert mild_key < severe_key
    assert mild_key < dent_key
    assert mild_key < res_key
