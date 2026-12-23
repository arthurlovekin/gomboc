def test_packages_import():
    import bodies
    import eval as eval_pkg
    assert bodies is not None
    assert eval_pkg is not None
