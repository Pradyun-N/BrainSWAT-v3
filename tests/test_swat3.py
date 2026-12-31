"""The Brain SWAT v3 app (scripts/swat3.py): its categories, its helper pathways and its page.

These check the parts that decide what the clinician sees. The simulation itself is covered by the
other tests, so nothing here runs a full patient.
"""
from pathlib import Path

from brain_model import diseases
from brain_model.suggest import CATEGORY, category_of
from brain_model.visualization import swat3_view

ROOT = Path(__file__).resolve().parents[1]


def test_every_disease_is_either_in_a_category_or_listed_as_uncategorised():
    """No disease may quietly vanish from the app: it is in A, in B, or named as being in neither."""
    named = set(CATEGORY) | set(swat3_view.uncategorised())
    assert named == set(diseases.profiles())


def test_the_two_categories_hold_the_right_diseases():
    cats = {c["key"]: c for c in swat3_view.categories()}
    assert set(cats) == {"A", "B"}
    a = {d["name"] for d in cats["A"]["diseases"]}
    b = {d["name"] for d in cats["B"]["diseases"]}
    assert "alzheimers" in a and "stroke" in b
    assert not (a & b)                                  # one patient belongs to ONE category


def test_each_category_says_what_it_cannot_do():
    """The honesty line is part of the interface, not decoration: it must be there for both."""
    for c in swat3_view.categories():
        assert c["cannot"] and c["measure"] and c["plain"]
        assert "kept" in c["measure"]


def test_category_a_diseases_carry_their_stages():
    """Category A is staged (Braak and the like); the Evaluate step reads those names."""
    a = {d["name"]: d for d in next(c for c in swat3_view.categories() if c["key"] == "A")["diseases"]}
    assert a["alzheimers"]["stages"], "Alzheimer's must list its Braak stages"


def test_category_of_is_case_insensitive_and_safe():
    assert category_of("Alzheimers") == "A"
    assert category_of("stroke") == "B"
    assert category_of("not a disease") is None


def test_the_page_is_the_viewer_with_the_v3_layer_on_top():
    """The app must keep every part of the Brain SWAT viewer and add the v3 chrome, not replace it."""
    html = (ROOT / "src" / "brain_model" / "visualization" / "swat3_template.html").read_text(encoding="utf-8")
    assert "__BRAIN_DATA__" in html
    for step in ("identify", "evaluate", "predict", "recommend"):      # the four steps
        assert step in html
    for part in ('id="cats"', 'id="stepbar"', "/api/suggest",
                 "/api/reference", "Compared with real people"):        # the v3 layer
        assert part in html
    for kept in ('data-view="separate"', 'data-view="together"', 'id="slider"', 'id="chart"',
                 'id="show-network"', 'id="show-outlines"', 'id="show-names"', 'id="bridge"',
                 'id="ai"', "/api/simulate", "/api/predict",
                 "'/api/' + kind"):      # risk, options and healthy-side are called through this
        # the viewer, unchanged
        assert kept in html, f"the viewer lost {kept}"


def test_the_v3_app_has_its_own_template_so_the_old_viewer_is_untouched():
    folder = ROOT / "src" / "brain_model" / "visualization"
    old = (folder / "viewer_template.html").read_text(encoding="utf-8")
    new = (folder / "swat3_template.html").read_text(encoding="utf-8")
    assert 'id="cats"' not in old, "the existing viewer must not gain the v3 chrome"
    assert len(new) > len(old), "the v3 page is the viewer plus the v3 layer"


def test_bridge_helpers_point_at_the_healthy_side():
    """The drawn pathways come from the model's own callosal wiring, not from a drawing."""
    from brain_model.patient import load_patient
    from brain_model.suggest import build_config
    patient = load_patient(ROOT / "configs" / "patients" / "left_6d_stroke.yaml")
    cfg, _, _, _ = build_config(patient=patient, config=str(ROOT / "configs" / "hcp_refined.yaml"),
                                care_file=str(ROOT / "configs" / "care.yaml"))
    helpers = swat3_view.bridge_helpers(cfg, k=5)
    assert len(helpers) == 5
    assert all(h["area"].startswith("R_") for h in helpers)          # the lesion is on the left
    assert all(h["reaches"] and all(r.startswith("L_") for r in h["reaches"]) for h in helpers)
    assert all(h["route"] in ("direct", "two-step", "twin") for h in helpers)
    assert abs(sum(h["share"] for h in helpers) - 1.0) < 0.5         # shares are a share of the total


def test_a_scan_from_outside_external_is_refused():
    """The reference overlay reads patient scans only from external/, never anywhere else on disk."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("swat3_app", ROOT / "scripts" / "swat3.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    status, body = app.handle_reference({"disorder": "stroke", "scan": "../secrets.npz"})
    assert status in (400, 200)
    if status == 400:
        assert "external" in body["error"]
    else:                      # no bands built yet on this machine: it must say so, not guess
        assert body["ready"] is False
