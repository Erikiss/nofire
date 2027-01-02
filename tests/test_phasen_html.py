"""The standalone chart must distinguish measurements from size-model estimates."""

import html
import math
import shutil

import pytest

from dauerfeuer.phasen_html import render


def _curve(label="Fester Rang 8", left=(.02, .09), right=(.01, .10)):
    def point(pair):
        return dict(positional=pair[0], content=pair[1])
    return dict(label=label, left=point(left), right=point(right))


@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), -1, 0, 1.1, True])
def test_show_only_complete_physical_curves(missing):
    partial = _curve("Unvollständig", right=(missing, .08))
    document = render({"valid": _curve(), "bad": partial})
    assert document.count("<option>") == 1
    assert "Offen für Unvollständig" in document
    assert "NaN" not in document and "Infinity" not in document
    for curves in ({}, {"bad": partial}, {"bad": None}):
        document = render(curves)
        assert "Offen" in document and "<svg" not in document and "<input" not in document


def test_no_unescaped_labels_or_external_scripts():
    label = '</script><img src="x">'
    document = render({"r": _curve(label)})
    assert label not in document and html.escape(label) in document
    assert "<script src" not in document and "https://" not in document


def test_curve_control_offline_and_inline():
    """Optional browser integration test for a development machine with local Chromium."""
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("No local Chromium")
    api = pytest.importorskip("playwright.sync_api")
    curves = {"fixed": _curve(), "equal": _curve("Gleich", (.1, .1), (.1, .1)),
              "excess": _curve("Steil", (.02, .1), (.8, .1))}
    document = render(curves)
    with api.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 320, "height": 850}, offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_content(document)
        values = page.locator("dd")
        assert "Messwert" in page.inner_text(".status")
        assert values.all_text_contents() == ["1,00 %", "10,00 %", "10,00", "84,3°"]
        assert page.locator("svg polyline").count() == 4
        assert page.evaluate("document.documentElement.scrollWidth") <= 320
        page.click("button[value='410']")
        assert values.all_text_contents()[0:3] == ["2,00 %", "9,00 %", "4,50"]
        page.fill("input", "860")
        assert "Interpolation" in page.inner_text(".status")
        t = math.log(860/410)/math.log(1400/410)
        assert values.nth(0).inner_text() == f"{2 * .5**t:.2f} %".replace(".", ",")
        page.click("button[value='6900']")
        assert "Extrapolation" in page.inner_text(".warning")
        page.select_option("select", index=1)
        assert values.all_text_contents()[-2:] == ["1,00", "45,0°"]
        page.select_option("select", index=2)
        assert "offen" in page.inner_text(".warning")
        assert values.all_text_contents() == ["–"] * 4
        page.click("button[value='1400']")
        assert "Messwert" in page.inner_text(".status") and values.first.inner_text() == "80,00 %"
        page.set_content('<iframe sandbox="allow-scripts" srcdoc="' + html.escape(document) + '"></iframe>')
        assert page.frame_locator("iframe").locator("dd").first.inner_text() == "1,00 %"
        assert not errors
        browser.close()
