"""Test both standalone lab copies. Run directly for Playwright controller tests."""

import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ControllerBundleTests(unittest.TestCase):
    def test_both_labs_contain_identical_controller_code(self):
        scripts = []
        for path in ("index.html", "docs/index.html"):
            html = (ROOT / path).read_text(encoding="utf-8")
            self.assertEqual(html.count('id="padOpen"'), 1)
            script = html.split("<script>", 1)[1].split("</script>", 1)[0]
            self.assertIn("navigator.getGamepads", script)
            self.assertIn("function connectLabController", script)
            scripts.append(script)
        self.assertEqual(scripts[0], scripts[1])
        if shutil.which("node"):
            subprocess.run(["node", "--check"], input=scripts[0].encode(), check=True)


@unittest.skipUnless(os.environ.get("LAB_BROWSER_TESTS") == "1", "Optional browser test")
class LabBrowserTests(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import sync_playwright

        runtime = sync_playwright().start()
        self.addCleanup(runtime.stop)
        browser = runtime.chromium.launch(executable_path=os.environ.get("LAB_CHROMIUM"))
        self.addCleanup(browser.close)
        self.page = browser.new_page(
            reduced_motion="reduce", viewport={"width": 1365, "height": 1000}
        )
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto((ROOT / "docs/index.html").as_uri())

    def test_controller(self):
        page = self.page
        loc = page.locator

        def sample(command=""):
            page.evaluate(
                "()=>{" + command + ";return new Promise(resolve=>"
                "requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true))))}"
            )

        def tap(index):
            sample(f"pro.buttons[{index}].pressed=true")
            sample(f"pro.buttons[{index}].pressed=false")

        page.add_init_script("""
// Sparse slots, with the wake button already held.
window.pro={index:2,id:"Nintendo Switch Pro Controller (057e)", connected:true,
    mapping:"standard",axes:[0,0,0,0],
    buttons:Array.from({length:18},()=>({pressed:false,value:0}))};
pro.buttons[1].pressed=true;
Object.defineProperty(navigator,"getGamepads",{value:()=>[null,null,pro]});
// Observe the rendered position without exposing or mutating the model.
const proto=CanvasRenderingContext2D.prototype, original=proto.arc;
proto.arc=function(x,y,...args){
    if(this.canvas.id==="radiationCanvas" && args[0]>12)window.positionX=x;
    return original.call(this,x,y,...args);
};
""")
        page.reload()
        sample()
        self.assertEqual(loc("#padName").text_content(), "Switch Pro connected")
        self.assertFalse(loc("#padPanel").is_visible())
        sample("pro.buttons[1].pressed=false")
        tap(9)
        sample()
        origin = page.evaluate("positionX")
        sample("pro.axes[0]=0.1")
        sample("pro.axes[0]=0")
        self.assertAlmostEqual(page.evaluate("positionX"), origin)
        sample("pro.axes[0]=0.93")
        sample("pro.axes[0]=0")
        self.assertGreater(page.evaluate("positionX"), origin)
        tap(0)
        self.assertAlmostEqual(page.evaluate("positionX"), origin, delta=0.5)

        self.assertEqual(loc("#timeSlider").input_value(), "180")
        tap(5)
        self.assertEqual(loc("#timeSlider").input_value(), "240")
        tap(5)
        self.assertEqual(loc("#timeSlider").input_value(), "500")
        tap(6)
        self.assertEqual(loc("#timeSlider").input_value(), "490")
        tap(14)
        self.assertEqual(loc("#qubitSelect").input_value(), "12")
        self.assertEqual(loc("#padValue").text_content(), "12")
        tap(13)
        tap(15)
        self.assertEqual(loc("#scrambleSlider").input_value(), "73")
        self.assertEqual(loc("#padValue").text_content(), "0.73")
        tap(3)
        tap(2)
        self.assertRegex(loc("#toast").text_content(), "Decode pulse measured|No packet overlap")
        tap(1)
        self.assertEqual(loc("#playButton").get_attribute("aria-label"), "Pause evaporation")

        # A held control must advance again after the initial step.
        sample("pro.buttons[7].pressed=true")
        first_step = float(loc("#timeSlider").input_value())
        page.wait_for_function(
            "value => Number(document.querySelector('#timeSlider').value) > value",
            arg=first_step,
            timeout=3500,
        )
        sample("pro.buttons[7].pressed=false")
        self.assertGreater(float(loc("#timeSlider").input_value()), first_step)
        tap(1)
        tap(8)
        self.assertTrue(loc("#padPanel").is_visible())
        self.assertEqual(loc("#playButton").get_attribute("aria-label"), "Play evaporation")
        tap(7)
        self.assertTrue(loc("#padLayout:focus").count())
        loc("#padDead").fill("24")
        loc("[data-bind=top]").click()
        tap(2)
        self.assertEqual(loc("[data-bind=top] small").text_content(), "#2")
        self.assertEqual(loc("[data-bind=left] small").text_content(), "#3")
        page.reload()
        sample("pro.buttons[1].pressed=false")
        tap(8)
        self.assertEqual(loc("#padDead").input_value(), "24")
        self.assertEqual(loc("[data-bind=top] small").text_content(), "#2")
        loc("#padReset").click()
        loc("[data-bind=back]").click()
        sample("pro.connected=false")
        self.assertFalse(loc("#padCapture").is_visible())
        sample("pro.mapping='';pro.connected=true;pro.buttons[1].pressed=true")
        self.assertTrue(loc("#padPanel").is_visible())
        self.assertIn("Raw input", loc("#padTip").text_content())
        sample("pro.buttons[1].pressed=false")
        tap(0)
        self.assertFalse(loc("#padPanel").is_visible())
        tap(9)
        tap(1)
        sample("pro.connected=false")
        self.assertEqual(loc("#playButton").get_attribute("aria-label"), "Play evaporation")
        self.assertFalse(loc("#padKeys").is_visible())
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()
