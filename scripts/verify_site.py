#!/usr/bin/env python3
"""Headless Playwright visual & DOM integrity check for the generated GitHub Pages site."""
import http.server
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

DOCS_DIR = Path("/home/antigravity/gunpla-id-benchmark/docs")
OUT_DIR = Path("/tmp/site_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DOCS_DIR), **kwargs)

    def log_message(self, format, *args):
        pass


def main():
    httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    errors = []
    broken_imgs = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
            page.on("console", lambda msg: errors.append(f"CONSOLE_ERR: {msg.text}") if msg.type == "error" else None)

            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            page.wait_for_timeout(1200)

            # Check images (force scroll through page or check eager ones + sample explorer)
            img_stats = page.evaluate("""() => {
                const imgs = Array.from(document.querySelectorAll('img'));
                return {
                    total: imgs.length,
                    loaded: imgs.filter(i => i.complete && i.naturalWidth > 0).length,
                    broken: imgs.filter(i => i.complete && i.naturalWidth === 0).map(i => i.getAttribute('src'))
                };
            }""")
            print("Images:", img_stats)

            kpi_text = page.locator("#kpi-strip").inner_text()
            print("KPI strip:\n", kpi_text)

            # Screenshot hero + KPI + summary
            page.screenshot(path=str(OUT_DIR / "01_hero.png"))

            # Scroll to Backbones
            page.locator("#backbones").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "02_backbones.png"))

            # Scroll to Ablation & BG Demo
            page.locator("#ablation").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "03_ablation.png"))

            page.locator("#bg-impact-wrap").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "03b_bg_demo.png"))

            # Scroll to Contour+BG Deep Dive (Section 03 1-B)
            if page.locator("#contour-study").count() > 0:
                page.locator("#contour-study").scroll_into_view_if_needed()
                page.wait_for_timeout(400)
                page.screenshot(path=str(OUT_DIR / "03b2_contour_study.png"))
                page.locator("#contour-step7-wrap").scroll_into_view_if_needed()
                page.wait_for_timeout(300)
                page.screenshot(path=str(OUT_DIR / "03b3_contour_step7.png"))

            # Scroll to VLM section (Section 04)
            page.locator("#vlm").scroll_into_view_if_needed()
            page.wait_for_timeout(500)
            vlm_kpi = page.locator("#vlm .kpi-strip").inner_text()
            print("VLM KPIs:\n", vlm_kpi)
            page.screenshot(path=str(OUT_DIR / "03c_vlm_top.png"))

            page.locator("#vlm-cost-svg-wrap").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "03d_vlm_chart_demo.png"))

            if page.locator("#vlm-contour-card").count() > 0:
                page.locator("#vlm-contour-card").scroll_into_view_if_needed()
                page.wait_for_timeout(400)
                page.screenshot(path=str(OUT_DIR / "03e_vlm_contour.png"))

            # Scroll to Errors & OpenSet
            page.locator("#errors").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "04_errors.png"))

            page.locator("#openset").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "05_openset_pro.png"))

            # Test Open-Set 3-mode switcher
            for mode in ["gemini_flash_pc", "combined_conf", "gemini_pro_pc"]:
                btn = page.locator(f'[data-sim-mode="{mode}"]')
                if btn.count() > 0:
                    btn.click()
                    page.wait_for_timeout(200)
                    print(f"OpenSet mode={mode} summary:", page.locator(".sim-metrics").inner_text().replace("\n", " | "))
            page.screenshot(path=str(OUT_DIR / "05_openset.png"))

            # Scroll to Explorer & open first kit modal
            page.locator("#explorer").scroll_into_view_if_needed()
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT_DIR / "06_explorer.png"))

            page.locator("#architecture").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "06b_arch.png"))

            # Test Explorer click -> Modal
            page.locator(".kit-card").first.scroll_into_view_if_needed()
            page.locator(".kit-card").first.click()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "07_modal.png"))

            # Re-check all images after scrolling through page
            img_after = page.evaluate("""() => {
                const imgs = Array.from(document.querySelectorAll('img'));
                return {
                    total: imgs.length,
                    loaded: imgs.filter(i => i.complete && i.naturalWidth > 0).length,
                    broken: imgs.filter(i => i.complete && i.naturalWidth === 0).map(i => i.getAttribute('src'))
                };
            }""")
            print("Images after scroll:", img_after)

            # Mobile viewport check
            page.set_viewport_size({"width": 390, "height": 844})
            page.locator("#modal-close").click()
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(300)
            overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
            print("Mobile horizontal overflow:", overflow)
            page.screenshot(path=str(OUT_DIR / "08_mobile.png"))

            page.locator("#vlm").scroll_into_view_if_needed()
            page.wait_for_timeout(300)
            overflow_vlm = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
            print("Mobile horizontal overflow at #vlm:", overflow_vlm)
            page.screenshot(path=str(OUT_DIR / "08b_mobile_vlm.png"))

            browser.close()
    finally:
        httpd.shutdown()

    print("JS/Console errors:", errors)


if __name__ == "__main__":
    main()
