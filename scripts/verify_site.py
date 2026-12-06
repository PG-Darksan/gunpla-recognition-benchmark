#!/usr/bin/env python3
"""Headless Playwright visual & DOM integrity check for the generated GitHub Pages site."""
import http.server
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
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

            if page.locator("#m-adv-opt").count() > 0:
                page.locator("#m-adv-opt").scroll_into_view_if_needed()
                page.wait_for_timeout(400)
                page.screenshot(path=str(OUT_DIR / "03f_model_adv_opt.png"))
                page.locator("#mopt6-tbody").scroll_into_view_if_needed()
                page.wait_for_timeout(350)
                page.screenshot(path=str(OUT_DIR / "03g_model_adv_vlm.png"))

            if page.locator("#claude-rerank").count() > 0:
                page.locator("#claude-rerank").scroll_into_view_if_needed()
                page.wait_for_timeout(400)
                print("Claude Rerank KPIs:\n", page.locator("#claude-kpi-strip").inner_text())
                claude_rows = page.locator("#claude-rerank-tbody tr").count()
                print("Claude Rerank table rows:", claude_rows)
                assert claude_rows == 14, f"Expected 14 rows (Step 7 + 13 Claude configs), got {claude_rows}"
                page.screenshot(path=str(OUT_DIR / "03h_claude_rerank.png"))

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
                    print(f"OpenSet mode={mode} summary:", page.locator("#openset .sim-metrics").inner_text().replace("\n", " | "))
            page.screenshot(path=str(OUT_DIR / "05_openset.png"))

            # Scroll to Explorer & open first kit modal
            page.locator("#explorer").scroll_into_view_if_needed()
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT_DIR / "06_explorer.png"))

            page.locator("#architecture").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "06b_arch.png"))

            # Test Explorer click -> Modal
            page.locator("#kit-grid .kit-card").first.scroll_into_view_if_needed()
            page.locator("#kit-grid .kit-card").first.click()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "07_modal.png"))

            # Re-check all visible images on Tab 1
            img_tab1 = page.evaluate("""async () => {
                const imgs = Array.from(document.querySelectorAll('#pane-model img, #kit-modal img')).filter(i => i.getAttribute('src'));
                imgs.forEach(i => { i.loading = 'eager'; });
                await new Promise(r => setTimeout(r, 900));
                return {
                    total: imgs.length,
                    loaded: imgs.filter(i => i.complete && i.naturalWidth > 0).length,
                    broken: imgs.filter(i => i.complete && i.naturalWidth === 0).map(i => i.getAttribute('src'))
                };
            }""")
            print("Tab 1 images after scroll:", img_tab1)

            # Close Tab 1 modal and switch to Tab 2 (部品識別)
            page.locator("#modal-close").click()
            page.wait_for_timeout(200)
            page.locator("#tab-btn-parts").click()
            page.wait_for_timeout(800)

            pkpi_text = page.locator("#p-kpi-strip").inner_text()
            print("Tab 2 Parts KPI strip:\n", pkpi_text)
            page.screenshot(path=str(OUT_DIR / "10_parts_hero.png"))

            for sec_id, fname in [
                ("#p-dataset", "11_parts_dataset.png"),
                ("#p-models", "12_parts_models.png"),
                ("#p-ablation", "13_parts_ablation.png"),
                ("#p-formats", "14_parts_formats.png"),
                ("#p-vlm", "15_parts_vlm.png"),
                ("#p-whole-tbody", "15b_parts_whole_sheet.png"),
                ("#p-adv-opt", "15c_parts_adv_opt.png"),
                ("#popt6-tbody", "15d_parts_adv_vlm.png"),
                ("#p-errors", "16_parts_errors.png"),
                ("#p-openset", "17_parts_openset.png"),
                ("#p-explorer", "18_parts_explorer.png"),
                ("#p-architecture", "19_parts_arch.png"),
            ]:
                if page.locator(sec_id).count() > 0:
                    page.locator(sec_id).scroll_into_view_if_needed()
                    page.wait_for_timeout(450)
                    page.screenshot(path=str(OUT_DIR / fname))

            # Test Tab 2 Open-Set simulator mode buttons
            page.locator("#p-openset").scroll_into_view_if_needed()
            for mode in ["gemini_flash_pc", "combined_conf", "gemini_pro_pc"]:
                btn = page.locator(f'[data-psim-mode="{mode}"]')
                if btn.count() > 0:
                    btn.click()
                    page.wait_for_timeout(150)
                    print(f"Parts OpenSet mode={mode}:", page.locator("#p-openset .sim-metrics").inner_text().replace("\n", " | "))

            # Test Tab 2 Explorer filter & Part Detail Modal
            page.locator("#p-explorer").scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.locator("#part-grid .kit-card").first.click()
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT_DIR / "20_part_modal.png"))

            # Force load all images in Tab 2 to verify zero broken images
            img_tab2 = page.evaluate("""async () => {
                const imgs = Array.from(document.querySelectorAll('#pane-parts img, #part-modal img'));
                imgs.forEach(i => { i.loading = 'eager'; });
                await new Promise(r => setTimeout(r, 900));
                return {
                    total: imgs.length,
                    loaded: imgs.filter(i => i.complete && i.naturalWidth > 0).length,
                    broken: imgs.filter(i => i.complete && i.naturalWidth === 0).map(i => i.getAttribute('src'))
                };
            }""")
            print("Tab 2 images after scroll:", img_tab2)

            # Mobile viewport check (both Tab 2 and Tab 1)
            page.set_viewport_size({"width": 390, "height": 844})
            page.locator("#pmodal-close").click()
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(300)
            overflow_p = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
            print("Mobile horizontal overflow (Tab 2 Parts):", overflow_p)
            page.screenshot(path=str(OUT_DIR / "21_mobile_parts.png"))

            page.locator("#tab-btn-model").click()
            page.wait_for_timeout(300)
            overflow_m = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
            print("Mobile horizontal overflow (Tab 1 Model):", overflow_m)
            page.screenshot(path=str(OUT_DIR / "08_mobile_model.png"))

            browser.close()
    finally:
        httpd.shutdown()

    print("JS/Console errors:", errors)


if __name__ == "__main__":
    main()
