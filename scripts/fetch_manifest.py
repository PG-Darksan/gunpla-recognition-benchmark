#!/usr/bin/env python3
"""Curated 100-kit Gunpla Catalog + 20 Out-of-Catalog Unknowns definition & Dalong metadata fetcher."""
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 100 Catalog Kits carefully balanced across grades, series, hard-negative clusters, and 4 eval tiers (25 each)
# Tuple: (kit_id, dalong_cat, href_slug, display_name_jp, grade, series, hard_group, eval_tier)
# eval_tier: "T1_pose", "T2_closeup", "T3_wild_bg", "T4_hard_deg"
CATALOG_KITS = [
    # --- Cluster 1: RX-78-2 Family (6 kits incl. PG) ---
    ("K001", "HG", "h191", "HGUC RX-78-2 ガンダム (REVIVE)", "HG", "機動戦士ガンダム", "RX-78-2", "T1_pose"),
    ("K002", "HG", "h21", "HGUC RX-78-2 ガンダム (旧版)", "HG", "機動戦士ガンダム", "RX-78-2", "T2_closeup"),
    ("K003", "RG", "rg01", "RG RX-78-2 ガンダム", "RG", "機動戦士ガンダム", "RX-78-2", "T3_wild_bg"),
    ("K004", "RG", "rg40", "RG RX-78-2 ガンダム Ver.2.0", "RG", "機動戦士ガンダム", "RX-78-2", "T4_hard_deg"),
    ("K005", "MG", "m172", "MG RX-78-2 ガンダム Ver.3.0", "MG", "機動戦士ガンダム", "RX-78-2", "T1_pose"),
    ("K006", "PG", "p19", "PG UNLEASHED RX-78-2 ガンダム", "PG", "機動戦士ガンダム", "RX-78-2", "T3_wild_bg"),

    # --- Cluster 2: Zaku II Family (5 kits: grade + color variants) ---
    ("K007", "HG", "h234", "HGUC シャア専用ザクII (REVIVE)", "HG", "機動戦士ガンダム", "ZAKU-II", "T1_pose"),
    ("K008", "HG", "h241", "HGUC 量産型ザクII (REVIVE)", "HG", "機動戦士ガンダム", "ZAKU-II", "T2_closeup"),
    ("K009", "RG", "rg02", "RG MS-06S シャア専用ザク", "RG", "機動戦士ガンダム", "ZAKU-II", "T3_wild_bg"),
    ("K010", "RG", "rg04", "RG MS-06F 量産型ザク", "RG", "機動戦士ガンダム", "ZAKU-II", "T4_hard_deg"),
    ("K011", "MG", "mg98", "MG MS-06S シャア専用ザク Ver.2.0", "MG", "機動戦士ガンダム", "ZAKU-II", "T2_closeup"),

    # --- Cluster 3: Unicorn / Banshee Family (5 kits) ---
    ("K012", "HG", "h100", "HGUC ユニコーンガンダム (デストロイ)", "HG", "機動戦士ガンダムUC", "UNICORN", "T1_pose"),
    ("K013", "HG", "h101", "HGUC ユニコーンガンダム (ユニコーン)", "HG", "機動戦士ガンダムUC", "UNICORN", "T2_closeup"),
    ("K014", "HG", "h134", "HGUC バンシィ (デストロイモード)", "HG", "機動戦士ガンダムUC", "UNICORN", "T3_wild_bg"),
    ("K015", "RG", "rg25", "RG ユニコーンガンダム", "RG", "機動戦士ガンダムUC", "UNICORN", "T4_hard_deg"),
    ("K016", "MG", "m130", "MG RX-0 ユニコーンガンダム", "MG", "機動戦士ガンダムUC", "UNICORN", "T1_pose"),

    # --- Cluster 4: Nu / Hi-Nu / Sazabi Family (6 kits) ---
    ("K017", "HG", "h86", "HGUC RX-93 νガンダム", "HG", "逆襲のシャア", "NU-SAZABI", "T2_closeup"),
    ("K018", "RG", "rg32", "RG νガンダム", "RG", "逆襲のシャア", "NU-SAZABI", "T3_wild_bg"),
    ("K019", "MG", "m162", "MG νガンダム Ver.Ka", "MG", "逆襲のシャア", "NU-SAZABI", "T4_hard_deg"),
    ("K020", "RG", "rg36", "RG Hi-νガンダム", "RG", "逆襲のシャア", "NU-SAZABI", "T1_pose"),
    ("K021", "HG", "h88", "HGUC サザビー", "HG", "逆襲のシャア", "NU-SAZABI", "T3_wild_bg"),
    ("K022", "RG", "rg29", "RG サザビー", "RG", "逆襲のシャア", "NU-SAZABI", "T4_hard_deg"),

    # --- Cluster 5: SEED Strike / Freedom Family (8 kits) ---
    ("K023", "HG", "h171", "HGCE エールストライクガンダム", "HG", "ガンダムSEED", "SEED-MAIN", "T1_pose"),
    ("K024", "RG", "rg03", "RG エールストライクガンダム", "RG", "ガンダムSEED", "SEED-MAIN", "T2_closeup"),
    ("K025", "HG", "h192", "HGCE フリーダムガンダム", "HG", "ガンダムSEED", "SEED-MAIN", "T3_wild_bg"),
    ("K026", "MG", "m192", "MG フリーダムガンダム Ver.2.0", "MG", "ガンダムSEED", "SEED-MAIN", "T4_hard_deg"),
    ("K027", "HG", "h201", "HGCE ストライクフリーダムガンダム", "HG", "ガンダムSEED DESTINY", "SEED-MAIN", "T1_pose"),
    ("K028", "RG", "rg14", "RG ストライクフリーダムガンダム", "RG", "ガンダムSEED DESTINY", "SEED-MAIN", "T2_closeup"),
    ("K029", "HG", "h243", "HG ライジングフリーダムガンダム", "HG", "SEED FREEDOM", "SEED-MAIN", "T3_wild_bg"),
    ("K030", "HG", "h250", "HG マイティーストライクフリーダム", "HG", "SEED FREEDOM", "SEED-MAIN", "T4_hard_deg"),

    # --- Cluster 6: Witch from Mercury Gundams (5 kits) ---
    ("K031", "HG", "wmh01", "HG ガンダムルブリス", "HG", "水星の魔女", "WFM-GUNDAM", "T1_pose"),
    ("K032", "HG", "wmh03", "HG ガンダムエアリアル", "HG", "水星の魔女", "WFM-GUNDAM", "T2_closeup"),
    ("K033", "HG", "wmh19", "HG ガンダムエアリアル(改修型)", "HG", "水星の魔女", "WFM-GUNDAM", "T3_wild_bg"),
    ("K034", "HG", "wmh25", "HG ガンダムシュバルゼッテ", "HG", "水星の魔女", "WFM-GUNDAM", "T4_hard_deg"),
    ("K035", "HG", "wmh26", "HG ガンダムキャリバーン", "HG", "水星の魔女", "WFM-GUNDAM", "T1_pose"),

    # --- Cluster 7: Pure Color Variant Pairs (Mk-II, Z'Gok) (4 kits) ---
    ("K036", "HG", "h193", "HGUC ガンダムMk-II (エゥーゴ仕様)", "HG", "機動戦士Zガンダム", "COLOR-VAR", "T2_closeup"),
    ("K037", "HG", "h194", "HGUC ガンダムMk-II (ティターンズ仕様)", "HG", "機動戦士Zガンダム", "COLOR-VAR", "T3_wild_bg"),
    ("K038", "HG", "h06", "HGUC MSM-07 ズゴック (量産型)", "HG", "機動戦士ガンダム", "COLOR-VAR", "T4_hard_deg"),
    ("K039", "HG", "h19", "HGUC MSM-07S シャア専用ズゴック", "HG", "機動戦士ガンダム", "COLOR-VAR", "T1_pose"),

    # --- Cluster 8: Zeta / Wing / Exia / Destiny / Impulse / Zeong / Sinanju / Hyaku-Shiki Cross-Grade Pairs ---
    ("K040", "HG", "h203", "HGUC ゼータガンダム (REVIVE)", "HG", "機動戦士Zガンダム", "ZETA", "T2_closeup"),
    ("K041", "RG", "rg10", "RG Zガンダム", "RG", "機動戦士Zガンダム", "ZETA", "T3_wild_bg"),
    ("K042", "MG", "m221", "MG ゼータガンダム Ver.Ka", "MG", "機動戦士Zガンダム", "ZETA", "T4_hard_deg"),
    ("K043", "HG", "h224", "HGCE デスティニーガンダム", "HG", "ガンダムSEED DESTINY", "DESTINY", "T1_pose"),
    ("K044", "RG", "rg11", "RG デスティニーガンダム", "RG", "ガンダムSEED DESTINY", "DESTINY", "T2_closeup"),
    ("K045", "HG", "h198", "HGCE フォースインパルスガンダム", "HG", "ガンダムSEED DESTINY", "IMPULSE", "T3_wild_bg"),
    ("K046", "RG", "rg33", "RG フォースインパルスガンダム", "RG", "ガンダムSEED DESTINY", "IMPULSE", "T4_hard_deg"),
    ("K047", "HG", "h174", "HGAC ウイングガンダムゼロ", "HG", "新機動戦記ガンダムW", "WING", "T1_pose"),
    ("K048", "RG", "rg17", "RG ウイングガンダムゼロ EW", "RG", "新機動戦記ガンダムW", "WING", "T2_closeup"),
    ("K049", "MG", "m215", "MG ウイングガンダムゼロ EW Ver.Ka", "MG", "新機動戦記ガンダムW", "WING", "T3_wild_bg"),
    ("K050", "RG", "rg15", "RG ガンダムエクシア", "RG", "機動戦士ガンダム00", "EXIA", "T4_hard_deg"),
    ("K051", "MG", "m122", "MG ガンダムエクシア", "MG", "機動戦士ガンダム00", "EXIA", "T1_pose"),
    ("K052", "HG", "h116", "HGUC シナンジュ", "HG", "機動戦士ガンダムUC", "SINANJU", "T2_closeup"),
    ("K053", "RG", "rg22", "RG シナンジュ", "RG", "機動戦士ガンダムUC", "SINANJU", "T3_wild_bg"),
    ("K054", "HG", "h200", "HGUC 百式 (REVIVE)", "HG", "機動戦士Zガンダム", "HYAKUSHIKI", "T4_hard_deg"),
    ("K055", "MG", "m187", "MG 百式 Ver.2.0", "MG", "機動戦士Zガンダム", "HYAKUSHIKI", "T1_pose"),
    ("K056", "HG", "h22", "HGUC ジオング", "HG", "機動戦士ガンダム", "ZEONG", "T2_closeup"),
    ("K057", "RG", "rg34", "RG ジオング", "RG", "機動戦士ガンダム", "ZEONG", "T3_wild_bg"),

    # --- Diverse Iconic Mobile Suits (43 kits) ---
    ("K058", "HG", "h190", "HGUC ガンキャノン (REVIVE)", "HG", "機動戦士ガンダム", "UNIQUE", "T4_hard_deg"),
    ("K059", "HG", "h07", "HGUC ガンタンク", "HG", "機動戦士ガンダム", "UNIQUE", "T1_pose"),
    ("K060", "HG", "h196", "HGUC グフ (REVIVE)", "HG", "機動戦士ガンダム", "UNIQUE", "T2_closeup"),
    ("K061", "HG", "h197", "HGUC ギャン (REVIVE)", "HG", "機動戦士ガンダム", "UNIQUE", "T3_wild_bg"),
    ("K062", "HG", "h59", "HGUC ドム/リック・ドム", "HG", "機動戦士ガンダム", "UNIQUE", "T4_hard_deg"),
    ("K063", "HG", "h20", "HGUC RGM-79 ジム", "HG", "機動戦士ガンダム", "UNIQUE", "T1_pose"),
    ("K064", "HG", "h195", "HGUC キュベレイ (REVIVE)", "HG", "機動戦士Zガンダム", "UNIQUE", "T2_closeup"),
    ("K065", "HG", "h204", "HGUC バーザム", "HG", "機動戦士Zガンダム", "UNIQUE", "T3_wild_bg"),
    ("K066", "MG", "m198", "MG ダブルゼータガンダム Ver.Ka", "MG", "機動戦士ガンダムZZ", "UNIQUE", "T4_hard_deg"),
    ("K067", "HG", "h99", "HGUC クシャトリヤ", "HG", "機動戦士ガンダムUC", "UNIQUE", "T1_pose"),
    ("K068", "HG", "h215", "HGUC ムーンガンダム", "HG", "ムーンガンダム", "UNIQUE", "T2_closeup"),
    ("K069", "HG", "h240", "HGUC ナイチンゲール", "HG", "逆襲のシャア", "UNIQUE", "T3_wild_bg"),
    ("K070", "HG", "h229", "HGUC ペーネロペー", "HG", "閃光のハサウェイ", "UNIQUE", "T4_hard_deg"),
    ("K071", "HG", "h238", "HGUC Ξガンダム", "HG", "閃光のハサウェイ", "UNIQUE", "T1_pose"),
    ("K072", "HG", "h233", "HGUC メッサーF01型", "HG", "閃光のハサウェイ", "UNIQUE", "T2_closeup"),
    ("K073", "HG", "h210", "HGUC 陸戦型ガンダム", "HG", "第08MS小隊", "UNIQUE", "T3_wild_bg"),
    ("K074", "HG", "h202", "HGUC 陸戦型ジム", "HG", "第08MS小隊", "UNIQUE", "T4_hard_deg"),
    ("K075", "HG", "h167", "HGUC ガンダムF91", "HG", "ガンダムF91", "UNIQUE", "T1_pose"),
    ("K076", "HG", "h189", "HGUC V2アサルトバスターガンダム", "HG", "機動戦士Vガンダム", "UNIQUE", "T2_closeup"),
    ("K077", "RG", "rg31", "RG クロスボーン・ガンダムX1", "RG", "クロスボーン・ガンダム", "UNIQUE", "T3_wild_bg"),
    ("K078", "MG", "m195", "MG ジム・スナイパーII", "MG", "ポケットの中の戦争", "UNIQUE", "T4_hard_deg"),
    ("K079", "MG", "m193", "MG フルアーマー・ガンダム Ver.Ka (TB版)", "MG", "サンダーボルト", "UNIQUE", "T1_pose"),
    ("K080", "HG", "h222", "HGUC ナラティブガンダム C装備", "HG", "機動戦士ガンダムNT", "UNIQUE", "T2_closeup"),
    ("K081", "HG", "h231", "HGCE インフィニットジャスティス", "HG", "ガンダムSEED DESTINY", "UNIQUE", "T3_wild_bg"),
    ("K082", "HG", "h244", "HG イモータルジャスティスガンダム", "HG", "SEED FREEDOM", "UNIQUE", "T4_hard_deg"),
    ("K083", "HG", "h251", "HG インフィニットジャスティス弐式", "HG", "SEED FREEDOM", "UNIQUE", "T1_pose"),
    ("K084", "RG", "rg19", "RG ガンダムアストレイ レッドフレーム", "RG", "SEED ASTRAY", "UNIQUE", "T2_closeup"),
    ("K085", "RG", "rg41", "RG アカツキガンダム (オオワシ装備)", "RG", "ガンダムSEED DESTINY", "UNIQUE", "T3_wild_bg"),
    ("K086", "MG", "m196", "MG プロヴィデンスガンダム", "MG", "ガンダムSEED", "UNIQUE", "T4_hard_deg"),
    ("K087", "HG", "h162", "HGAC ウイングガンダム", "HG", "新機動戦記ガンダムW", "UNIQUE", "T1_pose"),
    ("K088", "HG", "h239", "HGAC ガンダムデスサイズ", "HG", "新機動戦記ガンダムW", "UNIQUE", "T2_closeup"),
    ("K089", "HG", "h236", "HGAC ガンダムヘビーアームズ", "HG", "新機動戦記ガンダムW", "UNIQUE", "T3_wild_bg"),
    ("K090", "RG", "rg28", "RG トールギス EW", "RG", "新機動戦記ガンダムW", "UNIQUE", "T4_hard_deg"),
    ("K091", "RG", "rg38", "RG ガンダムエピオン", "RG", "新機動戦記ガンダムW", "UNIQUE", "T1_pose"),
    ("K092", "RG", "rg37", "RG ゴッドガンダム", "RG", "機動武闘伝Gガンダム", "UNIQUE", "T2_closeup"),
    ("K093", "RG", "rg42", "RG シャイニングガンダム", "RG", "機動武闘伝Gガンダム", "UNIQUE", "T3_wild_bg"),
    ("K094", "RG", "rg18", "RG ダブルオーライザー", "RG", "機動戦士ガンダム00", "UNIQUE", "T4_hard_deg"),
    ("K095", "RG", "rg21", "RG ダブルオークアンタ", "RG", "機動戦士ガンダム00", "UNIQUE", "T1_pose"),
    ("K096", "MG", "m212", "MG ガンダムバルバトス", "MG", "鉄血のオルフェンズ", "UNIQUE", "T2_closeup"),
    ("K097", "MG", "m224", "MG ガンダムヴィダール", "MG", "鉄血のオルフェンズ", "UNIQUE", "T3_wild_bg"),
    ("K098", "HG", "wmh07", "HG ガンダムファラクト", "HG", "水星の魔女", "UNIQUE", "T4_hard_deg"),
    ("K099", "HG", "wmh08", "HG ダリルバルデ", "HG", "水星の魔女", "UNIQUE", "T2_closeup"),
    ("K100", "HG", "wmh04", "HG ディランザ (グエル専用機)", "HG", "水星の魔女", "UNIQUE", "T4_hard_deg"),
]

# Verify tier balance: 25 each!
# Let's check counts in script below and also define 20 Out-of-Catalog Unknowns!
UNKNOWN_KITS = [
    ("U001", "HG", "h175", "HGUC バンシィ・ノルン (デストロイ)", "HG", "機動戦士ガンダムUC", "HARD_UNK"),
    ("U002", "HG", "h213", "HGUC フェネクス (ナラティブVer.)", "HG", "機動戦士ガンダムNT", "HARD_UNK"),
    ("U003", "MG", "m175", "MG MSN-04 サザビー Ver.Ka", "MG", "逆襲のシャア", "HARD_UNK"),
    ("U004", "RG", "rg39", "RG フォースインパルスガンダム SpecII", "RG", "SEED FREEDOM", "HARD_UNK"),
    ("U005", "HG", "wmh17", "HG ガンダムルブリスウル", "HG", "水星の魔女", "HARD_UNK"),
    ("U006", "HG", "h255", "HG ガンダムEX (復讐のレクイエム)", "HG", "復讐のレクイエム", "HARD_UNK"),
    ("U007", "HG", "h254", "HG ザクII F型 ソラリ機", "HG", "復讐のレクイエム", "HARD_UNK"),
    ("U008", "MG", "m183", "MG Hi-νガンダム Ver.Ka", "MG", "逆襲のシャア", "HARD_UNK"),
    ("U009", "RG", "rg24", "RG ガンダムアストレイ ゴールドフレーム天ミナ", "RG", "SEED ASTRAY", "HARD_UNK"),
    ("U010", "HG", "h226", "HGCE デスティニーガンダム (ハイネ専用機)", "HG", "ガンダムSEED DESTINY", "HARD_UNK"),
    ("U011", "HG", "h211", "HGAC リーオー", "HG", "新機動戦記ガンダムW", "EASY_UNK"),
    ("U012", "HG", "h235", "HGUC バウンド・ドック", "HG", "機動戦士Zガンダム", "EASY_UNK"),
    ("U013", "HG", "wmh06", "HG デミトレーナー (チュチュ専用機)", "HG", "水星の魔女", "EASY_UNK"),
    ("U014", "HG", "wmh11", "HG ミカエリス", "HG", "水星の魔女", "EASY_UNK"),
    ("U015", "HG", "h248", "HG ゲルググメナース (ルナマリア機)", "HG", "SEED FREEDOM", "EASY_UNK"),
    ("U016", "HG", "h228", "HGAC ガンダムサンドロック", "HG", "新機動戦記ガンダムW", "EASY_UNK"),
    ("U017", "HG", "h242", "HGAC シェンロンガンダム", "HG", "新機動戦記ガンダムW", "EASY_UNK"),
    ("U018", "MG", "m207", "MG ガンダムデュナメス", "MG", "機動戦士ガンダム00", "EASY_UNK"),
    ("U019", "MG", "m218", "MG ガンダムヴァーチェ", "MG", "機動戦士ガンダム00", "EASY_UNK"),
    ("U020", "HG", "h219", "HGUC ディジェ", "HG", "機動戦士Zガンダム", "EASY_UNK"),
]

BASE_MAP = {
    "HG": "https://www.dalong.net/reviews/hg/",
    "RG": "https://www.dalong.net/reviews/rg/",
    "MG": "https://www.dalong.net/reviews/mg/",
    "PG": "https://www.dalong.net/reviews/pg/",
}

def fetch_review_photos(cat, slug):
    url = f"{BASE_MAP[cat]}{slug}/{slug}_p_j.htm"
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; GunplaResearch/1.0)"})
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
            items = []
            seen = set()
            for m in re.finditer(r'href="(p/[^"]+\.(?:jpg|JPG|jpeg))"(?:[^>]*data-caption="([^"]*)")?', html):
                rel = m.group(1)
                cap = m.group(2) or ""
                if rel not in seen:
                    seen.add(rel)
                    items.append({"rel": rel, "url": f"{BASE_MAP[cat]}{slug}/{rel}", "caption": cap})
            if len(items) < 6:
                for m in re.finditer(r'src="(p/[^"]+\.(?:jpg|JPG|jpeg))"', html):
                    rel = m.group(1)
                    if rel not in seen:
                        seen.add(rel)
                        items.append({"rel": rel, "url": f"{BASE_MAP[cat]}{slug}/{rel}", "caption": ""})
            return url, items
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err

def main():
    from collections import Counter
    tiers = Counter(k[7] for k in CATALOG_KITS)
    grades = Counter(k[4] for k in CATALOG_KITS)
    print(f"Catalog total: {len(CATALOG_KITS)}, Tiers: {dict(tiers)}, Grades: {dict(grades)}")

    out_path = Path("/home/antigravity/gunpla-id-benchmark/scripts/dataset_manifest_raw.json")
    existing = {}
    if out_path.exists():
        old = json.loads(out_path.read_text())
        for e in old.get("catalog", []) + old.get("unknown", []):
            if e.get("num_photos", 0) >= 8:
                existing[e["id"]] = e

    results = {"catalog": [], "unknown": []}
    to_fetch = []
    for kind, rows in [("catalog", CATALOG_KITS), ("unknown", UNKNOWN_KITS)]:
        for row in rows:
            kit_id = row[0]
            if kit_id in existing:
                e = existing[kit_id]
                e["eval_tier"] = row[7] if kind == "catalog" else "UNKNOWN"
                results[kind].append(e)
            else:
                to_fetch.append((kind, row))

    print(f"Cached: {len(existing)}, Fetching remaining: {len(to_fetch)}")

    def worker(kind, row):
        kit_id, cat, slug = row[0], row[1], row[2]
        time.sleep(0.25)
        page_url, photos = fetch_review_photos(cat, slug)
        entry = {
            "id": kit_id,
            "dalong_cat": cat,
            "slug": slug,
            "name": row[3],
            "grade": row[4],
            "series": row[5],
            "group": row[6],
            "eval_tier": row[7] if kind == "catalog" else "UNKNOWN",
            "page_url": page_url,
            "num_photos": len(photos),
            "photos": photos,
        }
        return kind, entry

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(worker, k, r) for k, r in to_fetch]
        for fut in as_completed(futs):
            try:
                kind, entry = fut.result()
                results[kind].append(entry)
            except Exception as e:
                print("ERROR:", e)

    results["catalog"].sort(key=lambda x: x["id"])
    results["unknown"].sort(key=lambda x: x["id"])

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    low = [e["id"] + ":" + e["slug"] + f"({e['num_photos']})" for e in results["catalog"] + results["unknown"] if e["num_photos"] < 12]
    print(f"Fetched {len(results['catalog'])} catalog + {len(results['unknown'])} unknown pages.")
    print(f"Min photos: {min(e['num_photos'] for e in results['catalog'])}, Low(<12): {low}")

if __name__ == "__main__":
    main()
