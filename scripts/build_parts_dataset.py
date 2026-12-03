#!/usr/bin/env python3
"""
Build the 80-Catalog-Part (4 kits x 20 parts) + 20-Unknown-Part Fine-Grained Gunpla Parts Benchmark.

Zero-Leakage 3-Source Ground Truth for every catalog part:
  1) Catalog A (Real Runner Parts Sheet): cropped from flat-lay on-sprue runner photos (_r01..r0N)
  2) Catalog B (Manual Line-Art Parts List): affine-projected & verified from Bandai official manual
     "パーツリスト (Parts list)" scans (_m000X)
  3) Evaluation Query (Disassembled Loose Part): cropped from completely separate post-cutout
     flat-lay photographs (_j_head, _j_body, _j_arm, _j_leg, _j_gun, _j_back)

Generates 3 Evaluation Difficulty Tiers for ALL 80 catalog parts (plus primary balanced split):
  - P-T1: Studio Loose Part (natural orientation/lighting shift vs on-sprue runner / manual line-art)
  - P-T2: Arbitrary Rotation (+-25..165 deg) + Scale/Color-Temp/Lighting Shift (workbench flat-lay)
  - P-T3: In-the-Wild Cutting Mat / Workbench Cluttered Background + Rotation + Shadow + Compression
"""
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

REPO_ROOT = Path("/home/antigravity/PG-Darksan/gunpla-recognition-benchmark")
RAW_DIR = REPO_ROOT / "data" / "parts_raw"
OUT_DIR = REPO_ROOT / "data" / "parts_bench"
DOCS_ASSETS = REPO_ROOT / "docs" / "assets" / "parts"
GRID_BOXES_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/141c4b8a-5621-43a0-af2c-d4d97439cb95/scratch/parts_grids")
QA_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/141c4b8a-5621-43a0-af2c-d4d97439cb95/scratch/parts_qa")

for d in [
    OUT_DIR / "cat_runner",
    OUT_DIR / "cat_manual",
    OUT_DIR / "query_t1",
    OUT_DIR / "query_t2",
    OUT_DIR / "query_t3",
    OUT_DIR / "query_primary",
    OUT_DIR / "query_masks_t1",
    OUT_DIR / "query_masks_t2",
    OUT_DIR / "query_masks_t3",
    OUT_DIR / "unk_t1",
    OUT_DIR / "unk_t3",
    OUT_DIR / "unk_primary",
    OUT_DIR / "unk_masks",
    DOCS_ASSETS / "runner",
    DOCS_ASSETS / "manual",
    DOCS_ASSETS / "query",
    DOCS_ASSETS / "unknown",
    DOCS_ASSETS / "demo",
    QA_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)


KITS_INFO = {
    "h191": {"kit_code": "K001", "name": "HGUC RX-78-2 ガンダム (REVIVE)", "grade": "HG", "series": "機動戦士ガンダム",
             "manual_file": "h191_m0005.JPG", "manual_pl_crop": (0.01, 0.34, 0.98, 0.70)},
    "h234": {"kit_code": "K007", "name": "HGUC シャア専用ザクII (REVIVE)", "grade": "HG", "series": "機動戦士ガンダム",
             "manual_file": "h234m_0003.jpg", "manual_pl_crop": (0.01, 0.38, 0.98, 0.73)},
    "wmh03": {"kit_code": "K032", "name": "HG ガンダムエアリアル", "grade": "HG", "series": "水星の魔女",
              "manual_file": "wmh03m_0003.jpg", "manual_pl_crop": (0.08, 0.44, 0.99, 0.74)},
    "h171": {"kit_code": "K023", "name": "HGCE エールストライクガンダム", "grade": "HG", "series": "ガンダムSEED",
             "manual_file": "h171_m0005.JPG", "manual_pl_crop": (0.01, 0.31, 0.98, 0.66)},
}

# Exact affine rectangle mappings between each real runner photo (pct 0..100) and the cropped Manual Parts List (pct 0..100)
# rot_cw: clockwise rotation (0, 90, 180, 270) applied to runner image to match manual orientation
RUNNER_TO_MANUAL = {
    # h191
    ("h191", "h191_r01.jpg", "A"):   {"r_box": (4.0, 11.4, 69.8, 95.6), "m_box": (1.0, 15.9, 22.4, 55.8), "rot_cw": 0},
    ("h191", "h191_r02.jpg", "B"):   {"r_box": (3.0, 3.0, 95.0, 97.0),  "m_box": (28.1, 16.0, 59.0, 55.8), "rot_cw": 0},
    ("h191", "h191_r03.jpg", "C"):   {"r_box": (2.4, 4.0, 96.2, 96.0),  "m_box": (64.5, 16.0, 97.2, 55.8), "rot_cw": 0},
    # h234
    ("h234", "h234_r01.jpg", "A"):   {"r_box": (1.6, 3.8, 98.2, 96.5),  "m_box": (2.6, 14.4, 33.0, 52.8), "rot_cw": 180},
    ("h234", "h234_r02.jpg", "B1"):  {"r_box": (2.5, 4.0, 97.5, 95.5),  "m_box": (39.6, 14.4, 68.7, 52.5), "rot_cw": 0},
    ("h234", "h234_r03.jpg", "C1"):  {"r_box": (2.5, 3.0, 97.0, 96.5),  "m_box": (2.8, 61.5, 30.8, 97.2), "rot_cw": 0},
    ("h234", "h234_r04.jpg", "E"):   {"r_box": (48.5, 4.5, 97.5, 93.5), "m_box": (71.5, 61.5, 87.8, 91.5), "rot_cw": 270},
    # wmh03
    ("wmh03", "wmh03_r01.jpg", "A"):  {"r_box": (3.2, 2.5, 97.5, 96.0),  "m_box": (1.8, 12.4, 22.8, 78.5), "rot_cw": 90},
    ("wmh03", "wmh03_r02.jpg", "B1"): {"r_box": (3.6, 3.5, 46.0, 96.5),  "m_box": (25.0, 14.4, 50.2, 48.8), "rot_cw": 90},
    ("wmh03", "wmh03_r02.jpg", "B2"): {"r_box": (48.0, 3.5, 95.8, 90.0), "m_box": (52.3, 12.5, 75.5, 51.0), "rot_cw": 90},
    ("wmh03", "wmh03_r03.jpg", "C"):  {"r_box": (1.0, 2.5, 98.5, 97.5),  "m_box": (77.1, 12.5, 98.2, 76.2), "rot_cw": 90},
    ("wmh03", "wmh03_r04.jpg", "E"):  {"r_box": (5.2, 6.8, 60.2, 61.8),  "m_box": (40.5, 66.2, 61.0, 91.5), "rot_cw": 0},
    # h171
    ("h171", "h171_r01.jpg", "A"):   {"r_box": (4.0, 3.0, 97.5, 96.8),  "m_box": (2.4, 14.0, 23.8, 76.0), "rot_cw": 270},
    ("h171", "h171_r02.jpg", "B1"):  {"r_box": (7.2, 3.0, 94.8, 95.8),  "m_box": (30.5, 12.6, 47.4, 47.5), "rot_cw": 270},
    ("h171", "h171_r03.jpg", "M1"):  {"r_box": (3.0, 5.0, 50.0, 91.0),  "m_box": (25.9, 63.2, 37.8, 82.5), "rot_cw": 90},
    ("h171", "h171_r03.jpg", "G"):   {"r_box": (50.0, 7.0, 95.5, 95.0), "m_box": (82.5, 10.5, 95.0, 28.5), "rot_cw": 270},
    ("h171", "h171_r04.jpg", "O"):   {"r_box": (5.0, 2.5, 96.2, 95.2),  "m_box": (59.8, 60.0, 80.8, 89.5), "rot_cw": 0},
    ("h171", "h171_r05.jpg", "N"):   {"r_box": (3.2, 10.5, 94.5, 97.2), "m_box": (41.2, 63.0, 57.5, 89.5), "rot_cw": 180},
    ("h171", "h171_r06.jpg", "C"):   {"r_box": (4.0, 8.8, 96.8, 94.5),  "m_box": (56.5, 4.0, 77.6, 43.0),  "rot_cw": 0},
}

# 80 Curated Catalog Parts (20 per kit x 4 kits)
# Tuple: (part_id, slug, part_code, name_jp, category, color_group,
#         runner_file, runner_key, runner_box_pct, loose_spec)
# loose_spec: either ("tag", "G6") from segmented _j_boxes.json OR ("pct", "h191_j_body.jpg", (x0,y0,x1,y1))
# category: "armor_white", "frame_gray", "armor_color", "weapon_equip"
CATALOG_PARTS = [
    # ==================== KIT 1: h191 HGUC RX-78-2 REVIVE (20 parts) ====================
    # Colored Armor (5)
    ("P01", "h191", "A4",  "足裏ソール装甲（赤）",         "armor_color",  "red",    "h191_r01.jpg", "A", (7.0, 36.0, 19.5, 46.5), ("tag", "L17")),
    ("P02", "h191", "A6",  "胸部外装フロント（青）",       "armor_color",  "blue",   "h191_r01.jpg", "A", (55.5, 29.0, 66.5, 44.5), ("pct", "h191_j_body.jpg", (27.5, 3.5, 46.0, 30.5))),
    ("P03", "h191", "A5",  "胸部外装バック（青）",         "armor_color",  "blue",   "h191_r01.jpg", "A", (45.5, 29.5, 52.8, 44.5), ("pct", "h191_j_body.jpg", (48.0, 8.5, 67.0, 24.5))),
    ("P04", "h191", "A12", "胸部襟パーツ（黄）",           "armor_color",  "yellow", "h191_r01.jpg", "A", (26.2, 82.8, 34.8, 92.2), ("tag", "B1")),
    ("P05", "h191", "A13", "胸部ダクト・腰中央（黄）",     "armor_color",  "yellow", "h191_r01.jpg", "A", (8.0, 82.0, 18.2, 91.5),  ("tag", "B17")),
    # White Armor (5)
    ("P06", "h191", "B2",  "フロントスカート装甲（白）",   "armor_white",  "white",  "h191_r02.jpg", "B", (21.5, 81.0, 32.5, 91.5), ("tag", "B6")),
    ("P07", "h191", "B6",  "リアスカート装甲（白）",       "armor_white",  "white",  "h191_r02.jpg", "B", (37.2, 81.5, 48.5, 92.5), ("tag", "B8")),
    ("P08", "h191", "B21", "頭部V字アンテナ（白）",        "armor_white",  "white",  "h191_r02.jpg", "B", (76.0, 82.5, 83.5, 92.5), ("tag", "H1")),
    ("P09", "h191", "B24", "脛前面外装アーマー（白）",     "armor_white",  "white",  "h191_r02.jpg", "B", (70.5, 54.0, 76.5, 78.5), ("tag", "L12")),
    ("P10", "h191", "B28", "ふくらはぎ外側装甲（白）",     "armor_white",  "white",  "h191_r02.jpg", "B", (54.0, 26.0, 61.5, 47.0), ("tag", "L7")),
    # Dark Gray Frame / Joints (5)
    ("P11", "h191", "C3",  "肘関節ジョイントフレーム",     "frame_gray",   "gray",   "h191_r03.jpg", "C", (20.5, 9.5, 25.5, 21.5),  ("pct", "h191_j_arm.jpg",  (56.0, 35.0, 65.5, 53.5))),
    ("P12", "h191", "C14", "足首可動フレーム",             "frame_gray",   "gray",   "h191_r03.jpg", "C", (4.5, 53.5, 10.5, 65.5),  ("tag", "L13")),
    ("P13", "h191", "C16", "膝関節サイドディスク",         "frame_gray",   "gray",   "h191_r03.jpg", "C", (15.0, 54.0, 21.2, 62.0), ("tag", "L4")),
    ("P14", "h191", "C24", "バックパック本体フレーム",     "frame_gray",   "gray",   "h191_r03.jpg", "C", (43.0, 80.0, 53.5, 91.5), ("pct", "h191_j_body.jpg", (72.5, 29.0, 92.0, 47.5))),
    ("P15", "h191", "C31", "股関節・腰部センターブロック", "frame_gray",   "gray",   "h191_r03.jpg", "C", (58.5, 54.0, 66.5, 67.0), ("pct", "h191_j_body.jpg", (39.5, 55.5, 53.8, 76.0))),
    # Weapons / Shield / Hands (5)
    ("P16", "h191", "A15", "シールド前面装甲（赤）",       "weapon_equip", "red",    "h191_r01.jpg", "A", (39.5, 53.0, 66.8, 69.0), ("pct", "h191_j_gun.jpg",  (21.2, 14.5, 35.0, 74.0))),
    ("P17", "h191", "A16", "シールド中央十字パーツ（黄）", "weapon_equip", "yellow", "h191_r01.jpg", "A", (40.5, 81.5, 56.5, 92.5), ("pct", "h191_j_gun.jpg",  (34.8, 39.5, 43.2, 71.0))),
    ("P18", "h191", "B7",  "シールドベース本体（白）",     "weapon_equip", "white",  "h191_r02.jpg", "B", (20.5, 54.5, 49.5, 74.5), ("tag", "G5")),
    ("P19", "h191", "C26", "ハイパー・バズーカ砲身（右）", "weapon_equip", "gray",   "h191_r03.jpg", "C", (51.5, 16.5, 84.0, 30.5), ("pct", "h191_j_gun.jpg",  (43.5, 3.5, 55.2, 92.5))),
    ("P20", "h191", "C33", "ビーム・ライフル本体（左）",   "weapon_equip", "gray",   "h191_r03.jpg", "C", (71.0, 54.0, 94.0, 67.5), ("pct", "h191_j_gun.jpg",  (71.2, 6.0, 82.2, 54.5))),

    # ==================== KIT 2: h234 HGUC シャア専用ザクII REVIVE (20 parts) ====================
    # Colored Armor - Crimson / Dark Red / Orange Pipes (5)
    ("P21", "h234", "A8",  "フロント腰部スカート（暗赤）", "armor_color",  "red",    "h234_r01.jpg", "A", (21.5, 8.0, 34.5, 22.0),  ("tag", "B22")),
    ("P22", "h234", "A6",  "胸部側面ブロック（暗赤）",     "armor_color",  "red",    "h234_r01.jpg", "A", (39.5, 9.0, 47.0, 22.5),  ("tag", "B8")),
    ("P23", "h234", "A14", "頭部動力パイプ（朱赤）",       "armor_color",  "orange", "h234_r01.jpg", "A", (69.0, 49.5, 77.5, 62.5), ("tag", "H3")),
    ("P24", "h234", "A15", "胸部背面カバー（暗赤）",       "armor_color",  "red",    "h234_r01.jpg", "A", (66.5, 78.5, 75.5, 91.5), ("tag", "B1")),
    ("P25", "h234", "A18", "腰部動力パイプ（朱赤）",       "armor_color",  "orange", "h234_r01.jpg", "A", (83.0, 44.5, 94.5, 64.5), ("tag", "B15")),
    # Light-Salmon Main Armor (comparable role to outer armor) (5)
    ("P26", "h234", "B1-19","頭部ヘルメット上部（桃赤）",  "armor_white",  "pink",   "h234_r02.jpg", "B1",(74.5, 78.0, 80.5, 90.0), ("tag", "H4")),
    ("P27", "h234", "B1-15","左肩スパイクアーマー本体",    "armor_white",  "pink",   "h234_r02.jpg", "B1",(51.0, 77.5, 59.5, 91.0), ("tag", "A0")),
    ("P28", "h234", "B1-12","脛前面外装カバー（桃赤）",    "armor_white",  "pink",   "h234_r02.jpg", "B1",(15.5, 9.5, 29.0, 23.0),  ("tag", "L13")),
    ("P29", "h234", "B1-17","ふくらはぎ外側装甲（桃赤）",  "armor_white",  "pink",   "h234_r02.jpg", "B1",(51.0, 54.0, 59.5, 71.0), ("tag", "L14")),
    ("P30", "h234", "B1-26","太もも装甲パーツ（桃赤）",    "armor_white",  "pink",   "h234_r02.jpg", "B1",(51.5, 9.0, 58.0, 20.5),  ("tag", "L3")),
    # Dark Gray Frame / Joints (5)
    ("P31", "h234", "A19", "足裏ソールパーツ（濃灰）",     "frame_gray",   "gray",   "h234_r01.jpg", "A", (22.5, 32.5, 34.5, 45.0), ("pct", "h234_j_leg.jpg",  (33.5, 77.0, 44.5, 97.5))),
    ("P32", "h234", "C1-18","膝関節内部フレーム",          "frame_gray",   "gray",   "h234_r03.jpg", "C1",(37.5, 27.5, 43.0, 44.5), ("tag", "L4")),
    ("P33", "h234", "C1-8", "脛内部フレームプレート",      "frame_gray",   "gray",   "h234_r03.jpg", "C1",(34.5, 52.0, 43.0, 63.0), ("tag", "L8")),
    ("P34", "h234", "C1-25","腹部・腰部センターフレーム",  "frame_gray",   "gray",   "h234_r03.jpg", "C1",(49.5, 54.0, 58.5, 72.0), ("tag", "B20")),
    ("P35", "h234", "C1-37","バックパックランドセル本体",  "frame_gray",   "gray",   "h234_r03.jpg", "C1",(85.0, 32.0, 93.0, 44.5), ("tag", "B0")),
    # Weapons / Shield / Hands (5)
    ("P36", "h234", "E17", "マシンガン・ドラムマガジン",   "weapon_equip", "gray",   "h234_r04.jpg", "E", (89.5, 59.5, 95.5, 69.5), ("tag", "G2")),
    ("P37", "h234", "C1-30","左平手ハンドパーツ",          "weapon_equip", "gray",   "h234_r03.jpg", "C1",(52.5, 29.0, 59.0, 42.0), ("tag", "G21")),
    ("P38", "h234", "E1",  "ザク・バズーカ砲身（上）",     "weapon_equip", "gray",   "h234_r04.jpg", "E", (64.0, 9.0, 92.5, 16.5),  ("tag", "G3")),
    ("P39", "h234", "E13", "ザク・マシンガン本体",         "weapon_equip", "gray",   "h234_r04.jpg", "E", (62.0, 62.5, 85.0, 77.5), ("tag", "G1")),
    ("P40", "h234", "E19", "ヒート・ホーク本体",           "weapon_equip", "gray",   "h234_r04.jpg", "E", (51.0, 56.5, 57.5, 89.0), ("tag", "G6")),

    # ==================== KIT 3: wmh03 HG ガンダムエアリアル (20 parts) ====================
    # Colored Armor (5)
    ("P41", "wmh03", "A4",  "胸部インテーク襟（黄）",       "armor_color",  "yellow", "wmh03_r01.jpg", "A",  (6.0, 23.0, 15.0, 33.5),  ("tag", "B14")),
    ("P42", "wmh03", "A21", "胸部サイドアーマー（青）",     "armor_color",  "blue",   "wmh03_r01.jpg", "A",  (36.8, 30.5, 47.0, 42.5), ("tag", "B17")),
    ("P43", "wmh03", "A24", "胸部中央アーマー（青）",       "armor_color",  "blue",   "wmh03_r01.jpg", "A",  (70.5, 29.5, 78.0, 44.5), ("tag", "B6")),
    ("P44", "wmh03", "A25", "足裏つま先ソール（赤）",       "armor_color",  "red",    "wmh03_r01.jpg", "A",  (48.0, 7.5, 54.5, 20.5),  ("tag", "L18")),
    ("P45", "wmh03", "A26", "腰部リングフレーム（赤）",     "armor_color",  "red",    "wmh03_r01.jpg", "A",  (69.5, 7.5, 77.0, 19.0),  ("pct", "wmh03_j_body.jpg", (38.5, 62.5, 52.0, 76.0))),
    # White Armor (5)
    ("P46", "wmh03", "B1-10","大腿部フロント装甲（白）",    "armor_white",  "white",  "wmh03_r02.jpg", "B1", (26.5, 54.0, 34.0, 70.0), ("tag", "L2")),
    ("P47", "wmh03", "B1-12","大腿部リア装甲（白）",        "armor_white",  "white",  "wmh03_r02.jpg", "B1", (26.5, 77.5, 34.0, 93.5), ("tag", "L7")),
    ("P48", "wmh03", "B2-23","シールドビット翼パネル（白）","armor_white",  "white",  "wmh03_r02.jpg", "B2", (51.0, 54.5, 62.5, 61.5), ("tag", "G1")),
    ("P49", "wmh03", "B2-30","ふくらはぎ外装（白）",        "armor_white",  "white",  "wmh03_r02.jpg", "B2", (51.0, 14.5, 57.0, 28.5), ("tag", "L14")),
    ("P50", "wmh03", "B2-36","頭部V字アンテナ（白）",       "armor_white",  "white",  "wmh03_r02.jpg", "B2", (77.5, 79.0, 86.5, 86.5), ("tag", "H2")),
    # Dark Gray Frame / Joints (5)
    ("P51", "wmh03", "C13", "腹部・腰部スイングフレーム",   "frame_gray",   "gray",   "wmh03_r03.jpg", "C",  (39.5, 56.0, 48.5, 70.0), ("tag", "B24")),
    ("P52", "wmh03", "C20", "膝関節メインフレーム",         "frame_gray",   "gray",   "wmh03_r03.jpg", "C",  (32.5, 27.0, 38.5, 47.0), ("tag", "L3")),
    ("P53", "wmh03", "C28", "胴体コアジョイントブロック",   "frame_gray",   "gray",   "wmh03_r03.jpg", "C",  (79.5, 53.0, 91.5, 66.5), ("pct", "wmh03_j_body.jpg", (51.5, 40.5, 70.0, 58.0))),
    ("P54", "wmh03", "C31", "バックパック内部ベース",       "frame_gray",   "gray",   "wmh03_r03.jpg", "C",  (84.5, 26.5, 95.0, 41.5), ("tag", "B0")),
    ("P55", "wmh03", "C9",  "肘関節ジョイントフレーム",     "frame_gray",   "gray",   "wmh03_r03.jpg", "C",  (23.5, 78.5, 29.0, 91.5), ("tag", "A8")),
    # Weapons / Shield / Equipment (5)
    ("P56", "wmh03", "A10", "バックパック外装（青）",       "weapon_equip", "blue",   "wmh03_r01.jpg", "A",  (36.0, 56.5, 46.5, 71.5), ("tag", "B1")),
    ("P57", "wmh03", "A12", "シールド中央ビット装甲（青）", "weapon_equip", "blue",   "wmh03_r01.jpg", "A",  (36.5, 79.5, 47.0, 91.0), ("tag", "G17")),
    ("P58", "wmh03", "C27", "エスカッシャン・シールド基部", "weapon_equip", "gray",   "wmh03_r03.jpg", "C",  (57.5, 53.5, 73.5, 67.5), ("tag", "G4")),
    ("P59", "wmh03", "C29", "ビーム・ライフル本体（左）",   "weapon_equip", "gray",   "wmh03_r03.jpg", "C",  (53.5, 26.5, 79.5, 43.0), ("tag", "G5")),
    ("P60", "wmh03", "E2",  "ビームエフェクトブレード（青）","weapon_equip","blue",   "wmh03_r04.jpg", "E",  (24.0, 41.5, 56.0, 55.5), ("tag", "G13")),

    # ==================== KIT 4: h171 HGCE エールストライクガンダム (20 parts) ====================
    # Colored Armor (5)
    ("P61", "h171", "B1-5", "腹部コアアーマー（赤）",       "armor_color",  "red",    "h171_r02.jpg", "B1", (70.0, 25.0, 81.0, 40.5), ("pct", "h171_j_body.jpg", (36.5, 36.0, 52.0, 52.5))),
    ("P62", "h171", "B1-6", "足裏ソール装甲（赤）",         "armor_color",  "red",    "h171_r02.jpg", "B1", (68.5, 65.5, 89.5, 76.5), ("pct", "h171_j_leg.jpg",  (44.5, 72.5, 55.5, 98.5))),
    ("P63", "h171", "G1",   "胸部上側装甲（青）",           "armor_color",  "blue",   "h171_r03.jpg", "G",  (64.0, 14.5, 79.0, 30.0), ("pct", "h171_j_body.jpg", (23.0, 11.5, 40.5, 25.5))),
    ("P64", "h171", "G2",   "胸部メイン装甲（青）",         "armor_color",  "blue",   "h171_r03.jpg", "G",  (64.0, 35.0, 80.5, 56.5), ("pct", "h171_j_body.jpg", (61.5, 10.0, 79.5, 30.5))),
    ("P65", "h171", "M1-1", "頭部サブアンテナ（黄）",       "armor_color",  "yellow", "h171_r03.jpg", "M1", (10.5, 69.0, 18.0, 81.5), ("pct", "h171_j_head.jpg", (12.0, 7.0, 27.5, 30.5))),
    # White Armor (5)
    ("P66", "h171", "A14",  "フロントスカート装甲（白）",   "armor_white",  "white",  "h171_r01.jpg", "A",  (77.0, 68.5, 86.0, 82.0), ("pct", "h171_j_body.jpg", (24.0, 68.5, 43.5, 88.5))),
    ("P67", "h171", "A18",  "リアスカート装甲（白）",       "armor_white",  "white",  "h171_r01.jpg", "A",  (77.0, 53.5, 86.5, 66.0), ("pct", "h171_j_body.jpg", (62.5, 67.5, 82.5, 86.5))),
    ("P68", "h171", "A29",  "頭部V字アンテナ（白）",        "armor_white",  "white",  "h171_r01.jpg", "A",  (9.5, 6.0, 15.5, 21.0),   ("pct", "h171_j_head.jpg", (38.0, 25.0, 74.0, 44.5))),
    ("P69", "h171", "A20",  "前腕部外装アーマー（白）",     "armor_white",  "white",  "h171_r01.jpg", "A",  (8.0, 53.0, 13.0, 68.5),  ("pct", "h171_j_arm.jpg",  (39.0, 54.0, 48.0, 76.5))),
    ("P70", "h171", "A16",  "ふくらはぎ外装アーマー（白）", "armor_white",  "white",  "h171_r01.jpg", "A",  (52.5, 68.5, 65.5, 78.5), ("pct", "h171_j_leg.jpg",  (31.5, 43.0, 44.0, 69.5))),
    # Dark Gray Frame / Joints (5)
    ("P71", "h171", "C5",   "脚部内部フレーム（大）",       "frame_gray",   "gray",   "h171_r06.jpg", "C",  (20.0, 12.5, 44.5, 26.0), ("pct", "h171_j_leg.jpg",  (44.5, 33.5, 59.0, 65.0))),
    ("P72", "h171", "C14",  "胴体コア内部フレーム",         "frame_gray",   "gray",   "h171_r06.jpg", "C",  (61.0, 29.5, 75.5, 42.5), ("pct", "h171_j_body.jpg", (44.0, 3.0, 59.5, 28.5))),
    ("P73", "h171", "C16",  "太もも内部関節プレート",       "frame_gray",   "gray",   "h171_r06.jpg", "C",  (53.5, 48.0, 61.5, 59.0), ("pct", "h171_j_leg.jpg",  (49.8, 15.5, 58.2, 30.8))),
    ("P74", "h171", "N10",  "肩アーマー内部ブロック",       "frame_gray",   "gray",   "h171_r05.jpg", "N",  (29.0, 33.5, 41.5, 46.5), ("pct", "h171_j_arm.jpg",  (41.5, 7.5, 57.5, 24.0))),
    ("P75", "h171", "O4",   "エールストライカー中央フレーム","frame_gray",  "gray",   "h171_r04.jpg", "O",  (15.0, 21.5, 35.5, 43.0), ("pct", "h171_j_back.jpg", (39.5, 18.0, 54.5, 44.0))),
    # Weapons / Shield / Wings (5)
    ("P76", "h171", "A32",  "シールド外装ベース（白）",     "weapon_equip", "white",  "h171_r01.jpg", "A",  (24.5, 52.0, 49.0, 69.5), ("pct", "h171_j_gun.jpg",  (5.5, 28.5, 21.5, 91.0))),
    ("P77", "h171", "B1-14","シールド前面装甲（赤）",       "weapon_equip", "red",    "h171_r02.jpg", "B1", (19.5, 71.5, 58.0, 91.0), ("pct", "h171_j_gun.jpg",  (24.5, 29.5, 39.2, 89.5))),
    ("P78", "h171", "M1-3", "シールド装飾フレーム（黄）",   "weapon_equip", "yellow", "h171_r03.jpg", "M1", (27.5, 26.5, 41.0, 79.5), ("pct", "h171_j_gun.jpg",  (42.5, 34.8, 55.2, 89.5))),
    ("P79", "h171", "N4",   "ビーム・ライフル本体（右）",   "weapon_equip", "gray",   "h171_r05.jpg", "N",  (53.0, 33.0, 67.5, 81.5), ("pct", "h171_j_gun.jpg",  (66.8, 33.0, 78.2, 87.5))),
    ("P80", "h171", "O1",   "エールストライカー主翼（黒）", "weapon_equip", "black",  "h171_r04.jpg", "O",  (8.0, 62.5, 49.0, 90.5),  ("pct", "h171_j_back.jpg", (4.5, 51.5, 38.0, 74.5))),
]

# 20 Out-of-Catalog Unknown Parts (10 Hard Unknowns: Color/Grade variants + 10 Independent Unknowns)
# Tuple: (unk_id, slug, kit_name, part_desc, difficulty, color_group, loose_spec)
UNKNOWN_PARTS = [
    # 5 Hard Unknowns: RG RX-78-2 Ver.2.0 (Same MS RX-78-2, different grade RG!)
    ("UP01", "rg40", "RG RX-78-2 ガンダム Ver.2.0", "RG シールド前面装甲（赤）",     "HARD_UNK", "red",    ("tag", "G6")),
    ("UP02", "rg40", "RG RX-78-2 ガンダム Ver.2.0", "RG シールドベース本体（白）",   "HARD_UNK", "white",  ("tag", "G5")),
    ("UP03", "rg40", "RG RX-78-2 ガンダム Ver.2.0", "RG 頭部V字アンテナ（白）",      "HARD_UNK", "white",  ("tag", "H3")),
    ("UP04", "rg40", "RG RX-78-2 ガンダム Ver.2.0", "RG 胸部襟パーツ（黄）",         "HARD_UNK", "yellow", ("tag", "B1")),
    ("UP05", "rg40", "RG RX-78-2 ガンダム Ver.2.0", "RG ビーム・ライフル本体（灰）", "HARD_UNK", "gray",   ("tag", "G8")),
    # 5 Hard Unknowns: HGUC Mass-Prod Zaku II (Same mold as Char Zaku II, GREEN color!)
    ("UP06", "h241", "HGUC 量産型ザクII (REVIVE)",  "量産型 頭部ヘルメット（緑）",   "HARD_UNK", "green",  ("tag", "H0")),
    ("UP07", "h241", "HGUC 量産型ザクII (REVIVE)",  "量産型 スパイク肩装甲（緑）",   "HARD_UNK", "green",  ("tag", "A1")),
    ("UP08", "h241", "HGUC 量産型ザクII (REVIVE)",  "量産型 腰部スカート（濃緑）",   "HARD_UNK", "green",  ("tag", "B23")),
    ("UP09", "h241", "HGUC 量産型ザクII (REVIVE)",  "量産型 ふくらはぎ装甲（緑）",   "HARD_UNK", "green",  ("tag", "L14")),
    ("UP10", "h241", "HGUC 量産型ザクII (REVIVE)",  "量産型 脛前面外装（緑）",       "HARD_UNK", "green",  ("tag", "L15")),
    # 5 Independent Unknowns: HGUC Gouf REVIVE
    ("UP11", "h196", "HGUC グフ (REVIVE)",          "グフ 専用シールド（青）",       "EASY_UNK", "blue",   ("tag", "G4")),
    ("UP12", "h196", "HGUC グフ (REVIVE)",          "グフ ヒート・サーベル刃（橙）", "EASY_UNK", "orange", ("tag", "G2")),
    ("UP13", "h196", "HGUC グフ (REVIVE)",          "グフ 曲面肩アーマー（青）",     "EASY_UNK", "blue",   ("tag", "A1")),
    ("UP14", "h196", "HGUC グフ (REVIVE)",          "グフ 頭部動力パイプ（青）",     "EASY_UNK", "blue",   ("tag", "H2")),
    ("UP15", "h196", "HGUC グフ (REVIVE)",          "グフ ふくらはぎ外装（青）",     "EASY_UNK", "blue",   ("tag", "L10")),
    # 5 Independent Unknowns: HG Gundam Calibarn
    ("UP16", "wmh26", "HG ガンダムキャリバーン",    "キャリバーン 虹色V字アンテナ",  "EASY_UNK", "white",  ("tag", "H4")),
    ("UP17", "wmh26", "HG ガンダムキャリバーン",    "バリアブルロッドライフル砲身",  "EASY_UNK", "white",  ("tag", "G0")),
    ("UP18", "wmh26", "HG ガンダムキャリバーン",    "キャリバーン 胸部シェルユニット","EASY_UNK","black", ("tag", "B0")),
    ("UP19", "wmh26", "HG ガンダムキャリバーン",    "キャリバーン 大腿部装甲（白）", "EASY_UNK", "white",  ("tag", "L6")),
    ("UP20", "wmh26", "HG ガンダムキャリバーン",    "キャリバーン 胴体フレーム（灰）","EASY_UNK","gray",  ("tag", "B6")),
]


def load_j_boxes(slug: str) -> dict:
    p = GRID_BOXES_DIR / f"{slug}_j_boxes.json"
    return json.loads(p.read_text()) if p.exists() else {}


def map_runner_box_to_manual(runner_box_pct, mapping):
    """Project a part box in runner photo % coords into the cropped Manual Parts List % coords."""
    rx0, ry0, rx1, ry1 = mapping["r_box"]
    mx0, my0, mx1, my1 = mapping["m_box"]
    px0, py0, px1, py1 = runner_box_pct

    # Normalize to [0, 1] inside runner frame
    u0 = np.clip((px0 - rx0) / (rx1 - rx0), 0.0, 1.0)
    v0 = np.clip((py0 - ry0) / (ry1 - ry0), 0.0, 1.0)
    u1 = np.clip((px1 - rx0) / (rx1 - rx0), 0.0, 1.0)
    v1 = np.clip((py1 - ry0) / (ry1 - ry0), 0.0, 1.0)

    rot = mapping["rot_cw"]
    # Rotate normalized (u, v) clockwise by rot degrees
    corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    rc = []
    for u, v in corners:
        if rot == 0:
            rc.append((u, v))
        elif rot == 90:
            rc.append((1.0 - v, u))
        elif rot == 180:
            rc.append((1.0 - u, 1.0 - v))
        elif rot == 270:
            rc.append((v, 1.0 - u))
    nu0, nv0 = min(c[0] for c in rc), min(c[1] for c in rc)
    nu1, nv1 = max(c[0] for c in rc), max(c[1] for c in rc)

    # Slight padding (6%) on manual diagram so part border & number aren't clipped
    pad_u = (nu1 - nu0) * 0.08 + 0.008
    pad_v = (nv1 - nv0) * 0.08 + 0.008
    nu0, nv0 = max(0.0, nu0 - pad_u), max(0.0, nv0 - pad_v)
    nu1, nv1 = min(1.0, nu1 + pad_u), min(1.0, nv1 + pad_v)

    return (
        mx0 + nu0 * (mx1 - mx0),
        my0 + nv0 * (my1 - my0),
        mx0 + nu1 * (mx1 - mx0),
        my0 + nv1 * (my1 - my0),
    )


def crop_pct(img: Image.Image, box_pct) -> Image.Image:
    w, h = img.size
    x0 = max(0, int(round(w * box_pct[0] / 100.0)))
    y0 = max(0, int(round(h * box_pct[1] / 100.0)))
    x1 = min(w, int(round(w * box_pct[2] / 100.0)))
    y1 = min(h, int(round(h * box_pct[3] / 100.0)))
    return img.crop((x0, y0, max(x0 + 8, x1), max(y0 + 8, y1)))


def extract_loose_part_and_mask(slug: str, loose_spec, j_boxes: dict, color_group: str = "") -> tuple[Image.Image, np.ndarray]:
    """Crop the loose physical part from _j_*.jpg and compute a zero-halo foreground alpha mask."""
    if loose_spec[0] == "tag":
        info = j_boxes[loose_spec[1]]
        im_full = Image.open(RAW_DIR / slug / info["file"]).convert("RGB")
        bx0, by0, bx1, by1 = info["box"]
    else:
        _, fname, pct = loose_spec
        im_full = Image.open(RAW_DIR / slug / fname).convert("RGB")
        w, h = im_full.size
        bx0 = int(round(w * pct[0] / 100.0))
        by0 = int(round(h * pct[1] / 100.0))
        bx1 = int(round(w * pct[2] / 100.0))
        by1 = int(round(h * pct[3] / 100.0))

    bw, bh = max(8, bx1 - bx0), max(8, by1 - by0)
    # Use a small tight padding on pct boxes so neighbor parts never enter; slightly larger on auto tags
    pad = max(4, int(round(min(bw, bh) * 0.08))) if loose_spec[0] == "pct" else max(8, int(round(max(bw, bh) * 0.10)))
    W, H = im_full.size
    cx0, cy0 = max(0, bx0 - pad), max(0, by0 - pad)
    cx1, cy1 = min(W, bx1 + pad), min(H, by1 + pad)
    crop = im_full.crop((cx0, cy0, cx1, cy1))

    rgb = np.array(crop)
    ch, cw = rgb.shape[:2]
    # Estimate studio background color from perimeter pixels (median)
    bpx = np.concatenate([
        rgb[0:2, :].reshape(-1, 3),
        rgb[ch - 2:ch, :].reshape(-1, 3),
        rgb[:, 0:2].reshape(-1, 3),
        rgb[:, cw - 2:cw].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(bpx, axis=0).astype(np.uint8)
    bg_lab = cv2.cvtColor(bg_med.reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Color & lightness distance from studio background
    dl = np.abs(lab[:, :, 0] - bg_lab[0])
    dab = np.sqrt((lab[:, :, 1] - bg_lab[1]) ** 2 + (lab[:, :, 2] - bg_lab[2]) ** 2)
    dist = np.sqrt(dl ** 2 + (dab * 2.2) ** 2)

    # For black/gray parts on colored-neighbor backgrounds (e.g., P80 black wing near red wing), suppress red bleed
    if color_group in ("black", "gray"):
        red_bleed = (rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2].astype(np.int16)) > 32
        dist[red_bleed] = 0.0

    # Local high-contrast edge gradient (helps white armor parts on light gray studio paper)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad = np.sqrt(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2)

    if color_group == "white":
        # White parts are brighter than gray studio mat OR bounded by crisp edge shadow
        fg = ((dist > 10.5) | (grad > 22.0) | ((lab[:, :, 0] - bg_lab[0]) > 6.5)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    else:
        # Colored / dark-gray parts have strong chroma or darkness separation — NO soft shadow needed!
        fg = ((dist > 16.5) | (dab > 11.0)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # Preserve interior holes (like pipe loops & shield slots) using RETR_CCOMP
    cnts, hier = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(fg)
    if cnts and hier is not None:
        hier = hier[0]
        # Score outer contours by area weighted by centrality
        best_idx = -1
        best_score = -1.0
        for i, c in enumerate(cnts):
            if hier[i][3] != -1:
                continue  # skip child holes in outer scoring
            area = cv2.contourArea(c)
            if area < 90:
                continue
            M = cv2.moments(c)
            mx = (M["m10"] / M["m00"]) if M["m00"] > 0 else cw / 2
            my = (M["m01"] / M["m00"]) if M["m00"] > 0 else ch / 2
            cdist = math.hypot((mx - cw / 2) / max(1, cw), (my - ch / 2) / max(1, ch))
            sc = area / (1.0 + 7.0 * cdist ** 2)
            if sc > best_score:
                best_score = sc
                best_idx = i
        if best_idx >= 0:
            cv2.drawContours(mask, cnts, best_idx, 255, thickness=cv2.FILLED)
            # Only carve true background holes on non-white parts (e.g., red/orange pipe loops, collar ring)
            if color_group != "white":
                child = hier[best_idx][2]
                while child != -1:
                    if cv2.contourArea(cnts[child]) > 55:
                        h_mask = np.zeros_like(fg)
                        cv2.drawContours(h_mask, cnts, child, 255, thickness=cv2.FILLED)
                        if float(dist[h_mask > 0].mean()) < 13.0:
                            cv2.drawContours(mask, cnts, child, 0, thickness=cv2.FILLED)
                    child = hier[child][0]
            else:
                # For white parts on light-gray/cloth mats, fuse edge/bright cues with morphological close for 100% solid fill
                l_diff = lab[:, :, 0] - bg_lab[0]
                fg_clean = ((l_diff > 5.0) | (grad > 24.0) | (dist > 11.5)).astype(np.uint8) * 255
                # Keep away from outer 2px border so textured cloth corners don't merge in
                fg_clean[0:2, :] = 0; fg_clean[-2:, :] = 0; fg_clean[:, 0:2] = 0; fg_clean[:, -2:] = 0
                fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
                fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                c2, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if c2:
                    b2 = max(c2, key=lambda c: cv2.contourArea(c) / (1.0 + 7.0 * math.hypot(
                        ((cv2.moments(c)["m10"] / max(1e-5, cv2.moments(c)["m00"])) - cw / 2) / max(1, cw),
                        ((cv2.moments(c)["m01"] / max(1e-5, cv2.moments(c)["m00"])) - ch / 2) / max(1, ch)
                    ) ** 2))
                    if cv2.contourArea(b2) > 120:
                        mask[:] = 0
                        cv2.drawContours(mask, [b2], -1, 255, thickness=cv2.FILLED)

            # Tighten silhouette inward by 1px for non-white parts to completely eliminate white studio fringe halo!
            if color_group != "white" and (mask > 0).sum() > 400:
                eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
                if (eroded > 0).sum() > 0.65 * (mask > 0).sum():
                    mask = eroded

            ys, xs = np.where(mask > 0)
            if len(ys) > 20:
                x, y = int(xs.min()), int(ys.min())
                w0, h0 = int(xs.max()) - x + 1, int(ys.max()) - y + 1
                mpad = max(10, int(round(max(w0, h0) * 0.14)))
                out_w, out_h = w0 + 2 * mpad, h0 + 2 * mpad
                clean_rgb = np.full((out_h, out_w, 3), bg_med, dtype=np.uint8)
                clean_mask = np.zeros((out_h, out_w), dtype=np.uint8)
                sub_rgb = rgb[y:y + h0, x:x + w0]
                sub_m = mask[y:y + h0, x:x + w0]
                # Crisp anti-aliased edge without outward halo
                alpha = (cv2.GaussianBlur(sub_m, (3, 3), 0.6).astype(np.float32) / 255.0)[:, :, None]
                clean_rgb[mpad:mpad + h0, mpad:mpad + w0] = (
                    sub_rgb.astype(np.float32) * alpha + bg_med.astype(np.float32) * (1.0 - alpha)
                ).astype(np.uint8)
                clean_mask[mpad:mpad + h0, mpad:mpad + w0] = sub_m
                return Image.fromarray(clean_rgb), clean_mask

    mask[:, :] = 255
    return crop, mask


def make_workbench_bg(w: int, h: int, seed: int) -> tuple[Image.Image, str]:
    """Generate realistic overhead workbench / cutting mat / wood desk / metal tray backgrounds."""
    rng = np.random.default_rng(seed)
    kind = int(rng.integers(0, 4))

    if kind == 0:
        # Green/Teal Hobby Cutting Mat (overhead flat-lay with printed 1cm grid + subtle scuffs)
        r0 = int(rng.integers(24, 48))
        g0 = int(rng.integers(88, 128))
        b0 = int(rng.integers(68, 98))
        bg = np.full((h, w, 3), (r0, g0, b0), dtype=np.float32)
        bg += rng.normal(0, 4.5, bg.shape)
        bg = np.clip(bg, 0, 255).astype(np.uint8)
        step = int(rng.integers(26, 44))
        ox, oy = int(rng.integers(0, step)), int(rng.integers(0, step))
        lcol = (min(255, r0 + 135), min(255, g0 + 115), min(255, b0 + 120))
        for x in range(ox, w, step):
            thick = 2 if ((x - ox) // step) % 5 == 0 else 1
            cv2.line(bg, (x, 0), (x, h), lcol, thick, cv2.LINE_AA)
        for y in range(oy, h, step):
            thick = 2 if ((y - oy) // step) % 5 == 0 else 1
            cv2.line(bg, (0, y), (w, y), lcol, thick, cv2.LINE_AA)
        # Subtle hobby knife scratch lines & light vignette
        for _ in range(10):
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (p1[0] + int(rng.integers(-70, 70)), p1[1] + int(rng.integers(-70, 70)))
            cv2.line(bg, p1, p2, (r0 + 18, g0 + 20, b0 + 18), 1, cv2.LINE_AA)
        return Image.fromarray(bg), "cutting_mat_green"

    elif kind == 1:
        # Natural Wood Desk Grain (warm oak / walnut tabletop with grain bands + plank seam)
        tone = rng.uniform(0.75, 1.15)
        base = np.array([158 * tone, 118 * tone, 78 * tone], dtype=np.float32)
        ys = np.linspace(0, 1, h)[:, None]
        xs = np.linspace(0, 1, w)[None, :]
        # Multi-frequency organic wood grain
        freq1 = rng.uniform(14, 28)
        freq2 = rng.uniform(45, 85)
        wave = (
            np.sin((ys * freq1 + np.sin(xs * 4.0 + rng.uniform(0, 6)) * 0.35) * math.pi) * 10.0
            + np.sin((ys * freq2 + xs * 2.0) * math.pi) * 5.0
        )
        bg = base[None, None, :] + wave[:, :, None] + rng.normal(0, 3.8, (h, w, 3))
        if rng.random() < 0.5:
            bg = np.transpose(bg, (1, 0, 2))
            bg = cv2.resize(bg, (w, h))
        bg = np.clip(bg, 0, 255).astype(np.uint8)
        # Occasional desk plank seam
        seam_y = int(rng.integers(int(h * 0.2), int(h * 0.8)))
        cv2.line(bg, (0, seam_y), (w, seam_y), (int(base[0] * 0.55), int(base[1] * 0.55), int(base[2] * 0.55)), 2)
        bg = cv2.GaussianBlur(bg, (3, 3), 0.7)
        return Image.fromarray(bg), "wood_workbench"

    elif kind == 2:
        # Dark Slate / Black Rubber Anti-Static ESD Mat with subtle texture & ruler markings
        v = int(rng.integers(38, 66))
        bg = np.full((h, w, 3), (v, v + 3, v + 8), dtype=np.float32)
        bg += rng.normal(0, 5.5, bg.shape)
        # Slight directional desk lamp gradient
        gx = np.linspace(-14, 14, w)[None, :, None]
        gy = np.linspace(-10, 10, h)[:, None, None]
        bg = np.clip(bg + gx + gy, 0, 255).astype(np.uint8)
        # Subtle grid or ruler ticks near edge
        step = int(rng.integers(24, 38))
        for x in range(0, w, step):
            cv2.line(bg, (x, 0), (x, h), (v + 24, v + 28, v + 32), 1)
        for y in range(0, h, step):
            cv2.line(bg, (0, y), (w, y), (v + 24, v + 28, v + 32), 1)
        return Image.fromarray(bg), "esd_dark_mat"

    else:
        # Cluttered Hobby Desk (manual paper edge + blue/gray desk mat + plastic runner corner distractors)
        bg = np.full((h, w, 3), (186, 178, 166), dtype=np.float32) + rng.normal(0, 5, (h, w, 3))
        bg = np.clip(bg, 0, 255).astype(np.uint8)
        # Corner of a printed instruction booklet / gridded mat
        pts = np.array([[0, 0], [int(w * rng.uniform(0.35, 0.7)), 0], [int(w * rng.uniform(0.2, 0.5)), h], [0, h]], np.int32)
        col_mat = (int(rng.integers(45, 75)), int(rng.integers(95, 130)), int(rng.integers(120, 155)))
        cv2.fillPoly(bg, [pts], col_mat)
        for y in range(12, h, 22):
            cv2.line(bg, (0, y), (w, y), (145, 150, 155), 1)
        # Blurred background tool / sprue line on edge
        ex = int(rng.integers(int(w * 0.72), w - 10))
        cv2.line(bg, (ex, 0), (ex + int(rng.integers(-30, 30)), h), (75, 78, 84), int(rng.integers(5, 11)))
        bg = cv2.GaussianBlur(bg, (5, 5), 1.4)
        return Image.fromarray(bg), "hobby_desk_mixed"


def synthesize_part_query(part_rgb: Image.Image, part_mask: np.ndarray, mode: str, seed: int) -> tuple[Image.Image, np.ndarray, dict]:
    """
    Create realistic fine-grained part query images + true foreground masks:
      - T1: Clean studio loose part (standardized 360x360 square studio card)
      - T2: Arbitrary workbench rotation (+-25..165 deg) + scale + warm/cool lighting shift
      - T3: Real-world cutting mat / workbench background + arbitrary rotation + drop shadow + smartphone degradation
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    S = 360

    rgb_arr = np.array(part_rgb.convert("RGB"))
    # Ensure RGBA with crisp alpha from part_mask
    rgba = np.dstack([rgb_arr, part_mask])
    fg_im = Image.fromarray(rgba, mode="RGBA")

    if mode == "T1":
        # Natural studio mat (estimate clean bg color from border of part_rgb)
        b_med = tuple(int(v) for v in np.median(rgb_arr[0:3, :].reshape(-1, 3), axis=0))
        canvas = Image.new("RGB", (S, S), b_med)
        mask_can = Image.new("L", (S, S), 0)
        # Fit part cleanly to ~76% of frame
        scale = min((S * 0.78) / max(1, fg_im.width), (S * 0.78) / max(1, fg_im.height))
        nw, nh = max(24, int(round(fg_im.width * scale))), max(24, int(round(fg_im.height * scale)))
        fg_r = fg_im.resize((nw, nh), Image.Resampling.LANCZOS)
        ox, oy = (S - nw) // 2, (S - nh) // 2
        canvas.paste(fg_r, (ox, oy), fg_r.split()[3])
        mask_can.paste(fg_r.split()[3], (ox, oy))
        return canvas, (np.array(mask_can) > 127).astype(np.uint8) * 255, {"tier": "P-T1", "angle": 0, "bg": "studio"}

    # Arbitrary non-trivial rotation (simulates loose part placed at random orientation on table!)
    angle = rng.choice([-1, 1]) * rng.uniform(25.0, 165.0)
    fg_rot = fg_im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    # Trim transparent margins after rotation
    a_rot = np.array(fg_rot.split()[3])
    ys, xs = np.where(a_rot > 90)
    if len(ys) > 20:
        fg_rot = fg_rot.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    if mode == "T2":
        # Light desk/paper surface with lighting/color temperature shift & arbitrary rotation
        bg_val = rng.randint(196, 232)
        bg_tint = (bg_val + rng.randint(-6, 8), bg_val + rng.randint(-4, 5), bg_val + rng.randint(-10, 6))
        bg_arr = np.full((S, S, 3), np.clip(bg_tint, 0, 255), dtype=np.float32)
        bg_arr += np_rng.normal(0, 3.0, bg_arr.shape)
        # Mild directional lamp gradient
        gx = np.linspace(-10, 10, S)[None, :, None]
        bg = Image.fromarray(np.clip(bg_arr + gx, 0, 255).astype(np.uint8))

        fill_frac = rng.uniform(0.56, 0.78)
        scale = min((S * fill_frac) / max(1, fg_rot.width), (S * fill_frac) / max(1, fg_rot.height))
        nw, nh = max(24, int(round(fg_rot.width * scale))), max(24, int(round(fg_rot.height * scale)))
        fg_s = fg_rot.resize((nw, nh), Image.Resampling.LANCZOS)

        # Mild color-temperature & brightness shift on foreground
        fg_rgb = fg_s.convert("RGB")
        fg_rgb = ImageEnhance.Brightness(fg_rgb).enhance(rng.uniform(0.90, 1.12))
        fg_rgb = ImageEnhance.Contrast(fg_rgb).enhance(rng.uniform(0.92, 1.10))
        fg_s = Image.merge("RGBA", (*fg_rgb.split(), fg_s.split()[3]))

        ox = (S - nw) // 2 + rng.randint(-18, 18)
        oy = (S - nh) // 2 + rng.randint(-18, 18)
        ox = max(6, min(S - nw - 6, ox))
        oy = max(6, min(S - nh - 6, oy))

        # Subtle natural drop shadow
        sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        sh_alpha = fg_s.split()[3].point(lambda v: int(v * 0.24))
        sh.paste((25, 25, 28, 255), (ox + 4, oy + 5), sh_alpha)
        sh = sh.filter(ImageFilter.GaussianBlur(4.0))
        comp = Image.alpha_composite(bg.convert("RGBA"), sh)
        comp.paste(fg_s, (ox, oy), fg_s.split()[3])

        mask_can = Image.new("L", (S, S), 0)
        mask_can.paste(fg_s.split()[3], (ox, oy))
        return comp.convert("RGB"), (np.array(mask_can) > 127).astype(np.uint8) * 255, {
            "tier": "P-T2", "angle": round(angle, 1), "bg": "light_mat_lit"
        }

    # Mode T3: Real-world cutting mat / wood desk / ESD mat + arbitrary rotation + shadow + smartphone optics
    bg, bg_label = make_workbench_bg(S, S, seed)
    fill_frac = rng.uniform(0.46, 0.72)
    scale = min((S * fill_frac) / max(1, fg_rot.width), (S * fill_frac) / max(1, fg_rot.height))
    nw, nh = max(24, int(round(fg_rot.width * scale))), max(24, int(round(fg_rot.height * scale)))
    fg_s = fg_rot.resize((nw, nh), Image.Resampling.LANCZOS)

    # Smartphone lighting & warm/cool WB shift
    fg_rgb = fg_s.convert("RGB")
    fg_rgb = ImageEnhance.Brightness(fg_rgb).enhance(rng.uniform(0.84, 1.15))
    fg_rgb = ImageEnhance.Contrast(fg_rgb).enhance(rng.uniform(0.88, 1.14))
    arr_f = np.array(fg_rgb).astype(np.float32)
    wb = np.array([rng.uniform(0.93, 1.07), 1.0, rng.uniform(0.93, 1.07)], dtype=np.float32)
    arr_f = np.clip(arr_f * wb[None, None, :], 0, 255).astype(np.uint8)
    fg_s = Image.merge("RGBA", (*Image.fromarray(arr_f).split(), fg_s.split()[3]))

    ox = (S - nw) // 2 + rng.randint(-34, 34)
    oy = (S - nh) // 2 + rng.randint(-34, 34)
    ox = max(8, min(S - nw - 8, ox))
    oy = max(8, min(S - nh - 8, oy))

    # Realistic directional desk-lamp drop shadow
    dx, dy = rng.randint(4, 9), rng.randint(5, 11)
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sh_alpha = fg_s.split()[3].point(lambda v: int(v * 0.38))
    sh.paste((15, 16, 20, 255), (ox + dx, oy + dy), sh_alpha)
    sh = sh.filter(ImageFilter.GaussianBlur(5.0))
    comp = Image.alpha_composite(bg.convert("RGBA"), sh)
    comp.paste(fg_s, (ox, oy), fg_s.split()[3])
    final_rgb = comp.convert("RGB")
    # Mild handheld blur + sensor noise
    if rng.random() < 0.55:
        final_rgb = final_rgb.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))
    arr_fin = np.clip(np.array(final_rgb).astype(np.float32) + np_rng.normal(0, 2.8, (S, S, 3)), 0, 255).astype(np.uint8)
    final_rgb = Image.fromarray(arr_fin)

    mask_can = Image.new("L", (S, S), 0)
    mask_can.paste(fg_s.split()[3], (ox, oy))
    return final_rgb, (np.array(mask_can) > 127).astype(np.uint8) * 255, {
        "tier": "P-T3", "angle": round(angle, 1), "bg": bg_label
    }


def make_square_card(img: Image.Image, size: int = 320, bg=(246, 245, 241)) -> Image.Image:
    im = img.convert("RGB")
    im.thumbnail((size - 16, size - 16), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (size, size), bg)
    can.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return can


def main():
    j_boxes_cache = {slug: load_j_boxes(slug) for slug in ["h191", "h234", "wmh03", "h171", "rg40", "h241", "h196", "wmh26"]}
    manual_pl_imgs = {}
    for slug, info in KITS_INFO.items():
        m_full = Image.open(RAW_DIR / slug / info["manual_file"]).convert("RGB")
        w, h = m_full.size
        cf = info["manual_pl_crop"]
        manual_pl_imgs[slug] = m_full.crop((int(w * cf[0]), int(h * cf[1]), int(w * cf[2]), int(h * cf[3])))

    runner_img_cache = {}

    # Deterministic balanced primary tier assignment across 80 parts (P-T1: 27, P-T2: 27, P-T3: 26)
    tier_cycle = ["P-T1", "P-T2", "P-T3"]

    catalog_meta = []
    for idx, row in enumerate(CATALOG_PARTS):
        pid, slug, pcode, name_jp, cat, col_grp, rfile, rkey, rbox, loose_spec = row
        r_path = RAW_DIR / slug / rfile
        if r_path not in runner_img_cache:
            runner_img_cache[r_path] = Image.open(r_path).convert("RGB")
        r_img = runner_img_cache[r_path]

        # 1) Catalog A: Real Runner Crop
        cat_runner = crop_pct(r_img, rbox)
        cat_runner.save(OUT_DIR / "cat_runner" / f"{pid}.jpg", quality=92)
        make_square_card(cat_runner, 260, (245, 244, 240)).save(DOCS_ASSETS / "runner" / f"{pid}.jpg", quality=84, optimize=True)

        # 2) Catalog B: Official Manual Parts List Line-Art Crop
        mapping = RUNNER_TO_MANUAL[(slug, rfile, rkey)]
        m_box = map_runner_box_to_manual(rbox, mapping)
        cat_manual = crop_pct(manual_pl_imgs[slug], m_box)
        cat_manual.save(OUT_DIR / "cat_manual" / f"{pid}.jpg", quality=92)
        make_square_card(cat_manual, 260, (252, 252, 250)).save(DOCS_ASSETS / "manual" / f"{pid}.jpg", quality=84, optimize=True)

        # 3) Evaluation Queries: Disassembled Loose Part across all 3 tiers (T1, T2, T3)
        loose_rgb, loose_mask = extract_loose_part_and_mask(slug, loose_spec, j_boxes_cache[slug], col_grp)
        seed_base = 20261203 + idx * 97
        q1, m1, meta1 = synthesize_part_query(loose_rgb, loose_mask, "T1", seed_base + 1)
        q2, m2, meta2 = synthesize_part_query(loose_rgb, loose_mask, "T2", seed_base + 2)
        q3, m3, meta3 = synthesize_part_query(loose_rgb, loose_mask, "T3", seed_base + 3)

        q1.save(OUT_DIR / "query_t1" / f"{pid}.jpg", quality=92)
        q2.save(OUT_DIR / "query_t2" / f"{pid}.jpg", quality=90)
        q3.save(OUT_DIR / "query_t3" / f"{pid}.jpg", quality=84)
        Image.fromarray(m1).save(OUT_DIR / "query_masks_t1" / f"{pid}_mask.png")
        Image.fromarray(m2).save(OUT_DIR / "query_masks_t2" / f"{pid}_mask.png")
        Image.fromarray(m3).save(OUT_DIR / "query_masks_t3" / f"{pid}_mask.png")

        primary_tier = tier_cycle[idx % 3]
        q_prim = q1 if primary_tier == "P-T1" else (q2 if primary_tier == "P-T2" else q3)
        prim_meta = meta1 if primary_tier == "P-T1" else (meta2 if primary_tier == "P-T2" else meta3)
        q_prim.save(OUT_DIR / "query_primary" / f"{pid}.jpg", quality=88)
        make_square_card(q_prim, 260, (245, 244, 240)).save(DOCS_ASSETS / "query" / f"{pid}.jpg", quality=84, optimize=True)

        catalog_meta.append({
            "id": pid,
            "slug": slug,
            "kit_code": KITS_INFO[slug]["kit_code"],
            "kit_name": KITS_INFO[slug]["name"],
            "part_code": pcode,
            "name_jp": name_jp,
            "category": cat,
            "color_group": col_grp,
            "runner_file": rfile,
            "runner_key": rkey,
            "runner_box_pct": list(rbox),
            "manual_box_pct": [round(v, 2) for v in m_box],
            "primary_tier": primary_tier,
            "primary_meta": prim_meta,
            "t2_meta": meta2,
            "t3_meta": meta3,
        })

    # Unknown Parts (20 parts: 10 Hard + 10 Easy, mixed across P-T1/P-T2/P-T3)
    unknown_meta = []
    for idx, row in enumerate(UNKNOWN_PARTS):
        uid, slug, kit_name, part_desc, diff, col_grp, loose_spec = row
        loose_rgb, loose_mask = extract_loose_part_and_mask(slug, loose_spec, j_boxes_cache[slug], col_grp)
        seed_base = 20269901 + idx * 131
        u1, um1, _ = synthesize_part_query(loose_rgb, loose_mask, "T1", seed_base + 1)
        u2, um2, um2m = synthesize_part_query(loose_rgb, loose_mask, "T2", seed_base + 2)
        u3, um3, um3m = synthesize_part_query(loose_rgb, loose_mask, "T3", seed_base + 3)

        u1.save(OUT_DIR / "unk_t1" / f"{uid}.jpg", quality=92)
        u3.save(OUT_DIR / "unk_t3" / f"{uid}.jpg", quality=84)
        # Balanced primary difficulty for unknowns: 7 T1, 6 T2, 7 T3
        pt = tier_cycle[idx % 3]
        u_prim = u1 if pt == "P-T1" else (u2 if pt == "P-T2" else u3)
        u_m = um1 if pt == "P-T1" else (um2 if pt == "P-T2" else um3)
        u_prim.save(OUT_DIR / "unk_primary" / f"{uid}.jpg", quality=88)
        Image.fromarray(u_m).save(OUT_DIR / "unk_masks" / f"{uid}_mask.png")
        make_square_card(u_prim, 260, (245, 244, 240)).save(DOCS_ASSETS / "unknown" / f"{uid}.jpg", quality=84, optimize=True)

        unknown_meta.append({
            "id": uid,
            "slug": slug,
            "kit_name": kit_name,
            "name_jp": part_desc,
            "difficulty": diff,
            "color_group": col_grp,
            "primary_tier": pt,
        })

    # Save master metadata
    meta_out = {"kits": KITS_INFO, "catalog": catalog_meta, "unknown": unknown_meta}
    (OUT_DIR / "parts_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2))

    # Save representative full-sheet demos for the web report (h191 Runner A + Manual Parts List + Loose Body/Gun)
    Image.open(RAW_DIR / "h191" / "h191_r01.jpg").convert("RGB").resize((720, 551), Image.Resampling.LANCZOS).save(
        DOCS_ASSETS / "demo" / "h191_runner_a_sheet.jpg", quality=84, optimize=True
    )
    pl_h191 = manual_pl_imgs["h191"].copy()
    pl_h191.thumbnail((840, 560), Image.Resampling.LANCZOS)
    pl_h191.save(DOCS_ASSETS / "demo" / "h191_manual_parts_list.jpg", quality=84, optimize=True)
    j_gun = Image.open(RAW_DIR / "h191" / "h191_j_gun.jpg").convert("RGB")
    j_gun.thumbnail((720, 480), Image.Resampling.LANCZOS)
    j_gun.save(DOCS_ASSETS / "demo" / "h191_loose_gun_sheet.jpg", quality=84, optimize=True)
    # Tier demo trio for P01 (A4 Red Sole) and P16 (A15 Red Shield) and P09 (B24 White Shin)
    for pid_d in ["P01", "P09", "P16", "P39", "P59"]:
        for tname in ["query_t1", "query_t2", "query_t3"]:
            im_d = Image.open(OUT_DIR / tname / f"{pid_d}.jpg").resize((260, 260), Image.Resampling.LANCZOS)
            im_d.save(DOCS_ASSETS / "demo" / f"{pid_d}_{tname}.jpg", quality=84, optimize=True)

    # Render 4 QA contact sheets (20 parts per sheet: Manual | Runner | Loose T1 | Query Primary) + 1 Unknown QA sheet
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    for k_idx, slug in enumerate(["h191", "h234", "wmh03", "h171"]):
        sub = [m for m in catalog_meta if m["slug"] == slug]
        # 2 columns x 10 rows; each item shows 4 x 92px thumbnails + header
        cell_w, cell_h = 392, 114
        can = Image.new("RGB", (cell_w * 2 + 12, cell_h * 10 + 12), (242, 241, 236))
        dr = ImageDraw.Draw(can)
        for i, m in enumerate(sub):
            col_i, row_i = divmod(i, 10)
            x0 = 4 + col_i * (cell_w + 4)
            y0 = 4 + row_i * cell_h
            dr.rectangle([x0, y0, x0 + cell_w - 2, y0 + cell_h - 4], fill=(255, 255, 255), outline=(200, 200, 195))
            dr.text((x0 + 6, y0 + 2), f"{m['id']} {m['part_code']} ({m['category']}/{m['primary_tier']})", fill=(20, 23, 26), font=font)
            imgs_4 = [
                OUT_DIR / "cat_manual" / f"{m['id']}.jpg",
                OUT_DIR / "cat_runner" / f"{m['id']}.jpg",
                OUT_DIR / "query_t1" / f"{m['id']}.jpg",
                OUT_DIR / "query_primary" / f"{m['id']}.jpg",
            ]
            for j, ip in enumerate(imgs_4):
                th = make_square_card(Image.open(ip), 90, (246, 246, 244))
                can.paste(th, (x0 + 6 + j * 94, y0 + 20))
        can.save(QA_DIR / f"qa_{k_idx+1}_{slug}.jpg", quality=86)

    # Unknown QA sheet (4 cols x 5 rows)
    ucan = Image.new("RGB", (4 * 180 + 16, 5 * 190 + 16), (242, 241, 236))
    udr = ImageDraw.Draw(ucan)
    for i, u in enumerate(unknown_meta):
        r, c = divmod(i, 4)
        x0, y0 = 8 + c * 180, 8 + r * 190
        udr.rectangle([x0, y0, x0 + 172, y0 + 182], fill=(255, 255, 255), outline=(200, 200, 195))
        udr.text((x0 + 6, y0 + 4), f"{u['id']} {u['slug']} ({u['difficulty']})", fill=(20, 23, 26), font=font)
        th = make_square_card(Image.open(OUT_DIR / "unk_primary" / f"{u['id']}.jpg"), 154, (246, 246, 244))
        ucan.paste(th, (x0 + 9, y0 + 24))
    ucan.save(QA_DIR / "qa_5_unknowns.jpg", quality=86)
    print(f"Built {len(catalog_meta)} catalog parts + {len(unknown_meta)} unknown parts. QA sheets in {QA_DIR}")


if __name__ == "__main__":
    main()
