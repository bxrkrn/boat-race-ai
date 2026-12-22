from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import io
import zipfile

import numpy as np
import pandas as pd
import requests
import re
import streamlit as st
from bs4 import BeautifulSoup
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
except Exception:
    HistGradientBoostingClassifier = None

st.set_page_config(page_title="競艇予想AI", page_icon="🚤", layout="wide")


def main():
    st.title("🚤 競艇予想AI・完成版")
    st.caption("全国24場対応｜過去180日分析｜選手・コース・モーター・展示・気象を使った3連単予想")

    BASE_URL = "https://boatraceopenapi.github.io/api/v1"
    STADIUMS = {
        1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
        7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
        13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
        19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
    }
    RANKS = {1: "A1", 2: "A2", 3: "B1", 4: "B2"}
    WEATHERS = {1: "晴", 2: "曇り", 3: "雨", 4: "雪", 5: "霧", 6: "台風", 99: "その他"}
    WIND_DIRECTIONS = {
        1: "北", 2: "北北東", 3: "北東", 4: "東北東", 5: "東", 6: "東南東",
        7: "南東", 8: "南南東", 9: "南", 10: "南南西", 11: "南西",
        12: "西南西", 13: "西", 14: "西北西", 15: "北西", 16: "北北西", 17: "無風",
    }
    TECHNIQUES = {1: "逃げ", 2: "差し", 3: "まくり", 4: "まくり差し", 5: "抜き", 6: "恵まれ"}
    PARTS = {1: "ピストン", 2: "ピストンリング", 3: "電気一式", 4: "キャブレター",
             5: "シリンダ", 6: "クランクシャフト", 7: "ギヤケース", 8: "キャリアボデー"}
    TODAY = datetime.now(ZoneInfo("Asia/Tokyo")).date()

    FEATURES = [
        "枠番", "進入コース", "級別番号", "年齢", "体重", "F回数", "L回数",
        "全国勝率", "全国2連対率", "全国3連対率", "当地勝率", "当地2連対率",
        "当地3連対率", "モーター2連対率", "モーター3連対率", "ボート2連対率",
        "ボート3連対率", "平均ST", "展示タイム", "展示ST", "チルト",
        "交換部品数", "風速", "風向番号", "波高", "気温", "水温", "グレード",
    ]


    def num(value, default=np.nan):
        try:
            if value is None or pd.isna(value):
                return default
            return float(value)
        except (TypeError, ValueError):
            return default


    def integer(value, default=None):
        value = num(value)
        return int(value) if pd.notna(value) else default


    def venue_name(value):
        n = integer(value)
        return STADIUMS.get(n, f"場番号{n}")


    def rank_name(value):
        n = integer(value)
        return RANKS.get(n, "不明")


    def weather_name(value):
        n = integer(value)
        return WEATHERS.get(n, "不明")


    def wind_name(value):
        n = integer(value)
        return WIND_DIRECTIONS.get(n, "不明")


    def technique_name(value):
        n = integer(value)
        return TECHNIQUES.get(n, "不明")


    @st.cache_data(ttl=10, show_spinner=False)
    def get_json(url):
        # 通信が一時的に不安定な場合に備えて、最大2回まで再試行する。
        for attempt in range(2):
            try:
                response = requests.get(url, timeout=12)
                response.raise_for_status()
                data = response.json()
                # APIの想定形式（programs → stadiums）まで確認してから利用する。
                if not isinstance(data, dict):
                    return None
                programs = data.get("programs")
                if not isinstance(programs, dict):
                    return None
                stadiums = programs.get("stadiums")
                if not isinstance(stadiums, dict):
                    return None
                return data
            except (requests.RequestException, ValueError):
                if attempt == 1:
                    return None
        return None


    @st.cache_data(ttl=5, show_spinner=False)
    def fetch_official_beforeinfo(date_text, stadium_number, race_number):
        """選択レースの公式直前情報ページから展示・気象データを取得する。"""
        url = (
            "https://www.boatrace.jp/owpc/pc/race/beforeinfo"
            f"?hd={str(date_text).replace('-', '')}&jcd={int(stadium_number):02d}&rno={int(race_number)}"
        )
        result = {
            "ok": False, "message": "公式ページから取得できなかったよ。",
            "racers": {}, "start_by_course": {}, "weather": {}
        }
        try:
            response = requests.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
                    "Referer": "https://www.boatrace.jp/owpc/pc/",
                },
                timeout=(4, 10),
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser")
            tables = soup.find_all("table")

            import unicodedata

            def cell_text(cell):
                visible = cell.get_text(" ", strip=True)
                image_labels = " ".join(
                    " ".join([img.get("alt", ""), img.get("title", "")])
                    for img in cell.find_all("img")
                )
                return unicodedata.normalize(
                    "NFKC", (visible + " " + image_labels).replace(chr(160), " ")
                ).strip()

            def parse_number(text_value):
                normalized = unicodedata.normalize("NFKC", str(text_value)).replace(",", "")
                match = re.search(r"-?\d+(?:\.\d+)?", normalized)
                return float(match.group(0)) if match else np.nan

            def parse_st(text_value):
                value = unicodedata.normalize("NFKC", str(text_value)).strip().upper()
                if value in ("", "L", "-", "－", "欠", "欠場"):
                    return np.nan
                # ST欄に付くF表記や空白・装飾文字の違いを吸収する。
                match = re.search(r"(?<!\d)(F\s*)?(-?\d*\.\d+|-?\d+)(?!\d)", value)
                if not match:
                    return np.nan
                try:
                    number = float(match.group(2))
                except (TypeError, ValueError):
                    return np.nan
                return -abs(number) if match.group(1) else number

            # 展示タイムは公式ページの is-fs12 行にある td[4] が基本位置。
            # 見出し文字列の有無に依存すると、HTMLの分割・空白差で全件取り逃すため、
            # まず公式の行クラスを直接読み、次に表見出しベースの方法を予備利用する。
            for tr in soup.select("tr.is-fs12"):
                cells = tr.find_all(["th", "td"], recursive=False)
                if len(cells) < 5:
                    cells = tr.find_all(["th", "td"])
                if len(cells) < 5:
                    continue
                lane_text = unicodedata.normalize("NFKC", cell_text(cells[0])).strip()
                if lane_text not in {"1", "2", "3", "4", "5", "6"}:
                    continue
                exhibition = parse_number(cell_text(cells[4]))
                if np.isfinite(exhibition) and 5.0 <= exhibition <= 8.5:
                    result["racers"].setdefault(int(lane_text), {})["展示タイム"] = exhibition

            # クラス名が変わった場合の予備読み取り。
            if not result["racers"]:
                for table in tables:
                    table_text = cell_text(table)
                    if "展示タイム" not in table_text:
                        continue
                    for tr in table.find_all("tr"):
                        cells = tr.find_all(["th", "td"])
                        if len(cells) < 5:
                            continue
                        lane_text = unicodedata.normalize("NFKC", cell_text(cells[0])).strip()
                        if lane_text not in {"1", "2", "3", "4", "5", "6"}:
                            continue
                        exhibition = parse_number(cell_text(cells[4]))
                        if np.isfinite(exhibition) and 5.0 <= exhibition <= 8.5:
                            result["racers"].setdefault(int(lane_text), {})["展示タイム"] = exhibition

            # スタート展示は通常、table1_boatImage1内の
            # table1_boatImage1Number(is-type=進入コース) と
            # table1_boatImage1Time(ST) に格納される。
            # 表のセル位置ではなく専用クラスから読むことで、HTMLの列構成に左右されない。
            for boat_block in soup.select("div.table1_boatImage1"):
                number_node = boat_block.select_one(
                    "span.table1_boatImage1Number"
                )
                time_node = boat_block.select_one(
                    "span.table1_boatImage1Time"
                )
                if number_node is None or time_node is None:
                    continue
                number_classes = number_node.get("class", [])
                course_match = next(
                    (
                        re.search(r"is-type([1-6])", class_name)
                        for class_name in number_classes
                        if re.search(r"is-type([1-6])", class_name)
                    ),
                    None,
                )
                if course_match is None:
                    continue
                course = int(course_match.group(1))
                st_value = parse_st(cell_text(time_node))
                if np.isfinite(st_value) and abs(st_value) <= 1.0:
                    result["start_by_course"][course] = st_value

            # 公式サイト側のHTMLが別形式になった場合だけ、表形式の読み取りを予備利用。
            if not result["start_by_course"]:
                for table in tables:
                    table_text = cell_text(table)
                    if "スタート展示" not in table_text and "コース" not in table_text and "ST" not in table_text.upper():
                        continue
                    for tr in table.find_all("tr"):
                        cells = tr.find_all(["th", "td"])
                        if len(cells) < 2:
                            continue
                        course_text = ""
                        course_cell_index = None
                        for cell_index, cell in enumerate(cells[:2]):
                            candidate = unicodedata.normalize("NFKC", cell_text(cell)).strip()
                            if candidate in {"1", "2", "3", "4", "5", "6"}:
                                course_text = candidate
                                course_cell_index = cell_index
                                break
                        if not course_text:
                            continue
                        st_value = np.nan
                        for cell in reversed(cells[course_cell_index + 1:]):
                            candidate_value = parse_st(cell_text(cell))
                            if np.isfinite(candidate_value) and abs(candidate_value) <= 1.0:
                                st_value = candidate_value
                                break
                        if np.isfinite(st_value):
                            result["start_by_course"][int(course_text)] = st_value

            import unicodedata
            page_text = unicodedata.normalize("NFKC", soup.get_text(" ", strip=True))
            # 公式ページは数値と単位が別要素になる場合があるため、単位に依存せず取得する。
            weather_patterns = {
                "気温": r"気温[^0-9]{0,24}([0-9]+(?:\.[0-9]+)?)",
                "水温": r"水温[^0-9]{0,24}([0-9]+(?:\.[0-9]+)?)",
                "風速": r"風速[^0-9]{0,24}([0-9]+(?:\.[0-9]+)?)",
                "波高": r"波高[^0-9]{0,24}([0-9]+(?:\.[0-9]+)?)",
            }
            for key, pattern in weather_patterns.items():
                match = re.search(pattern, page_text)
                if match:
                    result["weather"][key] = float(match.group(1))

            # 風向は画像の代替テキスト・ファイル名・ページ文字列のすべてから探す。
            image_text = " ".join(
                " ".join([
                    img.get("alt", ""), img.get("title", ""),
                    img.get("src", ""), img.get("data-src", "")
                ])
                for img in soup.find_all("img")
            )
            direction_text = unicodedata.normalize("NFKC", image_text + " " + page_text)
            for direction in WIND_DIRECTIONS.values():
                if direction != "不明" and direction in direction_text:
                    result["weather"]["風向"] = direction
                    break

            result["ok"] = bool(result["racers"] or result["start_by_course"] or result["weather"])
            exhibition_count = sum(
                1 for item in result["racers"].values()
                if pd.notna(item.get("展示タイム", np.nan))
            )
            weather_summary = "・".join(
                f"{key}あり" for key in ["気温", "水温", "風速", "波高", "風向"]
                if result["weather"].get(key) is not None
            ) or "気象情報なし"
            result["message"] = (
                f"公式ページ取得：展示タイム{exhibition_count}/6艇・ST{len(result['start_by_course'])}/6コース・{weather_summary}"
                if result["ok"] else "公式ページは開けたけれど、直前情報の値がまだ見つからないよ。"
            )
            return result
        except Exception as exc:
            result["message"] = f"公式直前情報の取得エラー：{type(exc).__name__}（{str(exc)[:160]}）"
            return result


    def temperature_value(value, source_value=None):
        """気温・水温の数値欄または元文字列から温度を取り出す。"""
        parsed = num(value)
        if pd.notna(parsed):
            return parsed
        if source_value is None:
            return np.nan
        match = re.search(r"-?\d+(?:\.\d+)?", str(source_value).replace(",", ""))
        return float(match.group(0)) if match else np.nan


    def wind_direction_data(preview):
        """風向の数値欄・元文字列のどちらからも表示用情報を作る。"""
        raw_number = preview.get("wind_direction_number")
        source = preview.get("wind_direction_number_source")
        number = integer(raw_number)
        if number is None and source is not None:
            source_text = str(source).strip()
            reverse_directions = {label: code for code, label in WIND_DIRECTIONS.items()}
            number = reverse_directions.get(source_text)
            if number is None:
                for label, code in reverse_directions.items():
                    if label in source_text:
                        number = code
                        break
        direction = wind_name(number) if number is not None else (
            str(source).strip() if source is not None and str(source).strip() else "不明"
        )
        return number, direction


    def common_racer_fields(racer, preview_racer, race, preview):
        parts = preview_racer.get("parts") or []
        part_names = []
        for part in parts:
            if isinstance(part, dict):
                part_names.append(PARTS.get(integer(part.get("number")), "交換部品"))
        return {
            "級別": rank_name(racer.get("rank_number")),
            "級別番号": integer(racer.get("rank_number")),
            "支部番号": integer(racer.get("branch_number")),
            "年齢": num(racer.get("age")),
            "体重": num(racer.get("weight")),
            "F回数": num(racer.get("flying_count")),
            "L回数": num(racer.get("late_count")),
            "全国勝率": num(racer.get("national_win_rate")),
            "全国2連対率": num(racer.get("national_top_2_percent")),
            "全国3連対率": num(racer.get("national_top_3_percent")),
            "当地勝率": num(racer.get("local_win_rate")),
            "当地2連対率": num(racer.get("local_top_2_percent")),
            "当地3連対率": num(racer.get("local_top_3_percent")),
            "モーター番号": integer(racer.get("motor_number")),
            "モーター2連対率": num(racer.get("motor_top_2_percent")),
            "モーター3連対率": num(racer.get("motor_top_3_percent")),
            "ボート番号": integer(racer.get("boat_number")),
            "ボート2連対率": num(racer.get("boat_top_2_percent")),
            "ボート3連対率": num(racer.get("boat_top_3_percent")),
            "平均ST": num(racer.get("average_start_timing")),
            "展示タイム": num(preview_racer.get("exhibition_time")),
            "展示ST": num(preview_racer.get("start_timing")),
            "進入コース": integer(preview_racer.get("course_number")),
            "チルト": num(preview_racer.get("tilt_adjustment")),
            "プロペラ交換": preview_racer.get("propeller") or "",
            "交換部品": "、".join(part_names) if part_names else "なし",
            "交換部品数": len(parts),
            "風速": num(preview.get("wind_speed")),
            "風向番号": wind_direction_data(preview)[0],
            "風向": wind_direction_data(preview)[1],
            "波高": num(preview.get("wave_height")),
            "天候": weather_name(preview.get("weather_number")),
            "気温": temperature_value(preview.get("air_temperature"), preview.get("air_temperature_source")),
            "水温": temperature_value(preview.get("water_temperature"), preview.get("water_temperature_source")),
            "風向元データ": preview.get("wind_direction_number_source"),
            "気温元データ": preview.get("air_temperature_source"),
            "水温元データ": preview.get("water_temperature_source"),
            "風向数値元データ": preview.get("wind_direction_number"),
            "気温数値元データ": preview.get("air_temperature"),
            "水温数値元データ": preview.get("water_temperature"),
            "グレード": num(race.get("grade_number")),
            "レースタイトル": race.get("title", ""),
            "レースサブタイトル": race.get("subtitle", ""),
            "締切": race.get("closed_at", ""),
        }


    @st.cache_data(ttl=15, show_spinner=False)
    def fetch_official_trifecta_odds(date_text, stadium_number, race_number):
        """公式サイトの3連単オッズを取得。rowspan/colspanを展開して全組み合わせを読む。"""
        try:
            from bs4 import BeautifulSoup
            import re

            date_value = pd.to_datetime(date_text).strftime("%Y%m%d")
            venue_value = int(stadium_number)
            race_value = int(race_number)
            url = (
                "https://www.boatrace.jp/owpc/pc/race/odds3t"
                f"?hd={date_value}&jcd={venue_value:02d}&rno={race_value}"
            )
            response = requests.get(
                url,
                timeout=15,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
                    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
                },
            )
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            odds = {}

            # 公式表はrowspan等でセル数が行ごとに異なるため、表の格子を復元する。
            for table in soup.find_all("table"):
                carry = {}
                last_second_boat = {}
                for row in table.find_all("tr"):
                    grid = {}
                    for col, (value, remaining) in list(carry.items()):
                        grid[col] = value
                        if remaining <= 1:
                            del carry[col]
                        else:
                            carry[col] = (value, remaining - 1)

                    cells = row.find_all(["th", "td"], recursive=False)
                    col = 0
                    for cell in cells:
                        while col in grid:
                            col += 1
                        value = cell.get_text(" ", strip=True).replace("\\xa0", " ").strip()
                        try:
                            rowspan = max(1, int(cell.get("rowspan", 1)))
                        except (TypeError, ValueError):
                            rowspan = 1
                        try:
                            colspan = max(1, int(cell.get("colspan", 1)))
                        except (TypeError, ValueError):
                            colspan = 1
                        for offset in range(colspan):
                            target_col = col + offset
                            grid[target_col] = value
                            if rowspan > 1:
                                carry[target_col] = (value, rowspan - 1)
                        col += colspan

                    if not grid:
                        continue
                    width = max(grid) + 1
                    if width < 18:
                        continue

                    for first_boat in range(1, 7):
                        offset = (first_boat - 1) * 3
                        second_text = str(grid.get(offset, "")).replace(" ", "").strip()
                        third_text = str(grid.get(offset + 1, "")).replace(" ", "").strip()
                        odds_text = str(grid.get(offset + 2, "")).replace(",", "").replace("倍", "").strip()

                        if second_text.isdigit() and int(second_text) in range(1, 7):
                            last_second_boat[first_boat] = int(second_text)
                        elif second_text in ["^", "同", ""]:
                            pass
                        else:
                            continue

                        second_boat = last_second_boat.get(first_boat)
                        if second_boat is None or not third_text.isdigit():
                            continue
                        try:
                            third_boat = int(third_text)
                            odds_match = re.search(r"\d+(?:\.\d+)?", odds_text)
                            if odds_match is None:
                                continue
                            odds_value = float(odds_match.group(0))
                        except (TypeError, ValueError, OverflowError):
                            continue

                        combo = (first_boat, second_boat, third_boat)
                        if (
                            len(set(combo)) == 3
                            and 1 <= second_boat <= 6
                            and 1 <= third_boat <= 6
                            and np.isfinite(odds_value)
                            and odds_value > 0
                        ):
                            odds[combo] = odds_value

            # 表の構造差に備え、3連単表に限って数字の並びからの補完も行う。
            # 既に取得済みの組み合わせは上書きしない。
            return odds
        except Exception:
            return {}


    def extract_today_rows():
        data = get_json(BASE_URL + "/today.json")
        if not data:
            return pd.DataFrame()
        stadiums = data.get("programs", {}).get("stadiums", {}) or {}
        rows = []
        for stadium_key, stadium in stadiums.items():
            for race_key, race in ((stadium or {}).get("races") or {}).items():
                if not isinstance(race, dict):
                    continue
                preview = race.get("preview") or {}
                preview_racers = preview.get("racers") or {}
                for entry_key, racer in (race.get("racers") or {}).items():
                    if not isinstance(racer, dict):
                        continue
                    entry = integer(entry_key)
                    if entry is None:
                        continue
                    pr = preview_racers.get(str(entry_key)) or {}
                    row = {
                        "日付": race.get("date", str(TODAY)),
                        "場番号": integer(stadium_key),
                        "レース場": venue_name(stadium_key),
                        "レース": integer(race_key),
                        "枠番": entry,
                        "選手名": racer.get("name", "不明"),
                        "登録番号": str(racer.get("number", "")),
                    }
                    row.update(common_racer_fields(racer, pr, race, preview))
                    if row["進入コース"] is None:
                        row["進入コース"] = entry
                    rows.append(row)
        return pd.DataFrame(rows)


    def fetch_history_day(target):
        date_text = target.strftime("%Y%m%d")
        url = f"{BASE_URL}/{target.year}/{date_text}.json"
        data = get_json(url)
        rows = []
        if not data:
            return None
        stadiums = data.get("programs", {}).get("stadiums", {}) or {}
        for stadium_key, stadium in stadiums.items():
            for race_key, race in ((stadium or {}).get("races") or {}).items():
                if not isinstance(race, dict):
                    continue
                result = race.get("result") or {}
                result_racers = result.get("racers") or {}
                preview = race.get("preview") or {}
                preview_racers = preview.get("racers") or {}
                technique = technique_name(result.get("technique_number"))
                for entry_key, result_racer in result_racers.items():
                    if not isinstance(result_racer, dict):
                        continue
                    place = integer(result_racer.get("place_number"))
                    if place not in range(1, 7):
                        continue
                    racer = (race.get("racers") or {}).get(str(entry_key)) or {}
                    pr = preview_racers.get(str(entry_key)) or {}
                    entry = integer(result_racer.get("entry_number"), integer(entry_key))
                    row = {
                        "日付": target.isoformat(),
                        "レースID": f"{target.isoformat()}-{stadium_key}-{race_key}",
                        "場番号": integer(stadium_key),
                        "レース場": venue_name(stadium_key),
                        "レース": integer(race_key),
                        "枠番": entry,
                        "選手名": result_racer.get("name") or racer.get("name", "不明"),
                        "登録番号": str(result_racer.get("number") or racer.get("number", "")),
                        "本番コース": integer(result_racer.get("course_number")),
                        "着順": place,
                        "ST": num(result_racer.get("start_timing")),
                        "決まり手": technique,
                    }
                    row.update(common_racer_fields(racer, pr, race, preview))
                    if row["進入コース"] is None:
                        row["進入コース"] = entry
                    rows.append(row)
        return rows


    @st.cache_data(ttl=3600, show_spinner=False)
    def get_history(days):
        targets = [TODAY - timedelta(days=offset) for offset in range(1, int(days) + 1)]
        rows = []
        unavailable_days = 0
        error_days = 0
        progress = st.progress(0, text="過去データを取得中...")
        completed = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch_history_day, day) for day in targets]
            for future in as_completed(futures):
                try:
                    day_rows = future.result()
                    if day_rows is None:
                        unavailable_days += 1
                    else:
                        rows.extend(day_rows)
                except Exception:
                    error_days += 1
                completed += 1
                progress.progress(
                    completed / max(len(futures), 1),
                    text=f"過去データを取得中... {completed}/{len(futures)}日"
                )
        progress.empty()
        history = pd.DataFrame(rows)
        history.attrs["APIデータなし日数"] = unavailable_days
        history.attrs["取得エラー日数"] = error_days
        if history.empty:
            return history
        history["ST順位"] = np.nan
        valid_st = history[history["ST"].notna() & (history["ST"] >= 0)].copy()
        if not valid_st.empty:
            ranks = valid_st.groupby("レースID")["ST"].rank(method="min", ascending=True)
            history.loc[valid_st.index, "ST順位"] = ranks
        return history


    def make_player_stats(history):
        if history.empty:
            return pd.DataFrame()
        data = history.copy()
        data["1着数"] = (data["着順"] == 1).astype(int)
        data["2着数"] = (data["着順"] == 2).astype(int)
        data["3着数"] = (data["着順"] == 3).astype(int)
        data["F回数"] = (data["ST"] < 0).astype(int)
        stats = data.groupby(
            ["登録番号", "選手名", "本番コース"], dropna=False, sort=False
        ).agg(
            出走数=("着順", "count"),
            **{
                "1着数": ("1着数", "sum"),
                "2着数": ("2着数", "sum"),
                "3着数": ("3着数", "sum"),
                "平均ST": ("ST", "mean"),
                "平均ST順位": ("ST順位", "mean"),
                "STばらつき": ("ST", "std"),
                "ST有効回数": ("ST順位", "count"),
                "F回数": ("F回数", "sum"),
            }
        ).reset_index()
        stats["1着率(%)"] = stats["1着数"] / stats["出走数"] * 100
        stats["2連対率(%)"] = (stats["1着数"] + stats["2着数"]) / stats["出走数"] * 100
        stats["3連対率(%)"] = (stats["1着数"] + stats["2着数"] + stats["3着数"]) / stats["出走数"] * 100
        winners = data[data["着順"] == 1]
        if not winners.empty:
            wins = winners.groupby(
                ["登録番号", "選手名", "本番コース", "決まり手"], sort=False
            ).size().unstack(fill_value=0)
            wins = wins.add_prefix("決まり手_").reset_index()
            stats = stats.merge(wins, on=["登録番号", "選手名", "本番コース"], how="left")
        return stats.round(2)

    def make_race_table(history):
        if history.empty:
            return pd.DataFrame()
        # 1レースずつPythonで回さず、pandasでまとめて集計する
        base = history.sort_values(["レースID", "着順", "枠番"]).drop_duplicates("レースID")
        races = base[["レースID", "レース場", "場番号", "日付"]].copy()
        for place, label in [(1, "1着コース"), (2, "2着コース"), (3, "3着コース")]:
            part = history[history["着順"] == place][["レースID", "本番コース"]]
            part = part.drop_duplicates("レースID").rename(columns={"本番コース": label})
            races = races.merge(part, on="レースID", how="left")
        lane_flags = history.assign(
            _lane2=history["本番コース"] == 2,
            _lane1=history["本番コース"] == 1
        ).groupby("レースID", sort=False).agg(
            **{"2コース出走": ("_lane2", "any"), "1コース出走": ("_lane1", "any")}
        ).reset_index()
        return races.merge(lane_flags, on="レースID", how="left")

    def make_venue_stats(history):
        races = make_race_table(history)
        if races.empty:
            return pd.DataFrame()
        rows = []
        for venue, group in races.groupby("レース場"):
            valid = group[group["1コース出走"]]
            first_wins = int((valid["1着コース"] == 1).sum())
            two_not_win = group[group["2コース出走"] & (group["1着コース"] != 2)]
            let_escape = int((two_not_win["1着コース"] == 1).sum())
            rows.append({
                "レース場": venue,
                "対象レース数": len(valid),
                "1コース逃げ数": first_wins,
                "1コース逃げ率(%)": first_wins / len(valid) * 100 if len(valid) else np.nan,
                "2コース逃がし対象数": len(two_not_win),
                "2コース逃がし数": let_escape,
                "2コース逃がし率(%)": let_escape / len(two_not_win) * 100 if len(two_not_win) else np.nan,
            })
        return pd.DataFrame(rows).round(2).sort_values("1コース逃げ率(%)", ascending=False)


    def make_venue_course_stats(history):
        if history.empty:
            return pd.DataFrame()
        stats = history.groupby(["レース場", "本番コース"]).agg(**{
            "出走数": ("着順", "count"),
            "1着数": ("着順", lambda x: int((x == 1).sum())),
            "2着数": ("着順", lambda x: int((x == 2).sum())),
            "3着数": ("着順", lambda x: int((x == 3).sum())),
            "平均ST": ("ST", "mean"),
            "平均ST順位": ("ST順位", "mean"),
        }).reset_index()
        stats["1着率(%)"] = stats["1着数"] / stats["出走数"] * 100
        stats["2連対率(%)"] = (stats["1着数"] + stats["2着数"]) / stats["出走数"] * 100
        stats["3連対率(%)"] = (stats["1着数"] + stats["2着数"] + stats["3着数"]) / stats["出走数"] * 100
        return stats.round(2)


    def make_after_escape_stats(history):
        if history.empty:
            return pd.DataFrame()
        races = make_race_table(history)
        escaped = races[races["1着コース"] == 1]
        if escaped.empty:
            return pd.DataFrame()
        ids = set(escaped["レースID"])
        after = history[history["レースID"].isin(ids)]
        after = after[after["本番コース"].isin([2, 3, 4, 5, 6])]
        stats = after.groupby(["レース場", "本番コース"]).agg(**{
            "出走数": ("着順", "count"),
            "2着数": ("着順", lambda x: int((x == 2).sum())),
            "3着数": ("着順", lambda x: int((x == 3).sum())),
        }).reset_index()
        stats["2着率(%)"] = stats["2着数"] / stats["出走数"] * 100
        stats["3着率(%)"] = stats["3着数"] / stats["出走数"] * 100
        return stats.round(2)

    def make_followup_stats(history):
        """1着コース別に、2着・3着へ来やすいコースを会場ごとに集計。"""
        if history.empty:
            return pd.DataFrame()
        races = make_race_table(history)
        races = races.dropna(subset=["1着コース", "2着コース", "3着コース"])
        if races.empty:
            return pd.DataFrame()
        rows = []
        for (venue, first_course), group in races.groupby(["レース場", "1着コース"]):
            total = len(group)
            for lane in range(1, 7):
                second_count = int((group["2着コース"] == lane).sum())
                third_count = int((group["3着コース"] == lane).sum())
                rows.append({
                    "レース場": venue, "1着コース": int(first_course),
                    "次着コース": lane, "対象レース数": total,
                    "2着率(%)": second_count / total * 100 if total else 0,
                    "3着率(%)": third_count / total * 100 if total else 0,
                })
        return pd.DataFrame(rows).round(2)


    def make_technique_stats(history):
        if history.empty:
            return pd.DataFrame()
        winners = history[history["着順"] == 1]
        if winners.empty:
            return pd.DataFrame()
        result = winners.groupby(["レース場", "本番コース", "決まり手"]).size().reset_index(name="勝利数")
        totals = winners.groupby(["レース場", "本番コース"]).size().reset_index(name="1着数")
        result = result.merge(totals, on=["レース場", "本番コース"], how="left")
        result["割合(%)"] = result["勝利数"] / result["1着数"] * 100
        return result.round(2)

    def make_venue_technique_stats(history):
        """会場・コース別の差し／まくり系の決まり手割合を集計。"""
        if history.empty:
            return pd.DataFrame()
        winners = history[history["着順"] == 1].copy()
        if winners.empty:
            return pd.DataFrame()
        winners["攻め分類"] = winners["決まり手"].map(
            lambda value: "逃げ" if value == "逃げ" else (
                "差し" if value == "差し" else (
                    "まくり系" if value in ("まくり", "まくり差し") else "その他"
                )
            )
        )
        grouped = winners.groupby(["レース場", "本番コース", "攻め分類"]).size().unstack(fill_value=0)
        grouped["1着数"] = grouped.sum(axis=1)
        for label in ["逃げ", "差し", "まくり系"]:
            if label not in grouped.columns:
                grouped[label] = 0
            grouped[f"{label}率(%)"] = grouped[label] / grouped["1着数"] * 100
        return grouped.reset_index().round(2)


    def wind_band(value):
        value = num(value)
        if pd.isna(value):
            return "不明"
        if value <= 3:
            return "弱風（0〜3m）"
        if value <= 6:
            return "中風（4〜6m）"
        return "強風（7m以上）"


    def wave_band(value):
        value = num(value)
        if pd.isna(value):
            return "不明"
        if value <= 2:
            return "低波（0〜2cm）"
        if value <= 5:
            return "中波（3〜5cm）"
        return "高波（6cm以上）"


    def wind_direction_band(value):
        """風向番号を8方位にまとめる。"""
        code = integer(value)
        if code is None or code not in range(1, 18):
            return "不明"
        if code in (16, 1, 2):
            return "北寄り"
        if code in (3, 4):
            return "北東寄り"
        if code in (5, 6):
            return "東寄り"
        if code in (7, 8):
            return "南東寄り"
        if code in (9, 10):
            return "南寄り"
        if code in (11, 12):
            return "南西寄り"
        if code in (13, 14):
            return "西寄り"
        if code == 15:
            return "北西寄り"
        return "無風"


    def make_wind_direction_course_stats(history):
        """会場・風向別に、各コースが1着になった割合をレース単位で集計。"""
        required = {"レースID", "レース場", "本番コース", "着順", "風向番号"}
        if history.empty or not required.issubset(history.columns):
            return pd.DataFrame()
        rows = history[list(required)].copy()
        rows["本番コース"] = pd.to_numeric(rows["本番コース"], errors="coerce")
        rows["風向区分"] = rows["風向番号"].apply(wind_direction_band)
        rows = rows[
            rows["レースID"].notna()
            & rows["本番コース"].between(1, 6)
            & (rows["風向区分"] != "不明")
        ]
        if rows.empty:
            return pd.DataFrame()
        race_conditions = rows.groupby(["レースID", "レース場"], as_index=False).agg(
            風向区分=("風向区分", "first")
        )
        winners = rows[rows["着順"] == 1][["レースID", "レース場", "本番コース"]].drop_duplicates("レースID")
        race_conditions = race_conditions.merge(winners, on=["レースID", "レース場"], how="inner")
        if race_conditions.empty:
            return pd.DataFrame()
        totals = race_conditions.groupby(["レース場", "風向区分"]).size().reset_index(name="条件内レース数")
        wins = race_conditions.groupby(["レース場", "風向区分", "本番コース"]).size().reset_index(name="1着数")
        result = wins.merge(totals, on=["レース場", "風向区分"], how="left")
        result["1着率(%)"] = result["1着数"] / result["条件内レース数"] * 100
        return result.round(2)


    def make_condition_technique_stats(history):
        """会場・コース・風速帯・波高帯ごとの1着決まり手と出走数を集計。"""
        if history.empty:
            return pd.DataFrame()
        required = ["レース場", "本番コース", "風速", "波高", "着順", "決まり手"]
        if any(column not in history.columns for column in required):
            return pd.DataFrame()
        rows = history.copy()
        rows["本番コース"] = pd.to_numeric(rows["本番コース"], errors="coerce")
        rows["着順"] = pd.to_numeric(rows["着順"], errors="coerce")
        rows = rows[rows["本番コース"].between(1, 6)].copy()
        if rows.empty:
            return pd.DataFrame()
        rows["風速帯"] = rows["風速"].apply(wind_band)
        rows["波高帯"] = rows["波高"].apply(wave_band)
        start_counts = rows.groupby(
            ["レース場", "本番コース", "風速帯", "波高帯"], dropna=False
        ).size().rename("条件内出走数").reset_index()
        winners = rows[rows["着順"] == 1].copy()
        if winners.empty:
            return pd.DataFrame()
        winners["攻め分類"] = winners["決まり手"].map(
            lambda value: "逃げ" if value == "逃げ" else (
                "差し" if value == "差し" else (
                    "まくり系" if value in ("まくり", "まくり差し") else "その他"
                )
            )
        )
        grouped = winners.groupby(
            ["レース場", "本番コース", "風速帯", "波高帯", "攻め分類"]
        ).size().unstack(fill_value=0)
        grouped["条件内1着数"] = grouped.sum(axis=1)
        for label in ["逃げ", "差し", "まくり系"]:
            if label not in grouped.columns:
                grouped[label] = 0
            grouped[f"{label}率(%)"] = grouped[label] / grouped["条件内1着数"] * 100
        result = grouped.reset_index().merge(
            start_counts,
            on=["レース場", "本番コース", "風速帯", "波高帯"],
            how="left",
        )
        return result.round(2)


    def make_condition_course_stats(history):
        """会場・コース・風速帯・波高帯ごとの出走数と1着率を集計。"""
        if history.empty:
            return pd.DataFrame()
        rows = history.copy()
        required = ["レース場", "本番コース", "風速", "波高", "着順"]
        if any(column not in rows.columns for column in required):
            return pd.DataFrame()
        rows["風速帯"] = rows["風速"].apply(wind_band)
        rows["波高帯"] = rows["波高"].apply(wave_band)
        rows["本番コース"] = pd.to_numeric(rows["本番コース"], errors="coerce")
        rows["着順"] = pd.to_numeric(rows["着順"], errors="coerce")
        rows = rows[rows["本番コース"].between(1, 6)]
        if rows.empty:
            return pd.DataFrame()
        grouped = rows.groupby(
            ["レース場", "本番コース", "風速帯", "波高帯"], dropna=False
        ).agg(
            **{
                "出走数": ("着順", "size"),
                "1着数": ("着順", lambda values: int((values == 1).sum())),
            }
        ).reset_index()
        grouped["1着率(%)"] = grouped["1着数"] / grouped["出走数"] * 100
        return grouped.round(2)


    def season_name(month):
        if month in (3, 4, 5):
            return "春"
        if month in (6, 7, 8):
            return "夏"
        if month in (9, 10, 11):
            return "秋"
        return "冬"


    def make_season_technique_stats(history):
        """会場・コース・季節ごとの1着決まり手割合を集計。"""
        if history.empty:
            return pd.DataFrame()
        winners = history[history["着順"] == 1].copy()
        if winners.empty:
            return pd.DataFrame()
        dates = pd.to_datetime(winners["日付"], errors="coerce")
        winners["季節"] = dates.dt.month.apply(
            lambda month: season_name(int(month)) if pd.notna(month) else "不明"
        )
        winners["攻め分類"] = winners["決まり手"].map(
            lambda value: "逃げ" if value == "逃げ" else (
                "差し" if value == "差し" else (
                    "まくり系" if value in ("まくり", "まくり差し") else "その他"
                )
            )
        )
        grouped = winners.groupby(
            ["レース場", "本番コース", "季節", "攻め分類"]
        ).size().unstack(fill_value=0)
        grouped["季節内1着数"] = grouped.sum(axis=1)
        for label in ["逃げ", "差し", "まくり系"]:
            if label not in grouped.columns:
                grouped[label] = 0
            grouped[f"{label}率(%)"] = grouped[label] / grouped["季節内1着数"] * 100
        return grouped.reset_index().round(2)


    @st.cache_resource(show_spinner=False)
    def train_model(history):
        if HistGradientBoostingClassifier is None:
            return None, "機械学習ライブラリを読み込めないため、基本スコア方式で予想"
        if history.empty or len(history) < 1500:
            return None, "学習データ不足（最低1,500艇分が必要）"
        data = history.copy()
        data["目標"] = data["着順"].where(data["着順"].isin([1, 2, 3]), 4).astype(int)
        for column in FEATURES:
            if column not in data:
                data[column] = np.nan
        X = data[FEATURES].replace([np.inf, -np.inf], np.nan)
        y = data["目標"]
        if y.nunique() < 4:
            return None, "学習対象の着順区分が不足"
        if len(data) > 120000:
            sample = data.sample(n=120000, random_state=42)
            X = sample[FEATURES].replace([np.inf, -np.inf], np.nan)
            y = sample["目標"]
        model = HistGradientBoostingClassifier(
            max_iter=90, learning_rate=0.08, max_leaf_nodes=15,
            min_samples_leaf=35, l2_regularization=1.5,
            early_stopping=True, random_state=42
        )
        model.fit(X, y)
        return model, f"過去データ {len(X):,}艇で学習"


    def minmax(value, values, high=True):
        v = num(value)
        vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
        if pd.isna(v) or len(vals) < 2 or vals.max() == vals.min():
            return 50.0
        score = (v - vals.min()) / (vals.max() - vals.min()) * 100
        return float(score if high else 100 - score)


    def get_recent_form(history, registration, current_course):
        """登録番号ごとの直近10走を集計。最新走を先頭にして、少数データは補正を弱める。"""
        empty = {
            "直近10走数": 0, "直近10走1着率(%)": np.nan,
            "直近10走2連対率(%)": np.nan, "直近10走3連対率(%)": np.nan,
            "直近10走平均ST": np.nan, "直近10走平均ST順位": np.nan,
            "直近10走STばらつき": np.nan, "直近10走ST順位ばらつき": np.nan,
            "直近10走F回数": 0, "直近10走ST有効数": 0,
            "スタート安定度": "データ不足", "直近ST比較": "比較データ不足",
            "直近5走3連対率(%)": np.nan, "前5走3連対率(%)": np.nan,
            "直近傾向": "データ不足", "別コース出走数": 0,
            "別コース3連対率(%)": np.nan,
        }
        if history.empty or not registration:
            return empty
        rows = history[history["登録番号"].astype(str) == str(registration)].copy()
        if rows.empty:
            return empty
        rows["_日付順"] = pd.to_datetime(rows["日付"], errors="coerce")
        rows = rows.sort_values(["_日付順", "レース", "場番号"], ascending=[False, False, True]).head(10)
        if rows.empty:
            return empty
        count = len(rows)
        places = pd.to_numeric(rows["着順"], errors="coerce")
        result = dict(empty)
        result.update({
            "直近10走数": count,
            "直近10走1着率(%)": round(float((places == 1).mean() * 100), 1),
            "直近10走2連対率(%)": round(float((places <= 2).mean() * 100), 1),
            "直近10走3連対率(%)": round(float((places <= 3).mean() * 100), 1),
        })
        all_st = pd.to_numeric(rows["ST"], errors="coerce")
        result["直近10走F回数"] = int((all_st < 0).sum())
        valid_st = all_st[all_st >= 0]
        result["直近10走ST有効数"] = int(valid_st.count())
        if not valid_st.empty:
            result["直近10走平均ST"] = round(float(valid_st.mean()), 3)
            result["直近10走STばらつき"] = round(float(valid_st.std()), 3) if len(valid_st) >= 2 else np.nan
        valid_rank = pd.to_numeric(rows["ST順位"], errors="coerce").dropna()
        if not valid_rank.empty:
            result["直近10走平均ST順位"] = round(float(valid_rank.mean()), 2)
            result["直近10走ST順位ばらつき"] = round(float(valid_rank.std()), 2) if len(valid_rank) >= 2 else np.nan
            top3_share = float((valid_rank <= 3).mean() * 100)
            rank_spread = num(result["直近10走ST順位ばらつき"])
            if len(valid_rank) >= 5 and pd.notna(rank_spread):
                result["スタート安定度"] = "安定" if rank_spread <= 1.5 and top3_share >= 50 else ("ばらつきあり" if rank_spread >= 2.0 else "標準")
        if count >= 10:
            newest = places.iloc[:5]
            previous = places.iloc[5:10]
            newest_rate = float((newest <= 3).mean() * 100)
            previous_rate = float((previous <= 3).mean() * 100)
            result["直近5走3連対率(%)"] = round(newest_rate, 1)
            result["前5走3連対率(%)"] = round(previous_rate, 1)
            if newest_rate - previous_rate >= 20:
                result["直近傾向"] = "上向き"
            elif previous_rate - newest_rate >= 20:
                result["直近傾向"] = "下向き"
            else:
                result["直近傾向"] = "横ばい"
        elif count >= 5:
            result["直近傾向"] = "比較データ不足"
        off_course = rows[pd.to_numeric(rows["本番コース"], errors="coerce") != int(current_course)]
        if not off_course.empty:
            off_places = pd.to_numeric(off_course["着順"], errors="coerce")
            result["別コース出走数"] = len(off_course)
            result["別コース3連対率(%)"] = round(float((off_places <= 3).mean() * 100), 1)
        return result


    def get_player_season_form(history, registration, current_course):
        """選手の季節別成績と、今季・今回コースの成績を集計。"""
        empty = {
            "季節別成績": "データ不足",
            "今季同コース出走数": 0,
            "今季同コース1着率(%)": np.nan,
            "今季同コース2連対率(%)": np.nan,
            "今季同コース3連対率(%)": np.nan,
            "今季同コース比較": "データ不足",
            "今季同コース評価補正": 1.0,
        }
        if history.empty or "登録番号" not in history.columns:
            return empty
        rows = history[history["登録番号"].astype(str) == str(registration)].copy()
        if rows.empty:
            return empty
        dates = pd.to_datetime(rows["日付"], errors="coerce")
        rows["季節"] = dates.dt.month.apply(
            lambda month: season_name(int(month)) if pd.notna(month) else "不明"
        )
        rows["着順数値"] = pd.to_numeric(rows["着順"], errors="coerce")
        summaries = []
        for season, group in rows[rows["季節"] != "不明"].groupby("季節"):
            places = group["着順数値"]
            summaries.append(
                f"{season}: {len(group)}走・1着{(places == 1).mean() * 100:.1f}%"
                f"・2連対{(places <= 2).mean() * 100:.1f}%"
                f"・3連対{(places <= 3).mean() * 100:.1f}%"
            )
        empty["季節別成績"] = " / ".join(summaries) if summaries else "データ不足"
        current_season = season_name(TODAY.month)
        season_rows = rows[rows["季節"] == current_season]
        course_rows = season_rows[
            pd.to_numeric(season_rows["本番コース"], errors="coerce") == int(current_course)
        ]
        count = len(course_rows)
        empty["今季同コース出走数"] = count
        if count:
            places = course_rows["着順数値"]
            empty["今季同コース1着率(%)"] = round(float((places == 1).mean() * 100), 1)
            empty["今季同コース2連対率(%)"] = round(float((places <= 2).mean() * 100), 1)
            empty["今季同コース3連対率(%)"] = round(float((places <= 3).mean() * 100), 1)
        if count >= 5:
            all_course = rows[
                pd.to_numeric(rows["本番コース"], errors="coerce") == int(current_course)
            ]
            if len(all_course) >= 5:
                overall_rate = float((all_course["着順数値"] <= 3).mean() * 100)
                seasonal_rate = empty["今季同コース3連対率(%)"]
                difference = seasonal_rate - overall_rate
                empty["今季同コース評価補正"] = round(max(0.99, min(1.01, 1 + difference / 100 * 0.01)), 3)
                empty["今季同コース比較"] = (
                    f"通常より高い（+{difference:.1f}pt）" if difference >= 5 else
                    f"通常より低い（{difference:.1f}pt）" if difference <= -5 else
                    "通常と同程度"
                )
            else:
                empty["今季同コース比較"] = "通常成績との比較データ不足"
        else:
            empty["今季同コース比較"] = "出走数不足（5走未満）"
        return empty


    def get_player_period_form(history, registration, current_course):
        """直近30・90・180日の選手成績と今回コース成績を集計。"""
        result = {}
        if history.empty or not registration:
            rows = pd.DataFrame()
        else:
            rows = history[history["登録番号"].astype(str) == str(registration)].copy()
        if not rows.empty:
            rows["_日付"] = pd.to_datetime(rows["日付"], errors="coerce").dt.date
            rows["_着順"] = pd.to_numeric(rows["着順"], errors="coerce")
            rows = rows.dropna(subset=["_日付", "_着順"])
        for days in (30, 90, 180):
            label = f"直近{days}日"
            start_date = TODAY - timedelta(days=days - 1)
            period_rows = rows[rows["_日付"] >= start_date] if not rows.empty else pd.DataFrame()
            course_rows = period_rows[
                pd.to_numeric(period_rows["本番コース"], errors="coerce") == int(current_course)
            ] if not period_rows.empty else pd.DataFrame()
            for suffix, subset in [("", period_rows), ("同コース", course_rows)]:
                places = subset["_着順"] if not subset.empty else pd.Series(dtype=float)
                count = len(places)
                result[f"{label}{suffix}出走数"] = count
                result[f"{label}{suffix}1着率(%)"] = round(float((places == 1).mean() * 100), 1) if count else np.nan
                result[f"{label}{suffix}2連対率(%)"] = round(float((places <= 2).mean() * 100), 1) if count else np.nan
                result[f"{label}{suffix}3連対率(%)"] = round(float((places <= 3).mean() * 100), 1) if count else np.nan
        result["直近30日比較"] = "データ不足"
        result["直近30日評価補正"] = 1.0
        n30 = result["直近30日同コース出走数"]
        n180 = result["直近180日同コース出走数"]
        r30 = result["直近30日同コース3連対率(%)"]
        r180 = result["直近180日同コース3連対率(%)"]
        if n30 >= 5 and n180 >= 5 and pd.notna(r30) and pd.notna(r180):
            gap = r30 - r180
            result["直近30日比較"] = (
                f"180日平均より高い（+{gap:.1f}pt）" if gap >= 5 else
                f"180日平均より低い（{gap:.1f}pt）" if gap <= -5 else
                "180日平均と同程度"
            )
            result["直近30日評価補正"] = round(max(0.99, min(1.01, 1 + gap / 100 * 0.01)), 3)
        elif n30:
            result["直近30日比較"] = "比較データ不足（各5走未満）"
        return result


    def get_player_venue_form(history, registration, venue, current_course):
        """選手の全国成績と今回会場・同コース成績を比較。"""
        result = {}
        player_rows = history[history["登録番号"].astype(str) == str(registration)].copy() if not history.empty and registration else pd.DataFrame()

        def summarize(subset, prefix):
            places = pd.to_numeric(subset["着順"], errors="coerce").dropna() if not subset.empty else pd.Series(dtype=float)
            count = len(places)
            result[prefix + "出走数"] = count
            result[prefix + "1着率(%)"] = round(float((places == 1).mean() * 100), 1) if count else np.nan
            result[prefix + "2連対率(%)"] = round(float((places <= 2).mean() * 100), 1) if count else np.nan
            result[prefix + "3連対率(%)"] = round(float((places <= 3).mean() * 100), 1) if count else np.nan

        summarize(player_rows, "全国")
        venue_rows = player_rows[player_rows["レース場"].astype(str) == str(venue)] if not player_rows.empty else pd.DataFrame()
        summarize(venue_rows, "当地")
        course_rows = venue_rows[
            pd.to_numeric(venue_rows["本番コース"], errors="coerce") == int(current_course)
        ] if not venue_rows.empty else pd.DataFrame()
        summarize(course_rows, "当地同コース")
        national_course = player_rows[
            pd.to_numeric(player_rows["本番コース"], errors="coerce") == int(current_course)
        ] if not player_rows.empty else pd.DataFrame()
        national_places = pd.to_numeric(national_course["着順"], errors="coerce").dropna() if not national_course.empty else pd.Series(dtype=float)
        local_rate = result["当地同コース3連対率(%)"]
        national_rate = float((national_places <= 3).mean() * 100) if len(national_places) else np.nan
        result["当地同コース比較"] = "比較データ不足（各5走未満）"
        result["当地評価補正"] = 1.0
        if len(course_rows) >= 5 and len(national_places) >= 5 and pd.notna(local_rate) and pd.notna(national_rate):
            gap = local_rate - national_rate
            result["当地同コース比較"] = (
                f"全国同コースより高い（+{gap:.1f}pt）" if gap >= 5 else
                f"全国同コースより低い（{gap:.1f}pt）" if gap <= -5 else
                "全国同コースと同程度"
            )
            result["当地評価補正"] = round(max(0.99, min(1.01, 1 + gap / 100 * 0.01)), 3)
        return result


    def get_player_frame_form(history, registration, current_frame, current_course):
        """選手の枠番別成績と今回枠番・進入コースの成績を集計。"""
        result = {}
        rows = history[history["登録番号"].astype(str) == str(registration)].copy() if not history.empty and registration else pd.DataFrame()
        if not rows.empty:
            rows["_着順"] = pd.to_numeric(rows["着順"], errors="coerce")
            rows["_枠番"] = pd.to_numeric(rows["枠番"], errors="coerce")
            rows["_進入"] = pd.to_numeric(rows["本番コース"], errors="coerce")
            rows = rows.dropna(subset=["_着順"])
        def rates(subset, prefix):
            places = subset["_着順"] if not subset.empty else pd.Series(dtype=float)
            count = len(places)
            result[prefix + "出走数"] = count
            result[prefix + "1着率(%)"] = round(float((places == 1).mean() * 100), 1) if count else np.nan
            result[prefix + "2連対率(%)"] = round(float((places <= 2).mean() * 100), 1) if count else np.nan
            result[prefix + "3連対率(%)"] = round(float((places <= 3).mean() * 100), 1) if count else np.nan
        frame_summaries = []
        for frame in range(1, 7):
            subset = rows[rows["_枠番"] == frame] if not rows.empty else pd.DataFrame()
            places = subset["_着順"] if not subset.empty else pd.Series(dtype=float)
            if len(places):
                frame_summaries.append(
                    f"{frame}枠:{len(places)}走・1着{(places == 1).mean()*100:.1f}%"
                    f"・2連対{(places <= 2).mean()*100:.1f}%・3連対{(places <= 3).mean()*100:.1f}%"
                )
            else:
                frame_summaries.append(f"{frame}枠:データなし")
        result["枠番別成績"] = " / ".join(frame_summaries)
        frame_rows = rows[rows["_枠番"] == int(current_frame)] if not rows.empty else pd.DataFrame()
        course_rows = rows[rows["_進入"] == int(current_course)] if not rows.empty else pd.DataFrame()
        rates(frame_rows, "今回枠番")
        rates(course_rows, "今回進入コース")
        result["枠番と進入の比較"] = "枠番と進入コースが同じ" if int(current_frame) == int(current_course) else "枠番と進入コースが異なる"
        result["枠番評価補正"] = 1.0
        frame_n, course_n = result["今回枠番出走数"], result["今回進入コース出走数"]
        frame_rate, course_rate = result["今回枠番3連対率(%)"], result["今回進入コース3連対率(%)"]
        if frame_n >= 5 and course_n >= 5 and pd.notna(frame_rate) and pd.notna(course_rate):
            gap = frame_rate - course_rate
            result["枠番評価補正"] = round(max(0.99, min(1.01, 1 + gap / 100 * 0.01)), 3)
            result["枠番と進入の比較"] += f"｜枠番成績は進入コース成績より{gap:+.1f}pt"
        else:
            result["枠番と進入の比較"] += "｜比較データ不足（各5走未満）"
        return result


    def get_player_course_start_form(history, registration, current_course, venue):
        """選手のコース別STと今回会場の同コース平均を比較。"""
        empty = {"コース別スタート成績": "データなし", "今回コースST出走数": 0, "今回コース平均ST": np.nan, "今回コース平均ST順位": np.nan, "今回コースSTばらつき": np.nan, "今回コースST順位ばらつき": np.nan, "今回コースST上位3位率(%)": np.nan, "今回コースF回数": 0, "直近30日F回数": 0, "今回コース直近30日F回数": 0, "スタート事故リスク": "データ不足", "今回コースST安定度": "データ不足", "今回会場同コース平均ST": np.nan, "今回コースST評価": "データ不足", "コース別ST評価補正": 1.0}
        if history.empty or not registration:
            return empty
        rows = history[history["登録番号"].astype(str) == str(registration)].copy()
        if rows.empty:
            return empty
        rows["_進入"] = pd.to_numeric(rows["本番コース"], errors="coerce")
        rows["_ST"] = pd.to_numeric(rows["ST"], errors="coerce")
        rows["_順位"] = pd.to_numeric(rows["ST順位"], errors="coerce")
        all_course_rows = rows.copy()
        rows = rows[rows["_ST"] >= 0]
        summaries = []
        for course_no in range(1, 7):
            subset = rows[rows["_進入"] == course_no]
            st_values = subset["_ST"].dropna()
            rank_values = subset["_順位"].dropna()
            if len(st_values):
                avg_st = float(st_values.mean())
                avg_rank = float(rank_values.mean()) if len(rank_values) else np.nan
                spread = float(st_values.std()) if len(st_values) >= 2 else np.nan
                part = f"{course_no}コース:{len(st_values)}走・平均ST{avg_st:.3f}"
                if pd.notna(avg_rank): part += f"・平均順位{avg_rank:.2f}"
                if pd.notna(spread): part += f"・ばらつき{spread:.3f}"
                if len(rank_values) >= 5:
                    rank_spread = float(rank_values.std())
                    top3_rate = float((rank_values <= 3).mean() * 100)
                    part += f"・上位3位率{top3_rate:.0f}%・順位ばらつき{rank_spread:.2f}"
                summaries.append(part)
            else:
                summaries.append(f"{course_no}コース:データなし")
        result = dict(empty)
        risk_adjustment = 1.0
        stability_adjustment = 1.0
        speed_adjustment = 1.0
        result["コース別スタート成績"] = " / ".join(summaries)
        current_all = all_course_rows[all_course_rows["_進入"] == int(current_course)]
        result["今回コースF回数"] = int((current_all["_ST"] < 0).sum())
        dated = all_course_rows.copy()
        dated["_日付"] = pd.to_datetime(dated["日付"], errors="coerce")
        valid_dates = dated["_日付"].dropna()
        if len(valid_dates):
            recent_start = valid_dates.max() - pd.Timedelta(days=29)
            recent_rows = dated[dated["_日付"] >= recent_start]
            recent_f = recent_rows[recent_rows["_ST"] < 0]
            result["直近30日F回数"] = int(len(recent_f))
            result["今回コース直近30日F回数"] = int((recent_f["_進入"] == int(current_course)).sum())
        total_course_starts = len(current_all)
        course_f_count = result["今回コースF回数"]
        recent_f_count = result["直近30日F回数"]
        if total_course_starts >= 5:
            if course_f_count >= 2 or recent_f_count >= 2:
                result["スタート事故リスク"] = "高め"
                risk_adjustment = 0.99
            elif course_f_count >= 1 or recent_f_count >= 1:
                result["スタート事故リスク"] = "注意"
                risk_adjustment = 0.995
            else:
                result["スタート事故リスク"] = "低め"
        current = rows[rows["_進入"] == int(current_course)]
        current_st = current["_ST"].dropna()
        current_rank = current["_順位"].dropna()
        result["今回コースST出走数"] = len(current_st)
        if len(current_st):
            result["今回コース平均ST"] = round(float(current_st.mean()), 3)
            result["今回コースSTばらつき"] = round(float(current_st.std()), 3) if len(current_st) >= 2 else np.nan
        if len(current_rank): result["今回コース平均ST順位"] = round(float(current_rank.mean()), 2)
        if len(current_rank) >= 2:
            result["今回コースST順位ばらつき"] = round(float(current_rank.std()), 2)
        if len(current_rank) >= 5:
            top3_rate = float((current_rank <= 3).mean() * 100)
            result["今回コースST上位3位率(%)"] = round(top3_rate, 1)
            rank_spread = num(result["今回コースST順位ばらつき"], 99)
            st_spread = num(result["今回コースSTばらつき"], 99)
            if rank_spread <= 1.5 and top3_rate >= 50 and st_spread <= 0.035:
                result["今回コースST安定度"] = "安定"
                stability_adjustment = 1.005
            elif rank_spread >= 2.0 or top3_rate < 35 or st_spread >= 0.055:
                result["今回コースST安定度"] = "ばらつきあり"
                stability_adjustment = 0.99
            else:
                result["今回コースST安定度"] = "標準"
        elif len(current_rank) >= 3:
            result["今回コースST安定度"] = "参考（順位データ少）"
        venue_rows = history[(history["レース場"].astype(str) == str(venue)) & (pd.to_numeric(history["本番コース"], errors="coerce") == int(current_course))].copy()
        venue_st = pd.to_numeric(venue_rows["ST"], errors="coerce")
        venue_st = venue_st[venue_st >= 0].dropna()
        if len(venue_st) >= 10:
            venue_avg = float(venue_st.mean())
            result["今回会場同コース平均ST"] = round(venue_avg, 3)
            if len(current_st) >= 5:
                gap = float(current_st.mean()) - venue_avg
                result["今回コースST評価"] = "会場平均より早い" if gap <= -0.01 else ("会場平均より遅い" if gap >= 0.01 else "会場平均並み")
                speed_factor = max(0.995, min(1.005, 1 - gap * 0.08))
                speed_adjustment = speed_factor
        elif len(current_st) >= 5:
            result["今回コースST評価"] = "選手STは取得・会場比較データ不足"
        if len(current_st) < 5:
            result["今回コースST評価"] = "出走数不足（5走未満）"
        result["コース別ST評価補正"] = round(max(0.99, min(1.01, risk_adjustment * stability_adjustment * speed_adjustment)), 3)
        return result

    def get_player_course_recent_form(history, registration, current_course):
        """今回進入コースに限定した直近5走と前5走の成績比較。"""
        result = {"今回コース直近5走数": 0, "今回コース直近5走3連対率(%)": np.nan, "今回コース前5走3連対率(%)": np.nan, "今回コース直近傾向": "データ不足", "今回コース直近5走平均ST": np.nan, "今回コース直近5走F回数": 0, "今回コース近況補正": 1.0}
        if history.empty or not registration:
            return result
        rows = history[history["登録番号"].astype(str) == str(registration)].copy()
        rows["_進入"] = pd.to_numeric(rows["本番コース"], errors="coerce")
        rows = rows[rows["_進入"] == int(current_course)].copy()
        if rows.empty:
            return result
        rows["_日付順"] = pd.to_datetime(rows["日付"], errors="coerce")
        rows = rows.sort_values(["_日付順", "レース", "場番号"], ascending=[False, False, True])
        latest = rows.head(5)
        result["今回コース直近5走数"] = len(latest)
        st_values = pd.to_numeric(latest["ST"], errors="coerce")
        result["今回コース直近5走F回数"] = int((st_values < 0).sum())
        valid_st = st_values[st_values >= 0].dropna()
        if len(valid_st):
            result["今回コース直近5走平均ST"] = round(float(valid_st.mean()), 3)
        if len(latest) >= 5:
            places = pd.to_numeric(latest["着順"], errors="coerce")
            latest_rate = float((places <= 3).mean() * 100)
            result["今回コース直近5走3連対率(%)"] = round(latest_rate, 1)
            if len(rows) >= 10:
                previous = rows.iloc[5:10]
                previous_places = pd.to_numeric(previous["着順"], errors="coerce")
                previous_rate = float((previous_places <= 3).mean() * 100)
                result["今回コース前5走3連対率(%)"] = round(previous_rate, 1)
                diff = latest_rate - previous_rate
                result["今回コース直近傾向"] = "上向き" if diff >= 20 else ("下向き" if diff <= -20 else "横ばい")
                result["今回コース近況補正"] = round(max(0.99, min(1.01, 1 + diff * 0.0002)), 3)
            else:
                result["今回コース直近傾向"] = "比較データ不足"
        return result

    def predict_race(race_df, player_stats, venue_course_stats, venue_stats, venue_technique_stats, condition_technique_stats, wind_direction_stats, followup_stats, history, model):
        race = race_df.copy().sort_values("枠番").reset_index(drop=True)
        X = race.reindex(columns=FEATURES).replace([np.inf, -np.inf], np.nan)
        model_probs = None
        if model is not None:
            raw = model.predict_proba(X)
            model_probs = []
            for row in raw:
                probs = {int(label): float(prob) for label, prob in zip(model.classes_, row)}
                model_probs.append([probs.get(1, 0.0), probs.get(2, 0.0), probs.get(3, 0.0)])

        entries = []
        for index, racer in race.iterrows():
            entry = integer(racer["枠番"], 1)
            course = integer(racer["進入コース"], entry)
            registration = str(racer["登録番号"])
            player = pd.DataFrame()
            if not player_stats.empty:
                player = player_stats[
                    (player_stats["登録番号"].astype(str) == registration)
                    & (player_stats["本番コース"] == course)
                ]
            hist = player.iloc[0] if not player.empty else None
            recent = get_recent_form(history, registration, course)
            seasonal = get_player_season_form(history, registration, course)
            period_form = get_player_period_form(history, registration, course)
            venue_form = get_player_venue_form(history, registration, str(racer["レース場"]), course)
            frame_form = get_player_frame_form(history, registration, entry, course)
            course_start_form = get_player_course_start_form(history, registration, course, str(racer["レース場"]))
            course_recent_form = get_player_course_recent_form(history, registration, course)
            recent_avg_st = num(recent.get("直近10走平均ST"))
            baseline_avg_st = num(hist.get("平均ST")) if hist is not None else np.nan
            if pd.notna(recent_avg_st) and pd.notna(baseline_avg_st):
                if recent_avg_st <= baseline_avg_st - 0.015:
                    recent["直近ST比較"] = "普段より速い"
                elif recent_avg_st >= baseline_avg_st + 0.015:
                    recent["直近ST比較"] = "普段より遅い"
                else:
                    recent["直近ST比較"] = "普段と同程度"

            if model_probs is not None:
                p1, p2, p3 = model_probs[index]
            else:
                p1 = (
                    minmax(racer["全国勝率"], race["全国勝率"]) * 0.19
                    + minmax(racer["当地勝率"], race["当地勝率"]) * 0.11
                    + minmax(racer["モーター2連対率"], race["モーター2連対率"]) * 0.08
                    + minmax(racer["モーター3連対率"], race["モーター3連対率"]) * 0.06
                    + minmax(racer["ボート2連対率"], race["ボート2連対率"]) * 0.04
                    + minmax(racer["ボート3連対率"], race["ボート3連対率"]) * 0.02
                    + minmax(racer["展示タイム"], race["展示タイム"], False) * 0.18
                    + minmax(racer["展示ST"], race["展示ST"], False) * 0.12
                    + (num(hist["1着率(%)"], 50) if hist is not None else 50) * 0.12
                    + ({1: 85, 2: 65, 3: 60, 4: 56, 5: 52, 6: 48}.get(course, 50)) * 0.08
                ) / 100
                p2 = min(0.9, max(0.02, 0.15 + p1 * 0.55))
                p3 = min(0.9, max(0.02, 0.22 + p1 * 0.35))

            # スタート力：展示ST・過去平均ST・平均ST順位・STのばらつきを反映
            # 有効データが少ない場合は補正を弱める。
            st_factor = 1.0
            exhibition_st_gap = np.nan
            exhibition_st_form = "比較データ不足"
            if pd.notna(racer["展示ST"]) and hist is not None and num(hist.get("ST有効回数"), 0) >= 5 and pd.notna(num(hist.get("平均ST"))):
                exhibition_st_gap = round(float(racer["展示ST"]) - num(hist.get("平均ST")), 3)
                if exhibition_st_gap <= -0.015:
                    exhibition_st_form = "過去平均よりかなり早い"
                elif exhibition_st_gap < -0.005:
                    exhibition_st_form = "過去平均より早い"
                elif exhibition_st_gap >= 0.015:
                    exhibition_st_form = "過去平均よりかなり遅い"
                elif exhibition_st_gap > 0.005:
                    exhibition_st_form = "過去平均より遅い"
                else:
                    exhibition_st_form = "過去平均並み"
                # 展示STが本人の同コース平均より早い/遅いかを小さく反映。
                st_factor *= max(0.99, min(1.01, 1 - exhibition_st_gap * 0.12))
            if pd.notna(racer["展示ST"]):
                st_factor *= max(0.94, min(1.06, 1 + (0.14 - racer["展示ST"]) * 0.22))
            if hist is not None:
                st_count = num(hist.get("ST有効回数"), 0)
                if st_count >= 3:
                    avg_st = num(hist.get("平均ST"))
                    avg_rank = num(hist.get("平均ST順位"))
                    st_spread = num(hist.get("STばらつき"))
                    if pd.notna(avg_st):
                        st_factor *= max(0.95, min(1.05, 1 + (0.16 - avg_st) * 0.18))
                    if pd.notna(avg_rank):
                        st_factor *= max(0.95, min(1.05, 1 + (3.5 - avg_rank) * 0.018))
                    if pd.notna(st_spread):
                        # ばらつきが小さいほど安定。極端な補正は避ける。
                        st_factor *= max(0.97, min(1.02, 1.02 - st_spread * 0.12))
            # 直近10走のスタート傾向を追加評価。Fや順位のばらつきも控えめに反映。
            recent_st = num(recent.get("直近10走平均ST"))
            recent_rank = num(recent.get("直近10走平均ST順位"))
            rank_spread_recent = num(recent.get("直近10走ST順位ばらつき"))
            recent_f_count = int(num(recent.get("直近10走F回数"), 0))
            recent_st_factor = 1.0
            if int(recent.get("直近10走ST有効数", 0)) >= 5:
                if pd.notna(recent_st):
                    if hist is not None and pd.notna(num(hist.get("平均ST"))):
                        # 同コースの過去平均より最近が早いかを比較。最大約2%の補正。
                        difference = num(hist.get("平均ST")) - recent_st
                        recent_st_factor *= max(0.98, min(1.02, 1 + difference * 0.5))
                    else:
                        recent_st_factor *= max(0.985, min(1.015, 1 + (0.16 - recent_st) * 0.12))
                if pd.notna(recent_rank):
                    recent_st_factor *= max(0.985, min(1.015, 1 + (3.5 - recent_rank) * 0.012))
                if pd.notna(rank_spread_recent):
                    # 順位の散らばりが大きい場合は安定性を少し下げる。
                    recent_st_factor *= max(0.985, min(1.005, 1.005 - max(0, rank_spread_recent - 1.2) * 0.008))
            if recent_f_count:
                recent_st_factor *= max(0.97, 1 - recent_f_count * 0.015)
            st_factor *= recent_st_factor

            p1 *= st_factor
            p2 *= 1 + (st_factor - 1) * 0.75
            p3 *= 1 + (st_factor - 1) * 0.50

            # 実際の進入コースを枠番より優先して評価する。
            # 前付けで内側へ入った艇は内コースの利点を、外へ回った艇は外コースの条件を反映。
            course = max(1, min(6, integer(course, entry)))
            course_factors = {
                1: (1.08, 1.05, 1.03),
                2: (1.03, 1.04, 1.03),
                3: (1.00, 1.02, 1.02),
                4: (0.98, 1.00, 1.01),
                5: (0.95, 0.98, 1.00),
                6: (0.92, 0.96, 0.98),
            }
            course_p1, course_p2, course_p3 = course_factors[course]
            p1 *= course_p1
            p2 *= course_p2
            p3 *= course_p3

            # 枠番と進入コースが違う場合は、進入変更として少しだけ評価を調整。
            # 進入コース側の有利不利は上のコース係数で反映済み。
            if course != entry:
                p1 *= 1.01 if course < entry else 0.99
                p2 *= 1.005 if course < entry else 0.995

            # 会場ごとの逃げ率・逃がし率を予想へ反映（対象数が少ない場合は使わない）
            venue_escape_rate = np.nan
            venue_let_escape_rate = np.nan
            if not venue_stats.empty:
                venue_row = venue_stats[venue_stats["レース場"] == racer["レース場"]]
                if not venue_row.empty:
                    venue_item = venue_row.iloc[0]
                    if num(venue_item.get("対象レース数"), 0) >= 20:
                        venue_escape_rate = num(venue_item.get("1コース逃げ率(%)"))
                    if num(venue_item.get("2コース逃がし対象数"), 0) >= 20:
                        venue_let_escape_rate = num(venue_item.get("2コース逃がし率(%)"))

            # 逃げ率が高い会場では1コースを少し加点
            if course == 1 and pd.notna(venue_escape_rate):
                factor = 1 + (venue_escape_rate - 50) * 0.0025
                p1 *= max(0.92, min(1.08, factor))

            # 逃がし率が高い会場では2コースの1着評価を少し抑える
            if course == 2 and pd.notna(venue_let_escape_rate):
                factor = 1 + (50 - venue_let_escape_rate) * 0.0025
                p1 *= max(0.92, min(1.08, factor))

            # 会場・コース別の決まり手傾向を小さく反映（勝ち数10未満は使わない）。
            venue_attack_factor = 1.0
            venue_attack_note = "会場決まり手データ不足"
            if not venue_technique_stats.empty and course in (2, 3, 4):
                venue_tech = venue_technique_stats[
                    (venue_technique_stats["レース場"] == racer["レース場"])
                    & (venue_technique_stats["本番コース"] == course)
                ]
                if not venue_tech.empty:
                    tech_row = venue_tech.iloc[0]
                    wins = num(tech_row.get("1着数"), 0)
                    if wins >= 10:
                        if course == 2:
                            rate = num(tech_row.get("差し率(%)"), np.nan)
                            label = "差し"
                        else:
                            rate = num(tech_row.get("まくり系率(%)"), np.nan)
                            label = "まくり・まくり差し"
                        if pd.notna(rate):
                            venue_attack_factor = max(0.97, min(1.03, 1 + (rate - 30) * 0.0015))
                            venue_attack_note = f"会場の{course}コース{label}率 {rate:.1f}%（1着{int(wins)}件）"
                            p1 *= venue_attack_factor

            # 現在の風・波条件に近い過去の決まり手傾向を参照。
            condition_factor = 1.0
            condition_note = "条件別データ不足"
            condition_rate = np.nan
            condition_count = 0
            if course in (1, 2, 3, 4) and not condition_technique_stats.empty:
                current_wind_band = wind_band(racer["風速"])
                current_wave_band = wave_band(racer["波高"])
                condition_rows = condition_technique_stats[
                    (condition_technique_stats["レース場"] == racer["レース場"])
                    & (condition_technique_stats["本番コース"] == course)
                    & (condition_technique_stats["風速帯"] == current_wind_band)
                    & (condition_technique_stats["波高帯"] == current_wave_band)
                ]
                if not condition_rows.empty:
                    condition_item = condition_rows.iloc[0]
                    condition_count = int(num(condition_item.get("条件内1着数"), 0))
                    label_map = {1: ("逃げ", "逃げ率(%)"), 2: ("差し", "差し率(%)"),
                                 3: ("まくり系", "まくり系率(%)"), 4: ("まくり系", "まくり系率(%)")}
                    label, rate_column = label_map[course]
                    if condition_count >= 8:
                        condition_rate = num(condition_item.get(rate_column), np.nan)
                        baseline_rows = venue_technique_stats[
                            (venue_technique_stats["レース場"] == racer["レース場"])
                            & (venue_technique_stats["本番コース"] == course)
                        ] if not venue_technique_stats.empty else pd.DataFrame()
                        baseline_rate = num(baseline_rows.iloc[0].get(rate_column), np.nan) if not baseline_rows.empty else np.nan
                        if pd.notna(condition_rate) and pd.notna(baseline_rate):
                            condition_factor = max(0.985, min(1.015, 1 + (condition_rate - baseline_rate) / 100 * 0.03))
                            p1 *= condition_factor
                            condition_note = (
                                f"{current_wind_band}・{current_wave_band}の{label}率 "
                                f"{condition_rate:.1f}%（条件内1着{condition_count}件）"
                            )
                        else:
                            condition_note = "比較用の会場基準データ不足"
                    else:
                        condition_note = f"条件内1着{condition_count}件のため補正なし"

            # 季節ごとの会場・コース別決まり手傾向。8件未満なら予想に反映しない。
            current_season = season_name(TODAY.month)
            season_factor = 1.0
            season_count = 0
            if course in (1, 2, 3, 4) and not season_technique_stats.empty:
                season_rows = season_technique_stats[
                    (season_technique_stats["レース場"] == racer["レース場"])
                    & (season_technique_stats["本番コース"] == course)
                    & (season_technique_stats["季節"] == current_season)
                ]
                if not season_rows.empty:
                    season_item = season_rows.iloc[0]
                    season_count = int(num(season_item.get("季節内1着数"), 0))
                    if season_count >= 8:
                        season_label, season_rate_column = {
                            1: ("逃げ", "逃げ率(%)"),
                            2: ("差し", "差し率(%)"),
                            3: ("まくり系", "まくり系率(%)"),
                            4: ("まくり系", "まくり系率(%)"),
                        }[course]
                        seasonal_rate = num(season_item.get(season_rate_column), np.nan)
                        overall_rows = venue_technique_stats[
                            (venue_technique_stats["レース場"] == racer["レース場"])
                            & (venue_technique_stats["本番コース"] == course)
                        ] if not venue_technique_stats.empty else pd.DataFrame()
                        overall_rate = (
                            num(overall_rows.iloc[0].get(season_rate_column), np.nan)
                            if not overall_rows.empty else np.nan
                        )
                        if pd.notna(seasonal_rate) and pd.notna(overall_rate):
                            season_factor = max(
                                0.99, min(1.01, 1 + (seasonal_rate - overall_rate) / 100 * 0.02)
                            )
                            p1 *= season_factor

            # 風向別の会場・コース成績を、十分なサンプルがある場合だけ控えめに反映。
            wind_direction_factor = 1.0
            wind_direction_note = "風向別データ不足"
            current_direction_band = wind_direction_band(racer.get("風向番号"))
            if current_direction_band != "不明" and current_direction_band != "無風" and not wind_direction_stats.empty:
                direction_rows = wind_direction_stats[
                    (wind_direction_stats["レース場"] == racer["レース場"])
                    & (wind_direction_stats["風向区分"] == current_direction_band)
                    & (wind_direction_stats["本番コース"] == course)
                ]
                baseline_rows = venue_course_stats[
                    (venue_course_stats["レース場"] == racer["レース場"])
                    & (venue_course_stats["本番コース"] == course)
                ] if not venue_course_stats.empty else pd.DataFrame()
                if not direction_rows.empty and not baseline_rows.empty:
                    direction_item = direction_rows.iloc[0]
                    direction_count = int(num(direction_item.get("条件内レース数"), 0))
                    direction_rate = num(direction_item.get("1着率(%)"), np.nan)
                    baseline_rate = num(baseline_rows.iloc[0].get("1着率(%)"), np.nan)
                    if direction_count >= 20 and pd.notna(direction_rate) and pd.notna(baseline_rate):
                        wind_direction_factor = max(0.99, min(1.01, 1 + (direction_rate - baseline_rate) / 100 * 0.02))
                        p1 *= wind_direction_factor
                        wind_direction_note = (
                            f"{current_direction_band}・コース{course}の1着率{direction_rate:.1f}%"
                            f"（条件内{direction_count}レース、通常{baseline_rate:.1f}%）"
                        )
                    else:
                        wind_direction_note = f"{current_direction_band}のデータ{direction_count}レース（20未満のため補正なし）"

            # 風速・波高による水面条件の補正。
            # 風向の補正は上の会場・コース別実績が20レース以上ある場合だけ行う。
            wind_speed = num(racer["風速"], 0)
            wave_height = num(racer["波高"], 0)
            roughness = max(0.0, wind_speed - 3.0) * 0.006 + max(0.0, wave_height - 2.0) * 0.008
            roughness = min(0.06, roughness)
            water_factor = 1.0
            if roughness > 0:
                if course == 1:
                    water_factor = 1.0 - roughness * 0.55
                elif course in (2, 3, 4):
                    water_factor = 1.0 + roughness * 0.18
                else:
                    water_factor = 1.0 + roughness * 0.10
                p1 *= water_factor
                p2 *= 1.0 + roughness * (0.12 if course >= 4 else 0.04)
                p3 *= 1.0 + roughness * (0.10 if course >= 4 else 0.04)

            # 会場・選手の同コース実績を少しだけ反映
            if not venue_course_stats.empty:
                vc = venue_course_stats[
                    (venue_course_stats["レース場"] == racer["レース場"])
                    & (venue_course_stats["本番コース"] == course)
                ]
                if not vc.empty:
                    venue_rate = num(vc.iloc[0]["1着率(%)"], 16.7)
                    p1 *= max(0.65, min(1.35, (venue_rate / 16.7) ** 0.18))
            if hist is not None:
                # 直近データは出走数に応じて重みを調整し、少数サンプルの偏りを抑える。
                recent_count = num(hist.get("出走数"), 0)
                recent_weight = min(0.15, max(0.0, recent_count * 0.025))
                p1 = p1 * (1 - recent_weight) + (num(hist["1着率(%)"], 16.7) / 100) * recent_weight
                p2 = p2 * (1 - recent_weight) + (num(hist["2連対率(%)"], 33.3) / 100) * recent_weight
                p3 = p3 * (1 - recent_weight) + (num(hist["3連対率(%)"], 50) / 100) * recent_weight

            # 直近10走の調子を控えめに反映（5走未満は予想補正に使わない）。
            recent_count = int(recent.get("直近10走数", 0))
            if recent_count >= 5:
                recent_weight = 0.08
                p1 = p1 * (1 - recent_weight) + (num(recent.get("直近10走1着率(%)"), 16.7) / 100) * recent_weight
                p2 = p2 * (1 - recent_weight) + (num(recent.get("直近10走2連対率(%)"), 33.3) / 100) * recent_weight
                p3 = p3 * (1 - recent_weight) + (num(recent.get("直近10走3連対率(%)"), 50.0) / 100) * recent_weight

            # 今季の同コース成績が5走以上ある場合だけ、3連対率を最大約1%反映。
            seasonal_count = int(seasonal.get("今季同コース出走数", 0))
            if seasonal_count >= 5 and pd.notna(num(seasonal.get("今季同コース3連対率(%)"))):
                seasonal_rate = num(seasonal.get("今季同コース3連対率(%)"))
                p3 = p3 * 0.99 + (seasonal_rate / 100) * 0.01

            # 選手のコース別実績を、同じ会場・同じコースの勝ち方傾向と比較する。
            technique_factor = 1.0
            preferred_share = np.nan
            venue_style_rate = np.nan
            style_gap = np.nan
            technique_label = "データ不足"
            course_record_count = num(hist.get("出走数"), 0) if hist is not None else 0
            total_wins = 0
            if hist is not None and course_record_count >= 3:
                if course == 1:
                    relevant = ["決まり手_逃げ"]
                    technique_label = "逃げ"
                    venue_style_column = "逃げ率(%)"
                elif course == 2:
                    relevant = ["決まり手_差し"]
                    technique_label = "差し"
                    venue_style_column = "差し率(%)"
                elif course in (3, 4):
                    relevant = ["決まり手_まくり", "決まり手_まくり差し"]
                    technique_label = "まくり・まくり差し"
                    venue_style_column = "まくり系率(%)"
                else:
                    relevant = ["決まり手_まくり", "決まり手_まくり差し", "決まり手_差し"]
                    technique_label = "まくり系・差し"
                    venue_style_column = None
                preferred_wins = sum(num(hist.get(key), 0) for key in relevant)
                total_wins = sum(
                    num(value, 0) for key, value in hist.items()
                    if str(key).startswith("決まり手_")
                )
                if total_wins >= 1:
                    preferred_share = preferred_wins / total_wins * 100
                    venue_row = venue_technique_stats[
                        (venue_technique_stats["レース場"] == racer["レース場"])
                        & (venue_technique_stats["本番コース"] == course)
                    ] if not venue_technique_stats.empty else pd.DataFrame()
                    if not venue_row.empty and num(venue_row.iloc[0].get("1着数"), 0) >= 10:
                        venue_item = venue_row.iloc[0]
                        if course in (5, 6):
                            venue_style_rate = num(venue_item.get("まくり系率(%)"), 0) + num(venue_item.get("差し率(%)"), 0)
                        elif venue_style_column:
                            venue_style_rate = num(venue_item.get(venue_style_column), np.nan)
                    # 会場平均との差で評価。少数データの影響を抑え、補正幅は最大約1%。
                    if pd.notna(venue_style_rate):
                        style_gap = preferred_share - venue_style_rate
                        technique_factor = max(0.99, min(1.01, 1 + style_gap / 100 * 0.02))
                    else:
                        technique_factor = max(0.99, min(1.01, 1 + (preferred_share / 100 - 0.35) * 0.02))
                    p1 *= technique_factor
                    if course_record_count < 8 or total_wins < 2:
                        technique_label += "（参考）"
                else:
                    technique_label = "勝ち方データ不足"
            elif hist is not None:
                technique_label = "出走数不足（3走未満）"

            # 今季・今回コースの実績は5走以上ある場合だけ最大約1%反映。
            season_factor = num(seasonal.get("今季同コース評価補正"), 1.0)
            p1 *= season_factor
            p2 *= season_factor
            p3 *= season_factor

            # 直近30日同コース成績は、30日・180日とも5走以上ある場合だけ最大約1%反映。
            period_factor = num(period_form.get("直近30日評価補正"), 1.0)
            p1 *= period_factor
            p2 *= period_factor
            p3 *= period_factor
            venue_factor = num(venue_form.get("当地評価補正"), 1.0)
            p1 *= venue_factor
            p2 *= venue_factor
            p3 *= venue_factor
            frame_factor = num(frame_form.get("枠番評価補正"), 1.0)
            p1 *= frame_factor
            p2 *= frame_factor
            p3 *= frame_factor
            start_course_factor = num(course_start_form.get("コース別ST評価補正"), 1.0)
            p1 *= start_course_factor
            p2 *= start_course_factor
            p3 *= start_course_factor
            course_recent_factor = num(course_recent_form.get("今回コース近況補正"), 1.0)
            p1 *= course_recent_factor
            p2 *= course_recent_factor
            p3 *= course_recent_factor

            f_count = num(racer["F回数"], 0)
            p1 *= max(0.78, 1 - f_count * 0.025)
            p2 *= max(0.82, 1 - f_count * 0.018)
            p3 *= max(0.85, 1 - f_count * 0.012)
            entries.append({
                "枠番": entry, "進入コース": course, "選手名": racer["選手名"],
                "1着評価": max(0.001, p1), "2着評価": max(0.001, p2), "3着評価": max(0.001, p3),
                "展示タイム": racer["展示タイム"], "展示ST": racer["展示ST"],
                "展示STと過去同コース平均の差": exhibition_st_gap,
                "展示ST本人比較": exhibition_st_form,
                "全国勝率": racer["全国勝率"], "当地勝率": racer["当地勝率"],
                "モーター2連対率": racer["モーター2連対率"],
                "モーター3連対率": racer["モーター3連対率"],
                "ボート2連対率": racer["ボート2連対率"],
                "ボート3連対率": racer["ボート3連対率"],
                "直近同コース出走数": int(num(hist.get("出走数"), 0)) if hist is not None else 0,
                "直近同コース1着率(%)": num(hist.get("1着率(%)")) if hist is not None else np.nan,
                "直近同コース2連対率(%)": num(hist.get("2連対率(%)")) if hist is not None else np.nan,
                "直近同コース3連対率(%)": num(hist.get("3連対率(%)")) if hist is not None else np.nan,
                "得意な展開": technique_label,
                **seasonal,
                **period_form,
                **venue_form,
                **frame_form,
                **course_start_form,
                **course_recent_form,
                "得意展開の勝ち方割合(%)": round(preferred_share, 1) if pd.notna(preferred_share) else np.nan,
                "会場同コース勝ち方割合(%)": round(venue_style_rate, 1) if pd.notna(venue_style_rate) else np.nan,
                "選手と会場の差(ポイント)": round(style_gap, 1) if pd.notna(style_gap) else np.nan,
                "得意展開評価補正": round(technique_factor, 3),
                "今回コース出走数": int(course_record_count),
                "今回コース勝利数": int(total_wins),
                "過去同コース出走数": int(hist["出走数"]) if hist is not None else 0,
                "過去同コース1着率(%)": num(hist["1着率(%)"]) if hist is not None else np.nan,
                "過去同コース2連対率(%)": num(hist["2連対率(%)"]) if hist is not None else np.nan,
                "過去同コース3連対率(%)": num(hist["3連対率(%)"]) if hist is not None else np.nan,
                "過去同コース平均ST": num(hist["平均ST"]) if hist is not None else np.nan,
                "過去同コース平均ST順位": num(hist["平均ST順位"]) if hist is not None else np.nan,
                "過去同コースSTばらつき": num(hist.get("STばらつき")) if hist is not None else np.nan,
                "過去同コース逃げ勝利数": int(num(hist.get("決まり手_逃げ"), 0)) if hist is not None else 0,
                "過去同コース差し勝利数": int(num(hist.get("決まり手_差し"), 0)) if hist is not None else 0,
                "過去同コースまくり勝利数": int(num(hist.get("決まり手_まくり"), 0)) if hist is not None else 0,
                "過去同コースまくり差し勝利数": int(num(hist.get("決まり手_まくり差し"), 0)) if hist is not None else 0,
                "ST有効回数": int(num(hist.get("ST有効回数"), 0)) if hist is not None else 0,
                "スタート評価補正": round(st_factor, 3),
                "決まり手評価補正": round(technique_factor, 3),
                **recent,
                "風速": racer["風速"], "風向": racer["風向"], "風向番号": racer.get("風向番号", np.nan),
                "風向区分": current_direction_band, "風向別コース補正": round(wind_direction_factor, 3),
                "風向別コースメモ": wind_direction_note,
                "波高": racer["波高"], "気温": racer.get("気温", np.nan), "水温": racer.get("水温", np.nan),
                "水面条件補正": round(water_factor, 3),
                "会場1コース逃げ率(%)": venue_escape_rate,
                "会場2コース逃がし率(%)": venue_let_escape_rate,
                "会場決まり手補正": round(venue_attack_factor, 3),
                "会場決まり手メモ": venue_attack_note,
                "条件別決まり手補正": round(condition_factor, 3),
                "条件別決まり手メモ": condition_note,
                "条件別勝ち方割合(%)": round(condition_rate, 1) if pd.notna(condition_rate) else np.nan,
                "条件内1着数": condition_count,
                "F回数": racer["F回数"], "L回数": racer["L回数"],
                "チルト": racer["チルト"], "交換部品": racer["交換部品"],
            })

        scores = pd.DataFrame(entries)
        required_score_columns = ["枠番", "1着評価", "2着評価", "3着評価"]
        missing_score_columns = [column for column in required_score_columns if column not in scores.columns]
        if missing_score_columns:
            raise ValueError("選手評価の計算に必要な項目が不足しているよ：" + "・".join(missing_score_columns))
        if len(scores) != 6:
            raise ValueError(f"選手評価が6艇分そろっていないよ（現在{len(scores)}艇）")
        frame_values = pd.to_numeric(scores["枠番"], errors="coerce")
        if frame_values.isna().any() or sorted(frame_values.astype(int).tolist()) != [1, 2, 3, 4, 5, 6]:
            raise ValueError("選手評価の枠番が1〜6でそろっていない、または重複しているよ")
        for column in ["1着評価", "2着評価", "3着評価"]:
            values = pd.to_numeric(scores[column], errors="coerce")
            numeric_values = values.to_numpy(dtype=float)
            if values.isna().any() or not np.isfinite(numeric_values).all() or (numeric_values < 0).any():
                raise ValueError(f"{column}に欠損・計算不能・マイナス値があるため予想を停止したよ")
        scores["評価スコア"] = (
            scores["1着評価"] * 0.55 + scores["2着評価"] * 0.30 + scores["3着評価"] * 0.15
        )
        total_values = pd.to_numeric(scores["評価スコア"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(total_values).all() or (total_values < 0).any():
            raise ValueError("総合評価に計算不能またはマイナス値があるため予想を停止したよ")
        scores = scores.sort_values("評価スコア", ascending=False).reset_index(drop=True)
        scores["順位"] = np.arange(1, len(scores) + 1)

        # 各艇ごとに参照可能な主要データのそろい具合を表示する。
        def boat_data_coverage(row):
            checks = [
                pd.notna(row.get("展示タイム")) and pd.notna(row.get("展示ST")),
                pd.notna(row.get("全国勝率")) and pd.notna(row.get("当地勝率")),
                pd.notna(row.get("モーター2連対率")),
                num(row.get("過去同コース出走数"), 0) >= 3,
                num(row.get("今回コース直近5走数"), 0) >= 5,
                num(row.get("ST有効回数"), 0) >= 5,
            ]
            count = sum(bool(value) for value in checks)
            score = round(count / len(checks) * 100)
            label = "充実" if score >= 83 else ("標準" if score >= 50 else "不足あり")
            return pd.Series({"艇別データ充実度": f"{label}（{score}点）", "艇別データ項目数": f"{count}/6"})

        coverage_by_boat = scores.apply(boat_data_coverage, axis=1)
        scores = pd.concat([scores, coverage_by_boat], axis=1)

        # 各艇の注意材料を一覧化。予想スコアそのものには追加補正しない。
        def summarize_boat_risks(row):
            risks = []
            if pd.isna(row.get("展示タイム")) or pd.isna(row.get("展示ST")):
                risks.append("展示データ不足")
            if num(row.get("過去同コース出走数"), 0) < 3:
                risks.append("同コース実績不足")
            f_risk_label = str(row.get("スタート事故リスク", ""))
            course_f_count = num(row.get("今回コースF回数"), 0)
            recent_f_count = num(row.get("直近30日F回数"), 0)
            if f_risk_label in ["注意", "高め", "高い", "要注意", "高リスク"] or course_f_count >= 2 or recent_f_count >= 2:
                risks.append("Fリスク")
            if str(row.get("今回コースST安定度", "")) in ["不安定", "ばらつき大"]:
                risks.append("ST不安定")
            if num(row.get("今回コース直近5走数"), 0) < 5:
                risks.append("近況データ少")
            if integer(row.get("枠番"), 0) != integer(row.get("進入コース"), 0):
                risks.append("進入変更")
            return "・".join(risks) if risks else "目立つ注意材料なし"

        scores["注意材料"] = scores.apply(summarize_boat_risks, axis=1)
        def risk_level(row):
            items = str(row.get("注意材料", ""))
            label = str(row.get("スタート事故リスク", ""))
            if label in ["高め", "高い", "高リスク"] or items.count("・") >= 2:
                return "高"
            return "中" if items != "目立つ注意材料なし" else "低"

        scores["注意レベル"] = scores.apply(risk_level, axis=1)

        by_lane = {int(row["枠番"]): row for _, row in scores.iterrows()}
        combos = []
        venue_name = str(race.iloc[0]["レース場"])
        # 1着コースごとの2・3着コース傾向を買い目の組み合わせに反映。
        followup_lookup = {}
        if not followup_stats.empty:
            venue_follow = followup_stats[followup_stats["レース場"] == venue_name]
            for _, item in venue_follow.iterrows():
                followup_lookup[(int(item["1着コース"]), int(item["次着コース"]))] = item
        for combo in itertools.permutations(by_lane.keys(), 3):
            first_course = int(by_lane[combo[0]]["進入コース"])
            second_course = int(by_lane[combo[1]]["進入コース"])
            third_course = int(by_lane[combo[2]]["進入コース"])
            raw = (
                by_lane[combo[0]]["1着評価"]
                * by_lane[combo[1]]["2着評価"]
                * by_lane[combo[2]]["3着評価"]
            )
            # 対象レースが少ない場合は使わず、補正は最大±12%に制限。
            first_samples = 0
            second_item = followup_lookup.get((first_course, second_course))
            third_item = followup_lookup.get((first_course, third_course))
            if second_item is not None:
                first_samples = int(second_item["対象レース数"])
            if first_samples >= 20 and second_item is not None:
                second_rate = float(second_item["2着率(%)"])
                raw *= max(0.88, min(1.12, 1 + (second_rate - 16.7) * 0.012))
            if third_item is not None and int(third_item["対象レース数"]) >= 20:
                third_rate = float(third_item["3着率(%)"])
                raw *= max(0.88, min(1.12, 1 + (third_rate - 16.7) * 0.012))
            combos.append((combo, float(raw)))
        total = sum(value for _, value in combos) or 1.0
        combos = [(combo, value / total * 100) for combo, value in combos]
        combos.sort(key=lambda item: item[1], reverse=True)
        main = combos[:8]
        main_combo_set = {tuple(item[0]) for item in main}
        top_first = int(scores.iloc[0]["枠番"])

        # 穴候補は本線との重複を除外し、1着艇が偏らないように選ぶ。
        non_main = [
            item for item in combos
            if tuple(item[0]) not in main_combo_set
        ]
        upset_pool = [item for item in non_main if int(item[0][0]) != top_first]
        # まず1着艇ごとに上位候補を1点ずつ採用し、展開の幅を確保。
        upset = []
        used_first_boats = set()
        for item in upset_pool:
            first_boat = int(item[0][0])
            if first_boat not in used_first_boats:
                upset.append(item)
                used_first_boats.add(first_boat)
            if len(upset) >= 5:
                break
        # 5艇に満たない場合は、重複しない候補を評価順で補充。
        if len(upset) < 5:
            selected_combos = {tuple(item[0]) for item in upset}
            for item in upset_pool:
                if tuple(item[0]) not in selected_combos:
                    upset.append(item)
                    selected_combos.add(tuple(item[0]))
                if len(upset) >= 5:
                    break
        # 非1号艇の候補だけで5点に届かない場合も、本線と重複しない候補から補う。
        if len(upset) < 5:
            selected_combos = {tuple(item[0]) for item in upset}
            for item in non_main:
                if tuple(item[0]) not in selected_combos:
                    upset.append(item)
                    selected_combos.add(tuple(item[0]))
                if len(upset) >= 5:
                    break

        # 買い目ごとの根拠を、実際に使った選手評価と会場別の組み合わせ傾向から作成。
        combo_reasons = {}
        combo_strengths = {}
        combo_risks = {}
        role_columns = {1: "1着評価", 2: "2着評価", 3: "3着評価"}
        for combo, probability in combos:
            reason_parts = []
            strength_parts = []
            risk_parts = []
            for position, boat_no in enumerate(combo, 1):
                item = by_lane[boat_no]
                name = str(item["選手名"])
                role_col = role_columns[position]
                role_value = num(item.get(role_col), np.nan)
                role_median = num(scores[role_col].median(), np.nan)
                if pd.notna(role_value) and pd.notna(role_median):
                    if role_value >= role_median:
                        strength_parts.append(f"{boat_no}号艇 {name}の{position}着評価が出走艇の中央値以上")
                    else:
                        risk_parts.append(f"{boat_no}号艇 {name}の{position}着評価は中央値未満")
                recent_col = {1: "直近同コース1着率(%)", 2: "直近同コース2連対率(%)", 3: "直近同コース3連対率(%)"}[position]
                recent_rate = num(item.get(recent_col), np.nan)
                if position == 1:
                    reason_parts.append(f"{name}：1着評価 {role_value:.3f}")
                elif position == 2:
                    reason_parts.append(f"{name}：2着評価 {role_value:.3f}")
                else:
                    reason_parts.append(f"{name}：3着評価 {role_value:.3f}")
                if pd.notna(recent_rate):
                    reason_parts.append(f"同コース直近実績 {recent_rate:.1f}%")
                exhibition = num(item.get("展示タイム"), np.nan)
                exhibition_st = num(item.get("展示ST"), np.nan)
                motor_rate = num(item.get("モーター2連対率"), np.nan)
                f_count = num(item.get("F回数"), 0)
                if pd.notna(exhibition):
                    median_time = num(scores["展示タイム"].median(), np.nan)
                    if pd.notna(median_time):
                        if exhibition < median_time:
                            strength_parts.append(f"{boat_no}号艇 展示タイムが全体平均より速い")
                        elif exhibition > median_time:
                            risk_parts.append(f"{boat_no}号艇 展示タイムが全体平均より遅い")
                else:
                    risk_parts.append(f"{boat_no}号艇 展示タイム未取得")
                if pd.notna(exhibition_st):
                    median_st = num(scores["展示ST"].median(), np.nan)
                    if pd.notna(median_st):
                        if exhibition_st < median_st:
                            strength_parts.append(f"{boat_no}号艇 展示STが全体平均より早い")
                        elif exhibition_st > median_st:
                            risk_parts.append(f"{boat_no}号艇 展示STが全体平均より遅い")
                else:
                    risk_parts.append(f"{boat_no}号艇 展示ST未取得")
                if pd.notna(motor_rate):
                    median_motor = num(scores["モーター2連対率"].median(), np.nan)
                    if pd.notna(median_motor):
                        if motor_rate >= median_motor:
                            strength_parts.append(f"{boat_no}号艇 モーター2連対率が中央値以上")
                        else:
                            risk_parts.append(f"{boat_no}号艇 モーター2連対率が中央値未満")
                if f_count > 0:
                    risk_parts.append(f"{boat_no}号艇 F回数 {int(f_count)}回")
            first_course = int(by_lane[combo[0]]["進入コース"])
            second_course = int(by_lane[combo[1]]["進入コース"])
            third_course = int(by_lane[combo[2]]["進入コース"])
            second_item = followup_lookup.get((first_course, second_course))
            third_item = followup_lookup.get((first_course, third_course))
            if second_item is not None and int(second_item["対象レース数"]) >= 20:
                rate = float(second_item["2着率(%)"])
                reason_parts.append(f"{first_course}コース1着時の{second_course}コース2着率 {rate:.1f}%")
                if rate >= 16.7:
                    strength_parts.append(f"会場過去データで{second_course}コースの2着率が平均以上")
                else:
                    risk_parts.append(f"会場過去データで{second_course}コースの2着率が平均未満")
            if third_item is not None and int(third_item["対象レース数"]) >= 20:
                rate = float(third_item["3着率(%)"])
                reason_parts.append(f"{first_course}コース1着時の{third_course}コース3着率 {rate:.1f}%")
                if rate >= 16.7:
                    strength_parts.append(f"会場過去データで{third_course}コースの3着率が平均以上")
                else:
                    risk_parts.append(f"会場過去データで{third_course}コースの3着率が平均未満")
            label = "-".join(map(str, combo))
            combo_reasons[label] = "／".join(reason_parts)
            combo_strengths[label] = "／".join(strength_parts[:4]) or "目立つ強みは確認できず"
            combo_risks[label] = "／".join(risk_parts[:4]) or "今回確認できる大きな不安材料はなし"
        return scores, main, upset, combos, combo_reasons, combo_strengths, combo_risks


    # -------------------- データ取得 --------------------
    with st.sidebar:
        st.header("データ設定")
        history_days = st.selectbox(
            "過去データの期間", [30, 90, 180], index=2,
            format_func=lambda value: f"過去{value}日"
        )
        st.caption("初回の180日取得は時間がかかる場合があるよ。")
        if st.button("データを更新する", use_container_width=True):
            get_json.clear()
            get_history.clear()
            train_model.clear()
            st.rerun()

    with st.spinner("本日の出走表・展示・気象データを取得中..."):
        try:
            today_df = extract_today_rows()
        except Exception as error:
            today_df = pd.DataFrame()
            st.warning(f"本日の出走表の取得中に問題が起きたよ：{type(error).__name__}")

    if today_df.empty:
        st.warning("本日の出走表は取得できていないけど、取得できた過去データの分析画面は表示するよ。開催中のレース情報がAPIに公開されるまで、3連単予想は利用できないよ。")

    with st.spinner(f"過去{history_days}日分の結果を取得・集計中..."):
        try:
            history_df = get_history(history_days)
        except Exception as error:
            history_df = pd.DataFrame()
            st.warning(f"過去データの取得中に問題が起きたよ：{type(error).__name__}")

    try:
        player_stats = make_player_stats(history_df)
        venue_stats = make_venue_stats(history_df)
        venue_course_stats = make_venue_course_stats(history_df)
        after_escape_stats = make_after_escape_stats(history_df)
        followup_stats = make_followup_stats(history_df)
        technique_stats = make_technique_stats(history_df)
        venue_technique_stats = make_venue_technique_stats(history_df)
        condition_technique_stats = make_condition_technique_stats(history_df)
        condition_course_stats = make_condition_course_stats(history_df)
        wind_direction_stats = make_wind_direction_course_stats(history_df)
        season_technique_stats = make_season_technique_stats(history_df)
    except Exception as error:
        st.error(f"データ集計でエラーが発生したよ：{type(error).__name__}: {error}")
        player_stats = pd.DataFrame()
        venue_stats = pd.DataFrame()
        venue_course_stats = pd.DataFrame()
        after_escape_stats = pd.DataFrame()
        followup_stats = pd.DataFrame()
        technique_stats = pd.DataFrame()
        venue_technique_stats = pd.DataFrame()
        condition_technique_stats = pd.DataFrame()
        condition_course_stats = pd.DataFrame()
        wind_direction_stats = pd.DataFrame()
        season_technique_stats = pd.DataFrame()

    # 起動時の長時間停止を避けるため、初回表示では機械学習を実行せず、
    # 取得した選手・コース・モーター・展示データによる基本スコアで予想する。
    model = None
    model_message = "基本スコア方式（初回表示を優先）"

    unique_dates = sorted(history_df["日付"].dropna().astype(str).unique()) if not history_df.empty else []

    # -------------------- データ鮮度チェック --------------------
    st.subheader("🕒 データ鮮度チェック")
    checked_at = datetime.now(ZoneInfo("Asia/Tokyo"))
    st.caption(
        f"この画面での確認時刻：{checked_at.strftime('%Y-%m-%d %H:%M:%S')}（日本時間）"
        "｜APIの更新時刻そのものではなく、画面を確認した時刻だよ。"
    )
    freshness_cols = st.columns(3)
    with freshness_cols[0]:
        st.metric("本日の出走データ", f"{len(today_df):,}艇")
    with freshness_cols[1]:
        st.metric("過去結果データ", f"{len(unique_dates)}日分")
    with freshness_cols[2]:
        latest_history_date = unique_dates[-1] if unique_dates else "なし"
        st.metric("過去データの最新日", latest_history_date)

    if today_df.empty:
        st.warning("本日の出走データを取得できていないよ。開催情報がAPIに公開されているか確認してね。")
    else:
        st.success("本日の出走表データは取得できているよ。展示データはレースごとのチェックも確認してね。")

    if history_df.empty:
        st.warning("過去結果データが空だよ。選手・会場分析の精度を確認する前に、データ更新を試してね。")
    else:
        latest_date_value = pd.to_datetime(latest_history_date, errors="coerce")
        if pd.notna(latest_date_value):
            age_days = (TODAY - latest_date_value.date()).days
            if age_days <= 2:
                st.success(f"過去結果の最新日は今日から{age_days}日前。比較的新しいデータが取得できているよ。")
            elif age_days <= 5:
                st.warning(f"過去結果の最新日は今日から{age_days}日前。開催状況によっては通常の範囲だけど、日付を確認してね。")
            else:
                st.warning(f"過去結果の最新日は今日から{age_days}日前。データが古い可能性があるため、「データを更新する」を試してね。")
        st.caption(
            f"設定期間：過去{history_days}日｜実際に結果を取得できた日：{len(unique_dates)}日"
            "。開催のない日もあるため、設定日数と一致しないことだけで取得失敗とは判断できないよ。"
        )

    # 過去結果がレース単位で6艇・1〜6着にそろっているかを点検する。
    st.subheader("📋 過去結果データの整合性チェック")
    if history_df.empty or not {"レースID", "着順", "枠番"}.issubset(history_df.columns):
        st.warning("過去結果の整合性を確認できるデータが不足しているよ。")
    else:
        history_check = history_df.copy()
        history_check["着順チェック"] = pd.to_numeric(history_check["着順"], errors="coerce")
        history_check["枠番チェック"] = pd.to_numeric(history_check["枠番"], errors="coerce")
        if "本番コース" in history_check.columns:
            history_check["本番コースチェック"] = pd.to_numeric(history_check["本番コース"], errors="coerce")
        else:
            history_check["本番コースチェック"] = np.nan
        finish_values = history_check["着順チェック"]
        frame_values = history_check["枠番チェック"]
        course_values = history_check["本番コースチェック"]
        missing_items = int(
            finish_values.isna().sum() + frame_values.isna().sum() + course_values.isna().sum()
        )
        missing_race_ids = int(history_check["レースID"].isna().sum())
        invalid_finish_values = finish_values.notna() & (
            ~finish_values.between(1, 6) | (finish_values % 1 != 0)
        )
        invalid_frame_values = frame_values.notna() & (
            ~frame_values.between(1, 6) | (frame_values % 1 != 0)
        )
        invalid_course_values = course_values.notna() & (
            ~course_values.between(1, 6) | (course_values % 1 != 0)
        )
        out_of_range_items = int(
            invalid_finish_values.sum() + invalid_frame_values.sum() + invalid_course_values.sum()
        )
        # レースIDが日付・場番号・レース番号と一致しているか確認する。
        required_id_cols = {"日付", "場番号", "レース"}
        if required_id_cols.issubset(history_check.columns):
            expected_race_ids = (
                history_check["日付"].astype(str) + "-"
                + pd.to_numeric(history_check["場番号"], errors="coerce").astype("Int64").astype(str) + "-"
                + pd.to_numeric(history_check["レース"], errors="coerce").astype("Int64").astype(str)
            )
            race_id_mismatches = int(
                (history_check["レースID"].notna() & (history_check["レースID"].astype(str) != expected_race_ids)).sum()
            )
        else:
            race_id_mismatches = 0
        invalid_items = missing_items + out_of_range_items + missing_race_ids + race_id_mismatches
        invalid_row_mask = (
            finish_values.isna() | frame_values.isna() | course_values.isna()
            | invalid_finish_values | invalid_frame_values | invalid_course_values
            | history_check["レースID"].isna()
        )
        if required_id_cols.issubset(history_check.columns):
            invalid_row_mask = invalid_row_mask | (
                history_check["レースID"].notna()
                & (history_check["レースID"].astype(str) != expected_race_ids)
            )
        history_check["登録番号チェック"] = history_check["登録番号"].fillna("").astype(str).str.strip()
        history_check.loc[history_check["登録番号チェック"].isin(["", "nan", "None"]), "登録番号チェック"] = np.nan
        race_checks = history_check.groupby("レースID", dropna=False).agg(
            出走データ数=("着順チェック", "size"),
            着順種類数=("着順チェック", "nunique"),
            枠番種類数=("枠番チェック", "nunique"),
            本番コース種類数=("本番コースチェック", "nunique"),
            着順合計=("着順チェック", "sum"),
            登録番号種類数=("登録番号チェック", "nunique"),
        )
        malformed_mask = (
            (race_checks["出走データ数"] != 6)
            | (race_checks["着順種類数"] != 6)
            | (race_checks["枠番種類数"] != 6)
            | (race_checks["本番コース種類数"] != 6)
            | (race_checks["着順合計"] != 21)
            | (race_checks["登録番号種類数"] != 6)
        )
        malformed_races = int(malformed_mask.sum())
        racer_id_issues = int((history_check["登録番号チェック"].isna()).sum())
        duplicate_racer_rows = int((
            history_check["登録番号チェック"].notna()
            & history_check.duplicated(["レースID", "登録番号チェック"], keep=False)
        ).sum())
        duplicate_frame_rows = int((
            history_check["枠番チェック"].notna()
            & history_check.duplicated(["レースID", "枠番チェック"], keep=False)
        ).sum())
        duplicate_course_rows = int((
            history_check["本番コースチェック"].notna()
            & history_check.duplicated(["レースID", "本番コースチェック"], keep=False)
        ).sum())
        duplicate_finish_rows = int((
            history_check["着順チェック"].notna()
            & history_check.duplicated(["レースID", "着順チェック"], keep=False)
        ).sum())
        exact_duplicate_rows = int(history_check.duplicated(
            ["レースID", "登録番号チェック", "枠番チェック", "本番コースチェック", "着順チェック"],
            keep=False
        ).sum())
        duplicate_detail = (
            duplicate_racer_rows + duplicate_frame_rows
            + duplicate_course_rows + duplicate_finish_rows
        )
        duplicate_row_mask = (
            (
                history_check["登録番号チェック"].notna()
                & history_check.duplicated(["レースID", "登録番号チェック"], keep=False)
            )
            | (
                history_check["枠番チェック"].notna()
                & history_check.duplicated(["レースID", "枠番チェック"], keep=False)
            )
            | (
                history_check["本番コースチェック"].notna()
                & history_check.duplicated(["レースID", "本番コースチェック"], keep=False)
            )
            | (
                history_check["着順チェック"].notna()
                & history_check.duplicated(["レースID", "着順チェック"], keep=False)
            )
        )
        duplicate_races = int(history_check.loc[duplicate_row_mask, "レースID"].nunique())
        integrity_cols = st.columns(4)
        integrity_cols[0].metric("確認したレース数", f"{len(race_checks):,}")
        integrity_cols[1].metric("形式に問題のあるレース", f"{malformed_races:,}")
        integrity_cols[2].metric("重複があるレース", f"{duplicate_races:,}")
        integrity_cols[3].metric("不正な項目数", f"{invalid_items:,}")
        st.caption(
            f"内訳：着順・枠番・本番コースの欠損 {missing_items:,}項目｜"
            f"1〜6以外・小数値 {out_of_range_items:,}項目｜レースID欠損 {missing_race_ids:,}件｜"
            f"レースIDと日付・場・R番号の不一致 {race_id_mismatches:,}件｜"
            f"登録番号欠損 {racer_id_issues:,}件。"
        )
        st.caption(
            f"重複行の検出：登録番号 {duplicate_racer_rows:,}行｜枠番 {duplicate_frame_rows:,}行｜"
            f"本番コース {duplicate_course_rows:,}行｜着順 {duplicate_finish_rows:,}行｜"
            f"同一内容の重複行 {exact_duplicate_rows:,}行。"
            "同じレース内で同じ値や同一内容が複数回記録されていないかを確認しているよ。"
        )
        # 問題が見つかったレースを、確認しやすいよう最大20件だけ表示する。
        issue_race_mask = malformed_mask.copy()
        duplicate_race_ids = history_check.loc[duplicate_row_mask, "レースID"].dropna().astype(str).unique()
        invalid_race_ids = history_check.loc[invalid_row_mask, "レースID"].dropna().astype(str).unique()
        issue_race_ids = (
            set(race_checks.index[issue_race_mask].astype(str))
            | set(duplicate_race_ids)
            | set(invalid_race_ids)
        )
        if issue_race_ids:
            issue_detail = race_checks.loc[
                race_checks.index.astype(str).isin(issue_race_ids),
                ["出走データ数", "着順種類数", "枠番種類数", "本番コース種類数", "着順合計", "登録番号種類数"]
            ].copy()
            issue_detail.insert(0, "レースID", issue_detail.index.astype(str))
            issue_detail = issue_detail.head(20).reset_index(drop=True)
            # レースごとに、どの項目が問題なのかを日本語で表示する。
            issue_reasons = []
            for race_id in issue_detail["レースID"]:
                race_rows = history_check[history_check["レースID"].astype(str) == race_id]
                race_summary = race_checks.loc[race_checks.index.astype(str) == race_id].iloc[0]
                reasons = []
                if race_rows["着順チェック"].isna().any():
                    reasons.append("着順が欠損・数値化できない")
                if race_rows["枠番チェック"].isna().any():
                    reasons.append("枠番が欠損・数値化できない")
                if race_rows["本番コースチェック"].isna().any():
                    reasons.append("本番コースが欠損・数値化できない")
                if (
                    race_rows["着順チェック"].notna()
                    & (~race_rows["着順チェック"].between(1, 6) | (race_rows["着順チェック"] % 1 != 0))
                ).any():
                    reasons.append("着順が1〜6の整数ではない")
                if (
                    race_rows["枠番チェック"].notna()
                    & (~race_rows["枠番チェック"].between(1, 6) | (race_rows["枠番チェック"] % 1 != 0))
                ).any():
                    reasons.append("枠番が1〜6の整数ではない")
                if (
                    race_rows["本番コースチェック"].notna()
                    & (~race_rows["本番コースチェック"].between(1, 6) | (race_rows["本番コースチェック"] % 1 != 0))
                ).any():
                    reasons.append("本番コースが1〜6の整数ではない")
                if required_id_cols.issubset(history_check.columns):
                    if (
                        race_rows["レースID"].astype(str)
                        != expected_race_ids.loc[race_rows.index].astype(str)
                    ).any():
                        reasons.append("レースIDと日付・場・R番号が不一致")
                if race_summary["出走データ数"] != 6:
                    reasons.append("出走データ数が6艇ではない")
                if race_summary["着順種類数"] != 6 or race_summary["着順合計"] != 21:
                    reasons.append("着順の欠損・重複・合計異常")
                if race_summary["枠番種類数"] != 6:
                    reasons.append("枠番の欠損・重複")
                if race_summary["本番コース種類数"] != 6:
                    reasons.append("本番コースの欠損・重複")
                if race_summary["登録番号種類数"] != 6:
                    reasons.append("登録番号の欠損・重複")
                if race_rows["登録番号チェック"].notna().any() and race_rows.duplicated(["登録番号チェック"], keep=False).any():
                    reasons.append("同じ登録番号が複数")
                if race_rows["枠番チェック"].notna().any() and race_rows.duplicated(["枠番チェック"], keep=False).any():
                    reasons.append("同じ枠番が複数")
                if race_rows["本番コースチェック"].notna().any() and race_rows.duplicated(["本番コースチェック"], keep=False).any():
                    reasons.append("同じ本番コースが複数")
                if race_rows["着順チェック"].notna().any() and race_rows.duplicated(["着順チェック"], keep=False).any():
                    reasons.append("同じ着順が複数")
                issue_reasons.append("・".join(dict.fromkeys(reasons)) if reasons else "項目値・レースIDを要確認")
            issue_detail.insert(1, "確認ポイント", issue_reasons)
            with st.expander(f"🔎 問題が見つかったレースの詳細（最大20件・全{len(issue_race_ids):,}件）"):
                st.caption("レースごとに、どの項目が問題なのかを日本語で確認できるよ。")
                st.dataframe(issue_detail, use_container_width=True, hide_index=True)
                bad_history_rows = history_check.loc[
                    history_check["レースID"].astype(str).isin(issue_race_ids)
                ].copy()
                st.caption(f"該当レースの出走データ：{len(bad_history_rows):,}行")
                st.download_button(
                    "📥 問題のある過去結果をCSVでダウンロード",
                    data=bad_history_rows.to_csv(index=False).encode("utf-8-sig"),
                    file_name="過去結果_問題データ.csv",
                    mime="text/csv",
                    key="download_invalid_history_rows",
                    help="問題が見つかったレースの全出走データを保存できるよ。"
                )
        else:
            with st.expander("🔎 問題が見つかったレースの詳細"):
                st.success("問題が見つかったレースはないよ。")
        if malformed_races == 0 and invalid_items == 0:
            st.success("過去結果は6艇分・1〜6着の形式でそろっているよ。")
        else:
            st.warning("一部の過去結果に欠損や重複の可能性があるよ。該当データは分析結果に影響する場合があるよ。")

    st.info(
        "展示タイム・展示STは直前情報（preview）の値を使っているよ。"
        "データ取得キャッシュは10秒に短縮し、更新ボタンではキャッシュを消して取り直すよ。"
        "ただし、元API側の更新間隔・公開待ちはアプリ側では短縮できないため、公開直後でも反映に数分かかる場合があるよ。"
        "展示値が空欄なら、公式の展示情報を確認してから再更新してね。"
    )

    st.success(
        f"本日の出走データ：{len(today_df):,}艇｜過去結果：{len(history_df):,}艇分｜"
        f"過去データ日数：{len(unique_dates)}日"
    )
    st.caption(f"予想モデル：{model_message}")
    if unique_dates:
        st.caption(f"過去データ期間：{unique_dates[0]} ～ {unique_dates[-1]}")
    if not history_df.empty:
        unavailable_days = int(history_df.attrs.get("APIデータなし日数", 0))
        error_days = int(history_df.attrs.get("取得エラー日数", 0))
        st.caption(
            f"日別取得状況：APIデータなし {unavailable_days}日｜"
            f"取得中の例外 {error_days}日。APIデータなしには休催日などが含まれる可能性があるよ。"
        )

    tab_prediction, tab_players, tab_venues, tab_data = st.tabs(
        ["🚤 3連単予想", "選手分析", "会場・コース分析", "データ確認"]
    )

    with tab_prediction:
        if today_df.empty:
            st.info("本日のレース情報がまだ取得できていないよ。過去データの選手分析・会場分析・データ確認は、上のタブから見られるよ。")
        else:
            st.subheader("予想するレース")
            refresh_col, refresh_note_col = st.columns([1, 2])
            with refresh_col:
                if st.button("🔄 展示・出走データを最新に更新", use_container_width=True, key="refresh_today_exhibition_data"):
                    get_json.clear()
                    fetch_official_beforeinfo.clear()
                    fetch_official_trifecta_odds.clear()
                    st.session_state["today_data_refresh_requested_at"] = datetime.now(ZoneInfo("Asia/Tokyo"))
                    st.rerun()
            with refresh_note_col:
                st.caption("展示タイム・展示ST・進入コース・気象情報に加えて、公式3連単オッズのキャッシュも消去するよ。予想を作り直すと最新オッズを取り直すよ。過去データは再取得しないよ。")
            refreshed_at = st.session_state.get("today_data_refresh_requested_at")
            if refreshed_at is not None:
                st.caption(f"手動更新を実行済み：{refreshed_at.strftime('%H:%M:%S')}（日本時間）。API側に未公開の情報は、公開後に再更新してね。")
            race_options = (
                today_df[["場番号", "レース場", "レース"]]
                .drop_duplicates()
                .sort_values(["場番号", "レース"])
            )
            labels = [f"{row.レース場} {int(row.レース)}R" for row in race_options.itertuples()]
            selected_label = st.selectbox("レースを選択", labels)
            selected = race_options.iloc[labels.index(selected_label)]
            race_df = today_df[
                (today_df["場番号"] == selected["場番号"])
                & (today_df["レース"] == selected["レース"])
            ].sort_values("枠番").copy()

            official_preview = {"ok": False, "message": "未取得", "racers": {}, "start_by_course": {}, "weather": {}}
            if not race_df.empty:
                try:
                    race_date = str(race_df.iloc[0].get("日付", TODAY.isoformat()))
                    official_preview = fetch_official_beforeinfo(
                        race_date, int(selected["場番号"]), int(selected["レース"])
                    )
                    if official_preview.get("ok"):
                        for row_index, row in race_df.iterrows():
                            lane = integer(row.get("枠番"))
                            official_racer = official_preview.get("racers", {}).get(lane, {})
                            if pd.notna(official_racer.get("展示タイム", np.nan)):
                                race_df.at[row_index, "展示タイム"] = official_racer["展示タイム"]
                            course = integer(row.get("進入コース"), lane)
                            official_st = official_preview.get("start_by_course", {}).get(course)
                            if official_st is not None and pd.notna(official_st):
                                race_df.at[row_index, "展示ST"] = official_st
                        for weather_key in ["気温", "水温", "風速", "波高"]:
                            weather_value = official_preview.get("weather", {}).get(weather_key)
                            if weather_value is not None and pd.notna(weather_value):
                                race_df[weather_key] = weather_value
                        official_direction = official_preview.get("weather", {}).get("風向")
                        if official_direction:
                            reverse_directions = {label: code for code, label in WIND_DIRECTIONS.items()}
                            race_df["風向"] = official_direction
                            race_df["風向番号"] = reverse_directions.get(official_direction, np.nan)
                except Exception as exc:
                    official_preview["message"] = f"公式直前情報の取得エラー：{type(exc).__name__}"

            st.markdown(f"### {selected['レース場']} {int(selected['レース'])}R")
            st.caption(f"直前情報の取得状況：{official_preview.get('message', '未取得')}")
            if not race_df.empty:
                try:
                    official_odds_date = pd.to_datetime(race_df.iloc[0].get("日付")).strftime("%Y%m%d")
                    official_odds_venue = int(race_df.iloc[0].get("場番号"))
                    official_odds_race = int(race_df.iloc[0].get("レース"))
                    official_odds_url = (
                        "https://www.boatrace.jp/owpc/pc/race/odds3t"
                        f"?hd={official_odds_date}&jcd={official_odds_venue:02d}&rno={official_odds_race}"
                    )
                    st.link_button("🔗 公式サイトでこのレースの3連単オッズを確認", official_odds_url)
                except (TypeError, ValueError, OverflowError):
                    st.caption("公式オッズページのリンクを作成できなかったよ。")
                # 選択中レースの展示・進入データが何艇分そろっているかをひと目で確認する。
                time_count = int(race_df["展示タイム"].notna().sum())
                exhibition_st_count = int(race_df["展示ST"].notna().sum())
                course_count = int(race_df["進入コース"].notna().sum())
                metric_cols = st.columns(3)
                metric_cols[0].metric("展示タイム", f"{time_count}/6艇")
                metric_cols[1].metric("展示ST", f"{exhibition_st_count}/6艇")
                metric_cols[2].metric("進入コース", f"{course_count}/6艇")
                if time_count < 6 or exhibition_st_count < 6 or course_count < 6:
                    st.caption("未取得の項目があるよ。展示情報の公開後に更新ボタンで再取得してね。")
                else:
                    st.caption("展示タイム・展示ST・進入コースは6艇分そろっているよ。")
                first = race_df.iloc[0]
                wind_code = integer(first["風向番号"])
                wind_effect = "追い風寄り" if wind_code in range(3, 8) else (
                    "向かい風寄り" if wind_code in range(11, 16) else (
                        "無風" if wind_code == 17 else "横風寄り"
                    )
                )
                st.caption(
                    f"天候：{first['天候']}｜風向：{first['風向']}（{wind_effect}）｜"
                    f"風速：{first['風速']}m｜波高：{first['波高']}cm｜"
                    f"気温：{first['気温']}℃｜水温：{first['水温']}℃"
                )
                with st.expander("風向・気温・水温の取得元を確認"):
                    st.write({
                        "風向（元データ）": first.get("風向元データ"),
                        "風向（数値データ）": first.get("風向数値元データ"),
                        "気温（元データ）": first.get("気温元データ"),
                        "気温（数値データ）": first.get("気温数値元データ"),
                        "水温（元データ）": first.get("水温元データ"),
                        "水温（数値データ）": first.get("水温数値元データ"),
                    })
            show_cols = [
                "枠番", "進入コース", "選手名", "級別", "年齢", "全国勝率", "全国2連対率",
                "当地勝率", "当地2連対率", "モーター番号", "モーター2連対率",
                "ボート番号", "ボート2連対率", "平均ST", "展示タイム", "展示ST",
                "チルト", "F回数", "L回数", "プロペラ交換", "交換部品",
            ]
            st.dataframe(race_df[show_cols], use_container_width=True, hide_index=True)

            st.markdown("### 展示データ取得チェック")
            exhibition_check = race_df[["枠番", "選手名", "展示タイム", "展示ST"]].copy()
            exhibition_check["不足項目"] = exhibition_check.apply(
                lambda row: "、".join(
                    label for column, label in [
                        ("展示タイム", "展示タイム"),
                        ("展示ST", "展示ST"),
                    ]
                    if pd.isna(row[column])
                ),
                axis=1,
            )
            missing_exhibition = exhibition_check[exhibition_check["不足項目"] != ""].copy()
            if missing_exhibition.empty:
                st.success("6艇すべての展示タイム・展示STを取得できているよ。")
            else:
                missing_count = len(missing_exhibition)
                st.warning(
                    f"展示データ不足：{missing_count}艇で展示タイムまたは展示STが未取得。"
                    "不足データを確認してから予想してね。"
                )
                st.dataframe(
                    missing_exhibition[["枠番", "選手名", "不足項目"]],
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "未取得の項目は予想評価に反映できないよ。展示情報の公開前やAPI未反映の可能性があるため、"
                    "公式展示情報を確認して、更新後にもう一度予想してね。"
                )

            st.markdown("### 展示タイム・スタート比較")
            exhibition_compare = race_df[
                ["枠番", "選手名", "展示タイム", "展示ST", "平均ST"]
            ].copy()
            exhibition_compare["展示タイム順位"] = exhibition_compare["展示タイム"].rank(
                ascending=True, method="min"
            )
            exhibition_compare["展示ST順位"] = exhibition_compare["展示ST"].rank(
                ascending=True, method="min"
            )
            exhibition_compare["平均STとの差"] = (
                exhibition_compare["展示ST"] - exhibition_compare["平均ST"]
            )
            exhibition_compare = exhibition_compare.rename(columns={
                "展示タイム": "展示タイム(秒)",
                "展示ST": "展示ST(秒)",
                "平均ST": "選手平均ST(秒)",
            })
            exhibition_compare = exhibition_compare.sort_values(
                ["展示タイム順位", "展示ST順位", "枠番"],
                na_position="last",
            )
            st.dataframe(
                exhibition_compare.round(3),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "展示タイム・展示STは数値が小さいほど速いよ。順位は今回の6艇内での比較。"
                "平均STとの差がマイナスなら、今回の展示STは選手の平均より早い数値だよ。"
                "展示STは本番のスタートを保証するものではないよ。"
            )

            changes = race_df[race_df["枠番"] != race_df["進入コース"]]
            if not changes.empty:
                st.warning("前付け・進入変化あり：枠番ではなく、表示された進入コースを予想評価に使用するよ。")
                st.dataframe(changes[["枠番", "選手名", "進入コース"]], use_container_width=True, hide_index=True)
            else:
                st.caption("進入コースは枠番どおりとして評価。展示前後に進入が変わった場合は公式情報を確認してね。")
        
            venue = str(selected["レース場"])
            if not venue_stats.empty:
                v = venue_stats[venue_stats["レース場"] == venue]
                if not v.empty:
                    item = v.iloc[0]
                    st.info(
                        f"{venue}｜1コース逃げ率 {item['1コース逃げ率(%)']}%｜"
                        f"2コース逃がし率 {item['2コース逃がし率(%)']}%｜"
                        f"集計 {int(item['対象レース数'])}レース"
                    )
        
            # 予想前に、6艇・枠番・進入コースの整合性を確認する。
            frame_values = pd.to_numeric(race_df["枠番"], errors="coerce").dropna().astype(int).tolist()
            course_values = pd.to_numeric(race_df["進入コース"], errors="coerce").dropna().astype(int).tolist()
            validation_errors = []
            if len(race_df) != 6:
                validation_errors.append(f"出走データが6艇ではなく{len(race_df)}艇")
            if len(frame_values) != 6 or sorted(frame_values) != [1, 2, 3, 4, 5, 6]:
                validation_errors.append("枠番が1〜6でそろっていない、または重複している")
            if len(course_values) != 6 or sorted(course_values) != [1, 2, 3, 4, 5, 6]:
                validation_errors.append("進入コースが1〜6でそろっていない、または重複・欠損がある")

            st.markdown("### 予想前の出走データ確認")
            if validation_errors:
                st.error("このレースは予想を停止したよ。出走データを確認してね。")
                for message in validation_errors:
                    st.write(f"・{message}")
            else:
                st.success("6艇・枠番・進入コースの整合性を確認できたよ。")

            if st.button("このレースを予想する", type="primary", use_container_width=True, disabled=bool(validation_errors)):
                try:
                    ranking, main, upset, all_combos, combo_reasons, combo_strengths, combo_risks = predict_race(
                        race_df, player_stats, venue_course_stats, venue_stats, venue_technique_stats, condition_technique_stats, wind_direction_stats, followup_stats, history_df, model
                    )
                except Exception as error:
                    st.session_state.pop("last_race", None)
                    st.error("予想の計算中に問題が起きたよ。入力データを確認して、もう一度試してね。")
                    st.caption(f"詳しい原因：{error}")
                else:
                    # 通常の穴狙いよりさらに評価スコアが低い、別枠の大穴候補を5点選ぶ。
                    big_upset = []
                    ranking_for_big = ranking.sort_values("評価スコア", ascending=False) if "評価スコア" in ranking.columns else ranking
                    boat_rank_map = {}
                    if "枠番" in ranking_for_big.columns:
                        for rank_index, (_, rank_row) in enumerate(ranking_for_big.iterrows(), start=1):
                            try:
                                boat_rank_map[int(rank_row["枠番"])] = rank_index
                            except (TypeError, ValueError, OverflowError):
                                continue
                    normal_ticket_keys = {
                        tuple(int(value) for value in bet[0])
                        for bet_list in [main, upset]
                        for bet in bet_list
                        if isinstance(bet, (list, tuple)) and len(bet) >= 2
                        and isinstance(bet[0], (list, tuple)) and len(bet[0]) == 3
                    }
                    big_pool = []
                    for candidate in all_combos:
                        if not isinstance(candidate, (list, tuple)) or len(candidate) < 2:
                            continue
                        ticket = candidate[0]
                        if not isinstance(ticket, (list, tuple)) or len(ticket) != 3:
                            continue
                        try:
                            ticket_key = tuple(int(value) for value in ticket)
                            score_value = float(candidate[1])
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if len(set(ticket_key)) != 3 or not all(1 <= boat <= 6 for boat in ticket_key):
                            continue
                        if ticket_key in normal_ticket_keys or not np.isfinite(score_value):
                            continue
                        ranks = [boat_rank_map.get(boat, 6) for boat in ticket_key]
                        if ranks[0] >= 3 and sum(rank >= 4 for rank in ranks) >= 2:
                            big_pool.append((ticket_key, score_value))
                    big_pool.sort(key=lambda item: item[1])
                    used_big_first = set()
                    for ticket_key, score_value in big_pool:
                        if ticket_key[0] not in used_big_first:
                            big_upset.append((ticket_key, score_value))
                            used_big_first.add(ticket_key[0])
                        if len(big_upset) >= 5:
                            break
                    if len(big_upset) < 5:
                        selected_big = {tuple(item[0]) for item in big_upset}
                        for ticket_key, score_value in big_pool:
                            if ticket_key not in selected_big:
                                big_upset.append((ticket_key, score_value))
                                selected_big.add(ticket_key)
                            if len(big_upset) >= 5:
                                break
                    # 条件に合う候補が5点未満なら、通常の本命・穴狙いと重ならない候補で補う。
                    if len(big_upset) < 5:
                        selected_big = {tuple(item[0]) for item in big_upset}
                        fallback_pool = []
                        for candidate in all_combos:
                            if not isinstance(candidate, (list, tuple)) or len(candidate) < 2:
                                continue
                            ticket = candidate[0]
                            if not isinstance(ticket, (list, tuple)) or len(ticket) != 3:
                                continue
                            try:
                                ticket_key = tuple(int(value) for value in ticket)
                                score_value = float(candidate[1])
                            except (TypeError, ValueError, OverflowError):
                                continue
                            if ticket_key in normal_ticket_keys or ticket_key in selected_big or not np.isfinite(score_value):
                                continue
                            fallback_pool.append((ticket_key, score_value))
                        fallback_pool.sort(key=lambda item: (boat_rank_map.get(item[0][0], 6) < 3, item[1]))
                        for ticket_key, score_value in fallback_pool:
                            if ticket_key not in selected_big:
                                big_upset.append((ticket_key, score_value))
                                selected_big.add(ticket_key)
                            if len(big_upset) >= 5:
                                break
                    st.session_state["last_big_upset"] = big_upset

                    # 公式3連単オッズが100〜300倍の組み合わせから、評価スコア上位を別枠で5点選ぶ。
                    realistic_big_upset = []
                    realistic_candidate_count = 0
                    try:
                        odds_date = race_df.iloc[0].get("日付")
                        odds_stadium = race_df.iloc[0].get("場番号")
                        odds_race_number = race_df.iloc[0].get("レース")
                        with st.spinner("公式3連単オッズを確認中..."):
                            official_odds = fetch_official_trifecta_odds(
                                odds_date, odds_stadium, odds_race_number
                            )
                        excluded_tickets = normal_ticket_keys | {
                            tuple(item[0]) for item in big_upset
                            if isinstance(item, (list, tuple)) and len(item) >= 2
                        }
                        realistic_pool = []
                        for candidate in all_combos:
                            if not isinstance(candidate, (list, tuple)) or len(candidate) < 2:
                                continue
                            try:
                                ticket_key = tuple(int(value) for value in candidate[0])
                                score_value = float(candidate[1])
                            except (TypeError, ValueError, OverflowError):
                                continue
                            odds_value = official_odds.get(ticket_key)
                            if (
                                len(ticket_key) == 3 and len(set(ticket_key)) == 3
                                and ticket_key not in excluded_tickets
                                and np.isfinite(score_value)
                                and odds_value is not None
                                and 100 <= float(odds_value) <= 300
                            ):
                                # 選手ごとの着順別評価に加え、買い目ごとの強み・不安材料も選出順位へ反映する。
                                # 根拠が多いだけで過度に有利にならないよう、補正幅は最大±12%に制限。
                                ticket_label = "-".join(str(value) for value in ticket_key)
                                strength_text = str(combo_strengths.get(ticket_label, ""))
                                risk_text = str(combo_risks.get(ticket_label, ""))
                                strength_count = (
                                    0 if not strength_text or "目立つ強みは確認できず" in strength_text
                                    else len(strength_text.split("／"))
                                )
                                risk_count = (
                                    0 if not risk_text or "大きな不安材料はなし" in risk_text
                                    else len(risk_text.split("／"))
                                )
                                evidence_factor = 1.0 + min(strength_count, 4) * 0.015 - min(risk_count, 4) * 0.025
                                evidence_factor = max(0.88, min(1.08, evidence_factor))
                                adjusted_score = score_value * evidence_factor
                                realistic_pool.append((ticket_key, adjusted_score, float(odds_value)))
                        realistic_pool.sort(key=lambda item: item[1], reverse=True)
                        realistic_candidate_count = len(realistic_pool)
                        # 100〜300倍の範囲を偏らず狙えるよう、オッズ帯ごとに高評価候補を先に確保する。
                        used_first_boats = set()
                        selected_realistic = set()
                        odds_bands = [(100, 150), (150, 200), (200, 250), (250, 300.000001)]
                        for band_low, band_high in odds_bands:
                            band_candidates = [
                                item for item in realistic_pool
                                if band_low <= item[2] < band_high
                            ]
                            for ticket_key, score_value, odds_value in band_candidates:
                                if ticket_key[0] not in used_first_boats:
                                    realistic_big_upset.append((ticket_key, score_value, odds_value))
                                    selected_realistic.add(ticket_key)
                                    used_first_boats.add(ticket_key[0])
                                    break
                            if len(realistic_big_upset) >= 5:
                                break
                        # 5点に届かない場合は、まず1着艇の重複を避けて補い、最後に全候補から補完する。
                        if len(realistic_big_upset) < 5:
                            for ticket_key, score_value, odds_value in realistic_pool:
                                if ticket_key not in selected_realistic and ticket_key[0] not in used_first_boats:
                                    realistic_big_upset.append((ticket_key, score_value, odds_value))
                                    selected_realistic.add(ticket_key)
                                    used_first_boats.add(ticket_key[0])
                                if len(realistic_big_upset) >= 5:
                                    break
                        if len(realistic_big_upset) < 5:
                            for ticket_key, score_value, odds_value in realistic_pool:
                                if ticket_key not in selected_realistic:
                                    realistic_big_upset.append((ticket_key, score_value, odds_value))
                                    selected_realistic.add(ticket_key)
                                if len(realistic_big_upset) >= 5:
                                    break
                    except Exception:
                        official_odds = {}
                        realistic_big_upset = []
                    st.session_state["last_realistic_big_upset"] = realistic_big_upset
                    selected_realistic_keys = {
                        tuple(int(value) for value in item[0])
                        for item in realistic_big_upset
                        if isinstance(item, (list, tuple)) and len(item) >= 3
                    }
                    st.session_state["last_realistic_big_alternatives"] = [
                        item for item in realistic_pool
                        if item[0] not in selected_realistic_keys
                    ][:5]
                    st.session_state["last_official_trifecta_odds"] = official_odds
                    st.session_state["last_realistic_big_candidate_count"] = realistic_candidate_count
                    st.session_state["last_realistic_big_odds_count"] = len(official_odds) if isinstance(official_odds, dict) else 0
                    st.session_state["last_realistic_big_odds_fetched_at"] = datetime.now(ZoneInfo("Asia/Tokyo"))
                    st.session_state["last_combo_reasons"] = combo_reasons
                    st.session_state["last_combo_strengths"] = combo_strengths
                    st.session_state["last_combo_risks"] = combo_risks
                    st.session_state["last_ranking"] = ranking
                    st.session_state["last_main"] = main
                    st.session_state["last_upset"] = upset
                    st.session_state["last_all"] = all_combos
                    st.session_state["last_input_snapshot"] = race_df.copy()
                    st.session_state["last_prediction_created_at"] = datetime.now()
                    st.session_state["last_race"] = selected_label
        
            if st.session_state.get("last_race") == selected_label and "last_ranking" in st.session_state:
                ranking = st.session_state["last_ranking"]

                # 予想結果の要点を最初にまとめて表示する。
                st.markdown("### 🧭 今回の予想サマリー")
                prediction_created_at = st.session_state.get("last_prediction_created_at")
                if prediction_created_at is not None:
                    st.caption(f"この予想の作成日時：{prediction_created_at.strftime('%Y年%m月%d日 %H:%M:%S')}")
                # 最新データと予想作成時の入力を比較し、古い予想なら注意を表示。
                saved_prediction_input = st.session_state.get("last_input_snapshot")
                if isinstance(saved_prediction_input, pd.DataFrame) and isinstance(race_df, pd.DataFrame):
                    try:
                        saved_check = saved_prediction_input.reset_index(drop=True).copy()
                        current_check = race_df.reset_index(drop=True).copy()
                        common_columns = [column for column in saved_check.columns if column in current_check.columns]
                        changed_columns = []
                        for checked_column in common_columns:
                            if (
                                len(saved_check) != len(current_check)
                                or not saved_check[checked_column].reset_index(drop=True).equals(
                                    current_check[checked_column].reset_index(drop=True)
                                )
                            ):
                                changed_columns.append(str(checked_column))
                        added_columns = [str(column) for column in current_check.columns if column not in saved_check.columns]
                        removed_columns = [str(column) for column in saved_check.columns if column not in current_check.columns]
                        inputs_changed = (
                            len(saved_check) != len(current_check)
                            or bool(changed_columns)
                            or bool(added_columns)
                            or bool(removed_columns)
                        )
                        if inputs_changed:
                            st.warning("⚠️ 現在の出走・展示データが予想作成時から変わっているよ。最新データで予想を作り直してね。")
                            if changed_columns:
                                st.caption("値が変わった項目：" + "／".join(changed_columns[:12]) + (" ほか" if len(changed_columns) > 12 else ""))
                            if added_columns:
                                st.caption("新しく追加された項目：" + "／".join(added_columns[:8]))
                            if removed_columns:
                                st.caption("現在は取得できない項目：" + "／".join(removed_columns[:8]))
                            if len(saved_check) != len(current_check):
                                st.caption(f"出走データの行数：予想作成時 {len(saved_check)}行 → 現在 {len(current_check)}行")
                        else:
                            st.caption("予想作成時の出走・展示データと現在のデータは一致しているよ。")
                    except Exception:
                        st.info("予想作成時のデータと現在のデータを比較できなかったよ。最新情報を確認してね。")
                summary_ranking = ranking.sort_values("評価スコア", ascending=False) if "評価スコア" in ranking.columns else ranking
                summary_main = st.session_state.get("last_main", [])
                summary_upset = st.session_state.get("last_upset", [])
                summary_big_upset = st.session_state.get("last_big_upset", [])
                summary_realistic_big = st.session_state.get("last_realistic_big_upset", [])
                summary_cols = st.columns(3)
                if not summary_ranking.empty:
                    summary_top = summary_ranking.iloc[0]
                    summary_boat = int(pd.to_numeric(pd.Series([summary_top.get("枠番")]), errors="coerce").fillna(0).iloc[0])
                    summary_name = str(summary_top.get("選手名", "選手名未取得"))
                    summary_cols[0].metric("総合評価1位", f"{summary_boat}号艇", summary_name)
                else:
                    summary_cols[0].metric("総合評価1位", "確認不可")
                summary_cols[1].metric("本命候補", f"{len(summary_main)}通り")
                summary_cols[2].metric("穴狙い候補", f"{len(summary_upset)}通り")

                def summary_ticket_text(items):
                    for candidate in items:
                        if isinstance(candidate, (list, tuple)) and len(candidate) >= 2:
                            ticket = candidate[0]
                            if isinstance(ticket, (list, tuple)) and len(ticket) == 3:
                                try:
                                    score = float(candidate[1])
                                    if np.isfinite(score):
                                        return f"{'-'.join(str(int(x)) for x in ticket)}（参考スコア {score:.2f}）"
                                except (TypeError, ValueError, OverflowError):
                                    pass
                    return "該当データなし"

                summary_left, summary_right = st.columns(2)
                with summary_left:
                    st.write("**本命の先頭候補**")
                    st.write(summary_ticket_text(summary_main))
                with summary_right:
                    st.write("**穴狙いの先頭候補**")
                    st.write(summary_ticket_text(summary_upset))
                st.markdown("**大穴予想（別枠5点）**")
                if summary_big_upset:
                    big_rows = []
                    for big_index, big_bet in enumerate(summary_big_upset, start=1):
                        big_ticket = "-".join(str(int(boat)) for boat in big_bet[0])
                        big_rows.append({"順位": big_index, "3連単": big_ticket, "参考スコア": round(float(big_bet[1]), 3)})
                    st.dataframe(pd.DataFrame(big_rows), use_container_width=True, hide_index=True)
                    st.caption("総合評価3位以下の艇を1着候補に含み、評価順位4位以下の艇が2艇以上絡む組み合わせを優先。5点に足りない場合は条件を少し広げて補っているよ。")
                else:
                    st.info("今回のデータでは条件に合う大穴候補を5点そろえられなかったよ。")

                st.markdown("**現実的な大穴予想（公式オッズ100〜300倍）**")
                odds_fetched_at = st.session_state.get("last_realistic_big_odds_fetched_at")
                if odds_fetched_at is not None:
                    odds_now = datetime.now(ZoneInfo("Asia/Tokyo"))
                    if odds_fetched_at.tzinfo is None:
                        odds_fetched_at = odds_fetched_at.replace(tzinfo=ZoneInfo("Asia/Tokyo"))
                    odds_age_seconds = max(0, int((odds_now - odds_fetched_at).total_seconds()))
                    if odds_age_seconds >= 60:
                        odds_age_minutes = odds_age_seconds // 60
                        st.warning(f"公式オッズを取得してから約{odds_age_minutes}分経過しているよ。オッズは変動するので、更新ボタンを押して予想を作り直してね。")
                    else:
                        st.caption(f"公式オッズ取得から約{odds_age_seconds}秒。取得時刻：{odds_fetched_at.strftime('%H:%M:%S')}（日本時間）。発売中は変動するため、投票直前に公式サイトでも確認してね。")
                odds_retrieved_count = int(st.session_state.get("last_realistic_big_odds_count", 0))
                odds_coverage = min(100.0, odds_retrieved_count / 120 * 100)
                saved_official_odds = st.session_state.get("last_official_trifecta_odds", {})
                if isinstance(saved_official_odds, dict) and saved_official_odds:
                    # 公式オッズに、予想側の参考スコア・買い目区分・評価理由も照合する。
                    odds_score_map = {}
                    for odds_item in st.session_state.get("last_all", []):
                        if isinstance(odds_item, (list, tuple)) and len(odds_item) >= 2 and isinstance(odds_item[0], (list, tuple)) and len(odds_item[0]) == 3:
                            try:
                                odds_score_map[tuple(int(value) for value in odds_item[0])] = float(odds_item[1])
                            except (TypeError, ValueError, OverflowError):
                                continue
                    odds_score_order = sorted(odds_score_map.items(), key=lambda item: item[1], reverse=True)
                    odds_score_rank_map = {ticket: rank for rank, (ticket, _) in enumerate(odds_score_order, start=1)}
                    odds_category_maps = {}
                    for odds_category, odds_session_key in [
                        ("本命", "last_main"),
                        ("穴狙い", "last_upset"),
                        ("大穴", "last_big_upset"),
                        ("現実的な大穴", "last_realistic_big_upset"),
                        ("現実的な大穴・追加候補", "last_realistic_big_alternatives"),
                    ]:
                        odds_category_maps[odds_category] = {
                            tuple(int(value) for value in item[0])
                            for item in st.session_state.get(odds_session_key, [])
                            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[0], (list, tuple)) and len(item[0]) == 3
                        }
                    odds_export_rows = []
                    for odds_ticket, odds_value in saved_official_odds.items():
                        if not isinstance(odds_ticket, (tuple, list)) or len(odds_ticket) != 3:
                            continue
                        try:
                            odds_number = float(odds_value)
                            ticket_text = "-".join(str(int(boat)) for boat in odds_ticket)
                        except (TypeError, ValueError, OverflowError):
                            continue
                        odds_ticket_key = tuple(int(value) for value in odds_ticket)
                        odds_ticket_category = next(
                            (category for category, ticket_set in odds_category_maps.items() if odds_ticket_key in ticket_set),
                            "その他",
                        )
                        odds_reference_score = odds_score_map.get(odds_ticket_key, np.nan)
                        odds_export_rows.append({
                            "1着艇": int(odds_ticket[0]),
                            "2着艇": int(odds_ticket[1]),
                            "3着艇": int(odds_ticket[2]),
                            "3連単": ticket_text,
                            "予想区分": odds_ticket_category,
                            "参考スコア": round(odds_reference_score, 4) if np.isfinite(odds_reference_score) else None,
                            "予想内順位": odds_score_rank_map.get(odds_ticket_key),
                            "評価の根拠": " / ".join(st.session_state.get("last_combo_reasons", {}).get(ticket_text, [])[:3]) or "",
                            "注意材料": " / ".join(st.session_state.get("last_combo_risks", {}).get(ticket_text, [])[:3]) or "",
                            "公式オッズ": odds_number,
                            "オッズ帯": (
                                "100〜150倍" if 100 <= odds_number < 150 else
                                "150〜200倍" if 150 <= odds_number < 200 else
                                "200〜250倍" if 200 <= odds_number < 250 else
                                "250〜300倍" if 250 <= odds_number <= 300 else
                                "300倍超" if odds_number > 300 else
                                "100倍未満"
                            ),
                        })
                    if odds_export_rows:
                        odds_export_df = pd.DataFrame(odds_export_rows).sort_values("公式オッズ")
                        odds_export_at = st.session_state.get("last_realistic_big_odds_fetched_at")
                        odds_export_date = odds_export_at.strftime("%Y%m%d_%H%M%S") if odds_export_at else "取得時刻不明"
                        st.download_button(
                            "📥 公式3連単オッズ一覧をCSV保存",
                            data=odds_export_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"公式3連単オッズ_{odds_export_date}.csv",
                            mime="text/csv",
                            key="download_official_trifecta_odds",
                        )
                        realistic_odds_export_df = odds_export_df[
                            odds_export_df["公式オッズ"].between(100, 300, inclusive="both")
                        ].copy()
                        st.download_button(
                            "🎯 100〜300倍のオッズだけCSV保存",
                            data=realistic_odds_export_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"公式3連単オッズ_100-300倍_{odds_export_date}.csv",
                            mime="text/csv",
                            key="download_realistic_official_trifecta_odds",
                            disabled=realistic_odds_export_df.empty,
                        )
                        st.caption(f"100〜300倍だけの一覧：{len(realistic_odds_export_df)}通り。該当がない場合は保存ボタンを使えないよ。")
                st.caption(f"公式3連単オッズ取得状況：120通り中 {odds_retrieved_count}通り（{odds_coverage:.1f}%）")
                if 0 < odds_retrieved_count < 120:
                    st.warning("公式オッズを120通りすべて取得できていないよ。100〜300倍の候補が一部抜けている可能性があるため、更新ボタンを押してから予想を作り直してね。")
                elif odds_retrieved_count == 0:
                    st.info("公式オッズの取得件数が0通りだよ。現実的な大穴予想は表示できないため、通信状況や公式サイトを確認してね。")

                realistic_candidate_count = int(st.session_state.get("last_realistic_big_candidate_count", 0))
                realistic_selected_count = len(summary_realistic_big) if summary_realistic_big else 0
                st.caption(f"公式オッズ100〜300倍の条件に合った候補：{realistic_candidate_count}通り／選出：{realistic_selected_count}点（最大5点）")
                if 0 < realistic_candidate_count < 5:
                    st.warning(f"条件に合う候補が{realistic_candidate_count}通りしかないため、今回は{realistic_candidate_count}点だけ表示しているよ。5点に水増しはしていないよ。")
                # 予想作成ボタンを押した処理の外でも参照できるよう、保存済みの理由データを読み込む。
                combo_reasons = st.session_state.get("last_combo_reasons", {})
                combo_strengths = st.session_state.get("last_combo_strengths", {})
                combo_risks = st.session_state.get("last_combo_risks", {})
                if not isinstance(combo_reasons, dict):
                    combo_reasons = {}
                if not isinstance(combo_strengths, dict):
                    combo_strengths = {}
                if not isinstance(combo_risks, dict):
                    combo_risks = {}

                def format_combo_evidence(value, limit, fallback):
                    if isinstance(value, (list, tuple)):
                        parts = [str(part).strip() for part in value if str(part).strip()]
                    elif isinstance(value, str):
                        parts = [part.strip() for part in value.replace("／", "|").split("|") if part.strip()]
                    else:
                        parts = []
                    return " / ".join(parts[:limit]) if parts else fallback

                if summary_realistic_big:
                    realistic_rows = []
                    for realistic_index, realistic_bet in enumerate(summary_realistic_big, start=1):
                        realistic_ticket = tuple(int(boat) for boat in realistic_bet[0])
                        realistic_ticket_label = "-".join(str(boat) for boat in realistic_ticket)
                        realistic_rows.append({
                            "順位": realistic_index,
                            "3連単": realistic_ticket_label,
                            "公式オッズ": f"{float(realistic_bet[2]):.1f}倍",
                            "参考スコア": round(float(realistic_bet[1]), 3),
                            "評価の根拠": format_combo_evidence(combo_reasons.get(realistic_ticket_label), 4, "各着順の評価スコアをもとに選出"),
                            "プラス材料": format_combo_evidence(combo_strengths.get(realistic_ticket_label), 3, "目立ったプラス材料なし"),
                            "注意材料": format_combo_evidence(combo_risks.get(realistic_ticket_label), 3, "目立った注意材料なし"),
                        })
                    st.dataframe(pd.DataFrame(realistic_rows), use_container_width=True, hide_index=True)
                    # 選出した5点以外にも、評価スコアが高い次点候補を最大5点表示する。
                    realistic_alternatives = st.session_state.get("last_realistic_big_alternatives", [])
                    if realistic_alternatives:
                        st.markdown("**追加候補（選出5点の次点・最大5点）**")
                        alternative_rows = []
                        for alternative_index, alternative_bet in enumerate(realistic_alternatives, start=1):
                            alternative_ticket = tuple(int(boat) for boat in alternative_bet[0])
                            alternative_label = "-".join(str(boat) for boat in alternative_ticket)
                            alternative_rows.append({
                                "次点順位": alternative_index,
                                "3連単": alternative_label,
                                "公式オッズ": f"{float(alternative_bet[2]):.1f}倍",
                                "参考スコア": round(float(alternative_bet[1]), 3),
                                "評価の根拠": format_combo_evidence(combo_reasons.get(alternative_label), 3, "各着順の評価スコアをもとに選出"),
                                "注意材料": format_combo_evidence(combo_risks.get(alternative_label), 2, "目立った注意材料なし"),
                            })
                        st.dataframe(pd.DataFrame(alternative_rows), use_container_width=True, hide_index=True)
                        st.caption("追加候補は本選出の5点には含めていない次点候補。すべて公式オッズ100〜300倍の範囲から選んでいるよ。")
                    realistic_odds_values = [
                        float(item[2]) for item in summary_realistic_big
                        if isinstance(item, (list, tuple)) and len(item) >= 3
                        and np.isfinite(float(item[2]))
                    ]
                    if realistic_odds_values:
                        odds_100_150 = sum(100 <= value < 150 for value in realistic_odds_values)
                        odds_150_200 = sum(150 <= value < 200 for value in realistic_odds_values)
                        odds_200_250 = sum(200 <= value < 250 for value in realistic_odds_values)
                        odds_250_300 = sum(250 <= value <= 300 for value in realistic_odds_values)
                        odds_cols = st.columns(4)
                        odds_cols[0].metric("100〜150倍", f"{odds_100_150}点")
                        odds_cols[1].metric("150〜200倍", f"{odds_150_200}点")
                        odds_cols[2].metric("200〜250倍", f"{odds_200_250}点")
                        odds_cols[3].metric("250〜300倍", f"{odds_250_300}点")
                        st.caption(f"選出できた{len(realistic_odds_values)}点の平均オッズ：{np.mean(realistic_odds_values):.1f}倍／中央値：{np.median(realistic_odds_values):.1f}倍。公式サイトから取得できた100〜300倍の候補内で、参考スコア上位を優先しているよ。")
                    st.caption("オッズ帯の内訳を見ることで、100倍台中心か、200〜300倍台まで広く狙っているかを確認できるよ。")
                elif int(st.session_state.get("last_realistic_big_odds_count", 0)) == 0:
                    st.info("公式オッズを取得できなかったよ。通信状況や公式サイトの表示を確認してね。オッズを推測して表示することはしていないよ。")
                else:
                    st.info("公式オッズは取得できたけれど、100〜300倍で本命・穴狙い・大穴と重ならない候補が見つからなかったよ。")
                st.caption("オッズは発売状況で変動するよ。表示は取得時点の参考値で、締切前に公式サイトで再確認してね。参考スコアは的中確率ではないよ。")

                # 総合評価1位の艇について、取得できている数値から評価の根拠を短く整理する。
                if not summary_ranking.empty:
                    st.markdown("#### 🔎 総合評価1位の根拠")
                    top_reasons = []
                    top_risks = []
                    evidence_columns = [
                        ("1着評価", "1着評価"),
                        ("全国勝率", "全国勝率"),
                        ("当地勝率", "当地勝率"),
                        ("モーター2連対率", "モーター2連対率"),
                        ("直近同コース1着率(%)", "直近同コース1着率(%)"),
                    ]
                    for column, label in evidence_columns:
                        value = num(summary_top.get(column), np.nan)
                        if pd.notna(value):
                            median_value = num(pd.to_numeric(ranking[column], errors="coerce").median(), np.nan) if column in ranking.columns else np.nan
                            if pd.notna(median_value):
                                if value >= median_value:
                                    top_reasons.append(f"{label}が出走艇の中央値以上（{value:.2f}）")
                                else:
                                    top_risks.append(f"{label}は出走艇の中央値未満（{value:.2f}）")
                    exhibition_time_value = num(summary_top.get("展示タイム"), np.nan)
                    if pd.notna(exhibition_time_value):
                        top_reasons.append(f"展示タイム {exhibition_time_value:.2f}秒")
                    exhibition_st_value = num(summary_top.get("展示ST"), np.nan)
                    if pd.notna(exhibition_st_value):
                        top_reasons.append(f"展示ST {exhibition_st_value:.2f}")
                    stability_value = str(summary_top.get("今回コースST安定度", ""))
                    if stability_value and stability_value != "nan":
                        top_reasons.append(f"コース別ST安定度：{stability_value}")
                    risk_text = str(summary_top.get("注意材料", ""))
                    if risk_text and risk_text not in ["nan", "目立つ注意材料なし"]:
                        top_risks.append(risk_text)
                    if top_reasons:
                        st.write("**評価を支えている材料**")
                        for reason in top_reasons[:6]:
                            st.write(f"・{reason}")
                    else:
                        st.caption("1位艇の評価根拠に使える数値が十分に取得できていないよ。")
                    if top_risks:
                        st.write("**確認したい不安材料**")
                        for risk in top_risks[:5]:
                            st.write(f"・{risk}")
                    else:
                        st.write("確認できた範囲では、目立つ不安材料は表示されていないよ。")
                    st.caption("中央値との比較は今回の出走艇内での相対評価だよ。展示タイムやST単独で着順を予測するものではないよ。")

                # 6艇全体のデータ不足・注意レベル・上位差から、レース全体の注意度を整理する。
                st.markdown("#### 🧩 レース全体の注意度")
                race_caution_reasons = []
                high_attention_count = 0
                incomplete_boat_count = 0
                if "注意レベル" in ranking.columns:
                    high_attention_count = int((ranking["注意レベル"].astype(str) == "高").sum())
                    if high_attention_count:
                        race_caution_reasons.append(f"注意レベル「高」の艇が{high_attention_count}艇")
                if "艇別データ充実度" in ranking.columns:
                    incomplete_boat_count = int(ranking["艇別データ充実度"].astype(str).str.contains("不足あり", na=False).sum())
                    if incomplete_boat_count:
                        race_caution_reasons.append(f"データ不足の艇が{incomplete_boat_count}艇")
                top_gap_percent = None
                if "評価スコア" in ranking.columns and len(summary_ranking) >= 2:
                    top_two_scores = pd.to_numeric(summary_ranking["評価スコア"].head(2), errors="coerce")
                    if top_two_scores.notna().all():
                        top_score_value = float(top_two_scores.iloc[0])
                        second_score_value = float(top_two_scores.iloc[1])
                        if abs(top_score_value) > 1e-9:
                            top_gap_percent = max(0.0, (top_score_value - second_score_value) / abs(top_score_value) * 100)
                if top_gap_percent is not None and top_gap_percent < 5:
                    race_caution_reasons.append("総合評価の上位2艇が大接戦")
                elif top_gap_percent is not None and top_gap_percent < 12:
                    race_caution_reasons.append("総合評価の上位2艇の差が小さい")
                if high_attention_count >= 2 or incomplete_boat_count >= 3 or (top_gap_percent is not None and top_gap_percent < 5):
                    st.warning("注意度：高め — データや評価が不安定な要素が重なっているよ。無理に買わず、展示・進入・直前情報を確認してね。")
                elif race_caution_reasons:
                    st.info("注意度：確認推奨 — " + "／".join(race_caution_reasons))
                else:
                    st.success("注意度：低め — 今回のチェック項目では大きな注意材料は少ないよ。的中を保証するものではないので、直前情報は確認してね。")
                if top_gap_percent is not None:
                    st.caption(f"総合評価上位2艇の差：約{top_gap_percent:.1f}%（参考値）")
                if race_caution_reasons:
                    st.caption("注意材料：" + "／".join(race_caution_reasons))
                st.caption("この注意度はアプリ内データを整理した目安で、購入・見送りを自動決定するものではないよ。")

                # 投票前に見落としやすい当日情報を短く再確認する。
                st.markdown("#### 🚦 投票前の最終チェック")
                final_checks = []
                # 数値として取得できても、想定範囲を外れている値は異常候補として知らせる。
                range_checks = {
                    "全国勝率": (0, 10),
                    "当地勝率": (0, 10),
                    "全国2連対率": (0, 100),
                    "全国3連対率": (0, 100),
                    "当地2連対率": (0, 100),
                    "当地3連対率": (0, 100),
                    "モーター2連対率": (0, 100),
                    "モーター3連対率": (0, 100),
                    "ボート2連対率": (0, 100),
                    "ボート3連対率": (0, 100),
                    "平均ST": (0, 1),
                    "展示ST": (0, 1),
                }
                abnormal_value_notes = []
                for checked_column, (lower_limit, upper_limit) in range_checks.items():
                    if checked_column not in ranking.columns:
                        continue
                    checked_values = pd.to_numeric(ranking[checked_column], errors="coerce")
                    abnormal_mask = checked_values.notna() & (
                        (checked_values < lower_limit) | (checked_values > upper_limit)
                    )
                    if abnormal_mask.any():
                        abnormal_boats = [
                            f"{int(pd.to_numeric(pd.Series([row.get('枠番')]), errors='coerce').fillna(0).iloc[0])}号艇"
                            for _, row in ranking.loc[abnormal_mask].iterrows()
                        ]
                        abnormal_value_notes.append(f"{checked_column}の範囲外値（{'・'.join(abnormal_boats)}）")
                if abnormal_value_notes:
                    final_checks.append("数値の異常候補：" + "／".join(abnormal_value_notes))
                if len(ranking) != 6:
                    final_checks.append(f"出走データが6艇ではない（{len(ranking)}艇）")
                if {"展示タイム", "展示ST"}.issubset(ranking.columns):
                    missing_ex = int((ranking["展示タイム"].isna() | ranking["展示ST"].isna()).sum())
                    if missing_ex:
                        final_checks.append(f"展示タイムまたは展示STが未取得の艇：{missing_ex}艇")
                # 予想の土台になる選手・モーター情報の欠損も確認する。
                core_data_columns = ["全国勝率", "当地勝率", "モーター2連対率", "平均ST"]
                available_core_columns = [column for column in core_data_columns if column in ranking.columns]
                if available_core_columns:
                    missing_core_mask = ranking[available_core_columns].apply(
                        lambda column: pd.to_numeric(column, errors="coerce").isna()
                    ).any(axis=1)
                    missing_core_count = int(missing_core_mask.sum())
                    if missing_core_count:
                        missing_core_boats = [
                            f"{int(pd.to_numeric(pd.Series([row.get('枠番')]), errors='coerce').fillna(0).iloc[0])}号艇"
                            for _, row in ranking.loc[missing_core_mask].iterrows()
                        ]
                        final_checks.append(
                            "選手・モーターの基本データ不足：" + "・".join(missing_core_boats)
                        )
                if {"枠番", "進入コース"}.issubset(ranking.columns):
                    frame_num = pd.to_numeric(ranking["枠番"], errors="coerce")
                    course_num = pd.to_numeric(ranking["進入コース"], errors="coerce")
                    changed = int((frame_num != course_num).fillna(True).sum())
                    if changed:
                        final_checks.append(f"枠番と進入コースが異なる艇：{changed}艇")
                if "注意レベル" in ranking.columns:
                    high_risk = int((ranking["注意レベル"].astype(str) == "高").sum())
                    if high_risk:
                        final_checks.append(f"注意レベル「高」の艇：{high_risk}艇")
                if "注意材料" in ranking.columns:
                    f_risk_boats = ranking[ranking["注意材料"].astype(str).str.contains("Fリスク", na=False)]
                    if not f_risk_boats.empty:
                        final_checks.append("Fリスクの注意材料あり：" + "・".join(f"{int(row['枠番'])}号艇" for _, row in f_risk_boats.iterrows()))

                # 現実的な大穴の判断に使う公式オッズが古くないか、取得状況を確認する。
                final_odds_count = int(st.session_state.get("last_realistic_big_odds_count", 0))
                final_odds_at = st.session_state.get("last_realistic_big_odds_fetched_at")
                if final_odds_count <= 0:
                    final_checks.append("公式3連単オッズを取得できていない（100〜300倍の大穴候補は確認できない）")
                elif final_odds_count < 120:
                    final_checks.append(f"公式3連単オッズの取得が一部のみ（{final_odds_count}/120通り）")
                if final_odds_at is None:
                    final_checks.append("公式オッズの取得時刻を確認できない")
                else:
                    try:
                        final_odds_now = datetime.now(ZoneInfo("Asia/Tokyo"))
                        if final_odds_at.tzinfo is None:
                            final_odds_at = final_odds_at.replace(tzinfo=ZoneInfo("Asia/Tokyo"))
                        final_odds_age = (final_odds_now - final_odds_at).total_seconds()
                        if final_odds_age > 60:
                            final_checks.append(f"公式オッズ取得から約{int(final_odds_age // 60)}分経過（最新オッズに更新してね）")
                    except (TypeError, ValueError, OverflowError):
                        final_checks.append("公式オッズの取得時刻を正しく確認できない")
                if final_checks:
                    st.warning("投票前に確認してね。\n\n" + "\n".join(f"・{item}" for item in final_checks))
                else:
                    st.success("予想データ上、今回の主要な確認項目に目立つ警告はないよ。")
                st.caption("締切前に公式の出走表・展示・進入・気象・欠場情報をもう一度確認してね。チェックに警告がない場合も、的中を保証するものではないよ。")

                # 予想した選手評価と買い目をCSVで保存できるようにする。
                st.markdown("### 📥 このレースの予想結果を保存")
                export_bets = []
                for bet_type, bet_list in [
                    ("本命", st.session_state.get("last_main", [])),
                    ("穴狙い", st.session_state.get("last_upset", [])),
                    ("大穴", st.session_state.get("last_big_upset", [])),
                    ("現実的な大穴", st.session_state.get("last_realistic_big_upset", [])),
                ]:
                    for bet in bet_list:
                        if isinstance(bet, (list, tuple)) and len(bet) >= 2:
                            ticket = bet[0]
                            if isinstance(ticket, (list, tuple)) and len(ticket) == 3:
                                export_bets.append({
                                    "レース": selected_label,
                                    "区分": bet_type,
                                    "買い目": "-".join(str(boat) for boat in ticket),
                                    "参考スコア": bet[1],
                                    **({"公式オッズ": f"{float(bet[2]):.1f}倍"} if bet_type == "現実的な大穴" and len(bet) >= 3 else {}),
                                })
                # 現実的な大穴の次点候補も、CSV・テキスト保存に含める。
                for bet in st.session_state.get("last_realistic_big_alternatives", []):
                    if isinstance(bet, (list, tuple)) and len(bet) >= 3:
                        ticket = bet[0]
                        if isinstance(ticket, (list, tuple)) and len(ticket) == 3:
                            export_bets.append({
                                "レース": selected_label,
                                "区分": "現実的な大穴・追加候補",
                                "買い目": "-".join(str(boat) for boat in ticket),
                                "参考スコア": bet[1],
                                "公式オッズ": f"{float(bet[2]):.1f}倍",
                                "評価の根拠": " / ".join(st.session_state.get("last_combo_reasons", {}).get("-".join(str(int(boat)) for boat in ticket), [])[:4]) or "各着順の評価スコアをもとに選出",
                                "プラス材料": " / ".join(st.session_state.get("last_combo_strengths", {}).get("-".join(str(int(boat)) for boat in ticket), [])[:3]) or "目立ったプラス材料なし",
                                "注意材料": " / ".join(st.session_state.get("last_combo_risks", {}).get("-".join(str(int(boat)) for boat in ticket), [])[:3]) or "目立った注意材料なし",
                            })
                if export_bets:
                    st.download_button(
                        "📥 全種類の買い目をCSV保存",
                        data=pd.DataFrame(export_bets).to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"{selected_label}_買い目.csv",
                        mime="text/csv",
                        key="download_prediction_tickets"
                    )
                    # スマホのメモや共有先でも読みやすいテキスト形式で買い目を保存。
                    ticket_text_lines = [f"{selected_label} 3連単予想", f"作成日時：{datetime.now().strftime('%Y-%m-%d %H:%M')}", ""]
                    for ticket_type in ["本命", "穴狙い", "大穴", "現実的な大穴", "現実的な大穴・追加候補"]:
                        ticket_text_lines.append(f"【{ticket_type}】")
                        ticket_rows = [row for row in export_bets if row["区分"] == ticket_type]
                        if ticket_rows:
                            for index, row in enumerate(ticket_rows, start=1):
                                try:
                                    score_label = f"{float(row['参考スコア']):.2f}"
                                except (TypeError, ValueError, OverflowError):
                                    score_label = str(row["参考スコア"])
                                odds_label = f"公式オッズ：{row['公式オッズ']}／" if row.get("公式オッズ") else ""
                                ticket_text_lines.append(f"{index}. {row['買い目']}（{odds_label}参考スコア：{score_label}）")
                        else:
                            ticket_text_lines.append("買い目なし")
                        ticket_text_lines.append("")
                    ticket_text_lines.append("※参考スコアは的中確率・オッズ・払戻金ではありません。締切前に公式情報を確認してください。")
                    st.download_button(
                        "📄 買い目をテキストで保存",
                        data="\n".join(ticket_text_lines).encode("utf-8-sig"),
                        file_name=f"{selected_label}_買い目.txt",
                        mime="text/plain",
                        key="download_prediction_tickets_text"
                    )
                input_snapshot = st.session_state.get("last_input_snapshot")
                if isinstance(input_snapshot, pd.DataFrame) and not input_snapshot.empty:
                    st.download_button(
                        "📥 予想に使った出走・展示データをCSV保存",
                        data=input_snapshot.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"{selected_label}_予想入力データ.csv",
                        mime="text/csv",
                        key="download_prediction_input_snapshot"
                    )
                st.download_button(
                    "📥 6艇の評価ランキングをCSV保存",
                    data=ranking.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{selected_label}_選手評価.csv",
                    mime="text/csv",
                    key="download_prediction_ranking"
                )
                all_export_rows = []
                main_ticket_keys = {
                    tuple(int(value) for value in item[0])
                    for item in st.session_state.get("last_main", [])
                    if isinstance(item, (list, tuple)) and len(item) >= 2
                    and isinstance(item[0], (list, tuple)) and len(item[0]) == 3
                }
                upset_ticket_keys = {
                    tuple(int(value) for value in item[0])
                    for item in st.session_state.get("last_upset", [])
                    if isinstance(item, (list, tuple)) and len(item) >= 2
                    and isinstance(item[0], (list, tuple)) and len(item[0]) == 3
                }
                big_upset_ticket_keys = {
                    tuple(int(value) for value in item[0])
                    for item in st.session_state.get("last_big_upset", [])
                    if isinstance(item, (list, tuple)) and len(item) >= 2
                    and isinstance(item[0], (list, tuple)) and len(item[0]) == 3
                }
                realistic_big_ticket_keys = {
                    tuple(int(value) for value in item[0])
                    for item in st.session_state.get("last_realistic_big_upset", [])
                    if isinstance(item, (list, tuple)) and len(item) >= 3
                    and isinstance(item[0], (list, tuple)) and len(item[0]) == 3
                }
                for item in st.session_state.get("last_all", []):
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        continue
                    ticket = item[0]
                    if not isinstance(ticket, (list, tuple)) or len(ticket) != 3:
                        continue
                    try:
                        ticket_key = tuple(int(value) for value in ticket)
                        reference_score = float(item[1])
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if len(set(ticket_key)) != 3 or not all(1 <= boat <= 6 for boat in ticket_key):
                        continue
                    ticket_label = "-".join(map(str, ticket_key))
                    if ticket_key in realistic_big_ticket_keys:
                        category = "現実的な大穴"
                    elif ticket_key in big_upset_ticket_keys:
                        category = "大穴"
                    elif ticket_key in main_ticket_keys and ticket_key in upset_ticket_keys:
                        category = "本命・穴狙い重複"
                    elif ticket_key in main_ticket_keys:
                        category = "本命"
                    elif ticket_key in upset_ticket_keys:
                        category = "穴狙い"
                    else:
                        category = "その他"
                    all_export_rows.append({
                        "レース": selected_label,
                        "3連単": ticket_label,
                        "区分": category,
                        "参考スコア": reference_score,
                        "評価の根拠": st.session_state.get("last_combo_reasons", {}).get(ticket_label, "確認中"),
                        "強み": st.session_state.get("last_combo_strengths", {}).get(ticket_label, "確認中"),
                        "不安材料": st.session_state.get("last_combo_risks", {}).get(ticket_label, "確認中"),
                    })
                if all_export_rows:
                    st.download_button(
                        "📥 全120通りの組み合わせ・評価理由をCSV保存",
                        data=pd.DataFrame(all_export_rows).to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"{selected_label}_全組み合わせ評価.csv",
                        mime="text/csv",
                        key="download_all_prediction_combinations"
                    )

                # 予想関連のCSVを一括でZIP保存できるようにする。
                report_files = {}
                if isinstance(input_snapshot, pd.DataFrame) and not input_snapshot.empty:
                    report_files["予想入力データ.csv"] = input_snapshot.to_csv(index=False).encode("utf-8-sig")
                if isinstance(ranking, pd.DataFrame) and not ranking.empty:
                    report_files["選手評価.csv"] = ranking.to_csv(index=False).encode("utf-8-sig")
                if export_bets:
                    report_files["本命・穴狙い買い目.csv"] = pd.DataFrame(export_bets).to_csv(index=False).encode("utf-8-sig")
                if all_export_rows:
                    report_files["全120通り評価理由.csv"] = pd.DataFrame(all_export_rows).to_csv(index=False).encode("utf-8-sig")
                # 取得済みの公式オッズ一覧と100〜300倍の候補一覧もZIPに同梱する。
                zip_official_odds = st.session_state.get("last_official_trifecta_odds", {})
                zip_odds_rows = []
                zip_score_map = {}
                for zip_item in st.session_state.get("last_all", []):
                    if isinstance(zip_item, (list, tuple)) and len(zip_item) >= 2 and isinstance(zip_item[0], (list, tuple)) and len(zip_item[0]) == 3:
                        try:
                            zip_score_map[tuple(int(value) for value in zip_item[0])] = float(zip_item[1])
                        except (TypeError, ValueError, OverflowError):
                            continue
                zip_score_order = sorted(zip_score_map.items(), key=lambda item: item[1], reverse=True)
                zip_score_rank_map = {ticket: rank for rank, (ticket, _) in enumerate(zip_score_order, start=1)}
                zip_category_maps = {}
                for zip_category_name, zip_session_key in [
                    ("本命", "last_main"),
                    ("穴狙い", "last_upset"),
                    ("大穴", "last_big_upset"),
                    ("現実的な大穴", "last_realistic_big_upset"),
                    ("現実的な大穴・追加候補", "last_realistic_big_alternatives"),
                ]:
                    zip_category_maps[zip_category_name] = {
                        tuple(int(value) for value in item[0])
                        for item in st.session_state.get(zip_session_key, [])
                        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[0], (list, tuple)) and len(item[0]) == 3
                    }
                zip_reason_map = st.session_state.get("last_combo_reasons", {})
                zip_risk_map = st.session_state.get("last_combo_risks", {})
                if isinstance(zip_official_odds, dict):
                    for zip_ticket, zip_odds_value in zip_official_odds.items():
                        if not isinstance(zip_ticket, (list, tuple)) or len(zip_ticket) != 3:
                            continue
                        try:
                            zip_odds_number = float(zip_odds_value)
                            if not np.isfinite(zip_odds_number) or zip_odds_number <= 0:
                                continue
                            zip_ticket_key = tuple(int(value) for value in zip_ticket)
                            zip_ticket_text = "-".join(str(value) for value in zip_ticket_key)
                            zip_ticket_category = next(
                                (category for category, ticket_set in zip_category_maps.items() if zip_ticket_key in ticket_set),
                                "その他",
                            )
                            zip_reference_score = zip_score_map.get(zip_ticket_key, np.nan)
                            zip_odds_rows.append({
                                "1着艇": zip_ticket_key[0],
                                "2着艇": zip_ticket_key[1],
                                "3着艇": zip_ticket_key[2],
                                "3連単": zip_ticket_text,
                                "予想区分": zip_ticket_category,
                                "参考スコア": round(zip_reference_score, 4) if np.isfinite(zip_reference_score) else None,
                                "予想内順位": zip_score_rank_map.get(zip_ticket_key),
                                "評価の根拠": " / ".join(zip_reason_map.get(zip_ticket_text, [])[:3]) if isinstance(zip_reason_map, dict) else "",
                                "注意材料": " / ".join(zip_risk_map.get(zip_ticket_text, [])[:3]) if isinstance(zip_risk_map, dict) else "",
                                "公式オッズ": zip_odds_number,
                                "オッズ帯": (
                                    "100〜150倍" if 100 <= zip_odds_number < 150 else
                                    "150〜200倍" if 150 <= zip_odds_number < 200 else
                                    "200〜250倍" if 200 <= zip_odds_number < 250 else
                                    "250〜300倍" if 250 <= zip_odds_number <= 300 else
                                    "300倍超" if zip_odds_number > 300 else
                                    "100倍未満"
                                ),
                            })
                        except (TypeError, ValueError, OverflowError):
                            continue
                if zip_odds_rows:
                    zip_odds_df = pd.DataFrame(zip_odds_rows).sort_values("公式オッズ")
                    report_files["公式3連単オッズ一覧.csv"] = zip_odds_df.to_csv(index=False).encode("utf-8-sig")
                    zip_realistic_odds_df = zip_odds_df[
                        zip_odds_df["公式オッズ"].between(100, 300, inclusive="both")
                    ].copy()
                    report_files["公式オッズ100-300倍.csv"] = zip_realistic_odds_df.to_csv(index=False).encode("utf-8-sig")
                # 100〜300倍の本選出と次点候補を、根拠・強み・注意材料付きでZIPに同梱する。
                zip_realistic_ticket_rows = []
                for zip_category, zip_items in [
                    ("本選出", st.session_state.get("last_realistic_big_upset", [])),
                    ("追加候補", st.session_state.get("last_realistic_big_alternatives", [])),
                ]:
                    for zip_rank, zip_item in enumerate(zip_items, start=1):
                        if not isinstance(zip_item, (list, tuple)) or len(zip_item) < 3:
                            continue
                        zip_ticket = zip_item[0]
                        if not isinstance(zip_ticket, (list, tuple)) or len(zip_ticket) != 3:
                            continue
                        zip_ticket_label = "-".join(str(int(boat)) for boat in zip_ticket)
                        zip_realistic_ticket_rows.append({
                            "区分": zip_category,
                            "順位": zip_rank,
                            "3連単": zip_ticket_label,
                            "公式オッズ": float(zip_item[2]),
                            "参考スコア": float(zip_item[1]),
                            "評価の根拠": " / ".join(st.session_state.get("last_combo_reasons", {}).get(zip_ticket_label, [])[:4]) or "各着順の評価スコアをもとに選出",
                            "プラス材料": " / ".join(st.session_state.get("last_combo_strengths", {}).get(zip_ticket_label, [])[:3]) or "目立ったプラス材料なし",
                            "注意材料": " / ".join(st.session_state.get("last_combo_risks", {}).get(zip_ticket_label, [])[:3]) or "目立った注意材料なし",
                        })
                if zip_realistic_ticket_rows:
                    report_files["現実的な大穴・本選出と追加候補.csv"] = pd.DataFrame(zip_realistic_ticket_rows).to_csv(index=False).encode("utf-8-sig")
                if report_files:
                    zip_buffer = io.BytesIO()
                    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as report_zip:
                        for report_name, report_data in report_files.items():
                            report_zip.writestr(report_name, report_data)
                    st.download_button(
                        "📦 このレースの予想資料をまとめてZIP保存",
                        data=zip_buffer.getvalue(),
                        file_name=f"{selected_label}_予想資料一式.zip",
                        mime="application/zip",
                        key="download_prediction_report_bundle"
                    )
                    st.caption("ZIPの中に、予想入力データ・6艇評価・全種類の買い目・全組み合わせ評価・公式オッズ・100〜300倍の本選出と追加候補をまとめて保存できるよ。")

                # スマホでもブラウザで見返せる、1レース分のHTMLレポートを作成。
                import html
                report_title = html.escape(str(selected_label))
                ranking_html = ranking.to_html(index=False, escape=True, border=0, classes="data-table")
                main_report_rows = [row for row in export_bets if row["区分"] == "本命"]
                upset_report_rows = [row for row in export_bets if row["区分"] == "穴狙い"]
                big_upset_report_rows = [row for row in export_bets if row["区分"] == "大穴"]
                realistic_big_report_rows = [row for row in export_bets if row["区分"] == "現実的な大穴"]
                realistic_alternative_report_rows = [row for row in export_bets if row["区分"] == "現実的な大穴・追加候補"]
                main_report_html = pd.DataFrame(main_report_rows).to_html(index=False, escape=True, border=0, classes="data-table") if main_report_rows else "<p>本命買い目データなし</p>"
                upset_report_html = pd.DataFrame(upset_report_rows).to_html(index=False, escape=True, border=0, classes="data-table") if upset_report_rows else "<p>穴狙い買い目データなし</p>"
                big_upset_report_html = pd.DataFrame(big_upset_report_rows).to_html(index=False, escape=True, border=0, classes="data-table") if big_upset_report_rows else "<p>大穴買い目データなし</p>"
                realistic_big_report_html = pd.DataFrame(realistic_big_report_rows).to_html(index=False, escape=True, border=0, classes="data-table") if realistic_big_report_rows else "<p>現実的な大穴買い目データなし</p>"
                realistic_alternative_report_html = pd.DataFrame(realistic_alternative_report_rows).to_html(index=False, escape=True, border=0, classes="data-table") if realistic_alternative_report_rows else "<p>追加候補データなし</p>"
                check_report_html = "".join(f"<li>{html.escape(str(item))}</li>" for item in final_checks) if final_checks else "<li>主要な確認項目に目立つ警告なし</li>"
                html_report = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{report_title} 予想レポート</title><style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:20px auto;padding:0 14px;max-width:1000px;line-height:1.6;color:#222}}
h1{{font-size:1.5rem}}h2{{font-size:1.15rem;margin-top:28px;border-bottom:1px solid #bbb;padding-bottom:6px}}
.data-table{{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow-x:auto;white-space:nowrap}}
.data-table th,.data-table td{{border:1px solid #ddd;padding:6px;text-align:left}}
.data-table th{{background:#f1f3f5}}.note{{background:#f5f5f5;padding:10px;border-radius:8px}}
@media print{{body{{margin:8mm}}}}
</style></head><body>
<h1>{report_title} 予想レポート</h1>
<p>作成日時：{html.escape(datetime.now().strftime("%Y-%m-%d %H:%M"))}</p>
<h2>投票前の最終チェック</h2><ul>{check_report_html}</ul>
<h2>6艇の評価ランキング</h2>{ranking_html}
<h2>本命の買い目</h2>{main_report_html}
<h2>穴狙いの買い目</h2>{upset_report_html}
<h2>大穴予想</h2>{big_upset_report_html}
<h2>現実的な大穴予想（公式オッズ100〜300倍）</h2>{realistic_big_report_html}
<h2>現実的な大穴の追加候補（次点最大5点）</h2>{realistic_alternative_report_html}
<p class="note">参考スコアは予想内部の比較用数値で、的中確率・オッズ・払戻金を示すものではないよ。締切前に公式情報を確認してね。</p>
</body></html>"""
                st.download_button(
                    "📝 1レースの予想レポートをHTML保存",
                    data=html_report.encode("utf-8"),
                    file_name=f"{selected_label}_予想レポート.html",
                    mime="text/html",
                    key="download_prediction_html_report"
                )
                st.caption("保存したHTMLはスマホやパソコンのブラウザで開けるよ。印刷画面からPDF保存もできるよ。")

                # 選手ごとの着順評価が正常かを点検。
                st.markdown("### 選手評価データの自動点検")
                required_score_columns = ["枠番", "評価スコア", "1着評価", "2着評価", "3着評価"]
                missing_score_columns = [column for column in required_score_columns if column not in ranking.columns]
                score_errors = []
                if missing_score_columns:
                    score_errors.append("必要な評価項目が不足：" + "・".join(missing_score_columns))
                else:
                    frame_check = pd.to_numeric(ranking["枠番"], errors="coerce")
                    if len(ranking) != 6 or frame_check.isna().any() or sorted(frame_check.astype(int).tolist()) != [1, 2, 3, 4, 5, 6]:
                        score_errors.append("選手評価が6艇分そろっていない、または枠番が重複")
                    for score_column in ["評価スコア", "1着評価", "2着評価", "3着評価"]:
                        values = pd.to_numeric(ranking[score_column], errors="coerce")
                        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
                            score_errors.append(f"{score_column}に欠損または計算不能な値")
                        elif (values < 0).any():
                            score_errors.append(f"{score_column}にマイナス値")
                    if not any(column in missing_score_columns for column in ["評価スコア", "1着評価", "2着評価", "3着評価"]):
                        expected_total = (
                            pd.to_numeric(ranking["1着評価"], errors="coerce") * 0.55
                            + pd.to_numeric(ranking["2着評価"], errors="coerce") * 0.30
                            + pd.to_numeric(ranking["3着評価"], errors="coerce") * 0.15
                        )
                        actual_total = pd.to_numeric(ranking["評価スコア"], errors="coerce")
                        if not np.allclose(expected_total.to_numpy(dtype=float), actual_total.to_numpy(dtype=float), rtol=1e-6, atol=1e-8, equal_nan=False):
                            score_errors.append("総合評価が1着55%・2着30%・3着15%の計算式と一致しない")
                    if "順位" in ranking.columns:
                        ranks = pd.to_numeric(ranking["順位"], errors="coerce")
                        rank_values = ranks.to_numpy(dtype=float)
                        if (
                            ranks.isna().any()
                            or not np.isfinite(rank_values).all()
                            or not np.equal(rank_values, np.floor(rank_values)).all()
                            or sorted(rank_values.astype(int).tolist()) != [1, 2, 3, 4, 5, 6]
                        ):
                            score_errors.append("総合順位が1〜6位で正しく付いていない")
                        elif "評価スコア" in ranking.columns:
                            expected_ranks = ranking["評価スコア"].rank(method="first", ascending=False).astype(int)
                            if not np.array_equal(rank_values.astype(int), expected_ranks.to_numpy(dtype=int)):
                                score_errors.append("総合順位と評価スコアの高い順が一致していない")

                if score_errors:
                    st.error("選手評価データに確認が必要な項目があるよ。")
                    for message in score_errors:
                        st.write(f"・{message}")
                else:
                    st.success("6艇分の総合・1着・2着・3着評価は正常な形式だよ。")

                # 買い目の形式・艇番・評価値・重複をまとめて点検.
                st.markdown("### 予想結果の自動点検")
                check_all = st.session_state.get("last_all", [])
                check_main = st.session_state.get("last_main", [])
                check_upset = st.session_state.get("last_upset", [])

                def is_valid_ticket(item):
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        return False
                    ticket = item[0]
                    if not isinstance(ticket, (list, tuple)) or len(ticket) != 3:
                        return False
                    try:
                        boats = [int(value) for value in ticket]
                        score = float(item[1])
                    except (TypeError, ValueError, OverflowError):
                        return False
                    return (
                        all(1 <= boat <= 6 for boat in boats)
                        and len(set(boats)) == 3
                        and np.isfinite(score)
                        and score >= 0
                    )

                valid_all = [item for item in check_all if is_valid_ticket(item)]
                valid_main = [item for item in check_main if is_valid_ticket(item)]
                valid_upset = [item for item in check_upset if is_valid_ticket(item)]
                all_keys = [tuple(int(value) for value in item[0]) for item in valid_all]
                main_keys = [tuple(int(value) for value in item[0]) for item in valid_main]
                upset_keys = [tuple(int(value) for value in item[0]) for item in valid_upset]
                total_reference = sum(float(item[1]) for item in valid_all)
                duplicate_count = len(all_keys) - len(set(all_keys))
                overlap_count = len(set(main_keys) & set(upset_keys))
                all_score_map = {tuple(int(value) for value in item[0]): float(item[1]) for item in valid_all}
                missing_references = [
                    key for key in main_keys + upset_keys if key not in all_score_map
                ]
                mismatched_references = [
                    item for item in valid_main + valid_upset
                    if tuple(int(value) for value in item[0]) in all_score_map
                    and not np.isclose(float(item[1]), all_score_map[tuple(int(value) for value in item[0])], rtol=1e-7, atol=1e-9)
                ]
                invalid_count = (len(check_all) - len(valid_all)) + (len(check_main) - len(valid_main)) + (len(check_upset) - len(valid_upset))
                expected_count = len(list(itertools.permutations(range(1, 7), 3)))

                check_cols = st.columns(4)
                check_cols[0].metric("3連単の評価数", f"{len(all_keys)}/{expected_count}通り")
                check_cols[1].metric("参考評価の合計", f"{total_reference:.2f}%")
                check_cols[2].metric("本線・穴候補の重複", f"{overlap_count}点")
                check_cols[3].metric("不正な買い目", f"{invalid_count}点")

                if invalid_count:
                    st.error("艇番や買い目の形式、評価値に不正なデータがあるよ。予想結果を確認してね。")
                elif missing_references or mismatched_references:
                    st.error(f"本線・穴候補と全120通りの評価データに不一致があるよ（未登録 {len(missing_references)}点・評価値不一致 {len(mismatched_references)}点）。")
                elif len(all_keys) != expected_count or duplicate_count:
                    st.warning(f"組み合わせ数を確認してね（重複 {duplicate_count}点）。")
                elif abs(total_reference - 100.0) > 0.1:
                    st.warning("参考評価の合計が100%からずれているよ。データ取得や計算結果を確認してね。")
                elif overlap_count:
                    st.warning("本線と穴候補に同じ買い目が含まれているよ。")
                else:
                    st.success("買い目の形式・艇番・評価値・120通りの組み合わせ数を確認できたよ。")
                st.caption("これは計算結果の整合性チェックで、予想の正確さや的中率を保証するものではないよ。")

                st.markdown("### 1号艇が逃げられない場合の展開チェック")
                first_lane_rows = ranking[ranking["進入コース"] == 1]
                scenario_rows = []
                if not first_lane_rows.empty:
                    first_boat = first_lane_rows.iloc[0]
                    first_rank = int(ranking["1着評価"].rank(ascending=False, method="min").loc[first_boat.name])
                    escape_rate = num(first_boat.get("会場1コース逃げ率(%)"))
                    first_exhibition = num(first_boat.get("展示タイム"))
                    first_st = num(first_boat.get("展示ST"))
                    first_f = num(first_boat.get("F回数"), 0)
                    escape_concerns = []
                    escape_supports = []
                    if first_rank >= 4:
                        escape_concerns.append("1着評価順位が下位")
                    else:
                        escape_supports.append("1着評価順位は上位3位以内")
                    if pd.notna(escape_rate):
                        if escape_rate < 50:
                            escape_concerns.append(f"会場の1コース逃げ率が低め（{escape_rate:.1f}%）")
                        else:
                            escape_supports.append(f"会場の1コース逃げ率 {escape_rate:.1f}%")
                    if pd.notna(first_exhibition) and first_exhibition > num(ranking["展示タイム"].median()):
                        escape_concerns.append("展示タイムが6艇の中央値より遅い")
                    if pd.notna(first_st) and first_st > num(ranking["展示ST"].median()):
                        escape_concerns.append("展示STが6艇の中央値より遅い")
                    if first_f > 0:
                        escape_concerns.append(f"F回数 {int(first_f)}回")
                    st.write(f"1コース進入：{int(first_boat['枠番'])}号艇 {first_boat['選手名']}")
                    st.write("逃げを支える材料：" + ("／".join(escape_supports) if escape_supports else "目立つ材料なし"))
                    st.write("逃げ切りの不安材料：" + ("／".join(escape_concerns) if escape_concerns else "今回の比較では大きな不安材料なし"))

                    for target_course, move_name in [(2, "差し候補"), (3, "まくり・まくり差し候補"), (4, "まくり・まくり差し候補")]:
                        candidates = ranking[ranking["進入コース"] == target_course].copy()
                        if candidates.empty:
                            continue
                        candidates = candidates.sort_values("1着評価", ascending=False)
                        candidate = candidates.iloc[0]
                        course_stats = venue_course_stats[
                            (venue_course_stats["レース場"] == str(race_df.iloc[0]["レース場"]))
                            & (venue_course_stats["本番コース"] == target_course)
                        ] if not venue_course_stats.empty else pd.DataFrame()
                        venue_first_rate = num(course_stats.iloc[0].get("1着率(%)")) if not course_stats.empty else np.nan
                        candidate_reasons = [f"1着評価 {num(candidate.get('1着評価'), 0):.3f}"]
                        if pd.notna(candidate.get("展示タイム")):
                            candidate_reasons.append(f"展示 {num(candidate.get('展示タイム')):.2f}秒")
                        if pd.notna(candidate.get("展示ST")):
                            candidate_reasons.append(f"展示ST {num(candidate.get('展示ST')):.2f}")
                        if pd.notna(venue_first_rate):
                            candidate_reasons.append(f"会場の同コース1着率 {venue_first_rate:.1f}%")
                        scenario_rows.append({
                            "想定展開": move_name,
                            "候補": f"{int(candidate['枠番'])}号艇 {candidate['選手名']}",
                            "進入": f"{target_course}コース",
                            "判断材料": "／".join(candidate_reasons),
                        })
                if scenario_rows:
                    st.dataframe(pd.DataFrame(scenario_rows), use_container_width=True, hide_index=True)
                    st.markdown("#### その展開での2・3着候補")
                    alternative_rows = []
                    for _, scenario in pd.DataFrame(scenario_rows).iterrows():
                        candidate_boat = int(str(scenario["候補"]).split("号艇")[0])
                        others = ranking[ranking["枠番"] != candidate_boat].copy()
                        second = others.sort_values("2着評価", ascending=False).iloc[0]
                        third_pool = others[others["枠番"] != second["枠番"]]
                        third = third_pool.sort_values("3着評価", ascending=False).iloc[0]
                        alternative_rows.append({
                            "想定展開": scenario["想定展開"],
                            "1着候補": scenario["候補"],
                            "2着候補": f"{int(second['枠番'])}号艇 {second['選手名']}",
                            "3着候補": f"{int(third['枠番'])}号艇 {third['選手名']}",
                        })
                    st.dataframe(pd.DataFrame(alternative_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("1〜4コースの進入データが不足しているため、展開候補を表示できないよ。")
                st.caption(
                    "これは1号艇の逃げ以外を想定した比較用シナリオだよ。差し・まくりの成立を直接判定するものではなく、"
                    "候補は着順評価と会場コース実績から機械的に選んでいるよ。展示後の進入や気象も必ず確認してね。"
                )

                st.markdown("### 選手評価ランキング")
                ranking_cols = [
                    "順位", "枠番", "進入コース", "選手名", "評価スコア",
                    "1着評価", "2着評価", "3着評価", "艇別データ充実度", "艇別データ項目数",
                    "注意レベル", "注意材料", "展示タイム", "展示ST",
                    "展示STと過去同コース平均の差", "展示ST本人比較",
                    "過去同コース出走数", "過去同コース1着率(%)",
                    "過去同コース3連対率(%)", "過去同コース平均ST順位",
                    "過去同コースSTばらつき", "ST有効回数", "スタート評価補正",
                ]
                st.dataframe(ranking[ranking_cols].round(3), use_container_width=True, hide_index=True)

                # 着順ごとの評価を分けて表示し、1着向き・2着向き・3着向きの艇を見分けやすくする。
                st.markdown("#### 着順別の得意候補")
                role_views = st.columns(3)
                role_definitions = [
                    ("1着候補", "1着評価"),
                    ("2着候補", "2着評価"),
                    ("3着候補", "3着評価"),
                ]
                for role_column, (role_title, role_score_column) in zip(role_views, role_definitions):
                    with role_column:
                        st.markdown(f"**{role_title}**")
                        role_table = ranking.sort_values(role_score_column, ascending=False).head(3)
                        role_display = role_table[["枠番", "選手名", role_score_column]].copy()
                        role_display = role_display.rename(columns={role_score_column: "着順別評価"})
                        st.dataframe(role_display.round(3), use_container_width=True, hide_index=True)
                st.caption("着順別評価は今回の出走データから計算した相対的な参考値だよ。実際の着順や的中確率を保証するものではないよ。")

                # 展示後に比較しやすいよう、タイムと展示STの上位艇を別々に表示する。
                st.markdown("#### 展示データの上位候補")
                exhibition_views = st.columns(2)
                with exhibition_views[0]:
                    st.markdown("**展示タイム上位（速い順）**")
                    time_table = ranking.copy()
                    time_table["_展示タイム数値"] = pd.to_numeric(time_table["展示タイム"], errors="coerce")
                    time_table = time_table.dropna(subset=["_展示タイム数値"]).sort_values("_展示タイム数値").head(3)
                    if not time_table.empty:
                        time_display = time_table[["枠番", "選手名", "_展示タイム数値"]].rename(columns={"_展示タイム数値": "展示タイム"})
                        st.dataframe(time_display.round(2), use_container_width=True, hide_index=True)
                    else:
                        st.caption("展示タイムを取得できていないよ。")
                with exhibition_views[1]:
                    st.markdown("**展示ST上位（数値が小さい順）**")
                    st_table = ranking.copy()
                    st_table["_展示ST数値"] = pd.to_numeric(st_table["展示ST"], errors="coerce")
                    st_table = st_table.dropna(subset=["_展示ST数値"]).sort_values("_展示ST数値").head(3)
                    if not st_table.empty:
                        st_display = st_table[["枠番", "選手名", "_展示ST数値"]].rename(columns={"_展示ST数値": "展示ST"})
                        st.dataframe(st_display.round(3), use_container_width=True, hide_index=True)
                    else:
                        st.caption("展示STを取得できていないよ。")
                st.caption("展示タイムは小さいほど速く、展示STは数値が小さいほど早いスタートを示すよ。展示STだけで本番のスタートを断定せず、F持ちや過去のST傾向も合わせて確認してね。")

                # 展示タイムと展示STの両方を順位化し、展示全体の比較目安を表示する。
                st.markdown("**展示総合バランス（タイム＋ST）**")
                exhibition_balance = ranking.copy()
                exhibition_balance["_展示タイム数値"] = pd.to_numeric(exhibition_balance["展示タイム"], errors="coerce")
                exhibition_balance["_展示ST数値"] = pd.to_numeric(exhibition_balance["展示ST"], errors="coerce")
                exhibition_balance["_タイム順位"] = exhibition_balance["_展示タイム数値"].rank(ascending=True, method="min")
                exhibition_balance["_ST順位"] = exhibition_balance["_展示ST数値"].rank(ascending=True, method="min")
                exhibition_balance["_展示総合順位"] = exhibition_balance[["_タイム順位", "_ST順位"]].mean(axis=1, skipna=False)
                exhibition_balance = exhibition_balance.dropna(subset=["_展示総合順位"]).sort_values("_展示総合順位").head(6)
                if not exhibition_balance.empty:
                    exhibition_balance_view = exhibition_balance[["枠番", "選手名", "_展示タイム数値", "_展示ST数値", "_タイム順位", "_ST順位", "_展示総合順位"]].rename(columns={
                        "_展示タイム数値": "展示タイム",
                        "_展示ST数値": "展示ST",
                        "_タイム順位": "タイム順位",
                        "_ST順位": "ST順位",
                        "_展示総合順位": "展示総合順位（平均）",
                    })
                    st.dataframe(exhibition_balance_view.round(3), use_container_width=True, hide_index=True)
                else:
                    st.caption("展示タイムと展示STの両方がそろった艇がないため、総合比較できないよ。")
                st.caption("展示タイム順位と展示ST順位の平均で並べた参考指標だよ。両方のデータがある艇だけを比較し、予想の的中確率や本番の順位を示すものではないよ。")

                # 風・波と進入コースをランキング付近にまとめて表示する。
                st.markdown("#### レース条件の確認")
                # 直前情報欄で取得した公式データを、予想画面の大きな天候表示にも使う。
                # ranking は予想計算時点のデータなので、公式取得後の race_df を優先する。
                condition_row = race_df.iloc[0] if not race_df.empty else (
                    ranking.iloc[0] if not ranking.empty else pd.Series(dtype=object)
                )
                condition_metrics = st.columns(4)
                wind_speed_value = num(condition_row.get("風速"), np.nan)
                wind_direction_value = condition_row.get("風向番号")
                wave_value = num(condition_row.get("波高"), np.nan)
                air_value = num(condition_row.get("気温"), np.nan)
                water_value = num(condition_row.get("水温"), np.nan)
                wind_direction_text = wind_name(wind_direction_value) if pd.notna(num(wind_direction_value)) else "不明"
                condition_metrics[0].metric("風向・風速", f"{wind_direction_text}・{wind_speed_value:g}m" if pd.notna(wind_speed_value) else f"{wind_direction_text}・未取得")
                condition_metrics[1].metric("波高", f"{wave_value:g}cm" if pd.notna(wave_value) else "未取得")
                condition_metrics[2].metric("気温", f"{air_value:g}℃" if pd.notna(air_value) else "未取得")
                condition_metrics[3].metric("水温", f"{water_value:g}℃" if pd.notna(water_value) else "未取得")
                if "進入コース" in ranking.columns and "枠番" in ranking.columns:
                    entry_view = ranking[["枠番", "進入コース", "選手名"]].copy()
                    entry_view["_枠番順"] = pd.to_numeric(entry_view["枠番"], errors="coerce")
                    entry_view = entry_view.sort_values("_枠番順")
                    entry_text = " ／ ".join(
                        f"{int(row['枠番'])}号艇→{int(row['進入コース'])}コース"
                        for _, row in entry_view.iterrows()
                        if pd.notna(pd.to_numeric(row["枠番"], errors="coerce"))
                        and pd.notna(pd.to_numeric(row["進入コース"], errors="coerce"))
                    )
                    st.write(f"**進入想定：** {entry_text}" if entry_text else "**進入想定：** 未取得")
                st.caption("風・波・気温・水温は取得できた出走データの値。展示後や締切前に変化する場合があるため、最新の公式情報も確認してね。")

                # 気象条件が各艇の評価にどう反映されたかを見える化する。
                st.markdown("**気象条件の評価への反映**")
                weather_detail_columns = [
                    column for column in [
                        "枠番", "進入コース", "風速", "風向", "波高", "気温", "水温",
                        "水面条件補正", "風向区分", "風向別コース補正", "風向別コースメモ",
                        "条件別決まり手補正", "条件別決まり手メモ"
                    ] if column in ranking.columns
                ]
                if weather_detail_columns:
                    weather_detail = ranking[weather_detail_columns].copy()
                    weather_detail = weather_detail.rename(columns={
                        "水面条件補正": "風・波による補正",
                        "条件別決まり手補正": "過去条件別補正",
                        "条件別決まり手メモ": "過去データの根拠",
                        "風向別コース補正": "風向別補正",
                        "風向別コースメモ": "風向分析の根拠",
                    })
                    st.dataframe(weather_detail.round(3), use_container_width=True, hide_index=True)
                st.caption(
                    "風速・波高による水面補正に加え、会場・風向・コース別の過去1着率を20レース以上ある場合だけ最大約1%反映。"
                    "風向別データが少ない場合は補正せず、根拠と件数を表示するよ。気温・水温は現在の条件として表示するよ。"
                )
                if len(ranking) >= 2:
                    top_score = num(ranking.iloc[0].get("評価スコア"), 0)
                    second_score = num(ranking.iloc[1].get("評価スコア"), 0)
                    score_gap = (top_score - second_score) / max(abs(top_score), 1e-9) * 100
                    if score_gap < 5:
                        race_balance = "大接戦"
                    elif score_gap < 12:
                        race_balance = "やや接戦"
                    else:
                        race_balance = "上位評価に差あり"
                    st.metric("上位2艇の評価差", f"{score_gap:.1f}%（{race_balance}）")
                    st.caption(
                        f"1位は{int(ranking.iloc[0]['枠番'])}号艇、2位は{int(ranking.iloc[1]['枠番'])}号艇。"
                        "評価スコアの相対差を示すもので、実際の勝率差やオッズ差ではないよ。"
                    )
                st.caption("注意レベルは展示データ不足・同コース実績不足・Fリスク・ST不安定・近況データ不足・進入変更を表示。買い目の確率を保証するものではなく、予想を見るときの確認用だよ。")

                st.markdown("### 予想に使えるデータの充実度")
                exhibition_complete = int(
                    (ranking["展示タイム"].notna() & ranking["展示ST"].notna()).sum()
                )
                player_complete = int(
                    (ranking["全国勝率"].notna() & ranking["当地勝率"].notna()).sum()
                )
                motor_complete = int(ranking["モーター2連対率"].notna().sum())
                history_complete = int(
                    (ranking["過去同コース出走数"].fillna(0) >= 3).sum()
                )
                venue_samples = 0
                if not venue_stats.empty:
                    venue_match = venue_stats[
                        venue_stats["レース場"] == str(race_df.iloc[0]["レース場"])
                    ]
                    if not venue_match.empty:
                        venue_samples = int(num(venue_match.iloc[0].get("対象レース数"), 0))

                coverage_rows = [
                    {"確認項目": "展示タイム・展示ST", "データあり": f"{exhibition_complete}/6艇",
                     "見方": "全艇そろうほど展示比較がしやすい"},
                    {"確認項目": "全国勝率・当地勝率", "データあり": f"{player_complete}/6艇",
                     "見方": "選手成績の比較材料"},
                    {"確認項目": "モーター2連対率", "データあり": f"{motor_complete}/6艇",
                     "見方": "モーター力の比較材料"},
                    {"確認項目": "同コース過去3走以上", "データあり": f"{history_complete}/6艇",
                     "見方": "同じ進入コースでの実績を確認できる艇数"},
                    {"確認項目": "会場の過去レース集計", "データあり": f"{venue_samples}レース",
                     "見方": "20レース未満は会場傾向の補正に使わない"},
                ]
                st.dataframe(
                    pd.DataFrame(coverage_rows),
                    use_container_width=True,
                    hide_index=True,
                )

                # 予想の強さではなく、今回参照できるデータのそろい具合を段階表示する。
                coverage_rates = [
                    exhibition_complete / 6,
                    player_complete / 6,
                    motor_complete / 6,
                    history_complete / 6,
                    min(venue_samples / 20, 1.0),
                ]
                data_coverage_score = round(sum(coverage_rates) / len(coverage_rates) * 100)
                if data_coverage_score >= 85:
                    data_coverage_label = "充実"
                elif data_coverage_score >= 65:
                    data_coverage_label = "標準"
                else:
                    data_coverage_label = "不足あり"
                st.metric("今回のデータ充実度", f"{data_coverage_label}（{data_coverage_score}点／100）")
                st.caption(
                    "展示・選手・モーター・同コース実績・会場集計の取得状況を均等に集計した目安だよ。"
                    "的中率や買い目の強さを示す点数ではないよ。"
                )

                caution_items = []
                if exhibition_complete < 6:
                    caution_items.append(f"展示データがそろっているのは{exhibition_complete}/6艇")
                if player_complete < 6:
                    caution_items.append(f"全国・当地勝率の両方があるのは{player_complete}/6艇")
                if motor_complete < 6:
                    caution_items.append(f"モーター2連対率があるのは{motor_complete}/6艇")
                if history_complete < 4:
                    caution_items.append(f"同コース実績が3走以上あるのは{history_complete}/6艇")
                changed_count = int((ranking["枠番"] != ranking["進入コース"]).sum())
                if changed_count:
                    caution_items.append(f"進入変更が{changed_count}艇あるため、最新の進入を要確認")
                f_total = int(ranking["F回数"].fillna(0).sum())
                if f_total:
                    caution_items.append(f"出走表上のF回数合計は{f_total}回")
                if caution_items:
                    st.warning("確認しておきたい点： " + "／".join(caution_items))
                else:
                    st.success("今回確認した主要データはおおむねそろっているよ。")
                st.caption(
                    "これはデータの有無・量を示す目安で、予想の的中率や信頼度を数値化したものではないよ。"
                    "会場集計は20レース以上ある場合だけ予想補正に利用しているよ。"
                )

                # 本命候補の注意材料を独立表示して、軸にする際の不安要素を確認しやすくする。
                st.markdown("### 本命候補の崩れ要因チェック")
                if not ranking.empty:
                    top_pick = ranking.sort_values("評価スコア", ascending=False).iloc[0]
                    top_name = str(top_pick.get("選手名", ""))
                    top_boat = int(top_pick.get("枠番", 0))
                    top_risk = str(top_pick.get("注意レベル", "中"))
                    top_reasons = str(top_pick.get("注意材料", "目立つ注意材料なし"))
                    st.metric("総合評価1位", f"{top_boat}号艇 {top_name}", f"注意レベル：{top_risk}")
                    st.write(f"確認したい材料：{top_reasons}")
                    if top_risk == "高":
                        st.warning("本命候補に複数の不安材料があるよ。1着固定にする前に、2・3着候補や別の1着候補も比較してね。")
                    elif top_risk == "中":
                        st.info("本命候補にも確認点があるよ。展示や進入の最新情報を見てから軸を決めてね。")
                    else:
                        st.success("今回のチェック項目では目立つ注意材料は少ないよ。ただし、低リスクでも的中を保証するものではないよ。")
                    st.caption("注意レベルはデータ不足・Fリスク・ST不安定・進入変更などの確認用で、実際に着外になる確率ではないよ。")

                # 総合評価上位から、1着軸候補を注意材料と着順別評価で横並び比較。
                st.markdown("### 1着軸の候補比較")
                axis_candidates = ranking.sort_values("評価スコア", ascending=False).head(3).copy()
                if not axis_candidates.empty:
                    axis_candidates["軸候補の見方"] = axis_candidates.apply(
                        lambda row: (
                            "慎重に検討" if str(row.get("注意レベル", "中")) == "高"
                            else ("確認してから判断" if str(row.get("注意レベル", "中")) == "中"
                                  else "比較的懸念材料は少なめ")
                        ),
                        axis=1,
                    )
                    axis_view = axis_candidates[
                        ["枠番", "進入コース", "選手名", "評価スコア", "1着評価",
                         "注意レベル", "艇別データ充実度", "注意材料", "軸候補の見方"]
                    ].copy()
                    st.dataframe(axis_view, use_container_width=True, hide_index=True)
                    st.caption("総合評価上位3艇を1着軸候補として比較する表だよ。評価順位だけで決めず、1着評価・注意材料・データ充実度も合わせて確認してね。")
                else:
                    st.caption("1着軸候補を比較できるデータがないよ。")

                st.markdown("### 6艇の着順別評価比較")
                placement_compare = ranking[
                    ["枠番", "進入コース", "選手名", "1着評価", "2着評価", "3着評価"]
                ].copy()
                placement_compare["1着評価順位"] = placement_compare["1着評価"].rank(
                    ascending=False, method="min"
                ).astype(int)
                placement_compare["2着評価順位"] = placement_compare["2着評価"].rank(
                    ascending=False, method="min"
                ).astype(int)
                placement_compare["3着評価順位"] = placement_compare["3着評価"].rank(
                    ascending=False, method="min"
                ).astype(int)
                placement_compare = placement_compare.sort_values("枠番")
                st.dataframe(
                    placement_compare.round(3),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption("評価値は今回の6艇の中で比較するための目安で、実際の着順確率ではないよ。順位の数字が小さいほど、その着順の評価が高いよ。")

                st.markdown("#### 着順ごとの有力候補トップ3")
                candidate_columns = st.columns(3)
                for column, (score_column, heading) in zip(
                    candidate_columns,
                    [("1着評価", "1着候補"), ("2着評価", "2着候補"), ("3着評価", "3着候補")],
                ):
                    candidates = ranking.sort_values(score_column, ascending=False).head(3).copy()
                    candidates["候補"] = candidates.apply(
                        lambda item: f"{int(item['枠番'])}号艇 {item['選手名']}", axis=1
                    )
                    with column:
                        st.markdown(f"**{heading}**")
                        st.dataframe(
                            candidates[["候補", score_column]].rename(columns={score_column: "評価"}),
                            use_container_width=True,
                            hide_index=True,
                        )

                # 総合評価では上位3艇に入らない一方、3着評価が高い艇を穴候補として表示
                third_ranked = ranking.copy()
                third_ranked["総合順位"] = third_ranked["評価スコア"].rank(
                    ascending=False, method="min"
                ).astype(int)
                third_ranked["3着評価順位"] = third_ranked["3着評価"].rank(
                    ascending=False, method="min"
                ).astype(int)
                third_place_savers = third_ranked[
                    (third_ranked["総合順位"] > 3)
                    & (third_ranked["3着評価順位"] <= 3)
                ].sort_values("3着評価", ascending=False).head(3).copy()
                st.markdown("#### 3着の穴候補")
                if third_place_savers.empty:
                    st.caption("今回は総合上位3艇以外に、3着評価トップ3へ入る艇はいないよ。")
                else:
                    third_place_savers["候補"] = third_place_savers.apply(
                        lambda item: f"{int(item['枠番'])}号艇 {item['選手名']}", axis=1
                    )
                    st.dataframe(
                        third_place_savers[
                            ["候補", "総合順位", "3着評価順位", "3着評価"]
                        ].rename(columns={
                            "総合順位": "総合評価順位",
                            "3着評価順位": "3着評価順位",
                            "3着評価": "3着評価値",
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(
                        "総合評価は上位3艇ではないけれど、3着評価が高い艇だよ。"
                        "人気やオッズを使った穴予想ではなく、今回の6艇内の評価差から拾った3着候補だよ。"
                    )

                # 着順ごとの1位・2位評価差から、軸の絞りやすさを確認する
                st.markdown("#### 着順ごとの競り合い度")
                position_gap_rows = []
                for score_column, position_label in [
                    ("1着評価", "1着"),
                    ("2着評価", "2着"),
                    ("3着評価", "3着"),
                ]:
                    ordered = ranking.sort_values(score_column, ascending=False).head(2)
                    if len(ordered) < 2:
                        continue
                    first_candidate = ordered.iloc[0]
                    second_candidate = ordered.iloc[1]
                    top_value = num(first_candidate.get(score_column), 0)
                    second_value = num(second_candidate.get(score_column), 0)
                    gap_rate = (
                        (top_value - second_value) / abs(top_value) * 100
                        if abs(top_value) > 0.000001 else 0.0
                    )
                    if gap_rate < 5:
                        contest_label = "大接戦"
                    elif gap_rate < 12:
                        contest_label = "やや接戦"
                    else:
                        contest_label = "先頭候補に差あり"
                    position_gap_rows.append({
                        "着順": position_label,
                        "評価1位": f"{int(first_candidate['枠番'])}号艇 {first_candidate['選手名']}",
                        "評価2位": f"{int(second_candidate['枠番'])}号艇 {second_candidate['選手名']}",
                        "評価差": round(top_value - second_value, 2),
                        "1位基準の差(%)": round(gap_rate, 1),
                        "競り合い度": contest_label,
                    })
                if position_gap_rows:
                    st.dataframe(
                        pd.DataFrame(position_gap_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(
                        "各着順評価の上位2艇を比較した目安だよ。差が小さいほど候補を1艇に絞りにくいよ。"
                        "実際の着順確率やオッズ差を表すものではないよ。"
                    )

                st.markdown("### 選手ごとの得意な展開・勝ち方")
                style_columns = [
                    "枠番", "進入コース", "選手名", "得意な展開",
                    "得意展開の勝ち方割合(%)", "会場同コース勝ち方割合(%)",
                    "選手と会場の差(ポイント)", "得意展開評価補正",
                    "今回コース出走数", "今回コース勝利数",
                    "直近同コース1着率(%)", "直近同コース2連対率(%)",
                    "直近同コース3連対率(%)",
                ]
                style_view = ranking[[column for column in style_columns if column in ranking.columns]].copy()
                st.dataframe(style_view, use_container_width=True, hide_index=True)
                st.caption(
                    "今回の進入コースでの過去成績を使い、1コースは逃げ、2コースは差し、"
                    "3・4コースはまくり系、5・6コースはまくり系・差しの勝ち方を確認。"
                    "同コース3走以上から参考表示し、少数データには「参考」を付けるよ。予想への補正は最大約1%に抑えているよ。"
                    "これは展開の断定ではなく、過去の勝ち方の参考情報だよ。"
                )

                st.markdown("### 選手の枠番別成績")
                frame_form_columns = [
                    "枠番", "進入コース", "選手名", "枠番別成績",
                    "今回枠番出走数", "今回枠番1着率(%)", "今回枠番2連対率(%)", "今回枠番3連対率(%)",
                    "今回進入コース出走数", "今回進入コース1着率(%)",
                    "今回進入コース2連対率(%)", "今回進入コース3連対率(%)",
                    "枠番と進入の比較", "枠番評価補正",
                ]
                frame_form_view = ranking[[column for column in frame_form_columns if column in ranking.columns]].copy()
                st.dataframe(frame_form_view, use_container_width=True, hide_index=True)
                st.caption(
                    "枠番別成績は1〜6枠をそれぞれ表示。今回枠番の成績と、実際の進入コースの成績は別々に集計。"
                    "両方5走以上ある場合だけ差を比較し、予想への補正は最大約1%。"
                )

                st.markdown("### 選手のコース別スタート力")
                start_form_columns = ["枠番", "進入コース", "選手名", "コース別スタート成績", "今回コースST出走数", "今回コース平均ST", "今回コース平均ST順位", "今回コースSTばらつき", "今回コースST順位ばらつき", "今回コースST上位3位率(%)", "今回コースF回数", "直近30日F回数", "今回コース直近30日F回数", "スタート事故リスク", "今回コースST安定度", "今回コース直近5走数", "今回コース直近5走3連対率(%)", "今回コース前5走3連対率(%)", "今回コース直近傾向", "今回コース直近5走平均ST", "今回コース直近5走F回数", "今回会場同コース平均ST", "今回コースST評価", "コース別ST評価補正"]
                start_form_view = ranking[[column for column in start_form_columns if column in ranking.columns]].copy()
                st.dataframe(start_form_view, use_container_width=True, hide_index=True)
                st.caption("1〜6コースごとの平均ST・平均ST順位・STのばらつきを表示。順位のばらつき・上位3位率・F回数も確認。5走以上ある場合に安定度を判定し、予想への補正は速度と安定性を合わせて最大約1%。ST平均はフライングを除いた有効データで集計し、F回数は別に表示するよ。")

                st.markdown("### 選手の今回会場との相性")
                venue_form_columns = [
                    "枠番", "進入コース", "選手名",
                    "全国出走数", "全国1着率(%)", "全国2連対率(%)", "全国3連対率(%)",
                    "当地出走数", "当地1着率(%)", "当地2連対率(%)", "当地3連対率(%)",
                    "当地同コース出走数", "当地同コース1着率(%)",
                    "当地同コース2連対率(%)", "当地同コース3連対率(%)",
                    "当地同コース比較", "当地評価補正",
                ]
                venue_form_view = ranking[[column for column in venue_form_columns if column in ranking.columns]].copy()
                st.dataframe(venue_form_view, use_container_width=True, hide_index=True)
                st.caption(
                    "全国成績・今回会場成績・今回会場の同じ進入コース成績を比較。"
                    "当地と全国の同コース成績が各5走以上ある場合だけ比較し、予想への補正は最大約1%。"
                    "取得できた過去180日分の履歴を集計しているよ。"
                )

                st.markdown("### 選手の季節別成績")
                season_columns = [
                    "枠番", "進入コース", "選手名", "季節別成績",
                    "今季同コース出走数", "今季同コース1着率(%)",
                    "今季同コース2連対率(%)", "今季同コース3連対率(%)",
                    "今季同コース比較",
                ]
                season_view = ranking[[column for column in season_columns if column in ranking.columns]].copy()
                st.dataframe(season_view, use_container_width=True, hide_index=True)
                st.caption(
                    "過去データ期間内に確認できた季節だけを表示。今季の今回コース成績は5走以上ある場合だけ比較し、"
                    "3連対率を予想へ最大約1%反映するよ。過去180日分では4季すべてのデータが揃わない場合があるよ。"
                )

                st.markdown("### 直近10走の調子")
                recent_columns = [
                    "枠番", "選手名", "直近10走数", "直近10走1着率(%)",
                    "直近10走2連対率(%)", "直近10走3連対率(%)",
                    "直近10走平均ST", "直近10走平均ST順位",
                    "直近10走STばらつき", "直近10走ST順位ばらつき",
                    "直近ST比較", "直近10走F回数", "直近10走ST有効数", "スタート安定度",
                    "直近傾向", "別コース出走数", "別コース3連対率(%)",
                ]
                recent_view = ranking[[column for column in recent_columns if column in ranking.columns]].copy()
                st.dataframe(recent_view, use_container_width=True, hide_index=True)
                st.caption(
                    "直近10走は登録番号ごとの新しい結果から集計。直近5走とその前の5走の3連対率を比べて傾向を表示。"
                    "別コース成績は直近10走のうち今回の進入コース以外で走った成績だよ。"
                    "予想への補正は5走以上ある場合でも小さく8%だけ反映し、10走未満では傾向比較をしないよ。"
                    "スタート補正は直近ST・平均ST順位・順位のばらつき・F回数を使用し、影響は小さく制限しているよ。"
                    "STが早くても順位のばらつきが大きい場合は安定評価を下げる。少数の結果なので参考情報として見てね。"
                )

                st.markdown("### 選手の季節別成績")
                season_columns = [
                    "枠番", "選手名", "季節別成績",
                    "今季同コース出走数", "今季同コース1着率(%)",
                    "今季同コース2連対率(%)", "今季同コース3連対率(%)",
                    "今季同コース比較", "今季同コース評価補正",
                ]
                season_view = ranking[[column for column in season_columns if column in ranking.columns]].copy()
                st.dataframe(season_view, use_container_width=True, hide_index=True)
                st.caption(
                    "過去180日分に含まれる春・夏・秋・冬の選手成績を表示。"
                    "今回の進入コースで今季5走以上あり、通常の同コース成績とも5走以上比較できる場合だけ、"
                    "予想に最大約1%反映するよ。期間内にデータがない季節は表示されないので、少数データは参考にしてね。"
                )

                st.markdown("### 選手の直近30日・90日・180日成績")
                period_columns = [
                    "枠番", "進入コース", "選手名",
                    "直近30日出走数", "直近30日1着率(%)", "直近30日2連対率(%)", "直近30日3連対率(%)",
                    "直近30日同コース出走数", "直近30日同コース1着率(%)",
                    "直近30日同コース2連対率(%)", "直近30日同コース3連対率(%)",
                    "直近90日出走数", "直近90日1着率(%)", "直近90日2連対率(%)", "直近90日3連対率(%)",
                    "直近90日同コース出走数", "直近90日同コース1着率(%)",
                    "直近90日同コース2連対率(%)", "直近90日同コース3連対率(%)",
                    "直近180日出走数", "直近180日1着率(%)", "直近180日2連対率(%)", "直近180日3連対率(%)",
                    "直近180日同コース出走数", "直近180日同コース1着率(%)",
                    "直近180日同コース2連対率(%)", "直近180日同コース3連対率(%)",
                    "直近30日比較", "直近30日評価補正",
                ]
                period_view = ranking[[column for column in period_columns if column in ranking.columns]].copy()
                st.dataframe(period_view, use_container_width=True, hide_index=True)
                st.caption(
                    "各期間の全コース成績と、今回の進入コースに絞った成績を表示。"
                    "30日と180日の同コース成績がそれぞれ5走以上ある場合だけ比較し、予想への補正は最大約1%。"
                    "90日・180日のデータは過去データ取得期間の範囲内で集計するよ。"
                )

                st.markdown("### 各艇の評価ポイント")
                detail_rows = []
                role_rank_columns = {
                    "1着評価順位": ranking["1着評価"].rank(ascending=False, method="min").astype(int),
                    "2着評価順位": ranking["2着評価"].rank(ascending=False, method="min").astype(int),
                    "3着評価順位": ranking["3着評価"].rank(ascending=False, method="min").astype(int),
                }
                for row_index, item in ranking.iterrows():
                    role_scores = {
                        "1着向き": num(item.get("1着評価"), 0),
                        "2着向き": num(item.get("2着評価"), 0),
                        "3着向き": num(item.get("3着評価"), 0),
                    }
                    best_role = max(role_scores, key=role_scores.get)
                    strengths = []
                    concerns = []

                    exhibition_time = num(item.get("展示タイム"))
                    if pd.notna(exhibition_time):
                        if exhibition_time <= num(ranking["展示タイム"].median()):
                            strengths.append("展示タイム")
                        else:
                            concerns.append("展示タイム")
                    else:
                        concerns.append("展示タイム未取得")

                    exhibition_st = num(item.get("展示ST"))
                    if pd.notna(exhibition_st):
                        if exhibition_st <= num(ranking["展示ST"].median()):
                            strengths.append("展示ST")
                        else:
                            concerns.append("展示ST")
                    else:
                        concerns.append("展示ST未取得")

                    motor_rate = num(item.get("モーター2連対率"))
                    if pd.notna(motor_rate):
                        if motor_rate >= num(ranking["モーター2連対率"].median()):
                            strengths.append("モーター")
                        else:
                            concerns.append("モーター")

                    national_rate = num(item.get("全国勝率"))
                    if pd.notna(national_rate):
                        if national_rate >= num(ranking["全国勝率"].median()):
                            strengths.append("全国勝率")
                        else:
                            concerns.append("全国勝率")

                    course_rate = num(item.get("過去同コース3連対率(%)"))
                    if pd.notna(course_rate):
                        if course_rate >= num(ranking["過去同コース3連対率(%)"].median()):
                            strengths.append("同コース実績")
                        else:
                            concerns.append("同コース実績")
                    elif num(item.get("過去同コース出走数"), 0) == 0:
                        concerns.append("同コース実績データなし")

                    position_ranks = {
                        label: int(rank_series.loc[row_index])
                        for label, rank_series in role_rank_columns.items()
                    }
                    detail_rows.append({
                        "艇番": f"{int(item['枠番'])}号艇",
                        "選手名": item["選手名"],
                        "進入コース": f"{int(item['進入コース'])}コース",
                        "着順の傾向": best_role,
                        "1着評価順位": f"{position_ranks['1着評価順位']}位",
                        "2着評価順位": f"{position_ranks['2着評価順位']}位",
                        "3着評価順位": f"{position_ranks['3着評価順位']}位",
                        "評価が上がる材料": "・".join(strengths) if strengths else "目立つ材料なし",
                        "注意したい材料": "・".join(concerns) if concerns else "比較項目に大きな弱点なし",
                    })
                st.dataframe(
                    pd.DataFrame(detail_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "1着・2着・3着評価順位は今回の6艇内での比較だよ。順位が小さいほど、その着順の評価が高いよ。"
                    "評価が上がる材料・注意したい材料は展示、モーター、選手成績、同コース実績を6艇内で比較した目安で、"
                    "実際の着順確率や展開を保証するものではないよ。"
                )

                st.markdown("### 進入変更・前付けの影響チェック")
                entry_changes = ranking[ranking["枠番"] != ranking["進入コース"]][
                    ["枠番", "進入コース", "選手名"]
                ].copy()
                if entry_changes.empty:
                    st.success("今回のデータでは、枠番と進入コースの変更は確認されていないよ。")
                else:
                    entry_changes = entry_changes.rename(columns={
                        "枠番": "艇番（買い目の数字）",
                        "進入コース": "実際の進入コース",
                    })
                    st.warning("進入変更あり。買い目の数字は艇番のままだけど、選手評価とコース傾向の計算には実際の進入コースを使っているよ。")
                    st.dataframe(entry_changes, use_container_width=True, hide_index=True)
                    changed_boats = set(
                        int(value) for value in ranking.loc[
                            ranking["枠番"] != ranking["進入コース"], "枠番"
                        ].tolist()
                    )
                    affected_rows = []
                    all_recommended = (
                        list(st.session_state["last_main"])
                        + list(st.session_state["last_upset"])
                    )
                    for combo, probability in all_recommended:
                        involved = [boat for boat in combo if int(boat) in changed_boats]
                        if involved:
                            descriptions = []
                            for boat in involved:
                                row = ranking[ranking["枠番"] == boat].iloc[0]
                                descriptions.append(
                                    f"{int(boat)}号艇（{int(row['進入コース'])}コース進入）"
                                )
                            affected_rows.append({
                                "3連単": "-".join(map(str, combo)),
                                "進入変更のある艇": "、".join(descriptions),
                            })
                    if affected_rows:
                        st.write("進入変更のある艇を含む本線・穴候補")
                        st.dataframe(
                            pd.DataFrame(affected_rows),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("本線・穴候補には、進入変更のある艇は含まれていないよ。")
                st.caption("進入変更が直前に発生・変更された場合は、最新の公式展示進入を確認してから予想し直してね。")

                st.markdown("### 予想の偏り・弱点チェック")
                audit_rows = []
                main_bets = st.session_state["last_main"]
                first_course_rows = ranking[ranking["進入コース"] == 1]
                if not first_course_rows.empty and main_bets:
                    first_course_boat = int(first_course_rows.iloc[0]["枠番"])
                    first_count = sum(1 for combo, _ in main_bets if int(combo[0]) == first_course_boat)
                    first_share = first_count / len(main_bets) * 100
                    if first_share >= 75:
                        status = "注意：1着候補が集中"
                        detail = f"{first_course_boat}号艇が本線の{len(main_bets)}点中{first_count}点（{first_share:.0f}%）で1着。逃げ以外の展開も見直してね。"
                    elif first_share <= 25:
                        status = "確認：1コースの1着が少なめ"
                        detail = f"{first_course_boat}号艇が1着の本線は{first_count}/{len(main_bets)}点。1コース評価と他艇の評価を再確認。"
                    else:
                        status = "大きな偏りなし"
                        detail = f"{first_course_boat}号艇が1着の本線は{first_count}/{len(main_bets)}点（{first_share:.0f}%）。"
                    audit_rows.append({"チェック項目": "1コース艇への1着集中", "判定": status, "確認内容": detail})

                late_st_boats = []
                for _, boat in ranking.iterrows():
                    avg_st = num(boat.get("平均ST"))
                    show_st = num(boat.get("展示ST"))
                    if pd.notna(avg_st) and pd.notna(show_st) and show_st - avg_st >= 0.04:
                        late_st_boats.append(f"{int(boat['枠番'])}号艇（平均{avg_st:.2f}→展示{show_st:.2f}）")
                audit_rows.append({
                    "チェック項目": "展示STと平均STの差",
                    "判定": "注意：展示STが平均より遅い艇あり" if late_st_boats else "大きな差は未検出",
                    "確認内容": "／".join(late_st_boats) if late_st_boats else "平均STより0.04以上遅い展示STは見つからなかったよ（欠損データは比較対象外）。",
                })

                player_motor_conflicts = []
                if "全国勝率" in ranking.columns and "モーター2連対率" in ranking.columns:
                    player_rank = ranking["全国勝率"].rank(ascending=False, method="min")
                    motor_rank = ranking["モーター2連対率"].rank(ascending=False, method="min")
                    for idx, boat in ranking.iterrows():
                        if pd.notna(player_rank.loc[idx]) and pd.notna(motor_rank.loc[idx]):
                            gap = abs(int(player_rank.loc[idx]) - int(motor_rank.loc[idx]))
                            if gap >= 3:
                                player_motor_conflicts.append(
                                    f"{int(boat['枠番'])}号艇（選手成績{int(player_rank.loc[idx])}位／モーター{int(motor_rank.loc[idx])}位）"
                                )
                audit_rows.append({
                    "チェック項目": "選手成績とモーター成績の差",
                    "判定": "注意：評価に差がある艇あり" if player_motor_conflicts else "大きな順位差は未検出",
                    "確認内容": "／".join(player_motor_conflicts) if player_motor_conflicts else "全国勝率とモーター2連対率の順位差が3位以上の艇は見つからなかったよ。",
                })

                missing_exhibition = int((ranking["展示タイム"].isna() | ranking["展示ST"].isna()).sum())
                missing_motor = int(ranking["モーター2連対率"].isna().sum())
                changed_boat_count = int((ranking["枠番"] != ranking["進入コース"]).sum())
                missing_notes = []
                if missing_exhibition:
                    missing_notes.append(f"展示タイム・展示STのどちらかが未取得 {missing_exhibition}艇")
                if missing_motor:
                    missing_notes.append(f"モーター2連対率が未取得 {missing_motor}艇")
                if changed_boat_count:
                    missing_notes.append(f"進入変更 {changed_boat_count}艇")
                audit_rows.append({
                    "チェック項目": "データ不足・進入変更",
                    "判定": "注意あり" if missing_notes else "確認できる範囲で問題なし",
                    "確認内容": "／".join(missing_notes) if missing_notes else "展示・モーターの主要データ欠損や進入変更は見つからなかったよ。",
                })
                st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
                st.caption(
                    "このチェックは予想の偏りや確認漏れを見つける補助機能だよ。"
                    "警告が出ても買い目が間違いとは限らず、警告がなくても的中を保証しないよ。"
                )

                # 本線・穴候補の買い目に各艇が何着で何回登場するかを集計
                st.markdown("### 買い目の艇別登場バランス")
                appearance_rows = []
                main_combo_list = list(st.session_state.get("last_main", []))
                upset_combo_list = list(st.session_state.get("last_upset", []))
                for _, boat in ranking.sort_values("枠番").iterrows():
                    boat_no = int(boat["枠番"])
                    main_counts = [0, 0, 0]
                    upset_counts = [0, 0, 0]
                    for combo, _ in main_combo_list:
                        for pos, number in enumerate(combo):
                            if int(number) == boat_no:
                                main_counts[pos] += 1
                    for combo, _ in upset_combo_list:
                        for pos, number in enumerate(combo):
                            if int(number) == boat_no:
                                upset_counts[pos] += 1
                    appearance_rows.append({
                        "艇番": f"{boat_no}号艇",
                        "本線1着": main_counts[0],
                        "本線2着": main_counts[1],
                        "本線3着": main_counts[2],
                        "穴候補1着": upset_counts[0],
                        "穴候補2着": upset_counts[1],
                        "穴候補3着": upset_counts[2],
                    })
                if appearance_rows:
                    st.dataframe(
                        pd.DataFrame(appearance_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(
                        "本線・穴候補それぞれで、各艇が1着・2着・3着に何回含まれるかを数えたものだよ。"
                        "登場回数は買い目の組み立て状況を示すだけで、的中確率や推奨資金配分ではないよ。"
                    )

                # 本線・穴候補それぞれで、着順ごとの艇の偏りを要約
                st.markdown("#### 着順別の買い目集中チェック")
                position_summary = []
                for group_label, combo_group in [
                    ("本線", main_combo_list),
                    ("穴候補", upset_combo_list),
                ]:
                    if not combo_group:
                        continue
                    for pos, pos_label in enumerate(["1着", "2着", "3着"]):
                        counts = pd.Series([int(combo[0][pos]) for combo in combo_group]).value_counts()
                        if counts.empty:
                            continue
                        leading_boat = int(counts.index[0])
                        leading_count = int(counts.iloc[0])
                        share = leading_count / len(combo_group) * 100
                        if share >= 70:
                            concentration = "集中"
                        elif share >= 40:
                            concentration = "やや集中"
                        else:
                            concentration = "分散"
                        position_summary.append({
                            "買い目区分": group_label,
                            "着順": pos_label,
                            "最も多い艇": f"{leading_boat}号艇",
                            "登場点数": f"{leading_count}/{len(combo_group)}点",
                            "割合(%)": round(share, 1),
                            "偏り": concentration,
                        })
                if position_summary:
                    st.dataframe(
                        pd.DataFrame(position_summary),
                        use_container_width=True,
                        hide_index=True,
                    )
                st.caption("各買い目の同じ着順に、どの艇が何割含まれるかを集計したものだよ。集中度は買い目構成の目安で、的中確率ではないよ。")

                st.markdown("### 本線 3連単")
                main_data = pd.DataFrame([
                    {"順位": i, "3連単": "-".join(map(str, combo)), "参考評価(%)": round(prob, 2)}
                    for i, (combo, prob) in enumerate(st.session_state["last_main"], 1)
                ])
                st.dataframe(main_data, use_container_width=True, hide_index=True)

                # 本線の各買い目について、強みと不安材料を同じ基準で確認できるようにする。
                st.markdown("#### 本線買い目の強み・不安材料")
                main_reason_rows = []
                for combo, probability in st.session_state["last_main"]:
                    label = "-".join(map(str, combo))
                    main_reason_rows.append({
                        "3連単": label,
                        "参考評価(%)": round(probability, 2),
                        "強み": st.session_state.get("last_combo_strengths", {}).get(label, "確認中"),
                        "不安材料": st.session_state.get("last_combo_risks", {}).get(label, "確認中"),
                        "評価の根拠": st.session_state.get("last_combo_reasons", {}).get(label, "評価データを確認中"),
                    })
                if main_reason_rows:
                    st.dataframe(pd.DataFrame(main_reason_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("本線買い目がまだないよ。")
                st.caption("本線についても強みと不安材料をセットで表示するよ。参考評価は的中率ではなく、買い目同士を比べるための相対値だよ。")

                # 本線上位買い目への評価集中度を確認
                if not main_data.empty:
                    main_values = main_data["参考評価(%)"].astype(float).tolist()
                    top_three_sum = sum(main_values[:3])
                    all_main_sum = sum(main_values)
                    top_three_share = top_three_sum / all_main_sum * 100 if all_main_sum > 0 else 0.0
                    st.markdown("#### 本線買い目の評価集中度")
                    metric_cols = st.columns(2)
                    metric_cols[0].metric("上位3点の評価割合", f"{top_three_share:.1f}%")
                    metric_cols[1].metric("本線全体の参考評価合計", f"{all_main_sum:.1f}%")
                    if top_three_share >= 50:
                        st.info("上位3点に評価が集まっている構成だよ。")
                    elif top_three_share >= 35:
                        st.info("上位3点と残りの買い目に、ほどよく評価が分かれている構成だよ。")
                    else:
                        st.info("評価が複数の買い目に分散している構成だよ。")
                    st.caption("これは表示中の本線買い目内での評価配分。的中確率や資金配分を示すものではないよ。")

                upset_data = pd.DataFrame([
                    {"順位": i, "3連単": "-".join(map(str, combo)), "参考評価(%)": round(prob, 2)}
                    for i, (combo, prob) in enumerate(st.session_state.get("last_upset", []), 1)
                ])
                # 本線の1着艇ごとに、2・3着の組み合わせ構成を確認
                st.markdown("#### 1着候補ごとの本線買い目")
                first_group_rows = []
                for boat_no in sorted({int(combo[0]) for combo, _ in st.session_state.get("last_main", [])}):
                    group = [(combo, prob) for combo, prob in st.session_state.get("last_main", []) if int(combo[0]) == boat_no]
                    group.sort(key=lambda item: item[1], reverse=True)
                    first_group_rows.append({
                        "1着候補": f"{boat_no}号艇",
                        "本線点数": len(group),
                        "2・3着の組み合わせ": "、".join("-".join(map(str, combo[1:])) for combo, _ in group),
                        "最高評価(%)": round(group[0][1], 2),
                    })
                if first_group_rows:
                    st.dataframe(
                        pd.DataFrame(first_group_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("本線買い目がまだないよ。")
                st.caption("各1着候補を軸にした本線の2・3着候補を一覧にしたものだよ。評価は買い目内の相対的な参考値だよ。")

                # 本線と穴候補で、1着軸に選ばれた艇の違いを比較
                st.markdown("#### 本線・穴候補の1着軸比較")
                main_combos = st.session_state.get("last_main", [])
                upset_combos = st.session_state.get("last_upset", [])
                main_first_counts = {}
                upset_first_counts = {}
                for combo, _ in main_combos:
                    if len(combo) == 3:
                        boat_no = int(combo[0])
                        main_first_counts[boat_no] = main_first_counts.get(boat_no, 0) + 1
                for combo, _ in upset_combos:
                    if len(combo) == 3:
                        boat_no = int(combo[0])
                        upset_first_counts[boat_no] = upset_first_counts.get(boat_no, 0) + 1
                total_main_first = sum(main_first_counts.values())
                total_upset_first = sum(upset_first_counts.values())
                first_axis_rows = []
                for boat_no in range(1, 7):
                    main_count = main_first_counts.get(boat_no, 0)
                    upset_count = upset_first_counts.get(boat_no, 0)
                    if main_count or upset_count:
                        first_axis_rows.append({
                            "艇番": f"{boat_no}号艇",
                            "本線の1着軸点数": main_count,
                            "本線内割合(%)": round(main_count / total_main_first * 100, 1) if total_main_first else 0.0,
                            "穴候補の1着軸点数": upset_count,
                            "穴候補内割合(%)": round(upset_count / total_upset_first * 100, 1) if total_upset_first else 0.0,
                            "見方": "両方に登場" if main_count and upset_count else ("本線のみ" if main_count else "穴候補のみ"),
                        })
                if first_axis_rows:
                    st.dataframe(pd.DataFrame(first_axis_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("比較できる買い目がまだないよ。")
                st.caption("本線・穴候補それぞれの買い目内で、1着軸として何点使われたかの比較だよ。割合は的中確率や実際の勝率ではないよ。")

                # 本線・穴候補それぞれで、各艇が1〜3着に何回登場するか比較
                st.markdown("#### 本線・穴候補の艇別着順登場回数")
                position_rows = []
                for boat_no in range(1, 7):
                    row = {"艇番": f"{boat_no}号艇"}
                    for label, combos in [("本線", main_combos), ("穴候補", upset_combos)]:
                        for pos, pos_label in enumerate(["1着", "2着", "3着"]):
                            count = sum(1 for combo, _ in combos if len(combo) == 3 and int(combo[pos]) == boat_no)
                            row[f"{label}{pos_label}"] = count
                    position_rows.append(row)
                if main_combos or upset_combos:
                    st.dataframe(pd.DataFrame(position_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("比較できる買い目がまだないよ。")
                st.caption("各艇が買い目の中で何着候補として使われているかを数えたものだよ。登場回数は実際の着順確率を示すものではないよ。")

                # 本線と穴候補に共通する2艇の組み合わせを比較
                st.markdown("#### 本線・穴候補で共通する2艇ペア")
                def count_boat_pairs(combos):
                    counts = {}
                    for combo, _ in combos:
                        if len(combo) == 3:
                            pair = tuple(sorted((int(combo[0]), int(combo[1]))))
                            counts[pair] = counts.get(pair, 0) + 1
                    return counts
                main_pair_counts = count_boat_pairs(main_combos)
                upset_pair_counts = count_boat_pairs(upset_combos)
                shared_pair_rows = []
                for pair in sorted(set(main_pair_counts) | set(upset_pair_counts)):
                    m_count = main_pair_counts.get(pair, 0)
                    u_count = upset_pair_counts.get(pair, 0)
                    if m_count and u_count:
                        status = "両方に登場"
                    elif m_count:
                        status = "本線のみ"
                    else:
                        status = "穴候補のみ"
                    shared_pair_rows.append({
                        "2艇ペア": f"{pair[0]}号艇・{pair[1]}号艇",
                        "本線での登場点数": m_count,
                        "穴候補での登場点数": u_count,
                        "判定": status,
                    })
                if shared_pair_rows:
                    st.dataframe(pd.DataFrame(shared_pair_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("比較できる2艇ペアがまだないよ。")
                st.caption("1着・2着の2艇を着順に関係なく集計しているよ。同じペアでも着順が違う場合があるので、的中確率を示すものではないよ。")

                # 1着→2着の順番まで含めて、本線と穴候補を比較
                st.markdown("#### 本線・穴候補の1着→2着ペア比較")
                def count_ordered_first_second(combos):
                    counts = {}
                    for combo, _ in combos:
                        if len(combo) == 3:
                            pair = (int(combo[0]), int(combo[1]))
                            counts[pair] = counts.get(pair, 0) + 1
                    return counts
                main_ordered_pairs = count_ordered_first_second(main_combos)
                upset_ordered_pairs = count_ordered_first_second(upset_combos)
                ordered_pair_rows = []
                for pair in sorted(set(main_ordered_pairs) | set(upset_ordered_pairs)):
                    m_count = main_ordered_pairs.get(pair, 0)
                    u_count = upset_ordered_pairs.get(pair, 0)
                    ordered_pair_rows.append({
                        "1着→2着": f"{pair[0]}号艇 → {pair[1]}号艇",
                        "本線の登場点数": m_count,
                        "穴候補の登場点数": u_count,
                        "判定": "両方に登場" if m_count and u_count else ("本線のみ" if m_count else "穴候補のみ"),
                    })
                if ordered_pair_rows:
                    st.dataframe(pd.DataFrame(ordered_pair_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("比較できる1着→2着ペアがまだないよ。")
                st.caption("こちらは1着と2着の順番を区別した集計だよ。登場点数は実際の的中確率を示すものではないよ。")

                # 2着→3着の組み合わせを本線・穴候補で比較
                st.markdown("#### 本線・穴候補の2着→3着ペア比較")
                def count_ordered_second_third(combos):
                    counts = {}
                    for combo, _ in combos:
                        if len(combo) == 3:
                            pair = (int(combo[1]), int(combo[2]))
                            counts[pair] = counts.get(pair, 0) + 1
                    return counts
                main_second_third = count_ordered_second_third(main_combos)
                upset_second_third = count_ordered_second_third(upset_combos)
                second_third_rows = []
                for pair in sorted(set(main_second_third) | set(upset_second_third)):
                    m_count = main_second_third.get(pair, 0)
                    u_count = upset_second_third.get(pair, 0)
                    second_third_rows.append({
                        "2着→3着": f"{pair[0]}号艇 → {pair[1]}号艇",
                        "本線の登場点数": m_count,
                        "穴候補の登場点数": u_count,
                        "判定": "両方に登場" if m_count and u_count else ("本線のみ" if m_count else "穴候補のみ"),
                    })
                if second_third_rows:
                    st.dataframe(pd.DataFrame(second_third_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("比較できる2着→3着ペアがまだないよ。")
                st.caption("2着と3着の順番を区別して集計しているよ。登場点数は実際の的中確率を示すものではないよ。")

                # 1着→3着の組み合わせを本線・穴候補で比較
                st.markdown("#### 本線・穴候補の1着→3着ペア比較")
                def count_ordered_first_third(combos):
                    counts = {}
                    for combo, _ in combos:
                        if len(combo) == 3:
                            pair = (int(combo[0]), int(combo[2]))
                            counts[pair] = counts.get(pair, 0) + 1
                    return counts
                main_first_third = count_ordered_first_third(main_combos)
                upset_first_third = count_ordered_first_third(upset_combos)
                first_third_rows = []
                for pair in sorted(set(main_first_third) | set(upset_first_third)):
                    m_count = main_first_third.get(pair, 0)
                    u_count = upset_first_third.get(pair, 0)
                    first_third_rows.append({
                        "1着→3着": f"{pair[0]}号艇 → {pair[1]}号艇",
                        "本線の登場点数": m_count,
                        "穴候補の登場点数": u_count,
                        "判定": "両方に登場" if m_count and u_count else ("本線のみ" if m_count else "穴候補のみ"),
                    })
                if first_third_rows:
                    st.dataframe(pd.DataFrame(first_third_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("比較できる1着→3着ペアがまだないよ。")
                st.caption("1着と3着の組み合わせを順番つきで集計しているよ。登場点数は実際の的中確率を示すものではないよ。")

                # 本線と穴候補の3連単買い目そのものの重複を比較
                st.markdown("#### 本線・穴候補の3連単買い目重複チェック")
                main_combo_counts = {}
                upset_combo_counts = {}
                for combo, _ in main_combos:
                    key = tuple(int(x) for x in combo)
                    main_combo_counts[key] = main_combo_counts.get(key, 0) + 1
                for combo, _ in upset_combos:
                    key = tuple(int(x) for x in combo)
                    upset_combo_counts[key] = upset_combo_counts.get(key, 0) + 1
                shared_combos = sorted(set(main_combo_counts) & set(upset_combo_counts))
                overlap_cols = st.columns(3)
                overlap_cols[0].metric("本線の買い目数", len(main_combo_counts))
                overlap_cols[1].metric("穴候補の買い目数", len(upset_combo_counts))
                overlap_cols[2].metric("両方にある買い目", len(shared_combos))
                if shared_combos:
                    overlap_rows = []
                    for combo in shared_combos:
                        overlap_rows.append({
                            "共通する3連単": f"{combo[0]}-{combo[1]}-{combo[2]}",
                            "本線の登場回数": main_combo_counts[combo],
                            "穴候補の登場回数": upset_combo_counts[combo],
                        })
                    st.dataframe(pd.DataFrame(overlap_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("本線と穴候補に完全一致する3連単買い目はないよ。")
                main_only = len(set(main_combo_counts) - set(upset_combo_counts))
                upset_only = len(set(upset_combo_counts) - set(main_combo_counts))
                st.caption(f"本線だけの買い目は{main_only}点、穴候補だけの買い目は{upset_only}点だよ。登場回数は買い目リスト内の重複数で、的中確率ではないよ。")

                # 1着艇ごとの参考評価合計を本線・穴候補で比較
                st.markdown("#### 1着艇ごとの参考評価合計")
                main_first_eval = {}
                upset_first_eval = {}
                main_first_count = {}
                upset_first_count = {}
                for combo, score in main_combos:
                    if len(combo) == 3:
                        boat = int(combo[0])
                        main_first_eval[boat] = main_first_eval.get(boat, 0.0) + float(score)
                        main_first_count[boat] = main_first_count.get(boat, 0) + 1
                for combo, score in upset_combos:
                    if len(combo) == 3:
                        boat = int(combo[0])
                        upset_first_eval[boat] = upset_first_eval.get(boat, 0.0) + float(score)
                        upset_first_count[boat] = upset_first_count.get(boat, 0) + 1
                first_eval_rows = []
                for boat in range(1, 7):
                    m_eval = main_first_eval.get(boat, 0.0)
                    u_eval = upset_first_eval.get(boat, 0.0)
                    m_count = main_first_count.get(boat, 0)
                    u_count = upset_first_count.get(boat, 0)
                    if m_eval > 0 or u_eval > 0:
                        first_eval_rows.append({
                            "1着艇": f"{boat}号艇",
                            "本線の買い目数": m_count,
                            "本線の評価合計": round(m_eval, 2),
                            "本線の1点平均": round(m_eval / m_count, 2) if m_count else 0.0,
                            "穴候補の買い目数": u_count,
                            "穴候補の評価合計": round(u_eval, 2),
                            "穴候補の1点平均": round(u_eval / u_count, 2) if u_count else 0.0,
                            "評価合計が高い側": "本線" if m_eval > u_eval else ("穴候補" if u_eval > m_eval else "同じ"),
                        })
                if first_eval_rows:
                    st.dataframe(pd.DataFrame(first_eval_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("1着艇ごとの参考評価を集計できる買い目がないよ。")
                st.caption("参考評価の合計は買い目内の相対的な評価値で、実際の的中確率や払戻期待値ではないよ。")

                # 2着艇ごとの買い目数と参考評価を比較
                st.markdown("#### 2着艇ごとの買い目数・1点平均評価")
                main_second_eval = {}
                upset_second_eval = {}
                main_second_count = {}
                upset_second_count = {}
                for combo, score in main_combos:
                    if len(combo) == 3:
                        boat = int(combo[1])
                        main_second_eval[boat] = main_second_eval.get(boat, 0.0) + float(score)
                        main_second_count[boat] = main_second_count.get(boat, 0) + 1
                for combo, score in upset_combos:
                    if len(combo) == 3:
                        boat = int(combo[1])
                        upset_second_eval[boat] = upset_second_eval.get(boat, 0.0) + float(score)
                        upset_second_count[boat] = upset_second_count.get(boat, 0) + 1
                second_eval_rows = []
                for boat in range(1, 7):
                    m_eval = main_second_eval.get(boat, 0.0)
                    u_eval = upset_second_eval.get(boat, 0.0)
                    m_count = main_second_count.get(boat, 0)
                    u_count = upset_second_count.get(boat, 0)
                    if m_eval > 0 or u_eval > 0:
                        second_eval_rows.append({
                            "2着艇": f"{boat}号艇",
                            "本線の買い目数": m_count,
                            "本線の評価合計": round(m_eval, 2),
                            "本線の1点平均": round(m_eval / m_count, 2) if m_count else 0.0,
                            "穴候補の買い目数": u_count,
                            "穴候補の評価合計": round(u_eval, 2),
                            "穴候補の1点平均": round(u_eval / u_count, 2) if u_count else 0.0,
                        })
                if second_eval_rows:
                    st.dataframe(pd.DataFrame(second_eval_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("2着艇ごとの参考評価を集計できる買い目がないよ。")
                st.caption("参考評価は買い目内の相対評価で、実際の的中確率ではないよ。")

                # 3着艇ごとの買い目数と参考評価を比較
                st.markdown("#### 3着艇ごとの買い目数・1点平均評価")
                main_third_eval = {}
                upset_third_eval = {}
                main_third_count = {}
                upset_third_count = {}
                for combo, score in main_combos:
                    if len(combo) == 3:
                        boat = int(combo[2])
                        main_third_eval[boat] = main_third_eval.get(boat, 0.0) + float(score)
                        main_third_count[boat] = main_third_count.get(boat, 0) + 1
                for combo, score in upset_combos:
                    if len(combo) == 3:
                        boat = int(combo[2])
                        upset_third_eval[boat] = upset_third_eval.get(boat, 0.0) + float(score)
                        upset_third_count[boat] = upset_third_count.get(boat, 0) + 1
                third_eval_rows = []
                for boat in range(1, 7):
                    m_eval = main_third_eval.get(boat, 0.0)
                    u_eval = upset_third_eval.get(boat, 0.0)
                    m_count = main_third_count.get(boat, 0)
                    u_count = upset_third_count.get(boat, 0)
                    if m_eval > 0 or u_eval > 0:
                        third_eval_rows.append({
                            "3着艇": f"{boat}号艇",
                            "本線の買い目数": m_count,
                            "本線の評価合計": round(m_eval, 2),
                            "本線の1点平均": round(m_eval / m_count, 2) if m_count else 0.0,
                            "穴候補の買い目数": u_count,
                            "穴候補の評価合計": round(u_eval, 2),
                            "穴候補の1点平均": round(u_eval / u_count, 2) if u_count else 0.0,
                        })
                if third_eval_rows:
                    st.dataframe(pd.DataFrame(third_eval_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("3着艇ごとの参考評価を集計できる買い目がないよ。")
                st.caption("参考評価は買い目内の相対評価で、実際の的中確率ではないよ。")

                # 各着順で何艇をカバーしているかを一覧化
                st.markdown("#### 本線・穴候補の着順別カバー範囲")
                coverage_rows = []
                for position, position_label in [(0, "1着"), (1, "2着"), (2, "3着")]:
                    main_boats = sorted({int(combo[position]) for combo, _ in main_combos if len(combo) == 3})
                    upset_boats = sorted({int(combo[position]) for combo, _ in upset_combos if len(combo) == 3})
                    coverage_rows.append({
                        "着順": position_label,
                        "本線で登場する艇": "・".join(f"{b}号艇" for b in main_boats) if main_boats else "なし",
                        "本線のカバー数": f"{len(main_boats)}/6",
                        "穴候補で登場する艇": "・".join(f"{b}号艇" for b in upset_boats) if upset_boats else "なし",
                        "穴候補のカバー数": f"{len(upset_boats)}/6",
                        "本線で未登場": "・".join(f"{b}号艇" for b in range(1, 7) if b not in main_boats) or "なし",
                        "穴候補で未登場": "・".join(f"{b}号艇" for b in range(1, 7) if b not in upset_boats) or "なし",
                    })
                st.dataframe(pd.DataFrame(coverage_rows), use_container_width=True, hide_index=True)
                st.caption("カバー範囲は買い目に含まれる艇の種類を示すだけで、各艇の着順確率や買い目の的中率ではないよ。")

                # 2着・3着が同じで、1着候補だけ異なる買い目を抽出
                st.markdown("#### 2・3着固定で比較する1着候補")
                main_tail_groups = {}
                upset_tail_groups = {}
                for combo, _ in main_combos:
                    if len(combo) == 3:
                        tail = (int(combo[1]), int(combo[2]))
                        main_tail_groups.setdefault(tail, set()).add(int(combo[0]))
                for combo, _ in upset_combos:
                    if len(combo) == 3:
                        tail = (int(combo[1]), int(combo[2]))
                        upset_tail_groups.setdefault(tail, set()).add(int(combo[0]))
                tail_compare_rows = []
                for tail in sorted(set(main_tail_groups) | set(upset_tail_groups)):
                    main_firsts = main_tail_groups.get(tail, set())
                    upset_firsts = upset_tail_groups.get(tail, set())
                    if main_firsts and upset_firsts:
                        tail_compare_rows.append({
                            "2着→3着": f"{tail[0]}号艇 → {tail[1]}号艇",
                            "本線の1着候補": "・".join(f"{b}号艇" for b in sorted(main_firsts)),
                            "穴候補の1着候補": "・".join(f"{b}号艇" for b in sorted(upset_firsts)),
                            "共通する1着候補": "・".join(f"{b}号艇" for b in sorted(main_firsts & upset_firsts)) or "なし",
                            "異なる1着候補": "・".join(f"{b}号艇" for b in sorted(main_firsts ^ upset_firsts)) or "なし",
                        })
                if tail_compare_rows:
                    st.dataframe(pd.DataFrame(tail_compare_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("2着・3着が同じで本線と穴候補の両方にある組み合わせはないよ。")
                st.caption("2着・3着を固定して1着候補の違いを比べているよ。表示は買い目構成の比較で、的中確率ではないよ。")

                # 1着・2着固定で3着候補の違いを比較
                st.markdown("#### 1・2着固定で比較する3着候補")
                main_head_groups = {}
                upset_head_groups = {}
                for combo, _ in main_combos:
                    if len(combo) == 3:
                        head = (int(combo[0]), int(combo[1]))
                        main_head_groups.setdefault(head, set()).add(int(combo[2]))
                for combo, _ in upset_combos:
                    if len(combo) == 3:
                        head = (int(combo[0]), int(combo[1]))
                        upset_head_groups.setdefault(head, set()).add(int(combo[2]))
                head_compare_rows = []
                for head in sorted(set(main_head_groups) | set(upset_head_groups)):
                    main_thirds = main_head_groups.get(head, set())
                    upset_thirds = upset_head_groups.get(head, set())
                    if main_thirds and upset_thirds:
                        head_compare_rows.append({
                            "1着→2着": f"{head[0]}号艇 → {head[1]}号艇",
                            "本線の3着候補": "・".join(f"{b}号艇" for b in sorted(main_thirds)),
                            "穴候補の3着候補": "・".join(f"{b}号艇" for b in sorted(upset_thirds)),
                            "共通する3着候補": "・".join(f"{b}号艇" for b in sorted(main_thirds & upset_thirds)) or "なし",
                            "異なる3着候補": "・".join(f"{b}号艇" for b in sorted(main_thirds ^ upset_thirds)) or "なし",
                        })
                if head_compare_rows:
                    st.dataframe(pd.DataFrame(head_compare_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("1着・2着が同じで本線と穴候補の両方にある組み合わせはないよ。")
                st.caption("1着・2着を固定して3着候補の違いを比べているよ。表示は買い目構成の比較で、的中確率ではないよ。")

                # 1着・3着固定で2着候補の違いを比較
                st.markdown("#### 1・3着固定で比較する2着候補")
                main_head_tail_groups = {}
                upset_head_tail_groups = {}
                for combo, _ in main_combos:
                    if len(combo) == 3:
                        key = (int(combo[0]), int(combo[2]))
                        main_head_tail_groups.setdefault(key, set()).add(int(combo[1]))
                for combo, _ in upset_combos:
                    if len(combo) == 3:
                        key = (int(combo[0]), int(combo[2]))
                        upset_head_tail_groups.setdefault(key, set()).add(int(combo[1]))
                head_tail_compare_rows = []
                for key in sorted(set(main_head_tail_groups) | set(upset_head_tail_groups)):
                    main_seconds = main_head_tail_groups.get(key, set())
                    upset_seconds = upset_head_tail_groups.get(key, set())
                    if main_seconds and upset_seconds:
                        head_tail_compare_rows.append({
                            "1着→3着": f"{key[0]}号艇 → {key[1]}号艇",
                            "本線の2着候補": "・".join(f"{b}号艇" for b in sorted(main_seconds)),
                            "穴候補の2着候補": "・".join(f"{b}号艇" for b in sorted(upset_seconds)),
                            "共通する2着候補": "・".join(f"{b}号艇" for b in sorted(main_seconds & upset_seconds)) or "なし",
                            "異なる2着候補": "・".join(f"{b}号艇" for b in sorted(main_seconds ^ upset_seconds)) or "なし",
                        })
                if head_tail_compare_rows:
                    st.dataframe(pd.DataFrame(head_tail_compare_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("1着・3着が同じで本線と穴候補の両方にある組み合わせはないよ。")
                st.caption("1着・3着を固定して2着候補の違いを比べているよ。表示は買い目構成の比較で、的中確率ではないよ。")

                st.markdown("#### 穴候補買い目の評価集中度")
                if not upset_data.empty:
                    upset_values = upset_data["参考評価(%)"].astype(float).tolist()
                    upset_top_three = sum(upset_values[:3])
                    upset_total = sum(upset_values)
                    upset_share = upset_top_three / upset_total * 100 if upset_total > 0 else 0.0
                    upset_cols = st.columns(2)
                    upset_cols[0].metric("穴候補上位3点の評価割合", f"{upset_share:.1f}%")
                    upset_cols[1].metric("穴候補全体の参考評価合計", f"{upset_total:.1f}%")
                    if upset_share >= 50:
                        st.info("穴候補も上位3点に評価が集まっている構成だよ。")
                    elif upset_share >= 35:
                        st.info("穴候補の評価は上位と残りに分かれている構成だよ。")
                    else:
                        st.info("穴候補の評価が複数の買い目に分散している構成だよ。")
                else:
                    st.caption("今回は穴候補の買い目がないよ。")
                st.caption("穴候補の買い目内での評価配分で、オッズ・人気・的中確率を示すものではないよ。")

                st.markdown("### 買い目の根拠")
                reason_rows = []
                for combo, probability in st.session_state["last_main"]:
                    label = "-".join(map(str, combo))
                    reason_rows.append({
                        "3連単": label,
                        "参考評価(%)": round(probability, 2),
                        "強み": st.session_state.get("last_combo_strengths", {}).get(label, "確認中"),
                        "不安材料": st.session_state.get("last_combo_risks", {}).get(label, "確認中"),
                        "評価の根拠": st.session_state.get("last_combo_reasons", {}).get(label, "評価データを確認中"),
                    })
                st.dataframe(pd.DataFrame(reason_rows), use_container_width=True, hide_index=True)

                st.markdown("#### 買い目ごとの着順別の理由")
                detailed_reason_rows = []
                saved_ranking = st.session_state["last_ranking"].set_index("枠番")
                for combo, probability in st.session_state["last_main"]:
                    for position, boat_no in enumerate(combo, 1):
                        item = saved_ranking.loc[int(boat_no)]
                        role_col = {1: "1着評価", 2: "2着評価", 3: "3着評価"}[position]
                        role_rank = int(
                            st.session_state["last_ranking"]
                            .set_index("枠番")[role_col]
                            .rank(ascending=False, method="min")
                            .loc[int(boat_no)]
                        )
                        details = {
                            "3連単": "-".join(map(str, combo)),
                            "着順": f"{position}着",
                            "艇・選手": f"{int(boat_no)}号艇 {item['選手名']}",
                            "進入コース": f"{int(item['進入コース'])}コース",
                            "着順評価": f"{role_rank}位／6艇（{num(item.get(role_col), 0):.3f}）",
                        }
                        evidence = []
                        for column, label, suffix, digits in [
                            ("全国勝率", "全国勝率", "", 2),
                            ("当地勝率", "当地勝率", "", 2),
                            ("モーター2連対率", "モーター2連対率", "%", 1),
                            ("モーター3連対率", "モーター3連対率", "%", 1),
                            ("ボート2連対率", "ボート2連対率", "%", 1),
                            ("平均ST", "平均ST", "", 3),
                            ("展示タイム", "展示タイム", "秒", 2),
                            ("展示ST", "展示ST", "", 2),
                            ("過去同コース1着率(%)", "同コース1着率", "%", 1),
                            ("過去同コース2連対率(%)", "同コース2連対率", "%", 1),
                            ("過去同コース3連対率(%)", "同コース3連対率", "%", 1),
                            ("過去同コース平均ST", "同コース平均ST", "", 3),
                        ]:
                            value = num(item.get(column))
                            if pd.notna(value):
                                evidence.append(f"{label} {value:.{digits}f}{suffix}")
                        starts = int(num(item.get("過去同コース出走数"), 0))
                        if starts > 0:
                            evidence.append(f"同コース過去 {starts}走")
                        details["評価に使ったデータ"] = "／".join(evidence) if evidence else "取得できた比較データなし"
                        detailed_reason_rows.append(details)
                st.dataframe(
                    pd.DataFrame(detailed_reason_rows),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "買い目ごとに1着・2着・3着の艇を1行ずつ表示。着順評価は今回の6艇内の順位で、"
                    "実際の着順確率ではないよ。平均ST・展示STは小さい数値ほど早い傾向。"
                    "データ未取得の項目は表示されないよ。"
                )
                st.caption("強み・不安材料は出走艇同士の比較と取得データに基づく目安。未取得項目や中央値付近は評価できない場合があるよ。的中を保証するものではないよ。")

                st.markdown("### 本線から漏れた有力候補・穴候補 3連単")
                upset_data = pd.DataFrame([
                    {
                        "順位": i,
                        "3連単": "-".join(map(str, combo)),
                        "1着艇": f"{int(combo[0])}号艇",
                        "参考評価(%)": round(prob, 2),
                        "選定理由": "本線8点とは重複しない候補。1着艇の展開違いも確認するため選出",
                    }
                    for i, (combo, prob) in enumerate(st.session_state["last_upset"], 1)
                ])
                st.dataframe(upset_data, use_container_width=True, hide_index=True)

                st.markdown("#### 穴目の強み・不安材料")
                upset_reason_rows = []
                for combo, probability in st.session_state["last_upset"]:
                    label = "-".join(map(str, combo))
                    upset_reason_rows.append({
                        "3連単": label,
                        "参考評価(%)": round(probability, 2),
                        "強み": st.session_state.get("last_combo_strengths", {}).get(label, "確認中"),
                        "不安材料": st.session_state.get("last_combo_risks", {}).get(label, "確認中"),
                        "評価の根拠": st.session_state.get("last_combo_reasons", {}).get(label, "評価データを確認中"),
                    })
                st.dataframe(pd.DataFrame(upset_reason_rows), use_container_width=True, hide_index=True)
                st.caption(
                    "穴候補は本線と同じ買い目を除外し、まず1着艇が異なる候補を優先しているよ。"
                    "強みだけでなく不安材料も見て判断してね。参考評価は的中率を保証するものではないよ。"
                )
        
                # 3コースの壁と4コースの攻め気配を展示・機力から参考判定
                three = race_df[race_df["進入コース"] == 3]
                four = race_df[race_df["進入コース"] == 4]
                if not three.empty or not four.empty:
                    st.markdown("### 3号艇の壁・4カドの攻め気配チェック")
                    def safe_float(value):
                        parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
                        return float(parsed) if pd.notna(parsed) else np.nan

                    exhibition_values = pd.to_numeric(race_df["展示タイム"], errors="coerce")
                    st_values = pd.to_numeric(race_df["展示ST"], errors="coerce")
                    if not three.empty:
                        three_row = three.iloc[0]
                        three_st = safe_float(three_row.get("展示ST"))
                        three_avg_st = safe_float(three_row.get("平均ST"))
                        four_st = safe_float(four.iloc[0].get("展示ST")) if not four.empty else np.nan
                        three_time = safe_float(three_row.get("展示タイム"))
                        three_motor = safe_float(three_row.get("モーター2連対率"))
                        three_history_rows = ranking[
                            pd.to_numeric(ranking.get("進入コース"), errors="coerce") == 3
                        ] if "進入コース" in ranking.columns else pd.DataFrame()
                        three_history_starts = (
                            safe_float(three_history_rows.iloc[0].get("過去同コース出走数"))
                            if not three_history_rows.empty else np.nan
                        )
                        three_history_avg_st = (
                            safe_float(three_history_rows.iloc[0].get("過去同コース平均ST"))
                            if not three_history_rows.empty else np.nan
                        )
                        three_history_st_variation = (
                            safe_float(three_history_rows.iloc[0].get("過去同コースSTばらつき"))
                            if not three_history_rows.empty else np.nan
                        )
                        three_history_stable = (
                            pd.notna(three_history_starts) and three_history_starts >= 10
                            and pd.notna(three_history_avg_st) and three_history_avg_st <= 0.17
                            and pd.notna(three_history_st_variation) and three_history_st_variation <= 0.04
                        )
                        three_history_unstable = (
                            pd.notna(three_history_starts) and three_history_starts >= 10
                            and (
                                (pd.notna(three_history_avg_st) and three_history_avg_st >= 0.20)
                                or (pd.notna(three_history_st_variation) and three_history_st_variation >= 0.08)
                            )
                        )
                        four_motor_for_wall = safe_float(four.iloc[0].get("モーター2連対率")) if not four.empty else np.nan
                        time_advantage = (
                            pd.notna(three_time) and pd.notna(four.iloc[0].get("展示タイム"))
                            and three_time <= safe_float(four.iloc[0].get("展示タイム")) - 0.05
                        ) if not four.empty else False
                        wall_points = sum([
                            pd.notna(three_st) and pd.notna(four_st) and three_st <= four_st - 0.02,
                            pd.notna(three_avg_st) and three_avg_st <= 0.16,
                            time_advantage,
                            pd.notna(three_motor) and three_motor >= 40,
                            three_history_stable,
                        ])
                        weak_points = sum([
                            pd.notna(three_st) and pd.notna(four_st) and four_st <= three_st - 0.02,
                            pd.notna(three_avg_st) and three_avg_st >= 0.19,
                            pd.notna(three_motor) and pd.notna(four_motor_for_wall) and three_motor <= four_motor_for_wall - 10,
                            three_history_unstable,
                        ])
                        if pd.notna(three_st) and pd.notna(four_st):
                            if wall_points >= 2 and weak_points == 0:
                                wall_label = "壁として機能する材料が多め"
                                wall_reason = "展示ST・平均ST・展示タイム・モーターを総合"
                            elif weak_points >= 2:
                                wall_label = "壁が弱くなる材料あり"
                                wall_reason = "4コースのST優勢や3コースの機力面を確認"
                            else:
                                wall_label = "判断材料が拮抗"
                                wall_reason = "3・4コースのスタートと機力に決め手なし"
                        else:
                            wall_label = "データ不足"
                            wall_reason = "3・4コースの展示STがそろっていない"
                        st.write(
                            f"**3コース {three_row['選手名']}：{wall_label}**"
                            f"（展示ST {three_st if pd.notna(three_st) else '未取得'}／"
                            f"平均ST {three_avg_st if pd.notna(three_avg_st) else '未取得'}／"
                            f"展示タイム {three_time if pd.notna(three_time) else '未取得'}／"
                            f"モーター2連対率 {three_motor if pd.notna(three_motor) else '未取得'}%）。"
                            f"本人の過去3コースSTは{int(three_history_starts) if pd.notna(three_history_starts) else '未取得'}走、"
                            f"平均ST {three_history_avg_st if pd.notna(three_history_avg_st) else '未取得'}、"
                            f"STばらつき {three_history_st_variation if pd.notna(three_history_st_variation) else '未取得'}。"
                            f"{wall_reason}。壁の成立を直接予測するものではなく、参考材料数は強弱各{wall_points}/{weak_points}点だよ。"
                        )
                    if not four.empty:
                        four_row = four.iloc[0]
                        four_time = safe_float(four_row.get("展示タイム"))
                        four_st = safe_float(four_row.get("展示ST"))
                        four_motor = safe_float(four_row.get("モーター2連対率"))
                        valid_times = exhibition_values.dropna()
                        valid_sts = st_values.dropna()
                        time_rank = int((valid_times < four_time).sum() + 1) if pd.notna(four_time) else None
                        st_rank = int((valid_sts < four_st).sum() + 1) if pd.notna(four_st) else None
                        attack_points = sum([
                            time_rank is not None and time_rank <= 2,
                            st_rank is not None and st_rank <= 2,
                            pd.notna(four_motor) and four_motor >= 40,
                        ])
                        four_history_rows = ranking[
                            pd.to_numeric(ranking.get("進入コース"), errors="coerce") == 4
                        ] if "進入コース" in ranking.columns else pd.DataFrame()
                        four_history_starts = (
                            safe_float(four_history_rows.iloc[0].get("過去同コース出走数"))
                            if not four_history_rows.empty else np.nan
                        )
                        four_history_win_rate = (
                            safe_float(four_history_rows.iloc[0].get("過去同コース1着率(%)"))
                            if not four_history_rows.empty else np.nan
                        )
                        four_technique_counts = {
                            "まくり": safe_float(four_history_rows.iloc[0].get("過去同コースまくり勝利数")) if not four_history_rows.empty else np.nan,
                            "まくり差し": safe_float(four_history_rows.iloc[0].get("過去同コースまくり差し勝利数")) if not four_history_rows.empty else np.nan,
                            "差し": safe_float(four_history_rows.iloc[0].get("過去同コース差し勝利数")) if not four_history_rows.empty else np.nan,
                        }
                        four_attack_wins = sum(
                            four_technique_counts.get(name, 0)
                            for name in ("まくり", "まくり差し")
                            if pd.notna(four_technique_counts.get(name))
                        )
                        four_attack_history_positive = (
                            pd.notna(four_history_starts) and four_history_starts >= 10
                            and four_attack_wins >= 2
                        )
                        if four_attack_history_positive:
                            attack_points += 1
                        four_technique_text = (
                            "／過去4コースの決まり手 "
                            + "・".join(
                                f"{name}{int(value)}回" for name, value in four_technique_counts.items()
                                if pd.notna(value) and value > 0
                            )
                            if any(pd.notna(value) and value > 0 for value in four_technique_counts.values())
                            else "／過去4コースのまくり・まくり差し・差し実績なし、または未取得"
                        )
                        four_history_avg_st = (
                            safe_float(four_history_rows.iloc[0].get("過去同コース平均ST"))
                            if not four_history_rows.empty else np.nan
                        )
                        four_history_st_variation = (
                            safe_float(four_history_rows.iloc[0].get("過去同コースSTばらつき"))
                            if not four_history_rows.empty else np.nan
                        )
                        four_history_stable = (
                            pd.notna(four_history_starts) and four_history_starts >= 10
                            and pd.notna(four_history_avg_st) and four_history_avg_st <= 0.17
                            and pd.notna(four_history_st_variation) and four_history_st_variation <= 0.04
                        )
                        four_history_unstable = (
                            pd.notna(four_history_starts) and four_history_starts >= 10
                            and (
                                (pd.notna(four_history_avg_st) and four_history_avg_st >= 0.20)
                                or (pd.notna(four_history_st_variation) and four_history_st_variation >= 0.08)
                            )
                        )
                        if four_history_stable:
                            attack_points += 1
                        elif four_history_unstable:
                            attack_points = max(0, attack_points - 1)
                        attack_label = "攻め気配が強め" if attack_points >= 2 else (
                            "中間評価" if attack_points == 1 else "強い材料は未確認"
                        )
                        history_text = (
                            f"／本人の過去4コース成績 {int(four_history_starts)}走・1着率{four_history_win_rate:.1f}%"
                            if pd.notna(four_history_starts) and pd.notna(four_history_win_rate)
                            else "／本人の過去4コース成績は未取得"
                        )
                        history_confidence = (
                            "（参考件数は少なめ）" if pd.notna(four_history_starts) and four_history_starts < 10
                            else "（一定の出走数あり）" if pd.notna(four_history_starts) else ""
                        )
                        st.write(
                            f"**4コース {four_row['選手名']}：{attack_label}**"
                            f"（展示タイム順位 {time_rank if time_rank is not None else '未取得'}位／"
                            f"展示ST順位 {st_rank if st_rank is not None else '未取得'}位／"
                            f"モーター2連対率 {four_motor if pd.notna(four_motor) else '未取得'}%）"
                            f"{history_text}{history_confidence}。"
                            f"過去4コース平均ST {four_history_avg_st if pd.notna(four_history_avg_st) else '未取得'}、"
                            f"STばらつき {four_history_st_variation if pd.notna(four_history_st_variation) else '未取得'}。"
                            f"{four_technique_text}。"
                            f"過去のまくり系勝利は{int(four_attack_wins)}回"
                            f"（10走以上かつ2回以上なら攻め実績として加点）。"
                        )

                        # 4カドが攻めた場合の外隣（5・6コース）の連動候補を評価
                        outer_rows = race_df[
                            pd.to_numeric(race_df["進入コース"], errors="coerce").isin([5, 6])
                        ].copy()
                        follow_candidates = []
                        for _, outer_row in outer_rows.iterrows():
                            outer_course = int(outer_row["進入コース"])
                            outer_time = safe_float(outer_row.get("展示タイム"))
                            outer_st = safe_float(outer_row.get("展示ST"))
                            outer_top3 = safe_float(outer_row.get("全国3連対率"))
                            outer_motor3 = safe_float(outer_row.get("モーター3連対率"))
                            outer_history_rows = ranking[
                                pd.to_numeric(ranking.get("進入コース"), errors="coerce") == outer_course
                            ] if "進入コース" in ranking.columns else pd.DataFrame()
                            outer_history_starts = (
                                safe_float(outer_history_rows.iloc[0].get("過去同コース出走数"))
                                if not outer_history_rows.empty else np.nan
                            )
                            outer_history_top3 = (
                                safe_float(outer_history_rows.iloc[0].get("過去同コース3連対率(%)"))
                                if not outer_history_rows.empty else np.nan
                            )
                            follow_points = sum([
                                pd.notna(outer_st) and outer_st <= 0.15,
                                pd.notna(outer_top3) and outer_top3 >= 45,
                                pd.notna(outer_motor3) and outer_motor3 >= 45,
                                pd.notna(outer_history_top3) and outer_history_top3 >= 50
                                and pd.notna(outer_history_starts) and outer_history_starts >= 10,
                            ])
                            # 展示タイムは全艇内の順位で比較
                            if pd.notna(outer_time):
                                outer_time_rank = int((valid_times < outer_time).sum() + 1)
                                if outer_time_rank <= 3:
                                    follow_points += 1
                            else:
                                outer_time_rank = None
                            follow_candidates.append({
                                "艇番": int(outer_row["枠番"]),
                                "進入": outer_course,
                                "選手名": outer_row["選手名"],
                                "連動評価": follow_points,
                                "展示タイム順位": outer_time_rank,
                                "展示ST": outer_st,
                                "全国3連対率": outer_top3,
                                "モーター3連対率": outer_motor3,
                                "過去同コース出走数": outer_history_starts,
                                "過去同コース3連対率": outer_history_top3,
                            })
                        if follow_candidates:
                            follow_candidates.sort(key=lambda item: item["連動評価"], reverse=True)
                            best_follow = follow_candidates[0]
                            if attack_points >= 1 and best_follow["連動評価"] >= 2:
                                st.write(
                                    f"**4カド攻めの連動候補：{int(four_row['枠番'])}－"
                                    f"{best_follow['艇番']}号艇**（{best_follow['進入']}コース進入・"
                                    f"{best_follow['選手名']}）。展示と過去成績に連動材料あり。"
                                )
                            else:
                                st.write("4カド攻めに続く5・6コースの有力候補は、現時点では強く確認できないよ。")
                            st.dataframe(
                                pd.DataFrame(follow_candidates).rename(columns={
                                    "艇番": "艇番", "進入": "進入コース",
                                    "連動評価": "連動材料数", "展示タイム順位": "展示タイム順位",
                                    "全国3連対率": "全国3連対率(%)",
                                    "モーター3連対率": "モーター3連対率(%)",
                                    "過去同コース出走数": "過去同コース出走数",
                                    "過去同コース3連対率": "過去同コース3連対率(%)",
                                }),
                                use_container_width=True, hide_index=True
                            )
                    # 現在の会場・風速帯・波高帯に近い過去4コース決まり手傾向
                    if not condition_technique_stats.empty:
                        current_venue = str(race_df.iloc[0].get("レース場", ""))
                        current_wind = safe_float(race_df.iloc[0].get("風速"))
                        current_wave = safe_float(race_df.iloc[0].get("波高"))
                        current_wind_band = wind_band(current_wind)
                        current_wave_band = wave_band(current_wave)
                        historical_four = condition_technique_stats[
                            (condition_technique_stats["レース場"].astype(str) == current_venue)
                            & (condition_technique_stats["本番コース"] == 4)
                        ].copy()
                        exact_four = historical_four[
                            (historical_four["風速帯"] == current_wind_band)
                            & (historical_four["波高帯"] == current_wave_band)
                        ].copy()
                        st.markdown("**この会場・気象条件での過去4コース攻め傾向**")
                        if not exact_four.empty:
                            hist_four_row = exact_four.iloc[0]
                            technique_starts = int(hist_four_row.get("条件内出走数", 0))
                            st.write(
                                f"風速帯：{current_wind_band}／波高帯：{current_wave_band}／"
                                f"条件内出走数：{technique_starts}艇分／1着数：{int(hist_four_row['条件内1着数'])}件"
                            )
                            st.write(
                                f"まくり系 {hist_four_row.get('まくり系率(%)', 0):.1f}%・"
                                f"差し {hist_four_row.get('差し率(%)', 0):.1f}%"
                            )
                            if technique_starts < 20:
                                technique_confidence = "低（参考程度）"
                                technique_note = "同条件の出走データが20艇分未満。決まり手の割合は大きく変動する可能性があるよ。"
                            elif technique_starts < 50:
                                technique_confidence = "中（傾向の目安）"
                                technique_note = "同条件の出走データは20〜49艇分。傾向の目安として見てね。"
                            else:
                                technique_confidence = "比較的高め"
                                technique_note = "同条件の出走データが50艇分以上。ただし将来の結果を保証するものではないよ。"
                            st.write(f"決まり手傾向のデータ信頼度：{technique_confidence}")
                            st.caption(technique_note)
                            # 同会場の通常傾向と比べ、現在条件で決まり手の構成がどう違うかを表示
                            venue_technique_baseline = venue_technique_stats[
                                (venue_technique_stats["レース場"].astype(str) == current_venue)
                                & (venue_technique_stats["本番コース"] == 4)
                            ] if not venue_technique_stats.empty else pd.DataFrame()
                            if not venue_technique_baseline.empty:
                                baseline_item = venue_technique_baseline.iloc[0]
                                st.markdown("**会場全体の4コース決まり手との比較**")
                                for technique_label, rate_column in [
                                    ("まくり系", "まくり系率(%)"),
                                    ("差し", "差し率(%)"),
                                ]:
                                    condition_rate = num(hist_four_row.get(rate_column), np.nan)
                                    baseline_rate = num(baseline_item.get(rate_column), np.nan)
                                    if pd.notna(condition_rate) and pd.notna(baseline_rate):
                                        diff = condition_rate - baseline_rate
                                        tendency = "多い" if diff > 0 else ("少ない" if diff < 0 else "同程度")
                                        st.write(
                                            f"{technique_label}：条件別 {condition_rate:.1f}%／"
                                            f"会場全体 {baseline_rate:.1f}%（{abs(diff):.1f}ポイント{tendency}）"
                                        )
                        elif not historical_four.empty:
                            st.info("同じ風速・波高の組み合わせはデータ不足。会場の4コース全条件を参考表示するよ。")
                            display_cols = ["風速帯", "波高帯", "条件内1着数", "まくり系率(%)", "差し率(%)"]
                            st.dataframe(
                                historical_four[[c for c in display_cols if c in historical_four.columns]]
                                .sort_values("条件内1着数", ascending=False).head(8),
                                use_container_width=True, hide_index=True
                            )
                        else:
                            st.info("この会場の4コース決まり手データがまだ不足しているよ。")

                        exact_technique_starts = (
                            int(exact_four.iloc[0].get("条件内出走数", 0))
                            if not exact_four.empty else 0
                        )
                        if exact_technique_starts < 20 and not historical_four.empty:
                            st.markdown("**補助比較：風速帯・波高帯をそれぞれ単独で合わせた4コース攻め傾向**")
                            fallback_rows = []
                            for condition_label, condition_column, condition_value in [
                                ("同じ風速帯（波高不問）", "風速帯", current_wind_band),
                                ("同じ波高帯（風速不問）", "波高帯", current_wave_band),
                            ]:
                                selected = historical_four[
                                    historical_four[condition_column] == condition_value
                                ].copy()
                                if selected.empty:
                                    continue
                                firsts = pd.to_numeric(
                                    selected["条件内1着数"], errors="coerce"
                                ).fillna(0).sum()
                                starts = pd.to_numeric(
                                    selected["条件内出走数"], errors="coerce"
                                ).fillna(0).sum()
                                makuri = pd.to_numeric(
                                    selected.get("まくり系", pd.Series(0, index=selected.index)),
                                    errors="coerce"
                                ).fillna(0).sum()
                                sashi = pd.to_numeric(
                                    selected.get("差し", pd.Series(0, index=selected.index)),
                                    errors="coerce"
                                ).fillna(0).sum()
                                fallback_rows.append({
                                    "比較条件": condition_label,
                                    "出走数": int(starts),
                                    "1着数": int(firsts),
                                    "まくり系率(%)": round(makuri / firsts * 100, 1) if firsts else 0.0,
                                    "差し率(%)": round(sashi / firsts * 100, 1) if firsts else 0.0,
                                    "データ信頼度": "低" if starts < 20 else (
                                        "中" if starts < 50 else "比較的高め"
                                    ),
                                })
                            if fallback_rows:
                                st.dataframe(
                                    pd.DataFrame(fallback_rows),
                                    use_container_width=True,
                                    hide_index=True
                                )
                                st.caption(
                                    "同じ風速帯・同じ波高帯をそれぞれ単独で集計。"
                                    "両方を同時に合わせた条件とは別の参考値で、決まり手割合は4コースの1着レース内の構成比だよ。"
                                )
                            else:
                                st.info("同じ風速帯・波高帯に広げても、4コースの攻め傾向データが不足しているよ。")

                    if not condition_course_stats.empty:
                        current_venue = str(race_df.iloc[0].get("レース場", ""))
                        current_wind_band = wind_band(safe_float(race_df.iloc[0].get("風速")))
                        current_wave_band = wave_band(safe_float(race_df.iloc[0].get("波高")))
                        four_course_history = condition_course_stats[
                            (condition_course_stats["レース場"].astype(str) == current_venue)
                            & (condition_course_stats["本番コース"] == 4)
                        ].copy()
                        exact_course_history = four_course_history[
                            (four_course_history["風速帯"] == current_wind_band)
                            & (four_course_history["波高帯"] == current_wave_band)
                        ]
                        st.markdown("**同条件での4コース過去1着率**")
                        if not exact_course_history.empty:
                            hist_row = exact_course_history.iloc[0]
                            st.write(
                                f"出走 {int(hist_row['出走数'])}回／1着 {int(hist_row['1着数'])}回／"
                                f"1着率 {hist_row['1着率(%)']:.1f}%"
                            )
                            venue_baseline = venue_course_stats[
                                (venue_course_stats["レース場"].astype(str) == current_venue)
                                & (venue_course_stats["本番コース"] == 4)
                            ] if not venue_course_stats.empty else pd.DataFrame()
                            if not venue_baseline.empty:
                                baseline_rate = float(venue_baseline.iloc[0]["1着率(%)"])
                                difference = float(hist_row["1着率(%)"]) - baseline_rate
                                comparison = "高い" if difference > 0 else ("低い" if difference < 0 else "同じ")
                                st.write(
                                    f"会場全体の4コース1着率 {baseline_rate:.1f}% と比べて、"
                                    f"この条件は {abs(difference):.1f}ポイント {comparison}よ。"
                                )
                            sample_count = int(hist_row["出走数"])
                            if sample_count < 20:
                                confidence_label = "低（参考程度）"
                                confidence_note = "同条件の出走数が20回未満。数字の振れが大きい可能性があるよ。"
                            elif sample_count < 50:
                                confidence_label = "中（傾向の目安）"
                                confidence_note = "同条件の出走数は20〜49回。傾向は見えるけれど過信は禁物。"
                            else:
                                confidence_label = "比較的高め"
                                confidence_note = "同条件の出走数が50回以上。ただし将来の結果を保証するものではないよ。"
                            st.write(f"データ信頼度の目安：{confidence_label}")
                            st.caption(confidence_note)
                        elif not four_course_history.empty:
                            st.info("同じ風速・波高帯の4コース成績はまだ不足しているよ。会場の他条件を表示するね。")
                            st.dataframe(
                                four_course_history.sort_values("出走数", ascending=False).head(8),
                                use_container_width=True, hide_index=True
                            )
                        else:
                            st.info("この会場の4コース過去成績はまだ不足しているよ。")

                    # 同じ会場・風速帯・波高帯における全コースの1着率を比較
                    if not condition_course_stats.empty:
                        all_course_condition = condition_course_stats[
                            (condition_course_stats["レース場"].astype(str) == current_venue)
                            & (condition_course_stats["風速帯"] == current_wind_band)
                            & (condition_course_stats["波高帯"] == current_wave_band)
                        ].copy()
                        if not all_course_condition.empty:
                            all_course_baseline = venue_course_stats[
                                venue_course_stats["レース場"].astype(str) == current_venue
                            ][["本番コース", "1着率(%)"]].rename(
                                columns={"1着率(%)": "会場全体1着率(%)"}
                            ) if not venue_course_stats.empty else pd.DataFrame()
                            all_course_view = all_course_condition.merge(
                                all_course_baseline, on="本番コース", how="left"
                            )
                            all_course_view["会場平均との差(ポイント)"] = (
                                all_course_view["1着率(%)"] - all_course_view["会場全体1着率(%)"]
                            ).round(1)
                            all_course_view["データ信頼度"] = all_course_view["出走数"].apply(
                                lambda count: "低" if count < 20 else ("中" if count < 50 else "比較的高め")
                            )
                            all_course_view = all_course_view.rename(columns={
                                "本番コース": "コース",
                                "出走数": "同条件出走数",
                                "1着数": "同条件1着数",
                                "1着率(%)": "同条件1着率(%)",
                            })
                            st.markdown("**同じ会場・風・波での全コース1着率比較**")
                            st.dataframe(
                                all_course_view[[
                                    "コース", "同条件出走数", "同条件1着数",
                                    "同条件1着率(%)", "会場全体1着率(%)",
                                    "会場平均との差(ポイント)", "データ信頼度"
                                ]].sort_values("コース"),
                                use_container_width=True, hide_index=True
                            )
                            reliable_course_view = all_course_view[
                                all_course_view["同条件出走数"] >= 20
                            ].copy()
                            if len(reliable_course_view) >= 2:
                                best_condition_course = reliable_course_view.sort_values(
                                    "同条件1着率(%)", ascending=False
                                ).iloc[0]
                                worst_condition_course = reliable_course_view.sort_values(
                                    "同条件1着率(%)", ascending=True
                                ).iloc[0]
                                st.write(
                                    f"同条件で1着率が最も高いのは"
                                    f"{int(best_condition_course['コース'])}コース "
                                    f"({best_condition_course['同条件1着率(%)']:.1f}%)。"
                                )
                                st.write(
                                    f"最も低いのは{int(worst_condition_course['コース'])}コース "
                                    f"({worst_condition_course['同条件1着率(%)']:.1f}%)。"
                                )
                                st.caption(
                                    "この比較は出走数20回以上のコースだけを対象にした参考順位。"
                                    "選手・モーター・展示気配を含めた個別評価とは別だよ。"
                                )
                            else:
                                st.info(
                                    "出走数20回以上のコースが2つ未満のため、"
                                    "有利・不利コースの順位づけは表示しないよ。"
                                )
                            st.caption(
                                "同じ条件の過去データを全コースで比較。出走数が少ないコースは信頼度が低いため、順位だけで判断しないでね。"
                            )

                        # 波高帯まで一致するデータが少ない場合は、同じ会場・風速帯だけで補助比較する。
                        exact_sample_max = (
                            int(all_course_condition["出走数"].max())
                            if not all_course_condition.empty else 0
                        )
                        wind_only_max = 0
                        if exact_sample_max < 20:
                            required_wind_columns = ["レース場", "本番コース", "風速", "着順"]
                            if all(column in history_df.columns for column in required_wind_columns):
                                wind_only_rows = history_df.copy()
                                wind_only_rows["本番コース"] = pd.to_numeric(
                                    wind_only_rows["本番コース"], errors="coerce"
                                )
                                wind_only_rows["着順"] = pd.to_numeric(
                                    wind_only_rows["着順"], errors="coerce"
                                )
                                wind_only_rows["風速帯"] = wind_only_rows["風速"].apply(wind_band)
                                wind_only_rows = wind_only_rows[
                                    (wind_only_rows["レース場"].astype(str) == current_venue)
                                    & (wind_only_rows["風速帯"] == current_wind_band)
                                    & wind_only_rows["本番コース"].between(1, 6)
                                ].copy()
                                if not wind_only_rows.empty:
                                    wind_only_max = int(wind_only_rows.groupby("本番コース").size().max())
                                    wind_only_view = wind_only_rows.groupby("本番コース").agg(
                                        風速条件出走数=("着順", "size"),
                                        風速条件1着数=("着順", lambda values: int((values == 1).sum())),
                                    ).reset_index()
                                    wind_only_view["風速条件1着率(%)"] = (
                                        wind_only_view["風速条件1着数"]
                                        / wind_only_view["風速条件出走数"] * 100
                                    ).round(1)
                                    wind_only_view["データ信頼度"] = wind_only_view["風速条件出走数"].apply(
                                        lambda count: "低" if count < 20 else (
                                            "中" if count < 50 else "比較的高め"
                                        )
                                    )
                                    wind_only_view = wind_only_view.rename(
                                        columns={"本番コース": "コース"}
                                    )
                                    st.markdown("**補助データ：同じ会場・風速帯（波高は問わない）**")
                                    st.dataframe(
                                        wind_only_view.sort_values("コース"),
                                        use_container_width=True,
                                        hide_index=True
                                    )
                                    st.caption(
                                        "波高帯を限定しない広めの条件。上の同じ風・波の表とは別集計で、"
                                        "サンプル数を増やすための参考値だよ。"
                                    )
                                else:
                                    st.info("同じ風速帯だけに広げても、比較できる過去データがまだないよ。")

                        # 風速帯だけでもデータが少ない場合は、同じ波高帯のデータを別枠で補助表示する。
                        if exact_sample_max < 20 and wind_only_max < 20:
                            required_wave_columns = ["レース場", "本番コース", "波高", "着順"]
                            if all(column in history_df.columns for column in required_wave_columns):
                                wave_only_rows = history_df.copy()
                                wave_only_rows["本番コース"] = pd.to_numeric(
                                    wave_only_rows["本番コース"], errors="coerce"
                                )
                                wave_only_rows["着順"] = pd.to_numeric(
                                    wave_only_rows["着順"], errors="coerce"
                                )
                                wave_only_rows["波高帯"] = wave_only_rows["波高"].apply(wave_band)
                                wave_only_rows = wave_only_rows[
                                    (wave_only_rows["レース場"].astype(str) == current_venue)
                                    & (wave_only_rows["波高帯"] == current_wave_band)
                                    & wave_only_rows["本番コース"].between(1, 6)
                                ].copy()
                                if not wave_only_rows.empty:
                                    wave_only_view = wave_only_rows.groupby("本番コース").agg(
                                        波高条件出走数=("着順", "size"),
                                        波高条件1着数=("着順", lambda values: int((values == 1).sum())),
                                    ).reset_index()
                                    wave_only_view["波高条件1着率(%)"] = (
                                        wave_only_view["波高条件1着数"]
                                        / wave_only_view["波高条件出走数"] * 100
                                    ).round(1)
                                    wave_only_view["データ信頼度"] = wave_only_view["波高条件出走数"].apply(
                                        lambda count: "低" if count < 20 else (
                                            "中" if count < 50 else "比較的高め"
                                        )
                                    )
                                    wave_only_view = wave_only_view.rename(
                                        columns={"本番コース": "コース"}
                                    )
                                    st.markdown("**補助データ：同じ会場・波高帯（風速は問わない）**")
                                    st.dataframe(
                                        wave_only_view.sort_values("コース"),
                                        use_container_width=True,
                                        hide_index=True
                                    )
                                    st.caption(
                                        "風速帯を限定しない広めの条件。上の同じ風・波、同じ風速帯の表とは別集計で、"
                                        "サンプル数を増やすための参考値だよ。"
                                    )
                                else:
                                    st.info("同じ波高帯だけに広げても、比較できる過去データがまだないよ。")

                    st.caption(
                        "展示ST・展示タイム・平均ST・モーター成績による簡易チェック。実際の壁や行き足・伸び足を直接測定したものではなく、"
                        "過去の条件別傾向もサンプル数が少ない場合は参考程度にしてね。"
                    )
        
                with st.expander("3連単120通りの全評価を見る"):
                    all_data = pd.DataFrame([
                        {"順位": i, "3連単": "-".join(map(str, combo)), "参考評価(%)": round(prob, 3)}
                        for i, (combo, prob) in enumerate(st.session_state["last_all"], 1)
                    ])
                    st.dataframe(all_data, use_container_width=True, hide_index=True)
        
                st.caption(
                    "参考評価は、過去データで学習した各艇の着順傾向を組み合わせた相対値。"
                    "公式の的中確率ではなく、欠損データや展示後の変更で予想は変わるよ。"
                )
        
    with tab_players:
        st.subheader("選手のコース別成績（過去データ期間）")
        if player_stats.empty:
            st.info("過去結果データがまだないよ。")
        else:
            names = sorted(player_stats["選手名"].dropna().astype(str).unique())
            chosen = st.selectbox("選手名で絞り込み", ["全選手"] + names)
            view = player_stats.copy()
            if chosen != "全選手":
                view = view[view["選手名"] == chosen]
            st.dataframe(
                view.sort_values(["選手名", "本番コース"]),
                use_container_width=True, hide_index=True
            )

    with tab_venues:
        st.subheader("会場別 1コース逃げ率・2コース逃がし率")
        if venue_stats.empty:
            st.info("会場分析に使える過去結果データがまだないよ。")
        else:
            st.dataframe(venue_stats, use_container_width=True, hide_index=True)
            st.bar_chart(venue_stats.set_index("レース場")[[
                "1コース逃げ率(%)", "2コース逃がし率(%)"
            ]])

        st.divider()
        st.subheader("会場別・コース別の成績")
        if venue_course_stats.empty:
            st.info("コース別データがまだないよ。")
        else:
            venue_filter = st.selectbox("レース場を選択", ["全会場"] + sorted(venue_course_stats["レース場"].unique()))
            view = venue_course_stats if venue_filter == "全会場" else venue_course_stats[
                venue_course_stats["レース場"] == venue_filter
            ]
            st.dataframe(view, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("1コースが逃げた後の2・3着コース")
        if after_escape_stats.empty:
            st.info("逃げ後のデータがまだないよ。")
        else:
            st.dataframe(after_escape_stats, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("風・波の条件別決まり手")
        if condition_technique_stats.empty:
            st.info("風・波の条件別に集計できる過去データがまだないよ。")
        else:
            st.dataframe(
                condition_technique_stats.sort_values(
                    ["レース場", "本番コース", "風速帯", "波高帯"]
                ),
                use_container_width=True, hide_index=True
            )
            st.caption(
                "風速は弱風0〜3m・中風4〜6m・強風7m以上、波高は0〜2cm・3〜5cm・6cm以上に分類。"
                "予想補正は条件内1着が8件以上あり、会場全体の同コース傾向と比較できる場合だけ最大約1.5%。"
            )

        st.divider()
        st.subheader("風向別・会場コースの1着率")
        if wind_direction_stats.empty:
            st.info("風向別に集計できる過去データがまだないよ。")
        else:
            wind_venue_filter = st.selectbox(
                "風向分析のレース場", ["全会場"] + sorted(wind_direction_stats["レース場"].unique()),
                key="wind_direction_venue_filter"
            )
            wind_view = wind_direction_stats if wind_venue_filter == "全会場" else wind_direction_stats[
                wind_direction_stats["レース場"] == wind_venue_filter
            ]
            st.dataframe(
                wind_view.sort_values(["レース場", "風向区分", "本番コース"]),
                use_container_width=True, hide_index=True
            )
            st.caption(
                "北・北東・東・南東・南・南西・西・北西寄りの8区分で集計。"
                "条件内20レース以上の会場・コースだけ、通常の同コース1着率と比較して予想に最大約1%反映するよ。"
            )

        st.divider()
        st.subheader("季節別・会場コースの決まり手傾向")
        if season_technique_stats.empty:
            st.info("季節別に集計できる過去データがまだないよ。")
        else:
            st.dataframe(
                season_technique_stats.sort_values(
                    ["レース場", "本番コース", "季節"]
                ),
                use_container_width=True, hide_index=True
            )
            st.caption(
                "春（3〜5月）・夏（6〜8月）・秋（9〜11月）・冬（12〜2月）に分類。"
                "現在の季節・会場・コースで1着データが8件以上ある場合だけ、"
                "会場全体の同コース傾向と比較して予想に最大約1%反映するよ。"
            )

        st.divider()
        st.subheader("決まり手の傾向")
        if technique_stats.empty:
            st.info("決まり手データがまだないよ。")
        else:
            st.dataframe(
                technique_stats.sort_values(["レース場", "本番コース", "勝利数"], ascending=[True, True, False]),
                use_container_width=True, hide_index=True
            )

    with tab_data:
        st.subheader("本日の出走・展示・気象データ")
        st.dataframe(today_df, use_container_width=True, hide_index=True)
        if not today_df.empty:
            st.download_button(
                "📥 本日の出走・展示データをCSV保存",
                data=today_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"本日の出走データ_{checked_at.strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="download_today_race_data"
            )
        st.subheader("過去データの日付別件数")
        if history_df.empty:
            st.info("過去結果データがまだ取得できていないよ。")
        else:
            date_counts = history_df.groupby("日付").size().reset_index(name="艇数")
            st.dataframe(date_counts.sort_values("日付", ascending=False), use_container_width=True, hide_index=True)
            st.caption(f"過去データは {len(unique_dates)} 日分、合計 {len(history_df):,} 艇分")
            st.download_button(
                "📥 取得済みの過去結果データをCSV保存",
                data=history_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"過去結果データ_{history_days}日分.csv",
                mime="text/csv",
                key="download_history_race_data",
                help="現在読み込んでいる期間の過去結果をすべて保存できるよ。"
            )
            st.subheader("過去結果データ（先頭500件）")
            st.dataframe(history_df.head(500), use_container_width=True, hide_index=True)

    st.divider()
    st.caption(
        "注意：このアプリは予想支援ツールで、的中を保証するものではないよ。"
        "潮位と行き足・伸び足の直接測定値はAPIにないため、表示・評価していないよ。"
        "展示後の進入変更や気象変化は公式情報で最終確認してね。"
    )


try:
    main()
except Exception as app_error:
    st.error("アプリの処理中にエラーが発生したよ。下に原因を表示するね。")
    st.exception(app_error)
