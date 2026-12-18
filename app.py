import itertools
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

# ================================
# 基本設定
# ================================
st.set_page_config(page_title="競艇予想AI", page_icon="🚤", layout="wide")
st.title("🚤 競艇予想AI")
st.caption("全国24場の出走表・直前情報・過去結果を使う予想支援ツール")

BASE_URL = "https://boatraceopenapi.github.io/api/v1"
STADIUMS = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}
TODAY = datetime.now(ZoneInfo("Asia/Tokyo")).date()


def to_num(value, default=None):
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def stadium_name(number):
    try:
        return STADIUMS.get(int(number), f"場番号{number}")
    except (TypeError, ValueError):
        return f"場番号{number}"


@st.cache_data(ttl=600, show_spinner=False)
def get_json(url):
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def extract_today_rows():
    data = get_json(BASE_URL + "/today.json")
    if not data:
        return pd.DataFrame()

    stadiums = data.get("programs", {}).get("stadiums", {})
    rows = []
    for stadium_key, stadium in stadiums.items():
        races = (stadium or {}).get("races") or {}
        for race_key, race in races.items():
            if not isinstance(race, dict):
                continue
            preview = race.get("preview") or {}
            preview_racers = preview.get("racers") or {}
            racers = race.get("racers") or {}
            for entry_key, racer in racers.items():
                if not isinstance(racer, dict):
                    continue
                pr = preview_racers.get(str(entry_key)) or {}
                rows.append({
                    "日付": race.get("date", str(TODAY)),
                    "場番号": int(stadium_key),
                    "レース場": stadium_name(stadium_key),
                    "レース": int(race_key),
                    "枠番": int(entry_key),
                    "進入コース": to_num(pr.get("course_number"), int(entry_key)),
                    "選手名": racer.get("name", "不明"),
                    "登録番号": str(racer.get("number", "")),
                    "級別番号": racer.get("rank_number"),
                    "全国勝率": to_num(racer.get("national_win_rate")),
                    "全国2連対率": to_num(racer.get("national_top_2_percent")),
                    "全国3連対率": to_num(racer.get("national_top_3_percent")),
                    "当地勝率": to_num(racer.get("local_win_rate")),
                    "当地2連対率": to_num(racer.get("local_top_2_percent")),
                    "モーター2連対率": to_num(racer.get("motor_top_2_percent")),
                    "モーター3連対率": to_num(racer.get("motor_top_3_percent")),
                    "平均ST": to_num(racer.get("average_start_timing")),
                    "展示タイム": to_num(pr.get("exhibition_time")),
                    "展示ST": to_num(pr.get("start_timing")),
                    "締切": race.get("closed_at", ""),
                    "タイトル": race.get("title", ""),
                    "風速": to_num(preview.get("wind_speed")),
                    "波高": to_num(preview.get("wave_height")),
                })
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner=False)
def get_history(days):
    rows = []
    for offset in range(1, int(days) + 1):
        target = TODAY - timedelta(days=offset)
        date_text = target.strftime("%Y%m%d")
        year_text = target.strftime("%Y")
        url = f"{BASE_URL}/{year_text}/{date_text}.json"
        data = get_json(url)
        if not data:
            continue
        stadiums = data.get("programs", {}).get("stadiums", {})
        for stadium_key, stadium in stadiums.items():
            races = (stadium or {}).get("races") or {}
            for race_key, race in races.items():
                if not isinstance(race, dict):
                    continue
                result = race.get("result") or {}
                result_racers = result.get("racers") or {}
                for entry_key, racer in result_racers.items():
                    if not isinstance(racer, dict):
                        continue
                    course = to_num(racer.get("course_number"))
                    place = to_num(racer.get("place_number"))
                    if course is None or place is None or place >= 7:
                        continue
                    rows.append({
                        "日付": race.get("date", target.isoformat()),
                        "レース場": stadium_name(stadium_key),
                        "場番号": int(stadium_key),
                        "レース": int(race_key),
                        "枠番": to_num(racer.get("entry_number"), to_num(entry_key)),
                        "登録番号": str(racer.get("number", "")),
                        "選手名": racer.get("name", "不明"),
                        "コース": int(course),
                        "着順": int(place),
                        "ST": to_num(racer.get("start_timing")),
                    })
    return pd.DataFrame(rows)


def make_player_stats(history):
    if history.empty:
        return pd.DataFrame()
    df = history.copy()
    stats = df.groupby(["登録番号", "選手名", "コース"], dropna=False).agg(
        出走数=("着順", "count"),
        一着数=("着順", lambda values: int((values == 1).sum())),
        二着数=("着順", lambda values: int((values == 2).sum())),
        三着数=("着順", lambda values: int((values == 3).sum())),
        平均ST=("ST", "mean"),
    ).reset_index()
    stats["1着率(%)"] = stats["一着数"] / stats["出走数"] * 100
    stats["2連対率(%)"] = (stats["一着数"] + stats["二着数"]) / stats["出走数"] * 100
    stats["3連対率(%)"] = (stats["一着数"] + stats["二着数"] + stats["三着数"]) / stats["出走数"] * 100
    return stats.round(2)


def make_venue_stats(history):
    if history.empty:
        return pd.DataFrame()
    df = history.copy()
    course_one = df[df["コース"] == 1]
    if course_one.empty:
        return pd.DataFrame()
    result = course_one.groupby("レース場").agg(
        一コース出走数=("着順", "count"),
        一コース一着数=("着順", lambda values: int((values == 1).sum())),
    ).reset_index()
    result["1コース逃げ率(%)"] = result["一コース一着数"] / result["一コース出走数"] * 100
    result["2コース逃がし率(%)"] = result["1コース逃げ率(%)"]
    return result.round(2)


def make_after_escape_stats(history):
    if history.empty:
        return pd.DataFrame()
    race_keys = ["日付", "場番号", "レース"]
    first = history[(history["コース"] == 1) & (history["着順"] == 1)][race_keys]
    if first.empty:
        return pd.DataFrame()
    merged = history.merge(first.drop_duplicates(), on=race_keys, how="inner")
    merged = merged[merged["コース"].isin([2, 3, 4, 5, 6])]
    if merged.empty:
        return pd.DataFrame()
    result = merged.groupby(["レース場", "コース"]).agg(
        出現数=("着順", "count"),
        二着数=("着順", lambda values: int((values == 2).sum())),
        三着数=("着順", lambda values: int((values == 3).sum())),
    ).reset_index()
    result["2着率(%)"] = result["二着数"] / result["出現数"] * 100
    result["3着率(%)"] = result["三着数"] / result["出現数"] * 100
    return result.round(2)


def minmax_score(value, values, higher_is_better=True):
    number = to_num(value)
    valid = [to_num(item) for item in values]
    valid = [item for item in valid if item is not None]
    if number is None or len(valid) < 2 or max(valid) == min(valid):
        return 50.0
    score = (number - min(valid)) / (max(valid) - min(valid)) * 100
    return score if higher_is_better else 100 - score


def predict_race(race_df, stats_df):
    rows = []
    exhibition_times = race_df["展示タイム"].tolist()
    exhibition_sts = race_df["展示ST"].tolist()
    for _, racer in race_df.iterrows():
        lane = int(racer["枠番"])
        course = int(to_num(racer["進入コース"], lane))
        registration = str(racer["登録番号"])
        player = pd.DataFrame()
        if not stats_df.empty:
            player = stats_df[(stats_df["登録番号"].astype(str) == registration) & (stats_df["コース"] == course)]
        hist_win = to_num(player.iloc[0]["1着率(%)"]) if not player.empty else None
        hist_top3 = to_num(player.iloc[0]["3連対率(%)"]) if not player.empty else None
        hist_st = to_num(player.iloc[0]["平均ST"]) if not player.empty else None

        course_score = {1: 88, 2: 66, 3: 62, 4: 58, 5: 52, 6: 48}.get(course, 50)
        national_score = minmax_score(racer["全国勝率"], race_df["全国勝率"].tolist())
        local_score = minmax_score(racer["当地勝率"], race_df["当地勝率"].tolist())
        motor_score = minmax_score(racer["モーター2連対率"], race_df["モーター2連対率"].tolist())
        exhibition_score = minmax_score(racer["展示タイム"], exhibition_times, False)
        start_score = minmax_score(racer["展示ST"], exhibition_sts, False)
        history_score = hist_win if hist_win is not None else 50
        history_top3_score = hist_top3 if hist_top3 is not None else 50

        total = (
            course_score * 0.25
            + national_score * 0.15
            + local_score * 0.08
            + motor_score * 0.12
            + exhibition_score * 0.15
            + start_score * 0.10
            + history_score * 0.08
            + history_top3_score * 0.07
        )
        rows.append({
            "枠番": lane,
            "進入コース": course,
            "選手名": racer["選手名"],
            "予想スコア": round(total, 1),
            "展示タイム": racer["展示タイム"],
            "展示ST": racer["展示ST"],
            "全国勝率": racer["全国勝率"],
            "当地勝率": racer["当地勝率"],
            "モーター2連対率": racer["モーター2連対率"],
            "過去同コース1着率": round(hist_win, 1) if hist_win is not None else None,
            "過去同コース平均ST": round(hist_st, 3) if hist_st is not None else None,
        })
    ranking = pd.DataFrame(rows).sort_values("予想スコア", ascending=False).reset_index(drop=True)
    combos = []
    score_by_lane = {int(row["枠番"]): float(row["予想スコア"]) for _, row in ranking.iterrows()}
    for combo in itertools.permutations(score_by_lane.keys(), 3):
        combo_score = score_by_lane[combo[0]] * 0.5 + score_by_lane[combo[1]] * 0.3 + score_by_lane[combo[2]] * 0.2
        combos.append((combo, combo_score))
    combos.sort(key=lambda item: item[1], reverse=True)
    main = ["-".join(map(str, combo)) for combo, _ in combos[:8]]
    top_lane = int(ranking.iloc[0]["枠番"])
    upset = ["-".join(map(str, combo)) for combo, _ in combos if combo[0] != top_lane][:5]
    return ranking, main, upset


# ================================
# データ取得
# ================================
with st.spinner("本日の出走表と直前情報を取得中..."):
    today_df = extract_today_rows()

if today_df.empty:
    st.error("本日の出走表を取得できなかったよ。API側の更新前・休催日・通信状況を確認して、少し時間を置いて再読み込みしてね。")
    st.stop()

with st.sidebar:
    st.header("データ設定")
    history_days = st.selectbox("過去データの期間", [30, 60, 90, 180], index=0, format_func=lambda value: f"過去{value}日")
    st.caption("期間を長くすると読み込みに時間がかかるよ。")

with st.spinner(f"過去{history_days}日分の結果を集計中..."):
    history_df = get_history(history_days)
player_stats = make_player_stats(history_df)
venue_stats = make_venue_stats(history_df)
after_escape_stats = make_after_escape_stats(history_df)

st.success(f"本日の出走データ：{len(today_df)}艇 / 過去結果データ：{len(history_df)}艇分")

# ================================
# 画面
# ================================
tab_prediction, tab_players, tab_venues, tab_data = st.tabs(["🚤 レース予想", "選手成績", "会場分析", "データ確認"])

with tab_prediction:
    st.subheader("予想するレースを選択")
    race_options = today_df[["場番号", "レース場", "レース"]].drop_duplicates().sort_values(["場番号", "レース"])
    labels = [f"{row.レース場} {int(row.レース)}R" for row in race_options.itertuples()]
    selected_label = st.selectbox("レース", labels)
    selected_index = labels.index(selected_label)
    selected = race_options.iloc[selected_index]
    race_df = today_df[(today_df["場番号"] == selected["場番号"]) & (today_df["レース"] == selected["レース"])].sort_values("枠番")

    st.markdown(f"### {selected['レース場']} {int(selected['レース'])}R")
    st.dataframe(race_df[["枠番", "進入コース", "選手名", "全国勝率", "当地勝率", "モーター2連対率", "展示タイム", "展示ST"]], use_container_width=True, hide_index=True)
    if race_df["風速"].notna().any():
        st.caption(f"風速：{race_df['風速'].dropna().iloc[0]}m / 波高：{race_df['波高'].dropna().iloc[0] if race_df['波高'].notna().any() else '不明'}cm")

    if st.button("このレースを予想する", type="primary", use_container_width=True):
        ranking, main_combos, upset_combos = predict_race(race_df, player_stats)
        st.session_state["last_ranking"] = ranking
        st.session_state["last_main"] = main_combos
        st.session_state["last_upset"] = upset_combos
        st.session_state["last_race"] = selected_label

    if st.session_state.get("last_race") == selected_label and "last_ranking" in st.session_state:
        st.markdown("### 選手評価ランキング")
        st.dataframe(st.session_state["last_ranking"], use_container_width=True, hide_index=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 本線 3連単")
            for index, combo in enumerate(st.session_state["last_main"], start=1):
                st.write(f"{index}. **{combo}**")
        with col2:
            st.markdown("### 穴候補 3連単")
            for index, combo in enumerate(st.session_state["last_upset"], start=1):
                st.write(f"{index}. **{combo}**")
        st.caption("※予想スコアは複数指標を組み合わせた試作の評価値で、的中率を保証するものではありません。")

with tab_players:
    st.subheader("選手のコース別成績")
    if player_stats.empty:
        st.info("過去結果データがまだないため、選手成績を表示できないよ。")
    else:
        name_filter = st.text_input("選手名で絞り込み（任意）")
        view = player_stats.copy()
        if name_filter:
            view = view[view["選手名"].astype(str).str.contains(name_filter, na=False)]
        st.dataframe(view.sort_values(["選手名", "コース"]), use_container_width=True, hide_index=True)
        st.download_button("選手成績CSVをダウンロード", view.to_csv(index=False).encode("utf-8-sig"), "player_stats.csv", "text/csv")

with tab_venues:
    st.subheader("会場別 1コース逃げ率")
    if venue_stats.empty:
        st.info("会場分析に使える結果データがないよ。")
    else:
        st.dataframe(venue_stats.sort_values("1コース逃げ率(%)", ascending=False), use_container_width=True, hide_index=True)
        st.bar_chart(venue_stats.set_index("レース場")["1コース逃げ率(%)"])
    st.subheader("1コースが逃げた後の2・3着コース")
    if after_escape_stats.empty:
        st.info("逃げ後のデータがまだないよ。")
    else:
        st.dataframe(after_escape_stats.sort_values(["レース場", "コース"]), use_container_width=True, hide_index=True)

with tab_data:
    st.subheader("本日の出走データ")
    st.dataframe(today_df, use_container_width=True, hide_index=True)
    st.download_button("本日の出走データCSV", today_df.to_csv(index=False).encode("utf-8-sig"), "today_races.csv", "text/csv")
    st.subheader("過去結果データ")
    st.dataframe(history_df.head(500), use_container_width=True, hide_index=True)
    st.download_button("過去結果CSV", history_df.to_csv(index=False).encode("utf-8-sig"), "history.csv", "text/csv")

st.divider()
st.caption("このアプリは予想を補助する試作品だよ。データ欠損やAPI更新遅延があり得るため、公式情報も確認してね。舟券購入は無理のない範囲で。")
