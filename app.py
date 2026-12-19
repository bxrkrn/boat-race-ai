from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import itertools

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="競艇予想AI", page_icon="🚤", layout="wide")
st.title("🚤 競艇予想AI")
st.caption("全国24場の出走表・直前情報・過去約6か月の結果を使う3連単予想支援ツール")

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


def safe_int(value, default=None):
    number = to_num(value)
    return int(number) if number is not None else default


def stadium_name(number):
    number = safe_int(number)
    return STADIUMS.get(number, f"場番号{number}")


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

    stadiums = data.get("programs", {}).get("stadiums", {}) or {}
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
                entry = safe_int(entry_key)
                if entry is None:
                    continue
                pr = preview_racers.get(str(entry_key)) or {}
                rows.append({
                    "日付": race.get("date", str(TODAY)),
                    "場番号": safe_int(stadium_key),
                    "レース場": stadium_name(stadium_key),
                    "レース": safe_int(race_key),
                    "枠番": entry,
                    "進入コース": safe_int(pr.get("course_number"), entry),
                    "選手名": racer.get("name", "不明"),
                    "登録番号": str(racer.get("number", "")),
                    "全国勝率": to_num(racer.get("national_win_rate")),
                    "全国2連対率": to_num(racer.get("national_top_2_percent")),
                    "全国3連対率": to_num(racer.get("national_top_3_percent")),
                    "当地勝率": to_num(racer.get("local_win_rate")),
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
        url = f"{BASE_URL}/{target.year}/{date_text}.json"
        data = get_json(url)
        if not data:
            continue

        stadiums = data.get("programs", {}).get("stadiums", {}) or {}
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
                    course = safe_int(racer.get("course_number"))
                    place = safe_int(racer.get("place_number"))
                    if course not in range(1, 7) or place not in range(1, 7):
                        continue

                    rows.append({
                        "日付": race.get("date", target.isoformat()),
                        "レース場": stadium_name(stadium_key),
                        "場番号": safe_int(stadium_key),
                        "レース": safe_int(race_key),
                        "枠番": safe_int(racer.get("entry_number"), safe_int(entry_key)),
                        "登録番号": str(racer.get("number", "")),
                        "選手名": racer.get("name", "不明"),
                        "コース": course,
                        "着順": place,
                        "ST": to_num(racer.get("start_timing")),
                    })

    return pd.DataFrame(rows)


def make_player_stats(history):
    if history.empty:
        return pd.DataFrame()

    stats = history.groupby(["登録番号", "選手名", "コース"], dropna=False).agg(
        出走数=("着順", "count"),
        一着数=("着順", lambda x: int((x == 1).sum())),
        二着数=("着順", lambda x: int((x == 2).sum())),
        三着数=("着順", lambda x: int((x == 3).sum())),
        平均ST=("ST", "mean"),
    ).reset_index()

    stats["1着率(%)"] = stats["一着数"] / stats["出走数"] * 100
    stats["2連対率(%)"] = (stats["一着数"] + stats["二着数"]) / stats["出走数"] * 100
    stats["3連対率(%)"] = (
        (stats["一着数"] + stats["二着数"] + stats["三着数"])
        / stats["出走数"] * 100
    )
    return stats.round(2)


def make_venue_stats(history):
    if history.empty:
        return pd.DataFrame()

    keys = ["日付", "場番号", "レース"]
    course_one = history[history["コース"] == 1][keys + ["着順"]].rename(
        columns={"着順": "1コース着順"}
    )
    course_two = history[history["コース"] == 2][keys].drop_duplicates()

    if course_one.empty or course_two.empty:
        return pd.DataFrame()

    races = course_one.merge(course_two, on=keys, how="inner")
    result = races.groupby("場番号").agg(**{
        "対象レース数": ("1コース着順", "count"),
        "1コース一着数": ("1コース着順", lambda x: int((x == 1).sum())),
    }).reset_index()
    result["レース場"] = result["場番号"].map(stadium_name)
    result["1コース逃げ率(%)"] = (
        result["1コース一着数"] / result["対象レース数"] * 100
    )
    # 2コースが出走したレースのうち、1コースが1着になった割合を「逃がし率」とする
    result["2コース逃がし率(%)"] = result["1コース逃げ率(%)"]
    return result[[
        "レース場", "対象レース数", "1コース一着数",
        "1コース逃げ率(%)", "2コース逃がし率(%)"
    ]].round(2).sort_values("1コース逃げ率(%)", ascending=False)


def make_after_escape_stats(history):
    if history.empty:
        return pd.DataFrame()

    keys = ["日付", "場番号", "レース"]
    first_wins = history[
        (history["コース"] == 1) & (history["着順"] == 1)
    ][keys].drop_duplicates()
    if first_wins.empty:
        return pd.DataFrame()

    after = history.merge(first_wins, on=keys, how="inner")
    after = after[after["コース"].isin([2, 3, 4, 5, 6])]
    if after.empty:
        return pd.DataFrame()

    stats = after.groupby(["レース場", "コース"]).agg(
        出走数=("着順", "count"),
        二着数=("着順", lambda x: int((x == 2).sum())),
        三着数=("着順", lambda x: int((x == 3).sum())),
    ).reset_index()
    stats["2着率(%)"] = stats["二着数"] / stats["出走数"] * 100
    stats["3着率(%)"] = stats["三着数"] / stats["出走数"] * 100
    return stats.round(2)


def minmax_score(value, values, higher_is_better=True):
    number = to_num(value)
    valid = [to_num(x) for x in values]
    valid = [x for x in valid if x is not None]
    if number is None or len(valid) < 2 or max(valid) == min(valid):
        return 50.0
    score = (number - min(valid)) / (max(valid) - min(valid)) * 100
    return score if higher_is_better else 100 - score


def predict_race(race_df, player_stats):
    rows = []
    exhibition_times = race_df["展示タイム"].tolist()
    exhibition_sts = race_df["展示ST"].tolist()

    for _, racer in race_df.iterrows():
        lane = safe_int(racer["枠番"], 1)
        course = safe_int(racer["進入コース"], lane)
        registration = str(racer["登録番号"])

        player = pd.DataFrame()
        if not player_stats.empty:
            player = player_stats[
                (player_stats["登録番号"].astype(str) == registration)
                & (player_stats["コース"] == course)
            ]

        hist_win = to_num(player.iloc[0]["1着率(%)"]) if not player.empty else None
        hist_top3 = to_num(player.iloc[0]["3連対率(%)"]) if not player.empty else None
        hist_st = to_num(player.iloc[0]["平均ST"]) if not player.empty else None

        course_score = {1: 88, 2: 66, 3: 62, 4: 58, 5: 52, 6: 48}.get(course, 50)
        national_score = minmax_score(racer["全国勝率"], race_df["全国勝率"].tolist())
        local_score = minmax_score(racer["当地勝率"], race_df["当地勝率"].tolist())
        motor_score = minmax_score(racer["モーター2連対率"], race_df["モーター2連対率"].tolist())
        exhibition_score = minmax_score(racer["展示タイム"], exhibition_times, False)
        start_score = minmax_score(racer["展示ST"], exhibition_sts, False)

        total = (
            course_score * 0.25
            + national_score * 0.15
            + local_score * 0.08
            + motor_score * 0.12
            + exhibition_score * 0.15
            + start_score * 0.10
            + (hist_win if hist_win is not None else 50) * 0.08
            + (hist_top3 if hist_top3 is not None else 50) * 0.07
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
            "過去同コース出走数": int(player.iloc[0]["出走数"]) if not player.empty else 0,
            "過去同コース1着率(%)": round(hist_win, 1) if hist_win is not None else None,
            "過去同コース3連対率(%)": round(hist_top3, 1) if hist_top3 is not None else None,
            "過去同コース平均ST": round(hist_st, 3) if hist_st is not None else None,
        })

    ranking = pd.DataFrame(rows).sort_values(
        "予想スコア", ascending=False
    ).reset_index(drop=True)

    score_by_lane = {
        int(row["枠番"]): float(row["予想スコア"])
        for _, row in ranking.iterrows()
    }
    combos = []
    for combo in itertools.permutations(score_by_lane.keys(), 3):
        score = (
            score_by_lane[combo[0]] * 0.50
            + score_by_lane[combo[1]] * 0.30
            + score_by_lane[combo[2]] * 0.20
        )
        combos.append((combo, score))

    combos.sort(key=lambda x: x[1], reverse=True)
    main = ["-".join(map(str, combo)) for combo, _ in combos[:8]]
    top_lane = int(ranking.iloc[0]["枠番"])
    upset = [
        "-".join(map(str, combo))
        for combo, _ in combos if combo[0] != top_lane
    ][:5]
    return ranking, main, upset


# データ取得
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
        st.rerun()

with st.spinner("本日の出走表・直前情報を取得中..."):
    today_df = extract_today_rows()

if today_df.empty:
    st.error("本日の出走表を取得できなかったよ。APIの公開状況を確認して、少し時間をおいて更新してね。")
    st.stop()

with st.spinner(f"過去{history_days}日分の結果を集計中..."):
    history_df = get_history(history_days)

player_stats = make_player_stats(history_df)
venue_stats = make_venue_stats(history_df)
after_escape_stats = make_after_escape_stats(history_df)

st.success(
    f"本日の出走データ：{len(today_df)}艇 / "
    f"過去結果データ：{len(history_df)}艇分"
)

tab_prediction, tab_players, tab_venues, tab_data = st.tabs(
    ["🚤 レース予想", "選手成績", "会場分析", "データ確認"]
)

with tab_prediction:
    st.subheader("予想するレースを選択")
    race_options = (
        today_df[["場番号", "レース場", "レース"]]
        .drop_duplicates()
        .sort_values(["場番号", "レース"])
    )
    labels = [
        f"{row.レース場} {int(row.レース)}R"
        for row in race_options.itertuples()
    ]
    selected_label = st.selectbox("レース", labels)
    selected = race_options.iloc[labels.index(selected_label)]
    race_df = today_df[
        (today_df["場番号"] == selected["場番号"])
        & (today_df["レース"] == selected["レース"])
    ].sort_values("枠番")

    st.markdown(f"### {selected['レース場']} {int(selected['レース'])}R")
    show_columns = [
        "枠番", "進入コース", "選手名", "全国勝率", "当地勝率",
        "モーター2連対率", "展示タイム", "展示ST"
    ]
    st.dataframe(
        race_df[show_columns], use_container_width=True, hide_index=True
    )

    if race_df["風速"].notna().any():
        wind = race_df["風速"].dropna().iloc[0]
        wave = race_df["波高"].dropna().iloc[0] if race_df["波高"].notna().any() else "不明"
        st.caption(f"風速：{wind}m / 波高：{wave}cm")

    venue_name = str(selected["レース場"])
    if not venue_stats.empty:
        venue_row = venue_stats[venue_stats["レース場"] == venue_name]
        if not venue_row.empty:
            v = venue_row.iloc[0]
            st.caption(
                f"【{venue_name}の過去{history_days}日データ】"
                f" 1コース逃げ率 {v['1コース逃げ率(%)']}% / "
                f"2コース逃がし率 {v['2コース逃がし率(%)']}% "
                f"（対象 {int(v['対象レース数'])}レース）"
            )

    if st.button("このレースを予想する", type="primary", use_container_width=True):
        ranking, main_combos, upset_combos = predict_race(race_df, player_stats)
        st.session_state["last_ranking"] = ranking
        st.session_state["last_main"] = main_combos
        st.session_state["last_upset"] = upset_combos
        st.session_state["last_race"] = selected_label

    if st.session_state.get("last_race") == selected_label and "last_ranking" in st.session_state:
        st.markdown("### 選手評価ランキング")
        st.dataframe(
            st.session_state["last_ranking"],
            use_container_width=True, hide_index=True
        )
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 本線 3連単")
            for i, combo in enumerate(st.session_state["last_main"], 1):
                st.write(f"{i}. **{combo}**")
        with col2:
            st.markdown("### 穴候補 3連単")
            for i, combo in enumerate(st.session_state["last_upset"], 1):
                st.write(f"{i}. **{combo}**")
        st.caption(
            "予想スコアはコース・選手成績・モーター・展示情報を組み合わせた試作評価値。"
            "的中を保証するものではなく、欠損データがある場合は精度が下がるよ。"
        )

with tab_players:
    st.subheader("選手のコース別成績")
    if player_stats.empty:
        st.info("過去結果データがまだないため、選手成績を表示できないよ。")
    else:
        name_filter = st.text_input("選手名で絞り込み（任意）")
        view = player_stats.copy()
        if name_filter:
            view = view[
                view["選手名"].astype(str).str.contains(name_filter, na=False)
            ]
        st.dataframe(
            view.sort_values(["選手名", "コース"]),
            use_container_width=True, hide_index=True
        )

with tab_venues:
    st.subheader("会場別 1コース逃げ率・2コース逃がし率")
    if venue_stats.empty:
        st.info("会場分析に使える過去結果データがまだないよ。")
    else:
        st.dataframe(venue_stats, use_container_width=True, hide_index=True)
        st.bar_chart(
            venue_stats.set_index("レース場")[[
                "1コース逃げ率(%)", "2コース逃がし率(%)"
            ]]
        )

    st.divider()
    st.subheader("1コースが逃げた後の2・3着コース")
    if after_escape_stats.empty:
        st.info("逃げ後のデータがまだないよ。")
    else:
        st.dataframe(
            after_escape_stats.sort_values(
                ["レース場", "コース"]
            ),
            use_container_width=True, hide_index=True
        )

with tab_data:
    st.subheader("本日の出走データ")
    st.dataframe(today_df, use_container_width=True, hide_index=True)
    st.subheader("過去結果データ（先頭500件）")
    st.dataframe(
        history_df.head(500), use_container_width=True, hide_index=True
    )

st.divider()
st.caption(
    "このアプリは予想を補助する試作品だよ。APIのデータ欠損や更新遅延があり得るため、"
    "展示・進入・気象などの公式情報も確認してね。"
)
