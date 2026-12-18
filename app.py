

import streamlit as st

import pandas as pd

import requests

from datetime import datetime, timedelta

from zoneinfo import ZoneInfo

# ==================================

# 基本設定

# ==================================

st.set_page_config(

    page_title="競艇予想AI",

    page_icon="🚤",

    layout="wide"

)

BASE_URL = "https://boatraceopenapi.github.io/api/v1"

TECHNIQUES = {

    1: "逃げ",

    2: "差し",

    3: "まくり",

    4: "まくり差し",

    5: "抜き",

    6: "恵まれ"

}

st.title("🚤 競艇予想AI")

st.write("全国のレース情報・選手成績・決まり手を分析するツール")

# ==================================

# JSON取得

# ==================================

@st.cache_data(ttl=600)

def get_json(url):

    try:

        response = requests.get(url, timeout=30)

        if response.status_code != 200:

            return None

        return response.json()

    except Exception:

        return None

# ==================================

# 今日の出走表

# ==================================

def get_today_races():

    data = get_json(

        f"{BASE_URL}/today.json"

    )

    if not data:

        return pd.DataFrame()

    records = []

    stadiums = (

        data.get("programs", {})

        .get("stadiums", {})

    )

    for stadium_number, stadium in stadiums.items():

        races = stadium.get("races", {})

        for race_number, race in races.items():

            racers = race.get("racers", {})

            for entry_number, racer in racers.items():

                records.append({

                    "レース場番号": stadium_number,

                    "レース番号": race_number,

                    "枠番": entry_number,

                    "選手名": racer.get("name"),

                    "登録番号": racer.get("number"),

                    "級別": racer.get("rank_number_source"),

                    "全国勝率": racer.get("national_win_rate"),

                    "全国2連対率": racer.get("national_top_2_percent"),

                    "全国3連対率": racer.get("national_top_3_percent"),

                    "当地勝率": racer.get("local_win_rate"),

                    "モーター2連対率": racer.get("motor_top_2_percent")

                })

    return pd.DataFrame(records)

# ==================================

# 過去のレース結果取得

# ==================================

def get_history(days):

    records = []

    race_records = []

    today = datetime.now(

        ZoneInfo("Asia/Tokyo")

    ).date()

    progress = st.progress(0)

    status = st.empty()

    for i in range(days):

        target_date = today - timedelta(days=i + 1)

        date_text = target_date.strftime("%Y%m%d")

        year_text = target_date.strftime("%Y")

        url = (

            f"{BASE_URL}/{year_text}/{date_text}.json"

        )

        status.write(

            f"取得中：{target_date.strftime('%Y-%m-%d')}"

        )

        data = get_json(url)

        if data:

            stadiums = (

                data.get("programs", {})

                .get("stadiums", {})

            )

            for stadium_number, stadium in stadiums.items():

                races = stadium.get("races", {})

                for race_number, race in races.items():

                    result = race.get("result") or {}

                    racers = result.get("racers") or {}

                    if not racers:

                        continue

                    technique_number = result.get(

                        "technique_number"

                    )

                    try:

                        technique_number = int(technique_number)

                    except (ValueError, TypeError):

                        technique_number = None

                    technique_name = TECHNIQUES.get(

                        technique_number,

                        "不明"

                    )

                    winner_name = None

                    winner_number = None

                    # まず1着選手を確認

                    for entry_number, racer in racers.items():

                        place = racer.get("place_number")

                        try:

                            place = int(place)

                        except (ValueError, TypeError):

                            continue

                        if place == 1:

                            winner_name = racer.get("name")

                            winner_number = racer.get("number")

                            break

                    # レース単位の決まり手記録

                    if winner_name and technique_number in TECHNIQUES:

                        race_records.append({

                            "日付": target_date.strftime("%Y-%m-%d"),

                            "レース場番号": str(stadium_number),

                            "レース番号": str(race_number),

                            "決まり手番号": technique_number,

                            "決まり手": technique_name,

                            "1着選手": winner_name,

                            "登録番号": winner_number

                        })

                    # 選手ごとの成績記録

                    for entry_number, racer in racers.items():

                        place = racer.get("place_number")

                        course = racer.get("course_number")

                        start_timing = racer.get("start_timing")

                        try:

                            place = int(place)

                            course = int(course)

                        except (ValueError, TypeError):

                            continue

                        if place < 1 or place > 6:

                            continue

                        if course < 1 or course > 6:

                            continue

                        try:

                            start_timing = float(start_timing)

                        except (ValueError, TypeError):

                            start_timing = None

                        is_winner = (place == 1)

                        records.append({

                            "日付": target_date.strftime("%Y-%m-%d"),

                            "レース場番号": str(stadium_number),

                            "レース番号": str(race_number),

                            "選手登録番号": racer.get("number"),

                            "選手名": racer.get("name"),

                            "枠番": entry_number,

                            "コース": course,

                            "着順": place,

                            "ST": start_timing,

                            "決まり手": (

                                technique_name

                                if is_winner

                                else None

                            )

                        })

        progress.progress((i + 1) / days)

    progress.empty()

    status.empty()

    return records, race_records

# ==================================

# 選手別・コース別成績

# ==================================

def make_statistics(records):

    if not records:

        return pd.DataFrame()

    df = pd.DataFrame(records)

    df["選手登録番号"] = pd.to_numeric(

        df["選手登録番号"],

        errors="coerce"

    )

    df["ST"] = pd.to_numeric(

        df["ST"],

        errors="coerce"

    )

    df = df.dropna(

        subset=[

            "選手登録番号",

            "選手名",

            "コース",

            "着順"

        ]

    )

    grouped = df.groupby(

        ["選手登録番号", "選手名", "コース"]

    )

    stats = grouped.agg(

        出走数=("着順", "count"),

        一着数=("着順", lambda x: (x == 1).sum()),

        二着数=("着順", lambda x: (x == 2).sum()),

        三着数=("着順", lambda x: (x == 3).sum()),

        ST平均=("ST", "mean")

    ).reset_index()

    stats["2連対数"] = (

        stats["一着数"] + stats["二着数"]

    )

    stats["3連対数"] = (

        stats["一着数"]

        + stats["二着数"]

        + stats["三着数"]

    )

    stats["1着率(%)"] = (

        stats["一着数"] / stats["出走数"] * 100

    ).round(1)

    stats["2連対率(%)"] = (

        stats["2連対数"] / stats["出走数"] * 100

    ).round(1)

    stats["3連対率(%)"] = (

        stats["3連対数"] / stats["出走数"] * 100

    ).round(1)

    stats["ST平均"] = stats["ST平均"].round(3)

    stats = stats.sort_values(

        ["選手登録番号", "コース"]

    )

    return stats

# ==================================

# 選手別・決まり手集計

# ==================================

def make_player_techniques(records):

    if not records:

        return pd.DataFrame()

    df = pd.DataFrame(records)

    winners = df[

        (df["着順"] == 1)

        & df["決まり手"].notna()

    ].copy()

    if winners.empty:

        return pd.DataFrame()

    result = pd.crosstab(

        [

            winners["選手登録番号"],

            winners["選手名"]

        ],

        winners["決まり手"]

    ).reset_index()

    for name in TECHNIQUES.values():

        if name not in result.columns:

            result[name] = 0

    result["決まり手合計"] = result[

        list(TECHNIQUES.values())

    ].sum(axis=1)

    return result

# ==================================

# レース場別・決まり手集計

# ==================================

def make_stadium_techniques(race_records):

    if not race_records:

        return pd.DataFrame()

    df = pd.DataFrame(race_records)

    result = pd.crosstab(

        df["レース場番号"],

        df["決まり手"]

    ).reset_index()

    for name in TECHNIQUES.values():

        if name not in result.columns:

            result[name] = 0

    result["レース数"] = result[

        list(TECHNIQUES.values())

    ].sum(axis=1)

    return result.sort_values("レース場番号")

# ==================================

# 今日の出走表画面

# ==================================

st.header("📋 今日の出走表")

today_df = get_today_races()

if not today_df.empty:

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "出場選手数",

        len(today_df)

    )

    race_count = today_df.groupby(

        ["レース場番号", "レース番号"]

    ).ngroups

    col2.metric("レース数", race_count)

    col3.metric(

        "開催場数",

        today_df["レース場番号"].nunique()

    )

    stadium_options = sorted(

        today_df["レース場番号"].unique(),

        key=lambda x: int(x)

    )

    selected_stadium = st.selectbox(

        "レース場番号を選択",

        stadium_options

    )

    stadium_df = today_df[

        today_df["レース場番号"] == selected_stadium

    ]

    race_options = sorted(

        stadium_df["レース番号"].unique(),

        key=lambda x: int(x)

    )

    selected_race = st.selectbox(

        "レース番号を選択",

        race_options

    )

    display_df = stadium_df[

        stadium_df["レース番号"] == selected_race

    ]

    st.dataframe(

        display_df,

        use_container_width=True,

        hide_index=True

    )

    csv_data = display_df.to_csv(

        index=False

    ).encode("utf-8-sig")

    st.download_button(

        "今日の出走表をCSV保存",

        data=csv_data,

        file_name="today_race.csv",

        mime="text/csv"

    )

else:

    st.warning("今日の出走表データを取得できませんでした。")

# ==================================

# 過去データ分析画面

# ==================================

st.divider()

st.header("📊 過去の成績分析")

history_days = st.selectbox(

    "集計する過去の日数",

    [7, 14, 30],

    index=2

)

if st.button("過去データを取得して集計する"):

    with st.spinner("過去データを取得中..."):

        history_records, race_records = get_history(

            history_days

        )

        st.session_state["history_records"] = history_records

        st.session_state["race_records"] = race_records

        st.session_state["statistics_df"] = make_statistics(

            history_records

        )

        st.session_state["player_techniques"] = make_player_techniques(

            history_records

        )

        st.session_state["stadium_techniques"] = make_stadium_techniques(

            race_records

        )

# ==================================

# 集計結果表示

# ==================================

if "statistics_df" in st.session_state:

    statistics_df = st.session_state["statistics_df"]

    history_records = st.session_state["history_records"]

    st.success(

        f"選手の出走記録：{len(history_records):,}件"

    )

    if not statistics_df.empty:

        st.subheader("選手別・コース別成績")

        player_options = sorted(

            statistics_df["選手名"].dropna().unique()

        )

        selected_player = st.selectbox(

            "選手を選択",

            player_options

        )

        player_df = statistics_df[

            statistics_df["選手名"] == selected_player

        ]

        st.dataframe(

            player_df,

            use_container_width=True,

            hide_index=True

        )

        csv_data = statistics_df.to_csv(

            index=False

        ).encode("utf-8-sig")

        st.download_button(

            "全選手の成績をCSV保存",

            data=csv_data,

            file_name="course_statistics.csv",

            mime="text/csv"

        )

# ==================================

# 選手別・決まり手表示

# ==================================

if "player_techniques" in st.session_state:

    st.divider()

    st.header("🏁 選手別・決まり手分析")

    technique_df = st.session_state["player_techniques"]

    if not technique_df.empty:

        technique_players = sorted(

            technique_df["選手名"].dropna().unique()

        )

        selected_technique_player = st.selectbox(

            "決まり手を確認する選手",

            technique_players,

            key="technique_player"

        )

        selected_df = technique_df[

            technique_df["選手名"] == selected_technique_player

        ]

        st.dataframe(

            selected_df,

            use_container_width=True,

            hide_index=True

        )

        st.caption(

            "決まり手は、そのレースで1着になった選手にのみ集計しているよ。"

        )

    else:

        st.info("決まり手データがまだありません。")

# ==================================

# レース場別・決まり手表示

# ==================================

if "stadium_techniques" in st.session_state:

    st.divider()

    st.header("🏟️ レース場別・決まり手傾向")

    stadium_df = st.session_state["stadium_techniques"]

    if not stadium_df.empty:

        st.dataframe(

            stadium_df,

            use_container_width=True,

            hide_index=True

        )

        csv_data = stadium_df.to_csv(

            index=False

        ).encode("utf-8-sig")

        st.download_button(

            "レース場別決まり手をCSV保存",

            data=csv_data,

            file_name="stadium_techniques.csv",

            mime="text/csv"

        )

    else:

        st.info("レース場別の決まり手データがありません。")

st.divider()

st.caption(

    "データ提供：Boatrace Open API（非公式）"

)
