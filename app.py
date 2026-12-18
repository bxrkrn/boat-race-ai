

import streamlit as st

import pandas as pd

import requests

import itertools

from datetime import datetime, timedelta

from zoneinfo import ZoneInfo

# =====================================

# 競艇予想AI 基本設定

# =====================================

st.set_page_config(

    page_title="競艇予想AI",

    page_icon="🚤",

    layout="wide"

)

BASE_URL = "https://boatraceopenapi.github.io/api/v1"

STADIUMS = {

    1: "桐生",

    2: "戸田",

    3: "江戸川",

    4: "平和島",

    5: "多摩川",

    6: "浜名湖",

    7: "蒲郡",

    8: "常滑",

    9: "津",

    10: "三国",

    11: "びわこ",

    12: "住之江",

    13: "尼崎",

    14: "鳴門",

    15: "丸亀",

    16: "児島",

    17: "宮島",

    18: "徳山",

    19: "下関",

    20: "若松",

    21: "芦屋",

    22: "福岡",

    23: "唐津",

    24: "大村"

}

TODAY = datetime.now(

    ZoneInfo("Asia/Tokyo")

).date()

# =====================================

# APIデータ取得

# =====================================

@st.cache_data(ttl=600)

def get_json(url):

    try:

        response = requests.get(

            url,

            timeout=20

        )

        response.raise_for_status()

        return response.json()

    except Exception:

        return None

def stadium_name(number):

    try:

        return STADIUMS.get(

            int(number),

            str(number)

        )

    except Exception:

        return str(number)

# =====================================

# 本日の出走表

# =====================================

@st.cache_data(ttl=300)

def get_today_races():

    data = get_json(

        BASE_URL + "/today.json"

    )

    if not data:

        return pd.DataFrame()

    stadiums = (

        data.get("programs", {})

        .get("stadiums", {})

    )

    records = []

    for stadium_number, stadium in stadiums.items():

        races = stadium.get("races") or {}

        for race_number, race in races.items():

            racers = race.get("racers") or {}

            preview = race.get("preview") or {}

            preview_racers = (

                preview.get("racers") or {}

            )

            for entry_number, racer in racers.items():

                preview_racer = (

                    preview_racers.get(

                        str(entry_number)

                    ) or {}

                )

                records.append({

                    "レース場": stadium_name(

                        stadium_number

                    ),

                    "レース場番号": int(

                        stadium_number

                    ),

                    "レース番号": int(

                        race_number

                    ),

                    "枠番": int(

                        entry_number

                    ),

                    "選手名": racer.get("name"),

                    "登録番号": racer.get("number"),

                    "級別": racer.get("rank_number"),

                    "全国勝率": racer.get(

                        "national_win_rate"

                    ),

                    "全国2連対率": racer.get(

                        "national_top_2_percent"

                    ),

                    "全国3連対率": racer.get(

                        "national_top_3_percent"

                    ),

                    "当地勝率": racer.get(

                        "local_win_rate"

                    ),

                    "モーター2連対率": racer.get(

                        "motor_top_2_percent"

                    ),

                    "展示タイム": preview_racer.get(

                        "exhibition_time"

                    ),

                    "展示ST": preview_racer.get(

                        "start_timing"

                    ),

                    "進入コース": preview_racer.get(

                        "course_number"

                    )

                })

    return pd.DataFrame(records)

# =====================================

# 過去レースデータ

# =====================================

@st.cache_data(ttl=3600)

def get_history(days):

    records = []

    for offset in range(1, days + 1):

        target_date = (

            TODAY - timedelta(days=offset)

        )

        date_text = target_date.strftime(

            "%Y%m%d"

        )

        year_text = target_date.strftime(

            "%Y"

        )

        url = (

            f"{BASE_URL}/{year_text}/{date_text}.json"

        )

        data = get_json(url)

        if not data:

            continue

        stadiums = (

            data.get("programs", {})

            .get("stadiums", {})

        )

        for stadium_number, stadium in stadiums.items():

            races = stadium.get("races") or {}

            for race_number, race in races.items():

                result = race.get("result") or {}

                racers = result.get("racers") or {}

                for entry_number, racer in racers.items():

                    course = racer.get(

                        "course_number"

                    )

                    place = racer.get(

                        "place_number"

                    )

                    if course is None or place is None:

                        continue

                    records.append({

                        "日付": date_text,

                        "レース場": stadium_name(

                            stadium_number

                        ),

                        "レース場番号": int(

                            stadium_number

                        ),

                        "レース番号": int(

                            race_number

                        ),

                        "枠番": entry_number,

                        "コース": course,

                        "登録番号": racer.get(

                            "number"

                        ),

                        "選手名": racer.get(

                            "name"

                        ),

                        "着順": place,

                        "ST": racer.get(

                            "start_timing"

                        )

                    })

    return pd.DataFrame(records)
    
    

# =====================================

# 選手成績分析

# =====================================

def make_statistics(history_df):

    if history_df.empty:

        return pd.DataFrame()

    df = history_df.copy()

    df["着順"] = pd.to_numeric(

        df["着順"],

        errors="coerce"

    )

    df["コース"] = pd.to_numeric(

        df["コース"],

        errors="coerce"

    )

    df["ST"] = pd.to_numeric(

        df["ST"],

        errors="coerce"

    )

    stats = df.groupby(

        ["登録番号", "選手名", "コース"]

    ).agg(

        出走数=("着順", "count"),

        1着数=("着順", lambda x: (x == 1).sum()),

        2着数=("着順", lambda x: (x == 2).sum()),

        3着数=("着順", lambda x: (x == 3).sum()),

        平均ST=("ST", "mean")

    ).reset_index()

    stats["1着率(%)"] = (

        stats["1着数"] / stats["出走数"] * 100

    )

    stats["2連対率(%)"] = (

        (stats["1着数"] + stats["2着数"])

        / stats["出走数"] * 100

    )

    stats["3連対率(%)"] = (

        (

            stats["1着数"]

            + stats["2着数"]

            + stats["3着数"]

        )

        / stats["出走数"] * 100

    )

    return stats.round(2)

# =====================================

# 会場別1コース逃げ分析

# =====================================

def make_stadium_escape(history_df):

    if history_df.empty:

        return pd.DataFrame()

    df = history_df.copy()

    df["コース"] = pd.to_numeric(

        df["コース"],

        errors="coerce"

    )

    df["着順"] = pd.to_numeric(

        df["着順"],

        errors="coerce"

    )

    course1 = df[

        df["コース"] == 1

    ]

    result = course1.groupby(

        "レース場"

    ).agg(

        出走数=("着順", "count"),

        1コース1着数=(

            "着順",

            lambda x: (x == 1).sum()

        )

    ).reset_index()

    result["1コース逃げ率(%)"] = (

        result["1コース1着数"]

        / result["出走数"] * 100

    )

    result["2コース逃がし率(%)"] = (

        result["1コース1着数"]

        / result["出走数"] * 100

    )

    return result.round(2)

# =====================================

# 1コース逃げ後の2着・3着分析

# =====================================

def make_after_escape(history_df):

    if history_df.empty:

        return pd.DataFrame()

    df = history_df.copy()

    df["コース"] = pd.to_numeric(

        df["コース"],

        errors="coerce"

    )

    df["着順"] = pd.to_numeric(

        df["着順"],

        errors="coerce"

    )

    course1 = df[

        (df["コース"] == 1)

        & (df["着順"] == 1)

    ]

    winners = course1[

        ["日付", "レース場番号", "レース番号"]

    ].drop_duplicates()

    merged = df.merge(

        winners,

        on=[

            "日付",

            "レース場番号",

            "レース番号"

        ],

        how="inner"

    )

    merged = merged[

        merged["コース"] != 1

    ]

    if merged.empty:

        return pd.DataFrame()

    result = merged.groupby(

        ["レース場", "コース"]

    ).agg(

        出現数=("着順", "count"),

        2着数=(

            "着順",

            lambda x: (x == 2).sum()

        ),

        3着数=(

            "着順",

            lambda x: (x == 3).sum()

        )

    ).reset_index()

    result["2着率(%)"] = (

        result["2着数"]

        / result["出現数"] * 100

    )

    result["3着率(%)"] = (

        result["3着数"]

        / result["出現数"] * 100

    )

    return result.round(2)

# =====================================

# 数値変換

# =====================================

def safe_number(value, default=0):

    try:

        if value is None or pd.isna(value):

            return default

        return float(value)

    except (ValueError, TypeError):

        return default
        
        
# =====================================

# 競艇予想エンジン

# =====================================

def make_race_prediction(

    race_df,

    stats_df,

    after_escape_df,

    stadium

):

    if race_df.empty:

        return pd.DataFrame(), [], []

    racers = []

    for _, row in race_df.iterrows():

        lane = int(row["枠番"])

        course = safe_number(

            row.get("進入コース"),

            lane

        )

        course = int(course) if course else lane

        exhibition_time = safe_number(

            row.get("展示タイム"),

            None

        )

        exhibition_st = safe_number(

            row.get("展示ST"),

            None

        )

        national = safe_number(

            row.get("全国勝率"),

            5

        )

        local = safe_number(

            row.get("当地勝率"),

            5

        )

        motor = safe_number(

            row.get("モーター2連対率"),

            30

        )

        player_stats = pd.DataFrame()

        if not stats_df.empty:

            player_stats = stats_df[

                (stats_df["登録番号"].astype(str)

                 == str(row["登録番号"]))

                & (stats_df["コース"] == course)

            ]

        course_score = 50.0

        if not player_stats.empty:

            stat = player_stats.iloc[0]

            course_score = (

                safe_number(stat["1着率(%)"]) * 0.5

                + safe_number(stat["2連対率(%)"]) * 0.3

                + safe_number(stat["3連対率(%)"]) * 0.2

            )

        time_score = 50.0

        if exhibition_time is not None:

            time_score = max(

                0,

                min(

                    100,

                    100 - (exhibition_time - 6.50) * 40

                )

            )

        st_score = 50.0

        if exhibition_st is not None:

            if exhibition_st < 0:

                st_score = 10

            else:

                st_score = max(

                    0,

                    min(

                        100,

                        100 - abs(exhibition_st - 0.12) * 250

                    )

                )

        national_score = max(

            0,

            min(100, national * 12)

        )

        local_score = max(

            0,

            min(100, local * 12)

        )

        motor_score = max(

            0,

            min(100, motor)

        )

        score = (

            course_score * 0.30

            + time_score * 0.20

            + st_score * 0.15

            + national_score * 0.10

            + local_score * 0.05

            + motor_score * 0.20

        )

        racers.append({

            "枠番": lane,

            "進入コース": course,

            "選手名": row["選手名"],

            "展示タイム": exhibition_time,

            "展示ST": exhibition_st,

            "コース成績評価": round(

                course_score, 1

            ),

            "評価スコア": round(

                score, 2

            )

        })

    ranking = pd.DataFrame(

        racers

    ).sort_values(

        "評価スコア",

        ascending=False

    ).reset_index(drop=True)

    score_by_lane = {

        int(row["枠番"]): float(row["評価スコア"])

        for _, row in ranking.iterrows()

    }

    lanes = list(score_by_lane.keys())

    combinations = []

    for combo in itertools.permutations(lanes, 3):

        first, second, third = combo

        score = (

            score_by_lane[first] * 0.50

            + score_by_lane[second] * 0.30

            + score_by_lane[third] * 0.20

        )

        if first == 1 and not after_escape_df.empty:

            venue_data = after_escape_df[

                after_escape_df["レース場"] == stadium

            ]

            for target_lane, weight, column in [

                (second, 0.10, "2着率(%)"),

                (third, 0.05, "3着率(%)")

            ]:

                course_data = venue_data[

                    venue_data["コース"] == target_lane

                ]

                if not course_data.empty:

                    score += (

                        safe_number(

                            course_data.iloc[0][column]

                        ) * weight

                    )

        combinations.append({

            "買い目": (

                f"{first}-{second}-{third}"

            ),

            "評価スコア": round(score, 2)

        })

    combo_df = pd.DataFrame(

        combinations

    ).sort_values(

        "評価スコア",

        ascending=False

    )

    main_bets = combo_df.head(8)[

        "買い目"

    ].tolist()

    top_boat = int(

        ranking.iloc[0]["枠番"]

    )

    upset_df = combo_df[

        combo_df["買い目"].apply(

            lambda x: int(x.split("-")[0]) != top_boat

        )

    ]

    upset_bets = upset_df.head(5)[

        "買い目"

    ].tolist()

    return ranking, main_bets, upset_bets
    

# =====================================

# アプリ画面

# =====================================

st.title("🚤 競艇予想AI")

st.caption("全国24場対応・データ分析型予想システム")

if st.button("🔄 データを更新"):

    st.cache_data.clear()

    st.rerun()

# =====================================

# 本日の出走データ

# =====================================

with st.spinner("本日のレース情報を取得中..."):

    today_df = get_today_races()

if today_df.empty:

    st.error(

        "本日の出走データを取得できなかったよ。"

    )

    st.stop()

st.success(

    f"本日の出走データ：{len(today_df)}艇"

)

# =====================================

# サイドバー設定

# =====================================

with st.sidebar:

    st.header("分析設定")

    history_days = st.selectbox(

        "過去データの期間",

        [7, 14, 30],

        index=2

    )

# =====================================

# 過去データ分析

# =====================================

with st.spinner("過去のレースデータを分析中..."):

    history_df = get_history(history_days)

stats_df = make_statistics(

    history_df

)

escape_df = make_stadium_escape(

    history_df

)

after_escape_df = make_after_escape(

    history_df

)

# =====================================

# タブ作成

# =====================================

tab1, tab2, tab3, tab4 = st.tabs([

    "レース予想",

    "選手成績",

    "会場分析",

    "データ確認"

])

# =====================================

# タブ1：レース予想

# =====================================

with tab1:

    st.header("レースを選択")

    stadium_options = sorted(

        today_df["レース場"].dropna().unique().tolist()

    )

    selected_stadium = st.selectbox(

        "レース場",

        stadium_options

    )

    stadium_races = today_df[

        today_df["レース場"] == selected_stadium

    ]

    race_options = sorted(

        stadium_races["レース番号"].unique().tolist()

    )

    selected_race = st.selectbox(

        "レース番号",

        race_options

    )

    race_df = stadium_races[

        stadium_races["レース番号"] == selected_race

    ].copy()

    st.subheader(

        f"{selected_stadium} {selected_race}R 出走表"

    )

    display_columns = [

        "枠番",

        "選手名",

        "級別",

        "全国勝率",

        "当地勝率",

        "モーター2連対率",

        "展示タイム",

        "展示ST",

        "進入コース"

    ]

    st.dataframe(

        race_df[display_columns],

        use_container_width=True,

        hide_index=True

    )

    if st.button("🔮 このレースを予想する"):

        ranking, main_bets, upset_bets = (

            make_race_prediction(

                race_df,

                stats_df,

                after_escape_df,

                selected_stadium

            )

        )

        st.session_state["ranking"] = ranking

        st.session_state["main_bets"] = main_bets

        st.session_state["upset_bets"] = upset_bets

        st.session_state["predicted_race"] = (

            selected_stadium,

            selected_race

        )

    if "ranking" in st.session_state:

        if st.session_state.get(

            "predicted_race"

        ) == (

            selected_stadium,

            selected_race

        ):

            st.divider()

            st.subheader("🏆 選手評価ランキング")

            st.dataframe(

                st.session_state["ranking"],

                use_container_width=True,

                hide_index=True

            )

            st.subheader("🎯 本線3連単")

            for bet in st.session_state["main_bets"]:

                st.write(f"・{bet}")

            st.subheader("💥 穴狙い3連単")

            for bet in st.session_state["upset_bets"]:

                st.write(f"・{bet}")

            st.info(

                "評価スコアは独自の計算値で、"

                "的中確率そのものではないよ。"

            )

# =====================================

# タブ2：選手成績

# =====================================

with tab2:

    st.header("選手のコース別成績")

    if stats_df.empty:

        st.warning(

            "過去データがまだないよ。"

        )

    else:

        player_names = sorted(

            stats_df["選手名"].dropna().unique().tolist()

        )

        selected_player = st.selectbox(

            "選手を選択",

            player_names

        )

        player_df = stats_df[

            stats_df["選手名"] == selected_player

        ]

        st.dataframe(

            player_df,

            use_container_width=True,

            hide_index=True

        )

        csv = player_df.to_csv(

            index=False

        ).encode("utf-8-sig")

        st.download_button(

            "選手成績CSVをダウンロード",

            csv,

            file_name="player_statistics.csv",

            mime="text/csv"

        )

# =====================================

# タブ3：会場分析

# =====================================

with tab3:

    st.header("会場別分析")

    st.subheader(

        "1コース逃げ率・2コース逃がし率"

    )

    if escape_df.empty:

        st.warning(

            "会場データがまだないよ。"

        )

    else:

        st.dataframe(

            escape_df,

            use_container_width=True,

            hide_index=True

        )

    st.subheader(

        "1コース逃げ後の2着・3着傾向"

    )

    if after_escape_df.empty:

        st.warning(

            "データがまだないよ。"

        )

    else:

        venue_options = sorted(

            after_escape_df["レース場"].unique()

        )

        venue_filter = st.selectbox(

            "分析する会場",

            venue_options

        )

        venue_after = after_escape_df[

            after_escape_df["レース場"] == venue_filter

        ]

        st.dataframe(

            venue_after,

            use_container_width=True,

            hide_index=True

        )

# =====================================

# タブ4：データ確認

# =====================================

with tab4:

    st.header("取得データ")

    st.write(

        f"本日の出走データ：{len(today_df)}艇"

    )

    st.write(

        f"過去データ：{len(history_df)}艇分"

    )

    st.write(

        f"分析期間：過去{history_days}日"

    )

    st.subheader("本日の出走表")

    st.dataframe(

        today_df,

        use_container_width=True,

        hide_index=True

    )

    today_csv = today_df.to_csv(

        index=False

    ).encode("utf-8-sig")

    st.download_button(

        "本日の出走データCSV",

        today_csv,

        file_name="today_races.csv",

        mime="text/csv"

    )

    st.subheader("過去レースデータ")

    st.dataframe(

        history_df,

        use_container_width=True,

        hide_index=True

    )

    history_csv = history_df.to_csv(

        index=False

    ).encode("utf-8-sig")

    st.download_button(

        "過去データCSV",

        history_csv,

        file_name="history_races.csv",

        mime="text/csv"

    )

# =====================================

# 最後の表示

# =====================================

st.divider()

st.caption(

    "データ提供：Boatrace Open API（非公式）"

)

st.caption(

    "予想は参考情報。舟券購入は自己責任でお願いします。"

)