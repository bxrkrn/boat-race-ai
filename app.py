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

STADIUMS = {

    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島",

    5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑",

    9: "津", 10: "三国", 11: "びわこ", 12: "住之江",

    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島",

    17: "宮島", 18: "徳山", 19: "下関", 20: "若松",

    21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"

}

TECHNIQUES = {

    1: "逃げ",

    2: "差し",

    3: "まくり",

    4: "まくり差し",

    5: "抜き",

    6: "恵まれ"

}

st.title("🚤 競艇予想AI")

st.write("全国24場・選手成績・決まり手・逃げ率を分析")

# ==================================

# データ取得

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

def to_int(value):

    try:

        return int(value)

    except (ValueError, TypeError):

        return None

def to_float(value):

    try:

        return float(value)

    except (ValueError, TypeError):

        return None

def stadium_name(number):

    number = to_int(number)

    return STADIUMS.get(number, f"不明({number})")

# ==================================

# 今日の出走表

# ==================================

def get_today_races():

    data = get_json(f"{BASE_URL}/today.json")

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
　　　　　　　　racers = race.get("racers") or {}

            preview = race.get("preview") or {}

            preview_racers = preview.get("racers") or {}

            race_key = (

                int(stadium_number),

                int(race_number)

            )

            race_objects[race_key] = race

            for entry_number, racer in racers.items():

                preview_racer = (

                    preview_racers.get(str(entry_number)) or {}

                )

                records.append({

                    "レース場": stadium_name(stadium_number),

                    "レース場番号": int(stadium_number),

                    "レース番号": int(race_number),

                    "枠番": int(entry_number),

                    "選手名": racer.get("name"),

                    "登録番号": racer.get("number"),

                    "級別": racer.get("rank_number"),

                    "全国勝率": racer.get("national_win_rate"),

                    "全国2連対率": racer.get("national_top_2_percent"),

                    "全国3連対率": racer.get("national_top_3_percent"),

                    "当地勝率": racer.get("local_win_rate"),

                    "当地2連対率": racer.get("local_top_2_percent"),

                    "モーター2連対率": racer.get("motor_top_2_percent"),

                    "平均ST": racer.get("average_start_timing"),

                    "展示タイム": preview_racer.get("exhibition_time"),

                    "展示ST": preview_racer.get("start_timing"),

                    "進入コース": preview_racer.get("course_number")

                })
            
    return pd.DataFrame(records)

# ==================================

# 過去データ取得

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

        url = f"{BASE_URL}/{year_text}/{date_text}.json"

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

                    result_racers = result.get("racers") or {}

                    if not result_racers:

                        continue

                    boats = []

                    for entry_number, racer in result_racers.items():

                        course = to_int(racer.get("course_number"))

                        place = to_int(racer.get("place_number"))

                        if course is None or place is None:

                            continue

                        if course < 1 or course > 6:

                            continue

                        if place < 1 or place > 6:

                            continue

                        st_value = to_float(

                            racer.get("start_timing")

                        )

                        boat = {

                            "枠番": to_int(entry_number),

                            "コース": course,

                            "着順": place,

                            "選手名": racer.get("name"),

                            "登録番号": racer.get("number"),

                            "ST": st_value

                        }

                        boats.append(boat)

                        records.append({

                            "日付": target_date.strftime("%Y-%m-%d"),

                            "レース場番号": to_int(stadium_number),

                            "レース場": stadium_name(stadium_number),

                            "レース番号": race_number,

                            "選手登録番号": racer.get("number"),

                            "選手名": racer.get("name"),

                            "枠番": to_int(entry_number),

                            "コース": course,

                            "着順": place,

                            "ST": st_value

                        })

                    if not boats:

                        continue

                    technique_number = to_int(

                        result.get("technique_number")

                    )

                    technique_name = TECHNIQUES.get(

                        technique_number,

                        "不明"

                    )

                    course1 = next(

                        (b for b in boats if b["コース"] == 1),

                        None

                    )

                    course2 = next(

                        (b for b in boats if b["コース"] == 2),

                        None

                    )

                    second = next(

                        (b for b in boats if b["着順"] == 2),

                        None

                    )

                    third = next(

                        (b for b in boats if b["着順"] == 3),

                        None

                    )

                    winner = next(

                        (b for b in boats if b["着順"] == 1),

                        None

                    )

                    # 1～6着が確認できるレースだけを集計

                    race_records.append({

                        "日付": target_date.strftime("%Y-%m-%d"),

                        "レース場番号": to_int(stadium_number),

                        "レース場": stadium_name(stadium_number),

                        "レース番号": race_number,

                        "決まり手番号": technique_number,

                        "決まり手": technique_name,

                        "1コース選手": (

                            course1["選手名"] if course1 else None

                        ),

                        "1コース登録番号": (

                            course1["登録番号"] if course1 else None

                        ),

                        "1コース着順": (

                            course1["着順"] if course1 else None

                        ),

                        "2コース選手": (

                            course2["選手名"] if course2 else None

                        ),

                        "2コース登録番号": (

                            course2["登録番号"] if course2 else None

                        ),

                        "1着コース": (

                            winner["コース"] if winner else None

                        ),

                        "2着コース": (

                            second["コース"] if second else None

                        ),

                        "3着コース": (

                            third["コース"] if third else None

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

        df["選手登録番号"], errors="coerce"

    )

    df["ST"] = pd.to_numeric(

        df["ST"], errors="coerce"

    )

    df = df.dropna(

        subset=["選手登録番号", "選手名", "コース", "着順"]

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

    stats["2連対数"] = stats["一着数"] + stats["二着数"]

    stats["3連対数"] = (

        stats["一着数"] + stats["二着数"] + stats["三着数"]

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

    return stats.sort_values(

        ["選手登録番号", "コース"]

    )

# ==================================

# 選手別・決まり手集計

# ==================================

def make_player_techniques(records):

    if not records:

        return pd.DataFrame()

    df = pd.DataFrame(records)

    winners = df[

        (df["着順"] == 1)

    ].copy()

    if winners.empty:

        return pd.DataFrame()

    result = pd.crosstab(

        [winners["選手登録番号"], winners["選手名"]],

        winners["コース"]

    ).reset_index()

    # 1着になったコースの集計

    result = result.rename(

        columns={

            1: "1コース1着数",

            2: "2コース1着数",

            3: "3コース1着数",

            4: "4コース1着数",

            5: "5コース1着数",

            6: "6コース1着数"

        }

    )

    return result

def make_technique_table(race_records):

    if not race_records:

        return pd.DataFrame()

    df = pd.DataFrame(race_records)

    df = df[df["決まり手"].isin(TECHNIQUES.values())]

    if df.empty:

        return pd.DataFrame()

    result = pd.crosstab(

        df["レース場"],

        df["決まり手"]

    ).reset_index()

    for name in TECHNIQUES.values():

        if name not in result.columns:

            result[name] = 0

    return result

# ==================================

# レース場別・逃げ率と逃がし率

# ==================================

def make_stadium_escape(race_records):

    if not race_records:

        return pd.DataFrame()

    df = pd.DataFrame(race_records)

    rows = []

    for stadium, group in df.groupby("レース場"):

        # 1コース艇と2コース艇が確認できるレース

        valid = group.dropna(

            subset=["1コース着順", "1コース選手", "2コース選手"]

        )

        if valid.empty:

            continue

        # 1コースから逃げて1着になった回数

        escaped = valid[

            (valid["1コース着順"] == 1)

            & (valid["決まり手"] == "逃げ")

        ]

        # 1コース逃げ率

        escape_rate = (

            len(escaped) / len(valid) * 100

        )

        # 2コース逃がし率

        let_escape_rate = (

            len(escaped) / len(valid) * 100

        )

        # 1コース1着率も別に計算

        first_win_rate = (

            (valid["1コース着順"] == 1).sum()

            / len(valid) * 100

        )

        rows.append({

            "レース場": stadium,

            "対象レース数": len(valid),

            "1コース逃げ数": len(escaped),

            "1コース逃げ率(%)": round(escape_rate, 1),

            "1コース1着率(%)": round(first_win_rate, 1),

            "2コース逃がし率(%)": round(let_escape_rate, 1)

        })

    return pd.DataFrame(rows)

# ==================================

# 選手別・2コース逃がし率

# ==================================

def make_player_let_escape(race_records):

    if not race_records:

        return pd.DataFrame()

    df = pd.DataFrame(race_records)

    valid = df.dropna(

        subset=[

            "2コース登録番号",

            "2コース選手",

            "1コース着順"

        ]

    ).copy()

    if valid.empty:

        return pd.DataFrame()

    valid["逃がした"] = (

        (valid["1コース着順"] == 1)

        & (valid["決まり手"] == "逃げ")

    ).astype(int)

    result = valid.groupby(

        ["2コース登録番号", "2コース選手"]

    ).agg(

        出走数=("逃がした", "count"),

        逃がし数=("逃がした", "sum")

    ).reset_index()

    result["2コース逃がし率(%)"] = (

        result["逃がし数"]

        / result["出走数"] * 100

    ).round(1)

    return result.sort_values(

        "2コース逃がし率(%)",

        ascending=False

    )

def make_after_escape(race_records):

    if not race_records:

        return pd.DataFrame()

    df = pd.DataFrame(race_records)

    escaped = df[

        (df["1コース着順"] == 1)

        & (df["決まり手"] == "逃げ")

    ].copy()

    if escaped.empty:

        return pd.DataFrame()

    rows = []

    for course in range(1, 7):

        second_count = (

            escaped["2着コース"] == course

        ).sum()

        third_count = (

            escaped["3着コース"] == course

        ).sum()

        total = len(escaped)

        rows.append({

            "コース": course,

            "2着回数": int(second_count),

            "2着率(%)": round(second_count / total * 100, 1),

            "3着回数": int(third_count),

            "3着率(%)": round(third_count / total * 100, 1)

        })

    return pd.DataFrame(rows)


# ==================================

# 予想エンジン

# ==================================



def make_race_prediction(race_df, stats_df, after_df):

    if race_df.empty:

        return pd.DataFrame(), [], []

    boats = []

    for _, row in race_df.iterrows():

        lane = to_int(row.get("枠番"))

        regno = to_int(row.get("登録番号"))

        course = to_int(row.get("進入コース"))

        if lane is None:

            continue

        # 展示進入が取れない場合は枠番を仮使用

        if course is None or course < 1 or course > 6:

            course = lane

        # 実際の進入コースで過去成績を検索

        player_stats = pd.DataFrame()

        if not stats_df.empty and regno is not None:

            player_stats = stats_df[

                (pd.to_numeric(

                    stats_df["選手登録番号"],

                    errors="coerce"

                ) == regno)

                & (stats_df["コース"] == course)

            ]

        course_score = 50.0

        history_count = 0

        if not player_stats.empty:

            s = player_stats.iloc[0]

            history_count = int(s["出走数"])

            course_score = (

                float(s["1着率(%)"]) * 0.40

                + float(s["2連対率(%)"]) * 0.30

                + float(s["3連対率(%)"]) * 0.15

            )

        national = to_float(row.get("全国勝率"))

        local = to_float(row.get("当地勝率"))

        motor = to_float(row.get("モーター2連対率"))

        national_score = (

            min(100, max(0, national * 10))

            if national is not None else 50

        )

        local_score = (

            min(100, max(0, local * 10))

            if local is not None else 50

        )

        motor_score = (

            min(100, max(0, motor))

            if motor is not None else 50

        )

        exhibition = to_float(row.get("展示タイム"))

        exhibition_st = to_float(row.get("展示ST"))

        boats.append({

            "枠番": lane,

            "進入コース": course,

            "選手名": row.get("選手名"),

            "登録番号": regno,

            "コース別出走数": history_count,

            "コース別評価": course_score,

            "全国勝率評価": national_score,

            "当地勝率評価": local_score,

            "モーター評価": motor_score,

            "展示タイム": exhibition,

            "展示ST": exhibition_st

        })

    if not boats:

        return pd.DataFrame(), [], []

    # 展示タイムは小さいほど高評価

    times = [

        b["展示タイム"]

        for b in boats

        if b["展示タイム"] is not None

    ]

    if times:

        fastest = min(times)

        slowest = max(times)

        for b in boats:

            t = b["展示タイム"]

            if t is None:

                b["展示タイム評価"] = 50

            elif slowest == fastest:

                b["展示タイム評価"] = 50

            else:

                b["展示タイム評価"] = (

                    100 - (t - fastest)

                    / (slowest - fastest) * 100

                )

    else:

        for b in boats:

            b["展示タイム評価"] = 50

    # 展示STは小さいほど高評価

    valid_st = [

        b["展示ST"]

        for b in boats

        if b["展示ST"] is not None

        and b["展示ST"] >= 0

    ]

    if valid_st:

        best_st = min(valid_st)

        worst_st = max(valid_st)

        for b in boats:

            st_value = b["展示ST"]

            if st_value is None:

                b["展示ST評価"] = 50

            elif st_value < 0:

                b["展示ST評価"] = 0

            elif worst_st == best_st:

                b["展示ST評価"] = 50

            else:

                b["展示ST評価"] = (

                    100 - (st_value - best_st)

                    / (worst_st - best_st) * 100

                )

    else:

        for b in boats:

            b["展示ST評価"] = 50

    # 総合スコア

    for b in boats:

        b["総合スコア"] = round(

            b["コース別評価"] * 0.35

            + b["展示タイム評価"] * 0.25

            + b["展示ST評価"] * 0.15

            + b["全国勝率評価"] * 0.10

            + b["当地勝率評価"] * 0.05

            + b["モーター評価"] * 0.10,

            1

        )

    ranking = pd.DataFrame(boats).sort_values(

        "総合スコア",

        ascending=False

    ).reset_index(drop=True)

    # 枠番ごとの評価と実際の進入コース

    score_map = {

        int(b["枠番"]): float(b["総合スコア"])

        for b in boats

    }

    course_map = {

        int(b["枠番"]): int(b["進入コース"])

        for b in boats

    }

    import itertools

    combinations = []

    after_map = {}

    if after_df is not None and not after_df.empty:

        for _, row in after_df.iterrows():

            c = int(row["コース"])

            after_map[c] = {

                "second": float(row["2着率(%)"]),

                "third": float(row["3着率(%)"])

            }

    for combo in itertools.permutations(score_map.keys(), 3):

        first, second, third = combo

        score = (

            score_map[first] * 0.50

            + score_map[second] * 0.30

            + score_map[third] * 0.20

        )

        # 1着艇が実際に1コース進入の場合だけ逃げ後傾向を加味

        if course_map[first] == 1:

            second_course = course_map[second]

            third_course = course_map[third]

            if second_course in after_map:

                score += (

                    after_map[second_course]["second"] * 0.08

                )

            if third_course in after_map:

                score += (

                    after_map[third_course]["third"] * 0.05

                )

        combinations.append({

            "買い目": f"{first}-{second}-{third}",

            "評価スコア": round(score, 2)

        })

    combo_df = pd.DataFrame(combinations).sort_values(

        "評価スコア",

        ascending=False

    ).reset_index(drop=True)

    main_bets = combo_df.head(8)["買い目"].tolist()

    top_boat = int(ranking.iloc[0]["枠番"])

    upset_df = combo_df[

        combo_df["買い目"].apply(

            lambda x: int(x.split("-")[0]) != top_boat

        )

    ]

    upset_bets = upset_df.head(5)["買い目"].tolist()

    return ranking, main_bets, upset_bets

            "評価スコア": round(score, 2)

        })

    combo_df = pd.DataFrame(combinations).sort_values(

        "評価スコア",

        ascending=False

    ).reset_index(drop=True)

    # 本線：評価上位8点

    main_bets = combo_df.head(8)["買い目"].tolist()

    # 穴：1番人気評価以外の1着候補を含む組み合わせ

    top_boat = int(ranking.iloc[0]["枠番"])

    upset_df = combo_df[

        combo_df["買い目"].apply(

            lambda x: int(x.split("-")[0]) != top_boat

        )

    ]

    upset_bets = upset_df.head(5)["買い目"].tolist()

    return ranking, main_bets, upset_bets
# ==================================

# 今日の出走表

# ==================================

st.header("📋 今日の出走表")

today_df = get_today_races()

if not today_df.empty:

    col1, col2, col3 = st.columns(3)

    col1.metric("出場選手数", len(today_df))

    col2.metric(

        "レース数",

        today_df.groupby(

            ["レース場番号", "レース番号"]

        ).ngroups

    )

    col3.metric(

        "開催場数",

        today_df["レース場番号"].nunique()

    )

    stadium_options = sorted(

        today_df["レース場"].dropna().unique()

    )

    selected_stadium = st.selectbox(

        "競艇場を選択",

        stadium_options

    )

    stadium_df = today_df[

        today_df["レース場"] == selected_stadium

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

    st.download_button(

        "今日の出走表をCSV保存",

        data=display_df.to_csv(

            index=False

        ).encode("utf-8-sig"),

        file_name="today_race.csv",

        mime="text/csv"

    )

else:

    st.warning("今日の出走表を取得できませんでした。")

# ==================================

# 過去データ分析

# ==================================

st.divider()

st.header("📊 過去の成績分析")

history_days = st.selectbox(

    "集計する過去の日数",

    [7, 14, 30],

    index=2

)

if st.button("過去データを取得して集計する"):

    with st.spinner("過去のレース結果を取得中..."):

        history_records, race_records = get_history(

            history_days

        )

        st.session_state["history_records"] = history_records

        st.session_state["race_records"] = race_records

        st.session_state["statistics_df"] = make_statistics(

            history_records

        )

        st.session_state["technique_df"] = make_technique_table(

            race_records

        )

        st.session_state["escape_df"] = make_stadium_escape(

            race_records

        )

        st.session_state["player_escape_df"] = make_player_let_escape(

            race_records

        )

        st.session_state["after_escape_df"] = make_after_escape(

            race_records

        )

# ==================================

# 取得結果

# ==================================

if "history_records" in st.session_state:

    history_records = st.session_state["history_records"]

    race_records = st.session_state["race_records"]

    st.success(

        f"選手の出走記録：{len(history_records):,}件"

    )

    st.write(

        f"集計できたレース数：{len(race_records):,}レース"

    )

# ==================================

# 選手別コース成績

# ==================================

if "statistics_df" in st.session_state:

    stats = st.session_state["statistics_df"]

    st.divider()

    st.header("🏁 選手別・コース別成績")

    if not stats.empty:

        players = sorted(

            stats["選手名"].dropna().unique()

        )

        player = st.selectbox(

            "選手を選択",

            players,

            key="stats_player"

        )

        player_stats = stats[

            stats["選手名"] == player

        ]

        st.dataframe(

            player_stats,

            use_container_width=True,

            hide_index=True

        )

        st.download_button(

            "全選手の成績をCSV保存",

            data=stats.to_csv(

                index=False

            ).encode("utf-8-sig"),

            file_name="course_statistics.csv",

            mime="text/csv"

        )

# ==================================

# 決まり手分析

# ==================================

if "technique_df" in st.session_state:

    st.divider()

    st.header("🎯 レース場別・決まり手分析")

    technique_df = st.session_state["technique_df"]

    if not technique_df.empty:

        st.dataframe(

            technique_df,

            use_container_width=True,

            hide_index=True

        )

        st.download_button(

            "決まり手データをCSV保存",

            data=technique_df.to_csv(

                index=False

            ).encode("utf-8-sig"),

            file_name="technique_statistics.csv",

            mime="text/csv"

        )

    else:

        st.info("決まり手データがありません。")

# ==================================

# 逃げ率・逃がし率

# ==================================

if "escape_df" in st.session_state:

    st.divider()

    st.header("🔥 競艇場別・逃げ率と逃がし率")

    escape_df = st.session_state["escape_df"]

    if not escape_df.empty:

        st.dataframe(

            escape_df,

            use_container_width=True,

            hide_index=True

        )

        st.download_button(

            "逃げ率データをCSV保存",

            data=escape_df.to_csv(

                index=False

            ).encode("utf-8-sig"),

            file_name="escape_statistics.csv",

            mime="text/csv"

        )

    else:

        st.info("逃げ率データがありません。")

# ==================================

# 選手別2コース逃がし率

# ==================================

if "player_escape_df" in st.session_state:

    st.divider()

    st.header("👤 選手別・2コース逃がし率")

    player_escape_df = st.session_state["player_escape_df"]

    if not player_escape_df.empty:

        st.dataframe(

            player_escape_df,

            use_container_width=True,

            hide_index=True

        )

        st.download_button(

            "選手別逃がし率をCSV保存",

            data=player_escape_df.to_csv(

                index=False

            ).encode("utf-8-sig"),

            file_name="player_let_escape.csv",

            mime="text/csv"

        )

    else:

        st.info("選手別の逃がし率データがありません。")

# ==================================

# 1号艇が逃げた後の2着・3着

# ==================================

if "after_escape_df" in st.session_state:

    st.divider()

    st.header("🥇 1コースが逃げた後の2着・3着傾向")

    after_df = st.session_state["after_escape_df"]

    if not after_df.empty:

        st.write(

            "1コースが決まり手『逃げ』で勝ったレースだけを集計しているよ。"

        )

        st.dataframe(

            after_df,

            use_container_width=True,

            hide_index=True

        )

    else:

        st.info("逃げたレースのデータがありません。")

st.divider()

st.caption("データ提供：Boatrace Open API（非公式）")


# ==================================

# 3連単予想画面

# ==================================

st.divider()

st.header("🤖 AIレース予想")

if today_df.empty:

    st.warning("今日の出走表が取得できていません。")

elif "statistics_df" not in st.session_state:

    st.info(

        "先に「過去データを取得して集計する」を押してね。"

    )

else:

    stats_df = st.session_state["statistics_df"]

    after_df = st.session_state.get(

        "after_escape_df",

        pd.DataFrame()

    )

    prediction_stadium = st.selectbox(

        "予想する競艇場",

        sorted(today_df["レース場"].dropna().unique()),

        key="prediction_stadium"

    )

    prediction_stadium_df = today_df[

        today_df["レース場"] == prediction_stadium

    ]

    prediction_race = st.selectbox(

        "予想するレース番号",

        sorted(

            prediction_stadium_df["レース番号"].unique(),

            key=lambda x: int(x)

        ),

        key="prediction_race"

    )

    selected_race_df = prediction_stadium_df[

        prediction_stadium_df["レース番号"]

        == prediction_race

    ].copy()

    if st.button("🚤 このレースをAI予想する"):

        ranking, main_bets, upset_bets = (

            make_race_prediction(

                selected_race_df,

                stats_df,

                after_df

            )

        )

        st.session_state["prediction_ranking"] = ranking

        st.session_state["prediction_main"] = main_bets

        st.session_state["prediction_upset"] = upset_bets

        st.session_state["prediction_name"] = (

            f"{prediction_stadium} {prediction_race}R"

        )

    if "prediction_ranking" in st.session_state:

        st.subheader(

            "📊 " + st.session_state["prediction_name"]

        )

        ranking = st.session_state["prediction_ranking"]

        if ranking.empty:

            st.warning("予想に必要な選手データがありません。")

        else:

            st.write("### 🏆 6艇総合ランキング")

            st.dataframe(

                ranking,

                use_container_width=True,

                hide_index=True

            )

            st.write("### 🎯 本線3連単")

            for i, bet in enumerate(

                st.session_state["prediction_main"], 1

            ):

                st.write(f"{i}. **{bet}**")

            st.write("### 💥 穴狙い3連単")

            for i, bet in enumerate(

                st.session_state["prediction_upset"], 1

            ):

                st.write(f"{i}. **{bet}**")

            st.caption(

                "※過去成績などから算出した試作スコア。"

                "的中率や期待値を保証するものではありません。"

            )


