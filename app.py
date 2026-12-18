

import streamlit as st

import requests

import pandas as pd

from datetime import datetime, timedelta

from zoneinfo import ZoneInfo

st.set_page_config(

    page_title="競艇AI",

    page_icon="🚤",

    layout="wide"

)

st.title("🚤 競艇AI")

st.caption("過去レース分析システム")

st.warning(

    "試作版です。データの欠損や誤りがある場合があります。"

)

BASE_URL = "https://boatraceopenapi.github.io/api/v1"

@st.cache_data(ttl=3600)

def get_history(days):

    today = datetime.now(

        ZoneInfo("Asia/Tokyo")

    ).date()

    end_date = today - timedelta(days=1)

    start_date = end_date - timedelta(days=days - 1)

    records = []

    found_days = []

    missing_days = []

    for i in range(days):

        target_date = start_date + timedelta(days=i)

        year = target_date.strftime("%Y")

        date_text = target_date.strftime("%Y%m%d")

        url = (

            f"{BASE_URL}/{year}/{date_text}.json"

        )

        response = requests.get(

            url,

            timeout=30,

            headers={"User-Agent": "BoatRaceAI/1.0"}

        )

        if response.status_code == 404:

            missing_days.append(date_text)

            continue

        response.raise_for_status()

        data = response.json()

        stadiums = (

            data.get("programs", {})

            .get("stadiums", {})

        )

        day_has_data = False

        for stadium_no, stadium_data in stadiums.items():

            races = stadium_data.get("races", {})

            for race_no, race_data in races.items():

                result = race_data.get("result") or {}

                racers = result.get("racers") or {}

                for lane, racer in racers.items():

                    if not isinstance(racer, dict):

                        continue

                    place = racer.get("place_number")

                    course = racer.get("course_number")

                    if place is None or course is None:

                        continue

                    try:

                        place = int(place)

                        course = int(course)

                    except (ValueError, TypeError):

                        continue

                    # 1着～6着以外は集計しない

                    if place < 1 or place > 6:

                        continue

                    number = racer.get("number")

                    name = racer.get("name", "不明")

                    if number is None:

                        continue

                    start_timing = racer.get("start_timing")

                    try:

                        start_timing = float(start_timing)

                        if start_timing < 0:

                            start_timing = None

                    except (ValueError, TypeError):

                        start_timing = None

                    records.append({

                        "選手登録番号": number,

                        "選手名": name,

                        "開催場番号": stadium_no,

                        "レース番号": race_no,

                        "コース": course,

                        "着順": place,

                        "ST": start_timing,

                        "日付": target_date.strftime("%Y-%m-%d")

                    })

                    day_has_data = True

        if day_has_data:

            found_days.append(date_text)

        else:

            missing_days.append(date_text)

    return records, found_days, missing_days

def make_statistics(records):

    if not records:

        return pd.DataFrame()

    df = pd.DataFrame(records)

    grouped = df.groupby(

        ["選手登録番号", "選手名", "コース"]

    )

    stats = grouped.agg(

        出走数=("着順", "count"),

        1着数=("着順", lambda x: (x == 1).sum()),

        2着数=("着順", lambda x: (x == 2).sum()),

        3着数=("着順", lambda x: (x == 3).sum()),

        ST平均=("ST", "mean")

    ).reset_index()

    stats["2連対数"] = (

        stats["1着数"] + stats["2着数"]

    )

    stats["3連対数"] = (

        stats["1着数"]

        + stats["2着数"]

        + stats["3着数"]

    )

    stats["1着率(%)"] = (

        stats["1着数"] / stats["出走数"] * 100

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

st.divider()

st.subheader("📊 過去レース成績の取得")

st.write(

    "まずは直近7日間の確定したレース結果を取得するよ。"

)

if st.button("過去7日間のデータを取得", type="primary"):

    try:

        with st.spinner(

            "過去7日間のレース結果を取得中..."

        ):

            records, found_days, missing_days = get_history(7)

            stats = make_statistics(records)

        st.success("過去データの取得が完了したよ！")

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "取得した選手データ",

            len(records)

        )

        col2.metric(

            "データ取得日数",

            len(found_days)

        )

        col3.metric(

            "集計した選手・コース数",

            len(stats)

        )

        if not records:

            st.warning(

                "集計できるデータがありませんでした。"

            )

        else:

            st.divider()

            st.subheader("🏆 選手別・コース別成績")

            st.caption(

                "コースは実際のレース結果に記録された進入コースを使用。"

            )

            st.dataframe(

                stats,

                use_container_width=True,

                hide_index=True

            )

            st.download_button(

                "成績データをCSVで保存",

                data=stats.to_csv(

                    index=False

                ).encode("utf-8-sig"),

                file_name="boat_race_statistics.csv",

                mime="text/csv"

            )

            st.divider()

            st.subheader("🔎 選手を検索")

            names = sorted(

                stats["選手名"].unique().tolist()

            )

            selected_name = st.selectbox(

                "選手名を選択",

                names

            )

            selected = stats[

                stats["選手名"] == selected_name

            ]

            st.write("選手のコース別成績")

            st.dataframe(

                selected,

                use_container_width=True,

                hide_index=True

            )

            st.divider()

            st.subheader("📅 データ取得状況")

            st.write(

                "取得できた日数：",

                len(found_days),

                "日"

            )

            st.write(

                "データがなかった日数：",

                len(missing_days),

                "日"

            )

            if missing_days:

                st.caption(

                    "データがなかった日付：" +

                    ", ".join(missing_days)

                )

    except requests.exceptions.RequestException as error:

        st.error("データの取得に失敗しました。")

        st.exception(error)

    except Exception as error:

        st.error("集計中にエラーが発生しました。")

        st.exception(error)

st.divider()

st.subheader("🚀 今後追加する機能")

st.write("- 過去6か月の選手成績")

st.write("- 全国勝率・当地勝率")

st.write("- モーター成績")

st.write("- 会場別のコース傾向")

st.write("- 展示タイム・スタート分析")

st.write("- 3連単120通りの確率予測")

st.write("- 的中率・回収率の検証")
