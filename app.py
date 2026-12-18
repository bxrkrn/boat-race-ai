import streamlit as st

import requests

import json

import pandas as pd

st.set_page_config(

    page_title="競艇AI",

    page_icon="🚤",

    layout="wide"

)

st.title("🚤 競艇AI")

st.caption("全国24場対応を目指す競艇データ分析システム")

st.warning(

    "現在は試作版です。予測精度や回収率は保証されません。"

)

API_URL = "https://boatraceopenapi.github.io/api/v1/today.json"

@st.cache_data(ttl=300)

def get_data():

    response = requests.get(

        API_URL,

        timeout=30,

        headers={"User-Agent": "BoatRaceAI/1.0"}

    )

    response.raise_for_status()

    return response.json()

def make_racer_table(data):

    rows = []

    programs = data.get("programs", {})

    stadiums = programs.get("stadiums", {})

    for stadium_no, stadium_data in stadiums.items():

        races = stadium_data.get("races", {})

        for race_no, race_data in races.items():

            racers = race_data.get("racers", {})

            for lane, racer in racers.items():

                rows.append({

                    "開催場番号": stadium_no,

                    "日付": race_data.get("date", ""),

                    "レース": str(race_no) + "R",

                    "枠番": racer.get("entry_number", lane),

                    "選手名": racer.get("name", "不明"),

                    "登録番号": racer.get("number", ""),

                    "級別": racer.get("rank_number_source", ""),

                    "レース名": race_data.get("title", "")

                })

    return pd.DataFrame(rows)

st.subheader("📡 本日のレースデータ")

if st.button("本日のデータを取得", type="primary"):

    try:

        with st.spinner("データを取得中..."):

            data = get_data()

            df = make_racer_table(data)

        st.success("データの取得に成功しました！")

        st.metric("取得した選手データ数", len(df))

        if df.empty:

            st.warning(

                "選手データが見つかりませんでした。"

                "APIのデータ形式を確認する必要があります。"

            )

        else:

            stadium_count = df["開催場番号"].nunique()

            race_count = df[

                ["開催場番号", "レース"]

            ].drop_duplicates().shape[0]

            col1, col2 = st.columns(2)

            with col1:

                st.metric("取得できた開催場数", stadium_count)

            with col2:

                st.metric("取得できたレース数", race_count)

            st.divider()

            st.subheader("🔎 レースを絞り込む")

            stadium_options = sorted(

                df["開催場番号"].unique().tolist(),

                key=lambda x: int(x)

            )

            selected_stadium = st.selectbox(

                "開催場番号",

                stadium_options

            )

            filtered = df[

                df["開催場番号"] == selected_stadium

            ]

            race_options = sorted(

                filtered["レース"].unique().tolist(),

                key=lambda x: int(x.replace("R", ""))

            )

            selected_race = st.selectbox(

                "レース番号",

                race_options

            )

            result = filtered[

                filtered["レース"] == selected_race

            ]

            st.subheader(

                str(selected_stadium) + "番場 " + selected_race

            )

            st.dataframe(

                result[

                    [

                        "枠番",

                        "選手名",

                        "登録番号",

                        "級別"

                    ]

                ],

                use_container_width=True,

                hide_index=True

            )

            st.divider()

            st.subheader("📋 取得データ一覧")

            st.dataframe(

                df,

                use_container_width=True,

                hide_index=True

            )

            st.download_button(

                "CSVでデータを保存",

                data=df.to_csv(

                    index=False

                ).encode("utf-8-sig"),

                file_name="boat_race_data.csv",

                mime="text/csv"

            )

    except requests.exceptions.RequestException as error:

        st.error("データの取得に失敗しました。")

        st.exception(error)

    except Exception as error:

        st.error("データの読み込み中にエラーが発生しました。")

        st.exception(error)

st.divider()

st.subheader("🚀 今後追加する機能")

st.write("- 全国24場のレースデータ分析")

st.write("- 選手のコース別成績")

st.write("- モーター性能の分析")

st.write("- 展示タイム・スタート展示の分析")

st.write("- 3連単120通りの確率推定")

st.write("- 本線・穴狙いの買い目作成")

st.write("- 的中率と回収率の検証")
