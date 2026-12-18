import streamlit as st

import pandas as pd

import requests

import json

st.set_page_config(

    page_title="競艇AI",

    page_icon="🚤",

    layout="wide"

)

st.title("🚤 競艇AI")

st.caption("全国24場対応を目指す競艇データ分析システム")

st.warning("現在は試作版です。予測精度や回収率は保証されません。")

API_URL = "https://boatraceopenapi.github.io/api/v1/today.json"

@st.cache_data(ttl=300)

def get_data():

    response = requests.get(

        API_URL,

        timeout=20,

        headers={"User-Agent": "BoatRaceAI/1.0"}

    )

    response.raise_for_status()

    return response.status_code, response.text

if st.button("本日のデータを取得"):

    try:

        with st.spinner("データを取得中..."):

            status_code, raw_data = get_data()

        st.success("APIへの接続に成功しました！")

        st.write("HTTPステータスコード")

        st.code(str(status_code))

        st.write("取得データの文字数")

        st.write(len(raw_data))

        if not raw_data.strip():

            st.warning("APIからデータが返ってきていません。")

        else:

            try:

                data = json.loads(raw_data)

                st.subheader("取得データの確認")

st.text_area(

    "データの先頭500文字",

    raw_data[:500],

    height=250

                if isinstance(data, list):

                    st.write("データ件数：", len(data))

                elif isinstance(data, dict):

                    st.write("データ項目数：", len(data))

            except json.JSONDecodeError:

                st.warning("取得内容はJSON形式ではありません。")

                st.code(raw_data[:10000])

    except requests.exceptions.RequestException as error:

        st.error("APIへの接続に失敗しました。")

        st.exception(error)

    except Exception as error:

        st.error("予期しないエラーが発生しました。")

        st.exception(error)

st.divider()

st.subheader("今後追加する機能")

st.write("・全国24場のレース分析")

st.write("・選手のコース別成績")

st.write("・モーター性能の分析")

st.write("・展示タイムとスタート展示の分析")

st.write("・3連単120通りの確率推定")

st.write("・的中率と回収率の検証")
