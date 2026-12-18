


import streamlit as st

import pandas as pd

import requests

st.set_page_config(page_title="競艇AI", page_icon="🚤", layout="wide")

st.title("🚤 競艇AI")

st.caption("全国24場対応を目指す競艇データ分析システム")

st.warning("現在は試作版です。予測精度や回収率は保証されません。")

API_URL = "https://boatraceopenapi.github.io/api/v1/today.json"

@st.cache_data(ttl=300)

def get_data():

    response = requests.get(API_URL, timeout=20)

    response.raise_for_status()

    return response.json()

if st.button("本日のデータを取得"):

    try:

        data = get_data()

        st.success("データを取得しました！")

        st.json(data)

    except Exception as error:

        st.error("データ取得に失敗しました。")

        st.write(str(error))

st.subheader("今後追加する機能")

st.write("・全国24場のレース分析")

st.write("・選手のコース別成績")

st.write("・モーター性能の分析")

st.write("・展示タイムとスタート展示の分析")

st.write("・3連単120通りの確率推定")

st.write("・的中率と回収率の検証")
import streamlit as st

import pandas as pd

import requests

st.set_page_config(page_title="競艇AI", page_icon="🚤", layout="wide")

st.title("🚤 競艇AI")

st.caption("全国24場対応を目指す競艇データ分析システム")

st.warning("現在は試作版です。予測精度や回収率は保証されません。")

API_URL = "https://boatraceopenapi.github.io/api/v1/today.json"

@st.cache_data(ttl=300)

def get_data():

    response = requests.get(API_URL, timeout=20)

    response.raise_for_status()

    return response.json()

if st.button("本日のデータを取得"):

    try:

        data = get_data()

        st.success("データを取得しました！")

        st.json(data)

    except Exception as error:

        st.error("データ取得に失敗しました。")

        st.write(str(error))

st.subheader("今後追加する機能")

st.write("・全国24場のレース分析")

st.write("・選手のコース別成績")

st.write("・モーター性能の分析")

st.write("・展示タイムとスタート展示の分析")

st.write("・3連単120通りの確率推定")

st.write("・的中率と回収率の検証")
