import streamlit as st

from app.ui import render_face_indexing_page, render_face_match_page, render_face_search_page


st.set_page_config(page_title="Cloud Kinetics - Facial Recognition POC", layout="wide")

navigation = st.navigation(
    [
        st.Page(render_face_match_page, title="Face Match (1:1)", default=True),
        st.Page(render_face_indexing_page, title="Face Indexing"),
        st.Page(render_face_search_page, title="Face Search"),
    ]
)

navigation.run()
