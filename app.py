from pathlib import Path
import pandas as pd, streamlit as st, joblib
import plotly.express as px
BASE=Path(__file__).resolve().parent
st.set_page_config(page_title="Disaster Tweet Intelligence",page_icon="🌐",layout="wide")
@st.cache_data
def load_data(): return pd.read_csv(BASE/'twitter_disaster.csv')
@st.cache_resource
def load_model(): return joblib.load(BASE/'disaster_tweet_model.joblib')
df=load_data(); model=load_model()
st.title("Disaster Tweet Intelligence")
st.caption("Interactive dataset explorer and text classifier | Research prototype")
col1,col2,col3,col4=st.columns(4)
col1.metric("Labeled tweets",f"{len(df):,}"); col2.metric("Disaster",f"{int(df.target.sum()):,}"); col3.metric("Non-disaster",f"{int((df.target==0).sum()):,}"); col4.metric("Test accuracy","80.96%")
tab1,tab2,tab3=st.tabs(["Overview","Classify a tweet","Explore records"])
with tab1:
    l,r=st.columns(2)
    with l: st.plotly_chart(px.bar(df.target.value_counts().sort_index().rename(index={0:'Non-disaster',1:'Disaster'}).rename_axis('Class').reset_index(name='Tweets'),x='Class',y='Tweets',color='Class',color_discrete_map={'Non-disaster':'#3B82F6','Disaster':'#F97316'},title='Class balance'),use_container_width=True)
    with r:
        st.markdown("### Held-out model results")
        st.write("**Accuracy:** 80.96%  |  **Disaster precision:** 78.35%  |  **Disaster recall:** 76.91%  |  **Disaster F1:** 77.62%  |  **ROC-AUC:** 0.871")
        st.write("Test split: 1,523 tweets, stratified 80/20 split, random seed 42.")
    st.info("The CSV is a fixed historical sample. No live Twitter/X feed or alerting connection is configured.")
with tab2:
    st.markdown("Paste a tweet to receive a model estimate. Confirm urgent reports with trusted sources.")
    text=st.text_area("Tweet text",height=140,placeholder="Paste tweet text here...")
    if st.button("Classify tweet",type="primary",disabled=not text.strip()):
        p=float(model.predict_proba([text])[0,1]); label="Disaster-related" if p>=.5 else "Non-disaster"
        st.subheader(label); st.write(f"Estimated disaster probability: **{p:.1%}**")
        st.progress(p); st.caption("Probability is a model score, not a verified assessment of an incident.")
with tab3:
    q=st.text_input("Search tweet text")
    cls=st.selectbox("Label",["All","Disaster","Non-disaster"])
    view=df.copy()
    if cls=="Disaster": view=view[view.target==1]
    elif cls=="Non-disaster": view=view[view.target==0]
    if q: view=view[view.text.str.contains(q,case=False,na=False,regex=False)]
    st.write(f"Showing {min(len(view),200):,} of {len(view):,} matching rows")
    st.dataframe(view[['id','keyword','location','text','target']].head(200),use_container_width=True,hide_index=True)
