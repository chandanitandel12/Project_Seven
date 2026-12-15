from pathlib import Path
import pandas as pd, joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

BASE=Path(__file__).resolve().parent
df=pd.read_csv(BASE/'twitter_disaster.csv').fillna({'text':'','keyword':''})
X=(df.text+' '+df.keyword.map(lambda k:'keyword_'+str(k).replace(' ','_'))).astype(str)
X_train,X_test,y_train,y_test=train_test_split(X,df.target,test_size=.2,random_state=2026,stratify=df.target)
pipe=Pipeline([('tfidf',TfidfVectorizer(lowercase=True,stop_words='english',ngram_range=(1,2),min_df=2,max_features=60000,sublinear_tf=True)),('clf',LogisticRegression(max_iter=1200,random_state=42))])
search=GridSearchCV(pipe,{'clf__C':[1,2,4,8],'clf__class_weight':[None,'balanced']},scoring='accuracy',cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42),n_jobs=-1)
search.fit(X_train,y_train); model=search.best_estimator_; pred=model.predict(X_test); prob=model.predict_proba(X_test)[:,1]
print({'cv_accuracy':search.best_score_,'best_params':search.best_params_,'accuracy':accuracy_score(y_test,pred),'precision_disaster':precision_score(y_test,pred),'recall_disaster':recall_score(y_test,pred),'f1_disaster':f1_score(y_test,pred),'roc_auc':roc_auc_score(y_test,prob),'confusion_matrix':confusion_matrix(y_test,pred).tolist()})
joblib.dump(model,BASE/'disaster_tweet_model.joblib',compress=3)
