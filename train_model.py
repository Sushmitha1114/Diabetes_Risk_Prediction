import pandas as pd
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.preprocessing import StandardScaler
import joblib

#DF_PATH='diabetes_sample.csv'

df=pd.read_csv('diabetes_sample.csv')

cols_with_zeros=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in cols_with_zeros:
    df[col]=df[col].replace(0,np.nan)
    df[col].fillna(df[col].median(),inplace=True)
X=df.drop('Outcome',axis=1)
y=df['Outcome']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

model=LogisticRegression(max_iter=1000)
model.fit(X_train_scaled,y_train)

y_pred=model.predict(X_test_scaled)
print('Accuracy:',accuracy_score(y_test,y_pred))
print('Confusion Matrix:\n',confusion_matrix(y_test,y_pred))
print('Classification Report:\n',classification_report(y_test,y_pred))

import os
os.makedirs('model',exist_ok=True)
joblib.dump(model,'model/diabetes_model.pkl')
joblib.dump(scaler,'model/scaler.pkl')
print('Saved model to model/diabetes_model.pkl and scaler to model/scaler.pkl')


