from flask import Flask,request,render_template
import numpy as np
import joblib
import os

app=Flask(__name__)

MODEL_PATH=os.path.join('model','diabetes_model.pkl')
SCALER_PATH=os.path.join('model','scaler.pkl')
model=joblib.load(MODEL_PATH)
scaler=joblib.load(SCALER_PATH)

@app.route('/',methods=['GET','POST'])
def home():
    if request.method=='POST':
        try:
            Pregnancies=float(request.form['Pregnancies'])
            Glucose=float(request.form['Glucose'])
            BloodPressure=float(request.form['BloodPressure'])
            SkinThickness=float(request.form['SkinThickness'])
            Insulin=float(request.form['Insulin'])
            BMI=float(request.form['BMI'])
            DiabetesPedigreeFunction=float(request.form['DiabetesPedigreeFunction'])
            Age=float(request.form['Age'])

            features=np.array([[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age]])

            features_scaled=scaler.transform(features)

            proba=model.predict_proba(features_scaled)[0][1]
            pred=int(model.predict(features_scaled)[0])

            result={
                'prediction':pred,
                'probability':round(float(proba),4)
            }
            return render_template('result.html',result=result)
         except ValueError as ve:
            # Input conversion error (e.g., non-numeric input)
            flash("Please enter valid numeric values for all fields.")
            return redirect(url_for('home'))
        except Exception as e:
        return f"Error:{str(e)}"
 return render_template('index.html')
if __name__=="__main__":
    app.run(debug=True)        