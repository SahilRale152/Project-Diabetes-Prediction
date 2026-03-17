from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model (pipeline with preprocessing)
model = joblib.load("model.pkl")

# ✅ Home route
@app.route('/')
def home():
    return render_template('index.html')

# ✅ Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Handle both form and JSON
        if request.is_json:
            data = request.get_json(force=True)
        else:
            data = request.form.to_dict()

        # Convert numeric fields
        for col in data:
            try:
                data[col] = float(data[col])
            except ValueError:
                pass

        # ✅ Decode gender and smoking from encoded values
        gender_map = {0: "Female", 1: "Male"}
        smoking_map = {
            0: "never",
            1: "former",
            2: "current",
            3: "No Info",
            4: "ever"
        }

        df = pd.DataFrame([{
            "gender": gender_map.get(int(data["gender_enc"]), "No Info"),
            "age": data["age"],
            "hypertension": data["hypertension"],
            "heart_disease": data["heart_disease"],
            "smoking_history": smoking_map.get(int(data["smoking_enc"]), "No Info"),
            "bmi": data["bmi"],
            "HbA1c_level": data["HbA1c_level"],
            "blood_glucose_level": data["blood_glucose_level"]
        }])

        # ✅ Predict
        prediction = model.predict(df)[0]
        result = "Diabetic" if prediction == 1 else "Non-Diabetic"

        return jsonify({"prediction": int(prediction), "result": result})

    except Exception as e:
        return jsonify({"error": str(e)})


# ✅ Run the Flask app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)