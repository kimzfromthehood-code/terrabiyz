import os
import requests
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

# ==========================================
# 1. TRAIN THE AI PREDICTIVE MODEL
# ==========================================
print("🧠 Training Climate AI Model...")
X_train = np.array([
    [35.0, 0.0, 0.05], [38.0, 0.0, 0.02], 
    [15.0, 50.0, 0.80], [18.0, 80.0, 0.95], 
    [22.0, 2.0, 0.40], [25.0, 0.5, 0.35]   
])
y_train = np.array([0, 0, 1, 1, 2, 2])

ml_model = RandomForestClassifier(n_estimators=10, random_state=42)
ml_model.fit(X_train, y_train)
print("✅ Model Ready.")

# ==========================================
# 2. FETCH REAL DATA & PREDICT
# ==========================================
def fetch_and_predict(lat, lng):
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lng}&current=temperature_2m,precipitation,soil_moisture_3_to_9cm"
    try:
        response = requests.get(url).json()
        current = response.get('current', {})
        temp = current.get('temperature_2m', 20.0)
        precip = current.get('precipitation', 0.0)
        soil = current.get('soil_moisture_3_to_9cm', 0.3)
        
        prediction = ml_model.predict([[temp, precip, soil]])[0]
        
        if prediction == 0:
            return {
                "disaster": "High Drought Risk",
                "effects": f"Soil moisture critically low at {soil} m³/m³. Severe crop stress and water scarcity anticipated.",
                "solutions": ["Deploy targeted drip irrigation", "Issue agricultural heat warnings", "Activate emergency water rationing"]
            }
        elif prediction == 1:
            return {
                "disaster": "Flash Flood Warning",
                "effects": f"Ground saturation at {soil} m³/m³ with {precip}mm precipitation. Runoff likely.",
                "solutions": ["Clear local drainage channels", "Issue low-lying evacuation notices", "Deploy flood barriers"]
            }
        else:
            return {
                "disaster": "Stable Conditions",
                "effects": "Temperature and soil moisture are within normal operational limits.",
                "solutions": ["Continue standard environmental monitoring", "Optimize routine agricultural schedules"]
            }
    except Exception as e:
        return {"error": "Failed to retrieve telemetry data."}

# ==========================================
# 3. API ROUTES
# ==========================================
@app.route('/')
def serve_frontend():
    return app.send_static_file('index.html')

@app.route('/predict', methods=['GET'])
def predict_endpoint():
    lat = float(request.args.get('lat'))
    lng = float(request.args.get('lng'))
    result = fetch_and_predict(lat, lng)
    return jsonify(result)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
