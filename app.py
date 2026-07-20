import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the trained SVM model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "svm_model.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# HTML Template with modern animated CSS (embedded)
HTML_LAYOUT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Student Performance Prediction</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Poppins', sans-serif;
        }

        body {
            background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
            background-size: 400% 400%;
            animation: gradientBG 15s ease infinite;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }

        @keyframes gradientBG {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        .container {
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 20px;
            padding: 30px 40px;
            width: 100%;
            max-width: 650px;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            animation: floatIn 1s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        }

        @keyframes floatIn {
            0% { opacity: 0; transform: translateY(40px) scale(0.95); }
            100% { opacity: 1; transform: translateY(0) scale(1); }
        }

        h2 {
            text-align: center;
            color: #ffffff;
            margin-bottom: 20px;
            font-weight: 700;
            letter-spacing: 1px;
            text-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }

        .grid-container {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        .full-width {
            grid-column: span 2;
        }

        label {
            color: #ffffff;
            font-size: 0.85rem;
            margin-bottom: 5px;
            font-weight: 600;
            text-shadow: 0 1px 2px rgba(0,0,0,0.1);
        }

        input, select {
            padding: 10px 14px;
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.4);
            background: rgba(255, 255, 255, 0.25);
            color: #fff;
            font-size: 0.95rem;
            outline: none;
            transition: all 0.3s ease;
        }

        input::placeholder { color: rgba(255, 255, 255, 0.7); }

        option { background: #23a6d5; color: #fff; }

        input:focus, select:focus {
            background: rgba(255, 255, 255, 0.4);
            border-color: #ffffff;
            box-shadow: 0 0 10px rgba(255,255,255,0.5);
            transform: translateY(-2px);
        }

        .submit-btn {
            grid-column: span 2;
            margin-top: 15px;
            padding: 12px;
            border: none;
            border-radius: 12px;
            background: #ffffff;
            color: #333;
            font-weight: 600;
            font-size: 1rem;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        }

        .submit-btn:hover {
            transform: translateY(-3px) scale(1.02);
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
            background: #f0f0f0;
        }

        .result-card {
            margin-top: 25px;
            padding: 15px;
            border-radius: 12px;
            text-align: center;
            background: rgba(255, 255, 255, 0.9);
            color: #333;
            font-weight: 600;
            animation: pulse 1.5s infinite alternate;
        }

        @keyframes pulse {
            0% { transform: scale(1); }
            100% { transform: scale(1.03); }
        }

        @media(max-width: 600px) {
            .grid-container { grid-template-columns: 1fr; }
            .full-width { grid-column: span 1; }
            .submit-btn { grid-column: span 1; }
        }
    </style>
</head>
<body>

<div class="container">
    <h2>SVM Model Predictor</h2>
    <form method="POST" action="/predict" class="grid-container">
        
        <div class="form-group">
            <label>Gender</label>
            <select name="gender" required>
                <option value="1">Male</option>
                <option value="0">Female</option>
            </select>
        </div>

        <div class="form-group">
            <label>Age</label>
            <input type="number" name="age" placeholder="e.g. 18" min="1" required>
        </div>

        <div class="form-group">
            <label>Study Hours/Week</label>
            <input type="number" step="any" name="study_hours" placeholder="e.g. 15" required>
        </div>

        <div class="form-group">
            <label>Attendance Rate (%)</label>
            <input type="number" step="any" name="attendance" placeholder="e.g. 85.5" required>
        </div>

        <div class="form-group">
            <label>Parent Education Level</label>
            <select name="parent_education" required>
                <option value="0">High School</option>
                <option value="1">Associate Degree</option>
                <option value="2">Bachelor's Degree</option>
                <option value="3">Master's Degree / PhD</option>
            </select>
        </div>

        <div class="form-group">
            <label>Internet Access</label>
            <select name="internet_access" required>
                <option value="1">Yes</option>
                <option value="0">No</option>
            </select>
        </div>

        <div class="form-group">
            <label>Extracurricular Activities</label>
            <select name="extracurricular" required>
                <option value="1">Yes</option>
                <option value="0">No</option>
            </select>
        </div>

        <div class="form-group">
            <label>Previous Score</label>
            <input type="number" step="any" name="previous_score" placeholder="e.g. 75.0" required>
        </div>

        <div class="form-group full-width">
            <label>Final Score</label>
            <input type="number" step="any" name="final_score" placeholder="e.g. 82.5" required>
        </div>

        <button type="submit" class="submit-btn">Predict Output</button>
    </form>

    {% if prediction_text %}
    <div class="result-card">
        <h3>Prediction Result: {{ prediction_text }}</h3>
    </div>
    {% endif %}
</div>

</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_LAYOUT)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get data from form inputs
        data = [
            float(request.form["gender"]),
            float(request.form["age"]),
            float(request.form["study_hours"]),
            float(request.form["attendance"]),
            float(request.form["parent_education"]),
            float(request.form["internet_access"]),
            float(request.form["extracurricular"]),
            float(request.form["previous_score"]),
            float(request.form["final_score"]),
        ]
        
        # Reshape input for sklearn prediction
        input_array = np.array([data])
        prediction = model.predict(input_array)
        
        result = str(prediction[0])
        return render_template_string(HTML_LAYOUT, prediction_text=result)
    
    except Exception as e:
        return render_template_string(HTML_LAYOUT, prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
