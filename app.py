from flask import Flask, render_template, request
import joblib
import numpy as np

# Load the trained model
model = joblib.load('virat kohli.pkl')

# Initialize Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')  # you’ll need an index.html for the form

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            No = float(request.form['No'])
            Runs = float(request.form['Runs'])
            Position = float(request.form['Position'])
            Innings = float(request.form['Innings'])

            # Put inputs into numpy array
            features = np.array([[No, Runs, Position, Innings]])

            # Make prediction
            prediction = model.predict(features)[0]

            return render_template('index.html', 
                                   prediction_text=f"Predicted Result: {prediction}")
        except Exception as e:
            return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
