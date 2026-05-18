from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load('my_house_model.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:

        kitchen_map = {
            'Poor': 1,
            'Fair': 2,
            'Typical': 3,
            'Good': 4,
            'Excellent': 5
        }

        sale_map = {
            'Normal': 0,
            'Abnormal': 1,
            'Partial': 2,
            'Family': 3
        }

        neighborhood_map = {
            'Urban': 0,
            'Suburban': 1,
            'Peaceful': 2
        }

        features = np.array([[
            float(request.form['OverallQual']),
            float(request.form['YearBuilt']),
            float(request.form['GarageCars']),
            kitchen_map[request.form['KitchenQual']],
            float(request.form['TotRmsAbvGrd']),
            float(request.form['BedroomAbvGr']),
            float(request.form['FullBath']),
            float(request.form['LotArea']),
            float(request.form['GrLivArea']),
            float(request.form['TotalBsmtSF']),
            float(request.form['Fireplaces']),
            sale_map[request.form['SaleCondition']],
            neighborhood_map[request.form['Neighborhood']]
        ]])

        prediction = model.predict(features)

        output = round(prediction[0], 2)

        return render_template(
            'index.html',
            prediction_text=f'Estimated Property Value: ${output}'
        )

    except Exception as e:
        return str(e)


if __name__ == "__main__":
    app.run(debug=True)