from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("model/house_price_model.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    longitude = float(request.form["longitude"])
    latitude = float(request.form["latitude"])
    age = float(request.form["housing_median_age"])
    rooms = float(request.form["total_rooms"])
    bedrooms = float(request.form["total_bedrooms"])
    population = float(request.form["population"])
    households = float(request.form["households"])
    income = float(request.form["median_income"])
    ocean = request.form["ocean_proximity"]

    data = pd.DataFrame({
        "longitude":[longitude],
        "latitude":[latitude],
        "housing_median_age":[age],
        "total_rooms":[rooms],
        "total_bedrooms":[bedrooms],
        "population":[population],
        "households":[households],
        "median_income":[income],
        "ocean_proximity":[ocean]
    })

    prediction = model.predict(data)

    return render_template("index.html", prediction_text="Predicted House Price: {}".format(prediction))

if __name__ == "__main__":
    app.run(debug=True)