'''
Created By:- Sameer Goel
Created On:- 12-04-2021
Language Used:- Python
IDE Used:- VS Code
Purpose:- To predict the price of the used car on the basis of some features
'''

from flask import Flask, jsonify, render_template, request
import os
import pandas as pd 
import numpy as np 
import pickle

app = Flask(__name__)
df = pd.read_csv('cleaned_data.csv')
model = pickle.load(open('model.pkl', 'rb'))

@app.context_processor
def public_settings():
    return {'ga_id': os.environ.get('GA_ID', ''), 'web3_key': os.environ.get('WEB3_MAIL_KEY', '')}

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/privacy')
def privacy():
    return render_template('privacy.html')

@app.route('/')
def index():
    companies = sorted(df['company'].unique())
    car_models = sorted(df['name'].unique())
    years = sorted(df['year'].unique(), reverse=True)
    fuel_types = sorted(df['fuel_type'].unique())

    transmissions = sorted(df['transmission'].unique())
    cities = sorted(df['city'].unique())

    companies.insert(0, 'Select Company')
    return render_template('index.html', companies=companies, car_models=car_models, years=years, fuel_types=fuel_types,
                           transmissions=transmissions, cities=cities)

def combos(car_model):
    # year, fuel and transmission combinations present in the data for this model
    rows = df.loc[df['name'] == car_model, ['year', 'fuel_type', 'transmission']].drop_duplicates()
    return [[int(y), f, t] for y, f, t in rows.sort_values(['year', 'fuel_type', 'transmission'],
                                                          ascending=[False, True, True]).values]

@app.route('/options')
def options():
    return jsonify(combos(request.args.get('model')))

# Prediction Logic
@app.route('/predict', methods=['POST'])
def predict():
    company = request.form.get('company')
    car_model = request.form.get('car_models')
    fuel_type = request.form.get('fuel_type')
    transmission = request.form.get('transmission')
    city = request.form.get('city')
    try:
        owner = int(request.form.get('owner'))
        year = int(request.form.get('year'))
        kms_driven = int(request.form.get('kms_driven'))
    except (TypeError, ValueError):
        return 'Year, kms aur owner sahi bharein', 400
    if not 0 <= kms_driven <= 500000 or car_model not in set(df['name']):
        return 'Car model ya kms sahi nahi hai', 400
    if [year, fuel_type, transmission] not in combos(car_model):
        return 'Is model ka ye year, fuel aur transmission data mein nahi hai', 400

    data = pd.DataFrame([[car_model, company, year, kms_driven, fuel_type,
                          transmission, owner, city]],
                        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type',
                                 'transmission', 'owner', 'city'])
    prediction = model.predict(data)
    return str(np.round(prediction[0], 2))

if __name__ == '__main__':
    app.run(debug=False)