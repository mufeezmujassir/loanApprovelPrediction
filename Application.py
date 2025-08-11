import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
import pickle

app=Flask(__name__)
status_model=pickle.load(open('loanpredict.pkl','rb'))
amount_model=pickle.load(open('LoanMaximumAmountPred.pkl','rb'))
loans=pd.read_csv('cleaned_loan.csv')
loans.head()

@app.route('/')
def index():
    self_employed=loans['self_employed'].unique()
    print(self_employed)

    return render_template('index.html',self_employed=self_employed)

@app.route('/loan',methods=['POST'])
def loan():
    dependents=int(request.form.get('dependents'))
    self_employed=request.form.get('self_employed')
    income_annum=int(request.form.get('income_annum'))
    loan_amount=int(request.form.get('loan_amount'))
    loan_term=int(request.form.get('loan_term'))
    cibil_score=int(request.form.get('cibil_score'))
    residential_assets_value=int(request.form.get('residential_assets_value'))
    commercial_assets_value=int(request.form.get('commercial_assets_value'))
    luxury_assets_value=int(request.form.get('luxury_assets_value'))
    bank_asset_value=int(request.form.get('bank_asset_value'))
    prediction=status_model.predict(pd.DataFrame([[dependents,self_employed,income_annum,loan_amount,loan_term,cibil_score,residential_assets_value,commercial_assets_value,luxury_assets_value,bank_asset_value]],columns=['no_of_dependents','self_employed','income_annual','loan_amount','loan_term','cibil_score','residential_assets_value','commercial_assets_value','luxury_assets_value','bank_asset_value']))

    print(prediction[0])


    if(prediction[0]=='approved'):
        return str(prediction[0])

    pred=amount_model.predict(pd.DataFrame([[dependents,self_employed,income_annum,loan_term,cibil_score,residential_assets_value,commercial_assets_value,luxury_assets_value,bank_asset_value,prediction[0]]],columns=['no_of_dependents','self_employed','income_annual','loan_term','cibil_score','residential_assets_value','commercial_assets_value','luxury_assets_value','bank_asset_value','loan_status']))
    if (pred[0]>0):
        amounts=pred[0]
    else:
        amounts=0.0
    return prediction[0]+' <br> You can maximum getLoan amount is: Rs.'+str(np.round(amounts,2))



if __name__=='__main__':
    app.run(debug=True)