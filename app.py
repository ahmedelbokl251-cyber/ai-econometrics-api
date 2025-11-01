
# app.py
from flask import Flask, request, jsonify
import pandas as pd
import statsmodels.api as sm
from io import BytesIO

app = Flask(__name__)

@app.route('/')
def home():
    return "API is running successfully!"

@app.route('/analyze', methods=['POST'])
def analyze():
    # تحميل الملف المرفوع من Google AI Studio
    file = request.files['file']
    data = pd.read_excel(BytesIO(file.read()))

    # بناء نموذج قياسي بسيط كمثال
    X = data[['demand', 'value_added', 'capacity', 'employment']]
    y = data['exports']
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()

    # إرجاع النتائج الرقمية
    return jsonify({
        'R-squared': model.rsquared,
        'coefficients': model.params.to_dict(),
        'p-values': model.pvalues.to_dict()
    })

if __name__ == '__main__':
    app.run()
