from flask import Flask, render_template, request, jsonify
import pickle

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    news = data.get('news', '')

    # Vectorize input
    vec = vectorizer.transform([news])
    pred = model.predict(vec)
    proba = model.predict_proba(vec)[0]  # [prob_class0, prob_class1]

    # Determine result and confidence
    if pred[0] == 1:
        result = 'REAL NEWS 🟢'
        confidence = round(proba[1]*100, 2)
    else:
        result = 'FAKE NEWS 🔴'
        confidence = round(proba[0]*100, 2)

    return jsonify({'result': result, 'confidence': confidence})

if __name__ == '__main__':
    app.run(debug=True)
