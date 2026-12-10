import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

log_model = joblib.load('logistic_spam_model.pkl')
ensemble_model = joblib.load('ensemble_model.pkl')
svm_model = ensemble_model.named_estimators_['svm']

stop_words = set(stopwords.words('english'))
stop_words.discard('not')
stop_words.discard('no')
stop_words.discard('nor')
stop_words.discard('doing')
stop_words.discard('where')
stemmer = PorterStemmer()

st.title('SMS Spam Detector')

model_name = st.selectbox('Choose a model', ['Logistic Regression', 'Linear SVM'])
message = st.text_area('Enter your message')

if st.button('Predict'):
    text = message.lower()
    text = text.replace("n't", " not")
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    final_words = []
    for word in words:
        if word not in stop_words:
            final_words.append(stemmer.stem(word))
    clean_message = ' '.join(final_words)

    if clean_message == '':
        st.warning('Please enter a valid message')
    else:
        if model_name == 'Logistic Regression':
            prediction = log_model.predict([clean_message])[0]
        else:
            prediction = svm_model.predict([clean_message])[0]

        if prediction == 1:
            st.error('Spam')
        else:
            st.success('Ham')