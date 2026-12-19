# Lightweight image for the API + web demo (classical models only).
# Optional: host the API on any Docker platform. Port comes from $PORT.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && python -c "import nltk; [nltk.download(p, quiet=True) for p in ['wordnet','omw-1.4','averaged_perceptron_tagger_eng']]"
COPY src/preprocess.py src/
COPY app app
COPY reports/metrics.json reports/
COPY models/tfidf_svm.joblib models/tfidf_logreg.joblib models/
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
