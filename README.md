# Task 1: Spam Email Classifier
# With Streamlit Web App — No Kaggle needed!

## Project Structure
```
spam-classifier/
├── train.py             ← Run FIRST (downloads data + trains model)
├── app.py               ← Streamlit web app
├── requirements.txt     ← Libraries
├── spam.tsv             ← Auto-downloaded on first run
└── models/              ← Auto-created after training
    ├── spam_model.pkl
    ├── vectorizer.pkl
    └── metrics.pkl
```

## Steps

### 1. Install libraries
```
pip install -r requirements.txt
```

### 2. Train the model
```
python train.py
```

### 3. Launch the web app
```
streamlit run app.py
```

Opens in browser at: http://localhost:8501
