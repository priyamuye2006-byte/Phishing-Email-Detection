# Phishing Email Detection Model

A beginner-friendly machine learning project using Python and Scikit-learn to classify email text as **Phishing** or **Safe**.

## Features
- TF-IDF text analysis (unigrams and bigrams)
- URL count, IP-based URL, shortened URL, suspicious keyword and formatting features
- Logistic Regression classifier
- Accuracy and classification report
- Confusion matrix saved as `confusion_matrix.png`
- Interactive command-line email prediction

## Important dataset note
The included `generate_dataset.py` creates a small **synthetic educational dataset** so the project can run immediately. Synthetic data is useful for demonstrating the pipeline, but it is not a substitute for a real phishing corpus. Do not claim the synthetic test accuracy represents real-world performance.

For a stronger submission, replace `emails_dataset.csv` with a properly labeled real dataset. Keep these columns:
- `subject`
- `body`
- `label` (`phishing` or `safe`; `legitimate` is also accepted)

Use a public dataset only after checking its license and source. Avoid opening suspicious email links or attachments.

## Requirements
Python 3.10 or newer recommended.

## Run on Windows
Open Command Prompt or VS Code terminal in this project folder:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
python predict_email.py
```

When predicting, paste the email and type `END` on a new line.

## Files
- `generate_dataset.py` - creates the example labeled dataset
- `emails_dataset.csv` - generated dataset
- `train_model.py` - feature extraction, training, evaluation and confusion matrix
- `predict_email.py` - tests a new email
- `phishing_model.joblib` - trained model created after training
- `confusion_matrix.png` - evaluation plot created after training

## Methodology
1. Combine email subject and body.
2. Convert text into TF-IDF numerical features.
3. Extract structural indicators from URLs and text.
4. Train Logistic Regression on 80% of the labeled data.
5. Evaluate on the held-out 20% test set.

## Limitations
- Email text alone cannot prove an email is safe.
- Sender authentication, full headers, attachment analysis and domain reputation are not included.
- The model may make false positives and false negatives.
- Use real, diverse data and an independent test set for credible evaluation.
