# Parkinson's Disease Prediction Web Application

A Django-based web application that predicts Parkinson's disease using voice measurements and a Random Forest machine learning model.

## 🎯 Features

- **High Accuracy**: 94.87% accuracy using Random Forest Classifier
- **Top 5 Features**: Uses the most important voice measurement features
- **User-Friendly Interface**: Clean, responsive web interface
- **Real-time Predictions**: Instant results with probability scores
- **Professional Design**: Bootstrap-powered responsive design

## 🧠 Model Details

- **Algorithm**: Random Forest Classifier
- **Accuracy**: 94.87% on test data
- **Features Used**:
  1. `spread1` - Nonlinear measure of fundamental frequency variation
  2. `PPE` - Pitch Period Entropy
  3. `spread2` - Nonlinear measure of fundamental frequency variation
  4. `MDVP:Fo(Hz)` - Average vocal fundamental frequency
  5. `MDVP:Flo(Hz)` - Minimum vocal fundamental frequency

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone or download the project**
   ```bash
   # Navigate to project directory
   cd parkinson_predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run database migrations**
   ```bash
   python manage.py migrate
   ```

4. **Start the development server**
   ```bash
   python manage.py runserver
   ```

5. **Open your browser**
   Navigate to: `http://127.0.0.1:8000/`

## 📊 Usage

1. **Enter Voice Measurements**: Input the 5 required voice measurement values
2. **Get Prediction**: Click "Predict Parkinson's Disease" button
3. **View Results**: See the prediction with probability scores

### Sample Input Values

**Healthy Patient Example**:
- spread1: 0.007
- PPE: 0.2
- spread2: 0.02
- MDVP:Fo(Hz): 150.0
- MDVP:Flo(Hz): 120.0

**Parkinson's Patient Example**:
- spread1: 0.02
- PPE: 0.4
- spread2: 0.05
- MDVP:Fo(Hz): 180.0
- MDVP:Flo(Hz): 100.0

## 🏗️ Project Structure

```
parkinson_predictor/
├── manage.py                 # Django management script
├── requirements.txt          # Python dependencies
├── parkinsons_model .pkl    # Trained ML model
├── parkinson_predictor/     # Django project settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
└── predictor/               # Django app
    ├── views.py            # Application logic
    ├── urls.py             # URL routing
    └── templates/          # HTML templates
        └── predictor/
            ├── base.html
            ├── home.html
            └── result.html
```

## 🔬 Model Performance

| Model | Test Accuracy |
|-------|---------------|
| **Random Forest** | **94.87%** |
| KNN | 92.31% |
| Logistic Regression | 92.31% |
| SVM | 87.18% |
| Gradient Boosting | 87.18% |
| Decision Tree | 84.62% |
| Naive Bayes | 79.49% |

## ⚠️ Important Notes

- **Medical Disclaimer**: This application is for educational and research purposes only
- **Not for Diagnosis**: Results should not be used for medical diagnosis
- **Consult Healthcare Professionals**: Always consult with qualified healthcare providers
- **Model Limitations**: Based on voice measurements only, not comprehensive medical evaluation

## 🛠️ Technical Details

- **Framework**: Django 6.0
- **ML Library**: scikit-learn
- **Frontend**: Bootstrap 5.1.3
- **Database**: SQLite (default)
- **Python Version**: 3.8+

## 📝 License

This project is for educational purposes. Please ensure proper attribution when using.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📞 Support

For questions or issues, please create an issue in the repository or contact the development team.

---

**Built with ❤️ for healthcare innovation and machine learning education**