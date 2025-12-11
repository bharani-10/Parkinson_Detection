@echo off
echo Starting Parkinson's Disease Prediction Web Application...
echo.
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Running database migrations...
python manage.py migrate
echo.
echo Testing the model...
python manage.py test_prediction
echo.
echo Starting Django development server...
echo Open your browser and go to: http://127.0.0.1:8000/
echo Press Ctrl+C to stop the server
echo.
python manage.py runserver