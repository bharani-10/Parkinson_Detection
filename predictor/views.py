from django.shortcuts import render
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import joblib
import numpy as np
import os
import json
import re
from gtts import gTTS
import tempfile
import uuid
from django.conf import settings
from .voice_features import VoiceFeatureExtractor

# Load the model once when the module is imported
MODEL_PATH = os.path.join(settings.BASE_DIR, 'parkinsons_model .pkl')
loaded_data = joblib.load(MODEL_PATH)
# Handle case where model is in a tuple (model_name, model_object)
if isinstance(loaded_data, tuple) and len(loaded_data) == 2:
    model_name, model = loaded_data
else:
    model = loaded_data

# Initialize voice feature extractor
voice_extractor = VoiceFeatureExtractor()

def home(request):
    """Render the home page with the prediction form"""
    return render(request, 'predictor/home.html')

def predict(request):
    """Handle prediction requests"""
    if request.method == 'POST':
        try:
            # Get patient information
            patient_name = request.POST.get('patient_name', 'Unknown')
            patient_age = request.POST.get('patient_age', 'Unknown')
            patient_gender = request.POST.get('patient_gender', 'Unknown')
            
            # Get the top 5 features from the form
            spread1 = float(request.POST.get('spread1'))
            ppe = float(request.POST.get('ppe'))
            spread2 = float(request.POST.get('spread2'))
            mdvp_fo = float(request.POST.get('mdvp_fo'))
            mdvp_flo = float(request.POST.get('mdvp_flo'))
            
            # Create feature array
            features = np.array([[spread1, ppe, spread2, mdvp_fo, mdvp_flo]])
            
            # Make prediction
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            # Prepare result
            result = {
                'patient_name': patient_name,
                'patient_age': patient_age,
                'patient_gender': patient_gender,
                'prediction': int(prediction),
                'probability_healthy': round(probability[0] * 100, 2),
                'probability_parkinsons': round(probability[1] * 100, 2),
                'message': 'Parkinson\'s Disease Detected' if prediction == 1 else 'No Parkinson\'s Disease Detected',
                'features': {
                    'spread1': spread1,
                    'ppe': ppe,
                    'spread2': spread2,
                    'mdvp_fo': mdvp_fo,
                    'mdvp_flo': mdvp_flo
                }
            }
            
            return render(request, 'predictor/result.html', {'result': result})
            
        except Exception as e:
            return render(request, 'predictor/home.html', {'error': f'Error: {str(e)}'})
    
    return render(request, 'predictor/home.html')

@csrf_exempt
def voice_predict(request):
    """Handle voice-based prediction requests with real voice feature extraction"""
    if request.method == 'POST':
        try:
            # Get patient information
            patient_name = request.POST.get('patient_name', 'Unknown')
            patient_age = request.POST.get('patient_age', 'Unknown')
            patient_gender = request.POST.get('patient_gender', 'Unknown')
            
            # Get the uploaded audio file
            audio_file = request.FILES.get('audio')
            if not audio_file:
                return JsonResponse({'error': 'No audio file provided'}, status=400)
            
            # Ensure media directory exists
            os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
            
            # Save the audio file temporarily
            temp_filename = f'voice_sample_{uuid.uuid4().hex}.wav'
            full_audio_path = os.path.join(settings.MEDIA_ROOT, temp_filename)
            
            # Write the audio file directly
            with open(full_audio_path, 'wb') as f:
                for chunk in audio_file.chunks():
                    f.write(chunk)
            
            # Check if file exists
            if not os.path.exists(full_audio_path):
                return JsonResponse({'error': f'Audio file not found at: {full_audio_path}'}, status=500)
            
            # Extract voice features from audio
            print(f"Extracting voice features from: {full_audio_path}")
            voice_features = voice_extractor.extract_features_simple(full_audio_path)
            
            # Get the extracted values
            spread1 = voice_features['spread1']
            ppe = voice_features['ppe']
            spread2 = voice_features['spread2']
            mdvp_fo = voice_features['mdvp_fo']
            mdvp_flo = voice_features['mdvp_flo']
            
            print(f"Extracted features: {voice_features}")
            
            # Create feature array for ML model
            features = np.array([[spread1, ppe, spread2, mdvp_fo, mdvp_flo]])
            
            # Make prediction
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            # Prepare result text
            prob_healthy = round(probability[0] * 100, 2)
            prob_parkinsons = round(probability[1] * 100, 2)
            
            if prediction == 1:
                result_text = f"Voice analysis complete. Parkinson's disease indicators detected with {prob_parkinsons}% probability. Normal voice patterns probability is {prob_healthy}%. Please consult a healthcare professional for comprehensive evaluation."
            else:
                result_text = f"Voice analysis complete. Normal voice patterns detected with {prob_healthy}% probability. Parkinson's indicators probability is {prob_parkinsons}%. Continue regular health monitoring."
            
            # Generate TTS audio
            tts = gTTS(text=result_text, lang='en', slow=False)
            
            # Save TTS audio to temporary file
            tts_filename = f'tts_result_{uuid.uuid4().hex}.mp3'
            tts_path = os.path.join(settings.MEDIA_ROOT, tts_filename)
            tts.save(tts_path)
            
            # Clean up input audio file
            if os.path.exists(full_audio_path):
                os.remove(full_audio_path)
            
            # Return JSON response
            return JsonResponse({
                'success': True,
                'patient_info': {
                    'name': patient_name,
                    'age': patient_age,
                    'gender': patient_gender
                },
                'analysis_type': 'voice_feature_extraction',
                'extracted_features': {
                    'spread1': round(spread1, 6),
                    'ppe': round(ppe, 6),
                    'spread2': round(spread2, 6),
                    'mdvp_fo': round(mdvp_fo, 2),
                    'mdvp_flo': round(mdvp_flo, 2)
                },
                'prediction': int(prediction),
                'probability_healthy': prob_healthy,
                'probability_parkinsons': prob_parkinsons,
                'result_text': result_text,
                'audio_url': f'/media/{tts_filename}'
            })
            
        except Exception as e:
            # Clean up any temp files
            try:
                if 'full_audio_path' in locals() and os.path.exists(full_audio_path):
                    os.remove(full_audio_path)
            except:
                pass
            
            # Add more detailed error information
            import traceback
            error_details = traceback.format_exc()
            print(f"Voice feature extraction error: {error_details}")  # For server logs
            
            return JsonResponse({
                'error': f'Error analyzing voice features: {str(e)}',
                'details': str(e),
                'type': type(e).__name__
            }, status=500)
    
    return JsonResponse({'error': 'Method not allowed'}, status=405)

def extract_numbers_from_text(text):
    """Extract floating point numbers from transcribed text"""
    # Find all numbers (including decimals) in the text
    number_pattern = r'-?\d+\.?\d*'
    matches = re.findall(number_pattern, text)
    
    # Convert to float and filter out empty strings
    numbers = []
    for match in matches:
        try:
            if match and match != '.':
                numbers.append(float(match))
        except ValueError:
            continue
    
    return numbers

def serve_audio(request, filename):
    """Serve audio files"""
    file_path = os.path.join(settings.MEDIA_ROOT, filename)
    if os.path.exists(file_path):
        with open(file_path, 'rb') as f:
            response = HttpResponse(f.read(), content_type='audio/mpeg')
            response['Content-Disposition'] = f'inline; filename="{filename}"'
            return response
    return HttpResponse('File not found', status=404)