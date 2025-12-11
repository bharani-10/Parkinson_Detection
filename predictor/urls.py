from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/', views.predict, name='predict'),
    path('voice-predict/', views.voice_predict, name='voice_predict'),
    path('media/<str:filename>', views.serve_audio, name='serve_audio'),
]