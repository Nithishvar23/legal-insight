import os
import librosa
import numpy as np
from pydub import AudioSegment
import speech_recognition as sr
from pyAudioAnalysis import audioBasicIO, audioFeatureExtraction
import whisper

def extract_audio_from_video(video_path):
    """Convert video to WAV audio"""
    audio = AudioSegment.from_file(video_path)
    wav_path = os.path.splitext(video_path)[0] + ".wav"
    audio.export(wav_path, format="wav")
    return wav_path

def transcribe_audio(audio_path):
    """Convert speech to text using Whisper"""
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)
    return result["text"]

def analyze_voice_stress(audio_path):
    """Detect stress indicators in voice"""
    # Extract audio features
    [fs, x] = audioBasicIO.read_audio_file(audio_path)
    features, _ = audioFeatureExtraction.stFeatureExtraction(x, fs, 0.050*fs, 0.025*fs)
    
    # Stress indicators (higher values may indicate stress)
    pitch = np.mean(features[0,:])
    jitter = np.mean(features[1,:])
    shimmer = np.mean(features[2,:])
    hnr = np.mean(features[3,:])  # Harmonics-to-noise ratio
    
    return {
        "pitch_variation": float(pitch),
        "jitter": float(jitter),
        "shimmer": float(shimmer),
        "voice_quality_score": float(hnr),
        "stress_likelihood": "High" if (jitter > 0.001 or shimmer > 0.02) else "Medium" if (jitter > 0.0005) else "Low"
    }