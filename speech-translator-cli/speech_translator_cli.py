import os
import sounddevice as sd
import numpy as np
import pyttsx3
from vosk import Model, KaldiRecognizer
import json
import time


# Speech Recorder
class SpeechRecorder:
    def __init__(self, duration=5, sample_rate=16000):
        self.duration = duration
        self.sample_rate = sample_rate

    def record(self):
        print(f"\nRecording {self.duration} seconds of speech...")
        audio = sd.rec(int(self.duration * self.sample_rate), samplerate=self.sample_rate, channels=1)
        sd.wait()
        audio = (audio.flatten() * 32767).astype(np.int16)  # Vosk expects int16
        return audio.tobytes()


# Speech-to-Text (Vosk)
class SpeechToText:
    def __init__(self, model_relative_path="models/vosk-en"):
        model_path = os.path.abspath(model_relative_path)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"\nVosk model folder not found at {model_path}")
        if not any(os.scandir(model_path)):
            raise FileNotFoundError(f"\nVosk model folder at {model_path} is empty. Extract the zip contents!")

        self.model = Model(model_path)
        self.recogniser = KaldiRecognizer(self.model, 16000)

    def transcribe(self, audio_bytes):
        if self.recogniser.AcceptWaveform(audio_bytes):
            result = json.loads(self.recogniser.Result())
            return result.get("text", "")
        else:
            result = json.loads(self.recogniser.PartialResult())
            return result.get("partial", "")


# Translator (offline dictionary)
class Translator:
    def __init__(self):
        # English -> Spanish
        self.dictionary = {
            "hello": "hola",
            "how are you": "cómo estás",
            "good morning": "buenos días",
            "good evening": "buenas noches",
            "good night": "buenas noches",
            "thank you": "gracias",
            "thanks": "gracias",
            "yes": "sí",
            "no": "no",
            "i am fine": "estoy bien",
            "what is your name": "cómo te llamas",
            "my name is": "me llamo",
            "please": "por favor",
            "sorry": "lo siento",
            "excuse me": "disculpe",
            "i love you": "te quiero",
            "see you later": "hasta luego",
            "goodbye": "adiós",
            "welcome": "bienvenido",
            "how old are you": "cuántos años tienes",
            "where is the bathroom": "dónde está el baño",
            "i don't understand": "no entiendo",
            "help": "ayuda",
            "stop": "alto",
            "open": "abrir",
            "close": "cerrar",
            "eat": "comer",
            "drink": "beber",
            "i am hungry": "tengo hambre",
            "i am thirsty": "tengo sed",
            "where are you from": "de dónde eres",
            "i am from": "soy de",
            "what time is it": "qué hora es",
            "how much": "cuánto cuesta",
            "today": "hoy",
            "tomorrow": "mañana",
            "yesterday": "ayer",
            "friend": "amigo",
            "family": "familia",
            "happy": "feliz",
            "sad": "triste",
            "angry": "enojado",
            "tired": "cansado",
            "excited": "emocionado",
            "hungry": "hambriento",
            "thirsty": "sediento"
        }

    def translate(self, text):
        text = text.lower()
        for eng, esp in self.dictionary.items():
            if eng in text:  # substring match
                return esp
        return "Traducción no disponible"


# Text-to-Speech (pyttsx3)
class TextToSpeech:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('voice', 'english')  # UK English if available

    def speak(self, text):
        print(f"\nSpeaking: {text}\n")
        self.engine.say(text)
        self.engine.runAndWait()
        self.engine.stop()  # cleanup


# Speech Translator (CLI)
class SpeechTranslator:
    def __init__(self, retries=3):
        self.recorder = SpeechRecorder()
        self.stt = SpeechToText()
        self.translator = Translator()
        self.tts = TextToSpeech()
        self.retries = retries

    def run(self):
        for attempt in range(1, self.retries + 1):
            audio_bytes = self.recorder.record()
            text = self.stt.transcribe(audio_bytes)
            
            if text.strip():
                print(f"\nTranscribed Text: {text}")
                translated = self.translator.translate(text)
                print(f"\nTranslated Text: {translated}")
                self.tts.speak(translated)
                break
            else:
                print(f"\nNo speech detected. Attempt {attempt} of {self.retries}. Please speak clearly.\n")
                time.sleep(1)
        else:
            print("\nFailed to detect speech after multiple attempts.\n")


# Run CLI
if __name__ == "__main__":
    translator = SpeechTranslator()
    translator.run()
