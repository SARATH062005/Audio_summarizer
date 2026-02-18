import time
import numpy as np
import sounddevice as sd
from piper import PiperVoice

model_path = "model/en_US-lessac-medium.onnx"
config_path = "model/en_US-lessac-medium.onnx.json"

print("Loading model...")
voice = PiperVoice.load(model_path, config_path)

text = "This is a proper local TTS test on Windows."

start = time.time()

audio_chunks = []

for chunk in voice.synthesize(text):
    audio_chunks.append(chunk.audio_float_array)   # correct field for this piper version

print("Synthesis time:", time.time() - start)

audio = np.concatenate(audio_chunks)

sd.play(audio, samplerate=voice.config.sample_rate)
sd.wait()