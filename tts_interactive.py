import tkinter as tk
from tkinter import ttk
import threading
import time
import numpy as np
import sounddevice as sd
from piper import PiperVoice
from piper.voice import SynthesisConfig
import queue
import re

# --- Configuration ---
MODEL_PATH = "model/en_US-lessac-medium.onnx"
CONFIG_PATH = "model/en_US-lessac-medium.onnx.json"

class ResponsiveTTSApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Audio_test - Pro Predictive TTS")
        self.root.geometry("800x550")
        self.root.configure(bg="#0f172a")

        # TTS Engine
        print("Loading Piper Voice...")
        self.voice = PiperVoice.load(MODEL_PATH, config_path=CONFIG_PATH)
        self.sample_rate = self.voice.config.sample_rate
        self.length_scale = 1.0  # inverse of speed

        # State management
        self.text_queue = queue.Queue()
        self.audio_cache = {}  # sentence: audio_data
        self.processed_sentences = []
        
        self.playing_lock = threading.Lock()
        self.stop_playback = threading.Event()
        self.is_playing = False
        self.current_playing_index = -1
        
        self.setup_ui()
        
        # Start background synthesis worker
        self.worker_thread = threading.Thread(target=self.synthesis_worker, daemon=True)
        self.worker_thread.start()

        self.typing_timer = None

    def setup_ui(self):
        # Header
        header = tk.Label(
            self.root, text="Instant-Speed Predictive TTS", 
            font=("Outfit", 24, "bold"), fg="#38bdf8", bg="#0f172a"
        )
        header.pack(pady=(30, 10))

        subtext = tk.Label(
            self.root, text="Live speed changes: updates while playing!", 
            font=("Inter", 10), fg="#94a3b8", bg="#0f172a"
        )
        subtext.pack(pady=(0, 10))

        # Speed Control Frame
        speed_frame = tk.Frame(self.root, bg="#0f172a")
        speed_frame.pack(pady=5)

        tk.Label(speed_frame, text="Speed:", font=("Inter", 10), fg="#94a3b8", bg="#0f172a").pack(side="left", padx=5)
        
        self.speed_slider = ttk.Scale(
            speed_frame, from_=0.5, to=2.0, orient="horizontal", value=1.0, length=250,
            command=self.on_speed_change
        )
        self.speed_slider.pack(side="left", padx=5)

        self.speed_val_label = tk.Label(speed_frame, text="1.0x", font=("Inter", 10, "bold"), fg="#38bdf8", bg="#0f172a", width=6)
        self.speed_val_label.pack(side="left", padx=5)

        # Main Input Area
        self.input_frame = tk.Frame(self.root, bg="#1e293b", padx=2, pady=2)
        self.input_frame.pack(fill="both", expand=True, padx=40, pady=10)

        self.text_input = tk.Text(
            self.input_frame, 
            font=("Inter", 13), 
            bg="#0f172a", 
            fg="#f8fafc",
            insertbackground="white",
            relief="flat",
            padx=15, pady=15,
            height=8
        )
        self.text_input.pack(fill="both", expand=True)
        self.text_input.focus_set()

        # Control Frame (Play/Stop Button)
        self.controls_frame = tk.Frame(self.root, bg="#0f172a")
        self.controls_frame.pack(pady=15)

        self.play_btn = tk.Button(
            self.controls_frame,
            text="▶ Play Audio",
            font=("Outfit", 14, "bold"),
            bg="#10b981",
            fg="white",
            relief="flat",
            activebackground="#059669",
            activeforeground="white",
            padx=40,
            pady=12,
            cursor="hand2",
            command=self.toggle_playback
        )
        self.play_btn.pack()

        # Status Bar
        self.status_label = tk.Label(
            self.root, text="Ready", 
            font=("Inter", 9), fg="#10b981", bg="#0f172a"
        )
        self.status_label.pack(side="bottom", pady=10)

        # Bindings
        self.text_input.bind("<KeyRelease>", self.on_key_release)
        self.text_input.bind("<Return>", self.on_enter_press)

    def split_sentences(self, text):
        # Improved sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def on_speed_change(self, val):
        speed = float(val)
        self.length_scale = 1.0 / speed
        self.speed_val_label.config(text=f"{speed:.1f}x")
        
        # If playing, we need to restart from the current sentence with the new speed
        if self.is_playing:
            self.restart_playback_with_new_speed()

    def restart_playback_with_new_speed(self):
        # Stop current audio immediately
        self.stop_playback.set()
        sd.stop()
        
        # Clear cache and re-trigger playback for remaining sentences
        self.audio_cache.clear()
        
        # We start from the index we were just playing
        start_index = max(0, self.current_playing_index)
        text = self.get_current_text()
        sentences = self.split_sentences(text)
        
        if start_index < len(sentences):
            self.update_status("Adjusting Speed Live...", "#ec4899")
            # Run in a separate thread to not block UI while waiting for lock
            def restart():
                threading.Thread(target=self.playback_pipeline, args=(sentences, start_index), daemon=True).start()
            self.root.after(100, restart) # Small delay to let previous thread exit

    def on_key_release(self, event):
        if self.typing_timer:
            self.root.after_cancel(self.typing_timer)
        
        current_text = self.get_current_text()
        if event.char in [".", "!", "?", ","]:
            self.queue_synthesis(current_text)
        else:
            self.typing_timer = self.root.after(400, lambda: self.queue_synthesis(current_text))

    def get_current_text(self):
        return self.text_input.get("1.0", "end-1c").strip()

    def queue_synthesis(self, text):
        if not text: return
        sentences = self.split_sentences(text)
        for s in sentences:
            if s not in self.audio_cache:
                self.text_queue.put(s)

    def synthesis_worker(self):
        while True:
            sentence = self.text_queue.get()
            try:
                if sentence not in self.audio_cache:
                    audio_chunks = []
                    config = SynthesisConfig(length_scale=self.length_scale)
                    for chunk in self.voice.synthesize(sentence, syn_config=config):
                        audio_chunks.append(chunk.audio_float_array)
                    if audio_chunks:
                        self.audio_cache[sentence] = np.concatenate(audio_chunks)
            except Exception as e:
                print(f"Worker Error: {e}")
            self.text_queue.task_done()

    def toggle_playback(self):
        if self.is_playing:
            self.stop_playback.set()
            sd.stop()
            self.update_status("Stopping...", "#ef4444")
        else:
            text = self.get_current_text()
            if text:
                sentences = self.split_sentences(text)
                threading.Thread(target=self.playback_pipeline, args=(sentences, 0), daemon=True).start()
            else:
                self.update_status("Enter some text first!", "#f59e0b")

    def update_button_state(self, is_playing):
        def update():
            if is_playing:
                self.play_btn.config(text="⏹ Stop Playing", bg="#ef4444")
            else:
                self.play_btn.config(text="▶ Play Audio", bg="#10b981")
        self.root.after(0, update)

    def on_enter_press(self, event):
        self.toggle_playback()
        return "break"

    def playback_pipeline(self, sentences, start_from=0):
        with self.playing_lock:
            self.is_playing = True
            self.stop_playback.clear()
            self.update_status("Playing...", "#38bdf8")
            self.update_button_state(True)
            
            try:
                for i in range(start_from, len(sentences)):
                    if self.stop_playback.is_set():
                        break
                    
                    self.current_playing_index = i
                    sentence = sentences[i]
                    
                    # Get audio (from cache or live)
                    audio = self.get_audio_for_sentence(sentence)
                    
                    if audio is not None and not self.stop_playback.is_set():
                        sd.play(audio, self.sample_rate)
                        sd.wait()
            finally:
                self.is_playing = False
                self.current_playing_index = -1
                self.update_button_state(False)
                if self.stop_playback.is_set():
                    self.update_status("Stopped", "#ef4444")
                else:
                    self.update_status("Ready", "#10b981")

    def get_audio_for_sentence(self, sentence):
        # Check cache first
        if sentence in self.audio_cache:
            return self.audio_cache[sentence]
        
        # Live synthesis if not cached
        self.update_status("Synthesizing Next...", "#f59e0b")
        audio_chunks = []
        config = SynthesisConfig(length_scale=self.length_scale)
        for chunk in self.voice.synthesize(sentence, syn_config=config):
            audio_chunks.append(chunk.audio_float_array)
        
        if audio_chunks:
            audio = np.concatenate(audio_chunks)
            self.audio_cache[sentence] = audio
            return audio
        return None

    def update_status(self, msg, color):
        self.root.after(0, lambda: self.status_label.config(text=msg, fg=color))

if __name__ == "__main__":
    root = tk.Tk()
    app = ResponsiveTTSApp(root)
    root.mainloop()