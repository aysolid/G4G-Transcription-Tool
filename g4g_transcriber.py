"""
Gaming4Good Research Transcription Tool
Local speech-to-text with speaker diarization for IRB-compliant research
University of Georgia - Educational Technology Department
"""

import os
import sys
import json
import threading
import queue
import tempfile
import warnings
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")

# NumPy 2.0 compatibility fix - must be done before importing other libraries
import numpy as np
if not hasattr(np, 'NAN'):
    np.NAN = np.nan
if not hasattr(np, 'PINF'):
    np.PINF = np.inf
if not hasattr(np, 'NINF'):
    np.NINF = -np.inf
if not hasattr(np, 'PZERO'):
    np.PZERO = 0.0
if not hasattr(np, 'NZERO'):
    np.NZERO = -0.0

import customtkinter as ctk
from tkinter import filedialog, messagebox
import torch

# Check for GPU availability
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Configuration file path
CONFIG_PATH = Path.home() / ".g4g_transcriber_config.json"

def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, 'r') as f:
            return json.load(f)
    return {}

def save_config(config):
    with open(CONFIG_PATH, 'w') as f:
        json.dump(config, f)


def export_segments_to_txt(filepath, segments, source_file):
    """Export transcript segments to plain text"""
    with open(filepath, 'w', encoding='utf-8') as f:
        filename = Path(source_file).name
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        f.write(f"TRANSCRIPT: {filename}\n")
        f.write(f"Generated: {timestamp}\n")
        f.write("=" * 70 + "\n\n")
        
        for seg in segments:
            time_str = str(timedelta(seconds=int(seg['start']))).zfill(8)
            f.write(f"[{seg['speaker']}] {time_str}  {seg['text']}\n\n")


def export_segments_to_docx(filepath, segments, source_file):
    """Export transcript segments to a Word document"""
    from docx import Document
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    
    doc = Document()
    
    # Title
    title = doc.add_heading('Interview Transcript', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.runs[0].font.size = Pt(22)
    
    # Metadata
    filename = Path(source_file).name
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    meta = doc.add_paragraph()
    meta.add_run(f"Source File: ").bold = True
    meta.add_run(f"{filename}\n")
    meta.add_run(f"Generated: ").bold = True
    meta.add_run(f"{timestamp}\n")
    meta.add_run(f"Project: ").bold = True
    meta.add_run("Gaming4Good Research - UGA Educational Technology")
    
    doc.add_paragraph()
    doc.add_paragraph("─" * 50)
    
    # Transcript content
    for seg in segments:
        time_str = str(timedelta(seconds=int(seg['start']))).zfill(8)
        
        p = doc.add_paragraph()
        p.add_run(f"[{seg['speaker']}] ").bold = True
        p.add_run(f"{time_str}  ")
        p.add_run(seg['text'])
    
    doc.save(filepath)


def export_segments_to_json(filepath, segments, source_file):
    """Export transcript segments to JSON"""
    output = {
        'source_file': source_file,
        'generated': datetime.now().isoformat(),
        'project': 'Gaming4Good Research',
        'segments': segments
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


class TranscriptionEngine:
    """Handles Whisper transcription and PyAnnote diarization"""
    
    def __init__(self, hf_token, model_size="medium", progress_callback=None, 
                 min_speakers=None, max_speakers=None):
        self.hf_token = hf_token
        self.model_size = model_size
        self.progress_callback = progress_callback or (lambda x, y: None)
        self.whisper_model = None
        self.diarization_pipeline = None
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        
    def load_models(self):
        """Load Whisper and PyAnnote models"""
        import whisper
        from pyannote.audio import Pipeline
        from huggingface_hub import login
        import os
        
        self.progress_callback("Loading Whisper model...", 10)
        self.whisper_model = whisper.load_model(self.model_size, device=DEVICE)
        
        self.progress_callback("Loading speaker diarization model...", 30)
        
        # Login to Hugging Face (this method works across all versions)
        login(token=self.hf_token, add_to_git_credential=False)
        
        # Fix for PyTorch 2.6+ weights_only security change
        # Add safe globals for pyannote model loading
        try:
            import torch.torch_version
            torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
        except (ImportError, AttributeError):
            pass
        
        # Set weights_only=False globally for model loading (trusted source)
        original_load = torch.load
        def patched_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return original_load(*args, **kwargs)
        torch.load = patched_load
        
        try:
            # Load pipeline without passing token (uses logged-in credentials)
            self.diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1"
            )
        finally:
            # Restore original torch.load
            torch.load = original_load
        
        if DEVICE == "cuda":
            self.diarization_pipeline.to(torch.device("cuda"))
        
        self.progress_callback("Models loaded successfully", 40)
    
    def convert_to_wav(self, input_path):
        """Convert any audio/video format to WAV for processing with enhanced quality"""
        from pydub import AudioSegment
        from pydub.effects import normalize, compress_dynamic_range
        
        self.progress_callback(f"Converting {Path(input_path).suffix} to WAV...", 45)
        
        # Load the audio (pydub handles format detection)
        ext = Path(input_path).suffix.lower()
        if ext == '.mp3':
            audio = AudioSegment.from_mp3(input_path)
        elif ext == '.mp4' or ext == '.m4a':
            audio = AudioSegment.from_file(input_path, format="mp4")
        elif ext == '.avi':
            audio = AudioSegment.from_file(input_path, format="avi")
        elif ext == '.mov':
            audio = AudioSegment.from_file(input_path, format="mov")
        elif ext == '.wav':
            audio = AudioSegment.from_wav(input_path)
        else:
            audio = AudioSegment.from_file(input_path)
        
        # Enhanced audio preprocessing for better diarization
        # 1. Convert to mono (required for diarization)
        audio = audio.set_channels(1)
        
        # 2. Resample to 16kHz (optimal for speech recognition)
        audio = audio.set_frame_rate(16000)
        
        # 3. Normalize audio levels (helps with speaker distinction)
        audio = normalize(audio)
        
        # 4. Light dynamic range compression (makes quiet speakers more audible)
        audio = compress_dynamic_range(audio, threshold=-20.0, ratio=2.0, attack=5.0, release=50.0)
        
        # Save to temporary file with high quality settings
        temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        audio.export(temp_wav.name, format="wav", parameters=["-acodec", "pcm_s16le"])
        return temp_wav.name
    
    def transcribe(self, audio_path, num_speakers=None, min_speakers=None, max_speakers=None):
        """
        Perform transcription with speaker diarization
        Returns list of segments with speaker labels and timestamps
        """
        # Convert to WAV if needed
        if not audio_path.lower().endswith('.wav'):
            wav_path = self.convert_to_wav(audio_path)
            cleanup_wav = True
        else:
            wav_path = audio_path
            cleanup_wav = False
        
        try:
            # Step 1: Speaker Diarization with enhanced parameters
            self.progress_callback("Performing speaker diarization...", 50)
            diarization_params = {}
            
            # Setting exact number of speakers significantly improves accuracy
            if num_speakers:
                diarization_params["num_speakers"] = num_speakers
            else:
                # Use min/max constraints if provided
                if min_speakers:
                    diarization_params["min_speakers"] = min_speakers
                if max_speakers:
                    diarization_params["max_speakers"] = max_speakers
            
            diarization = self.diarization_pipeline(wav_path, **diarization_params)
            
            # Step 2: Whisper Transcription with word-level timestamps
            self.progress_callback("Transcribing audio with Whisper...", 70)
            result = self.whisper_model.transcribe(
                wav_path,
                language="en",
                word_timestamps=True,
                verbose=False,
                condition_on_previous_text=True,  # Better context handling
                no_speech_threshold=0.5,  # Filter out non-speech
            )
            
            # Step 3: Align transcription with speaker segments using word-level timestamps
            self.progress_callback("Aligning speakers with transcription...", 85)
            aligned_segments = self._align_speakers_word_level(result, diarization)
            
            self.progress_callback("Transcription complete!", 100)
            return aligned_segments
            
        finally:
            if cleanup_wav and os.path.exists(wav_path):
                os.unlink(wav_path)
    
    def _align_speakers_word_level(self, whisper_result, diarization):
        """
        Align Whisper segments with speaker diarization using word-level timestamps
        This provides much more accurate speaker attribution than segment-level alignment
        """
        aligned = []
        
        # Build speaker timeline with more detail
        speaker_timeline = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_timeline.append({
                'start': turn.start,
                'end': turn.end,
                'speaker': speaker
            })
        
        def get_speaker_for_timerange(start, end):
            """
            Find the dominant speaker for a given time range
            Uses overlap duration to determine speaker
            """
            speaker_overlap = {}
            
            for seg in speaker_timeline:
                # Calculate overlap between word timerange and speaker segment
                overlap_start = max(start, seg['start'])
                overlap_end = min(end, seg['end'])
                overlap_duration = max(0, overlap_end - overlap_start)
                
                if overlap_duration > 0:
                    speaker = seg['speaker']
                    speaker_overlap[speaker] = speaker_overlap.get(speaker, 0) + overlap_duration
            
            if speaker_overlap:
                # Return speaker with most overlap
                return max(speaker_overlap, key=speaker_overlap.get)
            
            # Fallback: find closest speaker segment
            mid_point = (start + end) / 2
            min_dist = float('inf')
            closest = "SPEAKER_00"
            for seg in speaker_timeline:
                seg_mid = (seg['start'] + seg['end']) / 2
                dist = abs(seg_mid - mid_point)
                if dist < min_dist:
                    min_dist = dist
                    closest = seg['speaker']
            return closest
        
        # Process each Whisper segment, using word-level timestamps for better accuracy
        for segment in whisper_result['segments']:
            words = segment.get('words', [])
            
            if not words:
                # Fallback to segment-level if no word timestamps
                start_time = segment['start']
                end_time = segment['end']
                text = segment['text'].strip()
                
                if text:
                    speaker = get_speaker_for_timerange(start_time, end_time)
                    speaker_num = int(speaker.split('_')[-1]) + 1
                    speaker_label = f"Speaker {speaker_num}"
                    
                    aligned.append({
                        'speaker': speaker_label,
                        'start': start_time,
                        'end': end_time,
                        'text': text,
                        'confidence': 'medium'
                    })
            else:
                # Group consecutive words by speaker
                current_speaker = None
                current_words = []
                current_start = None
                current_end = None
                
                for word_info in words:
                    word = word_info.get('word', '')
                    word_start = word_info.get('start', segment['start'])
                    word_end = word_info.get('end', segment['end'])
                    
                    # Get speaker for this specific word
                    word_speaker = get_speaker_for_timerange(word_start, word_end)
                    
                    if word_speaker != current_speaker:
                        # Save previous group if exists
                        if current_words and current_speaker:
                            speaker_num = int(current_speaker.split('_')[-1]) + 1
                            speaker_label = f"Speaker {speaker_num}"
                            text = ''.join(current_words).strip()
                            
                            if text:
                                aligned.append({
                                    'speaker': speaker_label,
                                    'start': current_start,
                                    'end': current_end,
                                    'text': text,
                                    'confidence': 'high'
                                })
                        
                        # Start new group
                        current_speaker = word_speaker
                        current_words = [word]
                        current_start = word_start
                        current_end = word_end
                    else:
                        # Continue current group
                        current_words.append(word)
                        current_end = word_end
                
                # Don't forget last group
                if current_words and current_speaker:
                    speaker_num = int(current_speaker.split('_')[-1]) + 1
                    speaker_label = f"Speaker {speaker_num}"
                    text = ''.join(current_words).strip()
                    
                    if text:
                        aligned.append({
                            'speaker': speaker_label,
                            'start': current_start,
                            'end': current_end,
                            'text': text,
                            'confidence': 'high'
                        })
        
        # Merge consecutive segments from same speaker (with small gap tolerance)
        merged = []
        for seg in aligned:
            if merged and merged[-1]['speaker'] == seg['speaker']:
                # Check if segments are close enough to merge (within 1.5 seconds)
                if seg['start'] - merged[-1]['end'] < 1.5:
                    merged[-1]['text'] += ' ' + seg['text']
                    merged[-1]['end'] = seg['end']
                else:
                    merged.append(seg)
            else:
                merged.append(seg)
        
        return merged


class SegmentEditorDialog(ctk.CTkToplevel):
    """Dialog for editing a single segment"""
    
    def __init__(self, parent, segment, segment_index, all_speakers):
        super().__init__(parent)
        
        self.title("Edit Segment")
        self.geometry("600x400")
        self.resizable(True, True)
        self.transient(parent)
        self.grab_set()
        
        self.segment = segment.copy()
        self.segment_index = segment_index
        self.all_speakers = all_speakers
        self.result = None  # Will hold the edited segment or action
        
        # Center on parent
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 600) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 400) // 2
        self.geometry(f"+{x}+{y}")
        
        self._create_ui()
    
    def _create_ui(self):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=20, pady=20)
        frame.grid_columnconfigure(1, weight=1)
        
        # Title
        title = ctk.CTkLabel(
            frame,
            text=f"Edit Segment #{self.segment_index + 1}",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        title.grid(row=0, column=0, columnspan=2, pady=(0, 20), sticky="w")
        
        # Timestamp display
        time_str = str(timedelta(seconds=int(self.segment['start']))).zfill(8)
        time_label = ctk.CTkLabel(frame, text="Timestamp:", font=ctk.CTkFont(size=13))
        time_label.grid(row=1, column=0, sticky="w", pady=5)
        
        time_value = ctk.CTkLabel(frame, text=time_str, font=ctk.CTkFont(size=13, weight="bold"))
        time_value.grid(row=1, column=1, sticky="w", pady=5)
        
        # Speaker selection
        speaker_label = ctk.CTkLabel(frame, text="Speaker:", font=ctk.CTkFont(size=13))
        speaker_label.grid(row=2, column=0, sticky="w", pady=5)
        
        self.speaker_var = ctk.StringVar(value=self.segment['speaker'])
        self.speaker_menu = ctk.CTkOptionMenu(
            frame,
            variable=self.speaker_var,
            values=self.all_speakers,
            width=200
        )
        self.speaker_menu.grid(row=2, column=1, sticky="w", pady=5)
        
        # Custom speaker name entry
        custom_label = ctk.CTkLabel(frame, text="Or enter custom name:", font=ctk.CTkFont(size=12))
        custom_label.grid(row=3, column=0, sticky="w", pady=5)
        
        self.custom_entry = ctk.CTkEntry(frame, width=200, placeholder_text="e.g., Interviewer, Participant A")
        self.custom_entry.grid(row=3, column=1, sticky="w", pady=5)
        
        # Text editing
        text_label = ctk.CTkLabel(frame, text="Text:", font=ctk.CTkFont(size=13))
        text_label.grid(row=4, column=0, sticky="nw", pady=5)
        
        self.text_box = ctk.CTkTextbox(frame, height=120, wrap="word")
        self.text_box.grid(row=4, column=1, sticky="nsew", pady=5)
        self.text_box.insert("1.0", self.segment['text'])
        frame.grid_rowconfigure(4, weight=1)
        
        # Buttons
        btn_frame = ctk.CTkFrame(frame, fg_color="transparent")
        btn_frame.grid(row=5, column=0, columnspan=2, pady=(20, 0), sticky="e")
        
        delete_btn = ctk.CTkButton(
            btn_frame,
            text="🗑 Delete Segment",
            command=self._delete,
            width=130,
            fg_color="#8b0000",
            hover_color="#a52a2a"
        )
        delete_btn.pack(side="left", padx=5)
        
        cancel_btn = ctk.CTkButton(
            btn_frame,
            text="Cancel",
            command=self.destroy,
            width=100,
            fg_color="gray"
        )
        cancel_btn.pack(side="left", padx=5)
        
        save_btn = ctk.CTkButton(
            btn_frame,
            text="💾 Save Changes",
            command=self._save,
            width=130
        )
        save_btn.pack(side="left", padx=5)
    
    def _save(self):
        # Use custom name if provided, otherwise use dropdown selection
        custom_name = self.custom_entry.get().strip()
        if custom_name:
            self.segment['speaker'] = custom_name
        else:
            self.segment['speaker'] = self.speaker_var.get()
        
        self.segment['text'] = self.text_box.get("1.0", "end").strip()
        self.result = ('save', self.segment)
        self.destroy()
    
    def _delete(self):
        if messagebox.askyesno("Confirm Delete", "Are you sure you want to delete this segment?"):
            self.result = ('delete', None)
            self.destroy()


class InsertSegmentDialog(ctk.CTkToplevel):
    """Dialog for inserting a new segment"""

    def __init__(self, parent, all_speakers, after_index=None):
        super().__init__(parent)

        self.title("Insert New Segment")
        self.geometry("600x400")
        self.resizable(True, True)
        self.transient(parent)
        self.grab_set()

        self.all_speakers = all_speakers
        self.after_index = after_index
        self.result = None

        # Center on parent
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 600) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 400) // 2
        self.geometry(f"+{x}+{y}")

        self._create_ui()

    def _create_ui(self):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=20, pady=20)
        frame.grid_columnconfigure(1, weight=1)

        # Title
        position_text = f" after segment #{self.after_index + 1}" if self.after_index is not None else " at the beginning"
        title = ctk.CTkLabel(
            frame,
            text=f"Insert New Segment{position_text}",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        title.grid(row=0, column=0, columnspan=2, pady=(0, 20), sticky="w")

        # Speaker selection
        speaker_label = ctk.CTkLabel(frame, text="Speaker:", font=ctk.CTkFont(size=13))
        speaker_label.grid(row=1, column=0, sticky="w", pady=5)

        self.speaker_var = ctk.StringVar(value=self.all_speakers[0] if self.all_speakers else "Speaker 1")
        self.speaker_menu = ctk.CTkOptionMenu(
            frame,
            variable=self.speaker_var,
            values=self.all_speakers if self.all_speakers else ["Speaker 1", "Speaker 2"],
            width=200
        )
        self.speaker_menu.grid(row=1, column=1, sticky="w", pady=5)

        # Custom speaker name entry
        custom_label = ctk.CTkLabel(frame, text="Or enter custom name:", font=ctk.CTkFont(size=12))
        custom_label.grid(row=2, column=0, sticky="w", pady=5)

        self.custom_entry = ctk.CTkEntry(frame, width=200, placeholder_text="e.g., Interviewer, Participant A")
        self.custom_entry.grid(row=2, column=1, sticky="w", pady=5)

        # Text editing
        text_label = ctk.CTkLabel(frame, text="Text:", font=ctk.CTkFont(size=13))
        text_label.grid(row=3, column=0, sticky="nw", pady=5)

        self.text_box = ctk.CTkTextbox(frame, height=180, wrap="word")
        self.text_box.grid(row=3, column=1, sticky="nsew", pady=5)
        self.text_box.insert("1.0", "")
        frame.grid_rowconfigure(3, weight=1)

        # Info label
        info_label = ctk.CTkLabel(
            frame,
            text="Note: Timestamp will be set automatically based on position",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        info_label.grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 0))

        # Buttons
        btn_frame = ctk.CTkFrame(frame, fg_color="transparent")
        btn_frame.grid(row=5, column=0, columnspan=2, pady=(20, 0), sticky="e")

        cancel_btn = ctk.CTkButton(
            btn_frame,
            text="Cancel",
            command=self.destroy,
            width=100,
            fg_color="gray"
        )
        cancel_btn.pack(side="left", padx=5)

        save_btn = ctk.CTkButton(
            btn_frame,
            text="✓ Insert Segment",
            command=self._save,
            width=140
        )
        save_btn.pack(side="left", padx=5)

    def _save(self):
        # Use custom name if provided, otherwise use dropdown selection
        custom_name = self.custom_entry.get().strip()
        speaker = custom_name if custom_name else self.speaker_var.get()

        text = self.text_box.get("1.0", "end").strip()

        if not text:
            messagebox.showwarning("Empty Text", "Please enter some text for the segment.")
            return

        # Create new segment with placeholder timestamps
        # They will be adjusted in the parent based on position
        new_segment = {
            'speaker': speaker,
            'start': 0.0,
            'end': 0.0,
            'text': text,
            'confidence': 'high'
        }

        self.result = new_segment
        self.destroy()


class BulkSpeakerDialog(ctk.CTkToplevel):
    """Dialog for bulk speaker operations"""

    def __init__(self, parent, speakers):
        super().__init__(parent)
        
        self.title("Bulk Speaker Edit")
        self.geometry("500x450")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        
        self.speakers = speakers
        self.result = None
        
        # Center on parent
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 500) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 450) // 2
        self.geometry(f"+{x}+{y}")
        
        self._create_ui()
    
    def _create_ui(self):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title
        title = ctk.CTkLabel(
            frame,
            text="Bulk Speaker Operations",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        title.pack(pady=(0, 20))
        
        # Rename speakers section
        rename_frame = ctk.CTkFrame(frame)
        rename_frame.pack(fill="x", pady=10)
        
        rename_label = ctk.CTkLabel(
            rename_frame,
            text="Rename Speakers",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        rename_label.pack(anchor="w", padx=10, pady=(10, 5))
        
        rename_info = ctk.CTkLabel(
            rename_frame,
            text="Give meaningful names to speakers (e.g., 'Interviewer', 'Participant')",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        rename_info.pack(anchor="w", padx=10, pady=(0, 10))
        
        self.rename_entries = {}
        for speaker in self.speakers:
            row = ctk.CTkFrame(rename_frame, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=2)
            
            lbl = ctk.CTkLabel(row, text=f"{speaker} →", width=100)
            lbl.pack(side="left")
            
            entry = ctk.CTkEntry(row, width=200, placeholder_text=speaker)
            entry.pack(side="left", padx=10)
            self.rename_entries[speaker] = entry
        
        rename_apply = ctk.CTkButton(
            rename_frame,
            text="✓ Apply Renames",
            command=self._apply_renames,
            width=160
        )
        rename_apply.pack(pady=12)
        
        # Swap speakers section
        swap_frame = ctk.CTkFrame(frame)
        swap_frame.pack(fill="x", pady=10)
        
        swap_label = ctk.CTkLabel(
            swap_frame,
            text="Swap Two Speakers",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        swap_label.pack(anchor="w", padx=10, pady=(10, 5))
        
        swap_info = ctk.CTkLabel(
            swap_frame,
            text="Swap all occurrences of two speakers",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        swap_info.pack(anchor="w", padx=10, pady=(0, 10))
        
        swap_row = ctk.CTkFrame(swap_frame, fg_color="transparent")
        swap_row.pack(fill="x", padx=10, pady=5)
        
        self.swap_a = ctk.CTkOptionMenu(swap_row, values=self.speakers, width=150)
        self.swap_a.pack(side="left", padx=5)
        
        swap_arrow = ctk.CTkLabel(swap_row, text="⇄", font=ctk.CTkFont(size=18))
        swap_arrow.pack(side="left", padx=10)
        
        self.swap_b = ctk.CTkOptionMenu(swap_row, values=self.speakers, width=150)
        if len(self.speakers) > 1:
            self.swap_b.set(self.speakers[1])
        self.swap_b.pack(side="left", padx=5)
        
        swap_btn = ctk.CTkButton(
            swap_frame,
            text="Swap These Speakers",
            command=self._swap,
            width=180
        )
        swap_btn.pack(pady=10)
        
        # Buttons
        btn_frame = ctk.CTkFrame(frame, fg_color="transparent")
        btn_frame.pack(pady=20)
        
        cancel_btn = ctk.CTkButton(
            btn_frame,
            text="Cancel",
            command=self.destroy,
            width=100,
            fg_color="gray"
        )
        cancel_btn.pack(side="left", padx=10)
        
        apply_btn = ctk.CTkButton(
            btn_frame,
            text="✓ Apply Renames",
            command=self._apply_renames,
            width=130
        )
        apply_btn.pack(side="left", padx=10)
    
    def _apply_renames(self):
        renames = {}
        for old_name, entry in self.rename_entries.items():
            new_name = entry.get().strip()
            if new_name and new_name != old_name:
                renames[old_name] = new_name
        
        if renames:
            self.result = ('rename', renames)
            self.destroy()
        else:
            messagebox.showinfo("No Changes", "No speaker names were changed.")
    
    def _swap(self):
        speaker_a = self.swap_a.get()
        speaker_b = self.swap_b.get()
        
        if speaker_a == speaker_b:
            messagebox.showwarning("Invalid Selection", "Please select two different speakers to swap.")
            return
        
        self.result = ('swap', (speaker_a, speaker_b))
        self.destroy()


class BatchProcessWindow(ctk.CTkToplevel):
    """Window for batch transcription and export"""
    
    def __init__(self, parent):
        super().__init__(parent)
        
        self.parent = parent
        self.title("Batch Processing")
        self.geometry("950x700")
        self.minsize(850, 600)
        self.resizable(True, True)
        self.transient(parent)
        self.grab_set()
        
        self.files = []
        self.processing = False
        self.message_queue = queue.Queue()
        self.file_widgets = []
        self.transcripts = {}
        self.viewers = {}
        
        self._create_ui()
        self.after(150, self._process_queue)
    
    def _create_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        header.grid_columnconfigure(1, weight=1)
        
        title = ctk.CTkLabel(
            header,
            text="📚 Batch Processing",
            font=ctk.CTkFont(size=22, weight="bold")
        )
        title.grid(row=0, column=0, sticky="w")
        
        subtitle = ctk.CTkLabel(
            header,
            text="Add multiple audio/video files, run them together, and export every transcript at once.",
            font=ctk.CTkFont(size=13),
            text_color="gray"
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(5, 0))
        
        control_frame = ctk.CTkFrame(self)
        control_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=10)
        control_frame.grid_columnconfigure(3, weight=1)
        
        add_btn = ctk.CTkButton(
            control_frame,
            text="➕ Add Files",
            command=self._add_files,
            width=120,
            height=36
        )
        add_btn.grid(row=0, column=0, padx=5, pady=10, sticky="w")
        self.add_btn = add_btn
        
        self.model_var = ctk.StringVar(value=self.parent.model_var.get())
        model_label = ctk.CTkLabel(control_frame, text="Model:", font=ctk.CTkFont(size=13))
        model_label.grid(row=0, column=1, padx=(20, 5))
        self.model_menu = ctk.CTkOptionMenu(
            control_frame,
            variable=self.model_var,
            values=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
            width=120
        )
        self.model_menu.grid(row=0, column=2, padx=(0, 10))
        
        self.speaker_var = ctk.StringVar(value=self.parent.speaker_var.get())
        speaker_label = ctk.CTkLabel(control_frame, text="Speakers:", font=ctk.CTkFont(size=13))
        speaker_label.grid(row=0, column=3, padx=(0, 5), sticky="e")
        self.speaker_menu = ctk.CTkOptionMenu(
            control_frame,
            variable=self.speaker_var,
            values=["Auto", "2", "3", "4", "5"],
            width=90
        )
        self.speaker_menu.grid(row=0, column=4, padx=(0, 10), sticky="w")
        
        self.start_btn = ctk.CTkButton(
            control_frame,
            text="▶ Start Batch",
            command=self._start_batch,
            width=140,
            height=36,
            fg_color="#2d5a27",
            hover_color="#3d7a37"
        )
        self.start_btn.grid(row=0, column=5, padx=5)
        
        export_frame = ctk.CTkFrame(control_frame, fg_color="transparent")
        export_frame.grid(row=0, column=6, padx=10, sticky="e")
        export_frame.grid_columnconfigure(1, weight=1)
        
        fmt_label = ctk.CTkLabel(export_frame, text="Export format:", font=ctk.CTkFont(size=12))
        fmt_label.grid(row=0, column=0, sticky="e", padx=(0, 5))
        
        self.format_var = ctk.StringVar(value="docx")
        self.format_menu = ctk.CTkOptionMenu(
            export_frame,
            variable=self.format_var,
            values=["docx", "txt", "json"],
            width=80
        )
        self.format_menu.grid(row=0, column=1, sticky="w")
        
        self.export_btn = ctk.CTkButton(
            export_frame,
            text="💾 Export All",
            command=self._export_all,
            width=130,
            height=36,
            state="disabled"
        )
        self.export_btn.grid(row=0, column=2, padx=(10, 0))
        
        self.list_frame = ctk.CTkScrollableFrame(self, label_text="Batch Queue")
        self.list_frame.grid(row=2, column=0, sticky="nsew", padx=20, pady=(5, 10))
        self.list_frame.grid_columnconfigure(0, weight=1)
        
        self.status_label = ctk.CTkLabel(
            self,
            text="Add files to begin.",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.status_label.grid(row=3, column=0, sticky="w", padx=20, pady=(0, 15))
    
    def _add_files(self):
        filetypes = [
            ("Media files", "*.mp4 *.wav *.mp3 *.m4a *.avi *.mov"),
            ("Video files", "*.mp4 *.avi *.mov"),
            ("Audio files", "*.wav *.mp3 *.m4a"),
            ("All files", "*.*")
        ]
        paths = filedialog.askopenfilenames(
            title="Select Audio/Video Files",
            filetypes=filetypes
        )
        for path in paths:
            if not any(f['path'] == path for f in self.files):
                self.files.append({
                    'path': path,
                    'status': "⏳ Pending",
                    'progress': 0.0,
                    'message': "Waiting",
                    'segments': None,
                    'error': None
                })
        self._render_files()
    
    def _render_files(self):
        for widget in self.list_frame.winfo_children():
            widget.destroy()
        self.file_widgets = []
        
        if not self.files:
            empty = ctk.CTkLabel(
                self.list_frame,
                text="\nNo files added yet.\nClick “➕ Add Files” to begin.\n",
                font=ctk.CTkFont(size=13),
                text_color="gray"
            )
            empty.pack()
            return
        
        for idx, item in enumerate(self.files):
            row = ctk.CTkFrame(self.list_frame, corner_radius=8)
            row.pack(fill="x", pady=5, padx=5)
            row.grid_columnconfigure(1, weight=1)
            row.grid_columnconfigure(3, weight=0)
            
            filename = Path(item['path']).name
            label = ctk.CTkLabel(
                row,
                text=filename,
                font=ctk.CTkFont(size=14, weight="bold")
            )
            label.grid(row=0, column=0, sticky="w", padx=10, pady=(8, 0))
            
            status_label = ctk.CTkLabel(
                row,
                text=item['status'],
                font=ctk.CTkFont(size=12),
                text_color="#c9c9c9"
            )
            status_label.grid(row=0, column=1, sticky="e", padx=10, pady=(8, 0))
            
            progress = ctk.CTkProgressBar(row, width=300)
            progress.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=6)
            progress.set(item['progress'])
            
            msg_label = ctk.CTkLabel(
                row,
                text=item['message'],
                font=ctk.CTkFont(size=11),
                text_color="gray"
            )
            msg_label.grid(row=2, column=0, columnspan=2, sticky="w", padx=10, pady=(0, 8))
            
            view_btn = ctk.CTkButton(
                row,
                text="View Transcript",
                width=120,
                state="normal" if item.get('segments') else "disabled",
                command=lambda i=idx: self._open_viewer(i)
            )
            view_btn.grid(row=0, column=2, rowspan=3, padx=10, pady=8, sticky="e")
            
            remove_btn = ctk.CTkButton(
                row,
                text="Remove",
                width=90,
                fg_color="#8b0000",
                hover_color="#a52a2a",
                state="disabled" if self.processing else "normal",
                command=lambda i=idx: self._remove_file(i)
            )
            remove_btn.grid(row=0, column=3, rowspan=3, padx=10, pady=8, sticky="e")
            
            self.file_widgets.append({
                'status_label': status_label,
                'progress': progress,
                'message_label': msg_label,
                'remove_btn': remove_btn,
                'view_btn': view_btn
            })
    
    def _remove_file(self, index):
        if self.processing:
            return
        if 0 <= index < len(self.files):
            del self.files[index]
            self._render_files()
            if index in self.viewers:
                try:
                    self.viewers[index].destroy()
                except Exception:
                    pass
                del self.viewers[index]
    
    def _start_batch(self):
        if self.processing:
            return
        if not self.files:
            messagebox.showwarning("No Files", "Please add at least one file to process.")
            return
        
        if not self.parent.config.get('hf_token'):
            self.parent._prompt_for_token()
            if not self.parent.config.get('hf_token'):
                return
        
        self.processing = True
        self.status_label.configure(text="Loading models and starting batch...")
        self.add_btn.configure(state="disabled")
        self.start_btn.configure(state="disabled", text="Working...")
        self.export_btn.configure(state="disabled")
        for widgets in self.file_widgets:
            widgets['remove_btn'].configure(state="disabled")
        
        model_size = self.model_var.get()
        speaker_count = self.speaker_var.get()
        num_speakers = None if speaker_count == "Auto" else int(speaker_count)
        
        thread = threading.Thread(
            target=self._batch_worker,
            args=(model_size, num_speakers),
            daemon=True
        )
        thread.start()
    
    def _batch_worker(self, model_size, num_speakers):
        try:
            engine = TranscriptionEngine(
                hf_token=self.parent.config['hf_token'],
                model_size=model_size,
                progress_callback=lambda *_: None
            )
            engine.load_models()
            for idx, item in enumerate(self.files):
                def progress_cb(msg, pct, file_idx=idx):
                    self.message_queue.put(("progress", file_idx, msg, pct / 100))
                engine.progress_callback = progress_cb
                self.message_queue.put(("status", idx, "Starting...", 0.05))
                try:
                    segments = engine.transcribe(item['path'], num_speakers)
                    self.message_queue.put(("done", idx, segments, 1.0))
                except Exception as e:
                    self.message_queue.put(("error", idx, str(e), 0.0))
            self.message_queue.put(("complete", None, None, None))
        except Exception as e:
            self.message_queue.put(("fatal", None, str(e), None))
    
    def _process_queue(self):
        try:
            while True:
                msg_type, idx, data, progress = self.message_queue.get_nowait()
                
                if msg_type == "progress" and idx is not None and idx < len(self.files):
                    self.files[idx]['message'] = data
                    self.files[idx]['progress'] = progress
                    widgets = self.file_widgets[idx]
                    widgets['progress'].set(progress)
                    widgets['message_label'].configure(text=data)
                
                elif msg_type == "status" and idx is not None and idx < len(self.files):
                    self.files[idx]['status'] = "⏳ In Progress"
                    widgets = self.file_widgets[idx]
                    widgets['status_label'].configure(text="⏳ In Progress", text_color="#c9c9c9")
                    widgets['progress'].set(progress or 0.0)
                    widgets['message_label'].configure(text=data)
                
                elif msg_type == "done" and idx is not None and idx < len(self.files):
                    self.files[idx]['status'] = "✅ Done"
                    self.files[idx]['segments'] = data
                    widgets = self.file_widgets[idx]
                    widgets['status_label'].configure(text="✅ Done", text_color="#7de191")
                    widgets['progress'].set(1.0)
                    widgets['message_label'].configure(text="Finished successfully.")
                    widgets['view_btn'].configure(state="normal")
                
                elif msg_type == "error" and idx is not None and idx < len(self.files):
                    self.files[idx]['status'] = "❌ Error"
                    self.files[idx]['error'] = data
                    widgets = self.file_widgets[idx]
                    widgets['status_label'].configure(text="❌ Error", text_color="#ff8383")
                    widgets['message_label'].configure(text=data)
                    widgets['progress'].set(0.0)
                
                elif msg_type == "complete":
                    self.processing = False
                    self.status_label.configure(text="Batch complete. Export transcripts when ready.")
                    self.add_btn.configure(state="normal")
                    self.start_btn.configure(state="normal", text="▶ Start Batch")
                    if any(f.get('segments') for f in self.files):
                        self.export_btn.configure(state="normal")
                
                elif msg_type == "fatal":
                    self.processing = False
                    self.status_label.configure(text="Batch failed to start.")
                    self.add_btn.configure(state="normal")
                    self.start_btn.configure(state="normal", text="▶ Start Batch")
                    messagebox.showerror("Batch Error", f"Batch could not start:\n\n{data}")
        except queue.Empty:
            pass
        
        self.after(150, self._process_queue)
    
    def _open_viewer(self, index):
        if index >= len(self.files):
            return
        file_item = self.files[index]
        if not file_item.get('segments'):
            messagebox.showwarning("Not Ready", "Transcript not available for this file yet.")
            return
        
        # Reuse existing viewer if open
        existing = self.viewers.get(index)
        if existing and existing.winfo_exists():
            existing.focus()
            return
        
        def on_save(updated_segments):
            self.files[index]['segments'] = updated_segments
            self.file_widgets[index]['message_label'].configure(text="Speaker names updated.")
        
        viewer = BatchTranscriptViewer(self, file_item, on_save=on_save)
        self.viewers[index] = viewer
    
    def _export_all(self):
        completed = [f for f in self.files if f.get('segments')]
        if not completed:
            messagebox.showwarning("No Transcripts", "No completed transcripts to export.")
            return
        
        folder = filedialog.askdirectory(title="Select Export Folder")
        if not folder:
            return
        
        fmt = self.format_var.get()
        exported = 0
        for item in completed:
            stem = Path(item['path']).stem
            target = Path(folder) / f"{stem}_transcript.{fmt}"
            try:
                if fmt == "txt":
                    export_segments_to_txt(target, item['segments'], item['path'])
                elif fmt == "docx":
                    export_segments_to_docx(target, item['segments'], item['path'])
                else:
                    export_segments_to_json(target, item['segments'], item['path'])
                exported += 1
            except Exception as e:
                messagebox.showwarning("Export Skipped", f"Could not export {stem}: {e}")
        
        if exported:
            messagebox.showinfo("Export Complete", f"Exported {exported} transcript(s) to:\n{folder}")
        self.status_label.configure(text="Exports finished.")


class BatchTranscriptViewer(ctk.CTkToplevel):
    """Transcript viewer with individual segment editing and insert capability for batch items"""

    def __init__(self, parent, file_item, on_save):
        super().__init__(parent)

        self.title(f"Transcript: {Path(file_item['path']).name}")
        self.geometry("900x650")
        self.minsize(750, 500)
        self.resizable(True, True)
        self.transient(parent)
        self.grab_set()

        self.file_item = file_item
        self.on_save = on_save
        self.segments = deepcopy(file_item['segments'])
        self.selected_segment_index = None

        self._create_ui()
    
    def _create_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        header.grid_columnconfigure(1, weight=1)
        
        title = ctk.CTkLabel(
            header,
            text="Transcript Preview",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        title.grid(row=0, column=0, sticky="w")
        
        subtitle = ctk.CTkLabel(
            header,
            text="Click any segment to edit, use '+ Insert' buttons to add new segments, or Edit Speakers to rename in bulk.",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(5, 0))
        
        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.grid(row=0, column=1, rowspan=2, sticky="e")
        
        edit_btn = ctk.CTkButton(
            controls,
            text="✏️  Edit Speakers",
            command=self._bulk_edit,
            width=150
        )
        edit_btn.pack(side="left", padx=5)
        
        close_btn = ctk.CTkButton(
            controls,
            text="Close",
            command=self.destroy,
            width=90,
            fg_color="gray"
        )
        close_btn.pack(side="left", padx=5)
        
        self.list_frame = ctk.CTkScrollableFrame(self, label_text="Transcript Segments")
        self.list_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 20))
        self.list_frame.grid_columnconfigure(0, weight=1)
        
        self.status_label = ctk.CTkLabel(
            self,
            text="Ready.",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.status_label.grid(row=2, column=0, sticky="w", padx=20, pady=(0, 15))
        
        self._render_segments()
    
    def _render_segments(self):
        """Display transcript segments as clickable cards with insert buttons"""
        for widget in self.list_frame.winfo_children():
            widget.destroy()

        if not self.segments:
            return

        # Add insert button at the beginning
        insert_btn_top = ctk.CTkButton(
            self.list_frame,
            text="+ Insert segment here",
            command=lambda: self._insert_segment(after_index=-1),
            width=200,
            height=28,
            fg_color="#2a5a2a",
            hover_color="#3a7a3a",
            font=ctk.CTkFont(size=11)
        )
        insert_btn_top.pack(pady=5)

        # Speaker colors for visual distinction
        speaker_colors = {
            "Speaker 1": "#1e3a5f",
            "Speaker 2": "#3d1f1f",
            "Speaker 3": "#1f3d1f",
            "Speaker 4": "#3d3d1f",
            "Speaker 5": "#2d1f3d",
        }
        default_color = "#2d2d2d"

        for i, seg in enumerate(self.segments):
            # Get color for speaker
            color = speaker_colors.get(seg['speaker'], default_color)

            # Create segment card
            card = ctk.CTkFrame(self.list_frame, fg_color=color, corner_radius=8)
            card.pack(fill="x", pady=4, padx=5)
            card.grid_columnconfigure(1, weight=1)

            # Timestamp
            time_str = str(timedelta(seconds=int(seg['start']))).zfill(8)

            # Header with speaker and time
            header = ctk.CTkFrame(card, fg_color="transparent")
            header.pack(fill="x", padx=10, pady=(8, 2))

            speaker_label = ctk.CTkLabel(
                header,
                text=f"[{seg['speaker']}]",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color="#7eb8ff"
            )
            speaker_label.pack(side="left")

            time_label = ctk.CTkLabel(
                header,
                text=time_str,
                font=ctk.CTkFont(size=12),
                text_color="#888888"
            )
            time_label.pack(side="left", padx=10)

            edit_hint = ctk.CTkLabel(
                header,
                text="click to edit",
                font=ctk.CTkFont(size=10),
                text_color="#555555"
            )
            edit_hint.pack(side="right")

            # Text content
            text_label = ctk.CTkLabel(
                card,
                text=seg['text'],
                font=ctk.CTkFont(size=13),
                wraplength=800,
                justify="left",
                anchor="w"
            )
            text_label.pack(fill="x", padx=10, pady=(2, 10))

            # Make entire card clickable
            for widget in [card, header, speaker_label, time_label, text_label, edit_hint]:
                widget.bind("<Button-1>", lambda e, idx=i: self._edit_segment(idx))
                widget.bind("<Enter>", lambda e, c=card: c.configure(fg_color="#404040"))
                widget.bind("<Leave>", lambda e, c=card, clr=color: c.configure(fg_color=clr))

            # Add insert button after this segment
            insert_btn = ctk.CTkButton(
                self.list_frame,
                text="+ Insert segment here",
                command=lambda idx=i: self._insert_segment(after_index=idx),
                width=200,
                height=28,
                fg_color="#2a5a2a",
                hover_color="#3a7a3a",
                font=ctk.CTkFont(size=11)
            )
            insert_btn.pack(pady=5)

    def _insert_segment(self, after_index):
        """Insert a new segment after the specified index"""
        # Get all unique speakers
        speakers = list(set(seg['speaker'] for seg in self.segments))
        speakers.sort()

        # Add some default options
        for default in ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 4", "Speaker 5",
                       "Interviewer", "Participant", "Researcher"]:
            if default not in speakers:
                speakers.append(default)

        dialog = InsertSegmentDialog(self, speakers, after_index)
        self.wait_window(dialog)

        if dialog.result:
            new_segment = dialog.result

            # Calculate appropriate timestamps based on position
            if after_index == -1:
                # Insert at the beginning
                if self.segments:
                    new_segment['start'] = max(0, self.segments[0]['start'] - 5.0)
                    new_segment['end'] = self.segments[0]['start']
                else:
                    new_segment['start'] = 0.0
                    new_segment['end'] = 5.0
                insert_position = 0
            elif after_index >= len(self.segments) - 1:
                # Insert at the end
                prev_seg = self.segments[after_index]
                new_segment['start'] = prev_seg['end']
                new_segment['end'] = prev_seg['end'] + 5.0
                insert_position = after_index + 1
            else:
                # Insert in the middle
                prev_seg = self.segments[after_index]
                next_seg = self.segments[after_index + 1]
                new_segment['start'] = prev_seg['end']
                new_segment['end'] = next_seg['start']
                insert_position = after_index + 1

            # Insert the new segment
            self.segments.insert(insert_position, new_segment)
            self._render_segments()
            self.status_label.configure(text=f"New segment inserted at position #{insert_position + 1}", text_color="#7de191")
            self.on_save(self.segments)

    def _edit_segment(self, index):
        """Open segment editor dialog"""
        if index >= len(self.segments):
            return

        # Get all unique speakers
        speakers = list(set(seg['speaker'] for seg in self.segments))
        speakers.sort()

        # Add some default options
        for default in ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 4", "Speaker 5",
                       "Interviewer", "Participant", "Researcher"]:
            if default not in speakers:
                speakers.append(default)

        dialog = SegmentEditorDialog(
            self,
            self.segments[index],
            index,
            speakers
        )
        self.wait_window(dialog)

        if dialog.result:
            action, data = dialog.result

            if action == 'save':
                self.segments[index] = data
                self._render_segments()
                self.status_label.configure(text=f"Segment #{index + 1} updated", text_color="#7de191")
                self.on_save(self.segments)

            elif action == 'delete':
                del self.segments[index]
                self._render_segments()
                self.status_label.configure(text=f"Segment deleted", text_color="#7de191")
                self.on_save(self.segments)

    def _bulk_edit(self):
        speakers = sorted(set(seg['speaker'] for seg in self.segments))
        dialog = BulkSpeakerDialog(self, speakers)
        self.wait_window(dialog)
        
        if not dialog.result:
            return
        
        action, data = dialog.result
        if action == 'rename':
            for seg in self.segments:
                if seg['speaker'] in data:
                    seg['speaker'] = data[seg['speaker']]
            self._render_segments()
            self.status_label.configure(text="Speaker names updated for this transcript.", text_color="#7de191")
            self.on_save(self.segments)
        elif action == 'swap':
            speaker_a, speaker_b = data
            for seg in self.segments:
                if seg['speaker'] == speaker_a:
                    seg['speaker'] = speaker_b
                elif seg['speaker'] == speaker_b:
                    seg['speaker'] = speaker_a
            self._render_segments()
            self.status_label.configure(text=f"Swapped {speaker_a} ↔ {speaker_b}.", text_color="#7de191")
            self.on_save(self.segments)
class TranscriptionApp(ctk.CTk):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        
        # Window setup
        self.title("G4G Research Transcription Tool")
        self.geometry("1200x850")
        self.minsize(1000, 750)
        
        # Theme configuration
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # State variables
        self.current_file = None
        self.transcript_segments = []
        self.processing = False
        self.engine = None
        self.message_queue = queue.Queue()
        self.selected_segment_index = None
        
        # Load saved configuration
        self.config = load_config()
        
        # Build UI
        self._create_ui()
        
        # Start message queue processor
        self.after(100, self._process_queue)
        
        # Check for HF token
        if not self.config.get('hf_token'):
            self.after(500, self._prompt_for_token)
    
    def _create_ui(self):
        """Build the user interface"""
        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        
        # Header
        self._create_header()
        
        # Controls
        self._create_controls()
        
        # Main content area
        self._create_content()
        
        # Status bar
        self._create_status_bar()
    
    def _create_header(self):
        """Create header section"""
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        header.grid_columnconfigure(1, weight=1)
        
        # Title
        title_frame = ctk.CTkFrame(header, fg_color="transparent")
        title_frame.grid(row=0, column=0, sticky="w")
        
        title = ctk.CTkLabel(
            title_frame,
            text="G4G Research Transcription Tool",
            font=ctk.CTkFont(size=28, weight="bold")
        )
        title.pack(anchor="w")
        
        subtitle = ctk.CTkLabel(
            title_frame,
            text="Local Speech-to-Text with Speaker Diarization",
            font=ctk.CTkFont(size=14),
            text_color="gray"
        )
        subtitle.pack(anchor="w")
        
        # GPU indicator
        gpu_frame = ctk.CTkFrame(header, fg_color="#1a472a" if DEVICE == "cuda" else "#4a3728", corner_radius=8)
        gpu_frame.grid(row=0, column=1, sticky="e", padx=10)
        
        gpu_icon = "🟢" if DEVICE == "cuda" else "🟡"
        gpu_text = f"{gpu_icon}  GPU Accelerated" if DEVICE == "cuda" else f"{gpu_icon}  CPU Mode"
        
        gpu_label = ctk.CTkLabel(
            gpu_frame,
            text=gpu_text,
            font=ctk.CTkFont(size=13, weight="bold"),
            padx=12,
            pady=6
        )
        gpu_label.pack()
    
    def _create_controls(self):
        """Create control panel"""
        controls = ctk.CTkFrame(self)
        controls.grid(row=1, column=0, sticky="ew", padx=20, pady=10)
        controls.grid_columnconfigure(2, weight=1)
        
        # File selection
        file_frame = ctk.CTkFrame(controls, fg_color="transparent")
        file_frame.grid(row=0, column=0, sticky="w", padx=10, pady=10)
        
        self.select_btn = ctk.CTkButton(
            file_frame,
            text="📁  Select File",
            command=self._select_file,
            width=140,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.select_btn.pack(side="left", padx=(0, 10))
        
        self.file_label = ctk.CTkLabel(
            file_frame,
            text="No file selected",
            font=ctk.CTkFont(size=13),
            text_color="gray"
        )
        self.file_label.pack(side="left")
        
        # Options
        options_frame = ctk.CTkFrame(controls, fg_color="transparent")
        options_frame.grid(row=0, column=1, padx=20)
        
        # Model selection
        model_label = ctk.CTkLabel(options_frame, text="Model:", font=ctk.CTkFont(size=13))
        model_label.grid(row=0, column=0, padx=(0, 5))
        
        self.model_var = ctk.StringVar(value=self.config.get('model', 'large'))
        self.model_menu = ctk.CTkOptionMenu(
            options_frame,
            variable=self.model_var,
            values=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
            width=110
        )
        self.model_menu.grid(row=0, column=1, padx=(0, 20))
        
        # Speaker count
        speaker_label = ctk.CTkLabel(options_frame, text="Speakers:", font=ctk.CTkFont(size=13))
        speaker_label.grid(row=0, column=2, padx=(0, 5))
        
        self.speaker_var = ctk.StringVar(value="2")
        self.speaker_menu = ctk.CTkOptionMenu(
            options_frame,
            variable=self.speaker_var,
            values=["Auto", "2", "3", "4", "5"],
            width=80
        )
        self.speaker_menu.grid(row=0, column=3)
        
        # Action buttons
        action_frame = ctk.CTkFrame(controls, fg_color="transparent")
        action_frame.grid(row=0, column=2, sticky="e", padx=10)
        
        self.batch_btn = ctk.CTkButton(
            action_frame,
            text="📚  Batch Process",
            command=self._open_batch_process,
            width=150,
            height=40,
            font=ctk.CTkFont(size=14)
        )
        self.batch_btn.pack(side="left", padx=5)
        
        self.transcribe_btn = ctk.CTkButton(
            action_frame,
            text="▶  Transcribe",
            command=self._start_transcription,
            width=140,
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#2d5a27",
            hover_color="#3d7a37"
        )
        self.transcribe_btn.pack(side="left", padx=5)
        
        self.edit_btn = ctk.CTkButton(
            action_frame,
            text="✏️  Edit Speakers",
            command=self._open_bulk_edit,
            width=130,
            height=40,
            font=ctk.CTkFont(size=14),
            state="disabled"
        )
        self.edit_btn.pack(side="left", padx=5)
        
        self.export_btn = ctk.CTkButton(
            action_frame,
            text="💾  Export",
            command=self._export_transcript,
            width=100,
            height=40,
            font=ctk.CTkFont(size=14),
            state="disabled"
        )
        self.export_btn.pack(side="left", padx=5)
        
        self.settings_btn = ctk.CTkButton(
            action_frame,
            text="⚙",
            command=self._open_settings,
            width=40,
            height=40,
            font=ctk.CTkFont(size=16)
        )
        self.settings_btn.pack(side="left", padx=5)
    
    def _create_content(self):
        """Create main content area with editable segments"""
        content = ctk.CTkFrame(self)
        content.grid(row=2, column=0, sticky="nsew", padx=20, pady=10)
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(1, weight=1)
        
        # Instructions bar
        self.instruction_label = ctk.CTkLabel(
            content,
            text="💡 After transcription, click any segment to edit, or use '+ Insert' buttons to add new segments",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.instruction_label.grid(row=0, column=0, sticky="w", padx=10, pady=(10, 5))
        
        # Scrollable frame for segments
        self.segments_frame = ctk.CTkScrollableFrame(content)
        self.segments_frame.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        self.segments_frame.grid_columnconfigure(0, weight=1)
        
        # Welcome message
        self._show_welcome_message()
    
    def _create_status_bar(self):
        """Create status bar"""
        status = ctk.CTkFrame(self, height=50)
        status.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 10))
        status.grid_columnconfigure(1, weight=1)
        
        # Progress bar
        self.progress = ctk.CTkProgressBar(status, width=300, height=12)
        self.progress.grid(row=0, column=0, padx=10, pady=10)
        self.progress.set(0)
        
        # Status text
        self.status_label = ctk.CTkLabel(
            status,
            text="Ready",
            font=ctk.CTkFont(size=12)
        )
        self.status_label.grid(row=0, column=1, sticky="w", padx=10)
        
        # Info
        info_label = ctk.CTkLabel(
            status,
            text="UGA Educational Technology • Gaming4Good Research",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        info_label.grid(row=0, column=2, sticky="e", padx=10)
    
    def _show_welcome_message(self):
        """Display welcome message"""
        # Clear existing content
        for widget in self.segments_frame.winfo_children():
            widget.destroy()
        
        welcome_frame = ctk.CTkFrame(self.segments_frame, fg_color="transparent")
        welcome_frame.pack(fill="both", expand=True, pady=50)
        
        welcome_text = """
        Welcome to the G4G Research Transcription Tool
        
        GETTING STARTED:
        
        1. Click "Select File" to choose an audio or video file
           Supported: MP4, WAV, MP3, M4A, AVI, MOV
        
        2. Select the Whisper model (large-v3 recommended for research)
        
        3. Set the exact number of speakers for best accuracy
        
        4. Click "Transcribe" to begin processing
        
        5. After transcription, click any segment to edit speaker labels
        
        6. Use "Edit Speakers" for bulk renaming or swapping
        
        7. Export your corrected transcript
        
        
        All processing happens locally - no data leaves your machine.
        """
        
        label = ctk.CTkLabel(
            welcome_frame,
            text=welcome_text,
            font=ctk.CTkFont(family="Consolas", size=13),
            justify="left"
        )
        label.pack()
    
    def _prompt_for_token(self):
        """Prompt user for Hugging Face token"""
        dialog = TokenDialog(self)
        self.wait_window(dialog)
        
        if dialog.token:
            self.config['hf_token'] = dialog.token
            save_config(self.config)
            self._update_status("Hugging Face token saved", 0)
    
    def _select_file(self):
        """Open file selection dialog"""
        filetypes = [
            ("Media files", "*.mp4 *.wav *.mp3 *.m4a *.avi *.mov"),
            ("Video files", "*.mp4 *.avi *.mov"),
            ("Audio files", "*.wav *.mp3 *.m4a"),
            ("All files", "*.*")
        ]
        
        filepath = filedialog.askopenfilename(
            title="Select Audio/Video File",
            filetypes=filetypes
        )
        
        if filepath:
            self.current_file = filepath
            filename = Path(filepath).name
            if len(filename) > 50:
                filename = filename[:47] + "..."
            self.file_label.configure(text=filename, text_color="white")
            self._update_status(f"Selected: {filename}", 0)
    
    def _start_transcription(self):
        """Begin transcription process"""
        if not self.current_file:
            messagebox.showwarning("No File", "Please select an audio or video file first.")
            return
        
        if not self.config.get('hf_token'):
            self._prompt_for_token()
            if not self.config.get('hf_token'):
                return
        
        if self.processing:
            return
        
        self.processing = True
        self.transcribe_btn.configure(state="disabled", text="Processing...")
        self.select_btn.configure(state="disabled")
        self.export_btn.configure(state="disabled")
        self.edit_btn.configure(state="disabled")
        
        # Clear segments
        for widget in self.segments_frame.winfo_children():
            widget.destroy()
        
        loading_label = ctk.CTkLabel(
            self.segments_frame,
            text="\n\n    Initializing transcription engine...\n",
            font=ctk.CTkFont(size=14)
        )
        loading_label.pack()
        
        # Get settings
        model_size = self.model_var.get()
        speaker_count = self.speaker_var.get()
        num_speakers = None if speaker_count == "Auto" else int(speaker_count)
        
        # Save model preference
        self.config['model'] = model_size
        save_config(self.config)
        
        # Start transcription in background thread
        thread = threading.Thread(
            target=self._transcription_worker,
            args=(self.current_file, model_size, num_speakers)
        )
        thread.daemon = True
        thread.start()
    
    def _transcription_worker(self, filepath, model_size, num_speakers):
        """Background worker for transcription"""
        try:
            # Initialize engine
            self.engine = TranscriptionEngine(
                hf_token=self.config['hf_token'],
                model_size=model_size,
                progress_callback=lambda msg, pct: self.message_queue.put(('progress', msg, pct))
            )
            
            # Load models
            self.engine.load_models()
            
            # Run transcription
            segments = self.engine.transcribe(filepath, num_speakers)
            
            # Send results to main thread
            self.message_queue.put(('complete', segments, None))
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.message_queue.put(('error', str(e), None))
    
    def _process_queue(self):
        """Process messages from background thread"""
        try:
            while True:
                msg_type, data, extra = self.message_queue.get_nowait()
                
                if msg_type == 'progress':
                    self._update_status(data, extra / 100)
                    
                elif msg_type == 'complete':
                    self.transcript_segments = data
                    self._display_segments()
                    self._update_status("Transcription complete! Click any segment to edit.", 1.0)
                    self.processing = False
                    self.transcribe_btn.configure(state="normal", text="▶  Transcribe")
                    self.select_btn.configure(state="normal")
                    self.export_btn.configure(state="normal")
                    self.edit_btn.configure(state="normal")
                    
                elif msg_type == 'error':
                    messagebox.showerror("Error", f"Transcription failed:\n\n{data}")
                    self._update_status("Error occurred", 0)
                    self.processing = False
                    self.transcribe_btn.configure(state="normal", text="▶  Transcribe")
                    self.select_btn.configure(state="normal")
                    self._show_welcome_message()
                    
        except queue.Empty:
            pass
        
        self.after(100, self._process_queue)
    
    def _update_status(self, message, progress):
        """Update status bar"""
        self.status_label.configure(text=message)
        self.progress.set(progress)
    
    def _display_segments(self):
        """Display transcript segments as clickable cards with insert buttons"""
        # Clear existing content
        for widget in self.segments_frame.winfo_children():
            widget.destroy()

        if not self.transcript_segments:
            return

        # Add insert button at the beginning
        insert_btn_top = ctk.CTkButton(
            self.segments_frame,
            text="+ Insert segment here",
            command=lambda: self._insert_segment(after_index=-1),
            width=200,
            height=28,
            fg_color="#2a5a2a",
            hover_color="#3a7a3a",
            font=ctk.CTkFont(size=11)
        )
        insert_btn_top.pack(pady=5)

        # Speaker colors for visual distinction
        speaker_colors = {
            "Speaker 1": "#1e3a5f",
            "Speaker 2": "#3d1f1f",
            "Speaker 3": "#1f3d1f",
            "Speaker 4": "#3d3d1f",
            "Speaker 5": "#2d1f3d",
        }
        default_color = "#2d2d2d"

        for i, seg in enumerate(self.transcript_segments):
            # Get color for speaker
            color = speaker_colors.get(seg['speaker'], default_color)

            # Create segment card
            card = ctk.CTkFrame(self.segments_frame, fg_color=color, corner_radius=8)
            card.pack(fill="x", pady=4, padx=5)
            card.grid_columnconfigure(1, weight=1)

            # Timestamp
            time_str = str(timedelta(seconds=int(seg['start']))).zfill(8)

            # Header with speaker and time
            header = ctk.CTkFrame(card, fg_color="transparent")
            header.pack(fill="x", padx=10, pady=(8, 2))

            speaker_label = ctk.CTkLabel(
                header,
                text=f"[{seg['speaker']}]",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color="#7eb8ff"
            )
            speaker_label.pack(side="left")

            time_label = ctk.CTkLabel(
                header,
                text=time_str,
                font=ctk.CTkFont(size=12),
                text_color="#888888"
            )
            time_label.pack(side="left", padx=10)

            edit_hint = ctk.CTkLabel(
                header,
                text="click to edit",
                font=ctk.CTkFont(size=10),
                text_color="#555555"
            )
            edit_hint.pack(side="right")

            # Text content
            text_label = ctk.CTkLabel(
                card,
                text=seg['text'],
                font=ctk.CTkFont(size=13),
                wraplength=900,
                justify="left",
                anchor="w"
            )
            text_label.pack(fill="x", padx=10, pady=(2, 10))

            # Make entire card clickable
            for widget in [card, header, speaker_label, time_label, text_label, edit_hint]:
                widget.bind("<Button-1>", lambda e, idx=i: self._edit_segment(idx))
                widget.bind("<Enter>", lambda e, c=card: c.configure(fg_color="#404040"))
                widget.bind("<Leave>", lambda e, c=card, clr=color: c.configure(fg_color=clr))

            # Add insert button after this segment
            insert_btn = ctk.CTkButton(
                self.segments_frame,
                text="+ Insert segment here",
                command=lambda idx=i: self._insert_segment(after_index=idx),
                width=200,
                height=28,
                fg_color="#2a5a2a",
                hover_color="#3a7a3a",
                font=ctk.CTkFont(size=11)
            )
            insert_btn.pack(pady=5)
    
    def _insert_segment(self, after_index):
        """Insert a new segment after the specified index"""
        # Get all unique speakers
        speakers = list(set(seg['speaker'] for seg in self.transcript_segments))
        speakers.sort()

        # Add some default options
        for default in ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 4", "Speaker 5",
                       "Interviewer", "Participant", "Researcher"]:
            if default not in speakers:
                speakers.append(default)

        dialog = InsertSegmentDialog(self, speakers, after_index)
        self.wait_window(dialog)

        if dialog.result:
            new_segment = dialog.result

            # Calculate appropriate timestamps based on position
            if after_index == -1:
                # Insert at the beginning
                if self.transcript_segments:
                    new_segment['start'] = max(0, self.transcript_segments[0]['start'] - 5.0)
                    new_segment['end'] = self.transcript_segments[0]['start']
                else:
                    new_segment['start'] = 0.0
                    new_segment['end'] = 5.0
                insert_position = 0
            elif after_index >= len(self.transcript_segments) - 1:
                # Insert at the end
                prev_seg = self.transcript_segments[after_index]
                new_segment['start'] = prev_seg['end']
                new_segment['end'] = prev_seg['end'] + 5.0
                insert_position = after_index + 1
            else:
                # Insert in the middle
                prev_seg = self.transcript_segments[after_index]
                next_seg = self.transcript_segments[after_index + 1]
                new_segment['start'] = prev_seg['end']
                new_segment['end'] = next_seg['start']
                insert_position = after_index + 1

            # Insert the new segment
            self.transcript_segments.insert(insert_position, new_segment)
            self._display_segments()
            self._update_status(f"New segment inserted at position #{insert_position + 1}", 1.0)

    def _edit_segment(self, index):
        """Open segment editor dialog"""
        if index >= len(self.transcript_segments):
            return

        # Get all unique speakers
        speakers = list(set(seg['speaker'] for seg in self.transcript_segments))
        speakers.sort()

        # Add some default options
        for default in ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 4", "Speaker 5",
                       "Interviewer", "Participant", "Researcher"]:
            if default not in speakers:
                speakers.append(default)

        dialog = SegmentEditorDialog(
            self,
            self.transcript_segments[index],
            index,
            speakers
        )
        self.wait_window(dialog)

        if dialog.result:
            action, data = dialog.result

            if action == 'save':
                self.transcript_segments[index] = data
                self._display_segments()
                self._update_status(f"Segment #{index + 1} updated", 1.0)

            elif action == 'delete':
                del self.transcript_segments[index]
                self._display_segments()
                self._update_status(f"Segment deleted", 1.0)
    
    def _open_bulk_edit(self):
        """Open bulk speaker edit dialog"""
        if not self.transcript_segments:
            messagebox.showwarning("No Transcript", "No transcript available to edit.")
            return
        
        # Get unique speakers
        speakers = list(set(seg['speaker'] for seg in self.transcript_segments))
        speakers.sort()
        
        dialog = BulkSpeakerDialog(self, speakers)
        self.wait_window(dialog)
        
        if dialog.result:
            action, data = dialog.result
            
            if action == 'rename':
                # Apply renames
                for seg in self.transcript_segments:
                    if seg['speaker'] in data:
                        seg['speaker'] = data[seg['speaker']]
                self._display_segments()
                self._update_status("Speaker names updated", 1.0)
                messagebox.showinfo("Speakers Updated", "Speaker names were updated successfully.")
                
            elif action == 'swap':
                speaker_a, speaker_b = data
                # Swap speakers
                for seg in self.transcript_segments:
                    if seg['speaker'] == speaker_a:
                        seg['speaker'] = speaker_b
                    elif seg['speaker'] == speaker_b:
                        seg['speaker'] = speaker_a
                self._display_segments()
                self._update_status(f"Swapped {speaker_a} ↔ {speaker_b}", 1.0)

    def _open_batch_process(self):
        """Open batch processing window"""
        if hasattr(self, "batch_window") and self.batch_window.winfo_exists():
            self.batch_window.focus()
            return
        self.batch_window = BatchProcessWindow(self)
    
    def _export_transcript(self):
        """Export transcript to file"""
        if not self.transcript_segments:
            messagebox.showwarning("No Transcript", "No transcript available to export.")
            return
        
        # Get output format
        dialog = ExportDialog(self)
        self.wait_window(dialog)
        
        if not dialog.format:
            return
        
        # Get save path
        default_name = Path(self.current_file).stem + "_transcript"
        filepath = None
        
        if dialog.format == "txt":
            filepath = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Text files", "*.txt")],
                initialfile=default_name
            )
            if filepath:
                self._export_txt(filepath)
                
        elif dialog.format == "docx":
            filepath = filedialog.asksaveasfilename(
                defaultextension=".docx",
                filetypes=[("Word documents", "*.docx")],
                initialfile=default_name
            )
            if filepath:
                self._export_docx(filepath)
                
        elif dialog.format == "json":
            filepath = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON files", "*.json")],
                initialfile=default_name
            )
            if filepath:
                self._export_json(filepath)
        
        if filepath:
            self._update_status(f"Exported to {Path(filepath).name}", 1.0)
            messagebox.showinfo("Export Complete", f"Transcript saved to:\n{filepath}")
    
    def _export_txt(self, filepath):
        """Export as plain text"""
        export_segments_to_txt(filepath, self.transcript_segments, self.current_file)
    
    def _export_docx(self, filepath):
        """Export as Word document"""
        export_segments_to_docx(filepath, self.transcript_segments, self.current_file)
    
    def _export_json(self, filepath):
        """Export as JSON for further processing"""
        export_segments_to_json(filepath, self.transcript_segments, self.current_file)
    
    def _open_settings(self):
        """Open settings dialog"""
        dialog = SettingsDialog(self, self.config)
        self.wait_window(dialog)
        
        if dialog.updated:
            self.config = dialog.config
            save_config(self.config)


class TokenDialog(ctk.CTkToplevel):
    """Dialog for entering Hugging Face token"""
    
    def __init__(self, parent):
        super().__init__(parent)
        
        self.title("Hugging Face Token Required")
        self.geometry("550x380")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        
        self.token = None
        
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 550) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 380) // 2
        self.geometry(f"+{x}+{y}")
        
        self._create_ui()
    
    def _create_ui(self):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=30, pady=30)
        
        title = ctk.CTkLabel(
            frame,
            text="🔐  Hugging Face Token Required",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        title.pack(pady=(0, 20))
        
        info = ctk.CTkLabel(
            frame,
            text="Speaker diarization requires a Hugging Face access token.\n\n"
                 "To get your token:\n"
                 "1. Go to huggingface.co/settings/tokens\n"
                 "2. Create a new token with 'Read' access\n"
                 "3. Accept the pyannote model licenses\n"
                 "4. Paste your token below",
            font=ctk.CTkFont(size=13),
            justify="left"
        )
        info.pack(pady=(0, 20))
        
        self.token_entry = ctk.CTkEntry(
            frame,
            width=400,
            height=40,
            placeholder_text="hf_xxxxxxxxxxxxxxxxxxxx",
            show="•"
        )
        self.token_entry.pack(pady=(0, 10))
        
        self.show_var = ctk.BooleanVar(value=False)
        show_check = ctk.CTkCheckBox(
            frame,
            text="Show token",
            variable=self.show_var,
            command=self._toggle_show
        )
        show_check.pack(pady=(0, 20))
        
        btn_frame = ctk.CTkFrame(frame, fg_color="transparent")
        btn_frame.pack()
        
        save_btn = ctk.CTkButton(btn_frame, text="Save Token", command=self._save, width=120)
        save_btn.pack(side="left", padx=10)
        
        cancel_btn = ctk.CTkButton(btn_frame, text="Cancel", command=self.destroy, width=100, fg_color="gray")
        cancel_btn.pack(side="left", padx=10)
    
    def _toggle_show(self):
        self.token_entry.configure(show="" if self.show_var.get() else "•")
    
    def _save(self):
        token = self.token_entry.get().strip()
        if token and token.startswith("hf_"):
            self.token = token
            self.destroy()
        else:
            messagebox.showwarning("Invalid Token", "Please enter a valid Hugging Face token (starts with 'hf_')")


class ExportDialog(ctk.CTkToplevel):
    """Dialog for selecting export format"""
    
    def __init__(self, parent):
        super().__init__(parent)
        
        self.title("Export Transcript")
        self.geometry("400x280")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        
        self.format = None
        
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 400) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 280) // 2
        self.geometry(f"+{x}+{y}")
        
        self._create_ui()
    
    def _create_ui(self):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=30, pady=30)
        
        title = ctk.CTkLabel(frame, text="Select Export Format", font=ctk.CTkFont(size=18, weight="bold"))
        title.pack(pady=(0, 25))
        
        ctk.CTkButton(frame, text="📄  Plain Text (.txt)", command=lambda: self._select("txt"), width=200, height=45).pack(pady=8)
        ctk.CTkButton(frame, text="📝  Word Document (.docx)", command=lambda: self._select("docx"), width=200, height=45).pack(pady=8)
        ctk.CTkButton(frame, text="{ }  JSON Data (.json)", command=lambda: self._select("json"), width=200, height=45).pack(pady=8)
    
    def _select(self, fmt):
        self.format = fmt
        self.destroy()


class SettingsDialog(ctk.CTkToplevel):
    """Settings dialog"""
    
    def __init__(self, parent, config):
        super().__init__(parent)
        
        self.title("Settings")
        self.geometry("450x300")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        
        self.config = config.copy()
        self.updated = False
        
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 450) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 300) // 2
        self.geometry(f"+{x}+{y}")
        
        self._create_ui()
    
    def _create_ui(self):
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=30, pady=30)
        
        title = ctk.CTkLabel(frame, text="⚙  Settings", font=ctk.CTkFont(size=20, weight="bold"))
        title.pack(pady=(0, 25))
        
        # Token section
        token_frame = ctk.CTkFrame(frame, fg_color="transparent")
        token_frame.pack(fill="x", pady=10)
        
        ctk.CTkLabel(token_frame, text="Hugging Face Token:", font=ctk.CTkFont(size=13)).pack(anchor="w")
        
        token_display = self.config.get('hf_token', '')
        if token_display:
            token_display = token_display[:10] + "..." + token_display[-4:]
        
        ctk.CTkLabel(token_frame, text=token_display or "Not set", font=ctk.CTkFont(size=12), text_color="gray").pack(anchor="w")
        
        ctk.CTkButton(token_frame, text="Change Token", command=self._change_token, width=120, height=30).pack(anchor="w", pady=(10, 0))
        
        ctk.CTkButton(frame, text="Reset All Settings", command=self._clear_config, width=150, fg_color="#8b0000", hover_color="#a52a2a").pack(pady=30)
        ctk.CTkButton(frame, text="Close", command=self.destroy, width=100).pack()
    
    def _change_token(self):
        dialog = TokenDialog(self)
        self.wait_window(dialog)
        if dialog.token:
            self.config['hf_token'] = dialog.token
            self.updated = True
            self.destroy()
    
    def _clear_config(self):
        if messagebox.askyesno("Confirm Reset", "This will clear your saved token and settings. Continue?"):
            self.config = {}
            self.updated = True
            if CONFIG_PATH.exists():
                CONFIG_PATH.unlink()
            self.destroy()


if __name__ == "__main__":
    app = TranscriptionApp()
    app.mainloop()
