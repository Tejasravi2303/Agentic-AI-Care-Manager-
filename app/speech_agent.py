import tempfile
import os

# Try importing Whisper
try:
    import whisper
    WHISPER_AVAILABLE = True
    whisper_model = whisper.load_model("small")  # You can switch to "base", "medium", or "large"
except Exception:
    WHISPER_AVAILABLE = False
    whisper_model = None


def transcribe_bytes_to_tempfile_and_local(file_bytes: bytes, suffix=".wav") -> str:
    """
    Save uploaded audio bytes to a temporary file and transcribe with local Whisper (if installed).
    If Whisper is not available, returns an error string.
    """
    if not WHISPER_AVAILABLE or whisper_model is None:
        return "[LOCAL_WHISPER_NOT_AVAILABLE] Install 'openai-whisper' and 'ffmpeg' to enable local transcription."

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        result = whisper_model.transcribe(tmp_path)
        return result.get("text", "").strip()
    except Exception as e:
        return f"[TRANSCRIPTION_FAILED] {e}"
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

