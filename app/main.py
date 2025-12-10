# import os
# import csv
# from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
# from sqlalchemy.orm import Session
# from .database import init_db, get_db, PatientInteraction
# from .sentiment_agent import analyze_sentiment
# from .reminder_agent import medication_reminder
# from .rag_agent import MedicalRAG
# from .speech_agent import transcribe_bytes_to_tempfile_and_local
# from .llm_agent import query_llm
# from .ingest_sample_data import create_sample

# app = FastAPI(title="Agentic AI Care Manager (Local models + Postgres)")

# # Initialize DB and sample data / RAG
# init_db()
# sample_csv = create_sample()
# rag = MedicalRAG(data_path=sample_csv)

# @app.get("/")
# def read_root():
#     return {"message": "Agentic AI Care Manager API is running!"}

# @app.post("/interact/")
# def interact(patient_name: str, message: str, db: Session = Depends(get_db)):
#     sentiment, urgent = analyze_sentiment(message)
#     retrieved = rag.retrieve(message, k=2)
#     context = "\n\n".join(retrieved) if retrieved else ""
#     prompt = (
#         f"Patient message: {message}\n\n"
#         f"Context (supporting notes):\n{context}\n\n"
#         f"Sentiment: {sentiment}\nUrgent: {urgent}\n\n"
#         "You are a concise, empathetic healthcare assistant. "
#         "Produce a short empathetic reply. If urgent is True, clearly instruct the patient to seek emergency care. "
#         "Do NOT provide a definitive diagnosis."
#     )
#     llm_reply = query_llm(prompt)
#     # guarantee emergency instruction if urgent and LLM didn't include it
#     if urgent and ("emergency" not in llm_reply.lower() and "seek" not in llm_reply.lower()):
#         llm_reply = "This appears urgent. Please seek emergency medical attention immediately."

#     # Save to DB
#     rec = PatientInteraction(
#         patient_name=patient_name,
#         message=message,
#         sentiment=sentiment,
#         urgent=urgent,
#         llm_reply=llm_reply
#     )
#     db.add(rec)
#     db.commit()
#     db.refresh(rec)

#     return {
#         "id": rec.id,
#         "patient_name": rec.patient_name,
#         "sentiment": rec.sentiment,
#         "urgent": rec.urgent,
#         "knowledge_support": retrieved,
#         "llm_reply": rec.llm_reply
#     }

# @app.get("/reminder/")
# def reminder(patient_name: str, med: str, time: str):
#     return {"reminder": medication_reminder(patient_name, med, time)}

# @app.post("/speech/")
# async def upload_audio(patient_name: str, file: UploadFile = File(...), db: Session = Depends(get_db)):
#     content = await file.read()
#     transcription = transcribe_bytes_to_tempfile_and_local(content, suffix=os.path.splitext(file.filename)[1] or ".wav")
#     if transcription.startswith("[LOCAL_WHISPER_NOT_AVAILABLE]"):
#         raise HTTPException(status_code=501, detail=transcription)

#     sentiment, urgent = analyze_sentiment(transcription)
#     retrieved = rag.retrieve(transcription, k=2)
#     context = "\n\n".join(retrieved) if retrieved else ""
#     prompt = (
#         f"Patient (audio transcript): {transcription}\n\n"
#         f"Context: {context}\n\n"
#         f"Sentiment: {sentiment}\nUrgent: {urgent}\n\n"
#         "You are a concise, empathetic healthcare assistant. Produce a short empathetic reply."
#     )
#     llm_reply = query_llm(prompt)
#     if urgent and ("emergency" not in llm_reply.lower() and "seek" not in llm_reply.lower()):
#         llm_reply = "This appears urgent. Please seek emergency medical attention immediately."

#     rec = PatientInteraction(
#         patient_name=patient_name,
#         message=transcription,
#         sentiment=sentiment,
#         urgent=urgent,
#         llm_reply=llm_reply
#     )
#     db.add(rec)
#     db.commit()
#     db.refresh(rec)

#     return {
#         "transcription": transcription,
#         "sentiment": sentiment,
#         "urgent": urgent,
#         "knowledge_support": retrieved,
#         "llm_reply": llm_reply
#     }



import os
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
from .database import init_db, get_db, PatientInteraction
from .sentiment_agent import analyze_sentiment
from .reminder_agent import medication_reminder
from .rag_agent import MedicalRAG
from .speech_agent import transcribe_bytes_to_tempfile_and_local
from .llm_agent import query_llm
from .ingest_sample_data import create_sample

app = FastAPI(title="Agentic AI Care Manager (Local models + Postgres)")

# Initialize DB and sample data
init_db()
sample_csv = create_sample()
rag = MedicalRAG(data_path=sample_csv)


@app.get("/")
def read_root():
    return {"message": "Agentic AI Care Manager API is running!"}


@app.post("/interact/")
def interact(patient_name: str, message: str, db: Session = Depends(get_db)):
    sentiment, urgent = analyze_sentiment(message)
    retrieved = rag.retrieve(message, k=2)
    context = "\n\n".join(retrieved) if retrieved else ""

    prompt = (
        f"Patient message: {message}\n\n"
        f"Context (supporting notes):\n{context}\n\n"
        f"Sentiment: {sentiment}\nUrgent: {urgent}\n\n"
        "You are a concise, empathetic healthcare assistant. "
        "Produce a short empathetic reply. If urgent is True, clearly instruct the patient to seek emergency care. "
        "Do NOT provide a definitive diagnosis."
    )
    llm_reply = query_llm(prompt)

    # Force emergency instruction if urgent
    if urgent and ("emergency" not in llm_reply.lower() and "seek" not in llm_reply.lower()):
        llm_reply = "This appears urgent. Please seek emergency medical attention immediately."

    # Save to DB
    rec = PatientInteraction(
        patient_name=patient_name,
        message=message,
        sentiment=sentiment,
        urgent=urgent,
        llm_reply=llm_reply,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    return {
        "id": rec.id,
        "patient_name": rec.patient_name,
        "sentiment": rec.sentiment,
        "urgent": rec.urgent,
        "knowledge_support": retrieved,
        "llm_reply": rec.llm_reply,
    }


@app.get("/reminder/")
def reminder(patient_name: str, med: str, time: str):
    return {"reminder": medication_reminder(patient_name, med, time)}


@app.post("/speech/")
async def upload_audio(patient_name: str, file: UploadFile = File(...), db: Session = Depends(get_db)):
    content = await file.read()
    transcription = transcribe_bytes_to_tempfile_and_local(
        content, suffix=os.path.splitext(file.filename)[1] or ".wav"
    )

    if transcription.startswith("[LOCAL_WHISPER_NOT_AVAILABLE]"):
        return {
            "error": transcription,
            "note": "You can still use /interact endpoint with text input. "
                    "To enable speech, install 'openai-whisper' and 'ffmpeg'."
        }

    if transcription.startswith("[TRANSCRIPTION_FAILED]"):
        raise HTTPException(status_code=500, detail=transcription)

    sentiment, urgent = analyze_sentiment(transcription)
    retrieved = rag.retrieve(transcription, k=2)
    context = "\n\n".join(retrieved) if retrieved else ""

    prompt = (
        f"Patient (audio transcript): {transcription}\n\n"
        f"Context: {context}\n\n"
        f"Sentiment: {sentiment}\nUrgent: {urgent}\n\n"
        "You are a concise, empathetic healthcare assistant. Produce a short empathetic reply."
    )
    llm_reply = query_llm(prompt)

    if urgent and ("emergency" not in llm_reply.lower() and "seek" not in llm_reply.lower()):
        llm_reply = "This appears urgent. Please seek emergency medical attention immediately."

    rec = PatientInteraction(
        patient_name=patient_name,
        message=transcription,
        sentiment=sentiment,
        urgent=urgent,
        llm_reply=llm_reply,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)

    return {
        "transcription": transcription,
        "sentiment": sentiment,
        "urgent": urgent,
        "knowledge_support": retrieved,
        "llm_reply": llm_reply,
    }
