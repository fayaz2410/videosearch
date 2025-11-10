# import json
# import os
# import pyodbc
# import re
# import numpy as np
# from fastapi import FastAPI, Form, Request
# from fastapi.responses import HTMLResponse
# from fastapi.templating import Jinja2Templates
# from sentence_transformers import SentenceTransformer, util
# from nltk.corpus import stopwords
# import nltk
# import google.generativeai as genai

# # -------------------------------------------------
# # NLTK stopwords
# # -------------------------------------------------
# nltk.download("stopwords", quiet=True)
# STOPWORDS = set(stopwords.words("english"))

# # -------------------------------------------------
# # CONFIG
# # -------------------------------------------------
# AZURE_SQL_CONNECTION_STRING = (
#     "Driver={ODBC Driver 18 for SQL Server};"
#     "Server=tcp:videoprocessingserver.database.windows.net,1433;"
#     "Database=VideoProcessingDB;"
#     "Uid=sqladmin;"
#     "Pwd=Unnanu@2024;"
#     "Encrypt=yes;"
#     "TrustServerCertificate=no;"
#     "Connection Timeout=600;"
# )

# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCdrGRL5SPB5ZbFkkIaGy38A0SlRfYRZyk")
# genai.configure(api_key=GEMINI_API_KEY)
# gemini_model = genai.GenerativeModel('gemini-2.5-flash')

# embedder = SentenceTransformer("all-MiniLM-L6-v2")

# VIDEO_BASE_URL = "https://strorageaccount123.blob.core.windows.net/videosearch/"

# # -------------------------------------------------
# # FastAPI
# # -------------------------------------------------
# app = FastAPI()
# templates = Jinja2Templates(directory="templates")

# # -------------------------------------------------
# # HELPERS
# # -------------------------------------------------
# def translate_to_english(query: str) -> str:
#     try:
#         resp = gemini_model.generate_content(
#             f"Translate to English. If already English, return unchanged. Query: {query}"
#         )
#         return resp.text.strip()
#     except Exception as e:
#         print(f"Translation failed: {e}")
#         return query


# def preprocess_query(query: str) -> str:
#     query = query.lower()
#     query = re.sub(r"[^a-z0-9\s]", "", query)
#     tokens = query.split()
#     filtered = [w for w in tokens if w not in STOPWORDS]
#     return " ".join(filtered)


# def connect_to_azure_sql():
#     try:
#         return pyodbc.connect(AZURE_SQL_CONNECTION_STRING)
#     except pyodbc.Error as e:
#         print(f"Azure SQL connection error: {e}")
#         raise


# # -------------------------------------------------
# # RETRIEVAL
# # -------------------------------------------------
# def retrieve_relevant_rows(query: str, top_k: int = 3):
#     english = translate_to_english(query)
#     clean = preprocess_query(english)
#     print(f"Processed query: {clean}")

#     q_emb = embedder.encode(clean, convert_to_numpy=True).astype(np.float32)

#     conn = connect_to_azure_sql()
#     cur = conn.cursor()

#     sql = """
#     SELECT video_path, description, objects_srt, translated_transcript,
#            des_embeddings, audio_embeddings, srt_embeddings
#     FROM Videos
#     """
#     cur.execute(sql)
#     rows = cur.fetchall()

#     results = []
#     for row in rows:
#         video_data = {
#             "VideoPath": row.video_path,
#             "Description": row.description or "",
#             "SrtContentObjects": row.objects_srt or "",
#             "SrtContent": row.objects_srt or "",          # fallback if subtitles missing
#             "Transcript": row.translated_transcript or "",
#             "Diarization": ""                            # not present in table
#         }

#         embeddings = {
#             "description_embedding": json.loads(row.des_embeddings) if row.des_embeddings else [],
#             "transcript_embedding": json.loads(row.audio_embeddings) if row.audio_embeddings else [],
#             "srt_content_embedding": json.loads(row.srt_embeddings) if row.srt_embeddings else []
#         }

#         max_sim = 0.0
#         for field in embeddings:
#             if embeddings[field]:
#                 f_emb = np.array(embeddings[field], dtype=np.float32)
#                 sim = util.cos_sim(q_emb, f_emb)[0][0].item()
#                 max_sim = max(max_sim, sim)

#         results.append({"video_data": video_data, "relevance_score": max_sim})

#     # top-k
#     results = sorted(results, key=lambda x: x["relevance_score"], reverse=True)[:top_k]
#     cur.close()
#     conn.close()

#     return [r["video_data"] for r in results]


# # -------------------------------------------------
# # GEMINI RESPONSE
# # -------------------------------------------------
# def _call_gemini(prompt: str) -> str:
#     try:
#         resp = gemini_model.generate_content(prompt)
#         return resp.text.strip()
#     except Exception as e:
#         print(f"Gemini error: {e}")
#         return ""


# def generate_response(query: str, retrieved_data):
#     if not retrieved_data:
#         return {"answer": "No relevant data found.", "timestamp": "", "video_path": ""}

#     video_data_list = retrieved_data[:3]
#     video_data_json = json.dumps(video_data_list, ensure_ascii=False, indent=2)

#     # NOTE: Escaped all literal braces in the example JSON using {{ }}
#     prompt_template = """
# You are a Video Question Answering Assistant. You are provided with the top 3 most relevant videos' metadata based on semantic similarity to the query. Each video includes:
# - VideoPath (path to the video file)
# - Description (overall summary of the video content)
# - SrtContent (subtitles with timestamps)
# - SrtContentObjects (visual object detections with timestamps)
# - Transcript (spoken narration)
# - Diarization (speaker segments and timings)

# LANGUAGE REQUIREMENTS:
# - You are multilingual. Automatically detect the user's language from the question.
# - Respond in the same language as the user's question. If the metadata uses a different language, translate faithfully while preserving named entities.

# Your task is to select the SINGLE MOST RELEVANT video from the 3 provided, and answer the user's question using ONLY that video's metadata. Follow these guidelines:
# 1. Compare the 3 videos and choose the one where the query matches best (e.g., highest relevance to objects, dialogue, or events).
# 2. Prioritize extracting answers and timestamps from **SrtContentObjects** for questions about visible elements (objects, actions, people, etc.).
# 3. For questions about dialogue, narration, or spoken content, prioritize **SrtContent** and **Transcript**.
# 4. Include a precise timestamp from the selected video in the format HH:MM:SS,mmm.
# 5. Provide a concise explanation of the relevant content.
# 6. If no information is found in any video, return: "Answer not found in provided video data."
# 7. Ensure answers are factual, clear, and concise, avoiding assumptions.
# 8. Return ONLY the following JSON format (no extra text, no markdown, no ```json):
#    {{
#      "selected_video_path": "<VideoPath of the chosen video>",
#      "explanation": "<short explanation of the answer>",
#      "timestamp": "<HH:MM:SS,mmm from the selected video>"
#    }}

# Here is the list of top 3 video data:
# {video_data_json}

# User Question: {query}

# Return ONLY the JSON.
# """

#     prompt = prompt_template.format(video_data_json=video_data_json, query=query)
#     raw = _call_gemini(prompt)
#     print(f"Gemini raw output:\n{raw}")

#     try:
#         parsed = json.loads(raw)

#         selected_path = parsed.get("selected_video_path", "")
#         full_url = selected_path
#         if selected_path and not selected_path.startswith("http"):
#             full_url = VIDEO_BASE_URL + os.path.basename(selected_path)

#         normalized = {
#             "answer": parsed.get("explanation", "Answer not found in provided video data."),
#             "timestamp": parsed.get("timestamp", ""),
#             "video_path": full_url
#         }

#         if "not found" in normalized["answer"].lower():
#             normalized["answer"] = "Answer not found in provided video data."

#         return normalized

#     except json.JSONDecodeError as e:
#         print(f"JSON parse error: {e}\nRaw: {raw}")
#         fallback = retrieved_data[0].get("VideoPath", "")
#         fallback_url = VIDEO_BASE_URL + os.path.basename(fallback) if fallback else ""
#         return {"answer": "Error: Invalid response from model", "timestamp": "", "video_path": fallback_url}
#     except Exception as e:
#         print(f"Unexpected error: {e}")
#         return {"answer": "Error processing response", "timestamp": "", "video_path": ""}


# # -------------------------------------------------
# # ROUTES
# # -------------------------------------------------
# @app.get("/", response_class=HTMLResponse)
# async def get_form(request: Request):
#     return templates.TemplateResponse(
#         "index.html",
#         {"request": request, "query": "", "response": None, "video_url": None, "timestamp": ""}
#     )


# @app.post("/", response_class=HTMLResponse)
# async def submit_query(request: Request, query: str = Form(...)):
#     retrieved = retrieve_relevant_rows(query, top_k=3)
#     result = generate_response(query, retrieved)

#     video_url = result.get("video_path", "")
#     timestamp = result.get("timestamp", "")
#     if timestamp:
#         # keep only HH:MM:SS part for the #t= fragment
#         timestamp = re.sub(r"\s+", "", timestamp.split(",")[0])

#     return templates.TemplateResponse(
#         "index.html",
#         {
#             "request": request,
#             "query": query,
#             "response": json.dumps(result, indent=2, ensure_ascii=False),
#             "video_url": video_url,
#             "timestamp": timestamp
#         }
#     )


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)


# import json
# import os
# import pyodbc
# import re
# import numpy as np
# from fastapi import FastAPI, Form, Request
# from fastapi.responses import HTMLResponse
# from fastapi.templating import Jinja2Templates
# from sentence_transformers import SentenceTransformer, util
# from nltk.corpus import stopwords
# import nltk
# import google.generativeai as genai
# from typing import Dict, List, Optional

# # -------------------------------------------------
# # NLTK stopwords
# # -------------------------------------------------
# nltk.download("stopwords", quiet=True)
# STOPWORDS = set(stopwords.words("english"))

# # -------------------------------------------------
# # CONFIG
# # -------------------------------------------------
# AZURE_SQL_CONNECTION_STRING = (
#     "Driver={ODBC Driver 18 for SQL Server};"
#     "Server=tcp:videoprocessingserver.database.windows.net,1433;"
#     "Database=VideoProcessingDB;"
#     "Uid=sqladmin;"
#     "Pwd=Unnanu@2024;"
#     "Encrypt=yes;"
#     "TrustServerCertificate=no;"
#     "Connection Timeout=600;"
# )

# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCdrGRL5SPB5ZbFkkIaGy38A0SlRfYRZyk")
# genai.configure(api_key=GEMINI_API_KEY)
# gemini_model = genai.GenerativeModel('gemini-2.5-flash')

# embedder = SentenceTransformer("all-MiniLM-L6-v2")

# VIDEO_BASE_URL = "https://strorageaccount123.blob.core.windows.net/videosearch/"

# # -------------------------------------------------
# # FastAPI
# # -------------------------------------------------
# app = FastAPI()
# templates = Jinja2Templates(directory="templates")

# # In-memory chat history (per video path)
# chat_history: Dict[str, List[Dict]] = {}

# # -------------------------------------------------
# # HELPERS
# # -------------------------------------------------
# def translate_to_english(query: str) -> str:
#     try:
#         resp = gemini_model.generate_content(
#             f"Translate to English. If already English, return unchanged. Query: {query}"
#         )
#         return resp.text.strip()
#     except Exception as e:
#         print(f"Translation failed: {e}")
#         return query


# def preprocess_query(query: str) -> str:
#     query = query.lower()
#     query = re.sub(r"[^a-z0-9\s]", "", query)
#     tokens = query.split()
#     filtered = [w for w in tokens if w not in STOPWORDS]
#     return " ".join(filtered)


# def connect_to_azure_sql():
#     try:
#         return pyodbc.connect(AZURE_SQL_CONNECTION_STRING)
#     except pyodbc.Error as e:
#         print(f"Azure SQL connection error: {e}")
#         raise


# # -------------------------------------------------
# # RETRIEVAL
# # -------------------------------------------------
# def retrieve_relevant_rows(query: str, top_k: int = 3):
#     english = translate_to_english(query)
#     clean = preprocess_query(english)
#     print(f"Processed query: {clean}")

#     q_emb = embedder.encode(clean, convert_to_numpy=True).astype(np.float32)

#     conn = connect_to_azure_sql()
#     cur = conn.cursor()

#     sql = """
#     SELECT video_path, description, objects_srt, translated_transcript,
#            des_embeddings, audio_embeddings, srt_embeddings
#     FROM Videos
#     """
#     cur.execute(sql)
#     rows = cur.fetchall()

#     results = []
#     for row in rows:
#         video_data = {
#             "VideoPath": row.video_path,
#             "Description": row.description or "",
#             "SrtContentObjects": row.objects_srt or "",
#             "SrtContent": row.objects_srt or "",          # fallback if subtitles missing
#             "Transcript": row.translated_transcript or "",
#             "Diarization": ""                            # not present in table
#         }

#         embeddings = {
#             "description_embedding": json.loads(row.des_embeddings) if row.des_embeddings else [],
#             "transcript_embedding": json.loads(row.audio_embeddings) if row.audio_embeddings else [],
#             "srt_content_embedding": json.loads(row.srt_embeddings) if row.srt_embeddings else []
#         }

#         max_sim = 0.0
#         for field in embeddings:
#             if embeddings[field]:
#                 f_emb = np.array(embeddings[field], dtype=np.float32)
#                 sim = util.cos_sim(q_emb, f_emb)[0][0].item()
#                 max_sim = max(max_sim, sim)

#         results.append({"video_data": video_data, "relevance_score": max_sim})

#     # top-k
#     results = sorted(results, key=lambda x: x["relevance_score"], reverse=True)[:top_k]
#     cur.close()
#     conn.close()

#     return [r["video_data"] for r in results]


# # -------------------------------------------------
# # GEMINI RESPONSE (SEARCH)
# # -------------------------------------------------
# def _call_gemini(prompt: str) -> str:
#     try:
#         resp = gemini_model.generate_content(prompt)
#         return resp.text.strip()
#     except Exception as e:
#         print(f"Gemini error: {e}")
#         return ""


# def generate_response(query: str, retrieved_data):
#     if not retrieved_data:
#         return {"answer": "No relevant data found.", "timestamp": "", "video_path": ""}

#     video_data_list = retrieved_data[:3]
#     video_data_json = json.dumps(video_data_list, ensure_ascii=False, indent=2)

#     prompt_template = """
# You are a Video Question Answering Assistant. You are provided with the top 3 most relevant videos' metadata based on semantic similarity to the query. Each video includes:
# - VideoPath (path to the video file)
# - Description (overall summary of the video content)
# - SrtContent (subtitles with timestamps)
# - SrtContentObjects (visual object detections with timestamps)
# - Transcript (spoken narration)
# - Diarization (speaker segments and timings)

# LANGUAGE REQUIREMENTS:
# - You are multilingual. Automatically detect the user's language from the question.
# - Respond in the same language as the user's question. If the metadata uses a different language, translate faithfully while preserving named entities.

# Your task is to select the SINGLE MOST RELEVANT video from the 3 provided, and answer the user's question using ONLY that video's metadata. Follow these guidelines:
# 1. Compare the 3 videos and choose the one where the query matches best (e.g., highest relevance to objects, dialogue, or events).
# 2. Prioritize extracting answers and timestamps from **SrtContentObjects** for questions about visible elements (objects, actions, people, etc.).
# 3. For questions about dialogue, narration, or spoken content, prioritize **SrtContent** and **Transcript**.
# 4. Include a precise timestamp from the selected video in the format HH:MM:SS,mmm.
# 5. Provide a concise explanation of the relevant content.
# 6. If no information is found in any video, return: "Answer not found in provided video data."
# 7. Ensure answers are factual, clear, and concise, avoiding assumptions.
# 8. Return ONLY the following JSON format (no extra text, no markdown, no ```json):
#    {{
#      "selected_video_path": "<VideoPath of the chosen video>",
#      "explanation": "<short explanation of the answer>",
#      "timestamp": "<HH:MM:SS,mmm from the selected video>"
#    }}

# Here is the list of top 3 video data:
# {video_data_json}

# User Question: {query}

# Return ONLY the JSON.
# """

#     prompt = prompt_template.format(video_data_json=video_data_json, query=query)
#     raw = _call_gemini(prompt)
#     print(f"Gemini raw output:\n{raw}")

#     try:
#         parsed = json.loads(raw)

#         selected_path = parsed.get("selected_video_path", "")
#         full_url = selected_path
#         if selected_path and not selected_path.startswith("http"):
#             full_url = VIDEO_BASE_URL + os.path.basename(selected_path)

#         normalized = {
#             "answer": parsed.get("explanation", "Answer not found in provided video data."),
#             "timestamp": parsed.get("timestamp", ""),
#             "video_path": full_url
#         }

#         if "not found" in normalized["answer"].lower():
#             normalized["answer"] = "Answer not found in provided video data."

#         return normalized

#     except json.JSONDecodeError as e:
#         print(f"JSON parse error: {e}\nRaw: {raw}")
#         fallback = retrieved_data[0].get("VideoPath", "")
#         fallback_url = VIDEO_BASE_URL + os.path.basename(fallback) if fallback else ""
#         return {"answer": "Error: Invalid response from model", "timestamp": "", "video_path": fallback_url}
#     except Exception as e:
#         print(f"Unexpected error: {e}")
#         return {"answer": "Error processing response", "timestamp": "", "video_path": ""}


# # -------------------------------------------------
# # CHATBOT: Ask question about selected video
# # -------------------------------------------------
# def get_video_metadata_by_path(video_path: str) -> Optional[Dict]:
#     conn = connect_to_azure_sql()
#     cur = conn.cursor()
#     sql = """
#     SELECT video_path, description, objects_srt, translated_transcript
#     FROM Videos
#     WHERE video_path = ?
#     """
#     cur.execute(sql, video_path)
#     row = cur.fetchone()
#     cur.close()
#     conn.close()

#     if not row:
#         return None

#     return {
#         "VideoPath": row.video_path,
#         "Description": row.description or "",
#         "SrtContentObjects": row.objects_srt or "",
#         "SrtContent": row.objects_srt or "",
#         "Transcript": row.translated_transcript or "",
#         "Diarization": ""
#     }


# def chat_with_video(video_metadata: Dict, question: str) -> str:
#     video_json = json.dumps(video_metadata, ensure_ascii=False, indent=2)

#     prompt_template = """
# You are a Video Question Answering Assistant. You are provided with structured video metadata, including:
# - VideoPath (path to the video file)
# - Description (overall summary of the video content)
# - SrtContent (subtitles with timestamps)
# - SrtContentObjects (visual object detections with timestamps)
# - Transcript (spoken narration)
# - Diarization (speaker segments and timings)

# LANGUAGE REQUIREMENTS:
# - You are multilingual. Detect the user's language from the question and respond in the same language.
# - If the metadata is in another language, translate as needed while keeping named entities intact.

# Your task is to answer user questions about the video using only the provided metadata, following these guidelines:
# 1. Consult all data sources to identify the most relevant information for the question.
# 2. For questions about visible elements (objects, actions, people, etc.), prioritize **SrtContentObjects** and include timestamps (HH:MM:SS,mmm) if applicable.
# 3. For questions about dialogue or narration, prioritize **SrtContent** and **Transcript**.
# 4. For summarization or action items, generate concise summaries or lists based on the metadata.
# 5. If the requested information is not in the metadata, respond with: "Answer not found in provided video data."
# 6. Ensure answers are factual, clear, and concise, avoiding assumptions.
# 7. Return the response as plain text, including the answer and timestamp (if relevant) in a natural format (e.g., "The dog appears at 00:01:23,456 in the video.").

# Here is the video metadata:
# {video_json}

# User Question: {question}

# Answer:
# """

#     prompt = prompt_template.format(video_json=video_json, question=question)
#     response = _call_gemini(prompt)
#     return response.strip() if response else "No response from model."


# # -------------------------------------------------
# # ROUTES
# # -------------------------------------------------
# @app.get("/", response_class=HTMLResponse)
# async def get_form(request: Request):
#     return templates.TemplateResponse(
#         "index.html",
#         {
#             "request": request,
#             "query": "",
#             "response": None,
#             "video_url": None,
#             "timestamp": "",
#             "chat_mode": False,
#             "chat_history": [],
#             "selected_video": None
#         }
#     )


# @app.post("/", response_class=HTMLResponse)
# async def submit_query(request: Request, query: str = Form(...)):
#     retrieved = retrieve_relevant_rows(query, top_k=3)
#     result = generate_response(query, retrieved)

#     video_url = result.get("video_path", "")
#     timestamp = result.get("timestamp", "")
#     if timestamp:
#         timestamp = re.sub(r"\s+", "", timestamp.split(",")[0])

#     return templates.TemplateResponse(
#         "index.html",
#         {
#             "request": request,
#             "query": query,
#             "response": json.dumps(result, indent=2, ensure_ascii=False),
#             "video_url": video_url,
#             "timestamp": timestamp,
#             "chat_mode": False,
#             "chat_history": [],
#             "selected_video": None
#         }
#     )


# @app.post("/chat", response_class=HTMLResponse)
# async def start_chat(request: Request, video_path: str = Form(...)):
#     metadata = get_video_metadata_by_path(video_path)
#     if not metadata:
#         return "Video not found.", 404

#     full_url = VIDEO_BASE_URL + os.path.basename(video_path) if not video_path.startswith("http") else video_path
#     video_key = video_path

#     if video_key not in chat_history:
#         chat_history[video_key] = []

#     return templates.TemplateResponse(
#         "index.html",
#         {
#             "request": request,
#             "query": "",
#             "response": None,
#             "video_url": full_url,
#             "timestamp": "",
#             "chat_mode": True,
#             "chat_history": chat_history[video_key],
#             "selected_video": metadata,
#             "video_path": video_path
#         }
#     )


# @app.post("/ask", response_class=HTMLResponse)
# async def ask_question(
#     request: Request,
#     question: str = Form(...),
#     video_path: str = Form(...)
# ):
#     metadata = get_video_metadata_by_path(video_path)
#     if not metadata:
#         return "Video not found.", 404

#     full_url = VIDEO_BASE_URL + os.path.basename(video_path) if not video_path.startswith("http") else video_path
#     video_key = video_path

#     if video_key not in chat_history:
#         chat_history[video_key] = []

#     answer = chat_with_video(metadata, question)

#     chat_history[video_key].append({"question": question, "answer": answer})

#     return templates.TemplateResponse(
#         "index.html",
#         {
#             "request": request,
#             "query": "",
#             "response": None,
#             "video_url": full_url,
#             "timestamp": "",
#             "chat_mode": True,
#             "chat_history": chat_history[video_key],
#             "selected_video": metadata,
#             "video_path": video_path
#         }
#     )


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)


import json
import os
import pyodbc
import re
import numpy as np
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sentence_transformers import SentenceTransformer, util
from nltk.corpus import stopwords
import nltk
import google.generativeai as genai
from typing import Dict, List, Optional

# -------------------------------------------------
# NLTK stopwords
# -------------------------------------------------
nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
AZURE_SQL_CONNECTION_STRING = (
    "Driver={ODBC Driver 18 for SQL Server};"
    "Server=tcp:videoprocessingserver.database.windows.net,1433;"
    "Database=VideoProcessingDB;"
    "Uid=sqladmin;"
    "Pwd=Unnanu@2024;"
    "Encrypt=yes;"
    "TrustServerCertificate=no;"
    "Connection Timeout=600;"
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCdrGRL5SPB5ZbFkkIaGy38A0SlRfYRZyk")
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel('gemini-2.5-flash')

embedder = SentenceTransformer("all-MiniLM-L6-v2")

VIDEO_BASE_URL = "https://strorageaccount123.blob.core.windows.net/videosearch/"

# -------------------------------------------------
# FastAPI
# -------------------------------------------------
app = FastAPI()
templates = Jinja2Templates(directory="templates")

# In-memory chat history (per video path)
chat_history: Dict[str, List[Dict]] = {}

# -------------------------------------------------
# HELPERS
# -------------------------------------------------
def translate_to_english(query: str) -> str:
    try:
        resp = gemini_model.generate_content(
            f"Translate to English. If already English, return unchanged. Query: {query}"
        )
        return resp.text.strip()
    except Exception as e:
        print(f"Translation failed: {e}")
        return query


def preprocess_query(query: str) -> str:
    query = query.lower()
    query = re.sub(r"[^a-z0-9\s]", "", query)
    tokens = query.split()
    filtered = [w for w in tokens if w not in STOPWORDS]
    return " ".join(filtered)


def connect_to_azure_sql():
    try:
        return pyodbc.connect(AZURE_SQL_CONNECTION_STRING)
    except pyodbc.Error as e:
        print(f"Azure SQL connection error: {e}")
        raise


# -------------------------------------------------
# RETRIEVAL
# -------------------------------------------------
def retrieve_relevant_rows(query: str, top_k: int = 3):
    english = translate_to_english(query)
    clean = preprocess_query(english)
    print(f"Processed query: {clean}")

    q_emb = embedder.encode(clean, convert_to_numpy=True).astype(np.float32)

    conn = connect_to_azure_sql()
    cur = conn.cursor()

    sql = """
    SELECT video_path, description, objects_srt, translated_transcript,
           des_embeddings, audio_embeddings, srt_embeddings
    FROM Videos
    """
    cur.execute(sql)
    rows = cur.fetchall()

    results = []
    for row in rows:
        video_data = {
            "VideoPath": row.video_path,
            "Description": row.description or "",
            "SrtContentObjects": row.objects_srt or "",
            "SrtContent": row.objects_srt or "",
            "Transcript": row.translated_transcript or "",
            "Diarization": ""
        }

        embeddings = {
            "description_embedding": json.loads(row.des_embeddings) if row.des_embeddings else [],
            "transcript_embedding": json.loads(row.audio_embeddings) if row.audio_embeddings else [],
            "srt_content_embedding": json.loads(row.srt_embeddings) if row.srt_embeddings else []
        }

        max_sim = 0.0
        for field in embeddings:
            if embeddings[field]:
                f_emb = np.array(embeddings[field], dtype=np.float32)
                sim = util.cos_sim(q_emb, f_emb)[0][0].item()
                max_sim = max(max_sim, sim)

        results.append({"video_data": video_data, "relevance_score": max_sim})

    results = sorted(results, key=lambda x: x["relevance_score"], reverse=True)[:top_k]
    cur.close()
    conn.close()

    return [r["video_data"] for r in results]


# -------------------------------------------------
# GEMINI RESPONSE (SEARCH)
# -------------------------------------------------
def _call_gemini(prompt: str) -> str:
    try:
        resp = gemini_model.generate_content(prompt)
        return resp.text.strip()
    except Exception as e:
        print(f"Gemini error: {e}")
        return ""


def generate_response(query: str, retrieved_data):
    if not retrieved_data:
        return {"answer": "No relevant data found.", "timestamp": "", "video_path": ""}

    video_data_list = retrieved_data[:3]
    video_data_json = json.dumps(video_data_list, ensure_ascii=False, indent=2)

    prompt_template = """
You are a Video Question Answering Assistant. You are provided with the top 3 most relevant videos' metadata based on semantic similarity to the query. Each video includes:
- VideoPath (path to the video file)
- Description (overall summary of the video content)
- SrtContent (subtitles with timestamps)
- SrtContentObjects (visual object detections with timestamps)
- Transcript (spoken narration)
- Diarization (speaker segments and timings)

LANGUAGE REQUIREMENTS:
- You are multilingual. Automatically detect the user's language from the question.
- Respond in the same language as the user's question. If the metadata uses a different language, translate faithfully while preserving named entities.

Your task is to select the SINGLE MOST RELEVANT video from the 3 provided, and answer the user's question using ONLY that video's metadata. Follow these guidelines:
1. Compare the 3 videos and choose the one where the query matches best.
2. Prioritize extracting answers and timestamps from **SrtContentObjects** for questions about visible elements.
3. For questions about dialogue, narration, or spoken content, prioritize **SrtContent** and **Transcript**.
4. Include a precise timestamp from the selected video in the format HH:MM:SS,mmm.
5. Provide a concise explanation of the relevant content.
6. If no information is found in any video, return: "Answer not found in provided video data."
7. Ensure answers are factual, clear, and concise, avoiding assumptions.
8. Return ONLY the following JSON format (no extra text, no markdown, no ```json):
   {{
     "selected_video_path": "<VideoPath of the chosen video>",
     "explanation": "<short explanation of the answer>",
     "timestamp": "<HH:MM:SS,mmm from the selected video>"
   }}

Here is the list of top 3 video data:
{video_data_json}

User Question: {query}

Return ONLY the JSON.
"""

    prompt = prompt_template.format(video_data_json=video_data_json, query=query)
    raw = _call_gemini(prompt)
    print(f"Gemini raw output:\n{raw}")

    try:
        parsed = json.loads(raw)

        selected_path = parsed.get("selected_video_path", "")
        full_url = selected_path
        if selected_path and not selected_path.startswith("http"):
            full_url = VIDEO_BASE_URL + os.path.basename(selected_path)

        normalized = {
            "answer": parsed.get("explanation", "Answer not found in provided video data."),
            "timestamp": parsed.get("timestamp", ""),
            "video_path": full_url,
            "selected_db_path": selected_path  # Pass original DB path
        }

        if "not found" in normalized["answer"].lower():
            normalized["answer"] = "Answer not found in provided video data."

        return normalized

    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}\nRaw: {raw}")
        fallback = retrieved_data[0].get("VideoPath", "")
        fallback_url = VIDEO_BASE_URL + os.path.basename(fallback) if fallback else ""
        return {
            "answer": "Error: Invalid response from model",
            "timestamp": "",
            "video_path": fallback_url,
            "selected_db_path": fallback
        }
    except Exception as e:
        print(f"Unexpected error: {e}")
        return {
            "answer": "Error processing response",
            "timestamp": "",
            "video_path": "",
            "selected_db_path": ""
        }


# -------------------------------------------------
# CHATBOT: Ask question about selected video
# -------------------------------------------------
def get_video_metadata_by_path(video_path: str) -> Optional[Dict]:
    conn = connect_to_azure_sql()
    cur = conn.cursor()
    sql = """
    SELECT video_path, description, objects_srt, translated_transcript
    FROM Videos
    WHERE video_path = ?
    """
    cur.execute(sql, video_path)
    row = cur.fetchone()
    cur.close()
    conn.close()

    if not row:
        return None

    return {
        "VideoPath": row.video_path,
        "Description": row.description or "",
        "SrtContentObjects": row.objects_srt or "",
        "SrtContent": row.objects_srt or "",
        "Transcript": row.translated_transcript or "",
        "Diarization": ""
    }


def chat_with_video(video_metadata: Dict, question: str) -> str:
    video_json = json.dumps(video_metadata, ensure_ascii=False, indent=2)

    prompt_template = """
You are a Video Question Answering Assistant. You are provided with structured video metadata, including:
- VideoPath (path to the video file)
- Description (overall summary of the video content)
- SrtContent (subtitles with timestamps)
- SrtContentObjects (visual object detections with timestamps)
- Transcript (spoken narration)
- Diarization (speaker segments and timings)

LANGUAGE REQUIREMENTS:
- You are multilingual. Detect the user's language from the question and respond in the same language.
- If the metadata is in another language, translate as needed while keeping named entities intact.

Your task is to answer user questions about the video using only the provided metadata, following these guidelines:
1. Consult all data sources to identify the most relevant information for the question.
2. For questions about visible elements (objects, actions, people, etc.), prioritize **SrtContentObjects** and include timestamps (HH:MM:SS,mmm) if applicable.
3. For questions about dialogue or narration, prioritize **SrtContent** and **Transcript**.
4. For summarization or action items, generate concise summaries or lists based on the metadata.
5. If the requested information is not in the metadata, respond with: "Answer not found in provided video data."
6. Ensure answers are factual, clear, and concise, avoiding assumptions.
7. Return the response as plain text, including the answer and timestamp (if relevant) in a natural format.

Here is the video metadata:
{video_json}

User Question: {question}


Answer:
"""

    prompt = prompt_template.format(video_json=video_json, question=question)
    response = _call_gemini(prompt)
    return response.strip() if response else "No response from model."


# -------------------------------------------------
# ROUTES
# -------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def get_form(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": "",
            "response": None,
            "video_url": None,
            "timestamp": "",
            "chat_mode": False,
            "chat_history": [],
            "selected_video": None,
            "selected_db_path": ""
        }
    )


@app.post("/", response_class=HTMLResponse)
async def submit_query(request: Request, query: str = Form(...)):
    retrieved = retrieve_relevant_rows(query, top_k=3)
    result = generate_response(query, retrieved)

    video_url = result.get("video_path", "")
    timestamp = result.get("timestamp", "")
    if timestamp:
        timestamp = re.sub(r"\s+", "", timestamp.split(",")[0])

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": query,
            "response": json.dumps(result, indent=2, ensure_ascii=False),
            "video_url": video_url,
            "timestamp": timestamp,
            "chat_mode": False,
            "chat_history": [],
            "selected_video": None,
            "selected_db_path": result.get("selected_db_path", "")
        }
    )


@app.post("/chat", response_class=HTMLResponse)
async def start_chat(request: Request, video_path: str = Form(...)):
    metadata = get_video_metadata_by_path(video_path)
    if not metadata:
        return HTMLResponse(
            content="""
            <h2>Video not found</h2>
            <p><a href="/">Back to Search</a></p>
            """,
            status_code=404
        )

    full_url = VIDEO_BASE_URL + os.path.basename(video_path)
    video_key = video_path

    if video_key not in chat_history:
        chat_history[video_key] = []

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": "",
            "response": None,
            "video_url": full_url,
            "timestamp": "",
            "chat_mode": True,
            "chat_history": chat_history[video_key],
            "selected_video": metadata,
            "selected_db_path": video_path
        }
    )


@app.post("/ask", response_class=HTMLResponse)
async def ask_question(
    request: Request,
    question: str = Form(...),
    video_path: str = Form(...)
):
    metadata = get_video_metadata_by_path(video_path)
    if not metadata:
        return HTMLResponse(
            content="""
            <h2>Video not found</h2>
            <p><a href="/">Back to Search</a></p>
            """,
            status_code=404
        )

    full_url = VIDEO_BASE_URL + os.path.basename(video_path)
    video_key = video_path

    if video_key not in chat_history:
        chat_history[video_key] = []

    answer = chat_with_video(metadata, question)
    chat_history[video_key].append({"question": question, "answer": answer})

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "query": "",
            "response": None,
            "video_url": full_url,
            "timestamp": "",
            "chat_mode": True,
            "chat_history": chat_history[video_key],
            "selected_video": metadata,
            "selected_db_path": video_path
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)