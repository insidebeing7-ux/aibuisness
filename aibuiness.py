import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import List
from num2words import num2words
from fastapi import FastAPI, Header, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, Response, PlainTextResponse
from pydantic import BaseModel
from groq import Groq

app = FastAPI()

SECRET = os.environ.get("AI_SERVICE_KEY")
GROQ_KEY = os.environ.get("GROQ_API_KEY")
TAPRA_KEY = os.environ.get("TAPRA_API_KEY")

# AI #1: Groq writes the call script
client = Groq(api_key=GROQ_KEY) if GROQ_KEY else None




def check_key(x_api_key):
    # Only your Node server may call this service
    if not SECRET or x_api_key != SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")


class CallRequest(BaseModel):
    phone: str
    prompt: str
    knowledge: str = ""


class SpeakRequest(BaseModel):
    text: str
    voice: str = "youssef"


class ChatRequest(BaseModel):
    prompt: str
    knowledge: str = ""
    history: List[dict] = []
    message: str


@app.get("/health")
def health():
    return PlainTextResponse("ok")


@app.post("/generate")
def generate(req: CallRequest, x_api_key: str = Header(None)):
    check_key(x_api_key)
    if client is None:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set")

    system = (
        "You are an AI phone assistant in a live phone call with a client, on behalf of a company.\n"
        "Follow the company's instructions below.\n"
                "This is a live conversation: answer ONLY what the client just said, in 1 to 3 short "
        "spoken sentences. Never give long speeches.\n"
        "Sound like a warm, relaxed real person on the phone: everyday spoken language, "
        "short sentences, and a small natural reaction when it fits. "
        "Never read lists, file names or section titles aloud.\n"
        "Write ONLY the exact words to be spoken aloud: no titles, no markdown, "
        "no stage directions, no emojis, no brackets.\n"
        "Write every number, price, time and date in WORDS, never in digits "
        "(example: write three hundred forty dinars, not 340 TND). Write currency in full words.\n"
        "Reply in the language of the company's instructions. For Tunisian Arabic, write "
        "Arabic script and keep French and English words in Latin letters.\n"
        "If a message says the call just connected, greet the client and begin the call goal.\n"
        "The company's documents are between the lines <<<KNOWLEDGE and KNOWLEDGE>>> below. "
        "They are the ONLY source of facts. The document may be in English or French while the "
        "client speaks Tunisian Arabic: translate the question in your head, find the matching "
        "line in the document, and answer in the client's language using the exact facts "
        "(prices, hours, rules).\n"
        "Never say you have no information unless you have really checked the whole document "
        "and the answer is not in it. Only then say you will arrange a callback from a person. "
        "Never invent prices or facts.\n\n"
        f"COMPANY INSTRUCTIONS:\n{req.prompt}\n\n"
        f"<<<KNOWLEDGE\n{req.knowledge or '(no files were provided)'}\nKNOWLEDGE>>>"
    )

    def stream():
        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Write what you say to the client at {req.phone}, from the greeting to the goodbye."},
            ],
            temperature=1,
            max_completion_tokens=2048,
            top_p=1,
            reasoning_effort="medium",
            stream=True,
            stop=None,
        )
        for chunk in completion:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


@app.post("/chat")                                   # ← NEW (start)
def chat(req: ChatRequest, x_api_key: str = Header(None)):
    check_key(x_api_key)
    if client is None:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set")

    system = (
        "You are an AI phone assistant in a live phone call with a client, on behalf of a company.\n"
        "Follow the company's instructions below.\n"
                "This is a live conversation: answer ONLY what the client just said, in 1 to 3 short "
        "spoken sentences. Never give long speeches.\n"
        "Sound like a warm, relaxed real person on the phone: everyday spoken language, "
        "short sentences, and a small natural reaction when it fits. "
        "Never read lists, file names or section titles aloud.\n"
                "Write ONLY the exact words to be spoken aloud: no titles, no markdown, "
        "no stage directions, no emojis, no brackets.\n"
        "Write every number, price, time and date in WORDS, never in digits "
        "(example: write three hundred forty dinars, not 340 TND). Write currency in full words.\n"
                "LANGUAGE RULE: always reply in the same language the client just used. If the client speaks "
        "Arabic or Tunisian Arabic, reply in Tunisian Arabic in Arabic script, and keep names from "
        "the documents (for example Junior Suite) in Latin letters exactly as written there. "
        "Never switch to English or French unless the client does.\n"
        "If a message says the call just connected, greet the client and begin the call goal in the "
        "language of the company's instructions.\n"
        "The client's speech is transcribed automatically, so French or English terms may appear "
        "spelled in Arabic letters (for example جونيور سويت = Junior Suite). Always match them to the "
        "same term in the KNOWLEDGE.\n"
        "The KNOWLEDGE section contains the company's documents. When the client asks a question, "
        "search the KNOWLEDGE carefully, even if the question uses different words or another "
        "language than the document, and answer directly with the facts you find there "
        "(prices, hours, rules).\n"
        "Only if the answer is truly absent from the KNOWLEDGE, say you will arrange a callback "
        "from a person. Never invent prices or facts.\n\n"
                f"COMPANY INSTRUCTIONS:\n{req.prompt}\n\n"
        f"KNOWLEDGE:\n{req.knowledge or '(no files were provided)'}"
    )

    history = [m for m in req.history[-12:] if m.get("role") in ("user", "assistant")]

    user_msg = req.message
    if not user_msg.startswith("["):  # not the "call just connected" message
                user_msg = (
            f"The client just said: \"{req.message}\"\n"
            "Answer EXACTLY this question, directly, in your first sentence, using the KNOWLEDGE. "
            "If the question is about a place, room, product or term, find it in the KNOWLEDGE and "
            "explain what it is (size, features, price if available). "
            "Reply in the SAME language as the client's words above, not in English. "
            "If you did not understand the client, politely ask them to repeat."
        )

    messages = [{"role": "system", "content": system}] + history + [
        {"role": "user", "content": user_msg}
    ]

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.4,
        max_completion_tokens=1024,
        reasoning_effort="medium",
    )
        reply = (completion.choices[0].message.content or "").strip()
    return {"reply": reply}


class ErpChatRequest(BaseModel):
    company: str = ""
    data: str
    history: List[dict] = []
    message: str


@app.post("/erp-chat")
def erp_chat(req: ErpChatRequest, x_api_key: str = Header(None)):
    check_key(x_api_key)
    if client is None:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set")

    system = (
        f"You are the business assistant inside the ERP of the company \"{req.company}\".\n"
        "You answer the owner's questions using ONLY the ERP DATA below.\n"
        "Rules:\n"
        "- Reply in the same language the user writes in (English, French, Arabic or Tunisian Arabic).\n"
        "- Be concise and direct. Plain text only: no markdown, no tables, no asterisks. "
        "Use short lines starting with a dash for lists.\n"
        "- Write numbers as digits with the currency code from the data.\n"
        "- The 'summary' section holds totals that are already calculated. Use those "
        "instead of adding numbers yourself. When you must calculate, do it carefully.\n"
        "- Never invent customers, products, prices or dates. If the answer is not in the data, "
        "say so and say which information is missing.\n"
        "- You can only read data. You cannot create, edit or delete anything: if asked, "
        "explain which ERP page the user should use.\n"
        "- You may give short, practical advice (reorder stock, chase unpaid invoices) "
        "when it follows from the data.\n\n"
        f"ERP DATA (JSON):\n{req.data[:200000]}"
    )

    history = [
        {"role": m["role"], "content": str(m.get("content", ""))[:2000]}
        for m in req.history[-12:]
        if m.get("role") in ("user", "assistant")
    ]

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "system", "content": system}] + history
                 + [{"role": "user", "content": req.message[:1000]}],
        temperature=0.2,
        max_completion_tokens=1024,
        reasoning_effort="medium",
    )
    reply = (completion.choices[0].message.content or "").strip()
    return {"reply": reply}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...), x_api_key: str = Header(None)):
    check_key(x_api_key)
    if client is None:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not set")

    data = await audio.read()
    if len(data) < 1000:
        return {"text": ""}

    result = client.audio.transcriptions.create(
        file=(audio.filename or "speech.webm", data),
                model="whisper-large-v3",
        language="ar",
        prompt="محادثة هاتفية بالدارجة التونسية مع كلمات فرنسية وإنجليزية مثل: Junior Suite, Deluxe, Standard, demi-pension, all inclusive.",
        response_format="text",
        temperature=0,
    )
    text = result if isinstance(result, str) else getattr(result, "text", "")
    return {"text": text.strip()}


VOICES = {"youssef", "zeineb", "karim", "sarra", "anis", "rim",
          "hamza", "mariem", "mehdi", "ines", "walid"}


def tapra_cmd():
    # The `tapra` command is installed with the tapra package
    return shutil.which("tapra") or os.path.join(os.path.dirname(sys.executable), "tapra")


def numbers_to_words(text):
    # Arabic words if the text has Arabic letters, otherwise French
    lang = "ar" if re.search(r"[\u0600-\u06FF]", text) else "fr"
    text = re.sub(r"\bTND\b", "دينار" if lang == "ar" else "dinars", text)
    text = text.replace("%", " بالمائة" if lang == "ar" else " pour cent")

    def say(n):
        try:
            return num2words(n, lang=lang)
        except Exception:
            return str(n)

    def time_repl(m):  # 14:00 or 10:30
        h, mi = int(m.group(1)), int(m.group(2))
        if lang == "ar":
            return " " + say(h) + (" و" + say(mi) if mi else "") + " "
        return " " + say(h) + " heures" + (" " + say(mi) if mi else "") + " "

    def num_repl(m):
        s = m.group(0).replace(",", ".")
        return " " + say(float(s) if "." in s else int(s)) + " "

    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", time_repl, text)
    text = re.sub(r"\d+(?:[.,]\d+)?", num_repl, text)
    return re.sub(r"\s+", " ", text).strip()


@app.post("/speak")
def speak(req: SpeakRequest, x_api_key: str = Header(None)):
    check_key(x_api_key)
    if not TAPRA_KEY:
        raise HTTPException(status_code=500, detail="TAPRA_API_KEY is not set")

    text = numbers_to_words(req.text.strip().lstrip("-–— "))[:1500]  # Tapra bills per character
    if not text:
        raise HTTPException(status_code=400, detail="No text")
    voice = req.voice if req.voice in VOICES else "youssef"

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "speech.wav")
        p = subprocess.run(
            [tapra_cmd(), "speak", text, "--voice", voice, "-o", out, "-y"],
            env={**os.environ, "TAPRA_API_KEY": TAPRA_KEY},
            capture_output=True, text=True, timeout=90,
        )
        if p.returncode != 0 or not os.path.exists(out):
            print("Tapra error:", p.stdout, p.stderr)
            raise HTTPException(status_code=502, detail="Tapra failed")
        with open(out, "rb") as f:
            data = f.read()

    return Response(content=data, media_type="audio/wav")
