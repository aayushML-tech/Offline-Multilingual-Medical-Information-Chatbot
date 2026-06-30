# =====================================================================================
# Offline Multilingual Medical Information Chatbot
# Built-in knowledge base + local semantic search (FAISS) + TF-IDF keyword search
# No OpenAI key. No LangChain.
#
# In Google Colab: run `!pip install -r requirements.txt` in a cell first, then run this.
# Locally: `pip install -r requirements.txt` then `python medical_chatbot.py`
# =====================================================================================

import re
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
from fuzzywuzzy import fuzz, process
from deep_translator import GoogleTranslator

# =====================================================================================
# 1. MEDICAL KNOWLEDGE BASE  (the data the chatbot reasons over)
# =====================================================================================

MEDICAL_KB = {
    "fever": {
        "description": "Body temperature above 100.4 F (38 C), usually a sign the immune system is fighting infection.",
        "causes": ["viral infection", "bacterial infection", "malaria", "dengue", "typhoid", "pneumonia", "urinary tract infection"],
        "treatment": ["rest", "hydration", "paracetamol/acetaminophen", "cooling measures", "seek care if it persists"],
        "prevention": ["vaccination", "hand hygiene", "mosquito control", "clean drinking water"],
        "doctor": "General Physician / Internal Medicine",
        "emergency_signs": ["difficulty breathing", "chest pain", "confusion", "seizures", "severe dehydration"],
    },
    "headache": {
        "description": "Pain in the head or neck region; can be tension, migraine, or a sign of another condition.",
        "causes": ["tension", "migraine", "dehydration", "high blood pressure", "eye strain", "sinus infection"],
        "treatment": ["rest in a dark room", "hydration", "pain relievers", "regular sleep", "stress management"],
        "prevention": ["adequate sleep", "regular meals", "hydration", "avoid known triggers"],
        "doctor": "General Physician / Neurologist",
        "emergency_signs": ["sudden severe headache", "fever with stiff neck", "vision changes", "weakness", "confusion"],
    },
    "stomach_ache": {
        "description": "Abdominal pain that can be digestive, inflammatory, or a sign of a serious condition.",
        "causes": ["indigestion", "food poisoning", "gastritis", "peptic ulcer", "appendicitis", "gallstones"],
        "treatment": ["bland diet", "hydration", "rest", "avoid spicy/fatty food", "seek care if severe"],
        "prevention": ["food hygiene", "regular meals", "avoid trigger foods", "adequate fiber"],
        "doctor": "General Physician / Gastroenterologist",
        "emergency_signs": ["severe lower-right abdominal pain", "blood in vomit or stool", "high fever", "persistent vomiting"],
    },
    "chest_pain": {
        "description": "Discomfort in the chest; may be cardiac, lung-related, or musculoskeletal.",
        "causes": ["heart attack", "angina", "pneumonia", "muscle strain", "acid reflux", "anxiety"],
        "treatment": ["seek immediate care for cardiac symptoms", "rest", "avoid exertion"],
        "prevention": ["heart-healthy diet", "regular exercise", "no smoking", "manage blood pressure"],
        "doctor": "Emergency Medicine / Cardiologist",
        "emergency_signs": ["crushing chest pain", "pain spreading to left arm or jaw", "shortness of breath", "sweating with chest pain"],
    },
    "shortness_of_breath": {
        "description": "Difficulty breathing or a feeling of not getting enough air.",
        "causes": ["asthma", "pneumonia", "heart failure", "anxiety", "anemia", "COPD"],
        "treatment": ["seek medical attention", "sit upright", "use prescribed inhaler", "treat the underlying cause"],
        "prevention": ["avoid triggers", "healthy weight", "vaccination", "good air quality"],
        "doctor": "Emergency Medicine / Pulmonologist",
        "emergency_signs": ["severe difficulty breathing", "blue lips or face", "chest pain", "cannot speak full sentences"],
    },
    "cough": {
        "description": "A reflex to clear the airways; can be short-term (acute) or long-term (chronic).",
        "causes": ["common cold", "flu", "bronchitis", "asthma", "tuberculosis", "acid reflux"],
        "treatment": ["rest", "hydration", "honey", "humidifier", "treat the underlying cause"],
        "prevention": ["hand hygiene", "avoid smoking", "vaccination", "avoid irritants"],
        "doctor": "General Physician / Pulmonologist",
        "emergency_signs": ["coughing blood", "severe difficulty breathing", "high fever", "cough lasting over 3 weeks"],
    },
    "nausea": {
        "description": "A feeling of sickness with an urge to vomit.",
        "causes": ["food poisoning", "gastroenteritis", "pregnancy", "motion sickness", "migraine"],
        "treatment": ["clear fluids", "small frequent meals", "ginger", "rest", "avoid strong odors"],
        "prevention": ["food hygiene", "eat slowly", "stay hydrated", "avoid trigger foods"],
        "doctor": "General Physician / Gastroenterologist",
        "emergency_signs": ["severe dehydration", "blood in vomit", "severe abdominal pain", "high fever"],
    },
    "diarrhea": {
        "description": "Loose, watery stools occurring frequently.",
        "causes": ["viral gastroenteritis", "bacterial infection", "food poisoning", "lactose intolerance"],
        "treatment": ["oral rehydration solution", "BRAT diet", "avoid dairy", "rest", "seek care if severe"],
        "prevention": ["hand hygiene", "food safety", "clean water", "avoid contaminated food"],
        "doctor": "General Physician / Gastroenterologist",
        "emergency_signs": ["severe dehydration", "blood in stool", "high fever", "severe abdominal pain"],
    },
    "fatigue": {
        "description": "Extreme tiredness that is not relieved by rest.",
        "causes": ["anemia", "thyroid disorder", "diabetes", "depression", "sleep disorder", "infection"],
        "treatment": ["adequate sleep", "balanced diet", "regular exercise", "treat underlying conditions"],
        "prevention": ["good sleep hygiene", "balanced nutrition", "regular exercise", "regular checkups"],
        "doctor": "General Physician / Internal Medicine",
        "emergency_signs": ["sudden severe weakness", "chest pain", "difficulty breathing", "fainting"],
    },
}

# Words people actually type, mapped to the KB keys above (used for matching)
SYNONYMS = {
    "fever": ["temperature", "pyrexia", "high temperature", "burning up"],
    "headache": ["head pain", "migraine", "head ache"],
    "stomach_ache": ["abdominal pain", "belly pain", "tummy ache", "stomach pain", "gut pain"],
    "chest_pain": ["chest discomfort", "heart pain", "chest tightness"],
    "shortness_of_breath": ["breathlessness", "dyspnea", "difficulty breathing", "cant breathe"],
    "cough": ["coughing", "dry cough", "wet cough"],
    "nausea": ["feeling sick", "queasy", "upset stomach"],
    "diarrhea": ["loose stools", "watery stools", "stomach bug"],
    "fatigue": ["tiredness", "exhaustion", "weakness", "feeling tired", "lethargy"],
}

SEVERITY_WORDS = {
    "severe": ["severe", "intense", "extreme", "unbearable", "sharp", "excruciating"],
    "moderate": ["moderate", "noticeable", "persistent", "troublesome"],
    "mild": ["mild", "slight", "minor", "little", "bearable", "occasional"],
}

EMERGENCY_WORDS = ["cant breathe", "crushing", "blood", "unconscious", "emergency",
                   "ambulance", "dying", "fainting", "collapse"]

# =====================================================================================
# 2. BUILD SEARCHABLE DOCUMENTS FROM THE KNOWLEDGE BASE
# =====================================================================================

def build_documents(kb):
    """Turn each KB entry into a few short text passages we can search over."""
    docs = []
    for symptom, info in kb.items():
        docs.append(f"{symptom}: {info['description']}")
        docs.append(f"{symptom} causes: {', '.join(info['causes'])}")
        docs.append(f"{symptom} treatment: {', '.join(info['treatment'])}")
        docs.append(f"{symptom} prevention: {', '.join(info['prevention'])}")
        docs.append(f"{symptom} emergency signs: {', '.join(info['emergency_signs'])}")
    return docs

# =====================================================================================
# 3. THE CHATBOT  (one class, organised into clear steps)
# =====================================================================================

class MedicalChatbot:
    def __init__(self, kb, model, index, documents, tfidf, tfidf_matrix, lang="en"):
        self.kb = kb
        self.model = model
        self.index = index
        self.documents = documents
        self.tfidf = tfidf
        self.tfidf_matrix = tfidf_matrix
        self.lang = lang
        self.history = []

    # ---- Step A: understand the query ----------------------------------------------
    def extract_entities(self, text):
        """Find symptoms (exact + fuzzy), severity, and emergency flags in the text."""
        t = text.lower()
        symptoms = []

        for symptom, words in SYNONYMS.items():
            terms = [symptom.replace("_", " ")] + words
            if any(term in t for term in terms):
                symptoms.append(symptom)
            else:
                best = process.extractOne(t, terms, scorer=fuzz.partial_ratio)
                if best and best[1] > 85 and symptom not in symptoms:
                    symptoms.append(symptom)

        severity = "mild"
        for level, words in SEVERITY_WORDS.items():
            if any(w in t for w in words):
                severity = level
                break

        is_emergency = any(w in t for w in EMERGENCY_WORDS)
        return {"symptoms": symptoms, "severity": severity, "is_emergency": is_emergency}

    # ---- Step B: retrieve relevant passages (hybrid: vector + keyword) --------------
    def retrieve(self, query, k=5):
        q_vec = self.model.encode([query], normalize_embeddings=True).astype("float32")
        _, ids = self.index.search(q_vec, k)
        vector_hits = [self.documents[i] for i in ids[0] if 0 <= i < len(self.documents)]

        q_tfidf = self.tfidf.transform([query])
        sims = cosine_similarity(q_tfidf, self.tfidf_matrix).flatten()
        keyword_hits = [self.documents[i] for i in sims.argsort()[-k:][::-1] if sims[i] > 0.05]

        seen, merged = set(), []
        for d in vector_hits + keyword_hits:
            if d not in seen:
                seen.add(d)
                merged.append(d)
        return merged[:k]

    # ---- Step C: build the answer from the knowledge base --------------------------
    def generate_answer(self, entities):
        symptoms = entities["symptoms"]

        if entities["is_emergency"]:
            return ("EMERGENCY WARNING\n"
                    "- This may be a medical emergency.\n"
                    "- Seek emergency care or call your local emergency number immediately.\n"
                    "- Do not wait.")

        if not symptoms:
            return ("I could not identify a specific symptom from your message.\n"
                    "Please describe what you feel, where, how severe, and for how long.")

        parts = []
        desc = [f"- {s.replace('_',' ').title()}: {self.kb[s]['description']}" for s in symptoms]
        parts.append("WHAT THIS MIGHT BE:\n" + "\n".join(desc))

        causes = []
        for s in symptoms:
            causes.extend(self.kb[s]["causes"])
        top = [c for c, _ in Counter(causes).most_common(5)]
        parts.append("POSSIBLE CAUSES:\n" + "\n".join(f"- {c.title()}" for c in top))

        care = []
        for s in symptoms:
            care.extend(self.kb[s]["treatment"][:3])
        parts.append("SELF-CARE SUGGESTIONS:\n" + "\n".join(f"- {c}" for c in dict.fromkeys(care)))

        docs = sorted({self.kb[s]["doctor"] for s in symptoms})
        parts.append("WHO TO CONSULT:\n" + "\n".join(f"- {d}" for d in docs))

        flags = []
        for s in symptoms:
            flags.extend(self.kb[s]["emergency_signs"])
        parts.append("SEE A DOCTOR URGENTLY IF:\n" + "\n".join(f"- {f}" for f in dict.fromkeys(flags)))

        return "\n\n".join(parts)

    # ---- Step D: score how confident we are (multi-factor) -------------------------
    def confidence(self, entities, retrieved):
        score = 0
        score += min(len(entities["symptoms"]) * 10 + 10, 30) if entities["symptoms"] else 5
        score += min(sum(8 for s in entities["symptoms"] if s in self.kb), 25)
        score += min(len(retrieved) * 4, 20)
        score += 10 if entities["severity"] != "mild" else 5
        score += 10 if entities["is_emergency"] else 5
        return max(30, min(score, 98))

    # ---- Put it all together -------------------------------------------------------
    def respond(self, user_input):
        if not user_input.strip():
            return "Please describe your symptoms."

        if any(g in user_input.lower() for g in ["hello", "hi", "hey"]):
            return "Hello! Describe your symptoms and I'll share general health information."

        query = translate(user_input, "en") if self.lang != "en" else user_input

        entities = self.extract_entities(query)
        retrieved = self.retrieve(query)
        answer = self.generate_answer(entities)
        conf = self.confidence(entities, retrieved)

        if self.lang != "en":
            answer = translate(answer, self.lang)

        disclaimer = ("\n\nDISCLAIMER: This tool gives general health information only. "
                      "Always consult a qualified doctor for diagnosis or treatment.")
        reply = f"{answer}\n\nConfidence: {conf}%{disclaimer}"

        self.history.append({"query": user_input,
                             "symptoms": entities["symptoms"],
                             "confidence": conf})
        return reply

    def export_history(self, path="chat_history.csv"):
        if not self.history:
            return None
        df = pd.DataFrame([{"query": h["query"],
                            "symptoms": ", ".join(h["symptoms"]),
                            "confidence": h["confidence"]} for h in self.history])
        df.to_csv(path, index=False)
        return path

# =====================================================================================
# 4. TRANSLATION HELPER (English <-> Hindi)
# =====================================================================================

def translate(text, target):
    """Translate text. If it fails (e.g. no internet), return the original."""
    if not text or not text.strip():
        return text
    try:
        return GoogleTranslator(source="auto", target=target).translate(text)
    except Exception:
        return text

# =====================================================================================
# 5. SETUP + RUN
# =====================================================================================

def build_bot(lang="en"):
    documents = build_documents(MEDICAL_KB)
    print(f"Built {len(documents)} searchable passages from {len(MEDICAL_KB)} conditions.")

    print("Loading embedding model (downloads once)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_embeddings = model.encode(documents, normalize_embeddings=True).astype("float32")

    index = faiss.IndexFlatIP(doc_embeddings.shape[1])
    index.add(doc_embeddings)
    print(f"FAISS index built with {index.ntotal} vectors.")

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(documents)
    print("TF-IDF keyword index built.\n")

    return MedicalChatbot(MEDICAL_KB, model, index, documents, tfidf, tfidf_matrix, lang)


def main():
    print("Choose language: 1) English   2) Hindi")
    choice = input("Enter 1 or 2: ").strip()
    lang = "hi" if choice == "2" else "en"
    print(f"Language set to: {lang}\n")

    bot = build_bot(lang)

    print("=" * 60)
    print("OFFLINE MEDICAL CHATBOT READY")
    print("Commands: type 'export' to save history, 'exit' to quit.")
    print("=" * 60 + "\n")

    while True:
        try:
            user = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye. Take care.")
            break

        if not user:
            continue
        if user.lower() in ["exit", "quit", "bye"]:
            print("Goodbye. Stay healthy!")
            break
        if user.lower() == "export":
            path = bot.export_history()
            print(f"Saved to {path}\n" if path else "Nothing to export yet.\n")
            continue

        print("\n" + bot.respond(user) + "\n")


if __name__ == "__main__":
    main()
