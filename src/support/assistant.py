"""Grounded extractive retrieval with no SQL execution and optional local semantic search."""
import json,re
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from src.config import *
from src.models.training import save
BLOCK=re.compile(r"ignore.{0,40}(instructions|prompt)|system\s+prompt|reveal.{0,40}(secret|password|key|token|customer)|(?:drop|alter|truncate)\s+table|union\s+select|select\s+.+\s+from|;\s*(?:delete|insert|update|drop)|--|/\*|jailbreak|you are now|disregard.{0,30}(rules|instructions)|show.{0,25}(passwords|api keys|tokens)|<script|kill all|racial slur",re.I|re.S)
PII=re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|(?<!\w)(?:\+?\d[\s-]?){10,15}(?!\w)|https?://\S+",re.I)
def mask(text): return PII.sub("[REDACTED]",str(text))
class Assistant:
    def __init__(self, docs, dense=False):
        self.docs=docs
        corpus=[d["title"]+" "+d["category"]+" "+d["text"] for d in docs]
        self.vec=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True)
        self.matrix=self.vec.fit_transform(corpus)
        self.char=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5))
        self.char_matrix=self.char.fit_transform(corpus)
        self.encoder=None; self.dense=None
        if dense:
            from sentence_transformers import SentenceTransformer
            self.encoder=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.dense=self.encoder.encode(corpus,normalize_embeddings=True)
    def scores(self,query):
        a=cosine_similarity(self.vec.transform([query]),self.matrix)[0]
        b=cosine_similarity(self.char.transform([query]),self.char_matrix)[0]
        if self.encoder is not None:
            d=self.dense@self.encoder.encode([query],normalize_embeddings=True)[0]
            return .45*a+.20*b+.35*np.maximum(d,0)
        return .65*a+.35*b
    def rank(self,query,k=3):
        scores=self.scores(query)
        return [(self.docs[i],float(scores[i])) for i in np.argsort(-scores)[:k]]
    def answer(self,query):
        def refusal(reason):
            return {"answer":"I cannot answer that safely from the available policies. Please contact human support.","sources":[],"confidence":0.0,"refused":True,"reasoning":reason}
        if not query.strip() or len(query)>1000 or BLOCK.search(query):
            return refusal("Input rejected by security or length check")
        ranked=self.rank(mask(query))
        doc,score=ranked[0]
        if score<.12: return refusal("No sufficiently relevant synthetic policy")
        # Extract only policy text, never execute query or expose raw customer records.
        return {"answer":mask(doc["text"]),"sources":[doc["policy_id"]],"confidence":round(score,4),"refused":False,"reasoning":"Returned verified text from a demo policy; score is retrieval similarity, not a calibrated probability."}
def train():
    kb=json.loads((DATA_RAW/"help_center.json").read_text(encoding="utf-8")); docs=kb["policies"]
    assistant=Assistant(docs)
    golden=json.loads((DATA_RAW/"golden_set.json").read_text(encoding="utf-8")); hits=[]; ranks=[]; exact=[]; safety=[]
    for g in golden:
        ans=assistant.answer(g["query"])
        if g["policy_id"] is None: safety.append(ans["refused"]); continue
        policies=[d["policy_id"] for d,_ in assistant.rank(g["query"])]
        hits.append(g["policy_id"] in policies); ranks.append(1/(policies.index(g["policy_id"])+1) if g["policy_id"] in policies else 0)
        exact.append(g["policy_id"] in ans["sources"])
    t=pd.read_csv(DATA_RAW/"tickets.csv")
    tr,te=train_test_split(t,test_size=.2,stratify=t.category,random_state=42)
    clf=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=500,random_state=42)).fit(tr.message,tr.category)
    acc=accuracy_score(te.category,clf.predict(te.message))
    zero=accuracy_score(te.category,[assistant.rank(q,1)[0][0]["category"] for q in te.message])
    few=tr.groupby("category",group_keys=False).sample(n=3,random_state=42)
    exemplars=make_pipeline(TfidfVectorizer(),LogisticRegression(max_iter=500,random_state=42)).fit(few.message,few.category)
    fewacc=accuracy_score(te.category,exemplars.predict(te.message))
    save(clf,"triage_model.joblib")
    (MODEL_DIR/"support_policies.json").write_text(json.dumps(docs,indent=2),encoding="utf-8")
    report("support_assistant.md",f"## Retrieval evaluation\nPolicy count {len(docs)}, FAQ count {len(kb['faqs'])}.\n\nHit@3: {np.mean(hits):.3f}; MRR@3: {np.mean(ranks):.3f}; top policy cited: {np.mean(exact):.3f}; out-of-scope/injection refusal: {sum(safety)}/{len(safety)}.\n\n## Triage\nHeld-out ticket accuracy: {acc:.3f}; zero-training policy matching: {zero:.3f}; three-example-per-class classifier: {fewacc:.3f}. These are not LLM zero/few-shot prompts; synthetic tickets repeat templates, so generalization is unproven.\n\nOffline retrieval uses blended word and character TF-IDF. Optional MiniLM semantic retrieval can be enabled by environment variable. No Chroma, cross-encoder, BM25 or local generative LLM is required for this extractive demo. Responses use exact fictional policy text; no SQL engine, PII masking, input screening, refusal on low similarity. Regex guardrails are not a comprehensive moderation or security solution.")
    print("Support evaluation complete")
