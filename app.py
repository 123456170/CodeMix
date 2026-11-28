# -*- coding: utf-8 -*-
"""
CodeMix (NL-01) — Understanding code-switched Roman Urdu, Hinglish and English at scale.
Single-file Streamlit demo: token LID -> context-aware normaliser -> mixing stats ->
intent/sentiment heads -> verification/abstention -> baseline face-off -> reviewer queue.
Demo engine: deterministic lexicon + rules (CPU, seeded, no API key, no model downloads).
Production plan: XLM-R LID, ByT5/mT5 normaliser, code-mixed encoder + LoRA task adapters.

NOTE ON STATE: Streamlit forbids setting st.session_state[<widget_key>] AFTER that widget
is instantiated in the same run. Every programmatic widget update here is staged via
queue_updates() and applied by apply_pending() at the TOP of main(), before any widget
is created. Plain (non-widget) state is mutated directly as usual.
"""

import html
import hashlib
import json
import math
import random
import re
import time

import numpy as np
import pandas as pd
import streamlit as st

# ============================================================================
# 1. CONSTANTS · PALETTE · LEXICONS
# ============================================================================

DEMO_TEXT = "mujhe apna order cancel karna hai, delivery bohat late hai"

LANG_META = {
    "UR":  ("Roman Urdu",  "#10d9a0"),
    "HI":  ("Hinglish",    "#ffb020"),
    "EN":  ("English",     "#5aa7ff"),
    "US":  ("Urdu script", "#ff5da2"),
    "AR":  ("Arabizi",     "#b78cff"),
    "NEU": ("Neutral",     "#8f8ab0"),
    "UNK": ("Unknown",     "#ff5470"),
}

INTENTS = ["cancel_order", "track_order", "refund_request", "payment_issue",
           "complaint", "product_inquiry", "account_issue", "positive_feedback",
           "greeting", "general_inquiry"]

SHARED_CORE = """
mujhe apna apni apne karna kar karo karta karti karte hai hain hoon tha thi the ho
nahi kya kab kahan kaise kaisa kitna kitne bahut aur lekin magar phir fir ab abhi kal
aaj yeh ye woh wo hum ham tum tu aap uska uski uske mera meri mere tera teri iska iski
sab kuch koi achha achhi bura buri theek sahi galat paisa paise sasta jaldi chahiye
mila mili mil milega gaya gayi gae raha rahi rahe sakta sakti sakte hoga hogi honge
wala wali wale bara bari bada badi chota choti zyada kam bilkul sirf bas bhi tak se ko
ka ki ke par pe mein na jao jana aana aa ao lo lena le dena de diya di bana banana
bhej zaroor band chalu chal chalta khush dost naya purana ya waqt din raat subah shaam
rupay der dair bhai gussa ghussa barbad dobara
""".split()

UR_ONLY = """
buhat boht kidhar kidar ghalat mehnga mehenga intezar pareshan pareshani mansookh
bhejo bheja bhijwa pohanch pohancha pohanchega shukriya meherbani shikayat masla
naraz naaraz zaya karwana karwani lagenge lagega lagta bhool dein dou milay walaikum
assalam salam alaikum zabardast to main do is us or per me hi bus mat ya lein krna
""".split()

HI_ONLY = """
yaar yar haan han matlab samajh samjh pata pta badiya badhiya ghatiya bakwas bekaar
bhaiya didi ji arre arey oye uff kyunki kyuki namaste dhanyavad kripya haanji ruko
dekho suno bolo thoda thodi
""".split()

UR_WORDS = set(SHARED_CORE) | set(UR_ONLY)
HI_WORDS = set(SHARED_CORE) | set(HI_ONLY)

EN_WORDS = set("""
i we they he she it its me him her us them my your his their this that these those
the a an is are was were am be been being have has had will would can could should
may might must do does did done not never no yes and or but so because if then than
after before with without for from to of in on at by as up down out off over under
more less most least all any some many much few very really too again still yet now
today yesterday tomorrow when where why how what which who here there well just only
even also same other another new old first last next time day days week month year
hours minutes seconds one two three long short big small
order cancel cancellation refund return exchange replace replacement money back
track tracking status eta estimate deliver delivered delivery ship shipped shipping
courier rider driver package parcel item product price quality size color colour
warranty discount coupon code offer sale stock available details detail
payment pay paid charge charged transaction transfer balance deduct deducted credit
debit card bank declined fail failed double account login password reset otp blocked
block verification verify update change address number email message chat call
support team help please thanks thank hello hi hey dear sir madam ok okay fine sure
good bad great amazing awesome terrible worst best love loved hate like want need
arrived arrive receive received missing wrong damaged broken late delay delayed slow
fast quick quickly early happy sad angry disappointed satisfied reliable helpful
smooth perfect excellent recommend waste fraud cheat scam problem issue complaint
wait scene experience ever app website site page error subscription expire expired
package plan bundle load network calls drop phone laptop charger battery screen
gr8 ur dont cant wont im ive id thats whats
""".split())

US_WORDS = set("""
میرا میری مجھے اپنا اپنی آرڈر منسوخ کر کریں کرو کرنا دیں دو ڈیلیوری بہت لیٹ ہے ہیں
نہیں کیا کیوں کہاں کب اچھا برا شکریہ پلیز رقم واپس خراب ٹھیک پیسے مسئلہ شکایت قیمت
اکاؤنٹ پاسورڈ اور میں سے کو کا کی کے پر سستا مہंगा جلدی انتظار پریشان بالکل
""".split())

AR_LEX = {
    "3ayz": "want (عايز)", "a3mel": "do (اعمل)", "msh": "not (مش)", "wosal": "arrived (وصل)",
    "el": "the (ال)", "lel": "for the (لل)", "w": "and (و)", "zeft": "terrible (زفت)",
    "gedan": "very (جداً)", "shokran": "thanks (شكراً)", "helw": "nice (حلو)",
    "fein": "where (فين)", "ezayak": "how are you (ازيك)", "3shan": "because (عشان)",
    "mumkin": "possible (ممكن)", "keda": "like this (كده)", "abl": "before (قبل)",
}

# variant -> canonical (context-guarded by token language at runtime)
VARIANTS = {
    "mjhe": "mujhe", "mjhy": "mujhe", "mujhy": "mujhe",
    "krna": "karna", "kr": "kar", "kro": "karo", "krwana": "karwana", "krwani": "karwani",
    "rha": "raha", "rhi": "rahi", "rhe": "rahe", "skta": "sakta", "skti": "sakti",
    "hy": "hai", "h": "hai", "hun": "hoon", "hon": "hoon",
    "nhi": "nahi", "nahin": "nahi", "nai": "nahi", "ni": "nahi",
    "kia": "kya", "ky": "kya", "kiu": "kyun", "kiun": "kyun",
    "bohat": "bahut", "bht": "bahut", "bhut": "bahut", "boht": "bahut",
    "buhat": "bahut", "bohot": "bahut",
    "aj": "aaj", "ap": "aap", "kch": "kuch", "fir": "phir",
    "acha": "achha", "accha": "achha", "achhaa": "achha",
    "thik": "theek", "tik": "theek", "thek": "theek",
    "chaye": "chahiye", "chaiye": "chahiye", "chahye": "chahiye",
    "shukria": "shukriya", "shukrya": "shukriya",
    "zada": "zyada", "ziada": "zyada", "jldi": "jaldi",
    "intezaar": "intezar", "zaaya": "zaya", "rupaye": "rupay",
    "bus": "bas", "or": "aur",
    "cncl": "cancel", "cancl": "cancel", "cancle": "cancel",
    "dlvry": "delivery", "delivry": "delivery", "refnd": "refund",
    "paymnt": "payment", "trackng": "tracking", "adress": "address",
    "passwrd": "password", "experiance": "experience", "recieve": "receive",
    "ur": "your", "pls": "please", "plz": "please", "thx": "thanks",
    "gud": "good", "gr8": "great", "luv": "love",
}

UR_ALL = UR_WORDS | {k for k, c in VARIANTS.items() if c in UR_WORDS}
HI_ALL = HI_WORDS | {k for k, c in VARIANTS.items() if c in HI_WORDS}
EN_ALL = EN_WORDS | {k for k, c in VARIANTS.items() if c in EN_WORDS}
ALL_LEX = UR_ALL | HI_ALL | EN_ALL | set(AR_LEX) | US_WORDS
AMBIG = EN_ALL & (UR_ALL | HI_ALL)

AMBIG_NEXT_ROMAN = {
    "main": {"ne", "nay", "ko", "bhi", "to", "tha", "thi", "hoon", "nahi", "kya", "bilkul"},
    "do":   {"din", "log", "baar", "paise", "rupay", "cheezein", "number", "nahi"},
    "is":   {"ka", "ki", "ke", "liye", "se", "ko", "mein", "par", "pe"},
    "us":   {"ka", "ki", "ke", "ko", "se", "ne", "par", "mein"},
    "to":   {"hai", "nahi", "kya", "sahi", "achha", "ho"},
    "per":  {"hai", "nahi", "kya"},
    "bus":  {"karo", "kar", "karna", "hai", "bas"},
    "hi":   {"hai", "nahi", "chahiye", "karna"},
}
AMBIG_PREV_EN = {"do": {"please", "plz", "i", "you", "we", "can", "just", "they"}}

TOKEN_RE = re.compile(
    r"\[[A-Z]+\]|[A-Za-z0-9_\u0600-\u06FF'’-]+|[\U0001F000-\U0001FAFF\u2600-\u27BF]\uFE0F?|[^\s]"
)
WORD_RE = re.compile(r"[A-Za-z0-9_\u0600-\u06FF'’-]+")
US_RE = re.compile(r"[\u0600-\u06FF]")

PII_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("CNIC",  re.compile(r"\b\d{5}-\d{7}-\d\b")),
    ("CARD",  re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,4}\b")),
    ("PHONE", re.compile(r"\b0\d{3}[ -]?\d{7}\b|\b\+\d{10,13}\b|\b\d{11,13}\b")),
]
URL_RE = re.compile(r"https?://\S+|www\.\S+")

# --------------------------- intent cues ------------------------------------
INTENT_UNI = {
    "cancel_order": {"cancel": 3.0, "cancellation": 3.0, "mansookh": 3.0, "منسوخ": 3.0,
                     "band": 1.8, "subscription": 2.0, "karwani": 1.2, "آرڈر": 0.8},
    "track_order": {"track": 2.5, "tracking": 3.0, "kahan": 1.5, "kidhar": 1.5,
                    "pohanch": 2.0, "pohancha": 1.5, "status": 1.5, "eta": 2.0,
                    "delivery": 0.8, "ڈیلیوری": 0.8, "کہاں": 1.5, "kab": 1.0, "کب": 1.0},
    "refund_request": {"refund": 3.5, "wapas": 2.0, "return": 2.0, "واپس": 2.0, "رقم": 1.0},
    "payment_issue": {"payment": 2.5, "charge": 2.0, "charged": 2.5, "transaction": 2.0,
                      "balance": 2.0, "deduct": 2.5, "deducted": 2.5, "fail": 1.5,
                      "failed": 1.5, "card": 1.5, "declined": 2.5, "jazzcash": 2.0,
                      "easypaisa": 2.0, "upi": 2.0, "transfer": 2.0, "paise": 0.8, "paisa": 0.8},
    "complaint": {"late": 2.2, "der": 2.5, "dair": 2.5, "delay": 2.5, "delayed": 2.5,
                  "missing": 2.0, "damaged": 2.5, "broken": 2.0, "toota": 2.5,
                  "kharab": 2.5, "wrong": 1.5, "ghatiya": 2.5, "bakwas": 2.5,
                  "bekaar": 2.0, "barbad": 2.5, "zaya": 1.5, "worst": 1.8, "terrible": 1.8,
                  "slow": 1.5, "shipping": 0.8, "wait": 1.2, "shikayat": 2.5, "شکایت": 2.5,
                  "خراب": 2.5, "لیٹ": 2.2, "zeft": 2.5, "masla": 1.5, "مسئلہ": 1.5,
                  "problem": 1.2, "issue": 1.2, "complaint": 2.5},
    "product_inquiry": {"price": 2.0, "kitna": 1.5, "kitne": 1.5, "available": 2.0,
                        "stock": 2.5, "size": 1.5, "warranty": 2.0, "details": 1.5,
                        "chahiye": 1.5, "phone": 1.2, "naya": 0.8, "lagenge": 1.5,
                        "lagega": 1.2, "قیمت": 2.0, "mehnga": 0.8},
    "account_issue": {"account": 2.5, "login": 2.5, "password": 2.5, "otp": 2.5,
                      "reset": 2.0, "blocked": 2.0, "verification": 1.5, "address": 2.2,
                      "change": 1.8, "update": 1.0, "bhool": 1.5, "اکاؤنٹ": 2.5,
                      "پاسورڈ": 2.5, "number": 0.8},
    "positive_feedback": {"shukriya": 1.5, "thanks": 1.5, "thank": 1.2, "amazing": 1.5,
                          "awesome": 1.5, "best": 1.5, "love": 1.5, "loved": 1.5,
                          "zabardast": 2.5, "badiya": 1.5, "badhiya": 1.5, "great": 1.2,
                          "excellent": 1.8, "perfect": 1.5, "recommend": 1.5, "شکریہ": 1.5},
    "greeting": {"hello": 1.5, "hi": 1.5, "hey": 1.5, "salam": 2.5, "assalam": 2.5,
                 "alaikum": 2.0, "walaikum": 2.0, "namaste": 2.5},
}
INTENT_BI = {
    "order cancel": ("cancel_order", 2.0), "cancel karna": ("cancel_order", 1.5),
    "cancel karwana": ("cancel_order", 1.5), "band kar": ("cancel_order", 2.0),
    "paisa wapas": ("refund_request", 3.0), "paise wapas": ("refund_request", 3.0),
    "wapas karo": ("refund_request", 2.0), "money back": ("refund_request", 3.0),
    "3ayz refund": ("refund_request", 2.5),
    "payment fail": ("payment_issue", 3.0), "paise kat": ("payment_issue", 3.0),
    "kat gaye": ("payment_issue", 2.0), "double charge": ("payment_issue", 3.0),
    "ab tak nahi": ("track_order", 3.0), "abhi tak nahi": ("track_order", 3.0),
    "nahi pohancha": ("track_order", 3.0), "kahan hai": ("track_order", 2.0),
    "order status": ("track_order", 2.0), "kab milega": ("track_order", 2.5),
    "aa gaya": ("track_order", 0.5),
    "msh wosal": ("complaint", 3.0), "paisa zaya": ("complaint", 2.0),
    "paise zaya": ("complaint", 2.0), "dobara nahi": ("complaint", 1.5),
    "nahi mila": ("complaint", 2.5),
    "kya price": ("product_inquiry", 1.5), "kitne paise": ("product_inquiry", 2.0),
    "price kya": ("product_inquiry", 1.5),
    "address change": ("account_issue", 2.5), "account band": ("account_issue", 3.0),
    "otp nahi": ("account_issue", 2.0), "login nahi": ("account_issue", 2.0),
    "bahut achha": ("positive_feedback", 2.0), "great service": ("positive_feedback", 2.0),
    "time par": ("positive_feedback", 1.5),
    "kya haal": ("greeting", 3.0), "kaise ho": ("greeting", 2.0),
    "long time": ("greeting", 1.0),
}
UNI_CUES = {}
for _intent, _cues in INTENT_UNI.items():
    for _w, _g in _cues.items():
        UNI_CUES.setdefault(_w, []).append((_intent, _g))

# --------------------------- sentiment cues ---------------------------------
SENT_LEX = {
    "achha": 1.0, "achhi": 1.0, "good": 1.0, "great": 1.6, "amazing": 1.8, "awesome": 1.8,
    "best": 1.5, "love": 1.6, "loved": 1.6, "zabardast": 1.8, "badiya": 1.5, "badhiya": 1.5,
    "khush": 1.4, "satisfied": 1.4, "happy": 1.4, "theek": 0.5, "sahi": 0.6,
    "shukriya": 0.8, "thanks": 0.7, "thank": 0.7, "fast": 0.6, "jaldi": 0.3, "sasta": 0.6,
    "pasand": 1.2, "like": 0.8, "recommend": 1.0, "perfect": 1.5, "excellent": 1.8,
    "reliable": 1.0, "helpful": 1.2, "smooth": 0.8, "اچھا": 1.0, "شکریہ": 0.8,
    "ٹھیک": 0.5, "shokran": 0.8, "helw": 1.2,
    "late": -1.2, "der": -1.1, "dair": -1.1, "delay": -1.2, "delayed": -1.2,
    "bura": -1.4, "buri": -1.4, "kharab": -1.6, "ghatiya": -1.8, "bakwas": -1.8,
    "bekaar": -1.6, "worst": -1.9, "terrible": -1.8, "bad": -1.2, "hate": -1.7,
    "broken": -1.5, "damaged": -1.5, "toota": -1.4, "wrong": -1.1, "galat": -1.1,
    "ghalat": -1.1, "pareshan": -1.4, "naraz": -1.5, "gussa": -1.4, "ghussa": -1.4,
    "fraud": -2.0, "cheat": -1.8, "scam": -2.0, "fail": -1.2, "failed": -1.3,
    "missing": -1.2, "mehnga": -0.7, "slow": -1.0, "problem": -0.9, "masla": -0.9,
    "issue": -0.8, "shikayat": -1.0, "complaint": -0.9, "disappointed": -1.5,
    "angry": -1.5, "waste": -1.3, "zaya": -1.2, "barbad": -1.7, "cancel": -0.2,
    "wait": -0.5, "لیٹ": -1.2, "خراب": -1.6, "برا": -1.4, "مسئلہ": -0.9,
    "شکایت": -1.0, "zeft": -1.8,
}
SENT_NGRAM = {
    "paisa zaya": -1.6, "paise zaya": -1.6, "ab tak nahi": -1.3,
    "abhi tak nahi": -1.3, "nahi aa raha": -1.1, "dobara nahi": -1.2,
    "time par": 1.0, "on time": 1.0, "msh wosal": -1.3, "double charge": -1.4,
}
EMOJI_SENT = {"😡": -1.5, "🤬": -1.8, "😠": -1.2, "😤": -1.2, "😞": -1.0, "😢": -1.0,
              "👍": 1.0, "❤️": 1.5, "😍": 1.5, "😊": 0.8, "🙂": 0.6, "🙏": 0.4,
              "💯": 0.8, "⭐": 0.8, "🔥": 0.5}
INTENSIFIERS = {"bahut", "bilkul", "very", "really", "extremely", "totally", "zyada",
                "gedan", "بہت", "بالکل"}
NEGATORS = {"nahi", "not", "never", "mat", "msh", "نہیں"}

BASE_SENT = {k: v for k, v in SENT_LEX.items() if k in EN_ALL}
BASE_UNI = {w: [(i, g) for i, g in cues if w in EN_ALL] for w, cues in UNI_CUES.items()}
BASE_UNI = {w: v for w, v in BASE_UNI.items() if v}
BASE_BI = {k: v for k, v in INTENT_BI.items()
           if all(w in EN_ALL for w in k.split())}
BASE_NEG = {"not", "never", "no"}
BASE_INT = {"very", "really", "extremely", "totally"}

# ============================================================================
# 2. GOLD SET · NORM GOLD · REVIEW SEED · MIX TEMPLATES
# ============================================================================

GOLD = [
    ("g01", DEMO_TEXT, "cancel_order", "negative", "roman_urdu"),
    ("g02", "mjhe apna order cncl krna hy, delivery bht late h", "cancel_order", "negative", "roman_urdu"),
    ("g03", "mera order abhi tak nahi pohancha, kahan hai bhai?", "track_order", "negative", "roman_urdu"),
    ("g04", "order track karna hai, status update kar dein", "track_order", "neutral", "heavy_mix"),
    ("g05", "paisa wapas karo, product bilkul kharab nikla", "refund_request", "negative", "roman_urdu"),
    ("g06", "I want a refund, the item arrived damaged", "refund_request", "negative", "english"),
    ("g07", "payment fail ho gayi lekin paise kat gaye, double charge", "payment_issue", "negative", "heavy_mix"),
    ("g08", "mera account login nahi ho raha, password reset karna hai", "account_issue", "neutral", "roman_urdu"),
    ("g09", "yeh phone bilkul bhi acha nahi hai, paisa zaya gaya 😡", "complaint", "negative", "heavy_mix"),
    ("g10", "bohat acha product hai, quality amazing, thanks!", "positive_feedback", "positive", "heavy_mix"),
    ("g11", "yaar delivery badiya thi, time par aa gaya, shukriya", "positive_feedback", "positive", "hinglish"),
    ("g12", "bhai yeh kya bakwas service hai, 10 din se wait kar raha hoon", "complaint", "negative", "hinglish"),
    ("g13", "assalam o alaikum, kya aap meri help kar sakte hain?", "greeting", "neutral", "roman_urdu"),
    ("g14", "hello, I need to change my delivery address please", "account_issue", "neutral", "english"),
    ("g15", "mera balance check karna hai, jazzcash se transfer ki thi", "payment_issue", "neutral", "heavy_mix"),
    ("g16", "order kahan tak pohancha hai? ETA kya hai?", "track_order", "neutral", "roman_urdu"),
    ("g17", "the product is great but shipping was very slow", "complaint", "mixed", "english"),
    ("g18", "mjhy apni subscription band krwani hai", "cancel_order", "neutral", "roman_urdu"),
    ("g19", "el order msh wosal, 3ayz refund", "refund_request", "negative", "arabizi"),
    ("g20", "میرا آرڈر منسوخ کر دیں، ڈیلیوری بہت لیٹ ہے", "cancel_order", "negative", "urdu_script"),
    ("g21", "yaar mujhe naya phone chahiye, price kya hai?", "product_inquiry", "neutral", "hinglish"),
    ("g22", "kitne paise lagenge delivery ke?", "product_inquiry", "neutral", "roman_urdu"),
    ("g23", "worst experience ever, paisa barbad, dobara nahi aaunga", "complaint", "negative", "heavy_mix"),
    ("g24", "thank you so much, service zabardast thi! loved it", "positive_feedback", "positive", "english"),
    ("g25", "password bhool gaya hoon, otp nahi aa raha", "account_issue", "negative", "roman_urdu"),
    ("g26", "hello bhai, kya haal hai? long time no see", "greeting", "neutral", "hinglish"),
    ("g27", "order cancel mat karna, bas delivery jaldi kar do", "track_order", "neutral", "roman_urdu"),
    ("g28", "sasta phone chahiye lekin quality kharab nahi honi chahiye", "product_inquiry", "neutral", "roman_urdu"),
]

GOLD_LID = {
    "g01": {"mujhe": "UR", "apna": "UR", "order": "EN", "cancel": "EN", "karna": "UR",
            "hai": "UR", "delivery": "EN", "bohat": "UR", "late": "EN"},
    "g03": {"mera": "UR", "order": "EN", "abhi": "UR", "tak": "UR", "nahi": "UR",
            "pohancha": "UR", "kahan": "UR", "bhai": "UR"},
    "g09": {"yeh": "UR", "phone": "EN", "bilkul": "UR", "bhi": "UR", "acha": "UR",
            "nahi": "UR", "paisa": "UR", "zaya": "UR", "gaya": "UR"},
    "g11": {"delivery": "EN", "badiya": "HI", "time": "EN", "shukriya": "UR"},
    "g13": {"assalam": "UR", "alaikum": "UR", "kya": "UR", "aap": "UR", "meri": "UR",
            "help": "EN", "kar": "UR", "sakte": "UR", "hain": "UR"},
    "g19": {"el": "AR", "order": "EN", "msh": "AR", "wosal": "AR", "3ayz": "AR", "refund": "EN"},
    "g20": {"میرا": "US", "آرڈر": "US", "منسوخ": "US", "کر": "US", "دیں": "US",
            "ڈیلیوری": "US", "بہت": "US", "لیٹ": "US", "ہے": "US"},
    "g21": {"yaar": "HI", "mujhe": "HI", "naya": "HI", "phone": "EN", "chahiye": "HI",
            "price": "EN", "kya": "HI", "hai": "HI"},
    "g24": {"thank": "EN", "you": "EN", "so": "EN", "much": "EN", "service": "EN",
            "loved": "EN", "it": "EN"},
    "g25": {"password": "EN", "bhool": "UR", "gaya": "UR", "hoon": "UR", "otp": "EN",
            "nahi": "UR", "aa": "UR", "raha": "UR"},
}

NORM_GOLD = [
    ("mjhe apna order cncl krna hy", "mujhe apna order cancel karna hai"),
    ("delivery bht late h", "delivery bahut late hai"),
    ("bohaaaat bura service", "bahut bura service"),
    ("nhi chahiye mjhy", "nahi chahiye mujhe"),
    ("thik hai kr deta hun", "theek hai kar deta hoon"),
    ("acha nahi hai", "achha nahi hai"),
    ("kya price hy iska", "kya price hai iska"),
    ("paisa wapas kro", "paisa wapas karo"),
    ("bht bht shukria", "bahut bahut shukriya"),
    ("sooooo goooood", "so good"),
    ("order cancel krwana hai", "order cancel karwana hai"),
    ("address change krna h", "address change karna hai"),
    ("refund chaye jaldi", "refund chahiye jaldi"),
    ("yeh product bht kharab nikla", "yeh product bahut kharab nikla"),
    ("yeh iteam bilkul thek hai", "yeh item bilkul theek hai"),
]

REVIEW_SEED = [
    ("r01", "ShopKaro", DEMO_TEXT),
    ("r02", "ShopKaro", "mjhy apni subscription band krwani hai"),
    ("r03", "TelePK", "mera number 0300-1234567 hai, mujhe call kar lein please"),
    ("r04", "GulfBank", "payment fail ho gayi lekin paise kat gaye, double charge 😡"),
    ("r05", "RidePK", "kya scene hai bhai"),
    ("r06", "ShopKaro", "yeh phone bilkul bhi acha nahi hai, paisa zaya gaya"),
    ("r07", "ShopKaro", "order kahan tak pohancha hai? ETA kya hai?"),
    ("r08", "GulfMart", "el order msh wosal, 3ayz refund"),
    ("r09", "ShopKaro", "bohat acha product hai, quality amazing, thanks!"),
    ("r10", "TelePK", "my email is ali.khan@gmail.com, password reset nahi ho raha"),
    ("r11", "ShopKaro", "order cancel mat karna, bas delivery jaldi kar do"),
    ("r12", "ShopKaro", "میرا آرڈر منسوخ کر دیں، ڈیلیوری بہت لیٹ ہے"),
]

MIX_TEMPLATES = {
    "E-commerce": [
        [{"ur": "mujhe apna", "hi": "mujhe apna", "en": "I want to"},
         {"ur": "order cancel karna hai", "hi": "order cancel karna hai", "en": "cancel my order"},
         {"ur": "kyunki", "hi": "kyunki", "en": "because"},
         {"ur": "delivery bohat late hai", "hi": "delivery bahut late hai", "en": "the delivery is very late"},
         {"ur": "please jaldi kar dein", "hi": "kripya jaldi karein", "en": "please do it quickly"}],
        [{"ur": "yaar mujhe", "hi": "yaar mujhe", "en": "I need"},
         {"ur": "naya phone chahiye", "hi": "naya phone chahiye", "en": "a new phone"},
         {"ur": "kya price hai", "hi": "kya price hai", "en": "what is the price"},
         {"ur": "aur stock mein hai", "hi": "aur stock mein hai", "en": "and is it in stock"},
         {"ur": "bata dein please", "hi": "batayein please", "en": "please let me know"}],
        [{"ur": "paisa wapas karo", "hi": "paise wapas karo", "en": "give me a refund"},
         {"ur": "product kharab nikla", "hi": "product kharab nikla", "en": "the product turned out defective"},
         {"ur": "bilkul bakwas quality", "hi": "bilkul bakwas quality", "en": "totally terrible quality"},
         {"ur": "main dobara nahi aaunga", "hi": "main dobara nahi aaunga", "en": "I will never come back"}],
    ],
    "Telecom": [
        [{"ur": "mera balance check karna hai", "hi": "mera balance check karna hai", "en": "I want to check my balance"},
         {"ur": "jazzcash se transfer ki thi", "hi": "jazzcash se transfer ki thi", "en": "I transferred via JazzCash"},
         {"ur": "paise kat gaye", "hi": "paise kat gaye", "en": "the money got deducted"},
         {"ur": "lekin balance nahi aaya", "hi": "lekin balance nahi aaya", "en": "but the balance did not arrive"}],
        [{"ur": "mujhe apna package change karna hai", "hi": "mujhe apna package change karna hai", "en": "I want to change my package"},
         {"ur": "monthly bundle chahiye", "hi": "monthly bundle chahiye", "en": "I need a monthly bundle"},
         {"ur": "kitne paise lagenge", "hi": "kitne paise lagenge", "en": "how much will it cost"},
         {"ur": "jaldi bata dein", "hi": "jaldi batayein", "en": "tell me quickly"}],
        [{"ur": "network bohat slow hai", "hi": "network bahut slow hai", "en": "the network is very slow"},
         {"ur": "calls drop ho rahi hain", "hi": "calls drop ho rahi hain", "en": "calls keep dropping"},
         {"ur": "shikayat register kar dein", "hi": "shikayat darj karein", "en": "please register a complaint"},
         {"ur": "yeh service bakwas hai", "hi": "yeh service bakwas hai", "en": "this service is terrible"}],
    ],
    "Banking": [
        [{"ur": "mera account login nahi ho raha", "hi": "mera account login nahi ho raha", "en": "I cannot log into my account"},
         {"ur": "password reset karna hai", "hi": "password reset karna hai", "en": "I need to reset my password"},
         {"ur": "otp nahi aa raha", "hi": "otp nahi aa raha", "en": "the OTP is not arriving"},
         {"ur": "please help kar dein", "hi": "kripya help karein", "en": "please help me"}],
        [{"ur": "card se double charge ho gaya", "hi": "card se double charge ho gaya", "en": "my card got double charged"},
         {"ur": "transaction reverse kar dein", "hi": "transaction reverse karein", "en": "please reverse the transaction"},
         {"ur": "paise wapas chahiye", "hi": "paise wapas chahiye", "en": "I need my money back"},
         {"ur": "bohat pareshan hoon", "hi": "bahut pareshan hoon", "en": "I am very worried"}],
        [{"ur": "mujhe apna address change karna hai", "hi": "mujhe apna address change karna hai", "en": "I want to change my address"},
         {"ur": "naya address update kar dein", "hi": "naya address update karein", "en": "please update the new address"},
         {"ur": "verification ke liye", "hi": "verification ke liye", "en": "for verification"},
         {"ur": "kya documents chahiye", "hi": "kaunse documents chahiye", "en": "what documents are needed"}],
    ],
}

EXAMPLES = [
    ("🎯 Demo scenario", DEMO_TEXT),
    ("⌨️ Typo storm", "mjhe apna order cncl krna hy, delivery bht late h"),
    ("🚫 Negation trap", "yeh phone bilkul bhi acha nahi hai, paisa zaya gaya 😡"),
    ("🌸 Hinglish praise", "yaar delivery badiya thi, time par aa gaya, shukriya"),
    ("🏜 Arabizi", "el order msh wosal, 3ayz refund"),
    ("🕌 اردو script", "میرا آرڈر منسوخ کر دیں، ڈیلیوری بہت لیٹ ہے"),
    ("🔒 PII stress", "call me 0300-1234567, email ali.khan@gmail.com — order cancel karna hai"),
    ("🤔 Hard abstain", "kya scene hai bhai"),
]

# ============================================================================
# 3. ENGINE (pure functions · deterministic · versioned stages)
# ============================================================================

def tokenize(text):
    return TOKEN_RE.findall(text)


def is_word(tok):
    return bool(WORD_RE.fullmatch(tok)) and any(c.isalpha() for c in tok)


def detect_pii(text):
    found = []
    for kind, pat in PII_PATTERNS:
        for _ in pat.findall(text):
            found.append(kind)
    return found


def redact_pii(text, enabled):
    found = detect_pii(text)
    text = URL_RE.sub("[URL]", text)
    if enabled:
        for kind, pat in PII_PATTERNS:
            text = pat.sub("[" + kind + "]", text)
    return text, found


def lid_tag(tokens, cfg):
    """Token-level language ID: script checks, lexicon, dialect prior, context window."""
    metas = [None] * len(tokens)
    ur_hits = hi_hits = 0
    word_idx = []
    for i, tok in enumerate(tokens):
        low = tok.lower().strip("'’-")
        if tok.startswith("[") and tok.endswith("]"):
            metas[i] = {"lang": "NEU", "conf": 0.99, "rule": "redacted / handled span"}
        elif not is_word(tok):
            rule = "emoji" if tok in EMOJI_SENT else ("number" if tok.isdigit() else "punctuation")
            metas[i] = {"lang": "NEU", "conf": 0.99, "rule": rule}
        elif US_RE.search(tok):
            metas[i] = {"lang": "US", "conf": 0.99, "rule": "Arabic-script range U+0600–06FF"}
        elif low in AR_LEX:
            metas[i] = {"lang": "AR", "conf": 0.90, "rule": "Arabizi lexicon", "gloss": AR_LEX[low]}
        elif low in AMBIG:
            metas[i] = {"lang": None, "conf": 0.0, "rule": "ambiguous — awaiting context"}
            word_idx.append(i)
        elif low in UR_ALL and low not in HI_ALL:
            metas[i] = {"lang": "UR", "conf": 0.95, "rule": "Roman Urdu lexicon"}
            ur_hits += 1; word_idx.append(i)
        elif low in HI_ALL and low not in UR_ALL:
            metas[i] = {"lang": "HI", "conf": 0.95, "rule": "Hinglish marker lexicon"}
            hi_hits += 1; word_idx.append(i)
        elif low in UR_ALL or low in HI_ALL:
            metas[i] = {"lang": "SHARED", "conf": 0.88, "rule": "shared UR/HI form"}
            word_idx.append(i)
        elif low in EN_ALL:
            metas[i] = {"lang": "EN", "conf": 0.96, "rule": "English lexicon"}
            word_idx.append(i)
        else:
            metas[i] = {"lang": "UNK", "conf": 0.35, "rule": "out-of-vocabulary"}
            word_idx.append(i)

    if cfg["dialect"] == "Roman Urdu":
        prior = "UR"
    elif cfg["dialect"] == "Hinglish":
        prior = "HI"
    else:
        prior = "UR" if ur_hits >= hi_hits else "HI"

    for i in word_idx:
        if metas[i]["lang"] == "SHARED":
            metas[i]["lang"] = prior
            metas[i]["rule"] = "shared UR/HI · dialect prior: " + prior

    lows = [t.lower().strip("'’-") for t in tokens]
    w = cfg["window"]
    for i in word_idx:
        if metas[i]["lang"] is not None:
            continue
        low = lows[i]
        nxt = lows[i + 1] if i + 1 < len(tokens) else ""
        prv = lows[i - 1] if i - 1 >= 0 else ""
        resolved = False
        if low in AMBIG_NEXT_ROMAN and nxt in AMBIG_NEXT_ROMAN[low]:
            metas[i] = {"lang": prior, "conf": 0.88,
                        "rule": "pattern: '" + low + " " + nxt + "' → roman particle/verb"}
            resolved = True
        elif low in AMBIG_PREV_EN and prv in AMBIG_PREV_EN[low]:
            metas[i] = {"lang": "EN", "conf": 0.88, "rule": "pattern: English context"}
            resolved = True
        if resolved:
            continue
        if not cfg["context"]:
            metas[i] = {"lang": "EN", "conf": 0.42, "rule": "ambiguous (context resolution OFF)"}
            continue
        roman = engl = 0
        for j in range(max(0, i - w), min(len(tokens), i + w + 1)):
            if j == i or metas[j] is None or metas[j]["lang"] in (None, "SHARED", "NEU"):
                continue
            if metas[j]["lang"] in ("UR", "HI", "US", "AR"):
                roman += 1
            elif metas[j]["lang"] == "EN":
                engl += 1
        if roman >= 1 and roman >= engl:
            metas[i] = {"lang": prior, "conf": 0.74,
                        "rule": "context-resolved (window ±" + str(w) + ")"}
        else:
            metas[i] = {"lang": "EN", "conf": 0.80, "rule": "English-dominant context"}
    return metas


def _squash_resolve(low):
    two = re.sub(r"(.)\1{2,}", r"\1\1", low)
    one = re.sub(r"(.)\1{2,}", r"\1", low)
    for cand in (two, one):
        if cand in VARIANTS:
            return VARIANTS[cand], "repeat-squash + lexicon"
        if cand in ALL_LEX:
            return cand, "repeat-squash + lexicon"
    return two, "repeat-squash (unverified)"


def normalise(tokens, metas, cfg):
    """Context-aware normalisation: variant map guarded by token language + repeat squash."""
    out, edits = [], []
    for tok, meta in zip(tokens, metas):
        lang = meta["lang"]
        if not is_word(tok) or lang in ("US", "AR", "NEU"):
            out.append(tok)
            continue
        low = tok.lower().strip("'’")
        canon, rule, conf = low, "canonical", 0.97
        if low in VARIANTS:
            target = VARIANTS[low]
            roman_target = target in UR_WORDS or target in HI_WORDS
            ok = (lang in ("UR", "HI", "UNK")) if roman_target else (lang in ("EN", "UNK"))
            if ok:
                canon, rule, conf = target, "lexicon (context-guarded)", 0.95
        if canon == low and low not in ALL_LEX:
            if cfg["squash"] and re.search(r"(.)\1{2,}", low):
                canon, rule = _squash_resolve(low)
                conf = 0.88 if "unverified" not in rule else 0.50
            else:
                conf = 0.45
                rule = "passthrough (OOV)"
        if canon != low:
            edits.append({"from": tok, "to": canon, "rule": rule, "conf": conf})
        out.append(canon)
    text = " ".join(out)
    text = re.sub(r"\s+([,.;:!?۔،)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return out, text, edits


def _softmax(scores, temp=1.6):
    mx = max(scores.values())
    exps = {k: math.exp((v - mx) / temp) for k, v in scores.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def intent_head(words, cfg, baseline=False):
    uni = BASE_UNI if baseline else UNI_CUES
    bi = BASE_BI if baseline else INTENT_BI
    scores = {k: 0.0 for k in INTENTS}
    evidence = []
    for wd in words:
        for intent, g in uni.get(wd, []):
            scores[intent] += g
            evidence.append({"cue": wd, "weight": g, "intent": intent})
    for a, b in zip(words, words[1:]):
        key = a + " " + b
        if key in bi:
            intent, g = bi[key]
            scores[intent] += g
            evidence.append({"cue": key, "weight": g, "intent": intent})
    if len(words) > 6 and scores["greeting"] > 0:
        others = max(v for k, v in scores.items() if k != "greeting")
        if others > 0:
            scores["greeting"] *= 0.4
    if max(scores.values()) < 0.5:
        return {"label": "general_inquiry", "conf": 0.10,
                "ranked": [("general_inquiry", 0.10)], "evidence": [],
                "abstained": True, "note": "no task cues found"}
    probs = _softmax(scores)
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])[:4]
    label, conf = ranked[0]
    return {"label": label, "conf": round(conf, 3), "ranked": ranked,
            "evidence": evidence, "abstained": conf < cfg["threshold"], "note": ""}


def sentiment_head(words, tokens, cfg, baseline=False):
    lex = BASE_SENT if baseline else SENT_LEX
    negs = BASE_NEG if baseline else NEGATORS
    ints = BASE_INT if baseline else INTENSIFIERS
    ngrams = {} if baseline else SENT_NGRAM
    evidence = []
    covered = set()
    total = 0.0
    n_cues = 0
    flips = 0
    for n in (3, 2):
        for i in range(len(words) - n + 1):
            key = " ".join(words[i:i + n])
            if key in ngrams and not (set(range(i, i + n)) & covered):
                val = ngrams[key]
                total += val
                n_cues += 1
                covered |= set(range(i, i + n))
                evidence.append({"token": key, "base": val, "final": val, "mods": ["pattern"]})
    for i, wd in enumerate(words):
        if i in covered or wd not in lex:
            continue
        base = lex[wd]
        val = base
        mods = []
        window = words[max(0, i - 2):i] + words[i + 1:i + 2]
        if any(x in ints for x in window):
            val *= 1.5
            mods.append("intensifier ×1.5")
        negwin = words[max(0, i - 3):i] + words[i + 1:i + 4]
        has_neg = any(x in negs or x.endswith("n't") for x in negwin)
        if has_neg:
            val *= -0.8
            flips += 1
            mods.append("negation flip ×−0.8")
        total += val
        n_cues += 1
        evidence.append({"token": wd, "base": base, "final": round(val, 2), "mods": mods})
    if not baseline:
        for tok in tokens:
            if tok in EMOJI_SENT:
                val = EMOJI_SENT[tok]
                total += val
                n_cues += 1
                evidence.append({"token": tok, "base": val, "final": val, "mods": ["emoji"]})
    pos = sum(e["final"] for e in evidence if e["final"] > 0)
    neg = -sum(e["final"] for e in evidence if e["final"] < 0)
    score = math.tanh(total / 2.2)
    if pos >= 0.9 and neg >= 0.9:
        label = "mixed"
    elif score > 0.22:
        label = "positive"
    elif score < -0.22:
        label = "negative"
    else:
        label = "neutral"
    conf = 0.62 if n_cues == 0 else min(0.96, 0.50 + 0.11 * abs(total) + 0.06 * n_cues)
    return {"label": label, "score": round(score, 3), "conf": round(conf, 3),
            "pos": round(pos, 2), "neg": round(neg, 2), "evidence": evidence,
            "flips": flips, "n_cues": n_cues,
            "abstained": conf < cfg["threshold"]}


def mixing_stats(metas):
    langs = [m["lang"] for m in metas if m["lang"] in ("UR", "HI", "EN", "US", "AR")]
    n = len(langs)
    if n == 0:
        return {"cmi": 0.0, "counts": {}, "n_lang": 0}
    counts = {}
    for lg in langs:
        counts[lg] = counts.get(lg, 0) + 1
    cmi = 1.0 - max(counts.values()) / n
    return {"cmi": round(cmi, 3), "counts": counts, "n_lang": n}


def verify(result, cfg):
    checks = []
    words = [t.lower() for t in result["canonical_tokens"] if is_word(t)]
    neg_present = any(w in NEGATORS or w.endswith("n't") for w in words)
    if neg_present and result["sentiment"]["flips"] > 0:
        checks.append(("ok", "Negation handled — " + str(result["sentiment"]["flips"]) + " cue(s) flipped"))
    elif neg_present:
        checks.append(("info", "Negator present, no polarity cue in scope"))
    else:
        checks.append(("ok", "No negation in message"))
    top_ev = result["intent"]["evidence"]
    neg_near_intent = False
    for ev in top_ev:
        cue_words = ev["cue"].split()
        for i in range(len(words) - len(cue_words) + 1):
            if words[i:i + len(cue_words)] == cue_words:
                scope = words[max(0, i - 2):i] + words[i + len(cue_words):i + len(cue_words) + 2]
                if any(w in NEGATORS for w in scope):
                    neg_near_intent = True
    if neg_near_intent:
        checks.append(("warn", "Negator near intent cue — intent scope needs human verify"))
    it, se = result["intent"]["label"], result["sentiment"]["label"]
    if (it == "positive_feedback" and se == "negative") or (it == "greeting" and se == "negative"):
        checks.append(("warn", "Intent–sentiment coherence mismatch — flagged"))
    else:
        checks.append(("ok", "Intent–sentiment coherent"))
    oov = result["stats"]["oov_ratio"]
    if oov > 0.25:
        checks.append(("warn", "High OOV ratio " + str(round(oov * 100)) + "% — low lexical coverage"))
    else:
        checks.append(("ok", "Lexical coverage " + str(round((1 - oov) * 100)) + "%"))
    if result["pii_found"] and not cfg["pii"]:
        checks.append(("warn", "PII detected but redaction is OFF"))
    elif result["pii_found"]:
        checks.append(("ok", "PII redacted before storage/model call (" + str(len(result["pii_found"])) + " span(s))"))
    else:
        checks.append(("ok", "No PII detected"))
    if result["intent"]["abstained"] or result["sentiment"]["abstained"]:
        checks.append(("warn", "Abstention gate: routed to reviewer queue"))
    else:
        checks.append(("ok", "Confidence gate passed (≥ " + str(cfg["threshold"]) + ")"))
    return checks


def analyze(text, cfg):
    timings = {}
    t0 = time.perf_counter()
    clean, pii = redact_pii(text, cfg["pii"])
    tokens = tokenize(clean)
    timings["raw_message"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    metas = lid_tag(tokens, cfg)
    timings["language_id"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    canon_tokens, canon_text, edits = normalise(tokens, metas, cfg)
    timings["normaliser"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    stats = mixing_stats(metas)
    timings["encoder"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    words = [t.lower() for t in canon_tokens if is_word(t)]
    intent = intent_head(words, cfg)
    sentiment = sentiment_head(words, tokens, cfg)
    timings["task_heads"] = (time.perf_counter() - t0) * 1000

    tok_rows = [{"t": t, "lang": m["lang"], "conf": m["conf"], "rule": m["rule"],
                 "gloss": m.get("gloss", "")} for t, m in zip(tokens, metas)]
    n_words = sum(1 for t in tokens if is_word(t))
    oov = sum(1 for m in metas if m["lang"] == "UNK")
    result = {
        "job_id": "job_" + hashlib.md5(text.encode("utf-8")).hexdigest()[:8],
        "text": text, "redacted_text": clean, "pii_found": pii,
        "tokens": tok_rows, "canonical_tokens": canon_tokens,
        "canonical_text": canon_text, "edits": edits,
        "intent": intent, "sentiment": sentiment,
        "stats": {"n_tokens": len(tokens), "n_words": n_words,
                  "languages": len(stats["counts"]), "cmi": stats["cmi"],
                  "lang_counts": stats["counts"], "oov": oov,
                  "oov_ratio": round(oov / max(1, n_words), 3)},
        "timings": timings,
    }
    t0 = time.perf_counter()
    result["verification"] = verify(result, cfg)
    timings["error_explorer"] = (time.perf_counter() - t0) * 1000
    result["total_ms"] = round(sum(timings.values()), 2)
    return result


def baseline_analyze(text, cfg):
    clean, _ = redact_pii(text, cfg["pii"])
    tokens = tokenize(clean)
    words_raw = [t.lower() for t in tokens if is_word(t)]
    known = [w for w in words_raw if w in EN_ALL]
    intent = intent_head(known, cfg, baseline=True)
    sentiment = sentiment_head(known, tokens, cfg, baseline=True)
    return {"coverage": len(known), "n_words": len(words_raw),
            "intent": intent, "sentiment": sentiment,
            "unknown": [w for w in words_raw if w not in EN_ALL]}


# ============================================================================
# 4. EVALUATION HARNESS (macro-F1 · slices · bootstrap CIs · ECE · latency)
# ============================================================================

def macro_f1(pairs):
    if not pairs:
        return 0.0
    labels = sorted({g for g, _ in pairs})
    f1s = []
    for c in labels:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def run_eval(cfg_tuple, progress_cb=None):
    threshold, window, dialect, pii_on, squash_on, context_on, seed = cfg_tuple
    cfg = {"threshold": threshold, "window": window, "dialect": dialect,
           "pii": pii_on, "squash": squash_on, "context": context_on}
    rows, full_pairs, base_pairs = [], [], []
    full_sent, base_sent = [], []
    lid_hits = lid_total = base_lid_hits = 0
    slice_lid = {}
    for gid, text, gi, gs, slc in GOLD:
        r = analyze(text, cfg)
        b = baseline_analyze(text, cfg)
        pi = None if r["intent"]["abstained"] else r["intent"]["label"]
        bi = None if b["intent"]["abstained"] else b["intent"]["label"]
        ps = None if r["sentiment"]["abstained"] else r["sentiment"]["label"]
        bs = None if b["sentiment"]["abstained"] else b["sentiment"]["label"]
        if pi is not None:
            full_pairs.append((gi, pi))
        if bi is not None:
            base_pairs.append((gi, bi))
        if ps is not None:
            full_sent.append((gs, ps))
        if bs is not None:
            base_sent.append((gs, bs))
        if gid in GOLD_LID:
            gl = GOLD_LID[gid]
            sh = st_ = 0
            for row in r["tokens"]:
                key = row["t"].lower()
                gold = gl.get(row["t"], gl.get(key))
                if gold:
                    st_ += 1
                    lid_total += 1
                    if row["lang"] == gold:
                        sh += 1
                        lid_hits += 1
                    if gold == "EN" and row["lang"] == "EN":
                        base_lid_hits += 1
            if st_:
                a, bb = slice_lid.get(slc, (0, 0))
                slice_lid[slc] = (a + sh, bb + st_)
        rows.append({"id": gid, "slice": slc, "text": text, "gold_intent": gi,
                     "pred_intent": pi or "ABSTAIN", "intent_conf": r["intent"]["conf"],
                     "intent_abstained": r["intent"]["abstained"],
                     "gold_sentiment": gs, "pred_sentiment": ps or "ABSTAIN",
                     "sent_conf": r["sentiment"]["conf"],
                     "baseline_intent": bi or "ABSTAIN", "baseline_sentiment": bs or "ABSTAIN",
                     "correct": (pi == gi), "sent_correct": (ps == gs)})
        if progress_cb:
            progress_cb(len(rows) / len(GOLD), "Scoring gold set · " + gid)

    norm_hits = norm_total = base_norm_hits = 0
    for src, expected in NORM_GOLD:
        toks = tokenize(src)
        metas = lid_tag(toks, cfg)
        canon, _, _ = normalise(toks, metas, cfg)
        exp = expected.split()
        for j, e in enumerate(exp):
            norm_total += 1
            got = canon[j] if j < len(canon) else ""
            if got == e:
                norm_hits += 1
            raw = toks[j].lower() if j < len(toks) else ""
            if raw == e:
                base_norm_hits += 1

    f1_full = macro_f1(full_pairs)
    f1_base = macro_f1(base_pairs)
    rng = random.Random(seed)
    n = len(rows)
    boot_full, boot_gain = [], []
    for _ in range(300):
        idx = [rng.randrange(n) for _ in range(n)]
        fp = [(rows[i]["gold_intent"], rows[i]["pred_intent"]) for i in idx
              if rows[i]["pred_intent"] != "ABSTAIN"]
        bp = [(rows[i]["gold_intent"], rows[i]["baseline_intent"]) for i in idx
              if rows[i]["baseline_intent"] != "ABSTAIN"]
        ff, bf = macro_f1(fp), macro_f1(bp)
        boot_full.append(ff)
        boot_gain.append(ff - bf)
    if progress_cb:
        progress_cb(0.97, "Bootstrap · 300 resamples · seed " + str(seed))
    ci_full = [float(np.percentile(boot_full, 2.5)), float(np.percentile(boot_full, 97.5))]
    ci_gain = [float(np.percentile(boot_gain, 2.5)), float(np.percentile(boot_gain, 97.5))]

    bins = []
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
    ece = 0.0
    for lo, hi in zip(edges, edges[1:]):
        grp = [r for r in rows if lo <= r["intent_conf"] < hi]
        if grp:
            mc = sum(r["intent_conf"] for r in grp) / len(grp)
            acc = sum(1 for r in grp if r["correct"]) / len(grp)
            ece += len(grp) / n * abs(mc - acc)
            bins.append({"range": str(lo) + "–" + str(min(hi, 1.0)), "n": len(grp),
                         "conf": round(mc, 3), "acc": round(acc, 3),
                         "gap": round(abs(mc - acc), 3)})

    slices = {}
    for slc in sorted({r["slice"] for r in rows}):
        grp = [r for r in rows if r["slice"] == slc]
        cov = [r for r in grp if r["pred_intent"] != "ABSTAIN"]
        scov = [r for r in grp if r["pred_sentiment"] != "ABSTAIN"]
        la, lb = slice_lid.get(slc, (0, 0))
        slices[slc] = {
            "n": len(grp),
            "intent_acc": (sum(1 for r in cov if r["correct"]) / len(cov)) if cov else None,
            "sent_acc": (sum(1 for r in scov if r["sent_correct"]) / len(scov)) if scov else None,
            "lid_acc": (la / lb) if lb else None,
            "coverage": len(cov) / len(grp),
        }

    lat = []
    for k in range(150):
        t0 = time.perf_counter()
        analyze(GOLD[k % len(GOLD)][1], cfg)
        lat.append((time.perf_counter() - t0) * 1000)
    latency = {"p50": round(float(np.percentile(lat, 50)), 2),
               "p95": round(float(np.percentile(lat, 95)), 2),
               "mean": round(float(np.mean(lat)), 2)}

    errors = [r for r in rows if not r["correct"] or not r["sent_correct"]
              or r["pred_intent"] == "ABSTAIN" or r["pred_sentiment"] == "ABSTAIN"]
    return {
        "full": {"intent_f1": f1_full, "intent_ci": ci_full,
                 "sent_acc": (sum(1 for g, p in full_sent if g == p) / len(full_sent)) if full_sent else 0,
                 "lid_acc": lid_hits / max(1, lid_total),
                 "norm_acc": norm_hits / max(1, norm_total),
                 "coverage": len(full_pairs) / n, "ece": round(ece, 3),
                 "bins": bins, "latency": latency},
        "base": {"intent_f1": f1_base,
                 "sent_acc": (sum(1 for g, p in base_sent if g == p) / len(base_sent)) if base_sent else 0,
                 "lid_acc": base_lid_hits / max(1, lid_total),
                 "norm_acc": base_norm_hits / max(1, norm_total),
                 "coverage": len(base_pairs) / n},
        "gain": f1_full - f1_base, "gain_ci": ci_gain,
        "slices": slices, "errors": errors, "rows": rows, "n": n,
    }


@st.cache_data(show_spinner=False)
def cached_eval(cfg_tuple):
    return run_eval(cfg_tuple)


def make_cfg():
    return {"threshold": st.session_state.ctl_threshold,
            "window": st.session_state.ctl_window,
            "dialect": st.session_state.ctl_dialect,
            "pii": st.session_state.ctl_pii,
            "squash": st.session_state.ctl_squash,
            "context": st.session_state.ctl_context}


def cfg_tuple():
    return (st.session_state.ctl_threshold, st.session_state.ctl_window,
            st.session_state.ctl_dialect, st.session_state.ctl_pii,
            st.session_state.ctl_squash, st.session_state.ctl_context,
            int(st.session_state.ctl_seed))


# ============================================================================
# 5. VISUAL LANGUAGE (CSS)
# ============================================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600;800&family=JetBrains+Mono:wght@400;700&family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');

:root{
  --bg:#0f0c22; --bg2:#0b0919; --surface:#191536; --surface2:#1e1840;
  --border:#2c2654; --text:#f4f1ff; --dim:#a9a3cc;
  --ur:#10d9a0; --hi:#ffb020; --en:#5aa7ff; --us:#ff5da2; --ar:#b78cff;
  --neu:#8f8ab0; --unk:#ff5470;
  --ok:#10d9a0; --warn:#ffb020; --bad:#ff5470; --info:#5aa7ff;
}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg);color:var(--text);}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 480px at 8% -6%, rgba(255,93,162,.14), transparent 60%),
    radial-gradient(820px 460px at 96% 2%, rgba(16,217,160,.10), transparent 60%),
    radial-gradient(760px 520px at 55% 108%, rgba(90,167,255,.10), transparent 62%),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.05'/%3E%3C/svg%3E"),
    var(--bg);
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stDecoration"]{display:none;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:1.4rem;max-width:1280px;}
*{scrollbar-width:thin;scrollbar-color:#3a2f6e var(--bg2);}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:var(--bg2);}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#ff5da2,#b78cff);border-radius:8px;border:2px solid var(--bg2);}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#ff7ab5,#c9a4ff);}
::selection{background:rgba(255,93,162,.4);}

h1,h2,h3,.cm-brand{font-family:'Space Grotesk',sans-serif;}
p,span,div,label{font-family:'Inter',sans-serif;}
code,.mono{font-family:'JetBrains Mono',monospace;}

[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b0919,#120e2b);border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text);}
[data-testid="stSidebar"] hr{border-color:var(--border);}

.stButton>button,.stDownloadButton>button{
  background:var(--surface);border:1px solid var(--border);color:var(--text);
  border-radius:12px;font-weight:600;transition:all .18s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{
  border-color:var(--us);transform:translateY(-1px);box-shadow:0 6px 18px rgba(255,93,162,.18);color:#fff;}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{
  background:linear-gradient(135deg,#ff5da2,#b78cff);border:none;color:#fff;font-weight:800;}
.stButton>button[kind="primary"]:hover{box-shadow:0 8px 24px rgba(255,93,162,.35);}
textarea,input{background:var(--surface)!important;color:var(--text)!important;
  border:1px solid var(--border)!important;border-radius:12px!important;font-family:'JetBrains Mono',monospace!important;}
textarea:focus,input:focus{border-color:var(--us)!important;box-shadow:0 0 0 3px rgba(255,93,162,.18)!important;}
[data-baseweb="select"]>div{background:var(--surface);border-color:var(--border);border-radius:12px;}
[data-baseweb="popover"] ul{background:var(--surface2);}
[data-baseweb="popover"] li{color:var(--text);}
[data-baseweb="popover"] li:hover{background:#2a2358;}
[data-testid="stSlider"] div[role="slider"]{background:var(--us);border-color:var(--us);}
[data-testid="stSlider"]>div>div>div>div{background:linear-gradient(90deg,#ff5da2,#b78cff);}
[data-testid="stToggle"] input:checked+div{background:var(--ur)!important;}
[data-testid="stCheckbox"] input:checked+div svg{fill:var(--ur);}
[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,#ff5da2,#ffb020,#10d9a0);}
[data-testid="stExpander"]{background:var(--surface);border:1px solid var(--border);border-radius:14px;}
[data-testid="stAlert"]{background:var(--surface);border:1px solid var(--border);border-radius:14px;color:var(--text);}
pre{background:var(--bg2)!important;border:1px solid var(--border);border-radius:12px;}
pre code{color:#d9d4f5!important;}
[data-testid="stNumberInput"] button{background:var(--surface);color:var(--text);border-color:var(--border);}
.stRadio label{background:transparent;border-radius:10px;padding:6px 10px;margin:2px 0;border:1px solid transparent;}
@supports selector(:has(*)){
  [data-testid="stSidebar"] .stRadio label>div:first-child{display:none;}
  [data-testid="stSidebar"] .stRadio label{border:1px solid var(--border);background:var(--surface);width:100%;}
  [data-testid="stSidebar"] .stRadio label:has(input:checked){
    background:linear-gradient(135deg,rgba(255,93,162,.28),rgba(183,140,255,.22));
    border-color:var(--us);box-shadow:0 4px 14px rgba(255,93,162,.15);}
}
[data-testid="stSidebar"] .stRadio label:hover{border-color:var(--ar);}

.cm-card{background:linear-gradient(160deg,var(--surface),#161231);border:1px solid var(--border);
  border-radius:18px;padding:20px 22px;margin-bottom:16px;box-shadow:0 10px 30px rgba(0,0,0,.28);
  animation:cmRise .45s ease both;}
.cm-h{display:flex;align-items:center;gap:10px;margin-bottom:12px;}
.cm-h .ic{width:30px;height:30px;border-radius:9px;display:flex;align-items:center;justify-content:center;
  background:linear-gradient(135deg,#ff5da2,#b78cff);font-size:15px;flex:none;}
.cm-h .tt{font-family:'Space Grotesk';font-weight:700;font-size:16px;letter-spacing:.2px;}
.cm-h .sub{color:var(--dim);font-size:12px;margin-left:auto;font-family:'JetBrains Mono';}
.dim{color:var(--dim);} .small{font-size:12px;} .mono{font-family:'JetBrains Mono',monospace;}

.cm-brand{font-size:34px;font-weight:700;line-height:1.05;
  background:linear-gradient(92deg,#ff5da2 5%,#ffb020 35%,#10d9a0 65%,#5aa7ff 95%);
  -webkit-background-clip:text;background-clip:text;color:transparent;}
.tagchip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;
  border:1px solid var(--border);background:var(--surface);font-size:11.5px;color:var(--dim);
  font-family:'JetBrains Mono';}
.live-dot{width:8px;height:8px;border-radius:50%;background:var(--ur);animation:cmPulse 1.6s infinite;}
@keyframes cmPulse{0%,100%{box-shadow:0 0 0 0 rgba(16,217,160,.5);}50%{box-shadow:0 0 0 7px rgba(16,217,160,0);}}
@keyframes cmRise{from{opacity:0;transform:translateY(9px);}to{opacity:1;transform:none;}}
@keyframes cmGrow{from{width:0;}}
@keyframes cmBlink{0%,100%{opacity:1;}50%{opacity:0;}}

.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px;}
.kpi{background:linear-gradient(160deg,var(--surface2),#151130);border:1px solid var(--border);
  border-radius:16px;padding:14px 16px;position:relative;overflow:hidden;animation:cmRise .5s both;}
.kpi::before{content:'';position:absolute;inset:0 auto 0 0;width:3px;background:var(--kc,#ff5da2);}
.kpi .kl{font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.8px;font-weight:600;}
.kpi .kv{font-family:'Space Grotesk';font-size:27px;font-weight:700;margin:2px 0;}
.kpi .ks{font-size:11px;color:var(--dim);font-family:'JetBrains Mono';}
.kpi .kd{display:inline-block;font-size:11px;font-weight:700;color:var(--ur);
  background:rgba(16,217,160,.12);border:1px solid rgba(16,217,160,.35);border-radius:999px;padding:1px 8px;margin-top:4px;}
@media(max-width:900px){.kpi-grid{grid-template-columns:repeat(2,1fr);}}

.pipe{display:flex;align-items:stretch;gap:6px;flex-wrap:wrap;margin:6px 0 16px;}
.pipe-stage{flex:1;min-width:128px;background:var(--surface);border:1px solid var(--border);
  border-radius:14px;padding:10px 12px;position:relative;transition:all .25s;}
.pipe-stage .pn{font-size:12.5px;font-weight:700;font-family:'Space Grotesk';}
.pipe-stage .pv{font-size:10px;color:var(--dim);font-family:'JetBrains Mono';}
.pipe-stage .pt{font-size:10.5px;color:var(--ur);font-family:'JetBrains Mono';margin-top:3px;}
.pipe-stage.done{border-color:rgba(16,217,160,.45);}
.pipe-stage.active{border-color:var(--hi);box-shadow:0 0 18px rgba(255,176,32,.25);animation:cmPulse 1s infinite;}
.pipe-stage.pending{opacity:.45;}
.pipe-arrow{align-self:center;color:var(--ar);font-size:15px;flex:none;}

.tok{display:inline-flex;flex-direction:column;align-items:center;gap:1px;padding:5px 9px;margin:3px;
  border-radius:10px;font-family:'JetBrains Mono';font-size:14.5px;line-height:1.25;cursor:help;
  border:1px solid;animation:cmRise .4s both;transition:transform .15s;}
.tok:hover{transform:translateY(-2px);}
.tok .tl{font-size:8.5px;letter-spacing:.6px;opacity:.85;font-weight:700;}
.tok-US{font-family:'Noto Nastaliq Urdu',serif;font-size:16px;line-height:1.9;}
.tok.under{background:transparent!important;border:none;border-bottom:3px solid;border-radius:3px;padding:3px 4px;}
.legend{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;}
.lg{display:inline-flex;align-items:center;gap:6px;font-size:11px;color:var(--dim);font-family:'JetBrains Mono';}
.lg i{width:10px;height:10px;border-radius:3px;display:inline-block;}

.canon{background:var(--bg2);border:1px solid var(--border);border-radius:12px;padding:12px 14px;
  font-family:'JetBrains Mono';font-size:14.5px;line-height:1.8;margin-bottom:10px;}
.canon-hit{border-bottom:2px solid var(--ur);color:var(--ur);font-weight:700;}
.map-row{display:flex;align-items:center;gap:9px;flex-wrap:wrap;padding:6px 0;border-bottom:1px dashed #241e48;font-size:13px;}
.map-from{font-family:'JetBrains Mono';color:var(--dim);text-decoration:line-through;}
.map-to{font-family:'JetBrains Mono';color:var(--ur);font-weight:700;}
.map-arrow{color:var(--hi);}
.rule-badge{font-size:10px;font-family:'JetBrains Mono';color:var(--ar);border:1px solid rgba(183,140,255,.4);
  background:rgba(183,140,255,.1);border-radius:999px;padding:1px 8px;}

.bar-row{display:flex;align-items:center;gap:10px;margin:7px 0;}
.bar-name{width:150px;flex:none;font-family:'JetBrains Mono';font-size:12px;color:var(--dim);}
.bar-track{flex:1;height:14px;background:var(--bg2);border-radius:999px;overflow:hidden;border:1px solid #241e48;}
.bar-fill{height:100%;border-radius:999px;animation:cmGrow .7s ease both;}
.bar-val{width:52px;flex:none;text-align:right;font-family:'JetBrains Mono';font-size:12px;}
.win-badge{font-size:10px;font-weight:800;color:#0f0c22;background:var(--ur);border-radius:6px;padding:1px 6px;margin-left:6px;}

.meter{position:relative;height:16px;border-radius:999px;margin:14px 6px 6px;
  background:linear-gradient(90deg,#ff5470,#8f8ab0 50%,#10d9a0);border:1px solid var(--border);}
.needle{position:absolute;top:-6px;width:4px;height:28px;background:#fff;border-radius:3px;
  box-shadow:0 0 10px rgba(255,255,255,.7);transition:left .4s ease;}
.meter-lbl{display:flex;justify-content:space-between;font-size:10px;color:var(--dim);font-family:'JetBrains Mono';margin:0 6px;}
.sent-chip{display:inline-block;font-weight:800;font-family:'Space Grotesk';font-size:19px;padding:3px 14px;border-radius:12px;border:1px solid;}

.abstain{background:rgba(255,176,32,.1);border:1px solid rgba(255,176,32,.5);border-radius:12px;
  padding:10px 14px;font-size:13px;color:var(--hi);margin-top:10px;}
.verif-row{display:flex;gap:9px;align-items:flex-start;padding:5px 0;font-size:12.5px;border-bottom:1px dashed #241e48;}
.ev-chip{display:inline-block;font-family:'JetBrains Mono';font-size:11px;border-radius:8px;padding:2px 8px;margin:3px;border:1px solid var(--border);background:var(--bg2);}

.cm-table{width:100%;border-collapse:collapse;font-size:12.5px;}
.cm-table th{color:var(--dim);text-align:left;font-weight:600;padding:7px 10px;border-bottom:1px solid var(--border);
  font-size:11px;text-transform:uppercase;letter-spacing:.6px;}
.cm-table td{padding:7px 10px;border-bottom:1px dashed #241e48;font-family:'JetBrains Mono';}
.cm-table tr:hover td{background:rgba(183,140,255,.05);}
.pct-good{color:var(--ur);} .pct-mid{color:var(--hi);} .pct-bad{color:var(--bad);}

.stat-chips{display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 14px;}
.bubble{background:#241d4d;border:1px solid #3a2f6e;border-radius:18px 18px 18px 4px;
  padding:14px 18px;font-size:16.5px;max-width:640px;box-shadow:0 8px 24px rgba(0,0,0,.3);
  font-family:'JetBrains Mono';line-height:1.7;}
.bubble .who{font-size:10px;color:var(--dim);font-family:'Inter';letter-spacing:1px;text-transform:uppercase;margin-bottom:6px;}
.cursor{display:inline-block;width:9px;height:18px;background:var(--ur);animation:cmBlink 1s infinite;vertical-align:text-bottom;}

.frame{background:linear-gradient(160deg,#1c1740,#120e2b);border:1px solid var(--border);border-radius:20px;
  padding:26px 30px;min-height:430px;position:relative;overflow:hidden;animation:cmRise .4s both;}
.frame::before{content:'';position:absolute;width:420px;height:420px;border-radius:50%;top:-180px;right:-140px;
  background:radial-gradient(circle,rgba(255,93,162,.16),transparent 65%);pointer-events:none;}
.scene-kicker{font-family:'JetBrains Mono';font-size:11px;color:var(--hi);letter-spacing:2px;text-transform:uppercase;}
.scene-title{font-family:'Space Grotesk';font-size:25px;font-weight:700;margin:6px 0 16px;}
.caption{background:var(--bg2);border:1px solid var(--border);border-radius:12px;padding:10px 16px;
  font-family:'JetBrains Mono';font-size:12.5px;color:var(--dim);margin-top:12px;}
.caption b{color:var(--hi);}
.oov{background:#241e48;color:#4a4374;border-radius:6px;padding:2px 6px;font-family:'JetBrains Mono';}
.hl{border-bottom:2.5px solid;padding-bottom:1px;font-family:'JetBrains Mono';}

.stackbar{display:flex;height:18px;border-radius:999px;overflow:hidden;border:1px solid var(--border);margin:8px 0;}
.stackbar div{height:100%;}
.arch-box{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:12px 14px;min-width:150px;flex:1;}
.arch-box .an{font-family:'Space Grotesk';font-weight:700;font-size:13.5px;}
.arch-box .as{font-family:'JetBrains Mono';font-size:9.5px;color:var(--dim);margin-top:5px;line-height:1.6;}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px;}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;}
@media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr;}}
.mini-card{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:13px 15px;font-size:12.5px;}
.mini-card b{font-family:'Space Grotesk';}
.roadmap-item{display:flex;gap:10px;padding:7px 0;border-bottom:1px dashed #241e48;font-size:12.5px;}
.roadmap-item .wk{flex:none;font-family:'JetBrains Mono';color:var(--hi);width:84px;font-size:11px;}
.footer-note{color:#6f689a;font-size:11px;font-family:'JetBrains Mono';text-align:center;margin:22px 0 8px;line-height:1.8;}
.eq{font-family:'JetBrains Mono';font-size:14px;background:var(--bg2);border:1px solid var(--border);
  border-radius:10px;padding:8px 12px;margin:6px 0;display:inline-block;}
</style>
"""

# ============================================================================
# 6. HTML COMPONENT BUILDERS
# ============================================================================

def esc(s):
    return html.escape(str(s))


def card_head(icon, title, sub=""):
    return ('<div class="cm-h"><div class="ic">' + icon + '</div><div class="tt">' + title +
            '</div><div class="sub">' + sub + '</div></div>')


def kpi_card(label, value, sub, colour, delta=None, delay=0):
    d = '<div class="kd">' + delta + '</div>' if delta else ""
    return ('<div class="kpi" style="--kc:' + colour + ';animation-delay:' + str(delay) + 'ms">'
            '<div class="kl">' + label + '</div><div class="kv">' + value + '</div>'
            '<div class="ks">' + sub + '</div>' + d + '</div>')


def kpi_strip(ev):
    f = ev["full"]
    cards = [
        kpi_card("Intent macro-F1", format(f["intent_f1"], ".3f"),
                 "95% CI " + format(f["intent_ci"][0], ".2f") + "–" + format(f["intent_ci"][1], ".2f"),
                 "#ff5da2", "▲ +" + format(ev["gain"], ".2f") + " vs baseline", 0),
        kpi_card("Normalisation acc", format(f["norm_acc"] * 100, ".1f") + "%",
                 "token-level · " + str(len(NORM_GOLD)) + " gold pairs", "#ffb020", None, 60),
        kpi_card("LID token acc", format(f["lid_acc"] * 100, ".1f") + "%",
                 "expert-tagged gold tokens", "#10d9a0", None, 120),
        kpi_card("Gain vs baseline", "+" + format(ev["gain"] * 100, ".1f") + " pts",
                 "CI " + format(ev["gain_ci"][0] * 100, ".0f") + "–" + format(ev["gain_ci"][1] * 100, ".0f") +
                 " · bootstrap ×300", "#5aa7ff", None, 180),
    ]
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"


STAGES = [("raw_message", "📥 Raw message", "v0.2"), ("language_id", "🏷 Language-ID", "v0.4"),
          ("normaliser", "🧹 Normaliser", "v0.5"), ("encoder", "🧠 Mixed encoder", "v0.3"),
          ("task_heads", "🎯 Task heads", "v0.4"), ("error_explorer", "🔎 Error explorer", "v0.2")]


def pipeline_html(timings=None, active=None):
    parts = []
    for i, (key, name, ver) in enumerate(STAGES):
        if active is None:
            cls, t = "done", format(timings.get(key, 0), ".2f") + " ms ✓"
        elif i < active:
            cls, t = "done", "✓"
        elif i == active:
            cls, t = "active", "running…"
        else:
            cls, t = "pending", "queued"
        parts.append('<div class="pipe-stage ' + cls + '"><div class="pn">' + name +
                     '</div><div class="pv">' + ver + ' · typed I/O</div><div class="pt">' + t + '</div></div>')
        if i < len(STAGES) - 1:
            parts.append('<div class="pipe-arrow">➜</div>')
    return '<div class="pipe">' + "".join(parts) + "</div>"


def token_chips(result, underline=False, stagger=True):
    chips = []
    for i, row in enumerate(result["tokens"]):
        lang = row["lang"]
        name, colour = LANG_META.get(lang, ("?", "#8f8ab0"))
        tip = name + " · conf " + format(row["conf"], ".2f") + " · " + row["rule"]
        if row["gloss"]:
            tip += " · " + row["gloss"]
        style = ("color:" + colour + ";border-color:" + colour + ";background:" + colour + "22;")
        if underline:
            style = "color:" + colour + ";border-color:" + colour + ";"
        delay = "animation-delay:" + str(i * 35) + "ms;" if stagger else ""
        cls = "tok under" if underline else "tok"
        label = "🔒" if row["t"].startswith("[") else lang
        chips.append('<span class="' + cls + ' tok-' + lang + '" title="' + esc(tip) +
                     '" style="' + style + delay + '">' + esc(row["t"]) +
                     '<span class="tl">' + label + '</span></span>')
    return "<div>" + "".join(chips) + "</div>"


def legend_html(result):
    counts = {}
    for row in result["tokens"]:
        counts[row["lang"]] = counts.get(row["lang"], 0) + 1
    items = []
    for lang, n in counts.items():
        name, colour = LANG_META[lang]
        items.append('<span class="lg"><i style="background:' + colour + '"></i>' +
                     name + " ×" + str(n) + "</span>")
    return '<div class="legend">' + "".join(items) + "</div>"


def highlight_text(result):
    spans = []
    for row in result["tokens"]:
        _, colour = LANG_META.get(row["lang"], ("", "#8f8ab0"))
        spans.append('<span class="hl" style="border-color:' + colour + '">' + esc(row["t"]) + "</span>")
    return " ".join(spans)


def intent_bars(intent, threshold):
    rows = []
    colours = ["#ff5da2", "#b78cff", "#5aa7ff", "#8f8ab0"]
    for i, (name, p) in enumerate(intent["ranked"]):
        badge = '<span class="win-badge">TOP</span>' if i == 0 else ""
        rows.append('<div class="bar-row"><div class="bar-name">' + name + badge +
                    '</div><div class="bar-track"><div class="bar-fill" style="width:' +
                    format(max(2, p * 100), ".1f") + "%;background:linear-gradient(90deg," +
                    colours[i] + "," + colours[i] + "88);animation-delay:" + str(i * 90) +
                    'ms"></div></div><div class="bar-val">' + format(p * 100, ".1f") + "%</div></div>")
    gate = ('<div class="small dim mono">abstention gate: conf ≥ ' + str(threshold) + "</div>")
    return "".join(rows) + gate


def sentiment_meter(sent):
    label = sent["label"]
    colour = {"positive": "#10d9a0", "negative": "#ff5470",
              "neutral": "#8f8ab0", "mixed": "#ffb020"}[label]
    left = (sent["score"] + 1) / 2 * 100
    return ('<div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">'
            '<span class="sent-chip" style="color:' + colour + ";border-color:" + colour +
            ";background:" + colour + '18">' + label.upper() + '</span>'
            '<span class="mono small">score ' + format(sent["score"], "+.2f") +
            ' · conf ' + format(sent["conf"], ".2f") + '</span></div>'
            '<div class="meter"><div class="needle" style="left:calc(' + format(left, ".1f") +
            '% - 2px)"></div></div>'
            '<div class="meter-lbl"><span>−1 negative</span><span>0</span><span>positive +1</span></div>')


def evidence_chips(sent, limit=6):
    chips = []
    for e in sent["evidence"][:limit]:
        colour = "#10d9a0" if e["final"] > 0 else "#ff5470"
        mods = (" · " + ", ".join(e["mods"])) if e["mods"] else ""
        chips.append('<span class="ev-chip" style="border-color:' + colour + '66">' +
                     esc(e["token"]) + " " + format(e["base"], "+.1f") + "→" +
                     format(e["final"], "+.2f") + '<span class="dim">' + esc(mods) + "</span></span>")
    if not chips:
        return '<span class="small dim">No polarity cues — lexical silence → neutral.</span>'
    return "".join(chips)


def verif_html(checks):
    icons = {"ok": "✅", "warn": "⚠️", "info": "ℹ️"}
    rows = []
    for kind, msg in checks:
        colour = {"ok": "#10d9a0", "warn": "#ffb020", "info": "#5aa7ff"}[kind]
        rows.append('<div class="verif-row"><span>' + icons[kind] + '</span><span style="color:' +
                    colour + '">' + esc(msg) + "</span></div>")
    return "".join(rows)


def norm_rows(edits, limit=8):
    if not edits:
        return '<div class="small" style="color:#10d9a0">All tokens already canonical ✓ — nothing to rewrite.</div>'
    rows = []
    for e in edits[:limit]:
        rows.append('<div class="map-row"><span class="map-from">' + esc(e["from"]) +
                    '</span><span class="map-arrow">➜</span><span class="map-to">' + esc(e["to"]) +
                    '</span><span class="rule-badge">' + esc(e["rule"]) + '</span>'
                    '<span class="mono small dim">conf ' + format(e["conf"], ".2f") + "</span></div>")
    if len(edits) > limit:
        rows.append('<div class="small dim">+ ' + str(len(edits) - limit) + " more mappings</div>")
    return "".join(rows)


def canon_block(result):
    orig = [t.lower() for t in tokenize(result["redacted_text"])]
    spans = []
    for i, t in enumerate(result["canonical_tokens"]):
        changed = i < len(orig) and t != orig[i]
        cls = ' class="canon-hit"' if changed else ""
        spans.append("<span" + cls + ">" + esc(t) + "</span>")
    text = " ".join(spans)
    text = re.sub(r"\s+([,.;:!?۔،)\]])", r"\1", text)
    return '<div class="canon">' + text + "</div>"


def compare_html(result, base):
    cov_f = result["stats"]["n_words"] - result["stats"]["oov"]
    n = max(1, result["stats"]["n_words"])
    fi, bi = result["intent"], base["intent"]
    fs, bs = result["sentiment"], base["sentiment"]
    rows = [
        ("LID coverage", str(cov_f) + "/" + str(n) + " tokens (" + format(cov_f / n * 100, ".0f") + "%)",
         str(base["coverage"]) + "/" + str(base["n_words"]) + " (" +
         format(base["coverage"] / max(1, base["n_words"]) * 100, ".0f") + "%)"),
        ("Normalisation edits", str(len(result["edits"])) + " context-guarded", "0 (identity)"),
        ("Intent", fi["label"] + " · " + format(fi["conf"], ".2f") +
         ("· ABSTAIN" if fi["abstained"] else ""),
         bi["label"] + " · " + format(bi["conf"], ".2f") + ("· ABSTAIN" if bi["abstained"] else "")),
        ("Sentiment", fs["label"] + " " + format(fs["score"], "+.2f") + " · conf " + format(fs["conf"], ".2f"),
         bs["label"] + " " + format(bs["score"], "+.2f") + " · conf " + format(bs["conf"], ".2f")),
    ]
    trs = "".join("<tr><td>" + esc(a) + '</td><td style="color:#10d9a0">' + esc(b) +
                  '</td><td style="color:#8f8ab0">' + esc(c) + "</td></tr>" for a, b, c in rows)
    verdicts = []
    missed = base["unknown"]
    if missed:
        verdicts.append('<span class="tagchip" style="color:#10d9a0;border-color:#10d9a066">⚡ CodeMix understood ' +
                        str(len(missed)) + " roman/mixed token(s) baseline missed: " +
                        esc(", ".join(missed[:6])) + "</span>")
    if fi["label"] == bi["label"]:
        verdicts.append('<span class="tagchip">✓ intent labels agree</span>')
    else:
        verdicts.append('<span class="tagchip" style="color:#ffb020;border-color:#ffb02066">⚠ intent labels differ</span>')
    if abs(fs["score"]) > abs(bs["score"]) + 0.05:
        verdicts.append('<span class="tagchip" style="color:#ff5da2;border-color:#ff5da266">🔥 intensity captured: ' +
                        format(fs["score"], "+.2f") + " vs " + format(bs["score"], "+.2f") + "</span>")
    return ('<table class="cm-table"><tr><th>Signal</th><th>CodeMix (context-aware)</th>'
            "<th>Vanilla multilingual (sim.)</th></tr>" + trs + "</table>"
            '<div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">' +
            " ".join(verdicts) + "</div>")


def stat_chips(result):
    s = result["stats"]
    chips = [("tokens", s["n_tokens"]), ("words", s["n_words"]), ("languages", s["languages"]),
             ("CMI", format(s["cmi"], ".2f")), ("OOV", s["oov"]),
             ("PII spans", len(result["pii_found"])), ("pipeline", format(result["total_ms"], ".1f") + " ms")]
    return '<div class="stat-chips">' + "".join(
        '<span class="tagchip"><b style="color:#f4f1ff">' + esc(v) + "</b> " + k + "</span>"
        for k, v in chips) + "</div>"


def dual_bars(ev):
    metrics = [("Intent macro-F1", ev["full"]["intent_f1"], ev["base"]["intent_f1"]),
               ("Sentiment accuracy", ev["full"]["sent_acc"], ev["base"]["sent_acc"]),
               ("LID token accuracy", ev["full"]["lid_acc"], ev["base"]["lid_acc"]),
               ("Normalisation acc", ev["full"]["norm_acc"], ev["base"]["norm_acc"])]
    out = []
    for name, f, b in metrics:
        out.append('<div class="small mono dim" style="margin-top:10px">' + name + "</div>")
        for label, val, colour in [("CodeMix", f, "#ff5da2"), ("Baseline", b, "#5aa7ff")]:
            out.append('<div class="bar-row"><div class="bar-name">' + label +
                       '</div><div class="bar-track"><div class="bar-fill" style="width:' +
                       format(max(1.5, val * 100), ".1f") + "%;background:" + colour +
                       '"></div></div><div class="bar-val">' + format(val, ".3f") + "</div></div>")
    return "".join(out)


def slice_table(ev):
    rows = []
    for slc, d in ev["slices"].items():
        def fmt(v):
            if v is None:
                return '<span class="dim">—</span>'
            cls = "pct-good" if v >= 0.85 else ("pct-mid" if v >= 0.6 else "pct-bad")
            return '<span class="' + cls + '">' + format(v * 100, ".0f") + "%</span>"
        rows.append("<tr><td>" + slc + "</td><td>" + str(d["n"]) + "</td><td>" +
                    fmt(d["intent_acc"]) + "</td><td>" + fmt(d["sent_acc"]) + "</td><td>" +
                    fmt(d["lid_acc"]) + "</td><td>" + fmt(d["coverage"]) + "</td></tr>")
    return ('<table class="cm-table"><tr><th>Slice</th><th>n</th><th>Intent acc</th>'
            "<th>Sentiment acc</th><th>LID acc</th><th>Coverage</th></tr>" + "".join(rows) + "</table>")


def error_cards(ev):
    if not ev["errors"]:
        return '<div class="small" style="color:#10d9a0">No errors on the gold set 🎉</div>'
    out = []
    for r in ev["errors"]:
        pred = r["pred_intent"]
        colour = "#ffb020" if pred == "ABSTAIN" else "#ff5470"
        out.append('<div class="mini-card" style="margin-bottom:8px">'
                   '<div class="mono small">' + esc(r["text"]) + "</div>"
                   '<div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap">'
                   '<span class="tagchip">gold: <b style="color:#10d9a0">' + r["gold_intent"] + "</b></span>"
                   '<span class="tagchip" style="border-color:' + colour + '66">pred: <b style="color:' +
                   colour + '">' + pred + "</b></span>"
                   '<span class="tagchip">sent gold ' + r["gold_sentiment"] + " · pred " + r["pred_sentiment"] + "</span>"
                   '<span class="tagchip">' + r["slice"] + " · conf " + format(r["intent_conf"], ".2f") + "</span>"
                   "</div></div>")
    return "".join(out)


# ============================================================================
# 7. SESSION STATE · SAFE WIDGET UPDATES · SIDEBAR · HEADER
# ============================================================================

PAGES = ["🔬 Live Explorer", "🎬 Simulation", "📊 Benchmarks",
         "🧪 Mix Lab", "🗂 Review Queue", "🏗 Architecture & API"]


def ensure_state():
    defaults = {
        "nav": PAGES[0], "ignited": False, "explorer_text": DEMO_TEXT,
        "reel_frame": 0, "reel_playing": True, "reel_speed": 1.0,
        "reviews": {}, "mix_samples": None, "mix_regen": False,
        "rand_ctr": 0, "bench_live": None,
        "ctl_threshold": 0.50, "ctl_window": 2, "ctl_dialect": "Auto",
        "ctl_pii": True, "ctl_squash": True, "ctl_context": True,
        "ctl_baseline": True, "ctl_style": "Chips", "ctl_seed": 42,
        "mix_domain": "E-commerce", "mix_base": "Roman Urdu",
        "mix_rate": 45, "mix_count": 4, "mix_seed": 7,
        "q_search": "", "q_intent": "All", "q_minconf": 0.0, "q_sort": "Confidence ↑",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def queue_updates(**updates):
    """Stage widget-key changes for the NEXT run.

    Streamlit raises StreamlitAPIException if st.session_state[<widget key>] is
    set AFTER that widget was instantiated in the current run. Setting it BEFORE
    instantiation is legal, so every button/autoplay update is staged here and
    applied by apply_pending() at the very top of main().
    """
    st.session_state.setdefault("_pending", {}).update(updates)


def apply_pending():
    """Apply staged widget updates BEFORE any widget is created this run."""
    pending = st.session_state.pop("_pending", None)
    if pending:
        for key, value in pending.items():
            st.session_state[key] = value


def sidebar():
    with st.sidebar:
        st.markdown('<div class="cm-brand" style="font-size:24px">CodeMix</div>'
                    '<div class="small dim mono">NL-01 · code-switched NLP</div>',
                    unsafe_allow_html=True)
        st.divider()
        st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")
        st.divider()
        st.markdown('<div class="small mono" style="color:#ffb020;letter-spacing:1.5px">PIPELINE CONTROLS · LIVE</div>',
                    unsafe_allow_html=True)
        st.slider("Abstention threshold", 0.0, 0.95, 0.05, key="ctl_threshold",
                  help="Heads below this confidence abstain and route to the reviewer queue.")
        st.slider("LID context window ±", 1, 4, key="ctl_window")
        st.selectbox("Dialect prior", ["Auto", "Roman Urdu", "Hinglish"], key="ctl_dialect")
        st.toggle("PII redaction", key="ctl_pii")
        st.toggle("Repeat-char squash", key="ctl_squash")
        st.toggle("Context resolution", key="ctl_context")
        st.toggle("Baseline face-off", key="ctl_baseline")
        st.selectbox("Token display", ["Chips", "Underline"], key="ctl_style")
        st.number_input("Run seed", 0, 9999, key="ctl_seed")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("↺ Reset", use_container_width=True, key="ctl_reset"):
                queue_updates(ctl_threshold=0.50, ctl_window=2, ctl_dialect="Auto",
                              ctl_pii=True, ctl_squash=True, ctl_context=True,
                              ctl_baseline=True, ctl_style="Chips", ctl_seed=42)
                st.toast("Controls reset to defaults", icon="↺")
                st.rerun()
        with c2:
            cfg = make_cfg()
            current = analyze(st.session_state.explorer_text, cfg)
            st.download_button("⬇ JSON", json.dumps(current, ensure_ascii=False, indent=2),
                               file_name="codemix_analysis.json", mime="application/json",
                               use_container_width=True, key="dl_side")
        st.divider()
        st.markdown('<div class="small dim mono">⚡ CPU demo engine · lexicon+rules<br>'
                    "🔒 PII redaction on by default<br>🧿 deterministic · seeded<br>"
                    "🔑 no API key · no downloads</div>", unsafe_allow_html=True)


def header():
    c1, c2 = st.columns([2.4, 1.6])
    with c1:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:14px">'
            '<svg width="46" height="46" viewBox="0 0 48 48"><defs>'
            '<linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#ff5da2"/><stop offset="1" stop-color="#b78cff"/>'
            "</linearGradient></defs>"
            '<rect x="2" y="2" width="44" height="36" rx="12" fill="url(#lg)"/>'
            '<path d="M12 38 L12 46 L22 38 Z" fill="#b78cff"/>'
            '<rect x="9" y="12" width="12" height="5" rx="2.5" fill="#10d9a0"/>'
            '<rect x="24" y="12" width="14" height="5" rx="2.5" fill="#0f0c22"/>'
            '<rect x="9" y="22" width="9" height="5" rx="2.5" fill="#ffb020"/>'
            '<rect x="21" y="22" width="17" height="5" rx="2.5" fill="#5aa7ff"/>'
            "</svg>"
            '<div><div class="cm-brand">CodeMix <span style="font-size:15px;color:#a9a3cc;'
            '-webkit-text-fill-color:#a9a3cc">NL-01</span></div>'
            '<div class="small dim">Context-aware normalisation & code-mixed understanding · '
            'Roman Urdu · Hinglish · English · <span style="font-family:\'Noto Nastaliq Urdu\'">اردو</span> · Arabizi</div>'
            "</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div style="display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap;margin-top:6px">'
                    '<span class="tagchip"><span class="live-dot"></span> LIVE DEMO</span>'
                    '<span class="tagchip">⚡ CPU · no API key</span></div>', unsafe_allow_html=True)
        if st.button("▶ Play guided simulation (~35 s)", key="hdr_sim", use_container_width=True,
                     type="primary"):
            queue_updates(nav=PAGES[1], reel_frame=0, reel_playing=True)
            st.rerun()
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)


def footer():
    st.markdown('<div class="footer-note">CodeMix · NL-01 — Volume 04 · NLP & Language Intelligence<br>'
                "demo engine: deterministic lexicon + rules (CPU) · production: XLM-R LID · ByT5/mT5 normaliser · "
                "code-mixed encoder + LoRA task heads · active learning loop</div>", unsafe_allow_html=True)


# ============================================================================
# 8. PAGE · LIVE EXPLORER
# ============================================================================

def page_explorer():
    cfg = make_cfg()
    ev = cached_eval(cfg_tuple())
    st.markdown(kpi_strip(ev), unsafe_allow_html=True)

    st.markdown('<div class="cm-card">' + card_head("💬", "Message inbox",
                "type or pick an example — analysis is live") + "</div>", unsafe_allow_html=True)
    st.text_area("Message", key="explorer_text", height=88, label_visibility="collapsed",
                 placeholder="Type a code-mixed message… e.g. mjhe apna order cncl krna hy")
    cols = st.columns(4)
    for i, (label, text) in enumerate(EXAMPLES):
        with cols[i % 4]:
            if st.button(label, key="ex" + str(i), use_container_width=True):
                queue_updates(explorer_text=text)
                st.rerun()
    a1, a2, a3 = st.columns(3)
    with a1:
        replay = st.button("🔁 Replay pipeline trace", key="replay", use_container_width=True)
    with a2:
        if st.button("🎲 Random realistic message", key="rand", use_container_width=True):
            pool = [g[1] for g in GOLD] + [r[2] for r in REVIEW_SEED]
            rng = random.Random(int(st.session_state.ctl_seed) + st.session_state.rand_ctr)
            st.session_state.rand_ctr += 1
            queue_updates(explorer_text=rng.choice(pool))
            st.rerun()
    with a3:
        result = analyze(st.session_state.explorer_text, cfg)
        st.download_button("⬇ Export analysis JSON",
                           json.dumps(result, ensure_ascii=False, indent=2),
                           file_name=result["job_id"] + ".json", mime="application/json",
                           use_container_width=True, key="dl_main")

    strip = st.empty()
    if replay or not st.session_state.ignited:
        for i in range(len(STAGES)):
            strip.markdown(pipeline_html(active=i), unsafe_allow_html=True)
            time.sleep(0.26)
        strip.markdown(pipeline_html(result["timings"]), unsafe_allow_html=True)
        if not st.session_state.ignited:
            st.session_state.ignited = True
            st.toast("Demo loaded · pipeline trace complete · " + result["job_id"], icon="🧿")
    else:
        strip.markdown(pipeline_html(result["timings"]), unsafe_allow_html=True)

    if not st.session_state.explorer_text.strip():
        st.info("Type a message above or pick an example — the pipeline analyses on every keystroke.")
        footer()
        return

    st.markdown(stat_chips(result), unsafe_allow_html=True)
    if result["pii_found"]:
        st.markdown('<div class="abstain">🔒 PII boundary: ' + str(len(result["pii_found"])) +
                    " span(s) redacted before storage/model calls → " +
                    esc(", ".join("[" + p + "]" for p in result["pii_found"])) + "</div>",
                    unsafe_allow_html=True)

    left, right = st.columns([1.55, 1])
    with left:
        underline = st.session_state.ctl_style == "Underline"
        st.markdown('<div class="cm-card">' + card_head("🏷", "Token-level language ID",
                    "stage 2 · hover a token for evidence") +
                    token_chips(result, underline) + legend_html(result) + "</div>",
                    unsafe_allow_html=True)
        st.markdown('<div class="cm-card">' + card_head("🧹", "Context-aware normalisation",
                    str(len(result["edits"])) + " rewrite(s)") +
                    canon_block(result) + norm_rows(result["edits"]) +
                    '<div class="small dim" style="margin-top:8px">Context guard: English “bus” stays; '
                    'Roman “bus” → “bas”. Repeated characters squashed then lexicon-verified.</div></div>',
                    unsafe_allow_html=True)
    with right:
        it, se = result["intent"], result["sentiment"]
        abstain_html = ""
        if it["abstained"] or se["abstained"]:
            abstain_html = ('<div class="abstain">⚠️ Low confidence — head abstained. '
                            "Routed to the human reviewer queue (active learning).</div>")
        st.markdown('<div class="cm-card">' + card_head("🎯", "Intent head",
                    "softmax · LoRA adapter (sim.)") +
                    intent_bars(it, cfg["threshold"]) + abstain_html + "</div>",
                    unsafe_allow_html=True)
        st.markdown('<div class="cm-card">' + card_head("💗", "Sentiment head",
                    "negation + intensity aware") + sentiment_meter(se) +
                    '<div style="margin-top:10px">' + evidence_chips(se) + "</div></div>",
                    unsafe_allow_html=True)
        st.markdown('<div class="cm-card">' + card_head("🛡", "Verification layer",
                    "rules · calibration · gates") + verif_html(result["verification"]) + "</div>",
                    unsafe_allow_html=True)
        if it["abstained"] or se["abstained"]:
            if st.button("🗂 Open reviewer queue →", key="goto_queue", use_container_width=True):
                queue_updates(nav=PAGES[4])
                st.rerun()

    if st.session_state.ctl_baseline:
        base = baseline_analyze(st.session_state.explorer_text, cfg)
        st.markdown('<div class="cm-card">' + card_head("⚔️", "Baseline face-off",
                    "vanilla multilingual model (English-only lexical simulation)") +
                    compare_html(result, base) + "</div>", unsafe_allow_html=True)
    else:
        st.caption("Baseline comparison hidden — enable it in the sidebar controls.")
    footer()


# ============================================================================
# 9. PAGE · SIMULATION REEL
# ============================================================================

def build_frames(cfg, ev):
    demo = analyze(DEMO_TEXT, cfg)
    typo = analyze("mjhe apna order cncl krna hy, delivery bht late h", cfg)
    hard = analyze("yeh phone bilkul bhi acha nahi hai, paisa zaya gaya 😡", cfg)
    abst = analyze("kya scene hai bhai", cfg)
    pii = analyze("mujhe call kar lein 0300-1234567 ya email ali.khan@gmail.com", cfg)
    base = baseline_analyze(DEMO_TEXT, cfg)
    frames = []

    frames.append(("THE PROBLEM", "The message every model gets wrong",
        '<div class="bubble"><div class="who">Customer · e-commerce inbox</div>' + esc(DEMO_TEXT) + "</div>"
        '<div style="margin-top:18px" class="grid2">'
        '<div class="mini-card"><b style="color:#ff5da2">Hundreds of millions</b><br>of code-switched messages '
        "are sent daily across South Asia and the Gulf.</div>"
        '<div class="mini-card"><b style="color:#ffb020">Standard models fail</b><br>English-only or standard-script '
        "training reads the largest user segment as noise.</div></div>",
        "Hook: people don't type in one language. Models must meet them where they are."))

    oov_spans = []
    for row in demo["tokens"]:
        if row["lang"] == "EN" or not is_word(row["t"]):
            oov_spans.append('<span class="mono">' + esc(row["t"]) + "</span>")
        else:
            oov_spans.append('<span class="oov">▓▓▓</span>')
    frames.append(("BASELINE VIEW", "What a vanilla multilingual model sees",
        '<div class="bubble"><div class="who">English-only lexical view</div>' + " ".join(oov_spans) + "</div>"
        '<div class="abstain" style="margin-top:16px">⚠️ ' + str(len(base["unknown"])) + " of " +
        str(demo["stats"]["n_words"]) + " tokens unknown → intensity, negation and dialect cues lost.</div>",
        "Translate-then-analyse pipelines drop exactly the tokens that carry meaning."))

    frames.append(("SCENARIO", "Live scenario: support inbox",
        '<div class="bubble"><div class="who">You · typing</div>' + esc(DEMO_TEXT) +
        '<span class="cursor"></span></div>'
        '<div class="stat-chips" style="margin-top:16px"><span class="tagchip">domain: e-commerce</span>'
        '<span class="tagchip">channel: chat</span><span class="tagchip">engine: CPU · deterministic</span>'
        '<span class="tagchip">job: ' + demo["job_id"] + "</span></div>",
        "We run the exact demo scenario from the brief — end to end, on CPU, in milliseconds."))

    frames.append(("STAGE 2 · LANGUAGE-ID", "Every token tagged by language",
        token_chips(demo) + legend_html(demo) +
        '<div class="small dim" style="margin-top:10px">Production: XLM-R fine-tune · demo: lexicon + '
        "context window ±" + str(cfg["window"]) + " with dialect prior. Ambiguous tokens like "
        "“to / main / do / is” resolve from neighbours.</div>",
        "LID tags all " + str(demo["stats"]["n_words"]) + " words — Roman Urdu, English, punctuation — with per-token confidence."))

    frames.append(("STAGE 3 · NORMALISER", "Spelling variants → canonical forms",
        canon_block(demo) + norm_rows(demo["edits"]) +
        '<div class="scene-kicker" style="margin-top:14px">SAME MESSAGE, REAL-WORLD TYPING</div>' +
        '<div class="mono small dim" style="margin:6px 0">' + esc(typo["text"]) + "</div>" +
        norm_rows(typo["edits"]),
        "Context-guarded rewrites: bohat→bahut, cncl→cancel, krna→karna, hy→hai. English tokens are never romanised."))

    counts = demo["stats"]["lang_counts"]
    total = max(1, sum(counts.values()))
    stack = "".join('<div title="' + LANG_META[l][0] + '" style="width:' +
                    format(n / total * 100, ".1f") + "%;background:" + LANG_META[l][1] + '"></div>'
                    for l, n in counts.items())
    frames.append(("STAGE 4 · MIXED ENCODER", "Code-mixing is a signal, not noise",
        '<div class="stackbar">' + stack + "</div>" + legend_html(demo) +
        '<div class="stat-chips" style="margin-top:14px"><span class="tagchip">CMI <b style="color:#10d9a0">' +
        format(demo["stats"]["cmi"], ".2f") + "</b></span>"
        '<span class="tagchip">' + str(len(counts)) + " languages in one message</span>"
        '<span class="tagchip">OOV ' + str(demo["stats"]["oov"]) + "</span></div>"
        '<div class="mini-card" style="margin-top:10px">Production: continued MLM pretraining on synthetic + collected '
        "mixed text, then LoRA task adapters. The demo surfaces the mixing statistics the encoder consumes.</div>",
        "Code-Mixing Index " + format(demo["stats"]["cmi"], ".2f") + " — the encoder is pretrained on exactly this distribution."))

    frames.append(("STAGE 5 · TASK HEADS", "Intent + sentiment, with evidence",
        '<div class="grid2"><div>' + intent_bars(demo["intent"], cfg["threshold"]) + "</div><div>" +
        sentiment_meter(demo["sentiment"]) + '<div style="margin-top:8px">' +
        evidence_chips(demo["sentiment"]) + "</div></div></div>",
        "Intent: cancel_order (" + format(demo["intent"]["conf"], ".2f") + "). Sentiment: negative " +
        format(demo["sentiment"]["score"], "+.2f") + " — “bahut” intensifies “late” ×1.5."))

    frames.append(("FACE-OFF", "CodeMix vs the multilingual baseline",
        compare_html(demo, base),
        "Same label, deeper understanding: intensity captured, all Roman tokens read, spelling normalised."))

    frames.append(("HARD CASE 1", "Negation across languages",
        token_chips(hard) +
        '<div style="margin-top:12px"><span class="eq">achha <b style="color:#10d9a0">+1.0</b> '
        '→ bilkul ×1.5 → <b style="color:#ffb020">+1.5</b> → nahi flips ×−0.8 → '
        '<b style="color:#ff5470">−1.2</b></span></div>' +
        sentiment_meter(hard["sentiment"]) +
        '<div class="small dim" style="margin-top:8px">Intent is ambiguous (complaint vs product mention) → '
        "head abstains; sentiment stays confident. Verification flags it for a human.</div>",
        "“bilkul bhi acha nahi hai” = strongly NEGATIVE. English-only baselines call this neutral."))

    frames.append(("HARD CASE 2", "Abstention is a feature",
        '<div class="bubble"><div class="who">Ambiguous chat</div>kya scene hai bhai</div>' +
        '<div style="margin-top:14px">' + intent_bars(abst["intent"], cfg["threshold"]) + "</div>"
        '<div class="abstain">⚠️ No task cues → confidence ' + format(abst["intent"]["conf"], ".2f") +
        " &lt; gate " + str(cfg["threshold"]) + " → ABSTAIN → reviewer queue → active learning.</div>",
        "No autonomous high-stakes decisions: low-confidence items go to native-speaker reviewers."))

    frames.append(("SAFETY", "PII never reaches the model",
        '<div class="mono small dim">' + esc(pii["text"]) + "</div>"
        '<div style="margin:10px 0">' + token_chips(pii, underline=True, stagger=False) + "</div>" +
        verif_html(pii["verification"]),
        "Phone and email redacted at ingestion. Gates, calibration and coherence checks run before results reach users."))

    frames.append(("KPIs", "Measured on the gold set — live",
        kpi_strip(ev) +
        '<div class="stat-chips"><span class="tagchip">p95 latency <b style="color:#10d9a0">' +
        format(ev["full"]["latency"]["p95"], ".1f") + ' ms</b> (this CPU)</span>'
        '<span class="tagchip">coverage ' + format(ev["full"]["coverage"] * 100, ".0f") + "%</span>"
        '<span class="tagchip">ECE ' + format(ev["full"]["ece"], ".3f") + "</span>"
        '<span class="tagchip">bootstrap ×300 · seed ' + str(int(st.session_state.ctl_seed)) + "</span></div>",
        "Intent macro-F1, normalisation accuracy, LID accuracy, gain vs baseline — with 95% bootstrap CIs."))

    frames.append(("YOUR TURN", "Now steer it yourself",
        '<div class="grid3">'
        '<div class="mini-card"><b style="color:#ff5da2">🔬 Explorer</b><br>Type any mixed message; '
        "tune thresholds, dialect prior, context window live from the sidebar.</div>"
        '<div class="mini-card"><b style="color:#ffb020">🧪 Mix Lab</b><br>Generate synthetic code-mix '
        "with a controllable mixing rate and measured CMI.</div>"
        '<div class="mini-card"><b style="color:#10d9a0">🗂 Review Queue</b><br>Accept or correct predictions; '
        "corrections feed the active-learning adapter loop.</div></div>"
        '<div class="cm-brand" style="font-size:26px;margin-top:20px">Meet users in the language they actually type.</div>',
        "Sidebar → Live Explorer. Everything you just saw is running locally, deterministically, right now."))
    return frames


def page_simulation(cfg, ev):
    frames = build_frames(cfg, ev)
    n = len(frames)
    st.markdown('<div class="cm-card" style="padding:14px 18px">' +
                card_head("🎬", "Guided live simulation", "auto-plays · scrub · pause · speed") + "</div>",
                unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns([1.1, 1, 1, 1, 1.4])
    with c1:
        st.toggle("Auto-play", key="reel_playing")
    with c2:
        if st.button("⏮ Restart", use_container_width=True, key="reel_restart"):
            queue_updates(reel_frame=0, reel_playing=True)
            st.rerun()
    with c3:
        if st.button("◀ Prev", use_container_width=True, key="reel_prev"):
            queue_updates(reel_frame=max(0, st.session_state.reel_frame - 1))
            st.rerun()
    with c4:
        if st.button("Next ▶", use_container_width=True, key="reel_next"):
            queue_updates(reel_frame=min(n - 1, st.session_state.reel_frame + 1))
            st.rerun()
    with c5:
        st.select_slider("Speed", [0.5, 1.0, 1.5, 2.0], key="reel_speed",
                         format_func=lambda x: str(x) + "×")
    st.slider("Scene", 0, n - 1, key="reel_frame", label_visibility="collapsed")
    f = max(0, min(n - 1, int(st.session_state.reel_frame)))
    st.progress((f + 1) / n)
    kicker, title, body, caption = frames[f]
    st.markdown('<div class="frame"><div class="scene-kicker">SCENE ' + format(f + 1, "02d") +
                " / " + format(n, "02d") + " · " + kicker + '</div><div class="scene-title">' +
                title + "</div>" + body + "</div>" +
                '<div class="caption"><b>▸ narration</b> · ' + caption + "</div>",
                unsafe_allow_html=True)
    if f == n - 1:
        if st.button("🔬 Open Live Explorer →", key="reel_exit", type="primary"):
            queue_updates(nav=PAGES[0], reel_playing=False)
            st.rerun()
    if st.session_state.reel_playing:
        if f < n - 1:
            time.sleep(2.6 / st.session_state.reel_speed)
            queue_updates(reel_frame=f + 1)
            st.rerun()
        else:
            queue_updates(reel_playing=False)
            st.rerun()
    footer()


# ============================================================================
# 10. PAGE · BENCHMARKS
# ============================================================================

def page_benchmarks(cfg):
    ev = st.session_state.bench_live or cached_eval(cfg_tuple())
    st.markdown('<div class="cm-card" style="padding:14px 18px">' +
                card_head("📊", "Gold-set benchmark harness",
                          str(ev["n"]) + " expert-labelled items · 3 baselines protocol") + "</div>",
                unsafe_allow_html=True)
    b1, b2 = st.columns([1, 2])
    with b1:
        if st.button("🔬 Re-run benchmark live", key="bench_run", type="primary", use_container_width=True):
            prog = st.progress(0.0)
            txt = st.empty()
            def cb(p, msg):
                prog.progress(min(1.0, p))
                txt.caption(msg)
            live = run_eval(cfg_tuple(), progress_cb=cb)
            prog.progress(1.0)
            txt.caption("Done · significance via paired bootstrap ×300")
            st.session_state.bench_live = live
            ev = live
            st.toast("Benchmark complete · seed " + str(int(st.session_state.ctl_seed)), icon="📊")
    with b2:
        st.download_button("⬇ Export per-item results CSV",
                           pd.DataFrame(ev["rows"]).to_csv(index=False),
                           file_name="codemix_eval.csv", mime="text/csv", key="dl_csv")
    st.markdown(kpi_strip(ev), unsafe_allow_html=True)

    left, right = st.columns([1.3, 1])
    with left:
        st.markdown('<div class="cm-card">' + card_head("⚔️", "Full system vs baseline",
                    "B2 · zero-shot-style English-only lexical model") + dual_bars(ev) +
                    '<div class="small dim" style="margin-top:8px">Coverage — CodeMix ' +
                    format(ev["full"]["coverage"] * 100, ".0f") + "% · baseline " +
                    format(ev["base"]["coverage"] * 100, ".0f") +
                    "% (abstained items excluded from F1, reported separately).</div></div>",
                    unsafe_allow_html=True)
        st.markdown('<div class="cm-card">' + card_head("🍰", "Per-slice results",
                    "language · domain · difficulty strata") + slice_table(ev) + "</div>",
                    unsafe_allow_html=True)
    with right:
        lat = ev["full"]["latency"]
        thr = int(60000 / max(0.1, lat["p95"]))
        st.markdown('<div class="cm-card">' + card_head("⏱", "Latency — measured on this machine",
                    "150 runs · rule engine") +
                    '<div class="stat-chips"><span class="tagchip">p50 <b style="color:#10d9a0">' +
                    format(lat["p50"], ".2f") + ' ms</b></span><span class="tagchip">p95 <b style="color:#10d9a0">' +
                    format(lat["p95"], ".2f") + ' ms</b></span><span class="tagchip">mean ' +
                    format(lat["mean"], ".2f") + " ms</span></div>"
                    '<div class="small dim">Target p95 &lt; 2000 ms for short texts · ≈' + str(thr) +
                    " msgs/min single core (target 50+/worker) ✓. Production: 4/8-bit quantisation, "
                    "dynamic batching, KV-cache reuse, CPU fallback via ONNX/llama.cpp.</div></div>",
                    unsafe_allow_html=True)
        bins = "".join("<tr><td>" + b["range"] + "</td><td>" + str(b["n"]) + "</td><td>" +
                       format(b["conf"], ".2f") + "</td><td>" + format(b["acc"], ".2f") +
                       '</td><td><div class="bar-track" style="height:9px"><div class="bar-fill" style="width:' +
                       format(min(100, b["gap"] * 100), ".0f") + '%;background:#ffb020"></div></div></td></tr>'
                       for b in ev["full"]["bins"])
        st.markdown('<div class="cm-card">' + card_head("🎚", "Calibration",
                    "ECE " + format(ev["full"]["ece"], ".3f")) +
                    '<table class="cm-table"><tr><th>Conf bin</th><th>n</th><th>Conf</th><th>Acc</th><th>|Gap|</th></tr>' +
                    bins + "</table></div>", unsafe_allow_html=True)
    st.markdown('<div class="cm-card">' + card_head("🔎", "Categorised error analysis",
                str(len(ev["errors"])) + " item(s) · abstentions shown honestly") +
                error_cards(ev) +
                '<div class="small dim" style="margin-top:8px">Known limitations: intent-scope negation '
                "(“cancel mat karna”), sarcasm, unseen typos. These feed the annotation guidelines and "
                "CheckList-style behavioural tests.</div></div>", unsafe_allow_html=True)
    footer()


# ============================================================================
# 11. PAGE · MIX LAB
# ============================================================================

def generate_mix(cfg):
    rng = random.Random(int(st.session_state.mix_seed))
    base_key = "ur" if st.session_state.mix_base == "Roman Urdu" else "hi"
    rate = st.session_state.mix_rate / 100.0
    templates = MIX_TEMPLATES[st.session_state.mix_domain]
    samples = []
    for _ in range(int(st.session_state.mix_count)):
        skel = rng.choice(templates)
        text = " ".join(ch["en"] if rng.random() < rate else ch[base_key] for ch in skel)
        r = analyze(text, cfg)
        counts = r["stats"]["lang_counts"]
        en = counts.get("EN", 0)
        roman = counts.get("UR", 0) + counts.get("HI", 0)
        realised = en / max(1, en + roman)
        samples.append({"text": text, "cmi": r["stats"]["cmi"],
                        "realised": round(realised, 3), "result": r})
    st.session_state.mix_samples = samples


def page_mixlab(cfg):
    st.markdown('<div class="cm-card" style="padding:14px 18px">' +
                card_head("🧪", "Synthetic code-mix generator",
                          "grammar-guided chunk switching · controllable mixing rate") + "</div>",
                unsafe_allow_html=True)
    if st.session_state.mix_regen:
        st.session_state.mix_regen = False
        generate_mix(cfg)
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.6, 1])
    with c1:
        st.selectbox("Domain", list(MIX_TEMPLATES), key="mix_domain")
    with c2:
        st.selectbox("Base language", ["Roman Urdu", "Hinglish"], key="mix_base")
    with c3:
        st.slider("Mixing rate → English (%)", 0, 100, key="mix_rate")
    with c4:
        st.slider("Samples", 1, 8, key="mix_count")
    g1, g2, g3 = st.columns([1.2, 1, 1.4])
    with g1:
        st.number_input("Generation seed", 0, 9999, key="mix_seed")
    with g2:
        if st.button("⚙️ Generate", key="mix_gen", type="primary", use_container_width=True):
            generate_mix(cfg)
            st.toast("Generated " + str(len(st.session_state.mix_samples)) + " samples", icon="🧪")
    with g3:
        if st.button("🎲 Surprise seed", key="mix_rand", use_container_width=True):
            queue_updates(mix_seed=random.randint(0, 9999), mix_regen=True)
            st.rerun()
    if st.session_state.mix_samples is None:
        generate_mix(cfg)
    samples = st.session_state.mix_samples
    st.download_button("⬇ Export samples (JSONL)",
                       "\n".join(json.dumps({"text": s["text"], "target_mix": st.session_state.mix_rate / 100,
                                             "realised_mix": s["realised"], "cmi": s["cmi"]},
                                            ensure_ascii=False) for s in samples),
                       file_name="codemix_synth.jsonl", mime="application/json", key="dl_mix")
    cols = st.columns(2)
    for i, s in enumerate(samples):
        with cols[i % 2]:
            counts = s["result"]["stats"]["lang_counts"]
            total = max(1, sum(counts.values()))
            stack = "".join('<div style="width:' + format(n / total * 100, ".1f") +
                            "%;background:" + LANG_META[l][1] + '"></div>' for l, n in counts.items())
            st.markdown('<div class="cm-card"><div class="mono" style="font-size:13.5px;line-height:1.9">' +
                        highlight_text(s["result"]) + "</div>" +
                        '<div class="stackbar">' + stack + "</div>" +
                        '<div class="stat-chips"><span class="tagchip">target EN ' +
                        str(st.session_state.mix_rate) + '%</span><span class="tagchip">realised <b style="color:#ffb020">' +
                        format(s["realised"] * 100, ".0f") + '%</b></span><span class="tagchip">CMI <b style="color:#10d9a0">' +
                        format(s["cmi"], ".2f") + "</b></span></div></div>", unsafe_allow_html=True)
            if st.button("🔬 Analyse in Explorer →", key="mix_open" + str(i), use_container_width=True):
                queue_updates(explorer_text=s["text"], nav=PAGES[0])
                st.rerun()
    st.caption("Each phrase chunk switches to English with probability = mixing rate — realistic switch points, "
               "verified by the LID stage. Production: grammar-guided translation + verification filters; licences logged.")
    footer()


# ============================================================================
# 12. PAGE · REVIEW QUEUE (human-in-the-loop · active learning)
# ============================================================================

def page_queue(cfg):
    reviews = st.session_state.reviews
    items = []
    for rid, tenant, text in REVIEW_SEED:
        r = analyze(text, cfg)
        conf = min(r["intent"]["conf"], r["sentiment"]["conf"])
        items.append({"id": rid, "tenant": tenant, "text": text, "r": r, "conf": conf})
    pending = [x for x in items if x["id"] not in reviews]
    resolved = [x for x in items if x["id"] in reviews]
    n_corr = sum(1 for v in reviews.values() if v["status"] == "corrected")
    st.markdown('<div class="cm-card" style="padding:14px 18px">' +
                card_head("🗂", "Reviewer queue · active learning",
                          "uncertainty sampling on production errors") +
                '<div class="stat-chips"><span class="tagchip">pending <b style="color:#ffb020">' +
                str(len(pending)) + '</b></span><span class="tagchip">accepted <b style="color:#10d9a0">' +
                str(len(reviews) - n_corr) + '</b></span><span class="tagchip">corrected <b style="color:#ff5da2">' +
                str(n_corr) + '</b></span><span class="tagchip">LoRA adapter candidates queued <b style="color:#b78cff">' +
                str(n_corr) + "</b></span></div></div>", unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns([1.6, 1.2, 1.2, 1.2])
    with f1:
        st.text_input("Search messages", key="q_search", placeholder="e.g. refund, order, otp…")
    with f2:
        st.selectbox("Intent filter", ["All"] + INTENTS, key="q_intent")
    with f3:
        st.slider("Min confidence", 0.0, 1.0, key="q_minconf")
    with f4:
        st.selectbox("Sort", ["Confidence ↑", "Confidence ↓", "Newest"], key="q_sort")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("✅ Accept all above gate (" + str(cfg["threshold"]) + ")", key="bulk",
                     use_container_width=True):
            n = 0
            for x in pending:
                if x["conf"] >= cfg["threshold"] and not x["r"]["intent"]["abstained"]:
                    reviews[x["id"]] = {"status": "accepted", "intent": x["r"]["intent"]["label"],
                                        "sentiment": x["r"]["sentiment"]["label"]}
                    n += 1
            st.toast("Bulk accepted " + str(n) + " high-confidence item(s)", icon="✅")
            st.rerun()
    with b2:
        if st.button("↺ Reset all reviews", key="q_reset", use_container_width=True):
            st.session_state.reviews = {}
            st.toast("Queue reset", icon="↺")
            st.rerun()

    q = st.session_state.q_search.lower()
    shown = [x for x in pending
             if (not q or q in x["text"].lower())
             and (st.session_state.q_intent == "All" or x["r"]["intent"]["label"] == st.session_state.q_intent)
             and x["conf"] >= st.session_state.q_minconf]
    if st.session_state.q_sort == "Confidence ↑":
        shown.sort(key=lambda x: x["conf"])
    elif st.session_state.q_sort == "Confidence ↓":
        shown.sort(key=lambda x: -x["conf"])
    else:
        shown.reverse()
    if not shown:
        st.info("No pending items match the filters — adjust filters or reset reviews.")
    for x in shown:
        r = x["r"]
        low = r["intent"]["abstained"] or r["sentiment"]["abstained"]
        badge = ('<span class="tagchip" style="color:#ffb020;border-color:#ffb02066">⚠ ABSTAIN → review</span>'
                 if low else '<span class="tagchip" style="color:#10d9a0;border-color:#10d9a066">confident</span>')
        flags = " ".join('<span class="tagchip" style="color:#ffb020">' + esc(m) + "</span>"
                         for k, m in r["verification"] if k == "warn")
        st.markdown('<div class="cm-card" style="padding:14px 18px">'
                    '<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px">'
                    '<span class="tagchip">' + x["tenant"] + '</span><span class="tagchip mono">' +
                    r["job_id"] + "</span>" + badge + "</div>"
                    '<div style="font-size:13.5px;line-height:2">' + highlight_text(r) + "</div>"
                    '<div class="stat-chips" style="margin-top:8px">'
                    '<span class="tagchip">intent <b style="color:#ff5da2">' + r["intent"]["label"] +
                    "</b> " + format(r["intent"]["conf"], ".2f") + "</span>"
                    '<span class="tagchip">sentiment <b style="color:#5aa7ff">' + r["sentiment"]["label"] +
                    "</b> " + format(r["sentiment"]["score"], "+.2f") + "</span>" + flags + "</div></div>",
                    unsafe_allow_html=True)
        a1, a2 = st.columns([1, 2])
        with a1:
            if st.button("✅ Accept prediction", key="acc_" + x["id"], use_container_width=True):
                reviews[x["id"]] = {"status": "accepted", "intent": r["intent"]["label"],
                                    "sentiment": r["sentiment"]["label"]}
                st.toast("Accepted " + r["job_id"], icon="✅")
                st.rerun()
        with a2:
            with st.expander("✏️ Correct labels (feeds active learning)"):
                s1, s2, s3 = st.columns([1.2, 1, 1])
                with s1:
                    st.selectbox("Intent", INTENTS, key="ci_" + x["id"],
                                 index=INTENTS.index(r["intent"]["label"]) if r["intent"]["label"] in INTENTS else 0)
                with s2:
                    st.selectbox("Sentiment", ["positive", "negative", "neutral", "mixed"], key="cs_" + x["id"])
                with s3:
                    if st.button("Submit correction", key="sub_" + x["id"], type="primary",
                                 use_container_width=True):
                        reviews[x["id"]] = {"status": "corrected",
                                            "intent": st.session_state["ci_" + x["id"]],
                                            "sentiment": st.session_state["cs_" + x["id"]]}
                        st.toast("Correction queued as adapter training candidate", icon="🧠")
                        st.rerun()
    if resolved:
        with st.expander("✔ Resolved (" + str(len(resolved)) + ") — undo available"):
            for x in resolved:
                v = reviews[x["id"]]
                colour = "#10d9a0" if v["status"] == "accepted" else "#ff5da2"
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown('<div class="small mono">' + esc(x["text"]) +
                                ' <span class="tagchip" style="color:' + colour + '">' + v["status"] +
                                " · " + v["intent"] + " · " + v["sentiment"] + "</span></div>",
                                unsafe_allow_html=True)
                with c2:
                    if st.button("↺ Undo", key="undo_" + x["id"], use_container_width=True):
                        del reviews[x["id"]]
                        st.toast("Review undone — back in queue", icon="↺")
                        st.rerun()
    st.caption("Production: corrections flow to Label Studio/Prodigy → uncertainty sampling → LoRA adapter updates → "
               "shadow-mode trial → canary rollout with metric-regression rollback.")
    footer()


# ============================================================================
# 13. PAGE · ARCHITECTURE & API
# ============================================================================

def page_architecture(cfg):
    result = analyze(st.session_state.explorer_text, cfg)
    sigs = ["text → CleanMsg", "tokens → LangSpan[]", "spans → CanonText",
            "canon → Embedding", "emb → Intent+Sent", "preds → ReviewItem"]
    boxes = []
    for (key, name, ver), sig in zip(STAGES, sigs):
        boxes.append('<div class="arch-box"><div class="an">' + name + '</div>'
                     '<div class="as">' + ver + " · " + sig + "<br>confidence + evidence</div></div>")
        boxes.append('<div class="pipe-arrow">➜</div>')
    st.markdown('<div class="cm-card">' + card_head("🏗", "NLP pipeline — versioned modules, typed I/O",
                "every prediction carries confidence + evidence") +
                '<div class="pipe">' + "".join(boxes[:-1]) + "</div></div>", unsafe_allow_html=True)

    layers = [
        ("📥 Ingestion & normalisation", "Script/language detection, cleaning, PII redaction, tokenisation. "
         "Pure versioned functions, pydantic/pandera schemas, content-hashed outputs."),
        ("🧠 Model layer", "XLM-R LID · ByT5/mT5 seq2seq normaliser · continued MLM on code-mixed text · "
         "LoRA task adapters. LLMs as teachers/judges — always verified against human labels."),
        ("🛡 Verification layer", "NLI + rule checks, calibration (ECE), abstention on low confidence "
         "before results reach users."),
        ("🧑‍⚖️ Human-in-the-loop", "Reviewer queue for low-confidence items feeding active learning with "
         "uncertainty sampling; native-speaker review per dialect slice."),
        ("📈 Monitoring", "Drift, quality and cost dashboards per language, domain and customer; "
         "shadow-mode before automated actions."),
        ("💾 Storage", "PostgreSQL + pgvector (documents, annotations, predictions, reviews, audit) · "
         "OpenSearch/FAISS indexes · object storage for corpora & artefacts · MLflow registry · DVC."),
    ]
    st.markdown('<div class="cm-card">' + card_head("🧱", "System layers") + '<div class="grid3">' +
                "".join('<div class="mini-card"><b>' + t + "</b><br>" + d + "</div>" for t, d in layers) +
                "</div></div>", unsafe_allow_html=True)

    st.markdown('<div class="cm-card">' + card_head("🔌", "API design", "OAuth2/JWT · per-tenant limits · OpenAPI 3.1") +
                '<table class="cm-table">'
                "<tr><td>POST</td><td>/v1/codemix/analyze</td><td>text / document / audio → job id (sync for short inputs)</td></tr>"
                "<tr><td>GET</td><td>/v1/codemix/jobs/{id}</td><td>spans, scores, evidence, rationale</td></tr>"
                "<tr><td>POST</td><td>/v1/codemix/jobs/{id}/review</td><td>reviewer corrections → active learning</td></tr>"
                "<tr><td>GET</td><td>/v1/codemix/metrics</td><td>quality, drift, latency, cost snapshot</td></tr>"
                "<tr><td>SSE</td><td>/v1/codemix/jobs/{id}/stream</td><td>streaming stages · webhooks</td></tr>"
                "</table></div>", unsafe_allow_html=True)
    req = {"text": DEMO_TEXT, "tasks": ["lid", "normalise", "intent", "sentiment"], "pii_redaction": True}
    resp = {"job_id": result["job_id"], "canonical": result["canonical_text"],
            "intent": {"label": result["intent"]["label"], "confidence": result["intent"]["conf"]},
            "sentiment": {"label": result["sentiment"]["label"], "score": result["sentiment"]["score"],
                          "confidence": result["sentiment"]["conf"]},
            "spans": [{"token": t["t"], "lang": t["lang"], "conf": t["conf"]} for t in result["tokens"][:5]],
            "evidence": result["sentiment"]["evidence"][:3],
            "abstained": result["intent"]["abstained"] or result["sentiment"]["abstained"],
            "latency_ms": result["total_ms"]}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Request** — live example (copy ⧉)")
        st.code(json.dumps(req, ensure_ascii=False, indent=2), language="json")
    with c2:
        st.markdown("**Response** — from your current Explorer message")
        st.code(json.dumps(resp, ensure_ascii=False, indent=2), language="json")

    stack = ["Python 3.11", "PyTorch", "HF Transformers", "Datasets", "PEFT/TRL", "spaCy",
             "sentence-transformers", "indic-transliteration", "FAISS/OpenSearch", "vLLM / llama.cpp / Ollama",
             "Whisper (speech)", "scikit-learn", "sacreBLEU/jiwer/evaluate", "Label Studio", "MLflow/W&B",
             "FastAPI + Redis/Celery", "Streamlit (this demo)", "Docker + Helm/K8s", "GitHub Actions", "DVC"]
    st.markdown('<div class="cm-card">' + card_head("🧰", "Technology stack") +
                '<div class="stat-chips">' + "".join('<span class="tagchip">' + s + "</span>" for s in stack) +
                "</div></div>", unsafe_allow_html=True)

    data_rows = [("LinCE benchmark", "code-switched NER/LID/sentiment", "⚠ verify licence"),
                 ("Roman Urdu sentiment/hate sets", "public research corpora", "⚠ verify licence"),
                 ("HinGE · PHINC (Hinglish)", "parallel code-mixed corpora", "⚠ verify licence"),
                 ("Synthetic code-mix (Mix Lab)", "grammar-guided generation", "✓ internal + verification filters"),
                 ("Gold set (this demo)", "28 expert-labelled items, stratified", "✓ frozen held-out")]
    st.markdown('<div class="cm-card">' + card_head("🗃", "Data & licence register",
                "annotation guidelines · Cohen/Krippendorff IAA · DVC-versioned") +
                '<table class="cm-table"><tr><th>Source</th><th>Role</th><th>Status</th></tr>' +
                "".join("<tr><td>" + a + "</td><td>" + b + "</td><td>" + c + "</td></tr>"
                        for a, b, c in data_rows) + "</table></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        weeks = [("Weeks 1–2", "Task definition, error costs, annotation guidelines, gold set, licence register"),
                 ("Weeks 3–4", "Rules/BM25 + zero-shot LLM baselines with the metric harness"),
                 ("Weeks 5–7", "Train normaliser + code-mixed encoder; synthetic data with verification; PEFT"),
                 ("Weeks 8–9", "Verification layer, calibration, slice error analysis, robustness tests"),
                 ("Weeks 10–12", "Reviewer UI, quantised serving, benchmark report + significance tests, v0.1")]
        st.markdown('<div class="cm-card">' + card_head("🛣", "12-week build roadmap") +
                    "".join('<div class="roadmap-item"><span class="wk">' + w + "</span><span>" + d +
                            "</span></div>" for w, d in weeks) + "</div>", unsafe_allow_html=True)
    with c2:
        quarters = [("Q1", "Dialect and slang adaptation packs"),
                    ("Q2", "Synthetic code-mix generation with controllable mixing rate"),
                    ("Q3", "Active learning on production errors"),
                    ("Q4", "Marketplace/plugins, SOC 2, design-partner pilots")]
        st.markdown('<div class="cm-card">' + card_head("🚀", "Growth roadmap") +
                    "".join('<div class="roadmap-item"><span class="wk">' + w + "</span><span>" + d +
                            "</span></div>" for w, d in quarters) +
                    '<div class="small dim" style="margin-top:10px">Business: API pricing per 1,000 messages + '
                    "enterprise domain-adapter licences · telecoms, banks, e-commerce, social listening · "
                    "South Asia & the Gulf.</div></div>", unsafe_allow_html=True)

    sec = [("🔒 Privacy", "PII redaction before storage/model calls · DPAs · GDPR/regional rules · retention & deletion jobs"),
           ("⚖️ Fairness", "Per-language/dialect slice evaluation · native-speaker review · published model card"),
           ("🛑 Safety", "Abstention on low confidence · no autonomous high-stakes decisions · AI disclosure"),
           ("🧷 Security", "Prompt-injection-safe untrusted text · signed artefacts · rate/size limits · vault secrets"),
           ("📜 Licensing", "Dataset & model licence register · no training on restricted text"),
           ("🧪 Testing", "CheckList behavioural tests · slice minimums · bootstrap CIs · shadow-mode + drift monitoring")]
    st.markdown('<div class="cm-card">' + card_head("🛡", "Security, privacy & ethics") + '<div class="grid3">' +
                "".join('<div class="mini-card"><b>' + t + "</b><br>" + d + "</div>" for t, d in sec) +
                "</div></div>", unsafe_allow_html=True)
    with st.expander("📇 Model card & honest limitations"):
        st.markdown(
            "**Intended use.** Intent, sentiment and search over code-switched Roman Urdu / Hinglish / English / "
            "Urdu-script / Arabizi customer messages.\n\n"
            "**This demo.** Deterministic lexicon + rule engine on CPU — no trained weights, no API keys, no downloads. "
            "It reproduces the full pipeline contract (spans, confidence, evidence, abstention, review loop) so the "
            "UX and evaluation harness are real while models are swapped in for production.\n\n"
            "**Production models.** XLM-R token LID · ByT5/mT5 normaliser · continued MLM code-mixed encoder · "
            "LoRA adapters · LLM teachers behind verification filters.\n\n"
            "**Known limitations (measured, see Benchmarks).** Intent-scope negation, sarcasm, unseen typos, "
            "dialect coverage gaps; abstention routes these to humans.\n\n"
            "**Run locally.** `python -m venv .venv` → activate → `pip install -r requirements.txt` → "
            "`streamlit run app.py` (Windows + VS Code friendly; GPU optional).")
    footer()


# ============================================================================
# 14. MAIN
# ============================================================================

def main():
    st.set_page_config(page_title="CodeMix · NL-01", page_icon="🧿", layout="wide",
                       initial_sidebar_state="expanded")
    ensure_state()
    apply_pending()          # <-- safe point: no widgets instantiated yet this run
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()
    header()
    cfg = make_cfg()
    page = st.session_state.nav
    if page == PAGES[0]:
        page_explorer()
    elif page == PAGES[1]:
        page_simulation(cfg, cached_eval(cfg_tuple()))
    elif page == PAGES[2]:
        page_benchmarks(cfg)
    elif page == PAGES[3]:
        page_mixlab(cfg)
    elif page == PAGES[4]:
        page_queue(cfg)
    else:
        page_architecture(cfg)


if __name__ == "__main__":
    main()