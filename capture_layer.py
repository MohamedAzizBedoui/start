"""
capture_layer.py
================
Capture Layer — Plateforme de données de santé Tunisie
Pipeline: input → detect type → process → output text

Canaux supportés:
  - Audio  (.mp3, .wav, .ogg, .m4a)  → Whisper API (OpenAI) ou local
  - Image  (.jpg, .png, .tiff)        → OCR Tesseract (arabe + latin)
  - PDF    (.pdf)                     → pdf2image + OCR
  - Texte  (.txt)                     → lecture directe

Usage:
  python capture_layer.py --input fichier.pdf
  python capture_layer.py --input audio.mp3 --whisper-api-key sk-...
  python capture_layer.py --input /dossier/  # traitement batch
  python capture_layer.py --demo             # démo sans fichiers réels
"""

import os
import sys
import json
import hashlib
import argparse
import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

# Set poppler path for PDF processing
poppler_bin = r'C:\poppler\poppler-23.08.0\Library\bin'
if os.path.exists(os.path.join(poppler_bin, 'pdfinfo.exe')):
    os.environ['PATH'] = poppler_bin + ';' + os.environ.get('PATH', '')

# Set Tesseract path for OCR
tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
if os.path.exists(tesseract_cmd):
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


# ──────────────────────────────────────────────
# Modèle de données — CapturedEvent
# ──────────────────────────────────────────────

@dataclass
class CapturedEvent:
    """
    Unité atomique produite par la Capture Layer.
    Tout ce qui sort de ce module a cette forme —
    le Processing Layer n'a qu'une seule interface à consommer.
    """
    event_id: str          # SHA256 du contenu brut (dédup naturel)
    source_type: str       # "audio" | "image" | "pdf" | "text"
    source_path: str       # chemin ou nom du fichier original
    captured_at: str       # ISO 8601
    raw_text: str          # texte extrait (transcription ou OCR)
    language_hint: str     # "ar-TN" | "fr" | "mixed" | "unknown"
    confidence: float      # 0.0–1.0 (estimée si non fournie)
    metadata: dict         # informations supplémentaires libres

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


def make_event_id(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def detect_language_hint(text: str) -> str:
    """
    Heuristique légère — pas de modèle, juste des caractères et mots-clés.
    En production : remplacer par langdetect ou fastText.
    """
    import re

    arabic_chars = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    latin_chars  = sum(1 for c in text if c.isalpha() and c.isascii())
    total = arabic_chars + latin_chars or 1

    ar_ratio = arabic_chars / total
    if ar_ratio > 0.7:
        return "ar-TN"
    elif ar_ratio > 0.2:
        return "mixed"       # code-switching darija/français — cas fréquent
    elif latin_chars > 0:
        # Try to distinguish between French and English by checking for language-specific patterns
        text_lower = text.lower()

        # French-specific words (very common in French, rare in English)
        french_words = [
            r'\ble\b', r'\bla\b', r'\bles\b', r'\bet\b', r'\bà\b', r'\bun\b', r'\bune\b', r'\bdans\b', r'\bsur\b',
            r'\bavec\b', r'\bpour\b', r'\bpar\b', r'\bmais\b', r'\bou\b', r'\boù\b', r'\bdonc\b', r'\bcar\b',
            r'\bce\b', r'\bcette\b', r'\bces\b', r'\bdu\b', r'\bdes\b', r'\bau\b', r'\baux\b', r'\best\b',
            r'\bsont\b', r'\bêtre\b', r'\bété\b', r'\bfaire\b', r'\bfait\b', r'\bdire\b', r'\bdit\b',
            r'\baller\b', r'\bva\b', r'\bvais\b', r'\bde\b', r'\bque\b', r'\bqui\b', r'\bne\b', r'\bpas\b',
            r'\bje\b', r'\btu\b', r'\bil\b', r'\belle\b', r'\bnous\b', r'\bvous\b', r'\bils\b', r'\belles\b',
            r'\bme\b', r'\bte\b', r'\bse\b', r'\bmon\b', r'\bton\b', r'\bson\b', r'\bma\b', r'\bta\b', r'\bsa\b'
        ]

        # English-specific words (very common in English, rare in French)
        english_words = [
            r'\bthe\b', r'\band\b', r'\bor\b', r'\bbut\b', r'\bin\b', r'\bon\b', r'\bat\b', r'\bto\b', r'\bfor\b',
            r'\bof\b', r'\bwith\b', r'\bby\b', r'\ban\b', r'\ba\b', r'\bis\b', r'\bare\b', r'\bbe\b', r'\bbeen\b',
            r'\bdo\b', r'\bdoes\b', r'\bdid\b', r'\bgo\b', r'\bgoes\b', r'\bwent\b', r'\bhave\b', r'\bhas\b',
            r'\bhad\b', r'\bwill\b', r'\bwould\b', r'\bcan\b', r'\bcould\b', r'\bshould\b', r'\bthis\b', r'\bthat\b'
        ]

        french_score = sum(1 for word in french_words if re.search(word, text_lower))
        english_score = sum(1 for word in english_words if re.search(word, text_lower))

        # Additional scoring based on common bigrams/trigrams
        french_bigrams = [' de la ', ' de le ', ' du ', ' des ', ' au ', ' aux ', ' ne pas ', ' il y a ']
        english_bigrams = [' of the ', ' in the ', ' on the ', ' at the ', ' to the ', ' for the ', ' with the ']

        french_score += sum(2 for bigram in french_bigrams if bigram in text_lower)
        english_score += sum(2 for bigram in english_bigrams if bigram in text_lower)

        # Strong indicators that override scoring
        strong_french = ['france', 'français', 'française', 'paris', 'bonjour', 'merci', 's\'il vous plaît']
        strong_english = ['english', 'america', 'american', 'british', 'hello', 'thank you', 'please']

        has_strong_french = any(word in text_lower for word in strong_french)
        has_strong_english = any(word in text_lower for word in strong_english)

        if has_strong_french and not has_strong_english:
            return "fr"
        elif has_strong_english and not has_strong_french:
            return "en"

        # If scores are close (within 20%), be more conservative
        score_ratio = max(french_score, english_score) / max(min(french_score, english_score) + 1, 1)

        if score_ratio < 1.2:  # Scores are very close
            # Look at text length and common patterns
            words = re.findall(r'\b\w+\b', text_lower)
            if len(words) > 10:  # Longer text, check for more definitive patterns
                # Count articles (French has more gendered articles)
                gendered_articles = sum(1 for word in ['le', 'la', 'les', 'un', 'une', 'du', 'des'] if word in words)
                neutral_articles = sum(1 for word in ['the', 'a', 'an'] if word in words)

                if gendered_articles > neutral_articles * 2:
                    return "fr"
                elif neutral_articles > gendered_articles:
                    return "en"

            # Default to English for ambiguous cases (since user wants to preserve original)
            return "en"
        else:
            # Clear winner
            return "fr" if french_score > english_score else "en"

    return "unknown"


# ──────────────────────────────────────────────
# Canal 1 — Audio → Whisper
# ──────────────────────────────────────────────

AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".m4a", ".flac", ".webm"}

def process_audio(path: Path, api_key: Optional[str] = None) -> CapturedEvent:
    """
    Transcrit un fichier audio via :
      - Whisper API (OpenAI) si api_key fourni  → production
      - whisper local (pip install openai-whisper) → offline / on-premise

    Note dialect: Whisper gère l'arabe standard. Pour le darija tunisien,
    le fine-tuning local donnera de bien meilleurs résultats (voir ASR pipeline).
    En attendant, passer language="ar" force Whisper vers l'arabe.
    """
    raw_text = ""
    confidence = 0.0
    meta = {}

    if api_key:
        # ── Groq (gsk_...) ou OpenAI (sk-...) ──
        is_groq = api_key.startswith("gsk_")
        try:
            import openai
            if is_groq:
                client = openai.OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
                model_name = "whisper-large-v3"
                meta["provider"] = "groq"
            else:
                client = openai.OpenAI(api_key=api_key)
                model_name = "whisper-1"
                meta["provider"] = "openai"
            with open(path, "rb") as f:
                result = client.audio.transcriptions.create(
                    model=model_name,
                    file=f,
                    # language auto-detected by Whisper
                    response_format="verbose_json",
                )
            raw_text   = result.text
            confidence = 0.85
            meta["model"] = model_name
            meta["duration_s"] = getattr(result, "duration", None)
        except Exception as e:
            raw_text   = f"[ERREUR API Whisper: {e}]"
            confidence = 0.0

    else:
        # ── Mode local (whisper python package) ──
        try:
            import whisper
            model = whisper.load_model("base")     # base = bon compromis vitesse/qualité
            result = model.transcribe(
                str(path),
                # language=None,  # Let Whisper auto-detect the language
                task="transcribe",
                verbose=False,
            )
            raw_text   = result["text"].strip()
            confidence = 0.8
            meta["model"] = "whisper-base-local"
            meta["segments"] = len(result.get("segments", []))
            meta["detected_language"] = result.get("language", "unknown")
        except ImportError:
            raw_text   = (
                "[whisper non installé — "
                "pip install openai-whisper  OU  passer --whisper-api-key]"
            )
            confidence = 0.0
        except Exception as e:
            raw_text   = f"[ERREUR Whisper local: {e}]"
            confidence = 0.0

    return CapturedEvent(
        event_id     = make_event_id(raw_text + str(path)),
        source_type  = "audio",
        source_path  = str(path),
        captured_at  = datetime.datetime.utcnow().isoformat() + "Z",
        raw_text     = raw_text,
        language_hint= detect_language_hint(raw_text),
        confidence   = confidence,
        metadata     = {"file_size_bytes": path.stat().st_size, **meta},
    )


# ──────────────────────────────────────────────
# Canal 2 — Image → OCR Tesseract
# ──────────────────────────────────────────────

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}

def process_image(path: Path) -> CapturedEvent:
    """
    OCR via Tesseract avec support arabe + latin.
    Prérequis système :
      apt install tesseract-ocr tesseract-ocr-ara
    """
    raw_text = ""
    confidence = 0.0
    meta = {}

    try:
        import pytesseract
        from PIL import Image, ImageFilter, ImageOps

        img = Image.open(path)

        # ── Pré-traitement minimal pour améliorer l'OCR ──
        img = img.convert("L")                          # niveaux de gris
        img = ImageOps.autocontrast(img)                # normaliser le contraste
        img = img.filter(ImageFilter.SHARPEN)           # accentuer les bords

        # Essayer arabe + français + anglais (support multilangue)
        raw_text = pytesseract.image_to_string(
            img,
            lang="ara+fra+eng",     # arabe + français + anglais
            config="--psm 6",        # bloc de texte uniforme
        ).strip()

        # Score de confiance moyen par caractère
        data = pytesseract.image_to_data(img, lang="ara+fra+eng", output_type=pytesseract.Output.DICT)
        confs = [c for c in data["conf"] if isinstance(c, (int, float)) and c >= 0]
        confidence = (sum(confs) / len(confs) / 100) if confs else 0.5

        meta["ocr_engine"] = "tesseract"
        meta["image_size"] = f"{img.width}x{img.height}"

    except ImportError:
        raw_text   = "[pytesseract non installé — pip install pytesseract Pillow]"
        confidence = 0.0
    except Exception as e:
        raw_text   = f"[ERREUR OCR image: {e}]"
        confidence = 0.0

    return CapturedEvent(
        event_id     = make_event_id(raw_text + str(path)),
        source_type  = "image",
        source_path  = str(path),
        captured_at  = datetime.datetime.utcnow().isoformat() + "Z",
        raw_text     = raw_text,
        language_hint= detect_language_hint(raw_text),
        confidence   = confidence,
        metadata     = {"file_size_bytes": path.stat().st_size, **meta},
    )


# ──────────────────────────────────────────────
# Canal 3 — PDF → OCR page par page
# ──────────────────────────────────────────────

def process_pdf(path: Path) -> CapturedEvent:
    """
    Stratégie en deux passes :
    1. Extraction texte natif (PyMuPDF/pdfminer) — PDFs nativement textuels
    2. Rasterisation + OCR (pdf2image + Tesseract) — PDFs scannés
    """
    raw_text = ""
    confidence = 0.0
    meta = {}

    # ── Passe 1 : texte natif ──
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(path))
        pages_text = [page.get_text() for page in doc]
        native_text = "\n\n".join(pages_text).strip()
        doc.close()

        if len(native_text) > 50:              # PDF textuel → on s'arrête là
            raw_text   = native_text
            confidence = 0.95
            meta["extraction"] = "native-text"
            meta["pages"] = len(pages_text)

    except ImportError:
        pass   # PyMuPDF absent → passer à la passe 2

    # ── Passe 2 : OCR si pas de texte natif ──
    if not raw_text:
        try:
            from pdf2image import convert_from_path
            from PIL import ImageOps, ImageFilter

            pages = convert_from_path(str(path), dpi=300, poppler_path=poppler_bin)
            texts = []
            for page_img in pages:
                page_img = page_img.convert("L")
                page_img = ImageOps.autocontrast(page_img)
                page_img = page_img.filter(ImageFilter.SHARPEN)
                texts.append(pytesseract.image_to_string(page_img, lang="ara+fra+eng", config="--psm 6"))

            raw_text   = "\n\n".join(texts).strip()
            confidence = 0.75
            meta["extraction"] = "ocr-rasterized"
            meta["pages"] = len(pages)

        except ImportError:
            raw_text   = "[pdf2image ou pytesseract manquant — pip install pdf2image pytesseract]"
            confidence = 0.0
        except Exception as e:
            if "poppler" in str(e).lower() or "page count" in str(e).lower():
                raw_text = (
                    "[PDF scanné détecté - OCR requis] Ce PDF semble être scanné (image). "
                    "Pour traiter les PDFs scannés, installez poppler: "
                    "1. Téléchargez depuis https://blog.alivate.com.au/poppler-windows/ "
                    "2. Extrayez dans C:\\poppler "
                    "3. Redémarrez l'application. "
                    f"Erreur technique: {e}"
                )
            else:
                raw_text   = f"[ERREUR OCR PDF: {e}]"
            confidence = 0.0

    return CapturedEvent(
        event_id     = make_event_id(raw_text + str(path)),
        source_type  = "pdf",
        source_path  = str(path),
        captured_at  = datetime.datetime.utcnow().isoformat() + "Z",
        raw_text     = raw_text,
        language_hint= detect_language_hint(raw_text),
        confidence   = confidence,
        metadata     = {"file_size_bytes": path.stat().st_size, **meta},
    )


# ──────────────────────────────────────────────
# Canal 4 — Texte brut
# ──────────────────────────────────────────────

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".xml", ".hl7"}

def process_text(path: Path) -> CapturedEvent:
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
        confidence = 1.0
    except Exception as e:
        raw_text   = f"[ERREUR lecture texte: {e}]"
        confidence = 0.0

    return CapturedEvent(
        event_id     = make_event_id(raw_text),
        source_type  = "text",
        source_path  = str(path),
        captured_at  = datetime.datetime.utcnow().isoformat() + "Z",
        raw_text     = raw_text,
        language_hint= detect_language_hint(raw_text),
        confidence   = confidence,
        metadata     = {"file_size_bytes": path.stat().st_size, "encoding": "utf-8"},
    )


# ──────────────────────────────────────────────
# Router principal — detect type → process
# ──────────────────────────────────────────────

def process_file(path: Path, whisper_api_key: Optional[str] = None) -> CapturedEvent:
    """
    Point d'entrée unique. Détecte le type et route vers le bon canal.
    C'est l'interface que le reste du système appelle.
    """
    ext = path.suffix.lower()

    if ext in AUDIO_EXTENSIONS:
        return process_audio(path, api_key=whisper_api_key)
    elif ext in IMAGE_EXTENSIONS:
        return process_image(path)
    elif ext == ".pdf":
        return process_pdf(path)
    elif ext in TEXT_EXTENSIONS:
        return process_text(path)
    else:
        # Type inconnu → tenter lecture texte
        return CapturedEvent(
            event_id     = make_event_id(str(path)),
            source_type  = "unknown",
            source_path  = str(path),
            captured_at  = datetime.datetime.utcnow().isoformat() + "Z",
            raw_text     = f"[Type non supporté: {ext}]",
            language_hint= "unknown",
            confidence   = 0.0,
            metadata     = {},
        )


def process_batch(folder: Path, whisper_api_key: Optional[str] = None) -> list[CapturedEvent]:
    """Traite tous les fichiers d'un dossier récursivement."""
    supported = AUDIO_EXTENSIONS | IMAGE_EXTENSIONS | TEXT_EXTENSIONS | {".pdf"}
    files = [f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in supported]

    events = []
    for i, file in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {file.name} ...", end=" ")
        event = process_file(file, whisper_api_key)
        events.append(event)
        status = "OK" if event.confidence > 0 else "ERR"
        print(f"{status} — {event.source_type} | conf={event.confidence:.2f} | lang={event.language_hint}")

    return events


# ──────────────────────────────────────────────
# Publication vers Kafka (optionnel)
# ──────────────────────────────────────────────

def publish_to_kafka(event: CapturedEvent, bootstrap_servers: str = "localhost:9092"):
    """
    Publie l'événement sur le topic Kafka approprié.
    Topic naming: capture.{source_type}  ex: capture.audio, capture.pdf
    Nécessite: pip install kafka-python
    """
    try:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: v.encode("utf-8"),
        )
        topic = f"capture.{event.source_type}"
        producer.send(topic, value=event.to_json())
        producer.flush()
        return True
    except ImportError:
        print("  [Kafka non disponible — pip install kafka-python]")
        return False
    except Exception as e:
        print(f"  [Erreur Kafka: {e}]")
        return False


# ──────────────────────────────────────────────
# Mode démo — sans fichiers réels
# ──────────────────────────────────────────────

def run_demo():
    """
    Simule la pipeline complète avec des données fictives réalistes
    pour tester la structure sans fichiers réels.
    """
    print("\n" + "="*60)
    print("  DÉMO — Capture Layer (données simulées)")
    print("="*60)

    samples = [
        ("audio",  "consultation_dr_ben_ali_20240103.m4a",
         "المريض يشكو من صداع شديد منذ ثلاثة أيام، وكذلك يعاني من ارتفاع في الضغط. "
         "J'ai prescrit Amlor 5mg et Paracetamol.",
         0.82, "mixed"),

        ("image",  "ordonnance_scan_001.jpg",
         "Nom: Ben Salah Mohamed  Age: 47\n"
         "Diagnostic: HTA grade II\n"
         "Traitement: Amlodipine 5mg — 1cp/j  |  Metformine 500mg — 2cp/j",
         0.71, "mixed"),

        ("pdf",    "compte_rendu_radio_thorax.pdf",
         "Radiographie thoracique de face\n"
         "Indication: Toux persistante\n"
         "Résultat: Pas d'opacité parenchymateuse. Silhouette cardiaque normale. "
         "Conclusion: Examen normal.",
         0.95, "fr"),

        ("text",   "lab_results_hl7.txt",
         "MSH|^~\\&|LAB|HOPITAL_SFAX|HIS||20240103||ORU^R01\n"
         "PID|||12345^^^||Ben Ammar^Fatma||19780512\n"
         "OBX|1|NM|2345-7^Glucose||5.8|mmol/L|3.9-6.1||||F",
         1.0, "unknown"),
    ]

    events = []
    for source_type, filename, text, conf, lang in samples:
        event = CapturedEvent(
            event_id     = make_event_id(text),
            source_type  = source_type,
            source_path  = f"/demo/{filename}",
            captured_at  = datetime.datetime.utcnow().isoformat() + "Z",
            raw_text     = text,
            language_hint= lang,
            confidence   = conf,
            metadata     = {"demo": True},
        )
        events.append(event)

        print(f"\n[ {source_type.upper()} ] {filename}")
        print(f"  event_id   : {event.event_id}")
        print(f"  langue     : {event.language_hint}")
        print(f"  confiance  : {event.confidence:.0%}")
        print(f"  texte      : {event.raw_text[:120]}{'...' if len(event.raw_text) > 120 else ''}")

    # Sauvegarder les événements JSONL (format pipeline)
    out_path = Path("demo_events.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for e in events:
            f.write(e.to_json().replace("\n", " ") + "\n")

    print(f"\n{'='*60}")
    print(f"  {len(events)} événements capturés → {out_path.name}")
    print(f"  Prochaine étape : Processing Layer (NLP, FHIR, anonymisation)")
    print("="*60 + "\n")

    return events


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Capture Layer — pipeline audio/document/texte → CapturedEvent JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  python capture_layer.py --demo
  python capture_layer.py --input consultation.mp3
  python capture_layer.py --input ordonnance.pdf --output events.jsonl
  python capture_layer.py --input /data/inbox/ --kafka localhost:9092
  python capture_layer.py --input audio.m4a --whisper-api-key sk-...
        """
    )
    parser.add_argument("--input",           help="Fichier ou dossier à traiter")
    parser.add_argument("--output",          help="Fichier de sortie JSONL (défaut: stdout)")
    parser.add_argument("--whisper-api-key", help="Clé API OpenAI pour Whisper (sinon: whisper local)")
    parser.add_argument("--kafka",           help="Kafka bootstrap servers  ex: localhost:9092")
    parser.add_argument("--demo",            action="store_true", help="Lancer la démo sans fichiers réels")
    args = parser.parse_args()

    if args.demo or not args.input:
        run_demo()
        return

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Erreur: {input_path} introuvable", file=sys.stderr)
        sys.exit(1)

    # Traitement
    if input_path.is_dir():
        print(f"\nBatch: {input_path} ...")
        events = process_batch(input_path, args.whisper_api_key)
    else:
        event = process_file(input_path, args.whisper_api_key)
        events = [event]

    # Sortie
    lines = [e.to_json().replace("\n", " ") for e in events]

    if args.output:
        Path(args.output).write_text("\n".join(lines), encoding="utf-8")
        print(f"\n{len(events)} événement(s) → {args.output}")
    else:
        for line in lines:
            print(line)

    # Kafka (optionnel)
    if args.kafka:
        for event in events:
            ok = publish_to_kafka(event, bootstrap_servers=args.kafka)
            if ok:
                print(f"  Publié: capture.{event.source_type} [{event.event_id}]")

    print(f"\nCapture terminée: {len(events)} événement(s) produits.")


if __name__ == "__main__":
    main()