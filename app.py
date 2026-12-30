from flask import Flask, request, render_template, redirect, url_for, session, jsonify, flash
from werkzeug.utils import secure_filename
import os
import numpy as np
import pandas as pd
import json
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from transformers import pipeline, AutoTokenizer
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from transformers import BartForConditionalGeneration, BartTokenizer
import PyPDF2
import docx
from collections import Counter
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime
import dateparser
import country_converter as coco
from langdetect import detect
from deep_translator import GoogleTranslator
from nltk.tokenize import sent_tokenize, word_tokenize
from flask import request, jsonify
import os
from werkzeug.utils import secure_filename
import PyPDF2
import docx
import tempfile
from flask import jsonify, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Add allowed file extensions
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt', 'doc'}
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_file(file_path, filename):
    """Extract text from different file formats"""
    if filename.endswith('.pdf'):
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return None
            
    elif filename.endswith(('.docx', '.doc')):
        try:
            doc = docx.Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text
        except Exception as e:
            print(f"Error reading DOCX: {e}")
            return None
            
    elif filename.endswith('.txt'):
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            print(f"Error reading TXT: {e}")
            return None
    
    return None


# Download NLTK data (add to initialization section)
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    pass

def smart_document_chunking(text, max_chunk_size=500, overlap=50):
    """
    Improved document chunking that respects sentence boundaries
    and maintains context with overlapping chunks using NLTK.
    """
    # Use NLTK for sentence segmentation
    sentences = sent_tokenize(text)
    sentences = [sent.strip() for sent in sentences if sent.strip()]
    
    chunks = []
    current_chunk = []
    current_size = 0
    
    for sentence in sentences:
        sentence_size = len(word_tokenize(sentence))
        
        # If adding this sentence would exceed the max size
        if current_size + sentence_size > max_chunk_size and current_chunk:
            # Save the current chunk
            chunks.append(" ".join(current_chunk))
            
            # Keep overlap sentences for context
            overlap_count = max(1, overlap // 20)  # Ensure at least 1 sentence overlap
            overlap_sentences = current_chunk[-overlap_count:] if len(current_chunk) > overlap_count else current_chunk
            current_chunk = overlap_sentences
            current_size = sum(len(word_tokenize(s)) for s in current_chunk)
        
        current_chunk.append(sentence)
        current_size += sentence_size
    
    # Add the last chunk if it exists
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def enhanced_find_relevant_chunk(question, chunks, top_k=3):
    """
    Find the most relevant chunks using TF-IDF and semantic similarity
    """
    # Combine question with chunks for TF-IDF
    all_texts = [question] + chunks
    
    # Calculate TF-IDF vectors
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # Calculate cosine similarity between question and chunks
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    
    # Get top-k most similar chunks
    top_indices = similarities.argsort()[-top_k:][::-1]
    top_chunks = [chunks[i] for i in top_indices]
    top_scores = [similarities[i] for i in top_indices]
    
    return top_chunks, top_scores

def answer_with_confidence(question, context_chunks):
    """
    Enhanced QA with confidence scoring and multiple context evaluation
    """
    answers = []
    
    for chunk in context_chunks:
        try:
            result = qa_pipeline({'question': question, 'context': chunk})
            answers.append({
                'answer': result['answer'],
                'score': result['score'],
                'context': chunk
            })
        except:
            continue
    
    if not answers:
        return "I couldn't find a clear answer to that in the document.", 0.0
    
    # Sort by confidence score
    answers.sort(key=lambda x: x['score'], reverse=True)
    
    # Return the best answer if it meets confidence threshold
    best_answer = answers[0]
    if best_answer['score'] >= 0.1:
        return best_answer['answer'], best_answer['score']
    else:
        return "I couldn't find a clear answer to that in the document.", 0.0

def extract_key_phrases(text):
    """
    Extract key phrases from text using simple regex patterns
    """
    # Patterns for common entity types
    patterns = {
        'PERSON': r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b',  # Simple name pattern
        'ORGANIZATION': r'\b([A-Z][a-zA-Z&]+(?: [A-Z][a-zA-Z&]+)*)\b',  # Capitalized words
        'DATE': r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4})\b',  # Date patterns
        'LOCATION': r'\b([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*)\b'  # Location-like words
    }
    
    entities = {}
    
    for entity_type, pattern in patterns.items():
        matches = re.findall(pattern, text)
        if matches:
            entities[entity_type] = list(set(matches))  # Remove duplicates
    
    return entities

def improve_question_understanding(question, document_phrases):
    """
    Enhance question understanding using document context without spaCy
    """
    enhanced_question = question
    
    # Simple pronoun resolution based on document context
    pronoun_map = {
        'he': 'PERSON', 'she': 'PERSON', 'it': 'ORGANIZATION', 
        'they': 'PERSON', 'his': 'PERSON', 'her': 'PERSON', 'their': 'PERSON'
    }
    
    words = word_tokenize(question.lower())
    
    for i, word in enumerate(words):
        if word in pronoun_map:
            entity_type = pronoun_map[word]
            if entity_type in document_phrases and document_phrases[entity_type]:
                # Replace pronoun with the most likely entity
                original_word = word_tokenize(question)[i]
                enhanced_question = enhanced_question.replace(
                    original_word, document_phrases[entity_type][0]
                )
    
    return enhanced_question

# Update the chat function

# Load jurisdictional mapping
with open('jurisdictional_mapping.json', 'r', encoding='utf-8') as f:
    jurisdiction_data = json.load(f)

# Add after other model initializations
legal_term_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
app = Flask(__name__)
app.secret_key = 'legal-iq'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load models
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
summarization_model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')
tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
tokenizer_s = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

# Allowed file types
ALLOWED_EXTENSIONS = {'pdf', 'docx'}

# Global variables for document content and embeddings
document_content = None
document_embeddings = None

# Load legal datasets
with open('ipc_qa.json', 'r', encoding='utf-8') as f:
    ipc_data = json.load(f)

with open('compliance_rules.json', 'r', encoding='utf-8') as f:
    compliance_rules = json.load(f)

# Load Indian murder cases dataset
with open('indian_murder_cases_dataset.json', 'r', encoding='utf-8') as f:
    murder_cases_data = json.load(f)

# Create context strings from the Q&A pairs
ipc_contexts = [f"Q: {item['question']} A: {item['answer']}" for item in ipc_data]
ipc_embeddings = embedding_model.encode(ipc_contexts, convert_to_tensor=True)

# Create context strings from the murder cases
murder_cases_contexts = []
for case in murder_cases_data:
    context_parts = []
    if 'case_name' in case and case['case_name']:
        context_parts.append(f"Case: {case['case_name']}")
    if 'summary' in case and case['summary']:
        context_parts.append(f"Summary: {case['summary']}")
    if 'qa_pairs' in case and case['qa_pairs']:
        for qa in case['qa_pairs']:
            if 'question' in qa and qa['question'] and 'answer' in qa and qa['answer']:
                context_parts.append(f"Q: {qa['question']} A: {qa['answer']}")
    murder_cases_contexts.append(" ".join(context_parts))

murder_cases_embeddings = embedding_model.encode(murder_cases_contexts, convert_to_tensor=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text(filepath):
    """Extracts text from PDF or DOCX files."""
    text = ""
    if filepath.endswith('.pdf'):
        with open(filepath, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = '\n'.join(page.extract_text() for page in reader.pages if page.extract_text())
    elif filepath.endswith('.docx'):
        doc = docx.Document(filepath)
        text = '\n'.join(para.text for para in doc.paragraphs)
    return text.strip()

def summarize_text(text):
    """Summarizes the given document text."""
    # If text is too long, truncate it to avoid model limitations
    if len(text.split()) > 1000:
        sentences = nltk.sent_tokenize(text)
        # Take first 40 sentences or until we reach ~1000 words
        truncated_text = []
        word_count = 0
        for sentence in sentences:
            words_in_sentence = len(sentence.split())
            if word_count + words_in_sentence > 1000:
                break
            truncated_text.append(sentence)
            word_count += words_in_sentence
        text = ' '.join(truncated_text)
    
    inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
    summary_ids = summarization_model.generate(inputs['input_ids'], max_length=200, min_length=50, length_penalty=2.0, num_beams=4)
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def extract_keywords(text, top_n=5):
    """Extracts top keywords to infer the document's purpose."""
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    common_words = Counter(words).most_common(top_n)
    return [word for word, _ in common_words]

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(tokens)

def retrieve_legal_info(query, vectorizer, legal_text_vectors, df):
    query = preprocess_text(query)
    query_vector = vectorizer.transform([query])
    similarity_scores = cosine_similarity(query_vector, legal_text_vectors).flatten()
    best_match_idx = np.argmax(similarity_scores)
    
    # Get the case details
    case = df.iloc[best_match_idx]
    
    # Format the case details into a readable summary
    case_summary = format_case_summary(case)
    
    return {
        "Matched_Legal_Text": case_summary,
        "Relevance_Score": similarity_scores[best_match_idx],
        "Case_Outcome": case.get('outcome', None),
        "Case_Details": case.to_dict()
    }

def retrieve_murder_case(query):
    """Retrieve the most relevant murder case based on the query."""
    query_embedding = embedding_model.encode(query, convert_to_tensor=True)
    similarities = util.pytorch_cos_sim(query_embedding, murder_cases_embeddings)[0]
    best_match_idx = similarities.argmax().item()
    
    case = murder_cases_data[best_match_idx]
    case_summary = format_murder_case_summary(case)
    
    return {
        "Matched_Case": case_summary,
        "Relevance_Score": similarities[best_match_idx].item(),
        "Case_Details": case
    }

def format_murder_case_summary(case):
    """Format the murder case details into a readable summary"""
    summary = ""
    
    # Add case name if available
    if 'case_name' in case and case['case_name']:
        summary += f"Case Name: {case['case_name']}\n\n"
    
    # Add summary if available
    if 'summary' in case and case['summary']:
        summary += f"Summary: {case['summary']}\n\n"
    
    # Add Q&A pairs if available
    if 'qa_pairs' in case and case['qa_pairs']:
        summary += "Key Questions and Answers:\n"
        for i, qa in enumerate(case['qa_pairs'][:5]):  # Limit to first 5 Q&A pairs
            if 'question' in qa and qa['question'] and 'answer' in qa and qa['answer']:
                summary += f"{i+1}. Q: {qa['question']}\n   A: {qa['answer']}\n\n"
    
    return summary

def format_case_summary(case):
    """Format the case details into a readable summary"""
    summary = ""
    
    # Add case name if available
    if 'case_name' in case and case['case_name']:
        summary += f"The case name is: {case['case_name']}\n"
    
    # Add judgment date if available
    if 'judgement_date' in case and case['judgement_date']:
        # Try to parse and format the date
        try:
            parsed_date = dateparser.parse(str(case['judgement_date']))
            if parsed_date:
                formatted_date = parsed_date.strftime('%B %d, %Y')
                summary += f"The judgment date was: {formatted_date}\n"
            else:
                summary += f"The judgment date was: {case['judgement_date']}\n"
        except:
            summary += f"The judgment date was: {case['judgement_date']}\n"
    
    # Add question if available
    if 'question' in case and case['question']:
        summary += f"\nQuestion: {case['question']}\n"
    
    # Add answer if available
    if 'answer' in case and case['answer']:
        summary += f"\nAnswer: {case['answer']}\n"
    
    # Add context if available (truncated if long)
    if 'context' in case and case['context']:
        context = case['context']
        summary += f"\nContext: {context[:500]}{'...' if len(context) > 500 else ''}\n"
    
    return summary

def get_legal_answer(query, context):
    result = qa_pipeline({'context': context, 'question': query})
    return result['answer']

def load_data():
    # Load the IndicLegalQA dataset
    with open('indian_murder_cases_dataset.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Create a combined text field for similarity search
    text_fields = []
    if 'case_name' in df.columns:
        text_fields.append(df['case_name'])
    if 'question' in df.columns:
        text_fields.append(df['question'])
    if 'answer' in df.columns:
        text_fields.append(df['answer'])
    if 'context' in df.columns:
        text_fields.append(df['context'])
    
    df['content'] = df.apply(lambda row: ' '.join(
        str(row[field]) for field in ['case_name', 'question', 'answer', 'context'] 
        if field in row and row[field]), axis=1)
    
    # Add a dummy outcome column if your dataset doesn't have one
    if "outcome" not in df.columns:
        df["outcome"] = np.random.choice(["Positive", "Negative"], size=len(df))
    
    return df

def train_vectorizer(texts):
    vectorizer = TfidfVectorizer()
    legal_text_vectors = vectorizer.fit_transform(texts)
    return vectorizer, legal_text_vectors

# Load data and initialize models
df = load_data()
vectorizer, legal_text_vectors = train_vectorizer(df["content"])

def get_ipc_answer(query, context):
    if query.lower().startswith("section"):
        section_num = query.split()[1].strip()
        for item in ipc_data:
            if item['section'].lower() == section_num.lower():
                return f"Section {item['section']}: {item['description']}\nPunishment: {item.get('punishment', 'Not specified')}"
    
    result = qa_pipeline({'context': context, 'question': query})
    return result['answer']

def check_compliance(document_text, doc_type=None):
    """
    Check document compliance with various regulations based on document type or content.
    Returns a dictionary with compliance results.
    """
    results = {
        'missing_clauses': [],
        'compliance_issues': [],
        'recommendations': [],
        'compliance_score': 100  # Start with 100 and deduct for issues
    }
    
    # Enhanced keyword detection for document type
    doc_keywords = [word.lower() for word in extract_keywords(document_text, top_n=30)]
    
    # Document type detection weights
    type_scores = {
        'contract': sum(1 for word in doc_keywords if word in ['contract', 'agreement', 'nda', 'clause', 'party', 'term']),
        'privacy_policy': sum(1 for word in doc_keywords if word in ['privacy', 'policy', 'gdpr', 'data', 'personal', 'information']),
        'company_document': sum(1 for word in doc_keywords if word in ['company', 'incorporation', 'board', 'meeting', 'resolution', 'shareholder'])
    }
    
    # Determine document type if not specified
    if not doc_type:
        max_score = max(type_scores.values())
        if max_score > 3:  # Minimum threshold
            doc_type = max(type_scores, key=type_scores.get)
        else:
            doc_type = 'general'
    
    # Check for required clauses based on document type
    required_clauses = compliance_rules.get(doc_type, {}).get('required_clauses', [])
    
    for clause in required_clauses:
        # Check if clause exists in document using multiple patterns
        clause_found = False
        for pattern in clause['patterns']:
            try:
                if re.search(pattern, document_text, re.IGNORECASE):
                    clause_found = True
                    break
            except re.error:
                # Handle invalid regex patterns
                continue
        
        if not clause_found:
            results['missing_clauses'].append({
                'clause_name': clause['name'],
                'description': clause['description'],
                'regulation': clause['regulation'],
                'severity': clause['severity']
            })
            # Deduct points based on severity (high: 10, medium: 5, low: 2)
            results['compliance_score'] -= {'high': 10, 'medium': 5, 'low': 2}[clause['severity']]
    
    # Check for compliance issues (prohibited language, etc.)
    prohibited_items = compliance_rules.get(doc_type, {}).get('prohibited_items', [])
    
    for item in prohibited_items:
        try:
            matches = re.finditer(item['pattern'], document_text, re.IGNORECASE)
            for match in matches:
                results['compliance_issues'].append({
                    'issue': item['name'],
                    'example': match.group(0),
                    'description': item['description'],
                    'regulation': item['regulation'],
                    'severity': item['severity']
                })
                # Deduct points based on severity
                results['compliance_score'] -= {'high': 15, 'medium': 8, 'low': 3}[item['severity']]
        except re.error:
            # Skip invalid regex patterns
            continue
    
    # Ensure compliance score doesn't go below 0
    results['compliance_score'] = max(0, results['compliance_score'])
    
    # Generate recommendations
    if results['missing_clauses']:
        results['recommendations'].append("Add missing clauses as identified in the report.")
    if results['compliance_issues']:
        results['recommendations'].append("Review and modify problematic language identified in the report.")
    
    # Add general recommendations based on document type
    general_recommendations = compliance_rules.get(doc_type, {}).get('recommendations', [])
    results['recommendations'].extend(general_recommendations)
    
    # Add document type to results
    results['document_type'] = doc_type.replace('_', ' ').title()
    
    return results

NEGATION_TOKENS = {"not", "no", "never", "n't", "cannot", "can't", "didn't", "did not", "won't", "wouldn't", "shouldn't"}

def split_sentences(text):
    """Return list of non-empty sentences from the text."""
    sents = nltk.sent_tokenize(text)
    return [s.strip() for s in sents if s.strip()]

def contains_negation(s):
    lower = s.lower()
    return any(tok in lower for tok in NEGATION_TOKENS)

def extract_numbers_and_dates(s):
    """Return simple numeric tokens and parsed date (if any)."""
    numbers = re.findall(r'\b\d+(?:[,.\d]*\d+)?\b', s)
    parsed_date = None
    try:
        dt = dateparser.search.search_dates(s)
        if dt:
            parsed_date = [d[1] for d in dt]
    except Exception:
        parsed_date = None
    return numbers, parsed_date

def detect_similar_pairs(sentences, sim_threshold=0.68):
    """
    Return list of tuples (i, j, score) where sentences i and j are semantically similar.
    Lower threshold (0.6-0.75) recommended for short witness sentences.
    """
    if not sentences:
        return []
    embeddings = embedding_model.encode(sentences, convert_to_tensor=True)
    cos = util.pytorch_cos_sim(embeddings, embeddings).cpu().numpy()
    pairs = []
    n = len(sentences)
    for i in range(n):
        for j in range(i+1, n):
            score = float(cos[i][j])
            if score >= sim_threshold:
                pairs.append((i, j, score))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs

def classify_pair_for_issue(s1, s2):
    """
    Heuristic classification: contradiction, vagueness, numeric/date mismatch, or potential corroboration.
    """
    issues = []
    if contains_negation(s1) != contains_negation(s2):
        issues.append('contradiction_negation')

    nums1, dates1 = extract_numbers_and_dates(s1)
    nums2, dates2 = extract_numbers_and_dates(s2)
    if nums1 and nums2 and set(nums1) != set(nums2):
        issues.append('numeric_mismatch')
    if dates1 and dates2:
        try:
            dstr1 = [d.date() for d in dates1]
            dstr2 = [d.date() for d in dates2]
            if set(dstr1).isdisjoint(set(dstr2)):
                issues.append('date_mismatch')
        except Exception:
            pass

    vague_tokens = ['maybe', 'might', 'possibly', 'perhaps', 'could be', 'I think', 'I guess']
    if any(tok in s1.lower() for tok in vague_tokens) or any(tok in s2.lower() for tok in vague_tokens):
        issues.append('vagueness')

    if not issues:
        issues.append('possible_inconsistency')

    return issues

def generate_questions_for_pair(s1, s2, issues, idx1, idx2):
    """
    Build targeted cross-examination questions (list of strings) for a problematic sentence pair.
    idx1/idx2: sentence indices (useful to reference).
    """
    q = []
    if 'contradiction_negation' in issues:
        q.append(f"You stated earlier: \"{s1}\". But you later said: \"{s2}\". Can you explain which of these is correct and why they differ?")
        q.append("Did you mean to say the opposite earlier, or did you change your memory? Please explain the sequence clearly.")
        q.append("Were you under any influence, confusion, or miscommunication when you made the earlier statement?")
    if 'numeric_mismatch' in issues:
        q.append(f"You gave different numbers in your statements: \"{s1}\" vs \"{s2}\". Which number is accurate? How did you arrive at that figure?")
        q.append("Do you have any documents or records to support the correct number?")
    if 'date_mismatch' in issues:
        q.append(f"Your account contains conflicting dates: \"{s1}\" vs \"{s2}\". Can you tell us the exact date and how you remember it?")
        q.append("Is there any physical evidence (calendar, receipt, message) that confirms your timeline?")
    if 'vagueness' in issues:
        q.append(f"You used uncertain language in these statements: \"{s1}\" and \"{s2}\". Can you be precise now — what exactly happened and when?")
        q.append("Please answer yes or no: did event X happen on that day? (If yes, provide details.)")
    if 'possible_inconsistency' in issues:
        q.append(f"These two parts of your testimony are very similar but contain different details: \"{s1}\" vs \"{s2}\". Can you reconcile them for the court?")
        q.append("Who else was present when this occurred? Could they confirm your account?")
    q.append("On a scale of 1 to 10, how confident are you about this specific detail? Why?")
    q.append("What is the source of your knowledge for this statement — did you see it directly, hear it from someone, or infer it?")
    return q

def detect_jurisdiction(text):
    """
    Detect the jurisdiction(s) mentioned in a legal text.
    Returns a list of country codes (ISO2).
    """
    # Extract country names
    countries = []
    for country in coco.CountryConverter().data['name_short']:
        if re.search(r'\b' + re.escape(country) + r'\b', text, re.IGNORECASE):
            countries.append(country)
    
    # Convert to ISO2 codes
    iso2_codes = coco.convert(names=countries, to='ISO2')
    return iso2_codes if iso2_codes else ['US']  # Default to US if none detected

def translate_legal_term(term, target_lang='en'):
    """
    Translate a legal term to the target language.
    """
    try:
        src_lang = detect(term)
        if src_lang == target_lang:
            return term
        return GoogleTranslator(source=src_lang, target=target_lang).translate(term)
    except:
        return term  # Return original if translation fails

def extract_legal_terms(text):
    """
    Extract legal terms from the text using patterns and keywords.
    Returns a list of found legal terms.
    """
    legal_keywords = [
        'breach', 'contract', 'negligence', 'liability', 'damages',
        'injunction', 'motion', 'discovery', 'appeal', 'jurisdiction',
        'precedent', 'statute', 'regulation', 'plaintiff', 'defendant',
        'consideration', 'tort', 'fiduciary', 'indemnification', 'arbitration'
    ]
    
    found_terms = []
    for term in legal_keywords:
        if re.search(r'\b' + term + r'\b', text, re.IGNORECASE):
            found_terms.append(term.lower())
    
    return list(set(found_terms))  # Remove duplicates

def find_cross_jurisdictional_matches(clause_text, source_jurisdiction='US'):
    """
    Find equivalent or similar legal clauses across different jurisdictions.
    Returns a dictionary of matches with analysis.
    """
    # Preprocess the clause
    processed_text = preprocess_text(clause_text)
    clause_embedding = legal_term_model.encode(processed_text, convert_to_tensor=True)
    
    results = {
        'source_clause': clause_text,
        'source_jurisdiction': source_jurisdiction,
        'matches': [],
        'warnings': [],
        'recommendations': []
    }
    
    # Compare against all jurisdictions
    for jurisdiction, clauses in jurisdiction_data.items():
        if jurisdiction == source_jurisdiction:
            continue  # Skip source jurisdiction
            
        for clause in clauses:
            # Compare embeddings
            target_embedding = legal_term_model.encode(clause['text'], convert_to_tensor=True)
            similarity = util.pytorch_cos_sim(clause_embedding, target_embedding).item()
            
            if similarity > 0.65:  # Threshold for potential match
                match = {
                    'jurisdiction': jurisdiction,
                    'clause_text': clause['text'],
                    'similarity_score': round(similarity, 2),
                    'equivalent_terms': [],
                    'differences': []
                }
                
                # Compare key terms
                source_terms = extract_legal_terms(clause_text)
                target_terms = extract_legal_terms(clause['text'])
                
                # Find equivalent terms
                for st in source_terms:
                    for tt in target_terms:
                        if st.lower() == tt.lower():
                            match['equivalent_terms'].append((st, tt))
                
                # Find differences
                unique_source = set(source_terms) - set(t[0] for t in match['equivalent_terms'])
                unique_target = set(target_terms) - set(t[1] for t in match['equivalent_terms'])
                
                if unique_source or unique_target:
                    match['differences'] = {
                        'unique_to_source': list(unique_source),
                        'unique_to_target': list(unique_target)
                    }
                
                # Add warnings if significant differences
                if len(unique_source) > 2 or len(unique_target) > 2:
                    match['warning'] = "Significant terminological differences detected"
                    results['warnings'].append(
                        f"Significant differences found in {jurisdiction} version of this clause"
                    )
                
                results['matches'].append(match)
    
    # Generate recommendations based on findings
    if results['matches']:
        results['recommendations'].append(
            "Consider consulting a local legal expert for jurisdictions with significant differences"
        )
    else:
        results['recommendations'].append(
            "No direct matches found in other jurisdictions - this may be jurisdiction-specific"
        )
    
    # Sort matches by similarity score
    results['matches'].sort(key=lambda x: x['similarity_score'], reverse=True)
    
    return results

def analyze_jurisdictional_risks(document_text):
    """
    Analyze a document for potential cross-jurisdictional risks.
    Returns a risk assessment report.
    """
    # Extract clauses (simple approach - split by sections)
    clauses = re.split(r'\n\s*(?:Section|Article|Clause)\s+\d+[.:]?\s*', document_text)
    clauses = [c.strip() for c in clauses if c.strip()]
    
    report = {
        'jurisdictions_detected': detect_jurisdiction(document_text),
        'clause_analysis': [],
        'overall_risk_score': 0,
        'high_risk_clauses': []
    }
    
    # Analyze each clause
    for clause in clauses[:20]:  # Limit to first 20 clauses for performance
        clause_data = {
            'text': clause[:500] + '...' if len(clause) > 500 else clause,
            'jurisdictional_matches': find_cross_jurisdictional_matches(clause)
        }
        report['clause_analysis'].append(clause_data)
        
        # Calculate risk (simple heuristic)
        if clause_data['jurisdictional_matches']['warnings']:
            report['overall_risk_score'] += 10
            if any('Significant' in w for w in clause_data['jurisdictional_matches']['warnings']):
                report['high_risk_clauses'].append({
                    'clause': clause[:300] + '...',
                    'issues': clause_data['jurisdictional_matches']['warnings']
                })
    
    # Normalize risk score
    report['overall_risk_score'] = min(100, report['overall_risk_score'])
    report['risk_level'] = (
        'High' if report['overall_risk_score'] > 60 else
        'Medium' if report['overall_risk_score'] > 30 else 'Low'
    )
    
    # Generate recommendations
    if report['risk_level'] == 'High':
        report['recommendations'] = [
            "This document contains clauses with significant cross-jurisdictional variations",
            "Strongly recommend consultation with legal experts in all applicable jurisdictions",
            "Consider creating jurisdiction-specific versions of high-risk clauses"
        ]
    elif report['risk_level'] == 'Medium':
        report['recommendations'] = [
            "Some cross-jurisdictional variations detected",
            "Recommend review by legal team for international applicability"
        ]
    else:
        report['recommendations'] = [
            "Minimal cross-jurisdictional risks detected",
            "Standard international compliance review recommended"
        ]
    
    return report

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/past_cases', methods=['GET', 'POST'])
def past_cases():
    query = None
    text = None
    summary = None
    answer = None
    outcome = None
    case_details = None
    case_type = request.form.get('case_type', 'general') if request.method == 'POST' else 'general'
    
    if request.method == 'POST':
        if 'query' in request.form and 'summary' not in request.form:
            # Initial search case
            query = request.form['query']
            case_type = request.form.get('case_type', 'general')
            
            if case_type == 'murder':
                # Search in murder cases dataset
                retrieved_result = retrieve_murder_case(query)
                text = retrieved_result["Matched_Case"]
                summary = summarize_text(text)
                case_details = retrieved_result.get("Case_Details")
            else:
                # Search in general legal cases dataset
                retrieved_result = retrieve_legal_info(query, vectorizer, legal_text_vectors, df)
                text = retrieved_result["Matched_Legal_Text"]
                summary = summarize_text(text)
                case_details = retrieved_result.get("Case_Details")
                
        elif 'query' in request.form and 'summary' in request.form:
            # Follow-up question case
            query = request.form['query']
            summary = request.form['summary']
            text = request.form['text']
            answer = get_legal_answer(query, summary)
    
    current_time = datetime.now().strftime('%H:%M')
    
    return render_template('past_cases.html', 
                         query=query, 
                         text=text, 
                         summary=summary, 
                         answer=answer,
                         outcome=outcome,
                         case_details=case_details,
                         case_type=case_type,
                         current_time=current_time)

@app.route('/jurisdictional_analysis', methods=['GET', 'POST'])
def jurisdictional_analysis():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            content = extract_text(filepath)
            report = analyze_jurisdictional_risks(content)
            
            return render_template('jurisdictional_analysis.html', 
                                 report=report,
                                 content=content)
    
    return render_template('jurisdictional_analysis.html', report=None)

@app.route('/api/jurisdictional_match', methods=['POST'])
def api_jurisdictional_match():
    data = request.get_json()
    clause_text = data.get('clause_text', '')
    source_jurisdiction = data.get('jurisdiction', 'US')
    
    if not clause_text:
        return jsonify({'error': 'No clause text provided'}), 400
    
    results = find_cross_jurisdictional_matches(clause_text, source_jurisdiction)
    return jsonify(results)

@app.route('/clause_comparison', methods=['GET', 'POST'])
def clause_comparison():
    if request.method == 'POST':
        clause_text = request.form.get('clause_text', '')
        source_jurisdiction = request.form.get('jurisdiction', 'US')
        
        if clause_text:
            results = find_cross_jurisdictional_matches(clause_text, source_jurisdiction)
            return render_template('clause_comparison.html',
                                 results=results,
                                 clause_text=clause_text,
                                 jurisdiction=source_jurisdiction)
    
    return render_template('clause_comparison.html', results=None)

@app.route('/analyze_document', methods=['POST'])
def analyze_document():
    global sec_cont
    
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if file and allowed_file(file.filename):
        try:
            # Save the file temporarily
            filename = secure_filename(file.filename)
            temp_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(temp_path)
            
            # Extract text from the file
            extracted_text = extract_text_from_file(temp_path, filename)
            
            if not extracted_text or len(extracted_text.strip()) < 10:
                return jsonify({'success': False, 'error': 'Could not extract meaningful text from the file'})
            
            # Store the extracted text globally
            sec_cont = extracted_text
            
            # Clean up temporary file
            try:
                os.remove(temp_path)
            except:
                pass
            
            # Generate analysis data
            word_count = len(extracted_text.split())
            page_count = max(1, word_count // 250)  # Approximate pages
            topic_count = min(10, max(3, word_count // 200))  # Approximate topics
            
            return jsonify({
                'success': True,
                'word_count': f"{word_count:,}",
                'page_count': page_count,
                'topic_count': topic_count,
                'sentiment_score': '72%',
                'content': extracted_text[:1000] + "..." if len(extracted_text) > 1000 else extracted_text,
                'summary': generate_summary(extracted_text),
                'keywords': extract_keywords(extracted_text),
                'entities': extract_entities(extracted_text),
                'document_title': filename
            })
            
        except Exception as e:
            print(f"Error processing file: {e}")
            return jsonify({'success': False, 'error': f'Error processing file: {str(e)}'})
    
    return jsonify({'success': False, 'error': 'Invalid file format. Please upload PDF, DOCX, or TXT.'})

# Add these helper functions
def generate_summary(text):
    """Generate a simple summary of the text"""
    sentences = text.split('.')
    if len(sentences) > 3:
        return '.'.join(sentences[:3]) + '.'
    return text[:200] + '...' if len(text) > 200 else text

def extract_keywords(text):
    """Extract simple keywords from text"""
    words = text.lower().split()
    common_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'}
    keywords = [word for word in words if len(word) > 4 and word not in common_words]
    return list(set(keywords))[:8]  # Return unique keywords

def extract_entities(text):
    """Extract simple entities from text"""
    # Simple entity extraction - in real app, use proper NER
    entities = []
    words = text.split()
    for i, word in enumerate(words):
        if word.istitle() and len(word) > 3:
            entities.append(word)
            if len(entities) >= 6:  # Limit to 6 entities
                break
    return list(set(entities))[:6]
@app.route('/document_analyzer', methods=['GET', 'POST'])
def document_analyzer():
    global document_content, document_embeddings
    
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            content = extract_text(filepath)
            cleaned_content = clean_document_text(content)
            
            summary = summarize_text(cleaned_content)
            keywords = extract_keywords(cleaned_content, top_n=10)
            doc_embedding = embedding_model.encode(cleaned_content, convert_to_tensor=True).tolist()

            # Store in global variables
            document_content = cleaned_content
            document_embeddings = doc_embedding
            
            # Store in session for potential use in other routes
            session['document_content'] = cleaned_content
            session['document_summary'] = summary
            session['document_keywords'] = keywords
            session['document_embeddings'] = doc_embedding

            return render_template('document_analyzer.html', 
                                content=cleaned_content[:2000] + "..." if len(cleaned_content) > 2000 else cleaned_content,
                                summary=summary, 
                                keywords=keywords)
    
    return render_template('document_analyzer.html')

def clean_document_text(text):
    """Enhanced text cleaning for legal documents"""
    text = ' '.join(text.split())
    text = re.sub(r'Page \d+ of \d+', '', text)
    text = re.sub(r'\n\d+\n', '\n', text)
    
    boilerplate_phrases = [
        "confidential treatment requested",
        "this document has been prepared for discussion purposes only",
        "the information contained herein is privileged and confidential"
    ]
    for phrase in boilerplate_phrases:
        text = text.replace(phrase, '')
    
    return text.strip()

@app.route('/compliance_checker', methods=['GET', 'POST'])
def compliance_checker():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            content = extract_text(filepath)
            doc_type = request.form.get('doc_type', 'auto')
            
            if doc_type == 'auto':
                compliance_results = check_compliance(content)
            else:
                compliance_results = check_compliance(content, doc_type)
            
            return render_template('compliance_checker.html', 
                                 results=compliance_results,
                                 content=content,
                                 doc_type=doc_type)
    
    return render_template('compliance_checker.html', results=None)

@app.route('/ipc_chatbot', methods=['GET', 'POST'])
def ipc_chatbot():
    query = None
    answer = None
    relevant_qa = []
    
    if request.method == 'POST':
        query = request.form.get('query', '')
        
        if query:
            query_embedding = embedding_model.encode(query, convert_to_tensor=True)
            similarities = util.pytorch_cos_sim(query_embedding, ipc_embeddings)[0]
            top_indices = similarities.topk(3).indices.tolist()
            relevant_qa = [ipc_data[idx] for idx in top_indices]
            
            if relevant_qa:
                context = f"Q: {relevant_qa[0]['question']} A: {relevant_qa[0]['answer']}"
                answer = relevant_qa[0]['answer']
    
    return render_template('ipc_chatbot.html', 
                         query=query, 
                         answer=answer, 
                         qa_pairs=relevant_qa)

@app.route('/cross_examination', methods=['GET', 'POST'])
def cross_examination():
    suggestions = []
    raw_text = None
    sentences = []
    audio_analysis = None
    stress_indicators = None
    media_type = None
    media_filename = None
    error_message = None

    if request.method == 'POST':
        # Handle text input
        if 'witness_text' in request.form and request.form['witness_text'].strip():
            raw_text = request.form['witness_text']
            media_type = 'text'
        
        # Handle document upload
        elif 'file' in request.files:
            file = request.files['file']
            if file and file.filename != '' and allowed_file(file.filename):
                try:
                    filename = secure_filename(file.filename)
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(filepath)
                    
                    # Extract text from the uploaded file
                    raw_text = extract_text_from_file(filepath, filename)
                    
                    if raw_text and len(raw_text.strip()) > 10:
                        media_type = 'document'
                        media_filename = filename
                    else:
                        error_message = "Could not extract meaningful text from the uploaded file."
                        raw_text = None
                        
                    # Clean up temporary file
                    try:
                        os.remove(filepath)
                    except:
                        pass
                        
                except Exception as e:
                    error_message = f"Error processing file: {str(e)}"
                    raw_text = None
        
        # Process text for inconsistencies
        if raw_text and len(raw_text.strip()) > 10:
            try:
                # Clean and preprocess the text
                cleaned_text = ' '.join(raw_text.split())
                sentences = split_sentences(cleaned_text)
                
                if len(sentences) < 2:
                    error_message = "Not enough sentences found for analysis. Please provide more detailed testimony."
                else:
                    pairs = detect_similar_pairs(sentences, sim_threshold=0.66)

                    for i, j, score in pairs:
                        s1, s2 = sentences[i], sentences[j]
                        issues = classify_pair_for_issue(s1, s2)
                        questions = generate_questions_for_pair(s1, s2, issues, i, j)
                        suggestions.append({
                            'idx_pair': (i, j),
                            'score': round(score, 3),
                            's1': s1,
                            's2': s2,
                            'issues': issues,
                            'questions': questions
                        })
                    
                    # Detect vague statements
                    for k, s in enumerate(sentences):
                        if len(s.split()) < 6 or any(tok in s.lower() for tok in ['maybe', 'might', 'i think', 'i guess', 'possibly', 'perhaps']):
                            q = [
                                f"Your statement \"{s}\" is brief/vague. Can you provide more detail about who, what, where, when, and how?",
                                "Were you present when this occurred or did you learn it secondhand?",
                                "Can you specify the exact timeline for this detail?"
                            ]
                            suggestions.append({
                                'idx_pair': (k,),
                                'score': None,
                                's1': s,
                                's2': None,
                                'issues': ['vague_single_sentence'],
                                'questions': q
                            })

                    # Sort suggestions by importance
                    suggestions.sort(key=lambda x: (
                        0 if x['score'] is None else -x['score'],
                        -len(x['questions']),
                        x['issues'].count('contradiction') if 'issues' in x else 0
                    ))
                    
            except Exception as e:
                error_message = f"Error analyzing text: {str(e)}"
                suggestions = []
        elif not raw_text:
            error_message = "Please provide witness testimony text or upload a document."

    return render_template('cross_examination.html',
                         raw_text=raw_text,
                         sentences=sentences,
                         suggestions=suggestions,
                         audio_analysis=audio_analysis,
                         media_type=media_type,
                         media_filename=media_filename,
                         error_message=error_message,
                         current_time=datetime.now().strftime('%H:%M'))

# Add this helper function for better text extraction
def extract_text_from_file(file_path, filename):
    """Extract text from different file formats"""
    try:
        if filename.endswith('.pdf'):
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                return text
                
        elif filename.endswith(('.docx', '.doc')):
            doc = docx.Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()])
            return text
            
        elif filename.endswith('.txt'):
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                return file.read()
                
    except Exception as e:
        print(f"Error reading file {filename}: {e}")
        return None
    
    return None

# Update the split_sentences function for better reliability
def split_sentences(text):
    """Return list of non-empty sentences from the text."""
    try:
        # Clean the text first
        text = re.sub(r'\s+', ' ', text).strip()
        sents = nltk.sent_tokenize(text)
        return [s.strip() for s in sents if s.strip() and len(s.strip()) > 10]
    except:
        # Fallback: split by common sentence endings
        sents = re.split(r'[.!?]+', text)
        return [s.strip() for s in sents if s.strip() and len(s.strip()) > 10]
@app.route('/api/testimony_graph', methods=['POST'])
def testimony_graph():
    """
    Accepts testimony text, analyzes for inconsistencies,
    and outputs a graph in JSON for frontend visualization.
    """
    data = request.get_json()
    testimony_text = data.get('testimony', '')
    if not testimony_text:
        return jsonify({'error': 'No testimony provided'}), 400

    sentences = split_sentences(testimony_text)
    pairs = detect_similar_pairs(sentences, sim_threshold=0.66)

    # Nodes: sentences
    nodes = [{'id': i, 'text': sent} for i, sent in enumerate(sentences)]

    # Edges: relationships (contradiction, vagueness, etc.)
    edges = []
    for i, j, score in pairs:
        s1, s2 = sentences[i], sentences[j]
        issues = classify_pair_for_issue(s1, s2)
        questions = generate_questions_for_pair(s1, s2, issues, i, j)
        edges.append({
            'source': i,
            'target': j,
            'score': score,
            'issues': issues,
            'questions': questions
        })

    result = {
        'nodes': nodes,
        'edges': edges
    }
    return jsonify(result)
@app.route('/chat', methods=['POST'])
def chat():
    global sec_cont
    data = request.get_json()
    user_query = data.get('query', '').strip()

    # Ensure we have a document
    if not sec_cont:
        return jsonify({'response': "Please upload a document first to ask questions about it.", 'source': 'System'})

    # Special case: IPC / section lookup
    if 'ipc' in user_query.lower() or 'section' in user_query.lower():
        query_embedding = embedding_model.encode(user_query, convert_to_tensor=True)
        similarities = util.pytorch_cos_sim(query_embedding, ipc_embeddings)[0]
        best_idx = similarities.argmax().item()
        context = f"Section {ipc_data[best_idx]['section']}: {ipc_data[best_idx]['description']}"
        response = get_ipc_answer(user_query, context)
        return jsonify({'response': response, 'source': 'IPC'})

    # General Q&A from uploaded document with enhanced processing
    try:
        # Extract key phrases from document for better context
        document_phrases = extract_key_phrases(sec_cont)
        
        # Enhance question understanding
        enhanced_query = improve_question_understanding(user_query, document_phrases)
        
        # Use smart chunking
        chunks = smart_document_chunking(sec_cont, max_chunk_size=400, overlap=30)
        
        if not chunks:
            return jsonify({'response': "The document appears empty after processing.", 'source': 'System'})
        
        # Find relevant chunks using combined approach
        relevant_chunks, scores = enhanced_find_relevant_chunk(enhanced_query, chunks, top_k=3)
        
        # Get answer with confidence
        response, confidence = answer_with_confidence(enhanced_query, relevant_chunks)
        
        # If low confidence, try a broader semantic search
        if confidence < 0.3:
            query_embedding = embedding_model.encode(enhanced_query, convert_to_tensor=True)
            chunk_embeddings = embedding_model.encode(chunks, convert_to_tensor=True)
            similarities = util.pytorch_cos_sim(query_embedding, chunk_embeddings)[0]
            best_idx = similarities.argmax().item()
            
            if similarities[best_idx] > 0.5:
                result = qa_pipeline({'question': enhanced_query, 'context': chunks[best_idx]})
                if result.get('score', 0) >= 0.1:
                    response = refine_answer(enhanced_query, result['answer'], chunks[best_idx])
                    confidence = result['score']
        
        return jsonify({
            'response': response, 
            'source': 'Document',
            'confidence': round(confidence, 2)
        })
        
    except Exception as e:
        print(f"Error processing query: {str(e)}")
        return jsonify({
            'response': "Sorry, I couldn't find an answer in the document. Please rephrase your question.", 
            'source': 'System',
            'confidence': 0.0
        })

# Helper functions
def smart_document_chunking(text, max_chunk_size=500, overlap=50):
    """
    Improved document chunking that respects sentence boundaries using NLTK
    """
    sentences = sent_tokenize(text)
    sentences = [sent.strip() for sent in sentences if sent.strip()]
    
    chunks = []
    current_chunk = []
    current_size = 0
    
    for sentence in sentences:
        sentence_size = len(word_tokenize(sentence))
        
        if current_size + sentence_size > max_chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            
            overlap_count = max(1, overlap // 20)
            overlap_sentences = current_chunk[-overlap_count:] if len(current_chunk) > overlap_count else current_chunk
            current_chunk = overlap_sentences
            current_size = sum(len(word_tokenize(s)) for s in current_chunk)
        
        current_chunk.append(sentence)
        current_size += sentence_size
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def enhanced_find_relevant_chunk(question, chunks, top_k=3):
    """
    Find the most relevant chunks using TF-IDF and semantic similarity
    """
    all_texts = [question] + chunks
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    
    top_indices = similarities.argsort()[-top_k:][::-1]
    top_chunks = [chunks[i] for i in top_indices]
    top_scores = [similarities[i] for i in top_indices]
    
    return top_chunks, top_scores

def answer_with_confidence(question, context_chunks):
    """
    Enhanced QA with confidence scoring and answer refinement
    """
    answers = []
    
    for chunk in context_chunks:
        try:
            result = qa_pipeline({'question': question, 'context': chunk})
            if result['answer'] and result['score'] > 0.01:
                refined_answer = refine_answer(question, result['answer'], chunk)
                answers.append({
                    'answer': refined_answer,
                    'score': result['score'],
                    'context': chunk
                })
        except:
            continue
    
    if not answers:
        return "I couldn't find a clear answer to that in the document.", 0.0
    
    answers.sort(key=lambda x: x['score'], reverse=True)
    best_answer = answers[0]
    
    if best_answer['score'] >= 0.1:
        return best_answer['answer'], best_answer['score']
    else:
        return "I couldn't find a clear answer to that in the document.", 0.0

def refine_answer(question, raw_answer, context):
    """
    Refine the answer to make it more conversational and complete
    """
    if not raw_answer or raw_answer.strip() == "":
        return "I couldn't find a clear answer to that in the document."
    
    answer = raw_answer.strip()
    
    if not answer.endswith(('.', '!', '?')):
        answer = answer + '.'
    
    if answer and answer[0].islower():
        answer = answer[0].upper() + answer[1:]
    
    if answer.count('.') == 0 and len(answer.split()) < 4:
        sentences = sent_tokenize(context)
        for sentence in sentences:
            if any(word in sentence.lower() for word in answer.lower().split()):
                return sentence
    
    return answer

def extract_key_phrases(text):
    """
    Extract key phrases from text using simple regex patterns
    """
    patterns = {
        'PERSON': r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b',
        'ORGANIZATION': r'\b([A-Z][a-zA-Z&]+(?: [A-Z][a-zA-Z&]+)*)\b',
        'DATE': r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4})\b',
        'LOCATION': r'\b([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*)\b'
    }
    
    entities = {}
    
    for entity_type, pattern in patterns.items():
        matches = re.findall(pattern, text)
        if matches:
            entities[entity_type] = list(set(matches))
    
    return entities

def improve_question_understanding(question, document_phrases):
    """
    Enhance question understanding using document context
    """
    enhanced_question = question
    
    pronoun_map = {
        'he': 'PERSON', 'she': 'PERSON', 'it': 'ORGANIZATION', 
        'they': 'PERSON', 'his': 'PERSON', 'her': 'PERSON', 'their': 'PERSON'
    }
    
    words = word_tokenize(question.lower())
    
    for i, word in enumerate(words):
        if word in pronoun_map:
            entity_type = pronoun_map[word]
            if entity_type in document_phrases and document_phrases[entity_type]:
                original_word = word_tokenize(question)[i]
                enhanced_question = enhanced_question.replace(
                    original_word, document_phrases[entity_type][0]
                )
    
    return enhanced_question

if __name__ == '__main__':
    try:
        # Try running with standard Flask server first
        app.run(debug=True, use_reloader=False, threaded=True)
    except OSError as e:
        if "10038" in str(e):
            print("Windows socket error detected. Switching to alternative configuration...")
            # Alternative configuration for Windows
            app.run(debug=True, use_reloader=False, threaded=True, port=5001)
        else:
            raise e