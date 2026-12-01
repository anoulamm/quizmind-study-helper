from collections import deque
from datetime import datetime
import io
import os
import random
import re
import time

from docx import Document
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pypdf import PdfReader
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

st.set_page_config(
    page_title="QuizMind - Study Helper", page_icon="📘", layout="centered"
)

DATASET_FILE = "study_readiness_dataset.csv"
RESULTS_LOG_FILE = "quiz_results_log.csv"


STOPWORDS = {
    "the",
    "and",
    "that",
    "this",
    "with",
    "from",
    "into",
    "which",
    "are",
    "was",
    "were",
    "for",
    "used",
    "using",
    "have",
    "has",
    "had",
    "they",
    "their",
    "them",
    "these",
    "those",
    "such",
    "when",
    "where",
    "while",
    "also",
    "each",
    "other",
    "more",
    "most",
    "some",
    "many",
    "very",
    "can",
    "will",
    "would",
    "should",
    "could",
    "about",
    "between",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "being",
    "both",
    "only",
    "same",
    "than",
    "then",
    "there",
    "here",
}


@st.cache_resource
def load_and_train_model():
  if not os.path.exists(DATASET_FILE):
    sample_rows = [
        (5, 18, "Ready for Next Topic"),
        (5, 25, "Ready for Next Topic"),
        (5, 32, "Ready for Next Topic"),
        (5, 40, "Ready for Next Topic"),
        (4, 20, "Ready for Next Topic"),
        (4, 28, "Ready for Next Topic"),
        (4, 35, "Ready for Next Topic"),
        (4, 42, "Ready for Next Topic"),
        (4, 75, "Needs Review"),
        (3, 22, "Ready for Next Topic"),
        (3, 30, "Ready for Next Topic"),
        (3, 60, "Needs Review"),
        (3, 80, "Needs Review"),
        (2, 25, "Needs Review"),
        (2, 45, "Needs Review"),
        (2, 70, "Needs Review"),
        (1, 20, "Needs Review"),
        (1, 50, "Needs Review"),
        (0, 15, "Needs Review"),
        (0, 40, "Needs Review"),
    ]
    raw_df = pd.DataFrame(
        sample_rows, columns=["score", "seconds_taken", "status"]
    )
    raw_df.to_csv(DATASET_FILE, index=False)

  df = pd.read_csv(DATASET_FILE).dropna()
  df = df[(df["score"] >= 0) & (df["score"] <= 5) & (df["seconds_taken"] > 0)]

  X = df[["score", "seconds_taken"]].to_numpy(dtype=float)
  y = df["status"].astype(str).to_numpy(dtype=object)

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.25, random_state=42, stratify=y
  )

  model = DecisionTreeClassifier(max_depth=3, random_state=42)
  model.fit(X_train, y_train)
  accuracy = round(accuracy_score(y_test, model.predict(X_test)) * 100, 2)
  return df, model, accuracy


def extract_text_from_any_file(uploaded_file):
  file_name = uploaded_file.name.lower()
  raw_bytes = uploaded_file.read()

  if file_name.endswith(".pdf"):
    reader = PdfReader(io.BytesIO(raw_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)

  if file_name.endswith(".docx"):
    doc = Document(io.BytesIO(raw_bytes))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

  if file_name.endswith(".pptx"):
    prs = Presentation(io.BytesIO(raw_bytes))
    slide_texts = []
    for slide in prs.slides:
      for shape in slide.shapes:
        if hasattr(shape, "text") and shape.text.strip():
          slide_texts.append(shape.text.strip())
    return "\n".join(slide_texts)

  if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
    excel_data = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=None)
    rows_text = []
    for sheet_df in excel_data.values():
      for row in sheet_df.astype(str).values:
        line = " ".join(cell for cell in row if cell and cell != "nan")
        if line.strip():
          rows_text.append(line)
    return "\n".join(rows_text)

  if file_name.endswith(".csv"):
    csv_df = pd.read_csv(io.BytesIO(raw_bytes))
    rows_text = []
    for row in csv_df.astype(str).values:
      line = " ".join(cell for cell in row if cell and cell != "nan")
      if line.strip():
        rows_text.append(line)
    return "\n".join(rows_text)

  if file_name.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
    try:
      import easyocr

      reader = easyocr.Reader(["en"], gpu=False)
      image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
      results = reader.readtext(np.array(image), detail=0)
      return "\n".join(results)
    except Exception:
      raise ValueError(
          "Image uploaded, but OCR library (easyocr) is not installed on this"
          " device."
      )

  for encoding in ("utf-8", "latin-1"):
    try:
      decoded = raw_bytes.decode(encoding)
      return re.sub(r"<[^>]+>", " ", decoded)
    except Exception:
      continue

  raise ValueError("Unsupported binary file format.")


def build_situational_prompt(sentence, target_word, topic_title, question_mode):
  lower_s = sentence.lower()
  marked_sentence = re.sub(
      rf"\b{re.escape(target_word)}\b", "<key term>", sentence, count=1
  )

  if question_mode == "Scenario Analysis":
    if any(
        word in lower_s
        for word in [
            "error",
            "fail",
            "difficult",
            "slow",
            "issue",
            "risk",
            "problem",
        ]
    ):
      return (
          f'Scenario ({topic_title}): In a system case where "{marked_sentence}",'
          " which term from your notes explains this condition?"
      )
    if any(
        word in lower_s
        for word in [
            "store",
            "manage",
            "process",
            "handle",
            "split",
            "search",
            "predict",
            "allow",
        ]
    ):
      return (
          f'Application Case ({topic_title}): Given "{marked_sentence}", which'
          " concept matches the operation described?"
      )
    return (
        f'Concept Case ({topic_title}): Based on "{marked_sentence}", which'
        " term completes this technical situation?"
    )

  if any(
      word in lower_s
      for word in ["is a", "is an", "refers to", "defined as", "means"]
  ):
    return (
        f'Definition Context ({topic_title}): Which term corresponds to <key'
        f' term> in "{marked_sentence}"?'
    )
  if any(
      word in lower_s
      for word in [
          "follows",
          "order",
          "step",
          "first",
          "last",
          "sequentially",
          "until",
      ]
  ):
    return (
        f'Process Context ({topic_title}): Which term represents <key term> in'
        f' "{marked_sentence}"?'
    )
  return (
      f'Topic Context ({topic_title}): Which term fits <key term> in'
      f' "{marked_sentence}"?'
  )


def build_quiz_from_notes(
    notes_text, topic_title, requested_items=5, question_mode="Context Question"
):
  raw_sentences = re.split(r"[.!?\n]+", notes_text)
  clean_sentences = [
      s.strip() for s in raw_sentences if len(s.strip().split()) >= 5
  ]

  if len(clean_sentences) < 2:
    return (
        None,
        "Please provide at least 2 complete sentences in your notes or file.",
    )

  notes_pool = []
  seen_lower = set()
  for sentence in clean_sentences:
    words = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{3,}\b", sentence)
    for w in words:
      wl = w.lower()
      if wl not in STOPWORDS and wl not in seen_lower:
        seen_lower.add(wl)
        notes_pool.append(w)

  topic_words = [
      w
      for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{3,}\b", topic_title)
      if w.lower() not in STOPWORDS
  ]
  for tw in topic_words:
    if tw.lower() not in seen_lower:
      seen_lower.add(tw.lower())
      notes_pool.append(tw)

  if len(notes_pool) < 3:
    return (
        None,
        "Not enough key terms found in your notes. Add more technical or"
        " descriptive sentences.",
    )

  target_count = max(1, int(requested_items))
  selected_sentences = []
  while len(selected_sentences) < target_count:
    shuffled = random.sample(clean_sentences, len(clean_sentences))
    for s in shuffled:
      selected_sentences.append(s)
      if len(selected_sentences) == target_count:
        break

  quiz_list = []
  for sentence in selected_sentences:
    words_in_sentence = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{3,}\b", sentence)
    valid_targets = [w for w in words_in_sentence if w.lower() not in STOPWORDS]
    if not valid_targets:
      continue

    target_word = random.choice(valid_targets)
    prompt_text = build_situational_prompt(
        sentence, target_word, topic_title, question_mode
    )

    same_notes_choices = [
        w for w in notes_pool if w.lower() != target_word.lower()
    ]
    wrong_choices = random.sample(
        same_notes_choices, min(2, len(same_notes_choices))
    )
    while len(wrong_choices) < 2:
      fallback = random.choice(notes_pool)
      if fallback not in wrong_choices and fallback.lower() != target_word.lower():
        wrong_choices.append(fallback)
      else:
        wrong_choices.append(f"{topic_title} Concept")

    all_choices = [target_word] + wrong_choices[:2]
    random.shuffle(all_choices)

    quiz_list.append({
        "question": prompt_text,
        "options": all_choices,
        "answer": target_word,
    })

  if not quiz_list:
    return None, "Could not generate quiz items from the provided text."

  return list(deque(quiz_list)), None


def linear_search_tip(score, total):
  ratio = round((score / total) * 5)
  study_tips = [
      (
          5,
          "Strong mastery across your notes. Ready to move forward to the next"
          " topic.",
      ),
      (
          4,
          "Solid grasp of the material. Review the items you missed before"
          " advancing.",
      ),
      (
          3,
          "Moderate understanding. Re-check key terms in your notes and test"
          " again.",
      ),
      (
          2,
          "Needs more review. Re-read the core statements from your uploaded"
          " notes.",
      ),
      (
          1,
          "Early stage review. Break your notes down section by section before"
          " retaking.",
      ),
      (
          0,
          "Start by reviewing the main definitions and scenarios in your notes.",
      ),
  ]
  for target_score, tip_message in study_tips:
    if ratio == target_score:
      return tip_message
  return "Keep reviewing your notes steadily."


def save_user_result(username, topic_title, score, total, seconds, prediction):
  new_entry = pd.DataFrame([{
      "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
      "username": username,
      "topic": topic_title,
      "score": f"{score}/{total}",
      "seconds_taken": seconds,
      "ml_prediction": prediction,
  }])
  file_exists = os.path.exists(RESULTS_LOG_FILE)
  new_entry.to_csv(
      RESULTS_LOG_FILE, mode="a", header=not file_exists, index=False
  )


def get_user_history(username):
  if not os.path.exists(RESULTS_LOG_FILE):
    return pd.DataFrame()
  log_df = pd.read_csv(RESULTS_LOG_FILE)
  if "username" not in log_df.columns:
    return pd.DataFrame()
  filtered = log_df[
      log_df["username"].astype(str).str.strip().str.lower()
      == username.strip().lower()
  ]
  return filtered.iloc[::-1].reset_index(drop=True)


df, model, accuracy = load_and_train_model()

if "page" not in st.session_state:
  st.session_state.page = "login"
if "username" not in st.session_state:
  st.session_state.username = ""
if "topic" not in st.session_state:
  st.session_state.topic = ""
if "quiz_queue" not in st.session_state:
  st.session_state.quiz_queue = []
if "initial_quiz" not in st.session_state:
  st.session_state.initial_quiz = []
if "score" not in st.session_state:
  st.session_state.score = 0
if "q_index" not in st.session_state:
  st.session_state.q_index = 0
if "start_time" not in st.session_state:
  st.session_state.start_time = 0.0
if "saved_flag" not in st.session_state:
  st.session_state.saved_flag = False


if st.session_state.page == "login":
  st.title("QuizMind Study Helper")
  st.caption(
      f"DSA + Machine Learning • Decision Tree Accuracy: {accuracy}%"
      f" ({len(df)} training rows)"
  )
  st.divider()

  with st.container(border=True):
    st.subheader("Account Login")
    st.write(
        "Enter your username to view your personal quiz history and generate"
        " quizzes."
    )
    username_input = st.text_input(
        "Username", value=st.session_state.username, placeholder="e.g., Jofer"
    )

    if st.button("Log In", type="primary", use_container_width=True):
      clean_name = username_input.strip()
      if not clean_name:
        st.warning("Please enter your username first.")
      else:
        st.session_state.username = clean_name
        st.session_state.page = "notes"
        st.rerun()


elif st.session_state.page == "notes":
  col1, col2 = st.columns([3, 1])
  with col1:
    st.subheader(f"Welcome, {st.session_state.username}")
    st.caption(
        f"Model Accuracy: {accuracy}% • Unlimited Quiz Items • All File Formats"
    )
  with col2:
    if st.button("Log Out", use_container_width=True):
      st.session_state.page = "login"
      st.rerun()

  st.divider()

  with st.container(border=True):
    st.markdown("### Create Your Quiz")
    topic_input = st.text_input(
        "Topic Title",
        value=st.session_state.topic,
        placeholder="e.g., Database Management Systems",
    )

    input_method = st.radio(
        "Reviewer Source:",
        [
            "Paste / Type Unlimited Words",
            "Upload Any File (PDF, DOCX, PPTX, XLSX, CSV, TXT, Images, etc.)",
        ],
        horizontal=True,
    )

    extracted_notes = ""
    if input_method == "Paste / Type Unlimited Words":
      if st.button("Insert Sample Notes"):
        st.session_state.sample_text = (
            "Database recovery can be more difficult for distributed systems"
            " than for centralized DBAs.\n"
            "A Queue processes elements in First-In, First-Out order for task"
            " scheduling.\n"
            "A Stack follows Last-In, First-Out order when handling nested"
            " function calls.\n"
            "Linear Search checks items sequentially until the target record is"
            " located.\n"
            "Decision Trees split data based on feature conditions to predict"
            " outcomes."
        )
      default_notes = st.session_state.get("sample_text", "")
      extracted_notes = st.text_area(
          "Lesson Notes / Reviewer (Unlimited Words)",
          value=default_notes,
          height=190,
          placeholder="Paste your reviewer, lecture notes, or article here...",
      )
    else:
      uploaded_file = st.file_uploader("Upload any reviewer file", type=None)
      if uploaded_file is not None:
        try:
          extracted_notes = extract_text_from_any_file(uploaded_file)
          word_count = len(extracted_notes.split())
          st.success(
              f"Loaded '{uploaded_file.name}' ({word_count} words extracted)."
          )
        except Exception as err:
          st.error(f"Could not read file: {err}")

    col_items, col_mode = st.columns(2)
    with col_items:
      num_questions = st.number_input(
          "Number of Quiz Items (Unlimited)",
          min_value=1,
          max_value=None,
          value=5,
          step=1,
      )
    with col_mode:
      question_mode = st.selectbox(
          "Question Approach",
          ["Context Question", "Scenario Analysis"],
      )

    if st.button("Generate Quiz", type="primary", use_container_width=True):
      if not topic_input.strip():
        st.warning("Please enter a Topic Title first.")
      elif not extracted_notes.strip():
        st.warning("Please paste notes or upload a file first.")
      else:
        quiz_items, error_msg = build_quiz_from_notes(
            extracted_notes,
            topic_title=topic_input.strip(),
            requested_items=int(num_questions),
            question_mode=question_mode,
        )
        if error_msg:
          st.warning(error_msg)
        else:
          st.session_state.topic = topic_input.strip()
          st.session_state.initial_quiz = list(quiz_items)
          st.session_state.quiz_queue = deque(quiz_items)
          st.session_state.score = 0
          st.session_state.q_index = 1
          st.session_state.start_time = time.time()
          st.session_state.saved_flag = False
          st.session_state.page = "quiz"
          st.rerun()

  st.divider()

  with st.container(border=True):
    st.markdown(f"### Quiz History for {st.session_state.username}")
    user_history = get_user_history(st.session_state.username)
    if user_history.empty:
      st.info(
          f"No quiz history recorded yet for '{st.session_state.username}'."
          " Complete a quiz to save your history."
      )
    else:
      display_cols = [
          c
          for c in [
              "timestamp",
              "topic",
              "score",
              "seconds_taken",
              "ml_prediction",
          ]
          if c in user_history.columns
      ]
      st.dataframe(
          user_history[display_cols], use_container_width=True, hide_index=True
      )


elif st.session_state.page == "quiz":
  col1, col2 = st.columns([3, 1])
  with col1:
    st.subheader(f"Topic: {st.session_state.topic}")
    st.caption(f"User: {st.session_state.username}")
  with col2:
    if st.button("<- Notes & History", use_container_width=True):
      st.session_state.page = "notes"
      st.rerun()

  st.divider()

  total_q = len(st.session_state.initial_quiz)

  if len(st.session_state.quiz_queue) > 0:
    current_item = st.session_state.quiz_queue[0]
    st.progress((st.session_state.q_index - 1) / total_q)
    st.caption(
        f"Queue Remaining: {len(st.session_state.quiz_queue)} of {total_q}"
        " item(s)"
    )

    with st.container(border=True):
      st.markdown(f"#### {st.session_state.q_index}. {current_item['question']}")
      selected_option = st.radio(
          "Choose an option from your notes:",
          current_item["options"],
          index=None,
          key=f"q_{st.session_state.q_index}",
      )

      if st.button("Submit Answer", type="primary"):
        if selected_option is None:
          st.warning("Please select an answer before submitting.")
        else:
          popped = st.session_state.quiz_queue.popleft()
          if selected_option == popped["answer"]:
            st.session_state.score += 1
          st.session_state.q_index += 1
          st.rerun()
  else:
    elapsed_seconds = max(
        1.0, round(time.time() - st.session_state.start_time, 1)
    )
    scaled_score = round((st.session_state.score / total_q) * 5)
    prediction = model.predict(np.array([[scaled_score, elapsed_seconds]]))[0]
    tip = linear_search_tip(st.session_state.score, total_q)

    if not st.session_state.saved_flag:
      save_user_result(
          st.session_state.username,
          st.session_state.topic,
          st.session_state.score,
          total_q,
          elapsed_seconds,
          prediction,
      )
      st.session_state.saved_flag = True

    st.progress(1.0)
    with st.container(border=True):
      st.success(f"Quiz Completed for {st.session_state.username}")
      m1, m2, m3 = st.columns(3)
      m1.metric("Score", f"{st.session_state.score} / {total_q}")
      m2.metric("Time Taken", f"{elapsed_seconds}s")
      m3.metric("ML Status", prediction)

      st.info(f"**Study Tip (Linear Search):** {tip}")

      st.markdown("#### Updated History")
      updated_hist = get_user_history(st.session_state.username)
      if not updated_hist.empty:
        display_cols = [
            c
            for c in [
                "timestamp",
                "topic",
                "score",
                "seconds_taken",
                "ml_prediction",
            ]
            if c in updated_hist.columns
        ]
        st.dataframe(
            updated_hist[display_cols], use_container_width=True, hide_index=True
        )

      b1, b2 = st.columns(2)
      with b1:
        if st.button("Retake Quiz", use_container_width=True):
          st.session_state.quiz_queue = deque(st.session_state.initial_quiz)
          st.session_state.score = 0
          st.session_state.q_index = 1
          st.session_state.start_time = time.time()
          st.session_state.saved_flag = False
          st.rerun()
      with b2:
        if st.button("Back to Notes & History", use_container_width=True):
          st.session_state.page = "notes"
          st.rerun()