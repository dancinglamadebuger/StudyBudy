
import streamlit as st
import pymupdf
import re
import random
import hashlib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================
# APPLICATION CONFIGURATION
# =====================================

st.set_page_config(
    page_title="StudyBudy",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        max-width: 1100px;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }

    [data-testid="stMetric"] {
        border: 1px solid #88888844;
        padding: 15px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================
# PDF TEXT EXTRACTION
# =====================================

@st.cache_data
def read_pdf(file_bytes):

    pages = []

    with pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    ) as document:

        for number, page in enumerate(document):

            text = page.get_text().strip()

            if text:
                pages.append({
                    "page": number + 1,
                    "text": text
                })

    return pages


# =====================================
# DOCUMENT QUESTION ANSWERING
# =====================================

def find_answer(question, pages):

    passages = []

    for page in pages:

        words = page["text"].split()

        for i in range(0, len(words), 100):

            passage = " ".join(words[i:i + 150])

            passages.append({
                "page": page["page"],
                "text": passage
            })

    if not passages:
        return []

    texts = [p["text"] for p in passages]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    try:

        vectors = vectorizer.fit_transform(
            texts + [question]
        )

        scores = cosine_similarity(
            vectors[-1],
            vectors[:-1]
        ).flatten()

    except ValueError:
        return []

    ranked = scores.argsort()[::-1]

    return [
        passages[i]
        for i in ranked[:3]
        if scores[i] > 0
    ]


# =====================================
# SENTENCE EXTRACTION
# =====================================

def get_sentences(pages):

    sentences = []

    for page in pages:

        text = " ".join(page["text"].split())

        parts = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        for sentence in parts:

            if len(sentence.split()) >= 6:

                sentences.append({
                    "text": sentence,
                    "page": page["page"]
                })

    return sentences


# =====================================
# DOCUMENT SUMMARISATION
# =====================================

def summarize(pages):

    sentences = get_sentences(pages)

    if len(sentences) <= 5:
        return sentences

    texts = [s["text"] for s in sentences]

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        vectors = vectorizer.fit_transform(texts)

        scores = vectors.sum(axis=1).A1

        indices = sorted(
            scores.argsort()[-5:]
        )

        return [sentences[i] for i in indices]

    except ValueError:
        return sentences[:5]


# =====================================
# KEYWORD EXTRACTION
# =====================================

def extract_keywords(pages, count=20):

    texts = [p["text"] for p in pages]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        token_pattern=r"\b[a-zA-Z]{4,}\b"
    )

    try:

        vectors = vectorizer.fit_transform(texts)

        keywords = vectorizer.get_feature_names_out()

        scores = vectors.sum(axis=0).A1

        ranked = scores.argsort()[::-1]

        return [
            keywords[i]
            for i in ranked[:count]
        ]

    except ValueError:
        return []


# =====================================
# AUTOMATIC QUIZ GENERATOR
# =====================================

def generate_quiz(pages):

    keywords = extract_keywords(pages, 50)

    sentences = get_sentences(pages)

    questions = []

    used_words = set()

    random.shuffle(sentences)

    for item in sentences:

        sentence = item["text"]

        if not 8 <= len(sentence.split()) <= 40:
            continue

        for word in keywords:

            if word in used_words:
                continue

            pattern = r"\b" + re.escape(word) + r"\b"

            if re.search(
                pattern,
                sentence,
                re.IGNORECASE
            ):

                wrong_answers = [
                    k for k in keywords
                    if k != word
                    and not re.search(
                        r"\b" + re.escape(k) + r"\b",
                        sentence,
                        re.IGNORECASE
                    )
                ]

                if len(wrong_answers) < 3:
                    continue

                question = re.sub(
                    pattern,
                    "________",
                    sentence,
                    flags=re.IGNORECASE
                )

                options = random.sample(
                    wrong_answers, 3
                )

                options.append(word)

                random.shuffle(options)

                questions.append({
                    "question": question,
                    "options": options,
                    "answer": word,
                    "source": sentence,
                    "page": item["page"]
                })

                used_words.add(word)

                break

        if len(questions) >= 5:
            break

    return questions


# =====================================
# FLASHCARD GENERATOR
# =====================================

def generate_flashcards(pages):

    keywords = extract_keywords(pages, 30)

    sentences = get_sentences(pages)

    cards = []

    for word in keywords:

        pattern = r"\b" + re.escape(word) + r"\b"

        for item in sentences:

            sentence = item["text"]

            if not 6 <= len(sentence.split()) <= 45:
                continue

            if re.search(
                pattern,
                sentence,
                re.IGNORECASE
            ):

                question = re.sub(
                    pattern,
                    "________",
                    sentence,
                    flags=re.IGNORECASE
                )

                cards.append({
                    "question": question,
                    "answer": word,
                    "source": sentence,
                    "page": item["page"]
                })

                break

        if len(cards) >= 10:
            break

    return cards


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.image("logo.png", width=80)
    st.title("StudyBudy")

    st.caption("Your intelligent learning workspace")

    st.divider()

    st.markdown("### Features")

    st.write("💬 Document Question Answering")
    st.write("📝 Automatic Summaries")
    st.write("🎯 Interactive Quizzes")
    st.write("🗂️ Revision Flashcards")
    st.write("🔑 Keyword Extraction")
    st.write("📖 Document Explorer")

    st.divider()

    st.markdown("### Technology")

    st.write("Python")
    st.write("Streamlit")
    st.write("Natural Language Processing")
    st.write("TF-IDF")
    st.write("Cosine Similarity")

    st.divider()

    st.caption("StudyBudy Version 2.0")


# =====================================
# MAIN PAGE
# =====================================

st.image("logo.png", width=120)
st.title("StudyBudy")

st.subheader(
    "Intelligent Document & Learning Assistant"
)

st.caption(
    "Read smarter. Learn faster. Explore knowledge."
)

st.info(
    "Note: StudyBudy works with text-rich PDF documents. "
    "Scanned and image-based PDFs without readable text "
    "are currently not supported."
)

uploaded_file = st.file_uploader(
    "Upload your study material",
    type=["pdf"]
)


# =====================================
# DOCUMENT PROCESSING
# =====================================

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    document_id = hashlib.sha256(
        file_bytes
    ).hexdigest()

    if st.session_state.get("document_id") != document_id:

        st.session_state.document_id = document_id

        st.session_state.quiz = []

        st.session_state.flashcards = []

        st.session_state.card_index = 0

        st.session_state.show_answer = False

        for key in list(st.session_state.keys()):

            if key.startswith("quiz_answer_"):
                del st.session_state[key]

    try:

        with st.spinner("Analysing your document..."):

            pages = read_pdf(file_bytes)

    except Exception:

        st.error("Unable to read this PDF.")

        st.stop()

    if not pages:

        st.warning(
            "No readable text found in this document."
        )

        st.stop()

    st.success("Document successfully analysed!")

    total_words = sum(
        len(p["text"].split())
        for p in pages
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Readable Pages", len(pages))

    col2.metric("Words", f"{total_words:,}")

    col3.metric("Status", "Ready")

    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([

        "💬 Ask AI",

        "📝 Summary",

        "🎯 Quiz",

        "🗂️ Flashcards",

        "🔑 Key Concepts",

        "📖 Explorer"

    ])


    # =================================
    # QUESTION ANSWERING TAB
    # =================================

    with tab1:

        st.header("Ask StudyBudy")

        question = st.text_input(
            "Ask a question about your document"
        )

        if st.button("Find Answer", type="primary"):

            if question.strip():

                results = find_answer(question, pages)

                if results:

                    for result in results:

                        st.write(result["text"])

                        st.caption(
                            f"Source: PDF page {result['page']}"
                        )

                        st.divider()

                    st.info(
                        "These are retrieved passages, "
                        "not AI-generated answers."
                    )

                else:

                    st.warning(
                        "No relevant passage found."
                    )

            else:

                st.warning("Please enter a question.")


    # =================================
    # SUMMARY TAB
    # =================================

    with tab2:

        st.header("Document Summary")

        if st.button("Generate Summary"):

            summary = summarize(pages)

            if summary:

                for item in summary:

                    st.write("• " + item["text"])

                    st.caption(
                        f"Source: Page {item['page']}"
                    )

            else:

                st.warning(
                    "Not enough readable text."
                )


    # =================================
    # QUIZ TAB
    # =================================

    with tab3:

        st.header("🎯 Test Your Knowledge")

        if st.button("Generate Quiz"):

            st.session_state.quiz = generate_quiz(pages)

            for key in list(st.session_state.keys()):

                if key.startswith("quiz_answer_"):
                    del st.session_state[key]

        quiz = st.session_state.get("quiz", [])

        if quiz:

            with st.form("quiz_form"):

                answers = []

                for i, q in enumerate(quiz):

                    st.markdown(
                        f"**Question {i + 1}**"
                    )

                    st.write(q["question"])

                    answer = st.radio(

                        "Choose your answer",

                        q["options"],

                        index=None,

                        key=f"quiz_answer_{i}"

                    )

                    answers.append(answer)

                    st.divider()

                submitted = st.form_submit_button(
                    "Submit Quiz"
                )

            if submitted:

                score = 0

                for i, q in enumerate(quiz):

                    if answers[i] == q["answer"]:

                        score += 1

                        st.success(
                            f"Question {i + 1}: Correct!"
                        )

                    else:

                        st.error(
                            f"Question {i + 1}: "
                            f"Correct answer: {q['answer']}"
                        )

                    st.caption(
                        f"Page {q['page']}: {q['source']}"
                    )

                st.metric(
                    "Your Score",
                    f"{score}/{len(quiz)}"
                )

                st.progress(score / len(quiz))

                if score == len(quiz):
                    st.balloons()

        else:

            st.info(
                "Generate a quiz to begin practising."
            )


    # =================================
    # FLASHCARD TAB
    # =================================

    with tab4:

        st.header("🗂️ Revision Flashcards")

        st.write(
            "Revise important terms from your notes."
        )

        if st.button("Generate Flashcards"):

            st.session_state.flashcards = (
                generate_flashcards(pages)
            )

            st.session_state.card_index = 0

            st.session_state.show_answer = False

        cards = st.session_state.get(
            "flashcards", []
        )

        if cards:

            index = st.session_state.card_index

            card = cards[index]

            st.caption(
                f"Flashcard {index + 1} of {len(cards)}"
            )

            st.progress(
                (index + 1) / len(cards)
            )

            with st.container(border=True):

                st.subheader("Complete the sentence")

                st.write(card["question"])

                if st.session_state.show_answer:

                    st.success(card["answer"])

                    st.caption(card["source"])

                    st.caption(
                        f"Source: Page {card['page']}"
                    )

            if st.button("Reveal / Hide Answer"):

                st.session_state.show_answer = (
                    not st.session_state.show_answer
                )

                st.rerun()

            previous, following = st.columns(2)

            if previous.button(
                "⬅ Previous",
                disabled=index == 0
            ):

                st.session_state.card_index -= 1

                st.session_state.show_answer = False

                st.rerun()

            if following.button(
                "Next ➡",
                disabled=index == len(cards) - 1
            ):

                st.session_state.card_index += 1

                st.session_state.show_answer = False

                st.rerun()

        else:

            st.info(
                "Generate flashcards from your PDF."
            )


    # =================================
    # KEY CONCEPTS TAB
    # =================================

    with tab5:

        st.header("🔑 Key Concepts")

        st.write(
            "Discover important keywords in your document."
        )

        count = st.slider(
            "Number of keywords",
            min_value=5,
            max_value=30,
            value=15
        )

        if st.button("Extract Keywords"):

            keywords = extract_keywords(
                pages, count
            )

            if keywords:

                columns = st.columns(3)

                for i, word in enumerate(keywords):

                    columns[i % 3].info(
                        word.title()
                    )

                st.download_button(

                    "Download Keywords",

                    data="\n".join(keywords),

                    file_name="studybudy_keywords.txt",

                    mime="text/plain"

                )

            else:

                st.warning(
                    "No useful keywords found."
                )


    # =================================
    # DOCUMENT EXPLORER TAB
    # =================================

    with tab6:

        st.header("📖 Document Explorer")

        for page in pages:

            with st.expander(
                f"Page {page['page']}"
            ):

                st.write(page["text"])


else:

    st.markdown("### Your learning toolkit")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("💬 Understand")

        st.write(
            "Ask questions and discover relevant "
            "information in your notes."
        )

    with col2:

        st.subheader("📝 Simplify")

        st.write(
            "Extract key sentences and important concepts."
        )

    with col3:

        st.subheader("🎯 Practise")

        st.write(
            "Test yourself using quizzes and flashcards."
        )

    st.info("Upload a PDF to get started.")


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "StudyBudy 2.0 | Student Document Intelligence Project"
)
