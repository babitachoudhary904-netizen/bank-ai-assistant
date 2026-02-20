from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from vectorstore import get_vectorstore
import pandas as pd
import json
from io import StringIO

def ingest_faq_text(text):

    db = get_vectorstore()

    # --------------------------------------------------
    # TRY PARSE AS CSV FIRST (BEST FOR FAQ FILES)
    # --------------------------------------------------
    try:
        df = pd.read_csv(StringIO(text))

        docs = []

        # normalize column names
        cols = [c.lower().strip() for c in df.columns]
        df.columns = cols

        # possible names
        question_col = next((c for c in cols if "question" in c or "query" in c), None)
        answer_col   = next((c for c in cols if "answer" in c or "response" in c), None)
        category_col = next((c for c in cols if "category" in c or "type" in c), None)

        if question_col or answer_col:

            for _, row in df.iterrows():

                question = str(row.get(question_col, "")).strip() if question_col else ""
                answer   = str(row.get(answer_col, "")).strip() if answer_col else ""
                # Robustly handle missing/empty category
                raw_category = str(row.get(category_col, "")).strip() if category_col else ""
                category = raw_category if raw_category else "Uncategorized"

                content = f"Question: {question}\nAnswer: {answer}"

                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "question": question,
                            "issue_category": category
                        }
                    )
                )

            if docs:
                db.add_documents(docs)
                return

    except Exception:
        # not CSV — fallback to text chunking
        pass

    # --------------------------------------------------
    # FALLBACK → NORMAL TEXT CHUNKING
    # --------------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80
    )

    chunks = splitter.split_text(text)

    docs = [
        Document(
            page_content=c,
            metadata={"issue_category": "Other"}
        )
        for c in chunks
    ]

    db.add_documents(docs)