from config import get_llm
from vectorstore import get_vectorstore
from prompts import build_prompt

def summarize_query(query, model_label="GPT-4o Mini"):

    db = get_vectorstore()
    docs = db.similarity_search(query, k=3)

    context = "\n".join(d.page_content for d in docs)

    llm = get_llm(model_label=model_label)

    prompt = build_prompt(query, context)

    response = llm.invoke(prompt)

    return response.content