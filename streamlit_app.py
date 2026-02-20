import streamlit as st
from file_parsers import parse_file
from faq_ingest import ingest_faq_text
from rag_pipeline import summarize_query
from ticket_ingest import read_ticket_file
from vectorstore import get_vectorstore
from config import get_llm
from prompts import build_prompt

st.set_page_config(page_title="Bank AI Assistant")

st.title("🏦 Banking Customer Support AI")

tab1, tab3, tab2, tab4 = st.tabs(["Upload FAQs", "Chatbot", "Upload Tickets", "Visualization"])

# --------------------------------------------------
# FAQ UPLOAD
# --------------------------------------------------
with tab1:
    st.header("Upload FAQ File")
    faq_file = st.file_uploader("Upload PDF/CSV/Excel", type=["pdf","csv","xlsx"])

    if faq_file:
        import pandas as pd
        import csv
        from io import StringIO

        if faq_file.name.endswith('.csv'):
            faq_file.seek(0)
            csv_bytes = faq_file.read()
            csv_text = csv_bytes.decode('utf-8')
            reader = csv.reader(StringIO(csv_text))
            rows = list(reader)

            if rows:
                header, *data = rows
                df = pd.DataFrame(data, columns=header)

                # ✅ IMPORTANT: store CSV in vector DB
                text = df.to_csv(index=False)
                ingest_faq_text(text)

                st.success("FAQs stored in vector DB!")
                st.markdown("**FAQ Upload Preview:**")
                st.dataframe(df)
            else:
                st.warning("CSV file appears empty.")

        else:
            text = parse_file(faq_file)
            ingest_faq_text(text)

            st.success("FAQs stored in vector DB!")
            st.markdown("**FAQ Upload Summary:**")
            st.markdown(f"- **Characters:** {len(text)}")
            st.markdown(f"- **Preview:**\n{text[:500]}{'...' if len(text) > 500 else ''}")

# --------------------------------------------------
# CHATBOT
# --------------------------------------------------
with tab3:

    st.header("Ask Banking Query")
    user_query = st.text_area("Enter query")

    def is_safe_query(query):
        blocked_keywords = [
            "hack", "bypass", "exploit", "steal", "phish", "malware",
            "virus", "illegal", "fraud", "scam",
            "root access", "admin password", "disable security",
            "delete all", "drop database", "sql injection"
        ]
        for word in blocked_keywords:
            if word in query.lower():
                return False, word
        if len(query.strip()) < 3:
            return False, "Query too short."
        return True, None

    if st.button("Generate Summary"):
        safe, reason = is_safe_query(user_query)

        if not safe:
            st.warning("Sorry, your query contains restricted words.")
        elif not user_query.strip():
            st.info("Please enter a query.")
        elif user_query.lower().strip() in ["hi", "hello", "hey"]:
            st.success("Hello! How can I assist you today?")
        else:
            try:
                db = get_vectorstore()
                docs_and_scores = db.similarity_search_with_score(user_query, k=3)

                docs = [d[0] for d in docs_and_scores]
                scores = [d[1] for d in docs_and_scores]

                # Accuracy calculation
                similarity = 0.0
                if scores:
                    best_distance = scores[0]
                    similarity = max(0.0, 1 - best_distance)

                if similarity >= 0.9:
                    accuracy = 100.0
                    source = "FAQ (Very High Match)"
                elif similarity >= 0.7:
                    accuracy = round(similarity * 100, 2)
                    source = "FAQ (Semantic Match)"
                else:
                    accuracy = round(similarity * 100, 2)
                    source = "Low Confidence"

                context = "\n".join(d.page_content for d in docs)

                llm = get_llm()
                prompt = build_prompt(user_query, context)
                response = llm.invoke(prompt)

                import json, re

                try:
                    summary_dict = json.loads(response.content)
                except Exception:
                    match = re.search(r"\{.*\}", response.content, re.DOTALL)
                    summary_dict = json.loads(match.group(0)) if match else None

                if summary_dict:
                    key_entities = summary_dict.get("key_entities")

                    if isinstance(key_entities, dict):
                        key_entities = ", ".join(f"{k}: {v}" for k, v in key_entities.items())
                    elif isinstance(key_entities, list):
                        key_entities = ", ".join(str(x) for x in key_entities)

                    # Highlight 'Low Confidence' in red if present
                    source_display = source
                    if source == "Low Confidence":
                        source_display = '<span style="color:red;font-weight:bold;">Low Confidence</span>'

                    st.markdown(f"""
**Summary:**
- **Issue Summary:** {summary_dict.get('issue_summary','')}
- **Issue Category:** {summary_dict.get('issue_category','')}
- **Key Entities:** {key_entities or ''}
- **Recommended Agent Action:** {summary_dict.get('recommended_agent_action','')}
- **Accuracy:** {accuracy:.2f}%
- **Source:** {source_display}
""", unsafe_allow_html=True)
                else:
                    st.write(response.content)

            except Exception as e:
                st.error(f"Error: {e}")

# --------------------------------------------------
# TICKET UPLOAD
# --------------------------------------------------
with tab2:
    st.header("Upload Ticket File")

    ticket_file = st.file_uploader("Upload CSV/Excel", type=["csv","xlsx"])

    if ticket_file:
        queries = read_ticket_file(ticket_file)
        results = []

        import json, re

        MAX_TICKETS = 50
        if len(queries) > MAX_TICKETS:
            st.warning(f"Showing results for the first {MAX_TICKETS} tickets out of {len(queries)}. Please upload smaller files for full processing.")
            queries = queries[:MAX_TICKETS]

        progress = st.progress(0, text="Processing tickets...")
        for idx, q in enumerate(queries):
            summary = summarize_query(q)
            try:
                summary_dict = json.loads(summary)
            except Exception:
                match = re.search(r"\{.*\}", summary, re.DOTALL)
                summary_dict = json.loads(match.group(0)) if match else None

            if summary_dict:
                key_entities = summary_dict.get("key_entities")
                if isinstance(key_entities, dict):
                    key_entities = ", ".join(f"{k}: {v}" for k, v in key_entities.items())
                elif isinstance(key_entities, list):
                    key_entities = ", ".join(str(x) for x in key_entities)
                results.append({
                    "Query": q,
                    "Issue Summary": summary_dict.get('issue_summary',""),
                    "Issue Category": summary_dict.get('issue_category',""),
                    "Key Entities": key_entities or "",
                    "Recommended Agent Action": summary_dict.get('recommended_agent_action',"")
                })
            else:
                results.append({"Query": q, "Issue Summary": summary})
            progress.progress((idx+1)/len(queries), text=f"Processing ticket {idx+1} of {len(queries)}...")
        progress.empty()

        if results:
            import pandas as pd
            st.dataframe(pd.DataFrame(results))

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------
with tab4:
    st.header("FAQ Category Distribution (Pie Chart)")

    import pandas as pd
    import matplotlib.pyplot as plt
    import json

    db = get_vectorstore()

    try:
        raw = db.get(include=["documents", "metadatas"])
        documents = raw["documents"]
        metadatas = raw["metadatas"]
        categories = []
        for doc, meta in zip(documents, metadatas):
            if meta and meta.get("issue_category"):
                categories.append(meta["issue_category"])
            else:
                try:
                    doc_json = json.loads(doc)
                    categories.append(doc_json.get("issue_category", "Other"))
                except:
                    categories.append("Other")
        if categories:
            df = pd.DataFrame({"Issue Category": categories})
            unique_categories = sorted(df["Issue Category"].unique())
            selected_categories = st.multiselect(
                "Select categories to display",
                options=unique_categories,
                default=unique_categories
            )
            if selected_categories:
                filtered_df = df[df["Issue Category"].isin(selected_categories)]
                counts = filtered_df["Issue Category"].value_counts()
                fig, ax = plt.subplots(figsize=(7, 5))
                colors = plt.cm.Paired.colors
                wedges, texts, autotexts = ax.pie(
                    counts,
                    labels=counts.index,
                    autopct="%1.1f%%",
                    startangle=140,
                    colors=colors,
                    wedgeprops=dict(width=0.4, edgecolor='w')
                )
                centre_circle = plt.Circle((0,0),0.70,fc='white')
                fig.gca().add_artist(centre_circle)
                ax.axis("equal")
                plt.title("FAQ Issue Category Distribution", fontsize=14)
                plt.legend(wedges, counts.index, title="Categories", bbox_to_anchor=(1, 0.5), loc="center left")
                st.pyplot(fig)
            else:
                st.info("Please select at least one category to display the chart.")
        else:
            st.info("No FAQ categories found.")
    except Exception as e:
        st.error(f"Could not load FAQ data: {e}")