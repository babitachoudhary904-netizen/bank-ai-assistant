import os
import httpx
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ---------- ENV ----------
load_dotenv(".env")
api_key = os.environ["GENAI_API_KEY"]

# Corporate SSL bypass client
client = httpx.Client(verify=False, timeout=120.0)

BASE_URL = "https://genailab.tcs.in"


# =========================================================
# 🔹 AVAILABLE CHAT MODELS
# =========================================================

# embedding_model = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

CHAT_MODELS = {

    # Azure OpenAI
    "GPT-3.5 Turbo": "azure/genailab-maas-gpt-35-turbo",
    "GPT-4o": "azure/genailab-maas-gpt-4o",
    "GPT-4o Mini": "azure/genailab-maas-gpt-4o-mini",

    # Reasoning / Research
    "DeepSeek R1": "azure_ai/genailab-maas-DeepSeek-R1",
    "DeepSeek V3": "azure_ai/genailab-maas-DeepSeek-V3-0324",

    # Meta Llama
    "Llama 3.3 70B": "azure_ai/genailab-maas-Llama-3.3-70B-Instruct",
    "Llama 3.2 Vision 90B": "azure_ai/genailab-maas-Llama-3.2-90B-Vision-Instruct",
    "Llama 4 Maverick": "azure_ai/genailab-maas-Llama-4-Maverick-17B-128E-Instruct-FP8",

    # Microsoft Phi
    "Phi 3.5 Vision": "azure_ai/genailab-maas-Phi-3.5-vision-instruct",
    "Phi 4 Reasoning": "azure_ai/genailab-maas-Phi-4-reasoning",
}


# =========================================================
# 🔹 EMBEDDING MODEL
# =========================================================

EMBEDDING_MODEL_NAME = "azure/genailab-maas-text-embedding-3-large"

embedding_model = OpenAIEmbeddings(
    base_url=BASE_URL,
    model=EMBEDDING_MODEL_NAME,
    api_key=SecretStr(api_key),
    http_client=client,
)


# =========================================================
# 🔹 WHISPER MODEL (Speech → Text)
# =========================================================

WHISPER_MODEL_NAME = "azure/genailab-maas-whisper"


# =========================================================
# 🔹 FACTORY FUNCTION FOR CHAT MODELS
# =========================================================

def get_llm(model_label="GPT-3.5 Turbo", temperature=0):

    model_name = CHAT_MODELS.get(model_label)

    if model_name is None:
        raise ValueError(f"Model '{model_label}' not configured")

    return ChatOpenAI(
        base_url=BASE_URL,
        model=model_name,
        api_key=SecretStr(api_key),
        http_client=client,
        temperature=temperature,
    )

