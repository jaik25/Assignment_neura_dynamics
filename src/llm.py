from .config import OPENAI_API_KEY, EMBEDDING_MODEL, LLM_MODEL
from .langsmith import LangSmithEvaluator

# Try best-effort imports from langchain; provide lightweight fallbacks for tests
try:
    from langchain.llms import OpenAI  # type: ignore
    from langchain.embeddings import OpenAIEmbeddings  # type: ignore
    from langchain.chains import LLMChain  # type: ignore
    from langchain.prompts import PromptTemplate  # type: ignore
except Exception:
    OpenAI = None
    OpenAIEmbeddings = None

    class LLMChain:
        def __init__(self, llm=None, prompt=None):
            self.llm = llm
            self.prompt = prompt

        def run(self, **kwargs):
            return kwargs.get("text", "")

    class PromptTemplate:
        def __init__(self, template: str, input_variables=None):
            self.template = template
            self.input_variables = input_variables or []


def get_llm(**kwargs):
    if OpenAI is None:
        class _DummyLLM:
            pass

        return _DummyLLM()
    return OpenAI(openai_api_key=OPENAI_API_KEY, model_name=LLM_MODEL, **kwargs)


def get_embedder():
    if OpenAIEmbeddings is None:
        class _DummyEmbedder:
            def embed_documents(self, docs):
                # return fixed-size zero vectors
                return [[0.0] * 1536 for _ in docs]

            def embed_query(self, q):
                return [0.0] * 1536

        return _DummyEmbedder()
    return OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)


def summarize_text(text: str, temperature: float = 0.0) -> str:
    llm = get_llm(temperature=temperature)
    template = """You are a helpful assistant. Summarize the following text concisely:

{text}
"""
    prompt = PromptTemplate(template=template, input_variables=["text"])
    chain = LLMChain(llm=llm, prompt=prompt)
    response = chain.run(text=text)
    try:
        evaluator = LangSmithEvaluator()
        evaluator.log_run(prompt=text, response=response, metadata={"type": "summarize"})
    except Exception:
        pass
    return response
