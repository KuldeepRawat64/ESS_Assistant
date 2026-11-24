"""LLM and embedding providers: Ollama (default, local), OpenAI, Azure OpenAI, or an offline fake."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Sequence
from typing import Protocol

from .config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class ChatModel(Protocol):
    model_name: str

    def stream(self, messages: Sequence[tuple[str, str]]) -> Iterator[str]: ...


class FakeEmbedder:
    """Hashed bag-of-words vectors. Deterministic and dependency free, for tests and CI only."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN.findall(text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeChat:
    """Echoes the most relevant context line. Lets the API and pipeline be tested offline."""

    model_name = "fake"

    def stream(self, messages: Sequence[tuple[str, str]]) -> Iterator[str]:
        user = messages[-1][1]
        context = user.split("Context:", 1)[-1]
        first = next((ln.strip() for ln in context.splitlines() if ln.strip() and not ln.startswith("[")), "")
        for word in f"Based on the documents: {first}".split(" "):
            yield word + " "


class SentenceTransformerEmbedder:
    """Local Hugging Face embeddings, e.g. ``BAAI/bge-small-en-v1.5``. Needs ``pip install '.[rerank]'``."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


class LangChainChat:
    """Adapter over any LangChain chat model, exposing a plain string stream."""

    def __init__(self, llm, model_name: str) -> None:
        self._llm = llm
        self.model_name = model_name

    def stream(self, messages: Sequence[tuple[str, str]]) -> Iterator[str]:
        for chunk in self._llm.stream(list(messages)):
            if chunk.content:
                yield chunk.content


def get_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "fake":
        return FakeEmbedder()
    if s.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=s.embedding_model, base_url=s.ollama_base_url)
    if s.embedding_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(s.embedding_model)
    if s.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=s.embedding_model)
    from langchain_openai import AzureOpenAIEmbeddings

    # Uses AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and OPENAI_API_VERSION from the environment.
    return AzureOpenAIEmbeddings(azure_deployment=s.embedding_model)


def get_chat_model(s: Settings) -> ChatModel:
    if s.llm_provider == "fake":
        return FakeChat()
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        llm = ChatOllama(model=s.llm_model, base_url=s.ollama_base_url, temperature=s.temperature)
    elif s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=s.llm_model, temperature=s.temperature, streaming=True)
    else:
        from langchain_openai import AzureChatOpenAI

        llm = AzureChatOpenAI(azure_deployment=s.llm_model, temperature=s.temperature, streaming=True)
    return LangChainChat(llm, s.llm_model)
