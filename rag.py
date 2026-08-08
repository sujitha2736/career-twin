# rag.py

import os

from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool


load_dotenv()


class ResumeRAG:

    def __init__(self):

        self.GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

        if not self.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing")

        # ----------------------------------------------------
        # Embedding Model
        # ----------------------------------------------------

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001",
            google_api_key=self.GEMINI_API_KEY
        )

        # ----------------------------------------------------
        # Vector DB
        # ----------------------------------------------------

        self.vector_store = Chroma(
            collection_name="career_twin",
            embedding_function=self.embeddings,
            persist_directory="./vector_db"
        )

        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 5}
        )

    # ========================================================
    # CREATE KNOWLEDGE BASE
    # ========================================================

    def process_documents(self):

        documents = []

        knowledge_path = "./knowledge_base"

        # ----------------------------------------------------
        # Resume
        # ----------------------------------------------------

        resume_path = os.path.join(
            knowledge_path,
            "resume.pdf"
        )

        if os.path.exists(resume_path):

            loader = PyPDFLoader(resume_path)

            documents.extend(
                loader.load()
            )

        # ----------------------------------------------------
        # Markdown / Text Files
        # ----------------------------------------------------

        for filename in [
            "profile.md",
            "projects.md"
        ]:

            file_path = os.path.join(
                knowledge_path,
                filename
            )

            if os.path.exists(file_path):

                loader = TextLoader(
                    file_path,
                    encoding="utf-8"
                )

                documents.extend(
                    loader.load()
                )

        if not documents:

            raise ValueError(
                "No documents found inside knowledge_base/"
            )

        # ----------------------------------------------------
        # Split Documents
        # ----------------------------------------------------

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(
            documents
        )

        # ----------------------------------------------------
        # Add to Vector DB
        # ----------------------------------------------------

        self.vector_store.add_documents(
            chunks
        )

        print(
            f"Added {len(chunks)} chunks to knowledge base."
        )

    # ========================================================
    # PERSONAL RAG TOOL
    # ========================================================

    def create_personal_tool(self):

        retriever = self.retriever

        @tool
        def search_my_profile(query: str) -> str:
            """
            Search the user's resume, profile, education,
            skills, projects, certifications and achievements.

            Use this tool whenever the user asks about
            the user's personal background.
            """

            results = retriever.invoke(query)

            if not results:

                return "No relevant personal information found."

            formatted_results = []

            for doc in results:

                formatted_results.append(
                    doc.page_content
                )

            return "\n\n".join(
                formatted_results
            )

        return search_my_profile