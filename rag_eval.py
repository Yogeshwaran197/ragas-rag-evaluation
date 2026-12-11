import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset
from ragas.metrics import (
    _Faithfulness,
    _ResponseRelevancy,
    _LLMContextPrecisionWithReference,
    _LLMContextRecall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from rag import pdf_loader
from rag import retriever , generator
from ragas import evaluate

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("INVALID API KEY")

llm = ChatGroq(
    model="qwen/qwen3.8-27b"
)

chunks, excerpts = pdf_loader()

from pydantic import BaseModel, Field


class TestSet(BaseModel):
    questions: list[str] = Field(description="Exactly n questions")
    references: list[str] = Field(description="Exactly n reference answers; references[i] answers questions[i]")

testset_llm = llm.with_structured_output(TestSet)


def questions_reference():

    testset_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You create evaluation data for a RAG system. Using ONLY the document excerpts below, "
     "write exactly {n} different questions a real user might ask, and {n} reference answers.\n\n"
     "Rules:\n"
     "- Return two lists: questions and references.\n"
     "- references[i] must be the correct answer to questions[i], same order, same length.\n"
     "- Cover different parts of the document. Mix definition, how/why, and specific facts.\n"
     "- Each question must stand alone. Never say 'the excerpt', 'the passage' or 'the document'.\n"
     "- Each reference is 1-3 sentences from the excerpts, no outside knowledge.\n"
     "- Ignore bibliography, author names, emails and page numbers.\n\n"
     "Excerpts:\n{excerpts}"),
    ("human", "Generate {n} questions and {n} references."),
    ])

    prompt = ChatPromptTemplate.from_messages([
        ("human", testset_prompt),
        ("user" , "generate question and reference")
    ])

    chain = prompt | testset_llm

    result = chain.invoke({
        "excerpts" : excerpts,
        "n" : 10
    })

    questions = result.questions
    references = result.references

    return questions, references


def evaulate_dataset():

    questions, references  = questions_reference()
    rows = []

    for question, reference in zip(questions, references):
        answer, context = generator(questions)

        rows.append({
            "user_input" : question,
            "reterieved_contexts" : context,
            "response": answer,
            "reference": reference
    })

    return rows







