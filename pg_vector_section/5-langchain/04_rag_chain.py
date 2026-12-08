from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from vectorstore import get_vectorstore


def format_docs(docs):
    """Format retrieved documents for the prompt"""
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(vectorstore, k: int = 3):
    """Create a RAG chain using LCEL"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    # gpt-6-luna is a reasoning model: reasoning_effort="none" keeps it fast and cheap
    llm = ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful assistant answering questions about databases and AI.

Use ONLY the following context to answer the question. If you don't know
the answer based on the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:
"""
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def main():
    print("Setting up RAG chain...")
    vectorstore = get_vectorstore()
    chain = create_rag_chain(vectorstore)
    print("✅ RAG chain ready!\n")

    questions = [
        "How do transformers process input sequences efficiently?",
        "What chunking strategies affect retrieval quality in RAG pipelines?",
        "How does IVFFlat indexing trade off recall for speed?",
        "What is hybrid search and how does it combine keyword and vector similarity?",
        "What is PostgreSQL?",
    ]

    for question in questions:
        print("=" * 60)
        print(f"❓ Question: {question}")
        print("-" * 60)

        answer = chain.invoke(question)
        print(f"💡 Answer: {answer}")

        # The passages the chain retrieved, to check the answer against
        print("\n📄 Retrieved passages:")
        for doc in vectorstore.similarity_search(question, k=3):
            print(f"   - {doc.page_content}")
        print()

    print("=" * 60)
    print("✅ RAG chain demo complete!")


if __name__ == "__main__":
    main()
