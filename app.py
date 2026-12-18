from models.embeddings import EmbeddingModel
from models.llm import LLMModel

from retriever.chroma_retriever import ChromaRetriever

from chains.rag_chain import RAGChain


def main():

    print("=" * 70)
    print("Advanced RAG System")
    print("=" * 70)

    # Load Embedding Model
    embedding_model = EmbeddingModel().get_embeddings()

    # Load Gemini
    llm = LLMModel().get_llm()

    # Load Retriever
    retriever = ChromaRetriever(
        embedding_model
    ).get_retriever()

    # Build Chain
    rag_chain = RAGChain(
        retriever,
        llm
    ).build_chain()

    while True:

        question = input("\nAsk a Question (type 'exit' to quit): ")

        if question.lower() == "exit":
            print("\nThank you!")
            break

        print("\nGenerating Answer...\n")

        answer = rag_chain.invoke(
            {
                "question": question
            }
        )

        print("=" * 70)
        print(answer)
        print("=" * 70)


if __name__ == "__main__":
    main()

