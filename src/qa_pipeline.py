if __name__ == "__main__":
    print("Medical Research Assistant (RAG)")
    print("Type 'exit' to quit\n")

    while True:
        question = input("Ask a medical question: ")

        if question.lower() == "exit":
            print("Exiting...")
            break

        answer = answer_question(question)

        print("\nANSWER:")
        print(answer)
        print("\n" + "-"*50 + "\n")
