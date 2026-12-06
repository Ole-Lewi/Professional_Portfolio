from dotenv import load_dotenv
import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_cohere import CohereEmbeddings
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()

#load the text file.
loader = TextLoader("my_bio.txt")
documents = loader.load()

# Split the documents into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
embeddings = CohereEmbeddings(
    cohere_api_key=os.getenv("COHERE_API_KEY"),
    model="embed-english-light-v3.0"
)
#Create a vectorstore
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")
print("Vector store created and saved locally as 'faiss_index'")

#Reload the vectorstore
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
#Improvise the prompt template to include the context from the vectorstore
prompt = PromptTemplate(
    input_variables = ["context", "question"],
    template="""
You are a helpful assistant that answers questions based on the context provided. Use the context to answer the question as accurately as possible. If the answer is not contained within the context, respond with "I don't know."
Always include a final takeaway or summary of the answer in one sentence.
Use a polite, kind and professional tone in your responses.
Context: {context}
Question: {question}
"""
)

#Streamlit app
st.title("Bot")
st.write("How can i help you today?")
st.session_state["memory"] = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
st.session_state["conversation"] = ConversationalRetrievalChain(
    retriever=vectorstore.as_retriever(),
    memory=st.session_state["memory"],
    combine_docs_chain_kwargs={"prompt": prompt}
)

user_query = st.text_input("Ask a question about me:")
if user_query:
    with st.spinner("Thinking..."):
        response = st.session_state["conversation"].run(user_query)
        st.write(response)

        #store the chat history in session state
        st.session_state["chat_history"].append({"role": "user", "content": user_query})
        st.session_state["chat_history"].append({"role": "assistant", "content": response})

        #display the chat history
        for chat in st.session_state["chat_history"]:
            if chat["role"] == "user":
                st.write(f"**You:** {chat['content']}")
            else:
                st.write(f"**Bot:** {chat['content']}")

    