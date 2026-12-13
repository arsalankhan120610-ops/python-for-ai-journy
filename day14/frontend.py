import streamlit as st
import requests

# 1. Page Setup
st.set_page_config(page_title="My AI RAG System", page_icon="🤖")
st.title("🤖 My AI RAG System")
st.write("Ask me anything about internet history based on the documents!")

# 2. Initialize Session State (This remembers the text box even when you click buttons)
if "user_query" not in st.session_state:
    st.session_state.user_query = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 3. Create Columns for Buttons
col1, col2 = st.columns([3, 1])

with col1:
    # The Text Input
    query = st.text_input("Write your question here:", value=st.session_state.user_query, key="input_box")
    st.session_state.user_query = query

with col2:
    st.write("") # Alignment padding
    st.write("")
    # The Clear Button
    if st.button("Clear"):
        st.session_state.user_query = ""
        st.session_state.chat_history = []
        st.rerun() # This refreshes the app to clear the screen

# 4. The Ask AI Button & Logic
if st.button("Ask AI") and query:
    # Show a loading spinner (Exercise 3)
    with st.spinner("Thinking..."):
        url = "http://127.0.0.1:8000/chat"
        payload = {"question": query}
        
        try:
            # Send request to FastAPI backend
            response = requests.post(url, json=payload)
            
            if response.status_code == 200:
                data = response.json()
                
                # Save the question and answer to history
                st.session_state.chat_history.append({
                    "question": query,
                    "answer": data["answer"]
                })
            else:
                st.error(f"Error from API: {response.status_code}")
        except Exception as e:
            st.error(f"Connection failed. Is the backend running? Error: {e}")

# 5. Display the Chat History
# We loop through the history so it stays on screen even if you ask multiple questions
for chat in st.session_state.chat_history:
    # Display user question in blue box (Exercise 1)
    st.info(f"You asked: {chat['question']}")
    # Display AI answer in green box
    st.success(chat['answer'])