import streamlit as st
import requests

st.set_page_config(page_title="My AI Portfolio", page_icon="🤖")
st.title("🤖 My AI Portfolio (Deployed)")
st.write("This is a live cloud deployment of my AI project!")

# Load the API key from Streamlit secrets
API_KEY = st.secrets["GROQ_API_KEY"]

query = st.text_input("Ask a question:")

if st.button("Ask AI") and query:
    with st.spinner("Thinking..."):
        # Call Groq's API
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {API_KEY}"}
        payload = {
            "model": "llama-3.1-8b-instant", # Use this exact name
            "messages": [{"role": "user", "content": query}]
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload)
            if response.status_code == 200:
                data = response.json()
                answer = data['choices'][0]['message']['content']
                st.info(f"You asked: {query}")
                st.success(answer)
            else:
                st.error(f"Error: {response.status_code} - {response.text}")
        except Exception as e:
            st.error(f"Connection failed: {e}")