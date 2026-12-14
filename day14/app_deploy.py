import streamlit as st
import requests

st.set_page_config(page_title="My AI Portfolio", page_icon="🤖")
st.title("🤖 My AI Portfolio")
st.write("This is a live cloud deployment of my AI project!")

# THIS IS THE ONLY WAY TO LOAD THE KEY (No hardcoding!)
API_KEY = st.secrets["GROQ_API_KEY"] 

# 1. Automatically fetch the models your key has access to
if "model_list" not in st.session_state:
    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {API_KEY}"}
    response = requests.get(url, headers=headers)
    
    if response.status_code == 200:
        models = response.json()["data"]
        # We filter to get only the IDs
        st.session_state.model_list = [m["id"] for m in models]
    else:
        st.error(f"Failed to load models. Check your API key. Error: {response.text}")
        st.stop()

# 2. Create a dropdown menu for the user
selected_model = st.selectbox("Choose an AI Model (Dropdown)", st.session_state.model_list)

query = st.text_input("Ask a question:")

if st.button("Ask AI") and query:
    with st.spinner("Thinking..."):
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {API_KEY}"}
        payload = {
            "model": selected_model,  # This uses whatever model you pick from the dropdown!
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