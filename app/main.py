import gradio as gr
import requests
import os
from fastapi import FastAPI
from ollama import Client
from dotenv import load_dotenv
load_dotenv()
LOCAL_OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
try:
    api_key = os.environ.get('OLLAMA_API_KEY')
    if not api_key:
        print("Warning: OLLAMA_API_KEY not found. Cloud models will not work.")
        ollama_cloud_client = None
    else:
        ollama_cloud_client = Client(
            host="https://ollama.com",
            headers={'Authorization': 'Bearer ' + api_key}
        )
except Exception as e:
    ollama_cloud_client = None


def generate_text(prompt: str, model_name: str):
    if not prompt: return "Please enter a prompt."
    try:
        if 'cloud' in model_name:
            if not ollama_cloud_client: return "Error: OLLAMA_API_KEY not set in .env file."
            messages = [{'role': 'user', 'content': prompt}]
            response = ollama_cloud_client.chat(model_name.replace('-cloud',''), 
                                                messages=messages,
                                                options={
                                                    "num_ctx":16384,
                                                    "num_predict":2048,
                                                    "temperature":0.7,
                                                }
                                                )
            return response.message.content
        else:
            data = { "model": model_name,
                    "prompt": prompt, 
                    "stream": False, 
                    "think": False,
                    "options": {
                                "num_ctx":16384,
                                "num_predict":2048,
                                "temperature":0.7,
                                }} #This constructs the JSON payload
            response = requests.post(LOCAL_OLLAMA_ENDPOINT, json=data)
            # response.raise_for_status()
            return response.json().get("response", "No response found.")
    except Exception as e:
        return f"An error occurred: {str(e)}"


# Update the model dropdown to include the new custom model
model_dropdown = gr.Dropdown(
    choices=[
        "menna-assistant",
        "gpt-oss:120b-cloud",
        "myllm"
    ],
    value="menna-assistant",
    label="Select Model (Local, Cloud, or Custom)"
)
gui = gr.Interface(
    fn=generate_text,
    inputs=[gr.Textbox(lines=3, label="Your Prompt", placeholder="Enter a starting phrase..."), model_dropdown],
    outputs=gr.Textbox(label="Generated Text"),
    title="Ollama Universal LLM Client",
    description="Select a model to generate text. The app will route the request to the correct service."
)
app = FastAPI(title="Ollama Universal API")
app = gr.mount_gradio_app(app, gui, path="/")




# uvicorn main:app --port 8000
#Note: I have used the hugging face feature "use this modelmodel"