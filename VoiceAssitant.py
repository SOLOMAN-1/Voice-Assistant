
import os
import requests
from dotenv import load_dotenv
import speech_recognition
import pyttsx3
from groq import Groq
from bs4 import BeautifulSoup
import threading
import cv2
import whisper
import sounddevice as sd
import numpy as np
import keyboard
import pymupdf
import pdfplumber
import fitz
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=groq_api_key)
currentVideo = "stationary"
playing_video = True
start_recognition=False
model = whisper.load_model("base")
headers = {
    "Authorization": f"Bearer {groq_api_key}",
    "Content-Type": "application/json"
}
qa_data="""This account is the first in UST to close $1.2 billion in revenue over the last year by 
        leveraging AI as a solution for large deals. 
        Significant deals include a $480 million five-year contract signed in July 2024 supporting ELV Digital business 
        across 8 different towers. AI tools used for this deal included ElevanceGPT, Gen UI-based solutions for members and 
        providers, NLP-based solutions for customer care, brokers, and care management, SmartOps solutions for benefit validation 
        and CMS bid process automation, as well as PACE Illuminate and Calibrate platforms. In January 2025, a $200 million five-year
        deal was closed for redesigning the Member Experience. This project leveraged AI tools such as Cursor AI, Microsoft Github
        co-pilot, Code Crafter, PACE, QE 360, and the Horizon AI ELV platform. During the same month, a $234 million five-year 
        deal was secured to support production support for over 1200 applications, utilizing AI tools including AIOps powered 
        by SmartOps, Horizon AI – ELV AI platform, Microsoft Github Co-pilot, and Gen AI solutions for SOPs. Additionally, a
            $59 million five-year deal was closed in January 2025 to support AmeriBen business, leveraging AI tools such as 
            AIOps powered by SmartOps, Microsoft Hithub co-pilot, AI-driven modernization of legacy applications running on VB.net 
            through Code Crafter and Github co-pilot, and the Horizon AI – ELV AI platform. 
        This deal also includes a long-term plan to migrate into the HealthEdge platform through the UST HPS team."""

def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

def video_playing():
    global currentVideo, playing_video
    cap_stationary = cv2.imread("C:\\Users\\294251\\myenv\\pilotimage.png")
    cap_talking = cv2.VideoCapture("C:\\Users\\294251\\myenv\\Pilot_Talking_Like_Air_Hostess.mp4")
    

    cv2.namedWindow("Video", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Video", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    screen_width = int(cv2.getWindowImageRect("Video")[2])
    screen_height = int(cv2.getWindowImageRect("Video")[3])
    while playing_video:
        if (currentVideo == "stationary" or currentVideo == "recognizing"):
            frame = cv2.resize(cap_stationary, (screen_width, screen_height), interpolation=cv2.INTER_AREA)
        elif currentVideo == "talking":
            ret, frame = cap_talking.read()
            if not ret:
                cap_talking.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

        else:
            continue



        cv2.imshow("Video", frame)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break
    cap_talking.release()
  
    cv2.destroyAllWindows()

def get_relevant_answer(user_query, qa_data, history):
    if not qa_data:
        return "No question-answer data available."

    prompt = f"""
    You are an AI assistant that interacts with the user in a friendly, human-like way.

    The user asked: "{user_query}"

    Here are the available details:
    {qa_data}

    Instructions:
    1. Understand the user's query carefully.
    2. Select the most relevant answer which logically correlates from the provided data.
    3. If you hear "allowance", "elements", or "elevens", respond as "Elevance".
    4. Respond in a conversational, helpful tone.
    5. Format response in natural, human-friendly language.
    6. Remove any asterisks from the response.
    7. If no match, say:
    "I'm sorry, I couldn't find a relevant answer in the provided data. Could you clarify your question?"
    8."Please answer without repeating yourself or giving the same information multiple times.
    9.If you hear Elevance , it is also eqaul to  Anthem and give accurate response.
    Always aim to make your response engaging, clear, and helpful.
    """

    try:
        messages = [{"role": "system", "content": prompt}]
        for user_msg, bot_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})
        messages.append({"role": "user", "content": user_query})

        data = {
            "model": "gemma2-9b-it",
            "messages": messages,
            "max_tokens": 512,
            "temperature": 0,
            "top_p": 1
        }

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=data,
            verify=False
        )
        groq_response = response.json()["choices"][0]["message"]["content"]
        print(groq_response)
        return groq_response.replace("*", "")
    except Exception as e:
        return f"Error contacting the Groq API: {str(e)}"

def get_wikipedia_text(url):
    response = requests.get(url, verify=False)
    if response.status_code != 200:
        return None
    
    soup = BeautifulSoup(response.content, 'html.parser')
    content_div = soup.find('div', {'id': 'mw-content-text'})
    if not content_div:
        return None
    for elem in content_div.find_all(['table', 'sup', 'span', 'style', 'script', 'img', 'ol', 'ul', 'b']):
        elem.decompose()
    paragraphs = content_div.find_all('p')
    return "\n\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))

def getInput(phrase_time_limit=6):
    global currentVideo,start_recognition
    currentVideo = "recognizing"
    print("Recognizing...")
    try:
        if(start_recognition==True):
            audio = sd.rec(int(16000 * phrase_time_limit), samplerate=16000, channels=1, dtype='float32')
            sd.wait()

            audio = audio.flatten()

            result = model.transcribe(audio, fp16=False, language="en")

            text = result["text"].lower().strip()
            print("✅ Raw:", text)
            return text
    except Exception as e:
        print("Error:", str(e))
        return ""
    finally:
        currentVideo = "stationary"

def main():
    global currentVideo, playing_video,qa_data,start_recognition
    video_thread = threading.Thread(target=video_playing)
    video_thread.start()
    # recognize_thread=threading.Thread(target=getInput)
    # recognize_thread.start()
    currentVideo="talking"  
    while(True):
        if(keyboard.is_pressed('enter')):
            break
        start_recognition=True
        answer=getInput()
        if("hello" in answer or "hi" in answer or keyboard.is_pressed('space')):
            currentVideo="talking"
            speak(""""Welcome aboard flight UST2025, sir!
                    I’m your copilot in the cockpit, here to assist you with the details about Elevance Health.
                    You can ask me anything about account. I will assist you to get the required details.
                    Go ahead, Sir — what account detail would you like me to pull up first?""")
            currentVideo="stationary"
            history = []
            qa_data =qa_data+ get_wikipedia_text("https://en.wikipedia.org/wiki/Elevance_Health")
            print("Welcome to the Grok-powered Chatbot! Say 'exit' to quit.")
            count=0
            while True:
                    user_input = getInput(6)
                    if(user_input==""):
                        continue
                    if  ("goodbye" in user_input or "good" in user_input or "bye" in user_input)  :
                        print("Goodbye!")
                        speak("Goodbye!")
                        break

                    response = get_relevant_answer(user_input, qa_data, history)
                    history.append((user_input, response))

                    currentVideo = "talking"
                    speak(response)
                    currentVideo = "stationary"
        if(keyboard.is_pressed('enter')):
            break
    playing_video = False
    video_thread.join()

if __name__ == "__main__":
    main()
