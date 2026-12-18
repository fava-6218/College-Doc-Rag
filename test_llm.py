"""
test_llm.py
-----------
A simple, isolated script to test LLM API connectivity and basic generation.
Demonstrates: System Prompt, User Prompt, Temperature, Context, and API Call Flow.

Pipeline Stage: User Input -> API Request -> LLM -> Response
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env file
load_dotenv()

def run_llm_test():
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key or api_key == "your_actual_gemini_api_key_here":
        print("[ERROR] GEMINI_API_KEY is missing or not set in .env file.")
        print("\nHow to fix:")
        print("1. Create a file named '.env' in your project root folder.")
        print("2. Add this line: GEMINI_API_KEY=your_real_api_key_from_aistudio")
        print("3. Get a free API key at: https://aistudio.google.com/app/apikey")
        return

    print("[INFO] API key detected. Initializing Gemini Client...")
    client = genai.Client(api_key=api_key)

    # Concept Demonstration
    system_instruction = "You are a helpful college academic assistant. Keep answers concise and direct."
    user_prompt = "Explain in 2 sentences what an academic regulations document contains."
    temperature = 0.2

    print(f"\n--- [API REQUEST DETAILS] ---")
    print(f"Model: gemini-3.6-flash")
    print(f"System Prompt: {system_instruction}")
    print(f"User Prompt: {user_prompt}")
    print(f"Temperature: {temperature}")

    try:
        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
            ),
        )
        print("\n--- [LLM RESPONSE] ---")
        print(response.text)
        print("----------------------")
        print("[SUCCESS] API test passed successfully!")

    except Exception as e:
        print(f"\n[ERROR] API Call Failed with Error: {str(e)}")

if __name__ == "__main__":
    run_llm_test()
