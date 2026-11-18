from sarvamai import SarvamAI
from dotenv import load_dotenv
load_dotenv()
import os

client = SarvamAI(
    api_subscription_key=os.getenv("SARVAM_API_KEY"),
)

response = client.chat.completions(
    messages=[
        {
            "content": "Say hi in one word",
            "role": "user"
        }
    ],
    model="sarvam-105b",
)

print(response.choices[0].message.content)
