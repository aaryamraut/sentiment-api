from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
import os
import json

app = FastAPI()

client = OpenAI(
    api_key=os.getenv("AIPIPE_TOKEN"),
    base_url="https://aipipe.org/openai/v1"
)

class CommentRequest(BaseModel):
    comment: str


@app.post("/comment")
async def analyze_comment(request: CommentRequest):

    if not request.comment.strip():
        raise HTTPException(status_code=400, detail="Comment cannot be empty")

    try:
        response = client.chat.completions.create(
            model="gpt-4.1",  # <-- Use AI Pipe model name, no "openai/" prefix
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a sentiment analysis engine.\n"
                        "Return ONLY valid JSON in this exact format:\n"
                        '{ "sentiment": "positive|negative|neutral", "rating": 1-5 }'
                    )
                },
                {
                    "role": "user",
                    "content": request.comment
                }
            ]
        )

        content = response.choices[0].message.content
        result = json.loads(content)

        # Optional validation
        if result["sentiment"] not in ["positive", "neutral", "negative"]:
            raise ValueError("Invalid sentiment value")

        if not (1 <= result["rating"] <= 5):
            raise ValueError("Invalid rating value")

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sentiment analysis failed: {str(e)}")