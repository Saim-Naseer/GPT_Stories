from StoryGenerator import generate_story
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import json
import re
from fastapi import HTTPException
from db_images import batch_generate2
from gemini_images import batch_generate

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Request(BaseModel):
    prompt:str
    db:bool

class Response(BaseModel):
    obj: dict

from pathlib import Path

def save_image(img, scene_idx):
    out_dir = Path("static")
    out_dir.mkdir(exist_ok=True)  # Ensure the directory exists
    out = out_dir / f"scene_{scene_idx}.png"
    img.save(out, format="PNG")
    return str(out)  # or your full URL

@app.post("/story", response_model=Response)
def get_story(req: Request):
    raw = generate_story(req.prompt)
    cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
    match = re.search(r'(\{.*\})', cleaned, re.DOTALL)
    if not match:
        raise HTTPException(status_code=400, detail={
            "error": "No JSON object found in LLM output",
            "raw": raw
        })
    json_str = match.group(1)
    try:
        obj = json.loads(json_str)
        print(obj)
    except Exception as e:
        raise HTTPException(status_code=400, detail={
            "error": f"Failed to parse JSON: {e}",
            "raw": json_str
        })

    if isinstance(obj, dict):

        # Prompts with strong anchor
        prompts=[]
        n_prompts=[]
        sc_prompts=[]
        count=1
        for scene in obj["story"]:
            prompts.append(" Scene " + str(count) + " " + scene["PicDescPos"])
            n_prompts.append(" Scene " + str(count) + " " + scene["PicDescNeg"])
            sc_prompts.append(scene["CharactersPresent"])
            count+=1
        
        desc_prompt = obj["CharacterDesc"]

        #Generate and display
        if req.db:
            images = batch_generate2(prompts,n_prompts) #obj["CharacterDesc"],sc_char,
        else:
            images = batch_generate(prompts,n_prompts,sc_prompts,desc_prompt) #obj["CharacterDesc"],sc_char

        print("\n\n",images,"\n\n")
        obj["images"]=images
        

    return Response(obj=obj)
    
@app.get("/ping")
def ping():
    return {"status": "ok"}
