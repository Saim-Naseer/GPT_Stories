from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
import os
from dotenv import load_dotenv
import re, json, os, uuid, datetime
import threading
import queue
import time
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
import boto3
from io import BytesIO
from sentence_transformers import SentenceTransformer

load_dotenv()

client = genai.Client(api_key=os.getenv('GENAI_API_KEY'))

# DO Spaces client
do_key      = os.getenv("DO_SPACES_KEY")
do_secret   = os.getenv("DO_SPACES_SECRET")
do_endpoint = os.getenv("DO_SPACES_ENDPOINT")     # e.g. "https://nyc3.digitaloceanspaces.com"
do_region   = os.getenv("DO_SPACES_REGION")       # e.g. "nyc3"
do_bucket   = os.getenv("DO_SPACES_BUCKET")       # your bucket name
do_base_url = os.getenv("DO_SPACES_URL")          # e.g. "https://<bucket>.nyc3.digitaloceanspaces.com"

session = boto3.session.Session()
spaces = session.client(
    "s3",
    region_name=do_region,
    endpoint_url=do_endpoint,
    aws_access_key_id=do_key,
    aws_secret_access_key=do_secret,
)

qdrant = QdrantClient(
    url=os.getenv("QDRANT_URL", "http://localhost:6333"),
    api_key=os.getenv("QDRANT_API_KEY", None)
)
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "stories")
embedder = SentenceTransformer(os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"))

# Ensure collection exists (do not recreate to avoid overwriting)
existing = [col.name for col in qdrant.get_collections().collections]
if COLLECTION_NAME not in [c.name for c in qdrant.get_collections().collections]:
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "embeddings": qmodels.VectorParams(
                size=embedder.get_sentence_embedding_dimension(),
                distance=qmodels.Distance.COSINE
            )
        }
    )

def upload_image_to_spaces(img, destination_path: str) -> str:
    """
    Uploads a PIL.Image to DO Spaces under `destination_path`
    and returns its public URL.
    """
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    spaces.put_object(
        Bucket=do_bucket,
        Key=destination_path,
        Body=buf,
        ContentType="image/png",
        ACL="public-read"          # make it publicly readable
    )
    # Compose and return the public URL
    return f"{do_base_url}/{destination_path}"

def gen_and_add(image_urls, images, pos_prompts, neg_prompts):
    for img, pos, neg in zip(images, pos_prompts, neg_prompts):
            # 4a) Upload
            img_name  = f"{uuid.uuid4().hex}.png"
            dest_path = f"images/{uuid.uuid4().hex}/{img_name}"
            # url       = upload_image_to_gcs(img, dest_path)
            url       = upload_image_to_spaces(img, dest_path)

            # 4b) Embed your prompt pair (or include url if you want)
            text_to_embed = pos + " " + neg
            vector = embedder.encode(text_to_embed).tolist()

            # 4c) Upsert one point per image
            point_id = str(uuid.uuid4())
            qdrant.upsert(
                collection_name=COLLECTION_NAME,   # maybe now "images"
                points=[
                    qmodels.PointStruct(
                        id=point_id,
                        vector={"embeddings": vector},
                        payload={
                            "pos_prompt": pos,
                            "neg_prompt": neg,
                            "url": url
                        }
                    )
                ]
            )

            # 4d) Collect URL for response
            image_urls.append(url)

def gen_image(contents, queue, model: str = "gemini-2.0-flash-preview-image-generation"):
    resp = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=['TEXT', 'IMAGE']
        )
    )
    # pull the first image bytes
    data = next(
        (part.inline_data.data for part in resp.candidates[0].content.parts
            if part.inline_data is not None),
        None
    )
    if data is None:
        raise RuntimeError(f"No image returned")
    
    queue.put(Image.open(BytesIO(data)))



def batch_generate(
    prompts: list[str],
    neg_prompts: list[str],
    sc_char: list[list[str]],
    char_desc: list[dict],
    model: str = "gemini-2.0-flash-preview-image-generation"
) -> list[Image.Image]:
    """
    Generate a batch of images with Gemini 2.0, combining positive and negative prompts.

    Args:
        prompts: List of positive prompt strings.
        neg_prompts: List of negative prompt strings.
        sc_char:   For each prompt, a list of of lists of string containing the names of the characters in each scene
        char_desc: List of character descriptions, each a dict with 'name' and 'description'.
        model:     The Gemini image-generation model to use.

    Returns:
        List of PIL.Image objects.
    """

    # 1) Build a map of unique character images
    ch_list = {ch["name"]: ch["description"] 
               for ch in char_desc}

    ch_images: dict[str, Image.Image] = {}
    threads1=[]
    q1 = queue.Queue()
    for _, desc in ch_list.items():
        # always white background
        text = f"{desc} The background of the images needs to be white. also the style should be Semi-realistic(cartoonish) illustrated storybook style, soft dimensional shading"
        content=[text]

        t=threading.Thread(target=gen_image,args=(content,q1,model))
        threads1.append(t)
        t.start()
        time.sleep(1)

    for t,(name,_) in zip(threads1, ch_list.items()):
        t.join()
        ch_images[name] = q1.get()




    # 2) Generate scene images
    images: list[Image.Image] = []
    threads2=[]
    q2 = queue.Queue()
    for idx, (pos, neg, scene_chars) in enumerate(zip(prompts, neg_prompts, sc_char), start=1):
        # build contents: first the reference images, then the positive+negative prompt
        contents: list = []

        # embed each character reference image
        for c in scene_chars:
            img = ch_images[c]
            contents.append(img)

        # then the text prompt
        prompt_text = (
            f"Create a detailed 512x512 (Semi-realistic(cartoonish) illustrated storybook style, soft dimensional shading) image for Scene {idx}: {pos}. "
            f"for the characters, take reference from their images provided and try to use the same characters just in different poses and in different backgrounds and situations"
            f"Avoid depicting: {neg}."
        )
        contents.append(prompt_text)

        t=threading.Thread(target=gen_image,args=(contents,q2,model))
        threads2.append(t)
        t.start()
        time.sleep(1)

    for t in threads2:
        t.join()
        images.append(q2.get())

    image_urls=[]

    gen_and_add(image_urls,images,prompts,neg_prompts)

    return image_urls
