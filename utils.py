
import os
from pytube import Playlist, YouTube
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.embeddings import OpenAIEmbeddings

def download_playlist_videos(playlist_url, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    pl = Playlist(playlist_url)
    video_data = []
    for url in pl.video_urls:
        yt = YouTube(url)
        title = yt.title.replace('/', '_')
        yt.streams.filter(file_extension='mp4').get_highest_resolution().download(save_dir, filename=f"{title}.mp4")
        video_data.append({"title": title, "video_id": yt.video_id})
    return video_data

def fetch_transcripts(video_data):
    docs = []
    for video in video_data:
        try:
            transcript = YouTubeTranscriptApi.get_transcript(video["video_id"])
            full_text = " ".join([t["text"] for t in transcript])
            docs.append({"title": video["title"], "transcript": full_text})
        except:
            continue
    return docs

def build_vector_store(transcript_docs, output_dir):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    documents = []
    for doc in transcript_docs:
        chunks = text_splitter.split_text(doc["transcript"])
        for chunk in chunks:
            documents.append(Document(page_content=chunk, metadata={"title": doc["title"]}))
    embeddings = OpenAIEmbeddings()
    db = FAISS.from_documents(documents, embeddings)
    db.save_local(output_dir)
