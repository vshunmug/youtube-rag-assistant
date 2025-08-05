
from utils import download_playlist_videos, fetch_transcripts, build_vector_store

PLAYLIST_URL = "https://www.youtube.com/playlist?list=YOUR_ID"

if __name__ == "__main__":
    video_data = download_playlist_videos(PLAYLIST_URL, save_dir="data/youtube_videos")
    transcript_data = fetch_transcripts(video_data)
    build_vector_store(transcript_data, output_dir="index/faiss_kb_index")
