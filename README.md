# spotify-podcast-video

Save a public Spotify video podcast as an MP4 with Python and FFmpeg.
The script selects the highest-resolution H.264 video and highest-bitrate
AAC audio available, then merges them without re-encoding.

## Quick start

Install Python 3.10+ and FFmpeg. Check that `ffmpeg -version` works in your terminal.

```sh
git clone https://github.com/Canadawecome/spotify-podcast-video.git
cd spotify-podcast-video
python -m pip install -r requirements.txt
python download.py "https://open.spotify.com/episode/5oZgmAwoPSSsKyChhE6lGP" -o episode.mp4
```

Replace the URL with your episode link. Omit `-o` to save as `<episode-id>.mp4`
in the current directory. Existing files are preserved. Use `-j 4` to reduce
concurrent requests from the default of 8. Allow about twice the final file
size in free space during remuxing.

## Hướng dẫn nhanh

Cài Python 3.10 trở lên và FFmpeg, sau đó chạy các lệnh ở trên.
Thay đường dẫn mẫu bằng link tập podcast bạn muốn tải. Dùng
`-o "ten video.mp4"` để đặt tên tệp. Nếu tên đã tồn tại, hãy chọn tên khác.

Công cụ chỉ tải video công khai, không mã hóa. Không cần đăng nhập hay cookie.
Nếu Spotify chỉ cung cấp bản xem trước, yêu cầu đăng nhập hoặc giới hạn khu vực,
công cụ có thể dừng mà không tạo tệp.

## Scope

This unofficial tool uses the public Spotify embed player. Its data format
can change. Only single-part, unencrypted video episodes with compatible
streams are supported. No login, cookies, DRM removal or region switching.
Use only for content you have permission to download.

## Subtitles / Phụ đề

By default, the downloader also saves available Spotify captions as UTF-8 SRT.
A single track uses the video basename, e.g. `episode.srt`. Multiple tracks
use language suffixes such as `episode.en-us.srt`. Existing files are kept.
A missing subtitle track does not prevent the video download.

```sh
python download.py "https://open.spotify.com/episode/5oZgmAwoPSSsKyChhE6lGP" -o episode.mp4 --subs-only
```

Mặc định, script tải cả video và phụ đề có sẵn trên Spotify. Để chỉ tải
phụ đề, dùng `--subs-only` và truyền đường dẫn video vào `-o` như ví dụ trên.
Dùng `--no-subs` để chỉ tải video. Công cụ giữ ngôn ngữ gốc, không tự dịch.
Nếu không có phụ đề, chế độ `--subs-only` trả về mã lỗi 1.
