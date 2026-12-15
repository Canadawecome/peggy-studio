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

## Quét podcast và đối chiếu YouTube

Cài các thư viện bằng `python -m pip install -U -r requirements.txt`. Chạy
`python scan.py` để kiểm tra tối đa 10 tập gần đây mỗi kênh trong danh sách
7 kênh ở đầu file. Công cụ giữ video H.264 công khai từ 1080p, dài hơn
30 phút. Mỗi tập có hai truy vấn YouTube, mỗi truy vấn lấy tối đa 15 kết quả.

```sh
python scan.py --show https://open.spotify.com/show/1PyphXayU14C9VmJfdIt9M --limit 5
python scan.py --refresh
python scan.py --daily
python scan.py --download 5oZgmAwoPSSsKyChhE6lGP
```

- Lặp lại `--show` để quét thêm kênh. Số tập phụ thuộc vào trang Spotify công khai.
- `episodes.json` lưu theo mã tập để tránh trùng. `episodes.xlsx` được tạo lại sau mỗi lượt.
  Dùng `--output ten.json` để lưu danh sách riêng. Đừng sửa trực tiếp bản Excel nếu cần giữ ghi chú.
- `--daily` chạy lại sau mỗi 24 giờ khi chương trình đang mở. Nhấn Ctrl+C để dừng.
  Mặc định chỉ kiểm tra tập mới và thử lại những tập thiếu kết quả.
  Thêm `--refresh` để kiểm tra lại cả các tập đã lưu trong phạm vi quét.
- `--download` nhận một hoặc nhiều mã tập đã quét ở cuối link Spotify.
  Mỗi tập được lưu thành MP4 kèm phụ đề nếu có. Không tự tải trong khi quét.
- Kết quả nằm trên máy. Lệnh này không yêu cầu quyền truy cập Google Drive.

### Cách đọc kết quả

Công cụ đếm video duy nhất và so khớp từ trong tiêu đề cùng thời lượng.
“Có thể đủ tập” cần trùng ít nhất 70% từ khóa và thời lượng trong khoảng
89–112% bản Spotify. “Có thể là clip” dành cho video ngắn hơn 55% với
ít nhất 65% từ khóa trùng nhau. “Cần đối chiếu” là các kết quả gần giống.
“Thiếu kết quả” xuất hiện khi tìm kiếm lỗi hoặc có dưới 5 kết quả mà
không tìm thấy ứng viên. “Chưa thấy bản đủ” chỉ áp dụng trong mẫu đã tìm.
Kiểm tra link YouTube trước khi kết luận vì bản đăng lại có thể đổi tên
hoặc chỉ có âm thanh.
