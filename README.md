# Peggy Studio

Dựng video dọc hoặc ngang từ tệp SDR có sẵn. Studio phục hồi chi tiết bằng SPAN 2×,
theo dõi vùng mắt bằng YuNet, chỉnh màu và đẩy máy nhẹ theo câu nhấn. Phụ đề
Peggy được vẽ theo từng từ sau bước đổi kích thước, có bóng, ánh màu và viền sáng.

Dự án tách từ [spotify-podcast-video](https://github.com/Canadawecome/spotify-podcast-video/tree/3139673b1e17a3520eb463e883d99f6e5557e176).
Các lệnh tải và quét cũ vẫn hoạt động độc lập. Dùng `studio.py` cho bước dựng mới.

## Dựng thử trên Windows

Cài Python 3.12 và FFmpeg trong PATH. Chạy trong PowerShell với tệp video sạch
chưa có chữ. Mỗi lần xuất cần một tên MP4 mới.

```powershell
git clone https://github.com/Canadawecome/peggy-studio.git
cd peggy-studio
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-studio.txt
.\.venv\Scripts\python.exe studio.py clip.mp4 --size 1080p --duration 8 --no-ai -o preview.mp4
```

Lệnh trên thử nhanh màu, chuyển động và chữ. Nếu có `clip.srt`, Studio dùng nội dung
đó. Nếu thiếu, faster-whisper tự chép lời. Lần đầu có thể cần tải mô hình giọng nói.
Thêm `--timing srt` để ước lượng nhịp từ SRT và bỏ qua nhận giọng.

### Xuất 4K

```powershell
.\.venv\Scripts\python.exe studio.py clip.mp4 --size 4k --srt clip.srt -o final.mp4
```

Nếu chưa có SRT, bỏ `--srt clip.srt`. Studio lưu `final.mp4` cùng `final.json`.
Tệp JSON chứa lời thoại, mốc từng từ, hiệu ứng, màu và thông tin lần dựng.
Chỉnh `cues` trong bản sao rồi dùng `--plan` để dựng lại trên cùng video.
Các mốc trong JSON tính từ đầu nguồn. JSON của bản xem thử chỉ có lời của đoạn đã chọn.

| Tùy chọn | Khi nào dùng |
|---|---|
| `--size 4k` | Mặc định cạnh dài 3840 px. Khung 9∶16 ra 2160 × 3840, khung 16∶9 ra 3840 × 2160. |
| `--size 1080p` hoặc `--size source` | Xuất cạnh dài 1920 px hoặc giữ kích thước nguồn. |
| `--start 10 --duration 5` | Xem thử 5 giây bắt đầu tại giây 10. |
| `--no-subs` | Chỉ xử lý hình và giữ tiếng. Không có nhịp chữ để kích hoạt zoom. |
| `--no-ai` | Bỏ SPAN và YuNet. Phần chép lời vẫn chạy nếu cần. |
| `--max-zoom 1` | Giữ nguyên bố cục. Mặc định zoom tối đa 1,09× theo các hiệu ứng chữ. |
| `--font "fonts/Bestoom Bold.otf"` | Dùng phông cục bộ mà bạn có quyền sử dụng. |
| `--tile 256` | Giảm kích thước mỗi vùng SPAN khi thiếu bộ nhớ. |
| `--plan final.json` | Dùng lại phụ đề đã kiểm tra thay cho nhận giọng. |

### Tăng tốc SPAN trên Windows

CPU có thể mất nhiều giây mỗi khung 4K. Dùng môi trường DirectML riêng
để tránh cài hai gói ONNX Runtime trùng nhau. Ví dụ dưới dùng SRT có sẵn.

```powershell
python -m venv .venv-dml
.\.venv-dml\Scripts\python.exe -m pip install -r requirements-studio-dml.txt
.\.venv-dml\Scripts\python.exe studio.py clip.mp4 --provider dml --timing srt --srt clip.srt --duration 5 -o gpu-test.mp4
```

Môi trường DirectML nhận cả `--plan final.json` thay cho `--timing srt --srt clip.srt`.
Khi cần chép lời tự động cho cả video, chạy bản đầu bằng môi trường chính
với `--no-ai --size source` rồi chuyển JSON sang lần dựng GPU. Chạy trên video gốc
để tránh chồng phụ đề. Mã hóa hình dùng libx264. Bản đầy đủ sao chép âm thanh tương
thích MP4, bản cắt ngắn mã hóa lại thành AAC.

### Mô hình và giới hạn

Studio chỉ tải trọng số khi cần, kiểm SHA-256 và lưu ở `~/.cache/peggy-studio`.
Chạy `python studio_models.py` trong môi trường đã cài để tải trước hai mô hình hình ảnh.

- [2xLiveActionV1 SPAN của jcj83429](https://github.com/jcj83429/upscaling/tree/main/2xLiveActionV1_SPAN) phục hồi độ sáng chi tiết. Màu lấy từ nguồn.
- [YuNet của OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) xác định vùng mắt. Khi phát hiện nhiều mặt hoặc đường chia màn hình, Studio hạn chế zoom.

Video giữ tỉ lệ nguồn, nhịp hình và thứ tự cảnh. Hãy xử lý xoay và chuyển HDR
sang SDR trước khi chạy. Nguồn có cạnh dài trên 1920 px dùng chi tiết sẵn có,
bỏ qua SPAN. Chi tiết do AI ước lượng có thể thay đổi khi tóc, râu hoặc mắt chuyển
động. Lệnh này tự chọn nhịp từ phụ đề, không chứa mốc dựng tay hay video mẫu riêng.

Kiểm thử bằng `python -m unittest discover -s tests -v` trong môi trường chính.

## Spotify downloader

Save a public Spotify video podcast as an MP4 with Python and FFmpeg.
The script selects the highest-resolution H.264 video and highest-bitrate
AAC audio available, then merges them without re-encoding.

## Quick start

Install Python 3.10+ and FFmpeg. Check that `ffmpeg -version` works in your terminal.

```sh
git clone https://github.com/Canadawecome/peggy-studio.git
cd peggy-studio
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

## Peggy · chia cụm và căn từng từ tự động

Dùng `--sub-style peggy` để chia lời thoại thành cụm ngắn, hiện từng từ theo
tiếng nói và tự chọn màu, hiệu ứng, một dòng hoặc hai dòng. Công cụ chạy cục bộ
trên CPU. Cần Python 3.10 trở lên, FFmpeg và các thư viện tùy chọn sau.

```sh
python -m pip install -r requirements.txt -r requirements-peggy.txt
python style_subs.py episode.mp4 --sub-style peggy --duration 20 -o preview.mp4
```

Thay `episode.mp4` bằng video sạch. Nếu đã có chữ gắn vào hình, hãy dùng bản
trước khi thêm chữ. Lần nhận giọng đầu tiên có thể tải mô hình Whisper Base
từ Hugging Face. Video và tiếng nói được xử lý trên máy. Không cần khóa API.

**Tải kèm phụ đề động hoặc xử lý video có sẵn**

```sh
python download.py "https://open.spotify.com/episode/5oZgmAwoPSSsKyChhE6lGP" -o episode.mp4 --sub-style peggy
python scan.py --download 5oZgmAwoPSSsKyChhE6lGP --sub-style peggy
python style_subs.py episode.mp4 --srt episode.en-us.srt --sub-style peggy --speech-lang en --sub-model small -o take2.mp4
```

- Lệnh tải giữ MP4 và SRT gốc. Lệnh hàng loạt dùng mã tập có trong
  `episodes.json`. Khi không có bản Spotify và bạn không bắt buộc
  `--sub-lang`, Peggy có thể tự chép lời từ âm thanh.
- Lệnh cục bộ tìm tệp `episode.srt` cạnh `episode.mp4`. Dùng `--srt` để chọn
  tệp khác. Bỏ `--duration` để dựng đến hết tập. Khi cắt thử bằng `--start`
  và `--duration`, SRT vẫn tính theo giây trên video gốc.
- `--sub-lang` chọn ngôn ngữ **bản SRT của Spotify**. `--speech-lang` chỉ
  ngôn ngữ **người nói** như `en` hoặc `vi`. Mặc định Whisper tự nhận diện.
  Công cụ không dịch. Với SRT đã dịch, nên chọn `--sub-timing srt`.

| Chế độ căn nhịp | Cách chạy |
| --- | --- |
| `--sub-timing auto` (mặc định) | Dùng Whisper để lấy mốc từng từ. Giữ cách viết trong SRT khi có. Nếu không nhận giọng được, dùng mốc ước lượng từ SRT và báo kết quả. |
| `--sub-timing speech` | Yêu cầu nhận giọng thành công. Khi có SRT, phải khớp ít nhất một từ. Những từ chưa khớp vẫn được đánh dấu ước lượng. |
| `--sub-timing srt` | Chỉ dùng thời gian trong SRT, chia theo độ dài từ và dấu câu. Không tải mô hình. Chỉ cần `requirements-subs.txt` cho lệnh cục bộ. |

**Màu và chuyển động.** Bộ chia xét khoảng nghỉ, dấu câu, tốc độ nói và
độ dài dòng. Quy tắc Anh và Việt nhận biết một số câu hỏi, phủ định,
câu cảm thán, ý đối lập và cụm lặp lại. Ví dụ, hai vế đối lập có thể nằm
trên hai dòng khác màu. Có bốn hiệu ứng gồm chữ trượt nhẹ, quét sáng,
nhấn mạnh và viền sáng có tia. Từ khóa có thể gây nhầm khi nói mỉa hoặc
dùng tên riêng. Nên xem thử đoạn có nhiều người nói cùng lúc.

**Phông và vị trí.** Dùng `--sub-font "path/to/font.otf"` hoặc đặt bản
Bestoom Bold bạn có quyền sử dụng tại `fonts/Bestoom Bold.otf` cạnh script.
Kho không kèm phông. Nếu thiếu, chương trình dùng phông đậm trên hệ thống.
Mặc định tâm phụ đề ở 58% chiều cao khung, điều chỉnh bằng `--sub-y 0.62`.

**Đầu ra.** Với `episode.mp4`, bạn nhận `episode.peggy.mp4` và
`episode.peggy.json`. Khi dùng `-o take2.mp4`, tên tệp kèm là `take2.json`.
Tệp JSON chứa lời thoại, các mốc theo giây nguồn, màu, lý do chọn hiệu ứng,
vị trí và số từ theo từng loại mốc. `speech` là lời do Whisper nhận dạng,
`aligned` là từ trong SRT khớp với tiếng nói, `estimated` là mốc nội suy.
Mô hình có thể bỏ sót từ hoặc nghe nhầm tên. Công cụ kiểm tra lại một số
khoảng trống dài còn giọng nói. Giữ tệp JSON riêng nếu lời thoại nhạy cảm.

## Zyphx · phụ đề động

Để thử nhanh trên một video đã có sẵn, đặt `episode.mp4` và `episode.srt`
cùng thư mục với công cụ. Dùng Python 3.10 trở lên và FFmpeg trên PATH.
Cài thêm thư viện dựng chữ một lần, rồi xuất thử 10 giây.

```sh
python -m pip install -r requirements-subs.txt
python style_subs.py episode.mp4 --duration 10 --sub-style zyphx-gold -o preview.mp4
```

| `--sub-style` | Hiệu ứng | Tệp xuất mặc định |
| --- | --- | --- |
| `zyphx` | Lời thoại trắng đậm, hai lớp bóng và quầng sáng nhẹ | `episode.zyphx.mp4` |
| `zyphx-gold` | In hoa, từ cuối cụm chuyển từ trắng sang vàng kèm tia sáng | `episode.zyphx-gold.mp4` |
| `zyphx-title` | Chữ lớn ở gần giữa khung hình | `episode.zyphx-title.mp4` |

**Tải và dựng trong một lệnh** sau khi cài cả `requirements.txt` và
`requirements-subs.txt`. Thay đường dẫn hoặc mã tập bằng lựa chọn của bạn.

```sh
python download.py "https://open.spotify.com/episode/5oZgmAwoPSSsKyChhE6lGP" -o episode.mp4 --sub-style zyphx
python scan.py --download 5oZgmAwoPSSsKyChhE6lGP --sub-style zyphx-gold
```

Lệnh quét cần mã tập có trong `episodes.json`. Khi có nhiều ngôn ngữ, công
cụ ưu tiên `en`, rồi `en-US`, rồi đến bản SRT có nội dung tiếp theo trong
danh sách Spotify. Để chỉ dùng một ngôn ngữ, thêm `--sub-lang vi` hoặc mã
có sẵn của tập. Khi thiếu phụ đề, ba kiểu Zyphx báo lỗi và giữ video vừa tải.
Không kết hợp `--sub-style` với `--subs-only` hay `--no-subs`.

**Dựng lại từ SRT** bằng `style_subs.py` để đổi kiểu mà không tải lại phim.
Truyền `--srt` nếu tên phụ đề khác tên video. `--start` và `--duration`
tính bằng giây trên video gốc. Bỏ hai tùy chọn này để dựng trọn tập.

```sh
python style_subs.py episode.mp4 --srt episode.en-us.srt --start 60 --duration 12 --sub-style zyphx-gold --sub-y 0.72 -o sample.mp4
```

- `--sub-y` đặt tâm chữ tính từ mép trên theo tỉ lệ 0.05–0.95.
  `--sub-font "path/to/font.ttf"` chọn phông TTF hoặc OTF bạn có quyền dùng.
  Mặc định chương trình chọn phông đậm trên máy. Với Linux có thể cài DejaVu Sans.
- `zyphx_titles.py` tách riêng bộ dựng chữ của Zyphx Studio V4. Từng từ hiện
  dần tại vị trí đã tính sẵn. Khi SRT chỉ có mốc theo câu, chương trình ước
  lượng thời điểm của từng cụm ngắn theo độ dài và dấu câu. Để canh chính
  xác, hãy cung cấp một mốc SRT riêng cho từng cụm. Không tự dịch hoặc tạo
  lời thoại khi thiếu SRT.
- Bản có chữ là MP4 H.264 mới, cần thời gian mã hóa và dung lượng trống.
  Dùng video SDR có kích thước chẵn. Khi dựng trọn tập, âm thanh AAC được
  sao chép nguyên luồng. Bản xem thử cắt theo thời gian sẽ mã hóa lại âm thanh.
  Các tệp đầu vào được giữ nguyên. Không cần After Effects hay Topaz.
- Không truyền `--sub-style` vào lệnh tải thì cách lưu MP4 và SRT vẫn như cũ.
  Kiểm thử ngoại tuyến sau khi cài đủ thư viện bằng
  `python -m unittest discover -s tests -v`.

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
