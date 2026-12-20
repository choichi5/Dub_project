# Anime AI Korean Dubbing Pipeline (`Dub_project`)

일본 애니메이션 원본 성우의 **음색 · 인토네이션 · 감정**을 최대한 유지하면서, 공식 한국어 자막으로 **한국어 더빙 영상 및 믹싱용 스템(BGM+SFX / 한국어더빙 / 유지된 일본보컬)**을 자동 생성하는 파이프라인입니다.

> 첫 번째 실전 적용: **기동신세기 건담 X (After War Gundam X) EP01**  
> 자세한 작업 로그와 트러블슈팅은 [process.md](process.md)를 참고하세요.

---

## 주요 기능

1. **다운로드 (`src/download/`)**
   - `yt-dlp` + `FFmpeg`로 영상(`.mp4`)과 공식 한국어 자막(`.ko.srt`)을 `Original/EPXX/{video,subtitle}/` 구조로 저장
2. **자막 파싱 (`src/subtitle/`)**
   - SRT 타임코드 파싱, 특수기호/줄바꿈 정리, OP/ED 및 비언어 태그 자동 분류 (`lines.json`)
3. **보컬 분리 · 전사 · 자동 화자 군집화 (`src/separate/`)**
   - `Demucs (htdemucs)`로 보컬 / BGM+SFX 분리
   - `Whisper`로 대사별 일본어 원문 자동 추출 (`refs_ja.json`)
   - `CAM++ ONNX` (`kaldi.fbank`)로 **수동 이름 매핑 없이 에피소드 간 공유 가능한 화자 ID (`spk_01`, `spk_02`, …)** 자동 군집화
4. **GPT-SoVITS v2 자동 파인튜닝 & 합성 (`src/tts/`)**
   - 누적 클린 대사 **30초 이상**인 화자(`spk_XX`)에 자동 Few-shot 파인튜닝 실행
   - 추론 시 **파인튜닝된 `spk_XX` 가중치**로 음색을 고정하되, **각 대사별 원본 일본어 보컬 + Whisper 일본어 원문**을 실시간 레퍼런스로 전달해 억양·감정 반영
   - 30초 미만 단역은 베이스 모델 제로샷으로 자동 폴백
5. **싱크 조정 및 스템 믹싱 (`src/mix/`)**
   - 피치 유지 최대 `1.25x` 배속(`atempo`) 압축, 초과 시 다음 대사 전 여백 활용
   - OP/ED 및 자막 없는 기합·비명·숨소리는 일본 원본 보컬 유지
   - 최종 `.mp4` + 후반 작업(SoundCraft / FilmCraft 등)용 스템 3종 출력

---

## 디렉터리 구조

```text
C:\Dub\
├── .venv\                       # 공용 GPU 가상환경 (PyTorch CUDA 12.8 + Demucs + Whisper)
├── _engines\
│   └── GPT-SoVITS\              # 전용 venv 포함 GPT-SoVITS v2 엔진
└── <AnimeProject>\
    ├── Original\EPXX\{video, subtitle, work}\
    ├── Dub\EPXX\{samples, final}\
    ├── models\speakers\spk_XX\  # centroid.npy, dataset/, weights/, best_ref.wav
    └── src\{download, subtitle, separate, tts, mix}\
```

## 다른 애니메이션에 적용하는 방법

```bash
# 1. 영상 + 한국어 자막 다운로드
python src/download/download_episode.py --url "<YOUTUBE_URL>" --output-dir Original/EP01 --prefix MyAnime_EP01

# 2. 자막 파싱
python src/subtitle/parse_srt.py --srt Original/EP01/subtitle/MyAnime_EP01.ko.srt --out Original/EP01/work/lines.json

# 3. 보컬/BGM 분리 (RTX 5060 기준 24분 약 34초)
python src/separate/separate_vocals.py --video Original/EP01/video/MyAnime_EP01.mp4 --work-dir Original/EP01/work --tag full

# 4. 대사별 클립 슬라이싱 → Whisper 전사 → CAM++ 자동 화자 군집화
python src/separate/slice_refs.py --vocals Original/EP01/work/full/demucs/htdemucs/original_audio/vocals.wav --lines Original/EP01/work/lines.json --out-dir Original/EP01/work/full/refs
python src/separate/transcribe_refs.py --refs-dir Original/EP01/work/full/refs --out Original/EP01/work/full/refs_ja.json
python src/separate/cluster_speakers.py --episode EP01 --refs-dir Original/EP01/work/full/refs --transcripts Original/EP01/work/full/refs_ja.json --lines Original/EP01/work/lines.json --train-threshold-sec 30.0

# 5. 30초 이상 화자 자동 파인튜닝 (GPT-SoVITS 전용 venv 사용)
C:\Dub\_engines\GPT-SoVITS\.venv\Scripts\python.exe src/tts/train_gptsovits.py --speakers spk_01 spk_02 ...

# 6. 전체 한국어 더빙 합성 + 최종 MP4 및 스템 믹싱
C:\Dub\_engines\GPT-SoVITS\.venv\Scripts\python.exe src/tts/synthesize_episode_gsv.py --lines Original/EP01/work/lines.json --refs-dir Original/EP01/work/full/refs --transcripts Original/EP01/work/full/refs_ja.json --speakers-index models/speakers/speakers_index.json --out-dir Original/EP01/work/full/tts_gsv
python src/mix/mix_dub.py --video Original/EP01/video/MyAnime_EP01.mp4 --bgm Original/EP01/work/full/demucs/htdemucs/original_audio/no_vocals.wav --jp-vocals Original/EP01/work/full/demucs/htdemucs/original_audio/vocals.wav --lines Original/EP01/work/lines.json --tts-dir Original/EP01/work/full/tts_gsv --out-dir Dub/EP01/final --prefix MyAnime_EP01_Dub
```
