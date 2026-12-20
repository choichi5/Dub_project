# After War Gundam X — 한국어 보이스 클로닝 더빙 `process.md`

> 최종 업데이트: `2026-12-20 20:58 KST`  
> 이 문서는 작업 과정, 기술 스택, 트러블슈팅, 현재 진행 과제를 기록하며 작업 단계마다 자동으로 업데이트됩니다.

---

## 1. 프로젝트 목표 및 확정 설계 결정

- **목표:** *기동신세기 건담 X* 일본 원본 성우의 **목소리(음색) · 인토네이션 · 감정**을 최대한 보존한 한국어 더빙 제작 (1화 데모 검증 후 확장)
- **원본 소스:** YouTube 재생목록 `PLJV1h9xQ7Hx_RmW7By87bGVXlUSSd3Kgo` (전 39화, 공식 한국어 자막 지원)
- **확정 파이프라인 결정 (`/grill-me` 합의):**
  - **엔진 확정:** **GPT-SoVITS** (Windows + RTX 5060 8GB VRAM에서 캐릭터당 1~5분 클린 대사 Few-shot 파인튜닝 최적화). CosyVoice 3는 공식 학습이 Linux `nccl`/대용량 VRAM 기준이라 제외.
  - **화자 라벨링 / 학습 전략 (`/grill-me` 2차 확정):**
  - **완전 자동 화자 군집화:** 이름 수동 매핑 없이 화자 임베딩으로 `spk_01`, `spk_02`... 자동 ID 부여
  - **에피소드 간 공유 저장소:** `GundamX/models/speakers/spk_XX/` (`centroid.npy`, `dataset/`, `weights/`, `best_ref.wav`) + `speakers_index.json`으로 다음 에피소드에서도 동일 화자 자동 매칭·재사용
  - **자동 파인튜닝 기준:** 누적 클린 대사 **30초 이상**인 모든 화자(`spk_XX`)에 GPT-SoVITS Few-shot 파인튜닝 자동 실행 (30초 미만 단역은 제로샷)
  - **추론 시 감정/억양 반영:** 파인튜닝된 `spk_XX` 가중치로 음색을 고정하되, 각 대사마다 **해당 일본어 원본 보컬 + Whisper 일본어 원문**을 실시간 레퍼런스로 전달
- **레퍼런스 방식:** 대사별 원본 일본어 보컬을 그대로 레퍼런스로 사용 (대사별 감정/톤 실시간 반영)
  - **대사 텍스트:** YouTube 공식 `ko` 자막 그대로 사용 (특수기호·줄바꿈만 정리)
  - **OP/ED · 비언어 보컬:** OP/ED 노래 유지, 자막 없는 기합·비명·숨소리는 일본 원본 보컬 유지
  - **싱크 정책:** 피치 유지 최대 `1.25x` 배속 압축, 초과 시 다음 대사 전 여백 활용
  - **산출물 (`Dub/`):** 최종 믹싱 영상(`.mp4`) + 스템(`BGM+SFX.wav`, `한국어더빙.wav`, `유지된_일본보컬.wav`) — **SoundCraft / FilmCraft** 후반 작업 연동

---

## 2. 디렉터리 구조

```text
C:\Dub\
├── .venv\                       # 공용 GPU 가상환경 (다른 작품 더빙에도 재사용)
├── _engines\                    # 공용 TTS 엔진
│   ├── CosyVoice\               # FunAudioLLM/CosyVoice + pretrained_models/Fun-CosyVoice3-0.5B
│   └── GPT-SoVITS\              # RVC-Boss/GPT-SoVITS (별도 venv 분리 설치 예정)
└── GundamX\
    ├── process.md               # 본 작업 로그
    ├── Original\
    │   ├── downloaded.txt       # 전편 다운로드 중복 방지/이어받기 기록
    │   └── EP01 ~ EP39\
    │       ├── video\           # GundamX_EPXX.mp4
    │       ├── subtitle\        # GundamX_EPXX.ko.srt
    │       └── work\            # lines.json, sample/(audio, demucs stems, refs, refs_ja.json, tts_*)
    ├── Dub\
    │   └── EP01\
    │       ├── samples\
    │       │   └── gptsovits\       # GPT-SoVITS 비교 샘플 / 파인튜닝 테스트 [준비 중]
    │       └── final\           # 최종 1화 전체 더빙 출력 예정
    ├── models\
    │   └── speakers\
    │       ├── speakers_index.json   # spk_XX 메타데이터(누적 초, 학습 여부, 가중치 경로)
    │       └── spk_XX\               # centroid.npy, dataset/, weights/, best_ref.wav
    └── src\
        ├── download\            # download_episode.py, download_playlist.py
        ├── subtitle\            # parse_srt.py
        ├── separate\            # separate_vocals.py, slice_refs.py, transcribe_refs.py
        ├── tts\                 # run_cosyvoice3.py, run_gptsovits.py
        └── mix\                 # mix_dub.py
```

---

## 3. 현재 사용 기술 스택

| 영역 | 도구 / 라이브러리 | 비고 |
|---|---|---|
| OS / GPU | Windows 11 / NVIDIA GeForce RTX 5060 Laptop (8GB VRAM) | Driver 591.44, CUDA 13.1 |
| Python / 딥러닝 | Python 3.12.10 (`C:\Dub\.venv`), `torch 2.11.0+cu128`, `torchaudio 2.11.0+cu128` | Blackwell (`sm_120`) GPU 가속 확인 |
| 다운로드 / 영상 | `yt-dlp`, `FFmpeg 9.1` (WinGet) | 공식 `ko` SRT + MP4 다운로드, `atempo` 피치 유지 배속 |
| 보컬 분리 | `Demucs 4.1.0` (`htdemucs`, `--two-stems vocals`) | 52초 클립 GPU 분리 약 **4초** |
| 일본어 STT (프롬프트용) | `openai-whisper` (`small`, CUDA fp16) | 대사별 일본어 원문 자동 추출 (`refs_ja.json`) |
| TTS #1 (설치 완료) | `Fun-CosyVoice3-0.5B-2512` (HuggingFace) | 크로스링구얼/제로샷 한국어 보이스 클로닝 |
| TTS #2 (설치 예정) | `GPT-SoVITS` (`api_v2.py`) | `numpy<2.0`, `transformers<5` 충돌로 별도 venv 분리 예정 |
| 오디오 처리 | `soundfile 0.14.0`, `numpy 2.5.5`, `librosa 1.0.1` | 스템 분리·RMS 매칭·리미터 |

---

## 4. 작업 진행 이력

1. **초기 환경 점검 및 도구 설치:** `yt-dlp`, `FFmpeg 9.1` 설치 완료.
2. **잘못된 URL 감지 및 정정:** 최초 입력 링크(`T27nRNUzr_8`)가 건담 X가 아닌 다른 영상임을 메타데이터로 확인 후 정식 건담 X 재생목록(`TTnmp3_vAX4`, 1화 24:20, 공식 `ko` 자막)으로 정정.
3. **1화 다운로드 및 자막 분석:** `EP01` MP4 + `ko.srt` 다운로드 완료, 총 **315줄** 파싱(`lines.json`). OP(`02:23`~`03:53`)는 자막이 없어 자동 원본 유지 확인.
4. **공용 가상환경 구축 (`C:\Dub\.venv`):** RTX 5060 CUDA 12.8 가속 검증 완료, `demucs`, `soundfile`, `CosyVoice 3` 의존성 설치 완료.
5. **폴더 구조 개편:** `Original/EPXX/{video, subtitle, work}`, `Dub/EPXX/{samples, final}`, `src/{download, subtitle, separate, tts, mix}` 구조로 정리.
6. **전편 보관용 다운로드:** `EP01`~`EP06` 완료 (총 2.66 GB). 현재 `EP07`~`EP39` 백그라운드 이어받기 진행 중.
7. **1화 테스트 구간(`04:48`~`05:40`, 52초) 분리:** Demucs로 보컬/BGM 분리 및 대사별 일본어 레퍼런스 **16개** 추출 완료.
8. **CosyVoice 3 v1 샘플 생성 완료:** `Dub/EP01/samples/cosyvoice3/`에 MP4 + 3개 스템 생성. 단, 다수 대사에서 길이 폭주·알아듣기 어려운 발음 현상 확인.
9. **CosyVoice 3 v2 개선 작업 착수:** `src/separate/transcribe_refs.py` 작성 + `src/tts/run_cosyvoice3.py`를 `inference_zero_shot` + 길이 검증 자동 재시도(최대 4회)로 업그레이드.

---

## 5. 발생 문제 및 해결 현황

| 문제 | 원인 | 해결 / 상태 |
|---|---|---|
| 최초 YouTube 링크 불일치 | 다른 영상 URL(`T27nRNUzr_8`) 입력 | 메타데이터 사전 검증으로 차단 후 건담 X 공식 링크로 교체 (**해결**) |
| `pip install torch` 후처리 17~20분 정지 | 대용량 CUDA DLL 설치 후 Windows pip 바이트컴파일/후처리 행 | `--no-compile` 옵션으로 설치 및 캐시 재사용 (**해결**) |
| CosyVoice 3 `ModuleNotFoundError` 연쇄 (`modelscope`, `gdown`, `matplotlib`, `pyarrow`, `pyworld`) | Linux 기준 `requirements.txt`를 최소 추론 패키지만 선설치 | 누락 패키지 순차 설치 (`pyworld`는 `pyworld-prebuilt` 사용) (**해결**) |
| `torchaudio.load()` → `ImportError: TorchCodec` | `torchaudio 2.11` 기본 백엔드가 `torchcodec`으로 변경 | `run_cosyvoice3.py`에서 `torchaudio.load`를 `soundfile.read`로 몽키패치 (**해결**) |
| `RuntimeError: mat1/mat2 Float vs BFloat16` | `transformers 5.27`이 `Qwen2`를 `bfloat16`으로 기본 로드 | 모델 로드 직후 `cosyvoice.model.llm.llm.model.float()` 적용 (**해결**) |
| **CosyVoice 3 v1 발음 붕괴 / 길이 폭주** | `inference_cross_lingual`은 일본어 `prompt_text`가 비어 있어 경계/종료 토큰 드리프트 발생 (예: `line_0034` 26.4s vs 4.08s) | **Whisper 일본어 원문 추출 + `inference_zero_shot` 전환 + 길이 검증 자동 재시도** 적용해 **v2 생성 완료** (폭주 대폭 감소: `line_0032` 9.8s→4.36s, `line_0035` 22.4s→2.40s, `line_0039` 21.6s→2.56s, `line_0045` 19.2s→2.36s) (**해결/청취 검증 대기**) |
| Whisper 실행 시 `[WinError 2]` | WinGet으로 설치한 `ffmpeg.exe`가 현재 셸 `PATH`에 미반영 | `transcribe_refs.py`에서 `ffmpeg` 경로 자동 탐색 + `soundfile`로 16kHz 직접 로딩 (**해결**) |
| `EP13~EP39` 다운로드 중 중단 | YouTube `Sign in to confirm you're not a bot` 제한 발생 (`EP01`~`EP12`, **5.62 GiB** 완료) | 재점검 결과 봇 체크 해제됨 — **전 39화 영상(19.04 GB / 17.73 GiB) + 한국어 자막 39개(817.5 KB) 다운로드 완료** (`EP14~17, 21, 24, 31, 36` 일시적 오디오 403은 별도 취득 후 무손실 병합, `EP25`는 Opus→AAC 192k 병합) (**해결**) |
| **GPT-SoVITS 샘플 부재** | `numpy<2.0`, `transformers<5` 요구로 CosyVoice 3 venv와 충돌 + 사전학습 모델 미설치 | `C:\Dub\_engines\GPT-SoVITS\.venv` 별도 분리 설치 및 `pretrained_models.zip` (4.24 GB) 다운로드 완료 (**해결**) |
| **SoVITS 보코더 ~51s 병목 (Blackwell `sm_120`)** | `api_v2.py` 기본 `use_cuda_graph: true` (`torch_static_cuda_graph`)가 RTX 5060(`torch 2.11+cu128`, cuDNN 9.19)에서 후속 eager `vits_model.decode()`를 호출마다 41~101s 지연 | `synthesize_episode_gsv.py` `/tts` payload에 `use_cuda_graph: false`, `parallel_infer: true`, `split_bucket: true` 적용 (`is_half: true` 유지) → SoVITS **51~85s → 0.04~0.58s (100x+ 가속)**, 전체 254줄 **3분 31초** 완료 (**해결**) |
| **데모 MP4 영상 길이 +3.2~3.4s 초과** | `mix_dub.py`에서 `-ss`를 `-i` 앞에 두고 `-t`와 키프레임 시크 조합 사용 (`demo_01` 37.91s vs 34.50s, `demo_02` 34.20s vs 31.00s, `demo_03` 34.91s vs 31.50s) | 본편(`offset_sec=0`, `-c:v copy`)은 영향 없음 (**EP01 본편 A/V 오차 0.0005s**). 데모 컷용 `mix_dub.py` 개선 과제 등록 (**추후 개선**) |

---

## 6. 현재 진행 중 & 다음 과제

- [x] `GundamX_EP01` 다운로드 및 자막 파싱 (315줄)
- [x] 공용 GPU 가상환경(`C:\Dub\.venv`) + `EPXX/{video,subtitle,work}` 폴더 정리
- [x] 52초 테스트 구간 Demucs 분리 + 일본어 레퍼런스 16개 추출
- [x] CosyVoice 3 v1 / v2 샘플 테스트 → **제로샷 한계로 폐기 및 파일 삭제 완료**
- [x] **방향 전환 확정:** 제로샷 대신 **캐릭터/성우 음성 학습(파인튜닝) 기반** `GPT-SoVITS` 전략으로 전환
- [x] `GPT-SoVITS` 전용 venv(`C:\Dub\_engines\GPT-SoVITS\.venv`) 구축 + `open_jtalk_dic` 설치
- [x] `GPT-SoVITS` `pretrained_models.zip` (4.24 GB) 다운로드 및 압축 해제
- [x] 1화 전체(24분 20초) Demucs 보컬/BGM 분리 (RTX 5060, **34초**) + 315개 대사 슬라이싱
- [x] 1화 전체 Whisper 전사 + CAM++ (`kaldi.fbank`) 자동 화자 군집화 완료
  - **학습 대상 (`>=30s`):** **4명** — `spk_01` (37클립, **115.4s**), `spk_06` (26클립, **71.4s**), `spk_22` (30클립, **62.3s**), `spk_33` (18클립, **42.6s**)
  - 차순위 후보: `spk_48` (29.6s), `spk_23` (28.2s), `spk_56` (27.8s), `spk_08` (24.1s)
- [x] `spk_01`, `spk_06`, `spk_22`, `spk_33` **GPT-SoVITS v2 파인튜닝 완료** (`s2` 8 epoch + `s1` 15 epoch, 각 화자 `weights/`에 `.ckpt`/`.pth` 저장)
  - 해결한 Windows 학습 이슈: `gradio<5`, `tensorboard`, `model.version="v2"`, `logs_s2_v2` 사전 생성, `ffmpeg PATH` 주입, `6-name2semantic-0.tsv` 확장자, `data_module.py` `num_workers=0` 지원, `bucket_sampler.py` `dist.is_initialized()` 체크, `s1_train.py` 단일 GPU `strategy="auto"`
- [x] **병목 해결 완료:** `use_cuda_graph: false` (`src/tts/synthesize_episode_gsv.py` + `src/tts/bench_gsv.py`)
  - 이전: `line_0001` SoVITS `55.125s` / 총 `62.422s` (RTF 35.87), `line_0032` SoVITS `53.558s` / 총 `61.160s` (RTF 16.01)
  - 이후 (in-process): `line_0001` SoVITS `0.295s` / 총 `1.678s` (RTF 0.96), `line_0032` SoVITS `0.228s` / 총 `2.277s` (RTF 0.59)
  - 이후 (HTTP `/tts`): `line_0001` cold SoVITS `1.252s` / wall `6.688s`, `line_0032` SoVITS `0.581s` / wall `4.948s` (대량 배치 시 평균 SoVITS `~0.04s/줄`)
- [x] **30초 데모 3종 생성 및 검수 완료 (`src/mix/make_demos.py`):**
  - `demo_01` (`14.0–48.5s`, 6줄, `spk_01` 학습): `Dub/EP01/samples/demo_01/GundamX_EP01_demo_01.mp4` (`10.40 MB`, 오디오 `34.500s`, 영상 `37.913s`, 누락 0, 플래그 0)
  - `demo_02` (`288.0–319.0s`, 8줄, `spk_06`+`spk_01` 학습): `Dub/EP01/samples/demo_02/GundamX_EP01_demo_02.mp4` (`6.88 MB`, 오디오 `31.000s`, 영상 `34.201s`, 누락 0, 플래그 0)
  - `demo_03` (`480.0–511.5s`, 11줄, `spk_06`+`spk_22`+`spk_33`+base): `Dub/EP01/samples/demo_03/GundamX_EP01_demo_03.mp4` (`6.02 MB`, 오디오 `31.500s`, 영상 `34.910s`, 누락 0, 플래그 2: `line_0090` `x2.92`, `line_0095` `x2.31`)
  - 각 데모 폴더에 `BGM+SFX.wav`, `한국어더빙.wav`, `유지된_일본보컬.wav`, `final_mix.wav` (44.1 kHz 스테레오, 클리핑 0) 포함
- [x] **1화 전체(315/315줄) 한국어 더빙 합성 + 최종 믹싱 완료:**
  - 기존 61줄(초기 43 + 데모 18) 재사용 + 신규 **254/254줄** 생성, 실패 **0건** (**3분 31초** 소요)
  - 학습 화자 커버리지: 4명(`spk_01` 37, `spk_22` 30, `spk_06` 26, `spk_33` 18) = **111/315줄 (35.2%)**, 제로샷 base = **204/315줄 (64.8%)**
  - 최종 산출물 (`Dub/EP01/final/`):
    - `GundamX_EP01_Dub.mp4` (**448.22 MiB** / `470.00 MB`, VP9 `1920x1080` `1459.584s` + AAC `44.1 kHz` stereo `1459.583s` — A/V 오차 **0.0005s**)
    - `GundamX_EP01_Dub_BGM+SFX.wav` (`1459.630s`, RMS `0.0405`, peak `0.6581`)
    - `GundamX_EP01_Dub_한국어더빙.wav` (`1459.630s`, RMS `0.0314`, peak `0.9680`)
    - `GundamX_EP01_Dub_유지된_일본보컬.wav` (`1459.630s`, RMS `0.0192`, peak `0.4703`)
    - `GundamX_EP01_Dub_final_mix.wav` (`1459.630s`, RMS `0.0565`, peak `0.9800`)
- [x] **품질 검수 및 코드 리뷰 완료 (`@reviewer`):**
  - 전체 315줄 WAV: 누락 **0**, 무음 **0**, 클리핑 **0**, 길이 이상 플래그 **30건**
    - 허밍/노래(`라라~`, `음후후~`) 5줄 (`line_0151`, `0152`, `0155`, `0156`, `0157`) → `parse_srt.py`에서 `keep_original: true` 처리 권장
    - 학습 화자 단축 대사 2줄 (`line_0041` `spk_06` 0.82s vs 3.33s, `line_0165` `spk_22` 0.74s vs 2.63s) → 재합성 권장
    - 짧은 기합/비명/감탄사 20줄(대부분 base 화자, 예: `line_0292` `x8.88`, `line_0298` `x8.14`) → `keep_original` 또는 길이 재시도 권장
    - 긴 비율 대사 3줄 (`line_0095`, `0123`, `0307`)
  - `src/` 코드 개선 권장 사항:
    1. `mix_dub.py`: `offset_sec`/`clip_duration`을 BGM·일본보컬에도 직접 적용하고 `-ss`를 출력 측 또는 정확한 트림으로 수정해 데모 영상 +3.2~3.4s 초과 제거; `np.interp` 리샘플링을 `ffmpeg`/`scipy`/`torchaudio`로 교체; `_tmp_stretch` 정리
    2. `synthesize_episode_gsv.py`: WAV 응답 저장 전 길이/RMS 검증 및 자동 재시도 추가; `ref_wav` 누락 시 경고 로그
    3. `parse_srt.py`: `~` 반복 허밍/노래 및 짧은 기합 감탄사 자동 `keep_original` 분류 추가
    4. `cluster_speakers.py`: 재실행 시 `list.txt` 중복 append/카운트 누적 방지(멱등화), `best_ref.wav` 품질 기반 선택
    5. `train_gptsovits.py`: `sorted(glob(...))[-1]` 대신 epoch 숫자 기준 정렬(`e8` vs `e12` 방지), `s1_train`도 기존 `.ckpt` 스킵
    6. 레거시 정리: 미사용 `src/tts/run_cosyvoice3.py`, `src/tts/run_gptsovits.py` 아카이브/삭제 검토
- [x] **전편 보관용 다운로드 완료 (`Original/EP01~EP39/`):** 영상 **39/39** (**19.04 GB** / **17.73 GiB**) + 공식 한국어 SRT **39/39** (**817.5 KB**), 봇 체크 없음 (`EP22` 1080p AV1+AAC 확인, `EP03`/`EP05` 기존 잔여 `.part` 파일은 미수정 유지)
- [ ] **다음:** 1화 검수 완료 후 `https://github.com/choichi5/Dub_project.git` 소스코드 푸시 (사용자 승인 후 실행)
