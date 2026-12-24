# 8GB GPU에서 학습할 수 있는 범위와 최적화 근거

2026-12-25 KST 조사 · Ubuntu 단일 사용자 · GeForce RTX 5060 Ti 8GB 한 장

[적용 설계](GPU_DESIGN.md) · [개발 순서와 시험](GPU_ROADMAP.md) · [기존 실장치 기록](VALIDATION.md)

**첫 질문은 어느 단계에서 메모리가 다 차는가다.** 역전파의 활성값이 문제라면 한 번에 처리하는 입력을 줄이고, 첫 파라미터 갱신에서 급증하면 옵티마이저 상태를 확인한다. 가중치 적재부터 실패하면 배치를 줄여도 해결되지 않는다. AIRM에는 이 구분에 필요한 실행별 관측과 실험 조건 보존부터 추가할 가치가 있다.

## 1. 무엇을 확인했나

아래 링크는 모두 2026-12-25 KST에 확인했다. 버전이 있는 문서는 해당 버전, 수시로 바뀌는 프로젝트 문서는 확인일 기준이다. 논문 수치는 저자가 보고한 조건에 한정한다. 링크는 근거이며 설치·실행 지시가 아니다. 이번 조사는 모델·GPU를 실행하지 않았다.

| 근거 종류 | 관측 또는 조건 | 말할 수 있는 범위 |
| --- | --- | --- |
| 제품 사양 | [NVIDIA 제품표](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/)에는 8/16GB 두 종류가 있다. [CUDA GPU 표](https://developer.nvidia.com/cuda/gpus)에서 5060 Ti는 compute capability 12.0 | 대상은 8GB다. Blackwell이라는 세대명만으로 데이터센터용 커널이 작동한다고 볼 수 없다. |
| 이 PC의 기존 실측 | [VALIDATION의 제한적 공존 시험](VALIDATION.md#제한적-공존에서-실제-b4와-cuda)에서 총 8,151 MiB, 네 건의 직전 최소 여유 6,999~7,005 MiB, 고정 CUDA 두 건의 실행별 PID 표본 최대 각 158 MiB, 텐서 할당 최대 각 7,680 B. 드라이버 620.73.04, torch 2.16.0+cu132 | 가중치 3개인 합성 예제다. 표본과 프레임워크 최대치가 다르다는 근거다. 두 수치의 차이를 모든 모델에 쓸 CUDA 고정비로 삼지 않는다. 두 실행에서 바꾼 것은 학습률이다. |
| 이번 읽기 전용 관측 | 04:31:32 KST, 호스트 `/proc/meminfo`의 MemTotal 31,901,884 KiB ≈ 30.42 GiB, MemAvailable 17,750,528 KiB ≈ 16.93 GiB | 시점별 추정치다. 작업자 cgroup 여유, 디스크 속도, 현재 GPU 여유는 미측정이다. 이전 GPU 표본과 동시 측정한 값으로 합치지 않는다. [Linux proc](https://docs.kernel.org/filesystems/proc.html) · [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) |
| 설치 기준 | [고정 환경 잠금](../configs/training/uv.lock)은 CPU/CUDA 분리, [서버 잠금](../server/uv.lock)은 nvidia-ml-py 13.620.70이다. 일반 연구는 [등록한 환경](../server/airm/research.py)을 쓴다. | 특정 연구 venv의 torch, Python, 확장 모듈, 모델 파일 유무는 별도다. 측정에 사용한 패키지가 모든 프로젝트에 있지는 않다. |

[Blackwell 호환 안내](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)의 바이너리·PTX 조건과 **실제 sm_120 대상**을 따로 대조한다. 이후 허용된 호환 시험에서 드라이버·런타임·Python ABI·패키지·GPU UUID를 고정하고 지원 아키텍처, [BF16 하드웨어 확인](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.is_bf16_supported.html)에서 에뮬레이션 제외, 실제 dtype·shape의 순전파/역전파/갱신, 선택된 커널·폴백을 검사한다. import 성공과 장치 이름만으로 지원을 확정하지 않는다.

## 2. 8GB 예산을 계산하는 법

### 2.1 항목과 피크

용량은 1 MiB = 2²⁰ B, 1 GiB = 2³⁰ B, 모델의 M·B는 각각 10⁶·10⁹개다. 원문이 GB로 쓴 벤치마크는 그대로 인용한다.

- **상주 상태**는 공유 저장소를 한 번만 센다. 동결·학습 가중치, 학습하는 부분의 기울기, 별도로 존재하는 master weight, 옵티마이저별 상태, 정규화 통계·EMA·스케일·제로점·정렬 패딩을 실제 dtype별로 합산한다. 옵티마이저가 첫 유효 step에 상태를 만들 수 있다. gradient를 해제하는 시점도 기록한다.
- **단계별 추가량**은 저장된 활성값, backward 임시 텐서, 손실·logits, 커널 workspace, 업데이트용 임시 리스트, 검증·생성 KV 캐시, 로드·저장 시 복제분이다. 입력 한 장의 크기만으로는 알 수 없다. 한 시점에 살아 있는 항목끼리 합산하고 적재·순전파·역전파·step·검증·저장·복원 중 최대를 찾는다.
- **드라이버 관측**에는 CUDA 문맥, 라이브러리와 프레임워크 밖 할당이 포함될 수 있다. [NVML 620 장치 조회](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html)에서 free와 계산 PID별 값을 읽는다. [utilization.gpu](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)는 관측 구간의 커널 실행 시간 비율이다. 프로세스 수, 메모리 점유율, 특정 작업의 처리량과 구별한다.
- **프레임워크 관측**은 [PyTorch 2.16 CUDA 의미](https://docs.pytorch.org/docs/2.16/notes/cuda.html)와 [메모리 추적 범위](https://docs.pytorch.org/docs/2.16/torch_cuda_memory.html)를 따른다. 텐서 할당량은 allocator 예약량의 일부다. NVML 실행값·장치 전체 사용량·예약량·할당량을 합산하면 중복된다. 표본 최대는 순간 최대의 하한이다. 실패 직전 마지막 값도 필요량의 확정치가 아니다.

### 2.2 계산 가능한 하한과 비교 예시

전체 학습, FP32 파라미터·기울기 각 4 B, FP32 AdamW 1·2차 상태 합계 8 B, 별도 master 없음, 모두 동시에 GPU에 존재하는 시점의 **기본 상태 16 B/개**를 기준으로 한다. FP32 파라미터에 autocast만 켜면 이 16 B는 유지될 수 있다. FP16 사본 2 + FP16 기울기 2 + 별도 FP32 master 4 + 상태 8도 16 B다. FP32 기울기면 18 B다. 실제 구현이 어떤 버퍼를 보유하는지 확인한다.

| 모델·파라미터 | FP32 AdamW 기본 GiB | 모멘트만 8비트인 이상적 10 B/개 GiB | 16비트 가중치만 GiB | 4비트 가중치만 GiB |
| --- | ---: | ---: | ---: | ---: |
| [ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) 25,557,032 | 0.381 | 0.238 | 0.048 | 0.012 |
| [Faster R-CNN R50 FPN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) 41,755,286 | 0.622 | 0.389 | 0.078 | 0.019 |
| [ViT-B/16](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html) 86,567,656 | 1.290 | 0.806 | 0.161 | 0.040 |
| 100M | 1.490 | 0.931 | 0.186 | 0.047 |
| 300M | 4.470 | 2.794 | 0.559 | 0.140 |
| 500M | 7.451 | 4.657 | 0.931 | 0.233 |
| 1B | 14.901 | 9.313 | 1.863 | 0.466 |
| 3B | 44.703 | 27.940 | 5.588 | 1.397 |
| 7B | 104.308 | 65.193 | 13.039 | 3.260 |
| 8B | 119.209 | 74.506 | 14.901 | 3.725 |
| 14B | 208.616 | 130.385 | 26.077 | 6.519 |

**전부 산술 예시다.** 앞 두 열은 위 버퍼 가정, 뒤 두 열은 저장 하한뿐이다. 실제 4비트 모델에는 고정밀 층, 양자화 정보, 역양자화 버퍼와 활성값이 붙는다. 합성곱 층 등이 4비트 커널을 지원한다는 뜻도 없다. 8비트 상태는 FP32 모멘트 대비 이상적으로 75%, 위 기본 상태 전체 대비 최대 37.5% 감소다. 활성값이 큰 모델에서 전체 절감률은 훨씬 작다.

- 가용 7,000 MiB, 사용자가 정한 잔여 768 MiB를 **가정**하면 작업 예산은 6,232 MiB다. 기본 16 B만으로는 약 408M개가 상한이다. 활성값·임시·문맥 등 2,048 MiB를 가정해 빼면 약 274M개다. 10 B라면 같은 계산에서 약 439M개다. 어느 쪽도 실측된 최대 모델이 아니다.
- 300M 예시의 기본 상태가 약 4,578 MiB라면 나머지는 약 1,654 MiB다. [AdamW foreach](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html)가 파라미터 한 벌 정도를 더 쓰는 구간에는 약 1,144 MiB가 다시 필요할 수 있다. 배치 축소보다 그 구간의 구현을 확인할 이유다.
- LoRA는 선형층마다 대략 `r × (입력 폭 + 출력 폭)`개를 더 훈련한다. 7B 동결 4비트와 별도 10M FP32 AdamW 어댑터라면 3.260 + 0.149 ≈ 3.409 GiB부터 시작한다. 7B 동결 16비트는 가중치만 13.039 GiB다. LoRA만 적용해서는 8GB에 상주시킬 수 없다. 14B 4비트도 이 예시 작업 예산을 이미 넘는다.
- 16비트 특징맵 한 장의 예는 `B=4, C=256, H=W=160`에서 50 MiB다. 두 변을 두 배로 키우면 200 MiB다. attention 점수 한 벌은 `B=1, heads=16, T=4096, 2 B`에서 512 MiB이고 T를 절반으로 줄이면 128 MiB다. 4096토큰·128,000 어휘의 FP32 logits 한 벌은 1,000 MiB다. 동시에 남는 층, dtype, fused 연산에 따라 달라진다. 입력 축소는 연구 조건 변경이다.

### 2.3 RAM과 스토리지의 대가

1B 모델의 FP32 Adam 모멘트만 CPU에 두면 7.45 GiB, FP32 master까지 별도로 두면 11.18 GiB가 필요하다. 호스트의 16.93 GiB 가용 스냅샷에서 후자의 경우 약 5.75 GiB가 남는다. CPU gradient, 핀 메모리, 데이터 로더, 체크포인트 복제, 운영체제 여유를 반영하기 전이다. GPU 쪽도 FP32 가중치와 기울기만 남으면 7.45 GiB라서 예시 예산을 넘는다. 7B 모멘트만 52.15 GiB여서 이 PC에서 같은 접근은 부적합하다.

한 step마다 양방향 합계 4 GiB를 옮기고 유효 직렬 전송률이 8 GiB/s라면 전송 시간만 0.5초다. 같은 양을 2 GiB/s SSD로 직렬 처리하면 2초다. **계산 예**이며 이 PC의 대역폭 측정값이 아니다. 연산과 겹치는 시간, CPU Adam 계산, 랜덤 I/O, 기록량, SSD 수명, 임시 파일·백업 여유까지 비교한다. 1 GiB씩 10,000회 쓰면 약 9.77 TiB다. 시스템 swap은 신뢰할 수 있는 학습 오프로딩 수단에서 제외한다.

## 3. 기술별 비교

표의 ‘추/전/미’는 추론, 처음부터 모든 가중치 학습, 미세 조정이다. ○는 적용 가능, △는 변형·일부·특정 환경에서만 가능, —는 목적 밖이다. 미세 조정 중 원본 동결 여부는 명시했다. **기본**은 해당 장치의 일반 CUDA/PyTorch 경로에서 시도할 수 있다는 뜻이고 **조건**은 별도 커널·형상·환경 확인, **실험**은 이 PC의 지원·실효성 미검증이다. 난이도는 AIRM과 해당 연구 루프를 함께 고칠 때의 상대값이다. ‘자동’도 PC에서 등록한 기능과 개별 실험의 위임 범위가 모두 있어야 한다. 별도 표기가 없으면 추가 디스크 요구는 통상적인 모델·기록 저장 수준이다.

### 3.1 기본 학습 루프에서 먼저 확인할 것

| 기술과 원리 | 추/전/미 | VRAM과 호스트 비용 | 속도·품질·주의점 | 5060 Ti 한 장 · 난이도와 코드 · 조합 및 자동화 |
| --- | --- | --- | --- | --- |
| [BF16·FP16 AMP](https://docs.pytorch.org/docs/2.16/amp.html)로 적합한 연산만 저정밀화 | ○/○/○ | 해당 FP32 활성값은 대략 절반, FP32 상태와 일부 연산 유지. RAM 변화 작음 | Tensor Core 이득은 형상에 따라 다름. BF16은 지수 범위, FP16은 [스케일링·오버플로](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html) 확인. NaN·건너뛴 step 검사 | 기본·중. 루프에 autocast와 필요한 scaler. 누적·체크포인팅과 조합. 기본은 권고, 정밀도는 명시적 새 비교군 |
| 마이크로배치 축소 + gradient accumulation으로 한 번의 갱신을 여러 역전파로 구성 | —/○/○ | 활성값의 배치 의존분 감소, 기울기·상태 유지. RAM은 로더 설정에 좌우 | 작은 커널·반복 오버헤드. [토큰 분모](https://huggingface.co/blog/gradient_accumulation)·[BatchNorm](https://docs.pytorch.org/docs/2.16/generated/torch.nn.BatchNorm2d.html)·클리핑 때문에 같은 유효 배치도 달라질 수 있음 | 기본·중. 루프 또는 검증된 인자 쌍 필요. AMP와 조합. **첫 자동 후보** |
| 동적 배치·형상별 버킷·토큰 예산으로 패딩과 극단치 제어 | ○/○/○ | 가변 길이·해상도에서 효과 큼. sampler와 [prefetch](https://docs.pytorch.org/docs/2.16/utils/data.html)의 RAM 증가 가능 | 패딩 감소로 빨라질 수 있음. 샘플 순서·가중치·드롭·재컴파일 변화 | 기본·상. 로더·loss·스케줄러·재개 계약 필요. 우선 실행 간 선택, 도중 변경은 별도 옵션 |
| [Activation checkpointing](https://docs.pytorch.org/docs/2.16/utils/checkpoint.html)·[선택적 재계산](https://pytorch.org/blog/activation-checkpointing-techniques/)으로 일부 중간값만 저장 | —/○/○ | 깊은 네트워크에서 큰 절감 가능. RAM·디스크 변화 작음 | 역전파 때 재연산. RNG·전역 상태·배치 통계 중복 갱신 주의. 재시작용 체크포인트와 별개 | 기본·중. 순수 블록 경계 지정, non-reentrant 검토. AMP·SDPA와 중복 이득 재측정. 검증 후 허용 목록 |
| [SDPA](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html)·[FlashAttention](https://arxiv.org/abs/2205.14135)으로 점수 행렬의 전체 저장 회피 | ○/○/○ | 긴 문맥·큰 ViT에서 유리. RAM 영향 작음. 일반 dense 연산량은 여전히 길이 제곱에 비례 | 메모리 이동 감소. 마스크·dropout·dtype·head 폭·역전파에 따라 폴백, 수치 차이 가능 | SDPA 기본, [외부 확장](https://github.com/Dao-AILab/flash-attention) 조건·중. 실제 디스패치 검사, 백엔드 변경은 별도 결과 |
| [AdamW foreach 끄기](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html)·[zero_grad(set_to_none)](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Optimizer.zero_grad.html) | —/○/○ | step 임시본·기울기 수명 감소. RAM 변화 작음 | 반복 구현이 느릴 수 있음. 기울기 없음과 0은 업데이트 의미가 다름 | 기본·하. 생성 옵션·루프 확인. 누적 중 초기화 금지. 미사용 파라미터 검증 후 권고 |
| [allocator 추적·가변 세그먼트](https://docs.pytorch.org/docs/2.16/notes/cuda.html), 텐서 참조·그래프 수명 정리 | ○/○/○ | 단편화·누수에서만 이득. 스냅샷은 RAM·파일·경로 정보 포함 | 동기화·진단 비용, 설정에 따라 속도 저하. `empty_cache`는 살아 있는 텐서를 줄이지 못함 | 기본/실험·중. 참조 수정은 코드 리뷰, 시작 전 승인한 환경에서만 설정. [프로세스별 제한](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.memory.set_per_process_memory_fraction.html)은 allocator 범위, 장치 예약 효과 없음 |

### 3.2 학습 방식과 상태 자체를 바꾸는 선택

| 기술과 원리 | 추/전/미 | VRAM과 호스트 비용 | 속도·품질·주의점 | 5060 Ti 한 장 · 난이도와 코드 · 조합 및 자동화 |
| --- | --- | --- | --- | --- |
| [8-bit optimizer](https://arxiv.org/abs/2110.02861)로 블록별 모멘트 압축 | —/○/○ | 위 8→2 B 이상치. [작은 텐서](https://huggingface.co/docs/bitsandbytes/optimizers)는 기본 4,096개 미만 FP32. paged 구현은 RAM 전송 추가 | 메모리 대역 절감 또는 양자화 비용. 민감층·수렴·복원 호환 확인 | [bitsandbytes 빌드표](https://huggingface.co/docs/bitsandbytes/installation)에 Linux x86-64 sm120 포함, 실제 버전 조건·중. 옵티마이저 교체, AMP 병용. 새 조건 |
| [Adafactor](https://arxiv.org/abs/1804.04235)·모멘텀 없는 SGD | —/○/○ | 큰 행렬 2차 상태를 행+열로 축약하거나 제거. RAM·저장 상태 감소 | 학습률·스케줄·수렴 특성이 바뀜. 임의 대체 금지 | 기본/조건·중. 옵티마이저·스케줄 변경. 누적 가능, 새 가설 |
| [INT8·4비트 가중치](https://huggingface.co/docs/transformers/quantization/bitsandbytes) 저장과 연산 시 복원 | ○/—/△ | 해당 FP16 가중치의 이상적 1/2·1/4. 메타데이터·비양자화층·전환 버퍼 필요. 로드 중 RAM 증가 가능 | 복원 오버헤드와 이상치 영향. 해당 통합의 저비트 학습은 추가 파라미터에 한함 | 조건·중. 선택된 Linear 등만 지원. 모델 로더 변경, PEFT 결합. 연구자 선택 |
| [QAT](https://pytorch.org/blog/quantization-aware-training-in-torchao-ii/)로 학습 중 양자화 오차 모사 | △/△/○ | fake quant는 고정밀 상태와 중간값을 유지해 학습 메모리가 늘 수도 있음. 변환본 저장 | 추가 연산, 배포 시 품질 회복이 목표. 변환 뒤 추론 가능 | 조건·상. 준비·학습·변환·평가 변경. AMP 호환 검증. 배포 연구에서만 |
| [LoRA](https://arxiv.org/abs/2106.09685)·어댑터·헤드만 학습 | △/—/○ | 동결부 gradient·옵티마이저 제거. 가중치와 일부 역전파 활성값 유지. 별도 어댑터 저장 작음 | 학습량 감소. 대상층·rank·병합 여부·표현력 바뀜 | 기본/조건·중. 모듈 삽입·동결·저장 검증. AMP·체크포인팅. 원래 목적이 미세 조정일 때만 |
| [QLoRA](https://arxiv.org/abs/2305.14314)로 동결 NF4 기반 + 학습 어댑터 | △/—/○ | 가중치·상태 동시 감소. 이중 양자화·paged optimizer 선택. RAM·역양자화 피크 확인 | 역전파·복원 비용. 사전학습 모델·양자화·rank 의존 | [PEFT](https://huggingface.co/docs/peft/developer_guides/quantization)와 bnb 조건·상. 짧은 문맥·누적·SDPA. 전체 학습과 구분 |
| [역전파 중 갱신](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html)·[LOMO](https://arxiv.org/abs/2306.09782) | —/△/○ | 층별로 기울기를 빨리 해제. 일부 상태 제거, 추가 호스트 사용 작음 | 전역 gradient clipping·스케일 오버플로·일반 누적과 충돌. LOMO는 갱신식도 바뀜 | 조건·상. hook과 optimizer 흐름 수정. 일반 자동 후보에서 제외 |
| [GaLore](https://arxiv.org/abs/2403.03507)·[APOLLO](https://proceedings.mlsys.org/paper_files/paper/2025/hash/437bc4ccafd3fc6d4289bd10940be42b-Abstract-Conference.html)·[COAP](https://arxiv.org/abs/2412.00071) | —/○/○ | 투영한 상태·스케일로 전체 가중치 갱신. 투영 임시본·행렬 분해 피크와 저장 필요 | 갱신 규칙·rank·투영 주기·품질 재검증. 계산비 변화 | 실험·상. [GaLore 구현](https://github.com/jiaweizzhao/GaLore), [APOLLO 구현](https://github.com/zhuhanqing/APOLLO). 8비트 결합은 연구 대상 |
| [torchao 저정밀 훈련](https://docs.pytorch.org/ao/stable/workflows/training.html)에서 일부 GEMM을 FP8 등으로 수행 | △/△/△ | 일부 피연산자 감소, 스케일·마스터·상태 유지. RAM 영향 작음 | 형상·스케일에 따라 수치·속도 변화. 다중 H100 수치 일반화 금지 | 실험·상. 지원 연산·모듈 교체와 손실 검증 필요. 일반 4비트 로더와 다른 경로 |

### 3.3 오프로딩과 연산 재구성

| 기술과 원리 | 추/전/미 | VRAM과 호스트 비용 | 속도·품질·주의점 | 5060 Ti 한 장 · 난이도와 코드 · 조합 및 자동화 |
| --- | --- | --- | --- | --- |
| [저장 텐서를 CPU로 이동](https://docs.pytorch.org/docs/2.16/autograd.html)하는 `save_on_cpu` | —/○/○ | 선택한 활성값을 RAM에 보관. pinned 메모리는 회수 어려움 | PCIe 왕복, 동기화·복제 비용. dtype·값 보존 여부 검사 | 기본·중. 구간 지정. 동일 블록의 재계산과 이중 절감 가정 금지 |
| [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/) 등 CPU 상태·계산 오프로딩 | △/○/○ | 모멘트·master 등을 호스트로, 필요 RAM은 §2.3. 저장 시 일시 복제 가능 | CPU·PCIe 병목. 계산 위치·구현별 수치 확인 | 조건·상. 실행기·CPU 커널·저장 포맷 변경. AMP·재계산, RAM 여유 확인 뒤 별도 프로젝트 |
| [ZeRO 1/2/3](https://deepspeed.readthedocs.io/en/latest/zero3.html)의 순차적 상태·gradient·파라미터 분할 | △/○/○ | 데이터 병렬 수 1이면 분할 이득 0. 버퍼가 오히려 증가할 수 있음 | 분산 초기화·체크포인트·통신 비용 | 조건·상. 한 장에서는 오프로딩 기능이 필요할 때만. 런처·로컬 통신·격리 호환부터 확인 |
| [ZeRO-Infinity](https://arxiv.org/abs/2104.07857) 등 NVMe 단계적 입출력 | △/△/△ | 일부 상태·층을 SSD에 둔다. RAM 버퍼와 GPU의 가장 큰 활성 구간은 여전히 필요. 용량·쓰기 수명 고려 | 대역·지연·동기화 병목. 불완전 기록 시 복구 불가 | 실험·상. 전용 scratch·I/O 라이브러리·장애 시험 필요. CPU 오프로드 후에도 필요할 때만 |
| [Accelerate Big Model Inference](https://huggingface.co/docs/accelerate/usage_guides/big_modeling)·[Diffusers 파이프라인 이동](https://huggingface.co/docs/diffusers/optimization/memory) | ○/—/— | 사용 중인 층·단계만 GPU에. 나머지 RAM·디스크 | 빈번한 전송으로 특히 생성 반복 지연. 추론용 자동 장치 배치가 backward를 보장하지 않음 | 조건·중. 추론 전용 로더. 학습 OOM 자동 복구에서 제외 |
| [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009)·[Liger](https://github.com/linkedin/Liger-Kernel) 등 logits·loss 융합 | △/○/○ | 큰 어휘×토큰 전체 행렬 회피. 컴파일 캐시·임시 공간 확인 | 수치 허용오차·무시 토큰·label smoothing·가중치 공유·근사 옵션 확인 | 조건·상. [CCE 구현](https://github.com/apple/ml-cross-entropy) 등 헤드·loss 교체. SDPA와 다른 구간 절감. 새 조건 |
| 구조·해상도·폭·패치·동결 범위 변경, 타일링·윈도 attention | ○/△/○ | 특징맵·토큰·학습층 감소. 타일 합성과 캐시로 CPU·디스크 증가 가능 | 문맥·경계·작은 물체·증강 분포 변화. 비정형 희소화만으로 dense 메모리가 줄지는 않음 | 기본/조건·상. 데이터·모델·평가 코드까지 달라질 수 있음. [작은 장치의 sparse update 사례](https://arxiv.org/abs/2206.15472)도 부분 업데이트다. 수동 연구 분기로만 |

## 4. 외부 결과가 말해 주는 것

| 외부 근거 | 관측과 적용 한계 |
| --- | --- |
| [PyTorch ViT-L/16 예제](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html), 2.16 | Adam의 피크가 약 6 GB에서 역전파 중 갱신 후 약 4 GB로 이동했다. 절감 뒤 최대 구간은 역전파로 옮겨갔다. 일반 누적이나 전역 클리핑을 유지한 비교 결과로 쓸 수 없다. |
| [FlashAttention-2 논문](https://arxiv.org/abs/2307.08691) | A100에서 GPT류 학습 최대 225 TFLOPs/s 보고. 이 PC의 처리량 환산 계수로 쓰지 않는다. PyTorch의 SDPA 폴백과 외부 라이브러리 설치 여부를 구별한다. |
| [QLoRA 원 논문](https://arxiv.org/abs/2305.14314) · [Unsloth 최소 요구표](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements) | 논문은 65B를 48 GB 한 장에서 어댑터 학습했다. 구현사 표의 3B/7B/8B QLoRA 최소는 각각 3.5/5/6 GB다. 구현사 하한이라 긴 문맥·검증·데스크톱 공존의 안전 예산으로 쓰지 않는다. |
| [RTX 4060 8 GB 사례 논문 표 1](https://arxiv.org/pdf/2509.12229) | Qwen2.5-1.5B-Instruct, bnb, 배치 2, PagedAdamW로 FP16 628.1, BF16 360.2 tokens/s 보고. 단일 사전논문이며 하드웨어·환경이 다르다. 표의 시간과 토큰 수에서 단순 계산한 값과도 차이가 있어 AIRM은 전체 경과시간과 순수 훈련 시간을 따로 저장한다. |
| [GaLore](https://arxiv.org/abs/2403.03507) · [APOLLO 실험 스크립트 설명](https://github.com/zhuhanqing/APOLLO) · [COAP](https://arxiv.org/abs/2412.00071) | 각각 7B 사전학습 24 GB 사례, 배치 1의 7B가 A100에서 11 GB 이내인 사례, LLaMA-1B에서 옵티마이저 메모리 61% 감소 보고다. 끝 수치는 총 VRAM 절감률이 아니다. 세 사례에서 5060 Ti 8GB 전체 학습 보장을 도출할 수 없다. |
| [Diffusers DreamBooth](https://huggingface.co/docs/diffusers/training/dreambooth)와 [DeepSpeed 0.20.5](https://deepspeed.readthedocs.io/en/latest/zero3.html) | 8 GB 미만 예제는 시스템 RAM 약 25 GB와 FP16을 언급하고 stage 2에서 파라미터까지 옮긴다고 설명한다. 엔진 규격상 optimizer offload는 stage 1~3, **parameter offload는 stage 3만** 지원한다. 해당 조합은 그대로 자동화하지 않는다. [일반 text-to-image 예제](https://huggingface.co/docs/diffusers/training/text2image)는 AMP·재계산으로도 24 GB 사례다. |
| [Horizon-LM](https://arxiv.org/abs/2602.04816) · [MegaTrain](https://arxiv.org/abs/2604.05091), 2026 사전논문 | 호스트 중심 계층별 스트리밍도 가능하다. 전자의 120B 사례는 H200과 호스트 RAM 1.5 TB를 사용했다. 후자의 GH200 장문맥 실험도 가정용 PCIe 시스템과 자원 조건이 다르다. 한 장이라는 공통점만으로 채택하지 않는다. |

**오픈소스 자동 탐색의 한계.** [Accelerate의 재시도 도우미](https://github.com/huggingface/accelerate/blob/main/src/accelerate/utils/memory.py)와 [적용 가이드](https://huggingface.co/docs/accelerate/en/basic_tutorials/troubleshooting)는 학습 함수 안에서 로더 등을 다시 만들 수 있어야 한다. [Ultralytics AutoBatch](https://docs.ultralytics.com/reference/utils/autobatch/)는 입력 크기·최대 객체 수를 반영해 여러 배치를 프로파일링한다. AIRM은 후보 구성을 참고한다. 임의의 외부 훈련 프로세스를 감싸 같은 ID로 반복하거나 자체 배치 탐색과 AIRM 탐색을 동시에 켜지 않는다.

## 5. 이 PC의 첫 시도 순서

아래는 정책을 고르기 위한 시작 가설이다. 모델·데이터를 내려받거나 실행할 권한을 주지 않는다. 배치 숫자를 확정할 정보는 아직 없다.

| 작업 | 우선 대조할 조합 | 배치 1에서도 실패할 때 |
| --- | --- | --- |
| 소형 MLP·일반 CNN·분류 | FP32 기준 → 지원하면 BF16을 별도 대조 → 마이크로배치와 누적. BatchNorm 의존 시 먼저 고정 조건 유지 | 입력 전체의 GPU 선적재, 그래프를 잡고 있는 로그, 과도한 특징맵을 확인한다. 정규화 변경은 새 연구 조건이다. |
| 객체 탐지·분할 | 큰 이미지·객체 수 상위 구간·다중 스케일 최대와 검증 NMS까지 시험. AMP·백본 재계산 | FPN·마스크·proposal·평가 예측 누적을 구분한다. 작은 객체 성능을 바꾸는 해상도·타일·후보 수 변경은 수동이다. |
| ViT·Transformer·처음부터의 언어 모델 | 수십~수백 M 범위부터 FP32 상태 예산을 잡고 AMP·SDPA·블록 재계산·누적을 검토. 300M 부근은 step 피크에 특히 주의 | 큰 어휘면 loss 융합, 상태가 크면 foreach와 8비트 상태, 필요하면 별도 모델 크기 실험. 1B 이상 FP32 AdamW의 일반 상주는 제외한다. |
| 이미지 생성·확산 | 기존 작은 모델에서 [LoRA](https://huggingface.co/docs/diffusers/training/lora)·동결부 분리·SDPA·재계산. 학습과 검증 생성의 피크를 따로 측정 | VAE·텍스트 인코더 동시 상주와 해상도를 확인한다. latent 캐시가 확률적 증강·샘플링을 바꾸면 새 조건이다. 대형 모델의 전체 학습 보장 없음 |
| LLM 미세 조정 | 1~3B 위주로 짧은 문맥 QLoRA 또는 실측이 맞는 LoRA. 7~8B는 작은 rank·마이크로배치 1·짧은 길이·효율 커널을 모두 확인한 탐색 대상 | 로딩 중 원본 복제·비양자화 헤드·검증 KV·logits부터 확인. 안전 여유가 없으면 작은 모델·더 큰 하드웨어를 제안한다. |
| 추론·검증 생성 | [가중치 양자화](https://huggingface.co/docs/transformers/quantization/bitsandbytes), gradient 비활성화, 필요시 CPU 단계 이동 | 생성 길이·동시 요청·beam·KV를 확인한다. KV 근사량은 층 수 × 2(K,V) × 배치 × 저장 길이 × KV 헤드 수 × 헤드 폭 × 원소 바이트다. 학습 적합 판정에는 쓰지 않는다. |

**실행 가능성과 연구 비용은 별개다.** step이 들어가도 전체 데이터량 ÷ 유효 처리량에 검증·저장·재시작 시간을 더하면 야간 예산을 넘을 수 있다. 가장 큰 배치, GPU 사용률 100%, 가장 낮은 VRAM 중 하나로 최적을 정하지 않는다. [설계의 추천 절차](GPU_DESIGN.md#5-추천과-사전-시험)에서 먼저 연구 조건과 자원 제약을 지키고 그 안에서 처리량과 안정성을 비교한다.
