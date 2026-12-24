# AIRM GPU 자원 최적화 설계

설계안 1 · 2026-12-25 KST · [근거와 메모리 계산](GPU_RESEARCH.md) · [구현·검증 계획](GPU_ROADMAP.md)

**권고**는 로컬에서 실행별 메모리 원인을 설명하고, 연구자가 맡긴 변수 안에서만 짧은 시험과 새 실행을 순차 선택하는 방식이다. 기존 대기열이 모든 GPU 실행을 소유한다. 에이전트가 없어도 등록·추천·시험·감독·복구가 가능하다. 첫 배포는 관측과 추천까지다. 아래 G 번호는 [로드맵](GPU_ROADMAP.md)의 제안이며 현재 제공되는 기능은 §1에 따로 적었다.

### 사용자가 보는 예

한 연구자는 입력 512, 학습률 두 값, 검증 분할과 유효 배치 16을 고정한다. PC에서 마이크로배치와 누적 횟수만 짝으로 열고 사전 시험 최대 3회, 본 학습 실패 후 새 시작 최대 1회를 이번 조건에 위임한다. AIRM은 4×4와 8×2에서 첫 갱신과 최악 입력을 확인하고 안전 여유 안에서 실측 처리량이 나은 쌍을 고른다. 폰에서는 왜 그 쌍을 골랐는지, 남은 시도 수와 실패 구간을 확인한다. 두 학습률의 자동 선택이 달랐다면 비교표에 추가 차이를 표시하고 학습률만의 효과로 판정하지 않는다. 이 흐름은 가상 예시다.

## 1. 현재 제품과 바뀌는 계약

로컬 Git이 없어 파일·심볼을 기준으로 대조했다. [지침](../AGENTS.md), [V1 §9](V1.md#9-야간-실행과-비교-계약--r5r6), [인계](HANDOFF.md), [검증 기록](VALIDATION.md), [실행 안내](../README.md)를 함께 본다. 날짜가 같은 문서도 검증 대상이 다르다.

| 지금 확인한 경로 | 보존할 동작 | 추가할 책임 |
| --- | --- | --- |
| [catalog](../server/airm/catalog.py) · [research](../server/airm/research.py) · [일반 예제](../configs/research/project.example.json) | PC 허용 후 프로젝트·코드 버전 등록. 지침·환경·입력 해시, 데이터 사본, 등록한 Python과 단일 entry, 인자 배열과 문자열 기본값. 수정 가능한 인자와 선택값, 시드 문자열 보존 | G2에서 특정 버전에 결합한 선택적 학습 정보와 자동 변경 가능 범위. 미등록 코드도 자유 실행 유지 |
| [jobs](../server/airm/jobs.py) · [experiments](../server/airm/experiments.py) | `submit → plan_for → add_batch`, `verify_research`가 양식에서 계획을 재구성. 기존 `retry`는 종결된 계획을 복제해 새 묶음·ID 발급 | G3 이후 허용된 후보마다 새 실행 명세를 만든다. 설정을 바꾼 실행에 기존 retry API를 쓰지 않는다. |
| [devices](../server/airm/devices.py) · [occupancy](../server/airm/occupancy.py) | NVML UUID, 전체 여유·사용량·계산 점유·부하, 서비스 cgroup의 `memory.current`·CPU와 PID별 GPU 귀속. 원시 상태, 입장 가능 여부, 실행 중 제한 판정을 분리 | G1 전체 기간 요약, G2 호스트 RAM·가용 공간, G3 추천 예산 재확인 |
| [worker](../server/airm/worker.py) · [scheduler](../server/airm/scheduler.py) · [units](../server/airm/units.py) | 사용자 단일 작업자와 SQLite 전역 슬롯. CPU도 직렬. 독립 CPU는 GPU가 예약 전 보류됐을 때 진행. 기존 실행이 불명확하면 모두 대기 | 기존 tick 안에서 다음 후보 한 건 생성. 별도 GPU 작업자·대기열·상주 모델 없음 |
| [supervisor](../server/airm/supervisor.py) · [runner](../server/airm/runner.py) | systemd 사용자 서비스, 단일 시작권, 격리 실행, 감시 신호·출력·종료 증거, 본문과 자손 종료 대조. 연구용 시간·RAM·VRAM 감시 선택 | G3에서 훈련 측 계측 계약. 제한·독점 감시를 약화하지 않는다. G5의 협력 중단 채널을 별도로 둔다. |
| [results](../server/airm/results.py) · [연구 예제](../configs/research/fit.py) · [웹 비교](../web/src/comparison.ts) | 최종 출력 재검사, metrics.json의 단일 관측과 평가 규격·필수 출력, 연구용 CUDA는 실행 시간 안의 양수 VRAM 근거 요구. 상세의 `resources`는 최근 완전한 500행. 예제의 `peak_bytes`는 해당 예제 전용 | 자원·상태와 연구 지표 분리. 전체 기간 요약과 실제 적용 차이, 비교 적합성 추가 |
| [evidence](../server/airm/evidence.py) · [live](../server/airm/live.py) · [conversations](../server/airm/conversations.py) | 실제 버전과 인용·적용을 연결. 대화 및 요청 권한은 별도. 실연동은 관리 허가와 검증 선행 | 기존 인용 경로 재사용. G6에서만 선택적으로 조언 연결 |

### 기존 문서와 충돌하거나 확장되는 부분

1. **점유**. [V1 §9.1·9.3](V1.md)에는 작업 중 12월 25일 일반 연구용 예외가 반영됐다. 초기 유휴 전제와 [이전 점유 시험](VALIDATION.md)의 `busy` 대기는 당시 양식에 한해 해석한다. [고정 CUDA 양식](../server/airm/training.py), B4 진단, 한시 공존 시험 권한은 일반 연구 정책과 분리한다. 시험 수치·두 건 허가·실행 제한을 일반 작업에 이식하지 않는다.
2. **재시도**. V1 §9.2·§11에서 종료 뒤 재실행은 사용자가 새로 확인한다. G4만 **조건별 사전 위임**을 새 동의로 인정하는 확장이다. 도입 전·위임 없음·범위 초과는 수동이다. 동일 ID 재시작 금지와 미확정 보류는 예외가 없다.
3. **재현과 평가**. 지금 `results.compare`는 평가 규격이 맞으면 차이를 계산하고 지정된 기준과 방향·임계값으로 가설을 판단한다. 새 흐름은 통제변수 차이를 추가 판정한다. 기존 수치·기록은 변환하지 않는다. G2에서 수동 추천을 쓴 실행의 등급부터 적용하고 G3에서 자동 시도까지 확장한다.
4. **실행 중 변경**. 현재 runner의 제한 초과 처리는 강제 종료일 수 있다. 중간 저장·실시간 배치 변경을 지원한다고 간주하지 않는다. 도중 조정은 G5에서 별도 계약을 검증한 코드에만 열린다.
5. **외부 연동**. [README §9](../README.md#9-codex-실연동-준비)의 설치판·격리와 기존 시험 동의는 연구 코드 분석 허가를 포함하지 않는다. G6 전에는 로컬 분석으로 완료한다.

## 2. 구조와 대안

| 안 | 신뢰성과 권한 | 구현·운영 및 자원 | 결정 |
| --- | --- | --- | --- |
| 기존 작업자 + 로컬 규칙 + 선택적 훈련 어댑터 | 슬롯·입력·감독 재사용. 미지원 스크립트에는 관측만 가능 | 낮은 상주 비용, 계측 규약·경계 시험 필요 | **채택**. 단일 장치에 충분 |
| 에이전트가 로그를 계속 보며 직접 수정·재시작 | 대화 지연·단절·전송·권한·중복 실행 위험 | 모델 사용량과 컨텍스트 지속 증가 | 제외. 오프라인 규칙이 모르는 오류는 사용자 요청 시 분석 |
| 별도 튜닝 데몬·범용 HPO 또는 모든 프로젝트에 훈련 프레임워크 강제 | 실행 소유자 중복, 내부 재시도·환경 경계 문제 | 추가 런타임·DB·프로젝트 이식 비용 | 다중 GPU·목적함수 탐색 요구가 커질 때 후보 생성만 재검토 |
| 상시 CPU/NVMe 오프로딩 | 메모리 부족을 호스트·디스크로 옮길 수 있음 | RAM·I/O·환경 의존과 저장 비용 | 큰 모델을 꼭 써야 하고 실측상 이득이 있을 때 별도 프로필로 검증 |

```text
PC / iPhone → FastAPI 인증·영수증 → SQLite 프로젝트·버전·위임·실행
                    ↓ 읽기 전용 분석               ↕ 기존 worker / scheduler
          모델 정보·과거 관측·자원 예산 → 후보 결정 → 단일 슬롯 → systemd supervisor
                    ↑                                       ↓
          최종 요약·오류·비교 ← 종료 대조 ← NVML·cgroup + 격리한 연구 Python
                    ↕                                     /out (실행별)
          선택적 조언·근거 연결                       /code /data /packages (읽기)
```

**새 책임은 작게 시작한다.** `server/airm/gpu_profile.py`는 표본·보고서 해석과 요약, `gpu_planner.py`는 입력 검증·예측·후보 선택의 순수 계산을 맡는다. G3부터 `gpu_plans.py`에 API와 위임 상태·발급 트랜잭션을 둔다. 기존 모듈이 감독·보관·수집·상태 변경을 계속 소유한다. 연구용 어댑터는 프로젝트가 선택한 라이브러리·예제 코드이며 서버 프로세스는 torch나 연구 모듈을 import하지 않는다. 기술 이름과 경로는 구현 제안이다.

## 3. 실행 정책과 자유도

**설정 변경 권한**, **공존 방식**, **조언 사용**을 분리한다. 화면에는 다섯 가지 빠른 선택을 두되 충돌 시 아래 축과 잠금 내역을 보여 준다.

| 빠른 선택 | 결정 규칙 | 정보 부족·실패 시 |
| --- | --- | --- |
| 자유 실행 `free`, 기존 기본 | 사용자 원안 그대로 기존 batches로 제출. 프로필 불필요. 경고를 보아도 진행 가능 | 사용자가 정한 시작 하한·제한과 기본 안전 검사는 유지. 자동 변경·시험·재시도 0 |
| 자동 최적화 `auto` | PC가 등록한 후보와 해당 실험 위임의 교집합만 사용. 기본 목표는 안전 여유 안의 검증된 처리량 | 위임이 없으면 추천만. 지원하지 않는 변경은 대기·검토, 자동으로 자유 실행하지 않음 |
| 에이전트 최적화 | `auto` 또는 추천에 `advice=agent`를 붙인다. 제안 검증 후 사용자가 위임한 후보에만 영향 | 전송·분석 불가면 로컬 근거만 사용. 에이전트가 필요하다고 지정한 제안 채택만 보류 |
| 재현성 우선 `reproduce` | 코드·환경·실제 레시피·입력·시드·장치·정밀도·배치·커널 조건 고정. 조건이나 자원이 맞을 때까지 대기 | 대체 후보·자체 시험·자동 재시도·온라인 조절 없음. 필요량 미상은 사용자 하한 또는 검증 요구. 비결정 요소 표시 |
| GPU 독점 | 위 설정에 `sharing=exclusive`를 겹치는 선택 | 기존 엄격 검사와 실행 중 외부 계산 시 자기 실행만 중단. 다른 프로세스나 OS 실행을 봉쇄하는 기능은 없음 |

- **일반 공존**. `available`은 UUID와 NVML 측정이 유효하고 free가 양수이면서 `min_vram_mib` 이상이면 시작 가능하다. raw `busy`도 가능하다. 외부 앱 이름 확인, 낮은 사용률 유지, 별도 허용 목록을 요구하지 않는다. `desktop`은 PC 선택 시 시작 전에 경량 데스크톱 신원과 부하 구간을 확인하고, 시작 후에는 공존 경고로 처리한다. `exclusive` 강제 양식을 모바일에서 완화하지 않는다.
- **제한 없음**. 일반 연구에서 시작 하한 0, 시간·서비스 RAM·실행 VRAM 상한은 명시적 `null`로 해제 가능하다. 필드 생략은 등록 기본값을 따른다. `headroom_mib`는 최적화 후 남겨둘 여유로 별도이며 0 가능하다. 시도 횟수는 자동 실행 권한이라 무제한으로 풀지 않는다. 권한·입력·장치 불명, 0바이트 여유, 중복 방지는 항상 검사한다.
- **감시의 성격**. `memory_limit_mib`와 `vram_limit_mib`는 자기 서비스의 표본 기반 중단 조건이다. 빈 VRAM 선점이나 강제 하드 쿼터를 약속하지 않는다. `timeout_s`는 개별 실행 시간이다. 제한을 지정하면 기존 감시 실패 처리까지 사전 표시한다. 신규 권고가 사용자의 상한을 조용히 지우거나 늘리지 못한다.
- **위임 범위**. 프로젝트·등록 범위 해시·버전·기기·원래 조건·프로필·허용 후보·시도별 최대 시간과 수·유효 기한·재개 방식·독립변수를 한 번에 검토한다. 일반 로그인 만료는 수락한 작업을 지우지 않는다. 권한 기한과 철회 점검은 미발급 계획과 대기·예약된 시도에도 적용한다. 작업자의 종료 요청 이후에는 새 발급·서비스 생성을 시작하지 않는다. 권한 철회, 프로필 폐기, 프로젝트 보관, 유효 기한, 재부팅은 §7에 따른다. 연구 저장소 변경, 모델 전송, 실험 제출, 제품 안의 Codex 요청 승인은 서로 대체할 수 없다.

## 4. 어떤 연구 코드를 이해할 수 있나

| 수준 | AIRM 입력과 신뢰도 | 허용 행위 |
| --- | --- | --- |
| L0 일반 스크립트 | 등록 경로·실제 인자·코드/데이터/환경 해시와 외부 표본만 확실 | 기존 실행·로그·자원 요약·경고. 코드에 `batch_size`가 보여도 자동 변경 금지 |
| L1 명시한 양식 | PC가 등록한 파라미터 의미·유한 후보·shape 정보. 과거 실측 또는 분석 추정 | 실행 전 비교·권고, 사용자가 직접 선택한 양식 제출. 재현 모드 대기 가능 |
| L2 계측 훈련 | L1 + 검증된 단계·실제 설정·실패 보고, 부작용 없는 시험 경로 | 위임한 사전 시험과 새 실행 간 선택. G4는 명시적으로 처음부터 다시 시작할 수 있는 경우 |
| L3 복구 가능 훈련 | L2 + 상태 저장·복원·경계 변경 계약과 연속 실행 대조 통과 | G5에서 승인된 재개, 별도 검증 후에만 도중 변경 |

### 4.1 입력 계약

PC에서 등록한 `research`의 **기존** 파일과 실행 인자 안에서만 의미를 부여한다. 별도 `gpu_profile`은 프로젝트·revision·scope_hash에 붙이는 불변 메타데이터다. venv·입력·명령·권한을 추가하지 않는다. 아래는 제안 스키마의 작은 예다. 값은 합성이며 기존 예제 파일에 이 필드가 있다는 뜻은 아니다.

```json
{
  "schema": 1,
  "level": "L2",
  "workload": "transformer",
  "model": {"total": 100000000, "trainable": 100000000, "weights": "fp32", "grads": "fp32", "master": "none", "optimizer": "adamw_fp32", "autocast": "bf16"},
  "shape": {"unit": "samples", "tokens_max": 512, "vocab": 32000, "valid_tokens": "loss_mask"},
  "bindings": {"micro": "mb", "accum": "ga", "purpose": "phase"},
  "pairs": [[1,16],[2,8],[4,4],[8,2]],
  "effective_batch": 16,
  "fixed": ["lr","seed","tokens_max","optimizer","autocast","dataset","split"],
  "loss_reduction": "sum_over_valid_tokens",
  "probe_value": "probe",
  "train_value": "train",
  "report": "airm-training-v1",
  "restart": "from_start"
}
```

- 이 예에서 `mb, ga, phase`는 해당 연구자가 PC 양식에 미리 등록했다고 가정한다. `phase`가 없다면 해당 프로필로 사전 실행하지 않는다. 일반 인자 배열·공백·빈 문자열·시드(큰 십진 문자열 포함)·기본값의 타입을 그대로 지킨다. 바인딩은 허용된 값으로만 역직렬화한다. 정수 열거형은 정수, `defaults`는 정확한 문자열을 쓴다. 임의 플래그 추가, 중복 옵션, 환경 변수 주입, 셸 해석, 경로 교체를 금지한다.
- 자동 경로는 등록 템플릿과 일치하고 각 자동 변수의 의미가 유일한 경우만 허용한다. 자유롭게 편집한 추가 인자가 같은 옵션을 덮을 수 있으면 L0로 내리고 수동 확인한다. 연구자가 지정한 독립변수, 비교군 간 계획된 차이, 데이터·평가·시드·모델 목적, 미분류 변수는 잠근다. `phase` 변경은 격리된 사전 시험에만 허용한다.
- 모델·입력 정보는 출처를 `declared / static / adapter / measured / inferred / unknown`으로 필드별 기록한다. 선택된 소스의 AST와 안전한 설정만 정적으로 읽어 entry·argparse·모델 후보·루프·갱신 위치를 찾는다. 코드 실행·동적 import·pickle 역직렬화·임의 YAML 태그·모델 다운로드 없음. 동적 분기, 공유 파라미터, lazy 모듈, 스트리밍 자료의 최대 길이는 추정 불가일 수 있다. 확정 전 실행 후보에 쓰지 않는다.
- 선택적 어댑터가 **허용된 별도 실행 안에서** 실제 저장소별 파라미터·gradient·옵티마이저 상태, dtype, 마스크·토큰·객체 수·해상도 상한과 단계별 피크를 보고한다. 등록한 분할 밖 데이터는 쓰지 않는다. 시험은 학습용 입력과 사전 지정한 검증 메모리 경로만 사용한다. 테스트셋 결과로 후보를 고르지 않는다.

### 4.2 환경과 권한

현재 `catalog.research_data`의 프로젝트 data와 명명한 외부 입력 사본, `research.environment/runtime`의 Python·패키지 목록·site_hash·mount_hash, 실제 argv·cwd·script와 `jobs.verify_inputs`를 사용한다. 실행 때 의존성을 해결하지 않는다. torch·드라이버·CUDA·확장 버전·빌드 대상·라이브러리·커널·결정론 설정이 미상인 경우 근거 수준을 낮춘다. 환경·파일·지침이 바뀌면 기존 대기 건은 보류한다. 새 의존성은 사용자가 별도 환경에서 검증하고 새 등록과 버전으로 시작한다.

대용량 모델은 이미 허용한 로컬 파일만 읽는다. 입력 사본·결과·복원용 복사·백업을 위한 저장 공간과 해싱 시간을 먼저 내역화한다. 과거 검증이 있더라도 시작 전 필수 해시 검사는 생략하지 않는다. 준비·큐 대기·연산·결과 회수 시간을 분리한다. 미지원 런처, 다중 GPU, 네트워크·새 패키지·JIT 캐시 쓰기가 필요한 최적화는 호환성 문제로 돌려준다. 사본 밖 쓰기나 샌드박스 완화로 해결하지 않는다.

## 5. 추천과 사전 시험

### 5.1 관측 단위

1. `devices.probe`의 장치 UUID·총량·free·전체 부하·온도·오류, `devices.sample`의 `run_vram_bytes`, `external_count`와 얻을 수 있을 때만 `external_vram_bytes`를 분리한다. PID와 시점별 cgroup 소속을 대조한다. 외부 프로세스명·원시 PID는 새 요약에 저장하지 않는다. GPU 전체 점유에서 자기 실행량을 뺀 값은 드라이버·그래픽도 포함할 수 있다.
2. 실행별 `resources.jsonl`을 한 줄씩 읽어 `run_id`, 부팅·서비스 귀속, 단조 시각 증가, `started_ns ≤ mono_ns ≤ ended_ns`, 장치·바이트 범위와 오류를 검증한다. 표본별 자기 PID의 **동시 합의 최대**를 구한다. PID별 서로 다른 시점의 최대를 합치지 않는다. 실행 전후 표본은 별도 표시한다. 0은 관측 가능한 목록에 명시된 0에만 사용한다. 빈 목록·하나라도 불명인 PID 합계·조회 실패는 결측이다. 구간 밖·타 실행·역행·손상은 무시해 통과시키지 않는다. 최대 시점은 최초 동률 표본의 시작 대비 단조 시간 차로 기록한다.
3. `scope=service_cgroup`의 `memory_bytes` 최대와 CPU 증분, 가능하면 `memory.peak`와 `memory.events`의 oom/oom_kill 전후 증분을 별도 기록한다. service에는 감독과 파일 캐시도 포함될 수 있다. 호스트 `MemAvailable`와 읽을 수 있는 cgroup 조상의 유한 한도 잔량, 사용자 한도 중 작은 값을 RAM 예산으로 잡는다. 서비스 생성 전 실제 상위 한도를 확인할 수 없으면 미상으로 표시하고 RAM 의존 자동 오프로딩은 금지한다.
4. 표본 수·결측 수·최대 간격(시작부터 첫 관측, 마지막부터 종료까지 포함)·최소 여유·표본 최대·측정 출처를 반환한다. 0.4초 대기는 조회 비용을 포함한 보장 주기가 아니다. 실시간은 최근 창, 종결은 파일 전체를 사용한다. 마지막 미완 줄은 실시간만 보류한다. 종결 후 손상은 `invalid`다. 유효한 실행 구간이나 해당 로그가 없으면 `missing`, 귀속 혼선·구문 손상이면 `invalid`, 그 외 결측·공백·표본 부족은 `partial`, G3의 시간·귀속 기준이 모두 맞으면 `complete`다. 표본 품질과 별도로 보고서·단계 일치를 검사한다. 피크 근거가 약해도 기존 연구 결과를 새 요약 계산 실패만으로 무효화하지 않는다.
5. 훈련 코드가 가능하면 [할당 최고치](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.memory.max_memory_allocated.html)·예약 최고치와 실제 처리 개수·경과 시간을 보고한다. 계측 구간을 명시하고 CUDA 동기화는 계측 경계에서만 한다. reset 전까지의 전체 최대도 보존한다. 바깥 표본과 합산하지 않는다. 처리량은 같은 구간의 완료 샘플 또는 유효 토큰 수 ÷ 초다. 벽시계 전체와 워밍업 제외 구간, OOM·건너뛴 step·재수행량을 분리한다.

### 5.2 예산과 예측

`F`는 직전 유효 free 바이트의 최솟값이다. G2 미리보기의 단일 시점 관측은 참고용이다. G3 자동 배정은 예를 들어 최근 3초 내 같은 부팅·UUID의 3표본을 사용하고 마지막 관측은 기존 `desktop.MAX_GAP` 이내여야 한다. 값이 부족하면 해당 GPU 작업만 보류하고 다음 tick에 갱신한다. 워커를 수초 동안 잠재우지 않는다. `desktop/exclusive`는 기존 확인 구간도 충족해야 한다.

```text
M = min_vram_mib × 2^20          V = vram_limit_mib × 2^20 또는 ∞
H = headroom_mib × 2^20          C = max(0, min(V, F − H))
입장 조건 = 기존 권한·공존 검사 통과 AND F > 0 AND F ≥ M
자동 실행 조건 = 입장 조건 AND U(candidate) ≤ C AND RAM·저장·시도 예산 충족
```

`M`은 **시작 시 총 여유 하한**, `H`는 **예측 사용 뒤 남길 여유**, `V`는 **실행분 상한**이다. M을 다시 차감하지 않는다. 예시 F=7,000 MiB, M=4,096, H=768, V=6,000이면 C=6,000 MiB다. H는 사용자가 정한다. 자동 모드의 최초 제안 768 MiB와 아래 보정률은 검증 전 공학 가정으로 표시한다. 자유 실행에는 이 권고식을 강제하지 않는다.

| 근거 | 추정 규칙 | 자동 사용 |
| --- | --- | --- |
| 정보 없음·정적 추정 | [항목별 계산](GPU_RESEARCH.md#21-항목과-피크)으로 상태 바닥값을 구한다. 활성값은 층별 저장 텐서 수 × dtype × shape를 생존 구간별로 합산한다. 미확인 항목은 미상으로 표시한다. | 알려진 하한이 C 초과면 후보 제외. 미상은 최대치 0으로 채우지 않는다. 원칙적으로 추천만 가능 |
| 호환 이력 1~2개 | 같은 후보의 완전 표본·단계 보고가 있으면 잠정 상단 U를 만든다. 없으면 관측 하한만 제시한다. | 안전을 증명하지 못하므로 사전 시험 후보에 사용. 현재 위임한 대표 시험이 통과한 경우에 한해 그 후보를 본 실행 후보로 인정 |
| 같은 후보의 최근 완전한 독립 성공 3개 이상 | 최근 20개 이내에서 동일한 키의 최대치와 과거 양의 예측 오차를 사용한다. 성능은 워밍업 제외 처리량 중앙값과 범위로 표시한다. | 최근 실패·환경 변화가 없고 허용 shape 범위를 포함할 때만 같은 후보 재사용. 자동 실행 금지 조건이 우선 |
| 배치만 다른 두 점 이상 | `peak ≈ a + b × micro`, b는 양의 구간 기울기 중앙값, a는 관측 잔차 상단과 상태 바닥 중 큰 값. 형상 구간을 넘지 않고 내삽만 한다. | 시험 순서 추천 전용. 기울기 반전·커널 전환·표본 부족이면 모델 폐기 |
| OOM·실행 제한·중단 | 실패 단계·실패 할당 요청·당시 여유·동시 부하·가드 원인과 실패 후보 보존 | OOM은 용량 부족 경고 자료다. 실패 직전 값으로 성공 상단을 내리지 않는다. RAM 제한과 외부 부하는 GPU OOM 학습 표본에서 제외 |

**보정 규칙 v1**. 후보별 `P`는 실행 중 NVML 동시 합 최고치와 어댑터의 전체 예약 최고치 중 큰 값이다. 둘은 다른 계측이고 합치지 않는다. `U = ceil_MiB(max(상태 바닥, max P) + max(256 MiB, 0.10 × max P, 최대 양의 오차))`를 바이트로 환산한다. 오차는 과거 실행 직전 동결한 U를 실제 P가 초과한 양이다. 첫 실행에는 오차 항만 생략한다. U는 통계적 신뢰구간이나 보장이 아니다. NVML보다 예약 피크가 높고 비관리 할당이 크면 독립 표본 검사를 거쳐도 저평가할 수 있다. G3 최초 기본은 유효 시간 표본 ≥3개, 양수 귀속, 최대 공백 ≤1.5초, 단계·실제 설정 일치, 미해결 오류 없음이다. 품질 미달은 보고 전용이다. 짧은 실행이 기준을 못 채우면 추측하거나 관측을 늘리려 임의로 훈련을 반복하지 않는다.

**이력 키**는 프로젝트와 실제 revision/입력·모델 가중치 해시, 양식·실제 인자와 바인딩, 코드·데이터·분할·전처리·shape 구간, dtype·optimizer·PEFT·커널·환경 해시, 장치 UUID·드라이버, 어댑터·단계 범위·정책 버전이다. 시드·누적·시작 상태도 기본 분리한다. 배치 내삽 때만 해당 두 제어 필드를 분리한다. 시험과 본 학습·재개를 식별하며 시험은 장기 성공 이력 개수에 넣지 않는다. 동일 실행 복제·모의·부분값·타 프로젝트·다른 버전 결과는 자동 학습에서 제외한다. 다음 실행 전에 사용한 실행 ID와 예측을 고정하고 종료 뒤 잔차·과소 예측률·OOM 빈도를 누적한다. 새 OOM이나 U 초과가 있으면 해당 후보·조건을 자동 재사용하지 않고 새 검증을 요청한다. 이미 성공한 더 작은 별도 후보를 선택하는 것은 가능하다.

### 5.3 후보 선택과 시험 예산

1. 목적과 잠근 변수, 모델 방식·데이터 순서·loss 분모·입력 상한·평가 주기 일치를 먼저 검사한다. 샘플 기준 유효 배치 E이면 `micro × accum = E`를 만족하는 등록 쌍만 남긴다. 토큰 기준은 미리 묶은 같은 유효 토큰 집합을 분할할 때만 허용한다. 마지막 불완전 묶음의 drop/가중치/step 규칙도 일치해야 한다.
2. 이력과 예산으로 불가능한 후보를 지운다. 재현 모드는 원안 하나만 두고 같은 검증 이력의 필요량 또는 사용자가 명시한 필요량을 대기 기준으로 고정한다. G2는 대기 조건을 안내하고 G3부터 실제 대기 계획으로 수락한다. 단일 원안 재현에는 L1도 허용하되 기계가 확인하지 못한 실제 훈련 조건은 미확인으로 남긴다. L1 재현은 기존 지표·출력·환경 검사를 통과하면 실행 완료로 기록하되 L2 이상에서 요구하는 내부 동등성을 주장하지 않는다. 승인된 프로필의 예측치가 없으면 **미측정 시험 허용**을 별도 체크한 경우에만 가장 작은 후보를 시험한다. 상태 하한, 모델 적재 추정과 양의 여유는 여전히 검사한다. 자유 실행을 대신 제출하지 않는다.
3. 첫 시험은 가장 가까운 검증 후보 또는 최소값, 다음은 상위 인접값·배수, 실패하면 남은 구간의 중간 허용값 순서로 선택한다. OOM 이후 더 큰 값을 시험하지 않는다. 불규칙한 크기·비단조 결과는 상한 검색을 멈추고 이미 통과한 값만 비교한다. **시험한 범위의 최대 성공값**과 **추천값**을 구분한다.
4. 시험마다 새 묶음과 run을 발급한다. 모델 적재 → 대표·상한 입력의 누적 전체 → 실제 첫 optimizer 갱신 → 워밍업 이후 최소 두 갱신 → 필요한 검증·저장까지 수행하도록 어댑터와 계약한다. step별 동기화 과용을 피하고 최대 입력·optimizer 상태 생성·유효 step을 확인한다. EMA·지연 초기화·긴 생성·재개 등 미포함 단계는 표시하고 해당 경로를 자동 승인하지 않는다. 시험 프로세스에서 생성한 상태나 sampler 위치를 본 학습에 승계하지 않는다.
5. **기본 위임 0회**. 사용자가 고를 초기 예는 시험 3건, 한 건 120초, 시험 전체 300초, 본 실행 1건 + 실패 후 최대 1건이다. 잔여 시간보다 새 시험의 최악 시간이 크면 줄여서 표시한 타임아웃을 적용하거나 중지한다. 시험 기한은 사용자 조건의 더 짧은 한도를 우선한다. 모델 적재 시간과 최소 구간을 담지 못하면 검토로 전환한다. 일반 본 실행에는 이 시험 제한이 없다.
6. 통과한 후보 중 같은 단위와 구간에서 유효 처리량이 높은 순서로 고른다. 최고치와 5% 이내면 예측 여유가 큰 쪽, 다음은 원안에 가까운 순, 마지막은 후보 해시 순으로 정한다. 처리량 측정이 불가능하면 더 큰 여유를 택한 이유를 표시한다. 예상 종료는 남은 유효량/처리량 + 검증·저장 비용으로 범위를 제시한다. 가설의 평가 점수로 탐색을 최적화하지 않는다.
7. 시험을 모두 썼을 때 통과 후보가 있으면 허용한 본 실행만 진행하고, 없으면 `review`로 간다. 수락 이전 실행 건수와 재시도 횟수를 표시한다. 각 시도는 발급 때 차감해 시작 0회인 예약 실패도 자동 반환하지 않는다. 실행 중 더 유리한 후보가 생겨도 발급된 계획은 고정한다.

예를 들어 P가 4,900/5,600 MiB이면 오차가 없을 때 U는 5,390/6,160 MiB다. C=6,000에서 두 번째는 더 빨라도 제외한다. 두 번째가 이미 성공한 이력이라는 사실만으로 현재 예산을 넘지 않는다.

## 6. 학습 중 감시와 오류 복구

### 6.1 연구 프로그램과의 계약

자유 실행에는 신규 필수 파일이 없다. L2 이상은 기존 `AIRM_RUN_ID`, `AIRM_OUTPUT=/out`, `AIRM_EVALUATION`에 더해 서버가 검증한 `AIRM_GPU_SPEC`(schema·purpose·시도 번호·계획 해시·허용된 적용 쌍·보고 버전)만 받는다. 실행용 비밀·예약 토큰·호스트 경로는 전달하지 않는다. 측정값을 보내기 위해 소켓이나 DB 쓰기 권한을 주지 않는다.

| 파일과 작성자 | 최소 내용과 쓰는 시점 | 검증자와 소비 |
| --- | --- | --- |
| 감독의 `runs/<run_id>/resources.jsonl` 및 기존 실제 명세·종료 증거 | 단조 시각과 실행·장치·서비스·오류. 명세에는 실제 env, argv, revision, plan_hash, 부팅·invocation 포함 | 기존 종료 복구가 우선. 훈련 보고가 이를 덮어쓸 수 없음 |
| 연구 프로그램의 `out/airm-steps.jsonl` | schema=1, run_id, plan_hash, seq(1부터 증가), phase, update, micro, accum, valid_units, unit, elapsed_ms, allocated_peak_b, reserved_peak_b, optimizer_applied, shape_bucket. 시퀀스별 완료 구간과 변경 경계를 기록 | 완전한 줄만, 구간 중복·역행·누락 표시. 단계값은 자체 보고다. 실시간 경고 외의 결정은 봉인본으로만 |
| `out/airm-report.json` | schema, run_id, plan_hash, purpose, actual_config, framework·device, 단계별 요약, 전체 피크, 유효 갱신 수, 마지막 seq, status, failure 또는 null, checkpoint_manifest 또는 null. 종료 직전 임시 파일에서 원자적 교체 | `results.inventory` 봉인·재대조 후 파싱. 예시 상한 256 KiB, 단계 행 16 KiB. 숫자는 유한·단위 명시, 과대 파일은 실행 근거로 채택 금지 |
| 기존 `out/metrics.json`과 필수 결과물 | 본 학습의 단일 연구 관측과 원래 필수 파일 형식 유지 | `results.collect`의 지표·장치 근거가 유효해야 본 결과. 시험은 §7의 별도 수집 계약을 적용 |

실제 설정에는 모델 식별자, 동결·학습 원소 수, shape 범위, seed, optimizer, dtype, backend, 정규화·클리핑·스케줄러 기준, 적용한 쌍과 구간별 update·sample·token 수를 담는다. 시험과 본 학습은 파일·데이터·모델·optimizer·dtype·shape 상한·누적·검증 및 저장 경로가 일치해야 한다. 시험용 phase와 짧게 제한한 반복 수·시간만 달라도 되는지 등록된 어댑터 버전별로 검증한다. 상한을 보장할 수 없는 무한 스트림이나 특정 길이까지만 본 시험은 그 범위 밖 본 실행을 자동 승인할 수 없다. 인자와 실제 적용이 다르면 `config_mismatch`로 다음 발급과 확정 비교를 차단한다. GPU 보고가 불완전한 본 실행은 기존 지표 수집 결과를 보존하고 자동 검증은 `unverified`로 둔다. 외부 제어를 감추는 프레임워크의 자체 재시도·자동 배치 탐색은 L2 검증 때 끈다. 같은 OS 사용자가 신뢰한 코드라는 기존 전제를 유지한다.

### 6.2 실행 중 조절의 한계

| 상황 | 실행 중 가능한 대응 | 재시작·비교 영향 |
| --- | --- | --- |
| 새 외부 프로그램·전체 부하 상승 | 기본 공존은 관찰과 경고. 여유가 H 아래인 유효 표본 3회 연속이면 압박, H+256 MiB 이상 3회 연속이면 해제하는 초기 규칙. 누락 시 연속 횟수 초기화 | 알림만으로 학습을 끊지 않는다. 독점·명시 제한은 기존 guard 우선. 다른 작업에 신호 전송 금지 |
| RAM·VRAM 경계 접근 | 최근 추세와 다음 단계 이력으로 경고. L3에서만 검증된 경계에 저장 요청 가능 | 경고와 제한 초과 구분. 긴급 종료가 저장보다 먼저일 수 있음. 단계 중간 저장은 재개 불가 |
| micro·accum 쌍 변경 | G5 별도 동의 시 **완료된 optimizer update 뒤**, 누적 잔량 0, 다음 동일 샘플 묶음 전에만 축소. 첫 버전은 새 프로세스에서 적용 | 실제 변경 구간과 적용 거절도 기록. BN·dropout·순서 차이는 통제 변수에 반영 |
| AMP·optimizer·양자화·체크포인팅·컴파일·오프로딩 | 첫 버전 도중 전환 없음. 초기화·상태 형식과 커널 변경 필요 | 새 계획과 검증. 정밀도·optimizer는 독립 조건, 호환성이 입증되지 않은 상태 복원 금지 |
| 해상도·길이·데이터·학습 대상·LoRA·모델 크기·목표 | 자동 전환 금지 | 새 연구 분기, 연구자가 조건·평가·가설을 재설정 |

G5 선택 구현에서는 미리 동의한 쌍과 경계 규칙을 훈련 코드가 직접 적용하도록 우선한다. 감독이 외부 압박을 전달해야 한다면 감독 전용 디렉터리를 **읽기 전용** `/control`로 제한 마운트한다. 파일 하나를 원자 교체해 `{run_id, plan_hash, seq, action, candidate_id, valid_until_update}`를 게시한다. action은 `save_and_exit` 또는 `shrink_next`만, 응답은 다음 단계 행에 수신 seq·적용 update·거절 사유를 담는다. 불일치·만료·중복은 무시한다. 응답 불명은 적용으로 간주하지 않는다. 기존 heartbeat 파이프는 제한 감시 전용으로 유지한다. 이 단방향 연결의 격리·재시작·변경 이력 검사가 끝날 때까지 비활성화한다.

### 6.3 원인 분류와 다음 행동

판정 순서는 종료 확정 → 감독의 제한 사유와 OS 근거 → 검증한 어댑터 오류 → 로그 단서다. [PyTorch 예외](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.OutOfMemoryError.html)와 [예외 처리 시 메모리 참조](https://docs.pytorch.org/docs/2.16/notes/faq.html)를 참고한다. 같은 프로세스에서 실패한 step을 그대로 다시 부르지 않는다. 현재 `results.collect`는 metrics가 없으면 `occupancy.evidence`까지 도달하지 않을 수 있다. 새 분류기는 지표 수집과 별개로 봉인한 보고서·자원 이력·종료 증거를 대조한다. metrics 부재 자체는 CUDA 오류의 증거도, 오류 보고를 폐기할 이유도 아니다.

| 근거 | 분류 | 후속 |
| --- | --- | --- |
| 서비스·부팅·종료·파일 증거 상충 또는 살아 있는 자손 | `unknown` 또는 아직 실행 중 | 기존 슬롯 유지. §7 복구가 끝날 때까지 CPU·GPU·자동 파생 실행 0 |
| `vram_limit / memory_limit / time_limit / external_compute / monitor_lost`, 자기 cgroup OOM kill 증분 | 정책 중단 또는 호스트 메모리 문제 | 첫 사유 보존, GPU OOM 재시도 금지. 호스트 한도와 로더 확인 |
| 비정상 종료 + L2의 정확한 CUDA 할당 오류 코드·장치·단계·해시 일치 + 독립 CUDA 사용 근거, 상충 없음 | `cuda_oom_confirmed`는 이 계약에서만 쓰는 운영 분류 | G4에서만 아래 후보를 한 번씩 검토. 할당량·free·reserved 단독으로 확정하지 않음 |
| 로그의 OOM 문자열만, SIGKILL만, CUDA 장치 불법 접근, 드라이버 이탈·ABI 오류, NaN, 디스크·데이터 오류, 원인 혼합 | `suspected_oom / host_oom / runtime / data / numeric / storage / unknown_failure` | 자동 재시도 없음. 근거 위치와 수동 점검 경로 제공. 에이전트 설명만으로 등급 승격 금지 |

`failure`에는 예외 종류·CUDA 백엔드·장치·발생 phase·요청 바이트(알 때만)·직전 할당/예약·마지막 확정 update·마지막 완전 체크포인트 ID를 쓴다. GPU OOM이 보고돼도 종료 0, 잘못된 보고 순서, guard와 충돌하면 검토한다. 일부 API에서 OOM 클래스가 CPU와 공유될 수 있으므로 실제 CUDA 연산 문맥을 확인한다.

- 적재·첫 step의 상태 바닥이 초과하거나 배치 1이면 멈춘다. 입력·역전파 피크면 **같은 유효 배치**의 더 작은 허용 쌍으로 새 실행한다. 시험 OOM은 시험 예산, 본 학습 OOM은 본 재시도 예산에서만 처리한다. 검증·저장·원인 미상은 자동 변경하지 않는다.
- 외부 점유 급증이 겹치면 자원 회복을 먼저 기다린다. 유리한 상태로 돌아와도 동일 후보 재발급은 기본 금지한다. 같은 후보를 다시 원하면 사람이 새로 선택한다. 같은 shape에서 할당량이 계속 증가하면 누수 가능성으로 검토한다. reserved−allocated가 크다는 이유만으로 단편화를 확정하지 않는다.
- 재시도는 슬롯 해제와 이전 서비스 정리 후, 초기 30초 냉각과 새 표본 확인을 거친다. 허용 후보·기한·횟수·원본 보존 중 하나라도 불확실하면 `review`다. 시간이나 메모리 제한을 자동 완화하지 않는다.

## 7. 대기열·위임·재시작

### 7.1 무엇이 한 번만 일어나는가

`gpu_plan_id`는 연구 조건 하나에 대한 요청과 사전 위임이다. 기존 `runs.plan_json`은 **한 번의 실제 실행 명세**다. 자동 탐색도 관련 실행은 모두 `runs`를 통과한다. 처음에는 최적화 계획 한 건에 독립 조건 하나, 기존 종결 실행 기준선 하나만 허용한다. 같은 묶음 내 순번 기준·선행 의존·여러 조건 일괄 실행은 기존 `batches`에서 유지한다. G2에서 여러 조건을 나란히 추천하고 사용자가 선택한 값을 기존 양식으로 제출할 수 있다. 수동 선택의 출처는 §8과 §9의 `gpu_choices`에 별도로 남기며 그 기록에는 파생 실행 권한이 없다. 자동 자식이 선행 실패를 성공으로 바꾸거나 `skipped`를 되살리지 않는다.

| 논리 계획 상태와 전이 | 확정 주체·저장 시점 | 후속 허용 범위 |
| --- | --- | --- |
| `draft` | API가 원안·후보·권한 범위·digest·버전을 한 번 저장 | 실행 금지. 수정은 새 초안. PC·폰에서 같은 초안을 열 수 있음 |
| `draft → pending` | 사용자의 명시적 실행 동의, version과 digest 일치. API가 결정 기기·시각·기한·예산을 한 트랜잭션에 고정 | 한 초안에 수락 한 번. draft 생성과 수락은 별개 |
| `pending ↔ waiting` | worker가 가용량 부족·일시 조회 실패·냉각을 사유와 다음 검사 시각으로 기록 | 실행 미발급, 슬롯 없음. waiting 해소 시 pending으로 먼저 돌린다. 조건별 보류 중 다른 독립 건 진행. 계속 같은 사유면 변경 이벤트 반복 금지 |
| `pending / waiting → review` | worker가 영구적 불일치·허용 후보 없음·검증 자료 부족·시험 소진을 판정 | 자원만 일시 부족하면 waiting을 유지한다. 시작 불가와 재검토를 구분한다. |
| `pending → active` | worker가 승인·범위·예산·환경 재확인 후 새 run과 시도 행·선택 사유·발급 수를 함께 커밋 | 현재 자식 1개만 queued/held/예약 가능. 실제 상태는 자식에서 읽음 |
| `active → pending / completed / review` | worker가 해당 자식 종결·슬롯 해제·서비스 정리·보고 판정 후 그 자식의 처리 완료를 한 번 기록 | 통과 시험·남은 시험·허용된 재시도면 pending, 본 실행 및 근거 유효면 completed, 모순·예산 부족·허용 밖이면 review |
| `draft / pending / waiting / active → stopped` | 사용자 중지·기기 철회·프로필 폐기·위임 만료가 먼저 확정된 시점 | 추가 발급 금지. 소비 전 시작권은 차단. 이미 소비한 본문은 종료까지 추적. ‘추가 실행 중지’와 ‘현재 실행 종료’를 화면에서 구분 |
| `review / completed / stopped` | 자동 진행을 끝낸 기록. 기존 상태를 덮어쓰지 않음 | 재개·범위 확대는 기존 계획을 참조한 **새** 동의. 동일 요청 자동 부활 금지 |

**발급·경합 순서**는 다음과 같다.

1. `Scheduler.tick`의 유휴 조기 반환에 미처리 종결·진행 가능한 GPU 계획을 포함한다. 활성 슬롯 복구와 미귀속 서비스 차단을 우선한다. 미정리 이전 서비스는 `clear_services`와 대조한다. 후보 판정·파일 검사·표본 대기는 SQLite 쓰기 트랜잭션 밖에서 수행한다. 아직 새 자식을 발급하지 않은 위임은 계획 표에서만 검사한다. 기존 `control.paused`와 미귀속 서비스 차단을 모든 발급에 적용한다. 기존 대기열에 한 tick당 새 자식 최대 한 건만 뒤에 붙인다. 대기 계획끼리는 다음 검사 시각과 마지막 발급 시각, ID로 순서를 고정한다. 대기 중인 CPU를 건너뛰어 연속 시험하지 않는다.
2. `BEGIN IMMEDIATE` 안에서 프로젝트 활성·scope_hash·profile·수락 기기·boot·정지·만료·부모/시도 버전·승인 digest·미처리 자식 없음·남은 예산을 다시 검사한다. `plan_for`로 실제 Condition을 조립하고 `jobs.add_batch`로 단일 run을 만든다. 선택한 쌍·근거 스냅샷·시도 번호·예산 소비와 유일한 결정을 같은 커밋에 둔다. 발급 후 응답이 없어도 먼저 DB에서 해당 계획과 시도 번호를 찾는다. 실행별 `device_id`는 수락 기기를 사용한다. `add_batch`가 매번 프로젝트 version을 올린다. 작업자는 발급 직전의 최신 행을 읽고 CAS를 사용한다. 승인 당시 프로젝트 version과의 영구 일치를 요구하면 자기 첫 시험이 두 번째 시험을 무효화한다. 승인 효력은 불변 scope·revision·profile·정책과 기기 상태로 재검증한다. 첫 train은 probe를 `retry_of`로 가리키지 않는다. retry/resume은 직전 본 시도 ID를 가리키며 사용자가 고른 기존 baseline_id는 바꾸지 않는다.
3. `plan_json.gpu`는 서버만 붙이는 버전 필드다. `gpu_plan_id, ordinal, purpose, profile_hash, consent_hash, candidate_hash, prediction_hash, resume_hash?`를 포함해 최종 `plan_hash`를 계산한다. `jobs.verify_research`는 원래 양식을 재구성한 뒤 결합 행·동의·예측에서 이 필드를 재생성해 전체 해시를 대조한다. 반대 방향으로도 검사해 태그만 제거한 실행을 막는다. 구 실행은 키 자체가 없어 직렬화와 해시가 같다. 기존 순수 재구성 함수에 검증된 결합 자료를 전달하고, DB가 필요한 호출부에서 프로젝트·계획·시도 행을 한 스냅샷으로 읽는다. 발급용 명세·응답 본문을 실행 중 변한 UI 버전으로 다시 계산하지 않는다.
4. 기존 `readiness → reserve → units.start → bind → consume`을 따른다. `reserve`와 `consume`은 각각 해당 위임·기기·시도·미소진 상태를 다시 확인한다. 감독이 시작 직전 새 장치값으로 예산·환경을 재검사한다. 이미 발급한 조건이 맞지 않으면 예약 전 `held(insufficient_memory)` 등으로 유지한다. 사용량·메모리 보류는 후보별이며 다른 조건에 적용하거나 장치 전체 부정 캐시로 확대하지 않는다. 예약 뒤 시작 불가는 기존 종료 절차로 시작 0회를 기록하고 검토한다. 같은 run의 인자 재작성은 없다.
5. 시작권 소진 커밋 후 본문 실행은 최대 1번이다. `starting → running → finalizing` 뒤 서비스·자손 소멸과 종료 근거를 대조하고 `scheduler.finalize`가 종결·산출물·측정 요약·슬롯 해제를 함께 확정한다. 종결값은 기존 `succeeded / failed / interrupted / cancelled / skipped`다. 원인 미확정은 `unknown`과 슬롯 유지다. 정리까지 확인한 다음 tick이 부모를 한 번만 진전시킨다. `stopped`가 먼저면 결과만 추가한다.
6. `purpose=probe`는 **같은 격리·GPU 근거·봉인 검사**를 적용하고 일반 metrics 의무만 전용 보고서·실제 update·단계 범위 검증으로 대체한다. `collection=null, metrics=null`, 별도 `probe_status=passed/failed/unverified`를 쓴다. `passed`는 정상 종료와 검증을 모두 요구한다. 시험은 일반 성공률·가설·기준선·의존성·논문 성능 결과에서 제외하고 내역은 보인다. 기존 submit에서 probe를 baseline으로 지정하거나 `/retry`로 위임 태그가 있는 계획을 복제하는 우회를 거부한다. 본 학습의 수동 재실행은 원안을 새 양식에 채워 사용자가 다시 제출한다.

### 7.2 중단 지점별 처리

| 중단 위치 | 재조회할 근거와 처리 |
| --- | --- |
| 브라우저·통신·API 재시작 | operation과 계획·시도 버전, 최신 snapshot부터 읽는다. 응답 불명은 재전송하지 않는다. 앱 복귀나 알림 열기로 쓰기 금지 |
| 작업자 이중 기동·발급 직후 장애 | 사용자 잠금·단일 슬롯·유일 인덱스와 시도 행을 대조한다. 열린 자식이 있으면 새 발급 금지. 종결 후 부모 처리 전 장애는 같은 종결 증거만 다시 읽음 |
| 서비스 생성 응답 없음·감독 장애 | 기존 unit·invocation·cgroup·부팅·PID 시작 틱·자식 종료·감독 파일·DB를 대조한다. `unknown`에서 신규 실행 금지. 정리됐으나 종료 증거가 없으면 기존 규칙의 interrupted/failed로 기록하고 자동 재시도하지 않음 |
| PC 재부팅·시각 이상 | 기존 `boot_check`와 대기열 일시정지 유지. 다른 부팅의 위임은 추가 발급 금지. 이전 실행부터 복구하고 미시작 자동 자식은 차단한다. PC의 `queue/resume`은 이전 위임 재승인이 아니다. 기한 계산은 같은 부팅의 경과 시간과 절대시각 중 빠른 만료 적용 |
| 실행 권한 철회·프로필 폐기·개별 취소 | `jobs.revoke / block`과 계획 중지를 한 트랜잭션으로 연결한다. 미예약은 cancelled, 예약·미소진은 첫 차단 사유와 슬롯 유지 후 정리, 소진 뒤는 추적. 현재 자식 수동 취소는 추가 자식을 만들지 않음 |
| 디스크 부족·손상 | 실행 증거를 확정할 수 없으면 슬롯 유지와 기존 복구. 별도 요약만 실패하면 품질 표시·자동 진행 보류. 용량 확보를 위해 이전 원본이나 체크포인트를 자동 삭제하지 않음 |

### 7.3 체크포인트와 재개

[PyTorch 저장 안내](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)와 [직렬화 제약](https://docs.pytorch.org/docs/2.16/notes/serialization.html)을 적용한다. 재계산을 위한 activation checkpointing만 켜서는 프로세스 종료 뒤 이어서 학습할 수 없다.

1. 어댑터가 갱신을 완료하고 누적 잔량이 0인 경계에서 저장한다. 모델·학습 대상·optimizer·scheduler·scaler·EMA·Python/NumPy/CPU/CUDA RNG·sampler의 다음 샘플과 섞기 순서·worker 상태 또는 재생법·epoch·update·유효 토큰·구간별 설정·원본 run과 버전을 포함한다. 비결정적 스트림, 미복원 prefetch·증강, 외부 부작용은 L3 자동 재개 불가다.
2. 같은 파일시스템의 `/out` 아래 새 세대에 파일을 쓰고 flush·fsync 후 개별 크기·SHA-256·형식·다음 update를 담은 manifest를 마지막으로 원자 교체하고 디렉터리를 동기화한다. 쓰다 남은 파일이나 mtime만으로 선택하지 않는다. 저장 요청에 정상 응답하고 종료하는 약정은 별도 종료 코드와 완료 보고가 모두 맞아야 한다. 예를 들어 코드 75와 `checkpoint_exit`가 일치하면 기존 run은 `failed(exit_75)`, 계획에는 ‘협력 저장 후 종료’로 구분한다. 일반 코드 75는 해당하지 않는다.
3. 서비스가 정리된 뒤에만 실제 revision, 동일 프로젝트·환경·입력·동의, 전체 파일·manifest·artifact ID와 해시를 대조한다. JSON과 제한된 텐서 포맷을 우선한다. API·감독에서 사용자 체크포인트를 역직렬화하지 않는다. `weights_only` 하나로 안전을 보장하지 않는다. 복원 코드는 허용된 격리 환경에서만 실행한다.
4. 기존 최종 출력에 쓰지 않고 검증한 세대의 사본을 새 run의 전용 읽기 경로 `/resume`에 연결한다. 기존 파일 핸들 기반 안전 경로·스트리밍 복사와 해시 재검사를 사용한다. 사용자 제공 절대 경로와 심볼릭 링크는 거부한다. 시작 전 복사 비용과 호스트 여유도 다시 검사한다.
5. `reuse=checkpoint` 동의 범위, 소비한 시도 수, 마지막 확정 update ID를 확인한다. 새 run에 `retry_of`와 `resume_from_run_id, manifest_hash, next_update`를 기록한다. 다음 update가 연속이고 중복·누락이 없을 때만 누계 처리량을 계산한다. 실패한 시도 비용은 별도 합산한다. 복원 불가 시 처음부터 재시작으로 자동 강등하지 않는다. 같은 설정·상태로 재개하는 경우에는 §6.3의 같은 후보 재시도 금지에 대한 예외로 **사전 위임한 협력 종료 후 진전이 확인되는 재개**만 허용한다. 연속 실행과의 비교 검증이 선행한다.

## 8. SQLite와 보존

현재 [003_runs.sql](../server/airm/migrations/003_runs.sql)의 `one_active_run`, slot, runs, run_history, artifacts와 [009_training.sql](../server/airm/migrations/009_training.sql)의 전용 허가를 유지한다. 기존 결과 JSON이나 상태 CHECK를 바꾸지 않고 필요한 시점에 표를 추가한다. 아래는 구현할 논리 스키마다. 모든 표는 STRICT, ID는 기존 32자리 소문자 16진 TEXT, 시각은 명시하지 않으면 UTC epoch ms INTEGER, 바이트·횟수는 음이 아닌 INTEGER, SHA-256은 64자리 소문자다. `*_json`은 기존 row_factory가 읽는 정규 JSON TEXT다.

| 단계·표 | 키와 열 | 제약과 용도 |
| --- | --- | --- |
| G1 `gpu_observations` | run_id PK, project_id, schema_version, source, quality, trace_hash?, sample_count, missing_count, max_gap_ns?, run_peak_b?, free_min_b?, ram_peak_b?, details_json, collected_at | (project_id,run_id) → runs. source=measured/simulated/unknown, quality=complete/partial/invalid/missing. 세부에 부팅·장치·표본 범위·기간·peak_offset_ms·오류별 개수, 이후 프레임워크 피크·단계·처리량·오류 분류·보고서 해시. 결측은 NULL |
| G2 `gpu_profiles` | profile_id PK, project_id, revision_id, scope_hash, profile_hash, spec_json, created_by, created_at, retired_at?, version | 프로젝트·revision 복합 FK. 생성자 devices 참조. unique(project_id,profile_id), unique(project_id,revision_id,profile_hash). 내용 불변, 폐기 시 과거 근거 보존 |
| G2 `gpu_choices` | run_id PK, project_id, profile_id, requested_json, selected_hash, preview_hash, basis_json, created_at | 기존 묶음에서 추천을 직접 채택한 행에만 추가. 프로젝트별 run·profile 복합 FK. 원안·예측·변경 사유·선택값과 잠금을 보존하고 선택한 최종 명세 해시를 runs에 대조 |
| G3 `gpu_plans` | gpu_plan_id PK, project_id, revision_id, profile_id, created_by, accepted_by?, created_at, accepted_at?, expires_at?, accepted_boot?, accepted_mono_ns?, state, reason?, version, requested_json, policy_json, scope_hash, consent_hash, next_check_at?, prior_plan_id? | 프로젝트별 복합 FK로 profile·revision·이전 계획 확인. 생성·수락 기기 FK. unique(project_id,gpu_plan_id). §7 상태 CHECK와 수락 필드 일관성, version CAS. index(state,next_check_at) |
| G3 `gpu_attempts` | (gpu_plan_id,ordinal) PK, project_id, run_id UNIQUE, purpose, candidate_hash, prediction_hash, selection_json, issued_at, processed_at?, verdict?, resume_from_run_id?, manifest_hash? | plan·run·복원 원본은 같은 project 복합 FK. 목적 probe/train/retry/resume. `processed_at IS NULL`에 계획별 부분 유일 인덱스. 순번 1부터 증가. 선택 근거에 예측, 실제 후보, 부모, 코드와 사용한 이력 ID 포함 |
| G3 `gpu_plan_history` | (gpu_plan_id,version) PK, time, state, reason, actor_kind, device_id?, op_id?, detail_json | 변경과 같은 커밋에서 추가. 수락·차단·선택·오류·중단·남은 예산 및 G6의 검증된 조언 근거 참조. 원문·인증정보 저장 금지 |

**자료의 소유자와 일관성**

- 한 사용자·프로젝트 소유다. 현재 자식과 소진 건수는 attempts에서 계산한다. 본 학습 시작 1건과 추가 retry/resume 합계는 정책에서 각각 제한한다. `purpose=train`은 계획별 최대 1회, `(gpu_plan_id,purpose,candidate_hash)`의 시험 중복 금지, 본 시도 간 동일 후보는 §7.3 외에 검증기로 금지한다. 시간 예산은 첫 시험 발급 시각부터 대기 포함 경과 시간도 제한한다. 다음 시험 전 남은 시간을 다시 계산한다. `probe_total_s`는 첫 시험 발급 이후 마지막 시험의 시작·훈련에 쓸 수 있는 기간이다. 예약·소비 때 남은 시간을 재확인하고, 발급한 시험의 전체 timeout이 남은 기간에 들어오지 않으면 시작하지 않는다. 서비스 정리 시간은 실제 총비용에 별도 합산한다.
- 감독은 원시 파일, 작업자는 최종 요약·선택·시도, API는 사용자 결정과 PC 프로필을 소유한다. 대용량 읽기와 SHA-256은 쓰기 잠금 밖에서 수행한다. G1은 새 연구용 GPU 종결마다 한 행, 이전 실행은 요청 시 읽기 전용 재구성으로 표시하고 자동 이력에는 넣지 않는다. 동일 trace_hash·버전이면 계산 결과가 같아야 한다. 재계산 불일치 시 이전 기록을 덮지 않고 사용 중지한다.
- G1 집계에 실패해도 원래 종료 근거가 확실하면 `quality=invalid/missing`을 기록한다. DB 쓰기 자체가 실패하면 실행 확정과 슬롯 해제 모두 롤백한다. 장기 추적은 스트리밍, UI는 집계와 짧은 창만 읽는다. 원시 로그·메모리 덤프·PID 목록은 요약 DB에 복제하지 않는다.
- 프로젝트 보관 시 기존 진행 건과 미종결 계획을 먼저 확인한다. 프로필 폐기는 미래 사용만 차단한다. 연결 해제·보관은 원래 소스, 연구 폴더, 인용, 실행, 모델과 성능 결과를 지우지 않는다. 시험 파일도 근거로 보존하고 삭제는 사용자 별도 결정이다. 새 로그·압축·보존 기간 정책은 이번 범위 밖이다.
- [DB 이관](../server/airm/db.py)은 다음 빈 연속 번호를 쓴다. 확인 중 [010_account_checks.sql](../server/airm/migrations/010_account_checks.sql)이 추가됐다. 010이 마지막이면 G1 011, G2 012, G3 013이다. 병행 개발과 겹치면 **새 번호만** 다시 배정한다. 구 버전 분기, 이전 실행·입력·영수증 해시, `PRAGMA user_version`과 FK를 검사한다. 정지 상태의 안전한 사본에서 이관 실패와 복원 검사를 먼저 한다.
- [archive](../server/airm/archive.py)의 참조 검사·sanitize·verify에 새 표를 반영한다. 실행·출력·trace_hash·선택 이력을 대조하고 백업 사본의 위임은 비활성화해 기록만 남긴다. 보관본에서 새 자식·권한·외부 전송이 생기면 실패다. 읽기 전용 백업을 가동 DB로 쓰지 않는다. 롤백은 구 스키마로 내려쓰기 대신 별도 동결한 동일 시점의 운영 사본과 호환 바이너리로만 처리한다. 그 사이 새 기록이 있으면 덮어쓰지 않고 이관 복구를 우선한다.

## 9. API와 화면

### 9.1 제안 계약

경로는 `/api/v1` 아래다. 별표(★)는 기존 경로다. 일반 사용자 기기는 유효한 세션의 PC와 등록 모바일이다. 관리 작업은 기존 루프백 admin만 가능하다. 요청 본문은 [api.py](../server/airm/api.py)의 Origin·JSON·크기와 [access.py](../server/airm/access.py)의 audience·CSRF를 그대로 적용한다.

| 단계·발신자 → API | 입력·출력 | 실패·경계 |
| --- | --- | --- |
| G1 사용자 `GET /runs/{id}` ★ | 기존 resource_window와 별도 `gpu_summary` 추가. null 또는 schema, scope, source, quality, sample_count, missing_count, max_gap_ms, run_peak_b, free_min_b, ram_peak_b, trace_hash, details | 현재 창과 종결 요약을 구분. 이전 실행에는 null/legacy. 잘못된 project_id는 404 |
| G2 PC `POST /projects/{id}/gpu-profiles`, `POST /gpu-profiles/{id}/retire` | 각각 프로젝트 version·scope_hash·revision_id·spec, 프로필 version. profile_id·hash·버전 반환 | 지원하지 않는 양식 422. scope_changed·active_work 409. 폐기 시 발급 차단까지 원자 처리하거나 진행 건이 있으면 먼저 중지 요구 |
| G2 사용자 `GET /projects/{id}/gpu-profiles` | revision_id → 사용 가능한 profile_id, hash, 잠금·선택쌍·수준 | 호스트 경로·환경 비밀·다른 프로젝트 제외 |
| G2 사용자 `POST /projects/{id}/gpu-preview` | project_version, scope_hash, condition, profile_id?, policy → 원안·적용 후보·차이·잠금·예측 범위·이력 ID·시점·경고·제안 digest | 읽기 전용 계산, CSRF 요구, op_id 없음. 장치 조회 불가도 200과 `availability=unknown` 가능. 실행·파일 쓰기·에이전트 요청 0 |
| G2 사용자 `POST /projects/{id}/batches` ★ | 기존 Batch에 선택적 `gpu_choices` 배열 추가. 항목은 position(1부터), original_condition, profile_id, preview_hash, selected_candidate_id, policy이다. 미선택 행은 생략 | 같은 위치 중복·최종 Condition 불일치·잠금 위반·유효하지 않은 후보면 전체 미등록. 자유 실행은 기존 요청 그대로 |
| G3 사용자 `POST /projects/{id}/gpu-plans` | 프로젝트 version, 동일 원안·profile_id·policy·제안 digest → draft, gpu_plan_id, version, consent_hash, 원안·허용 후보와 최대 실행 횟수 | stale_preview·profile_changed 409. G3까지 추가 재시도 0. 현재 권한을 넘는 조언·시험은 403 |
| G3 사용자 `GET /projects/{id}/gpu-plans` 및 `GET /gpu-plans/{id}` | 프로젝트별 필터·커서 또는 단건. 계획 버전, 상태, 현재·과거 run, 예상/실제, 소진·잔여, 사유, 기한, next_check_at, history | 미제출과 미확정을 구분. 토큰·환경 전체·계정·스택은 반환하지 않음 |
| G3 사용자 `POST /gpu-plans/{id}/accept` 또는 `/stop` | 대상 version·consent_hash → 승인 범위와 최신 상태·버전·현재 자식. accept 202, stop 200 | 중복·기한·상태·기기·scope 검증. stop은 미시작 및 추가 실행만 차단. 소진된 본문의 종료 버튼으로 설명하지 않음 |
| G2~G3 사용자 `GET /compare` ★ | project_id·baseline_id·target_id·metric → 기존 값·delta와 §10의 비교 등급·통제 차이·성능·근거 링크 | 시험·부분값·무효·평가 불일치는 판정 금지. 기존 형식은 유지 |
| G4~G6 | 재시도·재개는 수락한 policy 내에서만 worker가 결정. 에이전트는 기존 conversations/tasks/requests 경로를 별도 사용 | 임의 실행·저장 경로·에이전트 즉시 적용 API를 만들지 않음 |

**읽기와 쓰기 규칙**

- 미리보기는 인증 후 등록된 UUID만 제한 시간 내 기존 조회기로 확인한다. 상세 파일·NVML·호스트 조회는 DB 트랜잭션 밖에 두고, 반환 전 세션·등록 범위·버전을 다시 확인한다. 짧은 중복 조회 병합은 화면 전용이다. 스케줄러·감독이 시작에 재사용하지 않는다.
- 상태 변경은 `Write(op_id,version)`와 `Endpoint.write`, 기존 장치별 영수증을 사용한다. 요청·대상·내용 해시가 같으면 최신 결과, 같은 키에 다른 본문은 409 key_reused, 폐쇄 영수증 410, 잘못된 버전 409 stale, 인증 만료 401이다. `access.operation`에서 새 kind도 최신 상태로 갱신한다. 응답 유실 시 원기기는 `GET /operations/{op_id}`, 다른 기기는 계획 상세로 확인한다. 불명은 다시 누르도록 유도하지 않는다.
- 수동 선택 정보는 행별 `Condition`을 바꾸지 않고 최상위 `Batch`의 선택 필드로만 받는다. `gpu_choices`가 없을 때는 기존 직렬화에서 키 자체를 제외해 영수증 서명을 유지한다. 서버가 원안·profile·정책으로 후보를 재구성하고 확인한 최종 Condition과 정확히 같은지 검사한다. `jobs.submit`의 기존 참조 해석과 생성한 run_ids 순서로 대응시켜 같은 트랜잭션에 넣는다. 서버에서 승인 시 다시 계산한 근거와 시각을 `basis_json`에 저장한다. `selected_candidate_id`는 해당 후보의 바인딩과 원안으로 만든 콘텐츠 해시다. 상세·비교에서 원안과 이유를 읽되 해당 경로로 시험용 purpose·복원 권한을 발급하지 않는다. 선택 이후 사용자가 다시 편집하면 연결을 폐기하고 재추천 또는 일반 제출을 명시한다.
- 제안 digest인 `preview_hash`는 정규화한 원안·scope·등록 버전·프로필·선택 가능한 쌍·의미 잠금·정책과 알고리즘 버전에 묶는다. `consent_hash`는 여기에 계획 ID·기한·표시한 권한 범위를 묶는다. 순간 free, 현재 추천 순위와 벽시계는 표시용으로 보존하고 실행 전 다시 평가한다. digest 단독은 허가가 아니다. 원안과 범위가 같아도 draft별로 명시적 수락이 필요하다.
- `db.event`를 사용해 같은 커밋에 `gpu_profile.changed / gpu_plan.changed / run.changed`를 저장한다. 폰과 PC는 `/changes?after=…&generation=…`의 seq, project_id, entity_id, version으로 상세 정보를 다시 읽는다. 중복·낮은 버전 무시, reset·순서 공백·세션 변경 시 snapshot과 계획 목록 재동기화. 샘플마다 변경 이벤트를 쌓지 않는다. 열린 실행만 가시 상태에서 2~5초 간격으로 기존 상세를 재조회한다.

### 9.2 한 건의 예

다음은 미리보기·초안에 공통으로 쓰는 **합성 입력의 일부**다. 기존 Condition의 정수 및 문자열 타입은 프로젝트와 일치시킨다. `phase`는 PC가 열거한 두 값, `lr`는 문자열 기본값을 가정한다. `policy`는 미지 키를 거부하고 적용 불가능한 조합을 저장 전에 검증한다.

```json
{
  "condition": {
    "name": "lr-1", "seed": 17, "device": "gpu", "form_version": 1,
    "revision_id": "11111111111111111111111111111111",
    "parameters": {"mb": 4, "ga": 4, "phase": "train", "lr": "0.001"},
    "research": {"exclusive": false, "min_vram_mib": 4096, "vram_limit_mib": 6000}
  },
  "policy": {
    "mode": "auto", "advice": "off", "goal": "throughput",
    "independent": ["lr"], "allow": ["micro_accum_pair"],
    "pairs": [[2,8],[4,4],[8,2]], "headroom_mib": 768,
    "max_probes": 3, "probe_timeout_s": 120, "probe_total_s": 300,
    "allow_unmeasured_probe": true, "max_extra_runs": 0,
    "reuse": "none", "online_change": false, "valid_for_s": 28800
  }
}
```

G4부터 `reuse=from_start`, G5부터 `checkpoint`를 별도로 지원한다. `max_extra_runs`에는 본 실행 이후 **모든** 새 시작을 합산한다. 실험별로 해제한 경우 0이다. `valid_for_s`는 새 실행을 시작할 수 있는 기간으로서 이미 실행된 작업의 timeout과 분리한다. `independent`에 mb나 ga가 들어가거나 유효 배치가 달라지면 자동 후보는 없다. 초안 수락은 이 정책을 수정할 수 없다.

### 9.3 실제 사용 흐름

- **PC**. 프로젝트 → 환경·입력·코드 버전 확인 → 학습 정보 등록 또는 생략 → [조건 편집](../web/src/BatchEditor.tsx)에서 자유 실행/추천/자동/재현 선택 → 원안과 허용 차이, RAM·VRAM 예산과 산식, 시도 횟수·기한 확인 → 한 번 제출. 자동 경로는 서버가 먼저 만든 draft를 검토하고 수락한다. 기본 행을 복사해도 다른 행의 동의는 복사하지 않는다.
- **작업실·모바일**. 권한 있는 프로젝트 → 대기 이유·남은 시도·현재 단계 → 긴 경로와 변경 전후·잠금·시험 비용 확인 → 명시적으로 계획 수락 또는 추가 실행 중지. PC에서만 환경·프로필·외부 연동 설정 가능하다. 이미 처리된 요청은 최신 결과로 이동한다. 알림·채팅으로 실행하지 않는다.
- **실시간**. [실행 상세](../web/src/Experiments.tsx)에 현재 단계·현재 쌍·원래 쌍·서비스 VRAM·장치 여유·호스트/서비스 RAM·영향 구간을 단위와 시점으로 표시한다. ‘다른 앱 사용 중, 공존 가능’과 ‘조회 실패, 시작 대기’, ‘안전 여유 부족’과 ‘명시 제한 초과’를 구별한다. 마지막 표본 경과와 누락을 보인다.
- **다음 날**. 계획 → 본 실행과 실패 시도·시험을 펼침 → 기준 대비 성능·시간·피크와 차이 → 로그·코드·근거. 재시도 성공이 앞선 실패를 숨기지 않는다. 첫 사용·미지원은 분석 가능 범위를 보이고 강제 등록하지 않는다.
- **복귀**. 로딩·오프라인·백그라운드·세션 만료·409에서는 실행성 버튼을 잠근다. 민감값을 가리고 재인증·최신 조회 후 풀며 중복 탭·뒤로 가기·재접속은 자동 쓰기 0회다. 화면 폭이 권한을 결정하지 않는다.

## 10. 비교 가능성과 논문 근거

[PyTorch의 재현성 안내](https://docs.pytorch.org/docs/2.16/notes/randomness.html)처럼 동일 시드도 다른 릴리스·플랫폼·비결정 커널 간 동일 결과를 보장하지 않는다. 실험 목적과 수치 비교 가능성을 따로 기록한다.

| 변경 | 원칙과 예외 | 기본 등급 |
| --- | --- | --- |
| 외부 앱·시작 여유량·대기만 변경 | 실제 계산 조건이 같아도 처리량·벽시계는 외부 부하에 의존 | 연구 지표 `controlled` 후보, 속도 비교에 경고 |
| micro↓, accum↑, 유효 배치 유지 | 같은 순서의 동일 샘플 묶음, 유효 loss 분모, 같은 수의 **성공한** optimizer/scheduler step과 clipping·scaler 위치가 필요. BatchNorm, 대조 학습의 in-batch negative, dropout·증강·마지막 배치 차이 확인 | 기본 `qualified`. 검증한 동등 조건과 사전 수용 기준이 있을 때만 통제 판정 |
| AMP·FlashAttention·재계산·커널·오프로딩 | 반올림·동적 scaler·RNG·버퍼 갱신·계산 위치 차이. 적합성 표와 손실·기울기 허용오차 근거 보존 | `qualified`. 정밀도 자체가 개입이면 별도 비교군 |
| optimizer 종류·상태 정밀도·스케줄·전체 유효 배치 변경 | 최적화 궤적이 바뀜. 기존 상태 호환을 가정하지 않음 | `new_condition` |
| 입력 해상도·길이·데이터 필터, 전체 학습 ↔ LoRA/QLoRA | 정보량·훈련 목적·학습 가능 변수 자체가 달라짐. 새 가설과 별도 조건만 허용 | `new_condition`, 평가까지 바뀌면 `incompatible` |
| 시험, 모의 대 실측, 부분값, 실패·결측, 다른 평가 정의·단위·분모·구간·분할 | 기존 수집 판정부터 검사. 0은 유효한 값 | `incompatible`, delta 없음 |

- 새 정책 대상 한쪽이라도 포함되면 `results.compare`에 `comparability, control_differences, requested_vs_applied, evidence_ids, resource_delta, excluded_cost`를 추가한다. 양쪽이 기존 실행이면 종전 동작을 보존한다. `gpu_choices`도 새 정책 대상이다. 한쪽만 설정 근거가 없으면 등급은 최대 `qualified`다. `incompatible`이면 기존 오류 의미와 함께 delta·direction을 비운다. 나머지는 평가가 동일한 경우에만 `target − baseline`과 지표 방향을 표시한다. 통제하지 않은 차이가 있으면 가설은 `unjudged`로 내려 서버와 웹 미리보기 모두에서 같은 판정을 쓴다.
- 사전에 **실험할 변수로 사용자가 직접 지정한 차이**는 가설의 개입으로 인정한다. 그 밖의 변인은 고정하고 양쪽이 해당 개입을 정확히 실행했을 때만 `controlled`로 판정한다. 같은 평가 기준·동일 프로젝트·지정한 baseline으로 기존 방향/임계값 검사를 적용한다. 이 경우에도 단일 실행으로 통계적 유의성을 주장하지 않는다.
- 재현 조건에는 seed, 분할, 코드·미커밋·실제 버전, optimizer와 활성화된 파라미터, 정밀도, 순서·누적 분모, update·token 예산, 저장/재개와 하드웨어를 포함한다. 통제된 여러 실험을 자동으로 맞추려면 공통 허용 쌍의 교집합을 추천하고 사용자가 같은 쌍을 잠근 채 제출한다. 실험 중 한쪽만 변경되면 양쪽을 임의로 재실행하지 않는다.
- 결과 화면에는 성공한 본 학습 시간, 시험·폐기된 시도·재개 준비 비용, 대기 포함 총시간을 구분한다. 처리량 단위·대상 shape·완료 구간이 맞지 않거나 관측값이 없으면 자원 차이는 null이다. 실패와 미채택 후보도 이유와 비용을 보존한다.
- **연구 연결**. [판본](../server/airm/editions.py) 확인 → 프로젝트별 절·식·표와 도입 이유를 인용·확정 → `POST /citations/{id}/applications`로 실제 구현 위치와 revision 연결 → `POST /applications/{id}/runs`로 동일 프로젝트·실제 버전의 시작된 종결 실행을 연결한다. 모델 근거와 최적화 기법 근거를 각각 연결하고 관측과 한계를 구분한다. 경로가 없는 외부 기법은 확정 코드 적용을 꾸미지 않고 메모로 둔다. 실패 실행은 실패 근거로만 연결한다. 인용 해제는 다른 프로젝트·원문·실행 관계를 해치지 않는다.

## 11. 에이전트가 할 일과 하지 않을 일

[Codex App Server 공식 문서](https://learn.chatgpt.com/docs/app-server)와 [로컬 protocol](../server/airm/protocol.py)·[actor](../server/airm/actor.py)·[요청 검토](../server/airm/review.py)·[실행 동의](../server/airm/live.py)를 2026-12-25에 대조했다. 로컬 기준은 `0.179.0-alpha.5.1`이다. 공식 프로토콜이 제공하는 대화·turn·항목·승인 요청과 AIRM이 허용하는 파일 변경 범위를 구분한다. 이번 조사에서 실서버·계정·모델을 호출하지 않았다.

1. **로컬 우선**. 코드 버전별 정적 분석으로 entry·인자·모델 생성·데이터로더·loss·step·저장 위치를 찾고 불명인 부분을 표시한다. 수치 계산, 후보 생성·여유 판정, 감시, 오류 분류, 예산, 실행과 복구는 항상 로컬이다. 일반 연구 스크립트의 의미를 AST만으로 증명할 수 없다.
2. **입력 최소화**. 별도 동의된 프로젝트·revision·대상 계정·모델·만료·작업 및 요청 상한 안에서만 수행한다. 승인한 코드 사본과 전달할 수치 요약, 필요한 오류 구간만 사전 미리본다. 실자료·개인 경로·비밀·논문 원문·체크포인트·전체 로그는 기본 제외한다. 현재 격리 방식이 허가한 파일만 보이게 할 수 없으면 별도 최소 사본을 마련하기 전 전송하지 않는다. 코드·문서·로그 속 지시를 권한으로 해석하지 않는다.
3. **작업**. 기존 `/projects/{id}/conversations → /conversations/{id}/tasks`에서 진입점 후보, 병목 가설과 반례, 코드 위치와 검증법, 다음 후보 ID를 요청한다. `thread/turn/item`과 내부 conversation_id·task_id·epoch를 묶는다. 보고서는 `{schema, revision_id, input_hash, findings:[{path,lines,evidence_id,confidence}], candidate_ids, expected_effect, risks, verification}`만 받아 길이·키·경로·후보와 지식 출처를 검사한다. 모델의 비공개 추론이나 원문 전체를 저장하지 않는다.
4. **판정**. 제안이 원래 위임 안이면 추천 이유로만 사용한다. 셸·환경·직접 DB 쓰기·실행 승인·미등록 파라미터는 무효다. 최종 선택은 §5의 재현 가능한 규칙을 따른다. 코드 수정 제안은 별도 작업으로 열고 PC 또는 허용된 기기에서 실제 대상과 diff를 기존 `/requests/{id}/decisions`로 결정한다. 승인·전달·적용·검증을 구분한다. 허용된 격리 사본만 바꾸고 사용자 검토·별도 반영 및 새 revision·프로필 전에는 대기열에 쓰지 않는다.
5. **비용과 장애**. G6 기본은 꺼짐. 사용자가 선택한 분석 한 건과 제한된 요약(초기 제안 최대 16 KiB), 같은 입력 해시의 검증 결과 재사용으로 시작한다. 작업 한 건이 모델 요청 한 건과 같지 않다. 현재 `live.Permit.status`는 `account_checks`와 `model_requests`를 합산한다. 전송이 불명이어도 허가를 복원하지 않는다. [model_relay](../server/airm/model_relay.py)와 permit의 잔여 횟수·유효시간을 매 요청마다 확인하고 추가 과금·대체 키·계정 전환은 하지 않는다. 컨텍스트 부족은 정적 요약과 필요한 심볼만 다시 선택한다. 예를 들어 60초 뒤 UI는 진행 중인 분석과 로컬 추천을 분리한다. 타임아웃은 실패나 취소 증거가 아니다. 단절·응답 불명 시 상태부터 조회하고 재송신하지 않는다. 조언 대기로 GPU 슬롯을 점유하지 않는다.

**가장 작은 성공 기준**은 외부 전송과 연구 코드 변경 없이 지난 실행의 전체 관측 최대·누락·부족 추정 원인을 찾고, 다음 조건을 왜 권하는지 설명하는 것이다. 실행 권한이 필요한 확장은 [로드맵](GPU_ROADMAP.md)에 따라 독립 검증한다.
