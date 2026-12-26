# AIRM · 개인 연구 작업실

Ubuntu PC 한 대에서 작업 요청, 실험, 논문 근거를 함께 관리한다. 한 소유자가 PC 관리 자격과 별도 기기 자격을 사용한다. 브라우저를 닫아도 API와 분리된 작업자가 대기열을 처리한다.

| 지금 쓸 수 있는 범위 | 검증 경계 |
| --- | --- |
| PC에서 프로젝트·코드 등록, 기기 철회, 대화·질문·일회 결정과 변경 검토 | 기본 대화는 격리된 모의 stdio다. [별도 로그인과 전송 동의](#9-codex-실연동-준비)로 실제 Codex의 한 줄 변경을 두 PC 화면에서 확인했다. 실제 전송은 기본 꺼짐이다. |
| [자체 모델과 데이터로 CPU·GPU 학습](#6-프로젝트와-실행-양식), 순차 실행과 결과 비교 | RTX 5060 Ti에서 일반 양식 1건과 3조건 묶음, [고정 합성 학습](#8-고정된-합성-학습) 2건을 실측했다. 일반 학습은 다른 앱과 GPU를 함께 쓸 수 있다. |
| [GPU 관측·추천과 계획](#11-gpu-자원-최적화) | 일반 연구는 원안을 유지하거나 직접 추천을 선택한다. 자동 시험·복구는 지원하는 합성 예제에서 허용한 조건으로만 진행한다. [두 후보를 비교하는 Codex 조언](#pc에서-합성-시험-두-건의-조언-검토)은 PC에서 별도 동의를 받는다. |
| 논문 판본·인용·코드·실행 결과의 양방향 조회와 보관 이력 | 직접 입력하고 선택한 원문만 대조한다. 외부 동기화·URL 자동 조회 기능은 없다. |
| 반응형 화면, 받은함, PWA 설치와 재접속 | [iPhone Safari와 홈 화면 앱](docs/VALIDATION.md#iphone-실기기-확인)에서 로그인, 연결 복구, 실제 Apple 알림 한 건의 수신과 열기를 확인했다. 시험 접속은 종료했다. [사설 소켓과 Apple 발송](#10-사설-접속과-알림)은 각각 기본 꺼짐이다. |

**기존 설치를 갱신한다면** [V1 이관 절차](#기존-v1을-업데이트할-때)를 먼저 확인한다. 이 버전의 원장은 스키마 16이다.

설계는 [V1](docs/V1.md), 환경별 판정과 근거는 [검증 기록](docs/VALIDATION.md), 이어서 할 일은 [인수인계](docs/HANDOFF.md)에 있다.

## 1. 준비와 설치

**[Ubuntu PC 설치본](docs/REMOTE_BUILD.md#ubuntu-pc-설치본)**은 Python 3.14 환경에서 오프라인으로 설치할 수 있다. 설치 전에는 별도로 확인한 SHA-256과 내려받은 파일을 대조한다. 기존 관리 계정과 자료 경로를 유지하려면 [판본 교체](docs/REMOTE_BUILD.md#설치한-pc-업데이트)를 따른다. PC 화면은 원격 서비스 없이 사용할 수 있다.

원격 사용에는 운영자가 준비한 [전용 서비스](docs/REMOTE_BUILD.md#개인-서비스-준비)가 필요하다. **PC 관리 → 내 iPhone 연결**에서 읽기를 허용할 프로젝트를 선택하고 QR을 발급한다. [기기 연결과 다시 열기](docs/REMOTE_BUILD.md#일반-사용)에서 홈 화면 추가, 패스키 생성, PC 확인과 로그인을 순서대로 진행한다.

다음은 소스에서 개발·실험하는 절차다. 확인한 환경은 Ubuntu 26.04.1 LTS x86_64, Python 3.14.4, Python에 연결된 SQLite 3.46.1, uv 0.14.0, Node 26.15.1, npm 11.21.3이다. GPU 점유는 AIRM 기동, 대화와 독립적인 CPU 작업을 막지 않는다. 실험에는 로그인한 사용자 계정의 systemd 259, cgroup v2, Bubblewrap 0.11.1과 사용 가능한 사용자 네임스페이스가 필요하다. 고정 런타임은 `/usr/bin/python3.14`와 Ubuntu 표준 라이브러리다. Git 이력은 `/usr/bin/git`, 통합 검사는 `/usr/bin/google-chrome`을 사용한다. 이 도구와 OS 설정은 설치 명령이 변경하지 않는다.

저장소 루트에서 서버·웹·학습 환경의 세 잠금 파일로 설치한다. 처음에는 패키지 저장소 접근이 필요하다. CPU 학습 환경은 §7 전체 검사와 §8에서 사용한다. GPU 드라이버를 설치하지 않는다. 웹은 FastAPI가 같은 출처에서 제공한다.

```sh
(cd server && uv sync --locked --python /usr/bin/python3.14)
(cd configs/training && uv sync --locked --no-dev --extra cpu --link-mode copy --python /usr/bin/python3.14)
(cd web && npm ci --no-audit --no-fund && npm run build)
```

[원격 접속 2.0](docs/REMOTE_ACCESS.md)은 처음에는 꺼져 있다. PC에서 등록한 기기와 프로젝트별 권한을 대조한 뒤 원격 앱에서 패스키로 로그인한다. [PC 설치 파일](docs/REMOTE_BUILD.md#ubuntu-pc-설치본)은 원격 서비스와 학습 환경을 따로 준비해야 한다. 원격 서비스와 §7의 전체 검사에는 [Noise 네이티브 모듈·WASM과 중계 빌드](docs/REMOTE_BUILD.md)가 더 필요하다. `remote_build_required`가 표시되면 이 빌드를 확인한다. PC의 기본 기능은 원격 모듈 없이 사용할 수 있다. 기존 [사설 접속](#10-사설-접속과-알림)의 iPhone 결과와 [새 원격 경로의 검증 기록](docs/VALIDATION.md#원격-접속-20--n0)을 구분한다.

## 2. 처음 한 번만 할 설정

아래 예제는 아직 존재하지 않는 새 경로를 요구한다. §10의 사설 소켓으로 iPhone을 연결할 계획이 있으면 처음부터 `$AIRM_HOME/mobile.sock`의 전체 경로를 [107바이트 이내](#10-사설-접속과-알림)로 정한다. 이미 이관한 예제를 다시 열 때는 3절부터 시작한다. 작업을 시작하기 전에 로컬 디스크의 전용 자료 경로를 정한다. 모든 경로는 플랫폼 저장소 밖에 둔다.

```sh
umask 077
export AIRM_DEMO="$HOME/.local/share/airm-demo"
export AIRM_HOME="$AIRM_DEMO/data"
python3 - <<'PY'
import json, os, shutil
from pathlib import Path

base = Path(os.environ["AIRM_DEMO"])
base.mkdir(parents=True, mode=0o700)
source = base / "example"
source.mkdir(mode=0o700)
shutil.copyfile("configs/cpu_example.py", source / "cpu_example.py")
(source / "line.txt").write_text("first\n")
spec = json.loads(Path("configs/project.example.json").read_text())
spec["root"] = str(source)
(base / "project.json").write_text(json.dumps(spec, ensure_ascii=False))
PY
(cd server && uv run --locked python -m airm init)
(cd server && uv run --locked python -m airm device "모바일 시험")
(cd server && uv run --locked python -m airm allow "$AIRM_DEMO/project.json")
printf 'Fixture, equation 2 and table 3\n' > "$AIRM_HOME/papers/one.txt"
```

`init`과 `device`가 **서로 다른 로그인 비밀을 터미널에 한 번만 표시**한다. 각각 안전하게 보관한다. 명령 인자, URL, 캡처, 공유 로그에 넣지 않는다. `allow`는 루트·작업 폴더·브랜치·지침과 입력 범위를 검사해 등록 후보를 만든다. 관리 화면에서 확인한 뒤에만 등록된다.

## 3. 시작과 재기동

저장소 루트에서 터미널 두 개를 열고 각각 실행한다. 두 터미널은 같은 `AIRM_HOME`을 써야 한다.

```sh
export AIRM_HOME="$HOME/.local/share/airm-demo/data"
cd server
uv run --locked python -m airm serve
```

```sh
export AIRM_HOME="$HOME/.local/share/airm-demo/data"
cd server
uv run --locked python -m airm worker
```

PC에서 [http://127.0.0.1:8741](http://127.0.0.1:8741)을 연다. `serve --port 8742`처럼 포트를 바꾸면 해당 주소로 다시 로그인한다. 관리자 포트는 루프백 전용이다. `localhost`, 전달 헤더, 화면 너비로 관리 권한을 얻을 수 없다. 여러 복사본의 작업자를 한 사용자 세션에서 동시에 기동하지 않는다.

1. PC 로그인 → **PC 관리 열기 → 지침과 범위 확인 후 등록 → 코드 버전 0개 → 현재 코드 등록**으로 첫 사본을 만든다. 이미 프로젝트가 있다면 **설정 → PC 관리 열기**에서 다른 후보를 등록한다.
2. PC의 다른 브라우저 프로필에서 모바일 시험 자격으로 로그인한다. [원격 앱](docs/REMOTE_BUILD.md#일반-사용)에서는 PC가 허용한 프로젝트에 패스키로 접속한다. 프로젝트를 선택하면 같은 대화·코드·묶음·인용을 찾을 수 있다. 자동 조회로 유휴 기한이 연장되지 않는다. 유휴 30분 또는 로그인 후 12시간이 지나면 재인증한다.
3. **설정 → 작업자**에서 프로세스가 확인되는지 본다. 정지 상태에서도 API는 로그인과 조회를 받는다. 이 표시는 프로세스의 존재만 확인한다. 개별 실험과 감독의 상태는 실행 상세에서 확인한다.
4. 기기를 분실했다면 PC 관리의 **기기 철회**를 쓴다. 어느 기기인지 모르면 **모바일 기기 전체 철회**로 PC 관리자 자격만 유지한다. 해당 자격과 파생 세션·구독, 미전송 결정과 시작권 소진 전 실행이 차단된다. 이미 위임한 동작은 결과를 확인한다. 기존 사설 접속의 새 기기 자격은 `device`로 발급한다. 원격 앱은 PC에서 초대를 다시 발급하고 새 기기를 확인한다. VPN 피어 관리는 AIRM 바깥의 별도 작업이다.

## 4. 예제로 확인하기

### 작업과 받은함

작업에서 대화 제목과 사본을 정해 **모의 대화 열기**를 누른다. `/wait`로 작업을 시작하고 8초 안에 보충 지시를 보내거나 일반 문장을 입력한다. **파일 변경**에서 원래 지시, 작업 사본, 변경 전후와 만료 시각을 읽는다. 기본 기한은 요청 생성부터 10분이다. 한 번 허용하면 `work/<대화 ID>/line.txt`에 `AIRM checked` 한 줄이 추가된다. 거절하면 바뀌지 않는다. 다른 프로필의 받은함과 처리 기록도 확인한다. 연구 폴더와 실험용 코드 사본은 그대로 유지된다.

- `/question`은 보고 형식만 묻는다. 답변 뒤 파일 요청은 따로 결정한다. `/command`, `/network`, `/permissions`는 거절만 가능하다.
- `/disconnect`, `/resolved`는 단절을 만드는 시험 지시다. 결정·송신·요청 해제·항목 종료·실제 효과가 각각 기록된다. 불명인 송신은 다시 보내지 않는다. PC에서 자식 종료를 확인한 후 **종료 확인 후 봉인**을 요청한다. 봉인 후 요청의 **대화 봉인 시점의 사본 대조**에서 최종 파일 해시를 확인한다. 이후 작업도 사본을 바꿀 수 있으므로 도달 여부는 미확정으로 남을 수 있다. 새 대화는 새 사본을 쓴다.
- 한 번에 열린 대화는 한 개다. 프로젝트를 바꾸어도 대화가 닫히지 않는다. 종료 후 **대화 닫기**로 닫는다.

### 야간 조건 비교

실험 → **새 묶음**에서 이름을 정하고 조건을 6개로 복제한다. `case`만 차례로 1–6으로 선택하고 공통 시드, CPU, 기준 1번과 독립 실행을 유지한다. **순서와 명령 확인 → 6건 등록**을 누른다. 세 번째만 종료 코드 3으로 실패하고 나머지 5건은 정상 종료한다. 2번 상세에서 1번 대비 손실 0.40 → 0.35, 차이 −0.05 개선을 확인한다. 4번은 0이다. 3번의 지표는 부분값이다. 가설은 사전에 방향·임계값을 지정한 비교에서만 판정한다.

**실행 상세 → 자원 사용량**에서 최근 표본 수와 연속한 두 표본 사이 시간의 중앙값을 확인한다. 최근 최대 500개를 사용하며 마지막 짧은 구간도 포함한다. 표본이 한 개 이하면 간격을 표시하지 않는다. 시각이 누락되거나 순서가 뒤바뀌면 ‘간격 미확인’으로 표시한다. 실행 VRAM은 해당 실행에 귀속된 프로세스 표본으로 계산한다. 관측한 횟수와 표본 사이에 놓쳤을 수 있는 사용량을 함께 고려한다.

### 논문 근거

프로젝트의 논문 → **논문 추가**에서 시험 제목, 판본 표기 `arXiv:9912.99999v1`, 출처 `https://fixture.invalid/one`, 절·식 2, 채택 내용과 이유를 입력해 임시 저장한다. 이 값은 시험용이다. PC에서 **원문 대조와 판본 확인**을 열고 확인한 범위와 원문 상대경로 `one.txt`를 넣어 해시를 조회한다. 파일과 대조한 뒤 판본 확인을 기록한다. **인용 확정 → 코드에 적용**에서 같은 코드 버전과 `cpu_example.py`를 고른다. **실행 결과 연결**에서 실제 그 버전으로 시작한 실행을 골라 관측 결과와 한계를 남긴다. 실행 상세와 코드에서도 근거를 확인할 수 있다. 인용 연결을 해제하면 **해제·보관 포함**에서 과거 관계를 읽는다.

## 5. 종료, 장애와 보존

1. 중단할 작업은 화면에서 중단을 요청하고 최종 상태를 확인한다. 대화를 닫고 실행·감독·대기열 상태를 확인한다. 실험은 대기·보류 중일 때만 취소할 수 있다.
2. 사설 소켓을 사용 중이라면 먼저 해당 프록시의 연결과 사설 프로세스를 종료한다. 작업자, API 순으로 각 터미널에서 `Ctrl+C`를 누른다. 브라우저 종료만으로는 두 프로세스가 멈추지 않는다. 실행 감독은 별도 사용자 서비스여서 작업자를 멈춰도 살아 있을 수 있다. `systemctl --user list-units 'airm-run-*.service' --all --no-legend --plain`으로 남은 서비스를 조회한다. 다른 작업을 강제 종료하거나 슬롯을 직접 지우지 않는다.
3. 같은 자료 경로로 3절을 반복한다. 첫 설치 명령을 다시 실행할 필요가 없다. 작업자가 강제 종료된 경우 옛 연결은 잠기고 전송 이력은 보존된다. 시스템이 깨어 있고 로그인 세션과 사용자 서비스가 유지되는 동안에만 야간 지속을 기대할 수 있다. 확인한 PC의 사용자 서비스 설정은 `Linger=no`였다. OS 로그아웃·절전과 재부팅은 실검증하지 않았다.

정상 종료 시 작업자는 슬롯이 해제된 자기 서비스의 소속과 종료를 한 번 더 대조해 정리한다. 조회 실패나 강제 종료로 `active/exited` 서비스가 남으면 원래 자료 경로의 대기열을 확인한 뒤 같은 작업자를 재기동한다. 이때 아직 시작하지 않은 유효한 조건이 실행될 수 있으므로 원하지 않는 대기 건은 먼저 취소한다.

| 관측 | 조치 |
| --- | --- |
| 연결 단절, 미확정 제출 | 재인증하고 최신 조회를 기다린다. 원장이 미접수이면 해당 조작을 미접수로 종결한 뒤 새로 입력할 수 있다. 자동 재제출은 없다. |
| Codex 작업이 끝나도 항목 종료나 해제 기록이 없음 | 작업자가 같은 대화의 이력을 확인하고 불완전한 연결을 잠근다. PC의 작업 화면에서 **종료 확인 후 봉인**을 누르고 사본 대조를 확인한다. 봉인은 수신이나 항목 종료를 대신하지 않는다. 전달 불명인 결정은 다시 보내지 않는다. |
| 등록 확인 필요 | **PC 관리**에서 등록 당시 경로와 ID를 대조한다. 폴더·파일·브랜치·지침을 복원했다면 **등록 상태 다시 확인**을 누른다. 더 쓰지 않는 등록은 해당 패널에서 작업 중단 → 대화 닫기, 미예약 실행 취소를 필요한 건에만 적용한다. 종료와 봉인이 확인되면 **보관**한다. 다른 폴더를 쓰려면 새 후보로 등록한다. |
| 입력 변경 | 원래 파일·실행 환경을 확인한다. 입력은 복원 뒤 PC에서 재검사하거나 기존 건을 취소한 뒤 새 코드로 등록한다. |
| 저장된 사본 확인 실패 | 같은 코드 재등록에서 `snapshot_changed`가 뜨면 PC에서 코드 버전 ID와 `snapshots/<ID>/`의 보관 상태를 확인한다. 등록 버튼은 사본을 덮어쓰지 않는다. 저장 장치 접근이 복구되면 다시 확인한다. 내용이 손상됐다면 원본과 기존 기록을 보존하고 정지 상태에서 별도 백업의 무결성을 검사한다. |
| 소속을 확인할 수 없는 실행 서비스 또는 조회 실패 | PC 관리와 실험 상세에서 보류 사유를 확인한다. 해당 자료의 작업자가 종료를 확인할 때까지 새 배정은 없다. 미귀속 서비스가 사라지고 조회가 정상화되면 입력·장치를 재검사한다. 다른 경로의 서비스는 중지하지 않는다. |
| 시작·종료 기록 대조 실패 | `evidence_conflict`, `evidence_missing`, `evidence_unavailable`이면 새 배정이 중지된다. PC에서 해당 실행 ID의 원장·서비스 식별자와 `runs/<ID>/`의 시작·종료·감독 기록, 디스크 접근 상태를 확인한다. 근거를 임의로 다시 쓰거나 다른 실행에서 복사하지 않는다. 조회가 복구돼 같은 실행의 기록과 서비스 종료가 모두 일치해야 재검사가 슬롯을 해제한다. |
| 시작 직후 미확정 | `launch_unconfirmed`는 시작 권한을 사용한 뒤 프로세스의 시작을 확인하기 전의 상태다. 같은 실행을 다시 등록하지 말고 실행 상세에서 **상태 변경 이력**과 현재 상태를 대조한다. 기록이 도착하면 같은 실행 ID로 확인을 이어 간다. |
| 이전 실행 불명 | 감독과 자손의 종료 증거가 확인될 때까지 배정을 중지한다. PC 재검사도 강제 해제하지 않는다. 부팅이 바뀌었다면 현재 장치·남은 목록·부팅 ID와 대기열 버전을 직접 확인한 후 PC에서 재개한다. |
| 프로젝트 보관 | 대화가 닫히고 실행 가능성이 남은 작업이 없어야 한다. 원본·코드·실험과 해제 이력은 보존된다. **보관함 포함**에서 보관 프로젝트를 선택하면 받은함의 처리 이력을 읽을 수 있다. 다시 등록할 폴더는 PC에서 새 후보로 지정한다. |

기본 저장 위치는 `$XDG_DATA_HOME/airm` 또는 `~/.local/share/airm`이다. `AIRM_HOME`으로 전용 절대 경로를 지정하면 그 아래 `airm.sqlite3`, `work/`, `snapshots/`, `runs/`, `papers/`와 `secrets/`를 사용한다. 디렉터리 권한은 0700이다. 원문·메모·로그·사본은 자동 삭제하지 않는다. 보관본에도 개인 자료가 남으므로 접근을 제한한다.

### 정지 상태에서 백업과 이관

대화와 감독을 모두 마친 뒤 사설 소켓·원격 연결·API·작업자를 정지한다. PC 설치본의 [`stop`](docs/REMOTE_BUILD.md#실행과-종료)은 별도로 실행한 작업자를 중단하지 않는다. 아래 명령은 저장소 루트에서 실행한다. 백업은 매번 존재하지 않는 별도 절대 경로를 지정한다.

```sh
export AIRM_HOME="$HOME/.local/share/airm-demo/data"
export AIRM_COPY="$HOME/.local/share/airm-demo/backup-01"
(cd server && uv run --locked python -m airm backup "$AIRM_COPY")
(cd server && uv run --locked python -m airm verify-backup "$AIRM_COPY")
```

`read_only`, 스키마와 참조 파일 수, 누락·변경된 판본 수 `unavailable_editions`를 확인한다. 백업은 조회 전용이다. 검증값과 구독 비밀을 비우고 세션과 CUDA 시작 허용을 폐기한다. 원격 설치·등록·권한·로그인 정보는 복원하지 않는다. 업무 처리 이력은 유지한다. 백업을 `AIRM_HOME`으로 기동하거나 미결 큐를 재생하지 않는다. 구 스키마를 이관할 때는 별도의 새 위치로 `uv run --locked python -m airm migrate --backup-to "$HOME/.local/share/airm-demo/before-migration"`를 `server`에서 실행한다. 백업 확인 후 원 DB에 트랜잭션으로 적용한다. 실패하면 재기동 전에 원본과 사본의 스키마·참조를 확인한다.

배정 전이나 취소된 조건까지 모든 실행의 계획 해시·등록 범위·장치·코드 버전과 사본 목록 해시를 대조한다. 시작한 실행은 시작·종료 기록을 원장과 대조하고, 빈 로그라도 `stdout`과 `stderr`가 모두 있어야 한다. `archive_revision`, `archive_plan`, `archive_stream_missing`, `archive_content_changed`, `evidence_missing`, `evidence_conflict`가 나오면 이관을 중지한다. 파일을 새로 만들거나 덮어쓰지 말고 원장과 해당 실행의 기존 보관본을 대조한다. 검증 실패로 남은 불완전한 사본은 그대로 두고 다시 시도할 때 새 대상 경로를 사용한다.

### 기존 V1을 업데이트할 때

새 설치는 [준비와 설치](#1-준비와-설치) 후 [첫 설정](#2-처음-한-번만-할-설정)으로 이동한다. 이전 스키마를 쓰던 PC는 먼저 실행 중인 작업을 마치고 위 절차로 정지한다. 원격 연결도 종료한다. 최신 소스에서 [설치와 웹 빌드](#1-준비와-설치)를 마친 뒤 저장소 루트에서 실행한다. `AIRM_HOME`은 기존 자료 디렉터리, `AIRM_BEFORE`는 그 밖의 **아직 없는 백업 디렉터리**로 지정한다. 둘 다 절대 경로다.

```sh
(
  set -eu
  : "${AIRM_HOME:?기존 자료 경로를 지정하세요}"
  : "${AIRM_BEFORE:?새 백업 경로를 지정하세요}"
  export AIRM_HOME
  cd server
  uv run --locked python -m airm migrate --backup-to "$AIRM_BEFORE"
  uv run --locked python -m airm verify-backup "$AIRM_BEFORE"
  uv run --locked python -m airm migrate
)
```

첫 이관 명령은 기존 DB를 바꾸기 전에 읽기 전용 보관본을 만든다. 백업의 `schema`가 이관 직전 값(기존 V1은 10, GPU 기능까지 설치했으면 15)이고 `read_only: true`인지 확인한다. 참조 파일 수와 판본 상태도 대조한다. 마지막 조회는 `schema: 16`이다. 011~015는 GPU 관측·프로필·계획·결과 해시·조언 기록을 추가한다. 016은 원격 접속용 테이블 8개를 빈 상태로 만든다. 기존 PC·모바일 자격으로 원격 기기가 등록되지는 않는다. 새 설치용 `init`을 반복하거나 기존 코드를 구동하지 않는다.

[시작과 재기동](#3-시작과-재기동)의 두 터미널에서 예제 경로를 기존 `AIRM_HOME`으로 바꾼다. API를 먼저 열어 실행 ID·상태·인용을 확인한다. 이전 대기열은 그대로 남으므로 시작을 원하지 않는 조건을 취소한 뒤 작업자를 켠다. GPU 자동 선택은 새 계획을 검토하고 수락할 때만 사용한다.

## 6. 프로젝트와 실행 양식

자기 모델을 학습할 때는 [일반 연구용 양식](configs/research/project.example.json)의 `research`를 사용한다. §8은 장치 검증을 위한 고정 예제다. **일반 연구는 한 건부터 여러 조건까지 §3의 작업자가 순서대로 시작한다.** PC에서 프로젝트와 환경을 등록한 뒤에는 실행마다 허가 파일을 만들거나 작업자를 바꿀 필요가 없다.

### 일반 학습을 CPU로 먼저 확인하기

§1·2에서 만든 환경을 사용한다. 저장소 루트에서 처음 한 번만 실행한다. 예제에만 다항 회귀와 합성 입력을 쓴다.

```sh
umask 077
export AIRM_DEMO="$HOME/.local/share/airm-demo"
export AIRM_HOME="$AIRM_DEMO/data"
python3 - <<'PY'
import json, os, shutil
from pathlib import Path
base = Path(os.environ["AIRM_DEMO"])
template = Path("configs/research")
root = base / "research"
root.mkdir(mode=0o700)
spec = json.loads((template / "project.example.json").read_text())
for name in spec["files"] + spec["data"]:
    shutil.copyfile(template / name, root / name)
spec["root"] = str(root)
spec["research"]["venv"] = str(Path("configs/training/.venv").resolve(strict=True))
with (base / "research.json").open("x") as out:
    json.dump(spec, out, ensure_ascii=False)
PY
(cd server && uv run --locked python -m airm allow "$AIRM_DEMO/research.json")
```

1. **설정 → PC 관리 열기**에서 지침과 등록 범위를 대조한 뒤 등록하고 **현재 코드 등록**으로 버전을 만든다. **실험 → 새 묶음**에서 이름을 입력한다.
2. 한 조건으로 먼저 실행해도 된다. 비교 예제는 차수 `degree` 3, `steps` 36, 시드 291로 정하고 두 번 **복제**한다. 세 조건에 `lr`을 각각 `0.025`, `0.080`, `0.155`로 넣고 기준을 첫 실행으로 둔다. **순서와 명령 확인**에서 실제 인자와 한도를 보고 등록한다.
3. 실행 상세에서 종료 코드, 지표 수집, 로그·체크포인트와 **기준과 비교**를 확인한다. 값의 차이는 대상에서 기준을 뺀 값이다. 조건을 바꾼 재실행은 새 ID를 받는다.

### 자신의 모델과 자료 사용하기

PC가 읽고 실행해도 되는 프로젝트와 환경만 등록한다. 저장소 밖에 등록 JSON을 둔다. PC에서 연구 저장소의 지침·작업 폴더·브랜치와 권한을 먼저 확인한다. `allow`는 지침의 의미를 판정하지 않는다. 같은 OS 사용자와 등록한 코드·패키지를 신뢰하는 1인용 환경이다. 로그인 파일, 인증 키, 비공개 설정은 입력에서 뺀다. 명령 인자와 출력은 실행 기록에 남는다.

| 바꿀 대상 | 설정과 동작 |
| --- | --- |
| 프로그램 | `root`는 정규 절대 경로다. `cwd`, `files`, `entry`, `data`는 루트 기준이다. 실행할 `.py`는 `cwd` 아래에 두고 가져올 모듈과 함께 `files`에 넣는다. 지정된 `AGENTS.md`도 포함한다. 소스는 UTF-8 파일당 4 MiB, 합계 16 MiB 이내다. 경로 이탈·링크·프로젝트 중첩을 거부한다. |
| 환경 | `research.venv`에 설치가 끝난 CPython 가상환경의 절대 경로를 넣는다. Ubuntu Python 또는 uv로 설치한 별도 CPython을 사용할 수 있다. 비워 두려면 필드를 빼고 Ubuntu 표준 라이브러리를 쓴다. `-SBu`로 실행해 사용자 패키지와 `.pth` 초기화에 의존하지 않는다. 패키지는 읽기 전용이다. 네트워크가 차단되므로 모델 가중치와 데이터는 미리 준비한다. 환경이 달라지면 실행을 보류한다. |
| 데이터 | `data`는 개별 파일, `research.inputs`는 입력 이름과 외부 폴더의 매핑이다. 예를 들어 `{"images":"/absolute/path/to/images"}`는 사본의 `/data/images`가 된다. 일반 연구는 128 MiB 초과 데이터와 큰 체크포인트도 처리한다. 내용 대조와 사본 저장에 필요한 디스크·시간을 고려한다. `dataset`과 `split`에는 판본과 분할을 적는다. |
| 인자와 시드 | `research.arguments`는 원소 하나당 인자 하나다. 입력 칸 안의 공백과 줄바꿈은 한 인자에 포함된다. 셸 확장을 하지 않는다. 제출 전 **순서와 명령 확인**에서 인자 배열을 대조한다. `research.defaults`의 문자열은 직접 편집하고 `parameters`에 열거한 값은 목록에서 선택한다. 선택 목록과 조건 비교에서 문자열은 JSON으로 표시한다. 바깥 따옴표는 전달하지 않는다. `""`는 빈 문자열, `\n`은 줄바꿈, `\u0020`은 공백 한 칸이다. 지정한 이름은 모두 `{lr}`처럼 인자에 넣는다. 필요 없는 목록과 기본값은 뺄 수 있다. 인자 편집은 기본 허용이고 `editable_arguments: false`로 양식을 고정할 수 있다. 시드는 `AIRM_SEED`와 선택 인자 `{seed}`로 전달한다. 큰 정수는 십진 문자열을 쓴다. |
| GPU | §8의 CUDA 환경 또는 자체 환경을 준비한다. `nvidia-smi --query-gpu=name,uuid --format=csv,noheader`로 로컬에서 확인한 전체 UUID를 최상위 `gpu_uuid`에 지정한다. 예제 CUDA 환경은 `configs/training/.venv-cuda`의 절대 경로다. GPU가 등록되면 **GPU · 연구용**이 기본 선택이다. 실행 전 장치와 인자를 확인한다. |
| 시간과 메모리 | 한도는 기본으로 비어 있다. 조건마다 `timeout_s`, `memory_limit_mib`, `vram_limit_mib`를 정할 수 있다. RAM은 서비스 전체, VRAM은 해당 실행 프로세스의 합계를 표본으로 감시한다. 표본 사이에는 초과가 가능하다. 시작 여유량 `min_vram_mib`는 실행 중의 상한과 별개다. |

**기본 GPU 정책**인 `research.sharing`의 `available`은 여유 VRAM이 0보다 크고 직접 정한 최소량 이상이면 장치 조건을 충족한다. 최소량 기본값은 0 MiB다. 외부 앱·높은 사용률·적은 여유량은 경고한다. 외부 프로그램이 실행됐다는 이유로 대기하거나 학습을 끊지 않는다. 실제 할당 실패나 속도 저하는 가능하다. 대상 장치·가용량 확인 실패와 이전 실행의 종료 불명은 새 시작을 막는다. 다른 프로그램을 종료하지 않는다.

- **엄격한 단독 실행** 또는 `sharing`의 `exclusive`는 외부 계산이 없고 저부하일 때 시작한다. 새 외부 계산이 생기면 AIRM의 해당 실행만 중단한다. `desktop`은 등록한 그래픽 겸용 앱과 10초간 저부하를 확인한 뒤 시작하는 선택 사항이다.
- 예제 [fit.py](configs/research/fit.py)처럼 `AIRM_BACKEND`에서 `cpu` 또는 `cuda`를 읽고 `AIRM_DATA=/data`에서 입력을 읽는다. `/code`와 `/data`는 읽기 전용이다. 결과를 실행별 `AIRM_OUTPUT=/out`에 기록한다. `required_outputs`에는 이 폴더 기준의 필수 파일을 적는다. 호스트 커널·드라이버와 패키지 자체는 자동으로 보존하지 않으므로 환경 잠금 파일도 보관한다.
- 수치 비교가 필요하면 `metrics.json`에 `schema` 1, `AIRM_RUN_ID`와 같은 `run_id`, 원소 한 개의 `observations` 배열을 쓴다. 원소에는 `AIRM_EVALUATION`을 JSON으로 읽어 전체 필드를 복사하고 유한한 수치 `value`를 추가한다. 지표가 없거나 CUDA 사용 근거를 확인하지 못하면 정상 종료와 수집 성공을 따로 표시한다.
- [기본 CPU 양식](configs/project.example.json)은 §4 예제용이다. `research` 없이 지정한 `entry`를 `/usr/bin/python3.14 -ISu /code/<entry> --seed <정수>`와 이름순 열거 인자로 실행한다. 이 양식은 데이터 합계 128 MiB 이내다. `simulation`은 모의 대화 허용 여부다.

## 7. 전체 검사

일반 작업자와 다른 사본의 통합 검사가 없는 시간에 실행한다. 설치판을 호출하지 않는 격리 회귀는 §9의 네임스페이스를 만들 수 있는 개발 터미널에서 실행한다. §5에서 남은 감독 서비스도 먼저 확인한다. 이 버전의 `tests/`는 같은 Ubuntu 사용자의 다른 통합 검사 묶음이 끝날 때까지 최대 10분 기다린다. 이 잠금은 검사 전용이다. §8에서 장치 없이 등록하는 `--check-in`도 같은 순서를 기다린다. 실제 GPU 도우미는 검사 중 자동으로 시작하지 않으며 충돌 시 즉시 중단한다. 이전 사본의 검사·일반 작업자와 실행 서비스는 따로 중지 여부를 확인한다. 같은 OS 사용자의 작업자는 자료 경로가 달라도 한 개만 허용한다. `already_running`, `worker exited` 또는 `other AIRM service`가 나오면 원래 작업자가 자기 실행을 수습할 때까지 기다린다. `active/exited`도 다른 사본에서 지우지 않는다. 서비스가 남으면 해당 자료의 소유자가 대기열과 승인 범위를 확인한 뒤 원래 자료 경로에서 §5의 복구 절차를 따른다.

§1과 [원격 모듈 설치·검사](docs/REMOTE_BUILD.md)를 마친 뒤 저장소 루트에서 다음을 실행한다. 서버 검사는 격리 사본과 모의 stdio를 사용한다. 통합 검사는 루프백 서버, 임시 사용자 서비스, 실제 짧은 CPU 작업과 새 Chrome 프로필을 사용한다. 실제 계정, GPU 실행, 실기기와 외부 전송은 포함하지 않는다. 추가로 [이전 GPU 실행 이관](docs/VALIDATION.md#기존-gpu-실행과-원격-권한-확인)과 [PC와 원격 권한 대조](docs/REMOTE_BUILD.md#gpu-담당자-변경과-함께-검사할-때)를 실행한다.

```sh
export AIRM_CHECK="$(mktemp -d /tmp/airm.XXXXXXXX)"
(cd web/relay && npm run typecheck && npm test)
(cd web && npx --no-install prettier --check src tests scripts relay/src relay/tests && npm run test && npm run typecheck && npm run build)
(cd server && uv run --locked pytest tests -q --basetemp="$AIRM_CHECK/server" && uv run --locked pyright)
(cd server && uv run --locked ruff check airm tests ../tests ../configs)
(cd server && uv run --locked ruff format --check airm tests ../tests ../configs)
(cd server && uv run --locked pytest -p no:cacheprovider ../tests -qs --basetemp="$AIRM_CHECK/integration")
```

서버 검사가 많은 임시 파일을 쓴다. `/tmp`에서 `Disk quota exceeded`가 뜨면 해당 검사가 끝난 뒤 사용자 디스크에 새 시험 폴더를 만든다. 위 첫 줄을 `export AIRM_CHECK="$(mktemp -d "$HOME/.airm.XXXXXX")"`로 바꾸고 서버 검사의 `--basetemp`를 `"$AIRM_CHECK/u"`로 지정해 전체를 다시 실행한다. 짧은 경로는 Unix 소켓 길이 제한에도 도움이 된다. 다른 실행의 폴더와 진행 중인 시험은 그대로 둔다.

**별도 선택 검사**로 설치판 Codex 0.180.0-alpha.5.1의 안정 JSON 스키마 생성을 허용한 경우에만 다음 블록을 실행한다. [설치판별 확인 범위](docs/VALIDATION.md#설치판-교체와-이전-동의-차단)를 확인한다. 스키마 생성용 하위 명령만 호출한다. 실서버·계정은 열지 않는다. 다른 설치판으로 바뀌면 같은 검사를 다시 하고 메시지 계약을 검토한다.

```sh
mkdir "$AIRM_CHECK/home"
(cd "$AIRM_CHECK" && env -i PATH="$PATH" HOME="$AIRM_CHECK/home" CODEX_HOME="$AIRM_CHECK/home" /usr/lib/chatgpt/resources/codex app-server generate-json-schema --out "$AIRM_CHECK/schema")
(cd server && AIRM_SCHEMA="$AIRM_CHECK/schema" uv run --locked pytest tests/test_protocol.py tests/test_live.py tests/test_gpu_peer.py tests/test_gpu_exchange.py tests/test_gpu_consult.py tests/test_gpu_metrics.py -q --basetemp="$AIRM_CHECK/protocol")
```

각 검사 위치는 방금 만든 시험 경로 아래에 둔다. pytest의 `--basetemp`는 해당 경로를 비우므로 기존 자료 경로를 넣지 않는다. 시험 종료와 서비스 해제를 확인한 뒤 이번에 만든 `AIRM_CHECK`만 정리한다. 비식별 결과는 [검증 기록](docs/VALIDATION.md)에 있다.

기본 통합 검사는 새 Chrome 프로필 전용 인증서와 Python 루프백 프록시로 HTTPS를 확인한다. 같은 검사를 [nginx 예시](configs/private-proxy.example.conf)로도 실행할 수 있다. 다음은 Ubuntu에서 패키지 파일만 풀어 구문 검사 후 임시 루프백 프록시를 기동·종료하는 추가 검사다. §7 첫 블록에서 만든 새 시험 경로를 사용한다. 운영체제의 신뢰 저장소와 서비스 설정은 건드리지 않는다. 실제 푸시 전송 대신 모의 수신자와 서명·암호문을 대조한다.

```sh
mkdir "$AIRM_CHECK/nginx"
(cd "$AIRM_CHECK/nginx" && apt-get download nginx && dpkg-deb -x nginx_*.deb pkg)
(cd server && AIRM_TEST_NGINX="$AIRM_CHECK/nginx/pkg/usr/sbin/nginx" uv run --locked pytest -qs ../tests/test_phone_https.py --basetemp="$AIRM_CHECK/tls")
```

[GPU 화면의 브라우저별 검사](docs/VALIDATION.md#gpu-화면의-브라우저별-검사)에서는 루프백 API와 모의 장치·모델 응답을 사용한다. 같은 PC에서 [Linux WebKit 추가 검사](docs/VALIDATION.md#linux-webkit-추가-검사)도 실행할 수 있다. 위 nginx 패키지와 새 시험 경로를 사용한다. 별도 네임스페이스의 8443·로컬 인증서·모바일 소켓을 통해 로그인·재인증, 알림 권한과 열기, 두 기기의 결정 일치를 확인한다. 알림과 iPhone 설치는 모의다.

## 8. 고정된 합성 학습

### 실제 CPU 학습

§1의 CPU 잠금 환경을 설치하고 §2의 예제를 초기화한 뒤 루트에서 실행한다. 새 폴더에 [코드·합성 데이터 명세·양식](configs/training)을 복사해 PC 등록 후보로 올린다. 이 블록은 처음 한 번만 쓴다.

```sh
umask 077
export AIRM_DEMO="$HOME/.local/share/airm-demo"
export AIRM_HOME="$AIRM_DEMO/data"
python3 - <<'PY'
from pathlib import Path
import os, json, shutil
base = Path(os.environ["AIRM_DEMO"])
example = Path("configs/training")
project = base / "cpu-training"
project.mkdir(mode=0o700)
for name in ("train.py", "synthetic.json"):
    shutil.copyfile(example / name, project / name)
spec = json.loads((example / "project.example.json").read_text())
spec["root"] = str(project)
(base / "cpu-training.json").write_text(json.dumps(spec, ensure_ascii=False))
PY
(cd server && uv run --locked python -m airm allow "$AIRM_DEMO/cpu-training.json")
```

**설정 → PC 관리 열기**에서 범위와 PyTorch 버전을 보고 두 번째 프로젝트를 등록한다. 현재 코드를 등록한 뒤 **실험 → 새 묶음**에서 이름을 입력한다. 시드 17과 학습률 0.01·0.05, 기준 1번을 확인하고 **순서와 명령 확인 → 2건 등록**을 누른다. 128개 표본의 작은 선형 회귀 모델을 각각 24단계 학습하고 별도 32개 표본의 MSE를 비교한다. 실행 상세의 **검증 손실** 슬라이더와 **가중치 갱신과 체크포인트 대조**에서 변화와 마지막 기울기를 읽는다. 낮은 손실을 개선으로 표시한다. 사전 가설을 지정하지 않았다면 가설 판정은 유보한다.

- `runs/<실행 ID>/`에 계획·실제 명세, 시작·종료, 표준 출력·오류와 자원 표본을 둔다. `out/`에는 `observations.jsonl`, `metrics.json`, `checkpoint.json`이 있다. 체크포인트는 세 가중치와 조건을 담은 JSON이다. 수집기가 고정 합성 양식의 24단계를 독립 계산해 매 단계의 학습·검증 손실과 기울기 크기, 최종 가중치를 대조한다. `training_trajectory`가 표시되면 종료 코드가 0이어도 해당 수치는 비교에서 제외된다. 원래 실행의 로그와 체크포인트를 먼저 대조한다.
- `/code`·`/data`·`/packages`는 읽기 전용이다. 등록 허용 파일과 런타임 패키지 트리 해시를 대조한다. 설치 폴더가 변하면 실행을 보류한다. 설치·교체 전에는 진행 중인 감독과 대기열을 확인한다. 기존 실행의 재현에는 당시 잠금 파일과 동일한 설치 환경이 필요하다.

### CUDA 준비와 중지

PC에서 실제 장치 조회와 실행을 구분한다. 이 버전의 대상은 RTX 5060 Ti 8GB 한 장이다. §1의 CPU 환경과 별도 경로에 PyTorch 2.16.0+cu132와 CUDA 사용자 라이브러리를 설치한다. 패키지와 캐시에 수 GiB가 필요하다. 다음 두 명령은 드라이버를 바꾸거나 GPU 작업을 시작하지 않는다. 장치 조회도 허용한 PC에서만 한다.

```sh
(cd configs/training && UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --locked --no-dev --extra cuda --link-mode copy --python /usr/bin/python3.14)
(cd server && uv run --locked python -m tests.live_gpu)
```

### 점유로 보류될 때

위의 `tests.live_gpu` 명령을 인자 없이 실행하면 조회만 한다. `server`에서 `uv run --locked python -m tests.live_gpu --explain`을 쓰면 계산·그래픽 목록에 모두 보이는 수와 계산에만 보이는 수를 분리해 읽는다. `compute`는 [계산 컨텍스트가 있는 프로세스 수](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html)이고, [GPU 전체 사용률](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)은 최근 표본 구간에 GPU에서 커널이 실행된 시간의 비율이다. 두 값으로 개별 프로그램이 지금 학습 중인지 판단할 수 없다.

**일반 연구 기본값** 행이 §6의 현재 장치 조건을 보여 준다. 같은 표본에서 `busy`와 `장치 조건 충족`이 함께 나올 수 있다. 실제 시작 시 등록한 최소 여유량과 공유 정책, 슬롯을 다시 확인한다. 아래 표는 B4와 고정 합성 시험의 판정이다.

| 조회 결과 | AIRM 동작 |
| --- | --- |
| `compute 3 busy`처럼 계산 프로세스가 남아 있음 | 기본 진단과 고정 합성 시험은 사용률이 낮아도 기다린다. |
| `compute 0 insufficient_memory` | 여유 VRAM이 부족하다. 조회 명령의 기준은 B4용 512 MiB다. CUDA 학습은 1536 MiB 이상이 필요하다. |
| `absent`, `probe_error`, 대상 확인 실패 | 시작하지 않는다. PC에서 장치와 조회 결과를 다시 확인한다. |
| `compute 0 idle` | B4의 장치 조건을 충족한다. 각 실행은 별도 허용과 입력·환경·슬롯 검사까지 통과해야 시작한다. |

실험 상세에서 보류 사유와 최소 메모리를 확인한다. 일반 대기열의 미예약 GPU 작업은 슬롯을 차지하지 않아 독립 CPU 작업이 진행될 수 있다. 작업자는 배정이 가능한 동안 기본 10초 주기로 보류된 장치를 다시 확인한다. 새 작업의 첫 조회가 늦어지거나 이전 실행이 끝나면 다음 조회까지 간격이 더 짧을 수 있다. CUDA의 시작 허용이 만료되면 같은 묶음의 허용을 다시 확인한다. 아래 두 수동 시험 명령은 점유 중에 실행을 예약하지 않는다.

### CUDA 환경 확인과 실장치 시험

장치가 바쁘거나 사용할 수 없어도 고정 패키지와 화면을 따로 확인할 수 있다. CUDA 환경 설치 후 일반 작업자와 실행 서비스를 정지한 시험 환경에서 다음을 실행한다. 첫 검사는 가짜 장치 ID로 두 조건을 등록하고 일반 작업자의 보류 상태와 취소를 확인한다. 두 번째는 작업자를 켜지 않고 일반 연구 양식에서 단건과 세 조건을 등록하고 취소한다. 두 검사 모두 실행 시작 0건을 확인한다. 패키지 가져오기는 장치 파일이 없는 별도 격리 환경에서 한다. 검사 종료 뒤 방금 만든 시험 경로만 정리한다.

```sh
export AIRM_DRY="$(mktemp -d /tmp/airm-dry.XXXXXXXX)"
(cd server && uv run --locked python ../tests/manual_cuda.py --check-in "$AIRM_DRY/check")
(cd server && uv run --locked python ../tests/manual_research.py --check-in "$AIRM_DRY/research")
```

이 PC에서 [B4와 고정 합성 시험](docs/VALIDATION.md#제한적-공존에서-실제-b4와-cuda) 4건, [일반 연구용 CUDA](docs/VALIDATION.md#일반-연구용-cuda와-점유-판정) 4건을 서로 다른 허용 범위로 확인했다. **두 시험의 실행 횟수는 모두 소진됐다.** 아래 절차는 별도 허용을 받은 B4와 고정 합성 시험에만 쓴다. 자동 검사에는 들어가지 않는다. 두 도우미는 매번 새 자료 경로와 새 ID를 만든다.

1. 기존 허용 횟수와 미시작 여부를 대조한다. 일반 작업자를 닫고 잔여 서비스 0건, 대상 한 장, 계산 점유 0건, 유휴와 여유 메모리를 확인한다. 불명·점유 상태에서는 멈추고 다른 작업을 종료하지 않는다.
2. `server`에서 `uv run --locked python -m tests.live_gpu --run-two-in /NEW/PRIVATE/B4`를 사용한다. 마지막 인자는 저장소 밖에 존재하지 않는 새 절대 경로로 바꾼다. B4는 비학습 두 건으로 1 MiB 채우기와 16바이트 읽기, 실행별 시작 1회·중첩 0·VRAM 표본·슬롯 해제를 대조한다.
3. B4가 통과하고 별도 합성 학습 허용, 유휴·1536 MiB 이상 여유를 재확인한 경우에만 `uv run --locked python ../tests/manual_cuda.py --run-two-in /NEW/PRIVATE/TRAIN`을 사용한다. 새 격리 프로젝트와 DB에서 Chrome으로 두 조건을 등록해 해당 묶음만 허용한다. CPU 대체 실행은 없다. **이 도우미와 아래 수동 등록을 같은 두 건의 승인으로 중복 실행하지 않는다.**
4. 고정 학습을 직접 등록할 때는 별도 승인된 연구 폴더에 같은 두 파일을 두고 [양식](configs/training/project.example.json)의 `root`, `training`을 실제 경로와 `cuda`로 바꾸고 PC가 확인한 `gpu_uuid`를 추가한다. `allow` 후 PC에서 등록·코드 생성·두 조건 등록을 마친다. 일반 작업자에서는 보류된다. PC가 명령·두 실행 ID·대상 장치를 대조한 뒤 기존 작업자를 닫고 `uv run --locked python -m airm worker --cuda-batch <묶음ID>`로 해당 묶음만 지정한다.
5. 시작 허용은 현재 부팅에서 10분간 유효하다. 실행당 60초, PyTorch 할당 비율 3%, 프로세스 VRAM 표본 합계 1 GiB 초과 시 중단한다. 드라이버 비용은 별도이고 표본 사이 순간 초과는 막을 수 없다. B4와 CUDA 모두 감독 단절·2초 이상 감시 신호 누락·새 외부 계산 점유 시 해당 실행의 자식만 중단한다. 다음 시작을 막으려면 작업자를 정지하고 아직 시작하지 않은 건을 취소한다. 시작한 건은 감독과 종료 기록을 확인한다. 재기동은 §3의 일반 작업자를 사용한다. 확인되지 않은 실행은 재시작하거나 승인 횟수에서 빼지 않는다.

## 9. Codex 실연동 준비

**기본값은 꺼짐이다.** Ubuntu PC 두 프로필에서 전용 사용자 서비스, 별도 ChatGPT 로그인, 실제 GPT-6.2 Sol의 한 줄 변경 승인·거절과 최종 답변을 확인했다. [실제 확인 범위](docs/VALIDATION.md#실제-codex-대화와-승인)를 먼저 읽는다. 개인 연구 파일과 다른 프로젝트로의 전송은 별도 결정이다. 일반 모의 대화와 실험에는 로그인이 필요 없다.

### 전용 작업자와 로그인

1. §2의 `AIRM_HOME`과 같은 자료 경로로 `server/`에서 실행한다. 실제 실행할 터미널에서 `uv run --locked python -m airm codex-check --user-service`가 `offline sandbox OK · paired user service OK`로 끝나야 한다. 가짜 인증 표식과 파일만 쓰며 계정·모델에 연결하지 않는다. 설치판 경로는 `/usr/lib/chatgpt/resources/codex`다. 버전·해시가 달라지면 §7의 안정 스키마와 아래 절차를 다시 검증한다.
   - 설정의 `cli_version`이 없거나 현재 지원하는 버전과 다르면 `codex_binary`로 차단한다. 이전 동의의 버전 문자열만 바꿔 재사용하지 않는다. 기존 전송을 끄고 작업자 종료와 사본 봉인, 이미 사용한 한도를 확인한다. 새 버전에서 전송이 허용된 경우에만 새 시험 초안을 만든다.
2. 이 PC의 일반 `systemd --user`에서 격리 공간을 직접 만들면 AppArmor가 UID 매핑을 거부했다. `--user-service`는 검사에 통과한 PC 터미널이 Codex를 격리하고, 대기열은 일시 사용자 서비스가 맡는다. 이 터미널은 열어 둔다. `codex_namespace_denied`나 도구 격리 오류가 계속되면 §3의 일반 작업자를 사용한다. 관리자 권한, AppArmor 예외, 호스트 인증서 변경은 필요하지 않다.
3. 로그인과 외부 통신을 허용한 뒤 아래 명령으로 **전용 홈에 직접 로그인**한다. 처음 만드는 새 경로에만 적용한다. 기존 홈 또는 개인 로그인 파일을 복사하지 않는다. 작업자를 멈춘 상태에서 로그인·갱신한다.

```sh
umask 077
(
  : "${AIRM_HOME:?먼저 AIRM_HOME을 지정하세요}"
  mkdir -m 700 "$AIRM_HOME/secrets/codex-home" || exit 1
  cd "$AIRM_HOME/secrets/codex-home" || exit 1
  set -C
  printf '%s\n' 'forced_login_method = "chatgpt"' 'cli_auth_credentials_store = "file"' > config.toml || exit 1
  env -u OPENAI_API_KEY -u CODEX_API_KEY -u CODEX_ACCESS_TOKEN CODEX_HOME="$PWD" /usr/lib/chatgpt/resources/codex login
)
uv run --locked python -m airm codex-account
```

마지막 명령은 전용 홈의 로컬 선택 정보만 읽는다. `account_tag`, `workspace_tag`, `target`은 원래 ID와 다른 비교용 값이다. `verified: false`는 서버 확인 전이라는 뜻이다. 인증 파일·키·이메일·원래 ID를 채팅이나 저장소에 옮기지 않는다. 계정과 워크스페이스를 대조하고 모델 선택기에서 정확한 이름과 포함량을 확인한다. 비용이나 자동 크레딧 사용이 불분명하면 실제 전송을 켜지 않는다. AIRM은 구매 요청을 보내지 않으며 제공자의 과금·잔액을 보증하지 않는다.

### 시험용 사본과 전송 범위

1. 다른 연구 폴더 밖에 새 프로젝트를 만들고 `printf 'first\n' > line.txt`로 파일 하나만 만든다. `root`에 이 폴더의 절대 경로, `name`에 시험 이름, `files`에 `["line.txt"]`를 넣은 JSON을 프로젝트 밖에 둔다. §2의 `allow` 후 PC의 **지침과 범위 확인 후 등록 → 현재 코드 등록**을 거친다. 프로젝트와 코드 버전의 전체 ID를 복사한다.
2. 계정·워크스페이스·모델·시험 파일·전송 범위·유효 기한과 두 한도를 정한다. `server/`에서 아래 자리 변수에 **확인한 값**을 넣는다. 이름 없는 워크스페이스에서만 `--unnamed-workspace`를 쓰고, 이름이 있으면 `--workspace-name "$NAME"`으로 바꾼다. 기한은 Unix 밀리초다. 기존 설정이 있으면 기본적으로 덮어쓰지 않는다. 새 시험에 동의한 경우에만 `codex-disable` 후 `codex-status`의 현재 `scope`를 `--replace-disabled "$SCOPE"`로 지정할 수 있다.

```sh
uv run --locked python -m airm codex-trial --target "$TARGET" --model "$MODEL" \
  --project-id "$PROJECT" --revision-id "$REVISION" --unnamed-workspace \
  --expires-at "$EXPIRES_MS" --max-tasks "$TASKS" --max-requests "$REQUESTS"
uv run --locked python -m airm codex-status
```

3. 전용 설정 `$AIRM_HOME/secrets/codex.json`은 소유자 전용 0600이며 처음에는 꺼져 있다. [필드 예시](configs/codex.example.json)를 참고한다. 시험 허용 ID 하나당 최대 8작업·24요청이다. 요청 한도는 **새 대화의 계정 경로 조회와 모델 호출을 합산**한다. 추가 지시나 도구 결과 반영에도 모델 호출이 생길 수 있다. 실패한 전송 시도도 차감한다. 설정 변경으로 새 허용 ID가 생기므로 이미 사용한 횟수와 사용자가 정한 총한도를 별도로 대조한다. 합의된 잔여량을 넘기거나 소진된 동의를 재사용하지 않는다.
4. `codex-status`에서 전용 로그인과 같은 `target`, 모델·프로젝트·코드 ID·기한·잔여 한도를 대조한다. 전송할 인증·라우팅 정보, 지시, 선택한 파일과 지침, diff와 도구 출력, 기존 구독 사용을 명시적으로 확인한다. 기존 작업자를 종료하고 **방금 검토한 초안**의 `scope`를 `SCOPE`에 넣은 뒤 아래 명령을 실행한다. API는 §3과 같다. 설정·로그인이 불일치하거나 설치판의 직접 패치 도구를 확인하지 못하면 기동 또는 작업을 차단한다.

   ```sh
   uv run --locked python -m airm codex-enable --scope "$SCOPE"
   uv run --locked python -m airm worker --user-service --codex
   ```

5. PC의 **작업 → 실제 Codex 대화 열기**에서 고정된 지시로 시작한다. 추가 지시는 실행 중 요청 대기 전에만 보낸다. 시험은 새 사본마다 한 작업이다. 모의와 달리 실제 요청 ID가 나타나야 한다. 고정 시험은 모델에 패치 제안을 요청하고, 실제 파일 쓰기 결정은 사람이 한다. 변경 전후와 끝 줄바꿈, 프로젝트·세대·요청을 확인하고 **한 번 허용** 또는 **거절**을 누른다. 결정·송신·요청 해제·항목 종료·작업 상태·사본 대조를 구분한다.
6. 일회 허용, 거절, 사용자 중단, 10분 만료, 송신 직후 단절은 각각 별도 대화로 시험한다. 단절 사례에만 **단절 시험**을 선택하고 거절한다. 전달 불명이면 재전송하지 않는다. PC에서 종료를 확인하고 각 사본을 봉인한다. 허용·거절 중 최소 한 건에는 추가 지시가 있어야 한다.
7. 대화를 닫고 전용 작업자를 정지한 뒤 아래 명령으로 전송을 끈다. 긴급 철회 시 같은 `AIRM_HOME`으로 다른 터미널에서 먼저 끌 수 있다. 이미 시도한 요청의 결과는 되돌릴 수 없으므로 전용 작업자를 정지하고, §3의 일반 작업자로 복구해 이전 대화를 봉인하고 파일과 기록을 대조한다. 끈 뒤 같은 설정을 다시 켜도 이미 사용한 횟수는 유지된다.

   ```sh
   uv run --locked python -m airm codex-disable
   uv run --locked python -m airm codex-status
   ```

### 일반 프로젝트에서 사용하기

같은 자료 저장소에서 다섯 시험을 통과하고 `trial_verified`가 참인 경우에만 가능하다. 작업자를 정지하고 전송을 끈 상태에서 현재 `scope`를 확인한다. 동일한 계정·워크스페이스·모델로 **별도 허용한** 프로젝트와 코드 버전, 기한과 한도를 지정해 새 초안을 만든다.

```sh
uv run --locked python -m airm codex-project --scope "$SCOPE" \
  --project-id "$PROJECT" --revision-id "$REVISION" \
  --expires-at "$EXPIRES_MS" --max-tasks "$TASKS" --max-requests "$REQUESTS"
uv run --locked python -m airm codex-status
```

초안은 꺼진 상태다. 새 `scope`와 실제 파일·지침 전송 범위를 다시 대조하고 위 4단계로 기동한다. **작업 → 허용한 코드 버전 → 실제 Codex 대화 열기**에서 자유롭게 지시를 입력한다.

- 모델에 기존 코드가 필요하면 **코드 첨부**를 펼쳐 이번 지시에 넣을 파일의 경로와 해시를 확인하고 선택한다. 기본 선택은 0개다. 등록한 `files` 중 현재 작업 사본의 선택한 파일만 경로·SHA-256·전체 내용과 함께 지시에 추가한다. 비밀값이나 허용 범위 밖의 자료가 있으면 선택하지 않는다. 파일이 바뀌었거나 메시지가 너무 크면 전송 전에 거부한다.
- **작업 시작**을 누르면 첨부한 내용도 모델에 전달될 수 있고 로컬 작업 기록과 백업에 남는다. 작업마다 선택은 초기화되며 같은 대화에는 이전 문맥이 남는다. 프로젝트 지침과 도구 결과·diff도 전송 범위에 포함된다. **지시와 선택한 사본 내용**에서 실제로 준비한 메시지를 읽고 송신 상태를 따로 확인한다.
- 작업 기록에서 항목, 누적 diff와 최종 메시지를 확인한다. 승인할 수 있는 범위는 선택한 기존 파일 사본의 일회 변경이다. 셸로 다른 파일을 읽거나 명령·네트워크·추가 권한을 승인하는 기능과 원본 자동 반영은 지원하지 않는다. 종료는 위 7단계, iPhone 경로는 §10을 따른다.

## 10. 사설 접속과 알림

PC에서 기존 관리용 루프백과 별도 Unix 소켓을 함께 쓴다. 프록시가 직접 쓰는 `$AIRM_HOME/mobile.sock`의 절대 경로는 [Linux의 소켓 경로 크기](https://man7.org/linux/man-pages/man7/unix.7.html)에 따라 UTF-8 기준 107바이트 이내여야 한다. 초과하면 `private_socket_path_too_long`으로 기동을 거부한다. 기존 연구 자료는 옮기지 말고 새 시험에 짧은 전용 경로를 쓴다. PC에서는 실제 휴대폰이나 외부 발송 없이 §7의 시험을 진행할 수 있다. **아래 설정 예시는 기본 비활성이다.** 운영 VPN·이름·HTTPS 신뢰·기기 등록, 외부 제공자 발송의 동의는 서로 구분한다.

**PC에서만 설정을 검사할 때** Ubuntu의 nginx 1.28.3은 `-t`에서도 지정한 포트에 잠시 `listen`을 호출했다. 사설 접속을 열기 전에는 `CHECK_DIR`에 권한 0700인 임시 폴더의 절대 경로를 지정하고 두 설정 파일을 그곳에 복사한다. 사본의 수신 설정만 `listen unix:/임시폴더/test.sock ssl;`로 교체한다. `/임시폴더`에는 실제 절대 경로를 적는다. 인증서와 키의 경로를 확인하고 `nginx -p "$CHECK_DIR/" -e stderr -c nginx.conf -t`로 검사한다. 이 검사는 실제 VPN 주소와 기기 접속을 검증하지 않는다.

1. 기존 VPN의 PC 주소와 허용한 피어의 정확한 주소, 신뢰된 인증서와 AIRM 전용 호스트명을 확인한다. [쿠키는 같은 호스트의 포트 사이에 공유될 수 있다](https://datatracker.ietf.org/doc/html/rfc6265#section-8.5). 그 이름을 다른 앱과 공유하지 않는다. 운영 허용 후에만 자료 소유자 계정의 `$AIRM_HOME/secrets/private-proxy/`(0700)에 [전용 nginx 설정](configs/private-nginx.example.conf)은 `nginx.conf`로, [프록시 설정](configs/private-proxy.example.conf)은 `private-proxy.conf`로 둔다. `listen`은 PC의 VPN 전용 주소, `allow`는 허용한 피어 하나로 바꾼다. 인증서·키와 `mobile.sock`의 절대 경로를 지정한다. 관리 포트로 전달하지 않고 공개 리스너·터널·와일드카드 Host를 사용하지 않는다. 시스템 VPN·인증서 신뢰 변경은 별도로 판단한다.
2. [사설 설정](configs/private.example.json)을 `$AIRM_HOME/secrets/private.json`(0600)으로 둔다. 예시는 일반 사용자용 `https://airm.invalid:8443`이다. `origin`에 인증서와 일치하는 소문자 이름과 지정한 포트(1024–65535)를 넣고 경로와 마지막 슬래시는 생략한다. `server_name`에는 호스트명만, `$http_host` 비교값과 `proxy_set_header Host`에는 같은 호스트명과 포트를 넣는다. 기존 443번 프록시는 `origin`과 두 Host에서 `:443`을 모두 생략한다. 한 번에 출처 하나만 허용한다. 사설 접근 범위와 TLS 확인 후에만 `enabled`, `vpn_only_confirmed`, `tls_proxy_confirmed`를 켠다. 이 항목은 운영자의 확인 기록이다. 소켓만으로 VPN 피어를 인증할 수 없으므로 프록시의 수신 주소와 허용 피어를 별도 확인한다.
3. 같은 `AIRM_HOME`으로 세 번째 터미널에서 `cd server` 후 `uv run --locked python -m airm private`를 실행한다. 전용 `mobile.sock`(0600)을 만들며 HTTP 공개 포트를 열지 않는다. 프록시는 이 소켓으로만 전달한다. 별도 터미널에서 같은 `AIRM_HOME`으로 `nginx -p "$AIRM_HOME/secrets/private-proxy/" -e stderr -c nginx.conf -t`를 실행한다. 경로·허용 피어와 전용 수신 주소를 대조한 뒤 같은 명령에서 `-t`만 빼고 실행한다. 사용자용 nginx의 PID와 임시 파일은 [지정한 경로](https://nginx.org/en/docs/switches.html) 안에 둔다. 이 구성은 포그라운드에서 실행되고 해당 터미널에서 `Ctrl+C`로 종료한다. PC 전용 `device` 명령으로 새 기기 자격을 발급한다. 모바일 로그인, 받은함, 결정·결과 조회는 푸시 없이도 쓸 수 있다. 유휴·절대 기한과 홈 화면 앱의 첫 재인증을 확인한다. PC의 `proxy-check`는 `https://airm.invalid` 전용 모의 소켓 명령이다.
4. 발송을 별도로 허용했다면 사설 프로세스를 먼저 정지한다. `uv run --locked python -m airm vapid-init`은 개인키 `secrets/vapid.pem`과 구독 암호화 키 `secrets/subscriptions.key`를 0600으로 한 번만 만들며 기존 파일을 덮어쓰지 않는다. 키는 백업 대상에서 제외된다. 분실·교체 시 PC에서 기존 기기와 구독을 철회하고 새 자격과 키로 다시 구독한다. 원래 키를 덮어쓰거나 비밀값을 웹에서 입력하지 않는다.
5. `allow_apple_push`를 켜고 `vapid_contact`에 제공자와 공유할 실제 `mailto:` 연락처를 설정한다. `uv run --locked python -m airm private --send-push`로 명시적으로 실행해야 발송된다. `.invalid` 시험 출처의 실제 발송은 거부한다. iPhone에서 홈 앱으로 로그인하고 **설정 → 기기 알림** 동의 후 사용자 탭으로 OS 권한을 요청한다. OS가 허용해야 구독한다. 구독 주소·키는 암호화해 저장하고 Apple 허용 목적지에 서명과 암호화한 불투명 참조를 보낸다. 연락처·시각·목적지를 제공자가 볼 수 있다. 잠금 화면 문구는 앱에서 확인하라는 일반 안내다. 서비스 접수와 단말 수신을 구분한다.
6. 기기에서는 **구독 해제**, PC에서는 **기기 철회**를 사용한다. 410 응답은 구독을 폐기하며 자동 재등록하지 않는다. 다시 동의할 때 이전 구독의 해제가 실패하거나 같은 만료 주소가 돌아오면 등록을 중단한다. OS 권한 요청 중 연결이 끊기거나 기기·세션·구독 상태가 바뀌면 설정을 다시 열고 최신 상태를 대조한다. 주소나 포트를 바꾸면 새로 로그인한다. 이전 주소의 구독이 표시되면 서버에서 해제하고 새 주소의 홈 앱에서 명시적으로 다시 구독한다. 변경 전 주소의 구독으로 발송하지 않는다. 발송만 끄려면 사설 프로세스를 정지하고 `allow_apple_push`를 끈 뒤 `private`만 실행한다. 사설 접속도 끄려면 프록시 경로를 닫고 `enabled`를 끄고 프로세스를 종료한다. 실행 중 설정·사용 키 변경이 감지되면 기존 리스너가 차단되므로 의도한 설정을 검토한 다음 재시작한다. 이미 송신한 알림은 회수할 수 없다.
7. 비정상 종료 뒤 `private_socket_exists`가 나오면 같은 자료 경로의 기존 리스너와 소켓 소유자를 확인한다. 종료가 확인된 AIRM 전용 소켓만 관리자가 별도 이름으로 옮긴 뒤 재기동한다. 폴더·소켓 권한을 넓히지 않는다. 네트워크가 끊어지면 화면을 잠그고 복귀 시 최신 상태를 읽는다. 설치한 앱을 오프라인에서 새로 열었다면 연결이 돌아올 때 최신 상태를 조회한다. [온라인 신호가 사설망 연결보다 먼저 온 경우](docs/VALIDATION.md#사설-경로보다-먼저-도착하는-온라인-신호) 대기 화면이 다시 뜨면 화면이 보이고 연결된 동안 750ms 뒤 한 번 더 조회한다. 계속 대기 중이면 VPN 연결을 확인하고 **다시 조회**를 누른다. 자동 전송 큐는 없다. 실제 기기 절차는 [인수인계의 실기기 표](docs/HANDOFF.md)에 있다.

## 11. GPU 자원 최적화

PC에서 합성 학습 계획을 한 번 수락하면 작업자가 허용한 범위에서 후보를 시험하고 본 학습에 쓸 조합을 선택할 수 있다. 이력·여유·시간 한도에 따라 시험 수를 줄이거나 발급을 보류한다. [자동 선택과 복구](docs/VALIDATION.md#t23-자동-선택과-복구)는 RTX 5060 Ti 8GB에서 확인했다. [이전 수동 실측](docs/VALIDATION.md#t23-실장치-단건-비교)의 CNN·Transformer 결과는 사용자가 쌍을 고른 경우다. 두 검증 모두 전체 외부 부하 동등성은 확인하지 못했다. 일반 학습은 계획 기능을 켜지 않아도 된다. [계획 수락과 중지](#계획을-검토하고-중지하기), [PC의 비교 요약 검토](#pc에서-합성-시험-두-건의-조언-검토)는 별개다.

일반 연구 양식의 GPU 실행을 열고 **자원 사용량 → 전체 실행 구간**을 확인한다. 실행 프로세스별 VRAM을 같은 표본 안에서 더한 뒤 그 합의 최댓값과 첫 시점을 표시한다. 아래의 최근 500행은 실시간 확인용이다. 장치 여유, 서비스 RAM, 외부 앱 사용량은 실행 VRAM에 더하지 않는다. 표본 사이의 순간 피크는 놓칠 수 있다. 0은 관측된 값이며 빈 목록과 불명인 합계는 결측이다. 일부만 관측한 새 실행은 첫 관측 전·관측 사이·마지막 관측 후의 결측 수를 나눈다. **관측 근거와 제외 구간**에서 첫 관측과 마지막 관측 시점을 확인한다. 모든 표본이 결측이면 피크를 표시하지 않는다. 이전 저장 요약을 덮어쓰지 않는다. 요약이 없는 이전 실행은 상세를 열 때만 기록에서 계산한다. 설치·검사는 §1·7을 따르고 이전 스키마는 §5의 정지·백업 후 이관 절차를 따른다.

### T23 자동 선택을 재현하는 방법

Ubuntu PC에서 **원안 한 건**과 **자동 계획 한 건**을 별도로 수락한다. 자동 계획에서 연구자는 변경 가능한 쌍과 선택 목표, 시간·자원·시도 상한을 정한다. [실측](docs/VALIDATION.md#t23-자동-선택과-복구)에서 작업자는 두 시험을 순차 실행하고 첫 갱신을 제외한 처리량이 가장 높은 16×1로 본 학습을 새로 시작했다. 이 작은 예제의 관측 피크는 두 쌍 모두 320 MiB였다. 시험과 대기까지 포함한 시간은 원안 26.714초, 자동 계획 75.160초였다.

| 등록 범위 | 가능한 작업 | 확인할 한계 |
| --- | --- | --- |
| 일반 양식 L0 | 원안 실행과 자원 조회 | 내부 갱신이나 학습 분모를 추정하지 않는다. |
| 인자 연결 L1 | 추천, 수동 선택, 원안 재현 | 직접 고른 쌍만 실행한다. |
| 고정 합성 코드 L2 | 시험, 선택, 새 본 학습 | 코드·시드·환경·평가 조건과 허용 쌍을 검사한다. 재시도는 별도 동의와 지원 프로필이 필요하다. |
| 합성 토큰 회귀 L3 | 저장 후 한 번 재개, 갱신 경계에서 최대 한 번 조절 | 각 기능은 기본 꺼짐이다. 같은 계획의 검증 결과와 실행별 근거가 필요하다. |

#### PC에서 직접 등록하기

1. §1·3·6·8의 설치 및 격리 조건을 확인한다. AIRM 밖의 새 연구 폴더에 [adapter.py](configs/gpu/adapter.py)만 복사한다. [프로젝트 예시](configs/gpu/project.example.json)의 `root`와 `research.venv`에 폴더와 CUDA 환경의 실제 절대 경로를 넣고 최상위 `gpu_uuid`에 승인한 장치를 지정한다. `research`에는 `timeout_s=40`, `min_vram_mib=5120`, `vram_limit_mib=3072`, `memory_limit_mib=6144`를 숫자로 넣는다. 예시의 시드 123, `sharing=available`, 데이터와 평가는 유지한다. §2의 `allow`로 이 양식을 허용한 뒤 PC에서 등록하고 코드 버전을 만든다.
2. **실험 → GPU 학습 프로필**에서 서버의 계획 기능을 켠다. [프로필 예시](configs/gpu/profile.example.json)의 `pairs`를 `[[1,16],[16,1]]`, `cuda_trial`을 `"bounded-v1"`, `ram_b`를 `3221225472`로 지정해 등록한다. 유효 배치는 16이다. 이 시험에서 모델·정밀도·학습률·최적화 알고리즘·학습량은 고정된다.
3. **새 묶음**에서 GPU 조건 하나와 시드 123, `mb=1`, `ga=16`, `phase=train`을 고른다. **GPU 설정 검토**에서 **원안 재현 · 여유 대기**를 먼저 고른 뒤 **남길 여유 (MiB)**에 1536, **시작 권한 유효 시간 (초)**에 300을 입력한다. 미리보기와 초안의 한도를 확인하고 수락한다. 작업자가 종료와 수집을 확인하면 그 실행을 새 조건의 비교 기준으로 고른다.
4. 새 조건에서 같은 원안을 입력하고 **자동 선택 · 한도 지정**을 먼저 고른다. **남길 여유 (MiB)**에 1536, **시작 권한 유효 시간 (초)**에 300을 다시 입력한다. 새 조건의 여유 기본값은 768 MiB이며, 토큰 회귀의 실행 방식을 바꾸면 유효 시간이 28,800초로 초기화된다. 목표 처리량, 허용 쌍 두 개, 시험 최대 2회, 건당 40초, 시험 전체 200초, **미측정 후보 시험 허용**을 정한다. 재시도와 조절은 끈다. 초안에서 최대 3건과 대상 장치를 확인하고 **GPU 계획 수락**을 한 번 누른다. 화면을 닫아도 작업자는 계속 동작한다. 다시 열어 **상태 이력 조회**, 시도별 **실행 상세**, 비교의 분모와 피크를 확인한다.
5. 코드·프로필 불일치나 변경된 명령은 등록한 버전과 대조한다. `gpu_limit`이면 실행 상한에 맞는 쌍이 없다. `insufficient_memory`이면 현재 점유와 남길 여유를 확인한다. 관측이나 승인 근거가 불확실하면 해당 계획에서 추가 실행을 보류한다. 수락 응답을 잃었을 때는 기존 계획부터 조회한다.

#### 비용과 비교를 읽는 방법

- **실행 본문**은 프로세스의 시작부터 종료까지다. 처리량 옆의 토큰 수와 밀리초는 첫 갱신을 뺀 학습 구간에 해당한다. 재개 구간은 첫 갱신부터 센다. 두 구간의 연결이 확인되면 비교에 양쪽의 본문 시간을 더하고, 처리량은 합산한 토큰 수와 시간으로 계산한다. 사전 시험과 실패 비용은 따로 남는다.
- **계획 전체 처리량**은 완료된 모델의 토큰 수를 수락부터 종결까지 걸린 시간으로 나눈 값이다. 같은 토큰을 반복한 시험이나 실패로 분자가 늘지 않는다. 모의 장치, 검증되지 않은 시도, 연결이나 시각이 맞지 않는 기록은 계산에서 제외한다. 추정 시간에는 초기 구동이나 첫 갱신의 추가 비용이 빠질 수 있다.
- 비교의 수치 차이는 **대상 − 기준**이다. 관측 일부가 빠진 경우 실행별 관측 피크를 확인할 수 있어도 전체 피크의 차이는 보류한다. 서로 다른 출처나 처리량 분모는 비교하지 않는다.

#### GPU 없이 수락과 중지를 확인하기

§1과 §7의 서버·웹 빌드와 Chrome 검사 환경을 준비한다. 저장소 루트에서 아래 검사를 실행하면 모의 장치와 별도 시험 DB를 사용한다. 원안 재현·자동 선택·고정 저장·여유에 따른 저장 또는 배치 축소와 Transformer 계획의 수락 범위를 확인한다. 토큰 회귀에서는 수락한 계획을 다시 열어 중지하고, Transformer에서는 중지한 뒤 다시 열어 상태를 확인한다. 작업자 기동과 학습 발급은 0건이다. 실제 PC의 RAM과 디스크 여유도 확인한다. 사용 가능한 RAM이 토큰 회귀 3 GiB, Transformer 2 GiB보다 적으면 후보가 제외될 수 있다.

```sh
export AIRM_CHECK="$(mktemp -d /tmp/airm.XXXXXXXX)"
(cd server && uv run --locked --offline pytest -p no:cacheprovider -q \
  ../tests/test_gpu_plans.py::test_t17_t18_t22_t23_pc_grant_and_stop_without_worker \
  ../tests/test_gpu_transformer_pc.py --basetemp="${AIRM_CHECK:?}/gpu-pc")
```

#### 격리된 PC 시험 도구

[검증 도구](tests/manual_cuda_plan.py)는 실제 장치를 조회한다. RTX 5060 Ti 8GB 한 장, 기존 PyTorch 2.16.0+cu132 격리 환경, §7의 PC 검사 환경과 빌드가 필요하다. 통합 검사와 사용자 작업자 잠금, 실행 슬롯을 공유한다. 아래 명령은 `server/`에서 실행한다. `D`는 저장소와 가상환경 밖의 짧은 절대 경로로 만든 전용 빈 폴더(0700)다. `CUDA_ENV`와 `GPU_UUID`는 허용한 환경의 절대 경로와 장치 식별자다. 하위 경로는 매번 새로 만든다.

```sh
uv run --locked --offline python -B ../tests/manual_cuda_plan.py \
  --freeze-in "$D/pins" --venv "$CUDA_ENV" --gpu-uuid "$GPU_UUID"

uv run --locked --offline python -B ../tests/manual_cuda_plan.py \
  --check-in "$D/view" --venv "$CUDA_ENV" \
  --device "$D/pins/device.json" --runtime "$D/pins/runtime.json"
```

- 첫 명령은 환경과 장치 정보를 고정한다. 두 번째 명령은 새 DB와 합성 프로젝트에서 Chrome으로 두 계획을 각각 수락한 뒤 추가 실행을 중지한다. 작업자 기동과 실행 발급은 0건이다. 두 명령 모두 장치 상태를 검사한다.
- 실제 4건을 새로 허용한 경우에만 두 번째 명령에서 `--check-in "$D/view"`를 `--run-in "$D/selection"`으로 바꾼다. 이 명령은 PC에서 원안과 자동 계획을 각각 **자동으로 수락**한다. 중간 재확인 없이 장치를 사용한다. 회차 시간 한도는 300초, 본문은 건당 40초다. 기기·환경 변경, 다른 계산 작업, 안전 한도 위반 시 새 실행을 중단한다. 대기 중인 다른 작업을 종료하지 않는다.
- 다른 시나리오에는 해당 건수의 별도 허가와 전용 폴더가 필요하다. 점검과 실측에 같은 `--scenario` 값을 쓴다. `--check-in`에서는 아래 계획을 수락한 뒤 실행 전에 중지한다.
  - `comparison`은 합성 토큰 회귀의 후보 2건과 자동 본 학습 1건만 실행한다. PC 수락은 1회다. 원안을 추가로 발급하지 않는다. 비교 조언용 데이터를 만드는 단계까지이며 외부 전송은 없다.
  - `transformer`(여유 우선)와 `transformer-speed`(처리량 우선)는 각각 고정 원안 1건·후보 2건·본 학습 1건으로 총 4건이다.
  - `save`(연속·시험·저장·재개 4건), `checkpoint`(고정 저장 지점 4건), `shrink`(시험 2건과 조건부로 배치를 줄이는 본 학습 1건, 총 3건)도 지원한다.
  - `allocator`는 의도적으로 CUDA 할당을 한 번 실패시키는 4건의 별도 시험이다. 일반 학습 허가로 실행하지 않는다.
- `preflight_load`가 나면 표준 오류의 같은 이름 항목에서 미달 조건을 확인한다. `vram`은 시작 여유 5,120 MiB 미만, `external_compute`는 그래픽 목록 밖의 계산 프로세스, `temperature`는 70°C 이상, `utilization`은 20% 초과다. `ram`과 `disk`는 각각 가용 RAM 8,192 MiB 미만과 남은 디스크 1,024 MiB 미만을 뜻한다. 기존 수락·발급 내역부터 조회한다. 중단된 계획을 자동으로 반복하지 않는다.
- `*.draft.json`, `*.accepted.json`, `*.result.json`으로 허용 범위·실제 선택·근거를 확인한다. `database/runs/<실행 ID>/`의 계획·명령·관측과 `out/`의 단계·모델·보고서를 연결한다. 비교가 있는 회차는 `comparison.json`과 `quality.json`을 대조한다. 원시 자료와 화면에는 개인 경로와 장치 식별자가 포함될 수 있다. 로컬에서만 보관한다.

[실행 전체의 결측과 CUDA 구간의 관측](docs/VALIDATION.md#t23-종료가-겹친-관측과-검토-종결)을 따로 본다. 새 계측은 GPU 조회와 프로세스 소속 조회 시각을 모두 기록한다. 종료 뒤 시작한 GPU 조회로 확인된 마지막 소속 결측은 원시 기록에 남으며 피크나 새 단계의 근거로 쓰지 않는다. 소속을 확인할 수 없으면 계획이 검토 상태로 끝날 수 있다.

[가변 길이 Transformer 양식](configs/gpu/transformer.project.json)은 [전용 프로필](configs/gpu/transformer.profile.json)과 같은 폴더의 `adapter.py`, `t23.py`, `transformer.py` 세 파일을 사용한다. 시드 179, 32×1 또는 8×4, 시험 4회·본 학습 8회 갱신으로 고정한다. L2에서 **원안 재현** 또는 **자동 선택**을 고른다. 아래의 조합은 마이크로 배치 크기 × 누적 횟수다.

- **여유 우선**이 기본이다. 이번 합성 학습에서 8×4를 선택해 실행 피크가 710→398 MiB로 줄고 유효 처리량은 18.79% 낮아졌다.
- **처리량 우선**은 입력을 갱신 단위로 묶는 새 프로필에 한해 두 조합 모두를 허용한다. 시험 상한은 2건, 건당 40초 이내로 두고 미측정 후보 시험을 허용한다. 본 학습을 시작할 때 메모리 한도를 만족한 후보 중 최고 처리량의 95% 이상인 조합을 추린 뒤 여유가 큰 쪽을 선택한다. 여유가 줄면 더 빠른 조합도 제외된다. 기존 프로필은 여유 우선을 유지하며 기존 등록과 새 소스를 섞을 수 없다.
- [목표별 실측](docs/VALIDATION.md#t23-목표별-cuda-실측-12건)에서 처리량 우선은 원안과 같은 32×1을 골랐다. 별도 시험을 포함해 81.057초가 걸렸다. 원안을 바로 실행했을 때는 30.924초였다. 소요 시간에는 탐색·대기 비용이 포함된다. [기존 7건](docs/VALIDATION.md#t23-추가-cuda-7건과-갱신-경계) 및 64회 갱신 수동 실측과 구분한다.

### T23 수동 실측 도구

[합성 학습 코드](configs/gpu/t23.py)는 CNN과 가변 길이 Transformer를 훈련한다. §7의 자동 검사에서는 CPU와 모의 응답만 쓴다. [실측 도구](tests/manual_t23.py)는 두 모드 모두 **실제 GPU를 조회**한다. 별도로 허용된 범위에서만 사용한다. 실측 4건의 정확한 소스는 `5e86a60`이며, 현재 코드는 이후의 중지·계측 보완을 포함한다.

- §1과 §8의 잠금 환경, RTX 5060 Ti 8GB 한 장, PC 사용자 서비스와 격리 지원이 필요하다. 다른 작업자·실험 서비스·통합 검사가 있으면 시작하지 않는다. 승인된 장치 UUID를 `GPU_UUID`, 읽기 전용으로 사용할 CUDA 가상환경의 절대 경로를 `CUDA_ENV`로 지정한다.
- 아래는 `server/`에서 실행한다. 환경 해시를 사전에 대조한 뒤 `SITE_HASH`에 고정한다. `T23_DIR`은 저장소·가상환경 밖에 있는 비공개 폴더 아래의 **아직 없는 절대 경로**다. 경로를 재사용하지 않는다. `--check-in`은 새 시험 DB에서 인증한 PC API로 등록·추천·명령을 대조하고 대기 중인 네 건을 취소한다. 작업자를 기동하지 않는다.

```sh
.venv/bin/python -B -c 'import sys
from airm.research import environment
print(environment({"research": {"venv": sys.argv[1]}})["site_hash"])' "$CUDA_ENV"

.venv/bin/python -B ../tests/manual_t23.py --check-in "$T23_DIR" \
  --venv "$CUDA_ENV" --gpu-uuid "$GPU_UUID" --site-hash "$SITE_HASH"
```

- 실제 학습까지 별도 허용한 경우에만 새로운 출력 경로로 `--check-in`을 `--run-four-in`으로 바꾼다. 두 모드가 같은 등록 과정을 사용한다. 후자는 PC 시험 클라이언트가 G2 추천을 확인한 뒤 CNN 원안·추천, Transformer 원안·추천 순으로 API에서 선택해 한 건씩 실제 작업자에 보낸다. 실행 사이에 별도의 클릭이나 재확인은 없다. G3 자동 위임은 발급하지 않는다. 건당 120초, 실행 VRAM 3,072 MiB·RAM 6,144 MiB 한도다. [측정 및 중지 조건](docs/VALIDATION.md#t23-실장치-단건-비교)을 먼저 확인한다.
- 각 실행의 `database/runs/<실행 ID>/out/`에는 갱신별 분모와 단계별 최고치를 담은 `t23.json`, 검증 지표 `metrics.json`, 텐서 `weights.npz`가 있다. 별도 `*.preview.json`, `*.timing.json`, `*.samples.jsonl`은 각각 추천 근거·비용·보조 표본이다. 보조 표본의 `unresolved_count`가 양수이면 그 구간의 외부 부하 동등성 판정을 보류한다. DB와 원시 파일은 공개하거나 Git에 추가하지 않는다. 중단 시 기존 실행 ID, 소비 기록과 서비스 종료를 대조한다. 도구는 재시도·복원·추가 학습을 하지 않는다.

### 실행 전 추천

1. PC에서 일반 연구용 GPU 양식과 코드 버전을 등록하고 **실험 → GPU 학습 프로필**을 펼친다. 기존 템플릿에서 마이크로배치와 누적 횟수가 각각 한 번만 쓰이는 옵션이어야 한다. 예시는 [프로필 계약](docs/GPU_DESIGN.md#41-입력-계약)에 맞춰 수정한다. 정수 선택지는 정수로, 문자열 기본값은 문자열로 전달한다. 등록해도 연구 코드나 실행 환경은 바뀌지 않는다.
2. **새 묶음 → GPU 설정 검토**에서 조건별 독립변수와 허용할 조합, 실행 뒤 남길 여유를 선택한다. **추천 계산**은 코드를 실행하지 않는다. 등록한 입력과 환경을 대조하고 현재 장치 여유를 한 번 조회한다. 프로필이 없거나 인자를 바꾸면 원안만 검토할 수 있다. 자유 실행은 이 절차 없이도 가능하다.
3. 후보의 상태 하한, 미확인 항목과 관측 근거를 읽고 원하는 조합을 고른다. 전체 허용량은 장치 여유에서 남길 여유를 뺀 값과 실행 VRAM 상한 중 작은 값이다. 여유 하한은 시작 요건이다. 예측 상단은 보장이 아니며 실제 배정 시 다시 확인한다.
4. **순서와 명령 확인**에서 적용 전후를 대조한 후 등록한다. 편집하거나 복제한 행에는 이전 동의가 적용되지 않는다. 실행 상세의 **추천 선택 근거**와 비교 등급을 확인한다. 평가가 같아 수치 차이를 계산해도 통제 근거가 부족하면 가설은 미판정이다. 프로필 사용을 중지해도 과거 기록은 남는다.

GPU 조건이 둘 이상이면 각 행의 **추천 계산** 후 **GPU 조건 공통 조합**에서 한 쌍을 고를 수 있다. 각 행이 허용하고 현재 예산에 맞는 조합만 표시한다. 모든 행의 추천이 일치하면 따로 표시한다. 미리보기를 다시 계산하거나 기기를 바꿔 설정을 고쳤다면 이전 순번의 행도 다시 계산한다. **맞추고 명령 확인**을 누른 뒤 조건별 명령과 원안을 검토하고 등록한다. CPU 조건의 설정은 유지된다. 같은 쌍을 써도 평가 자료와 손실 분모 등 다른 통제 조건은 별도로 확인한다.

#### 이력을 읽는 방법

- **과소 예측**은 같은 후보의 최근 위임 본 학습 최대 20건 중 상단과 실제 피크를 대조할 수 있는 완료 건만 사용한다. 피크는 같은 시점에 측정한 실행 VRAM 합의 최고치와 어댑터가 보고한 예약 최고치 중 큰 값이다. 확인된 CUDA 메모리 부족 빈도는 실패를 포함한 해당 본 학습 시작 수를 분모로 쓴다. 사전 시험·재시도·재개·모의 실행은 이 통계에 합치지 않는다.
- 최신 실행 20건 안에 있는 수동 선택의 온전한 관측값도 하한으로 확인한다. 수동 선택은 내부 갱신의 동등성을 증명하지 않는다. 숫자 0과 상단이 없어 비교할 수 없는 경우를 구분한다.
- 등록할 L2·L3 프로필에서 모든 허용 쌍이 같은 입력 크기 구간과 커널을 쓴다고 확인한 경우에만 `shape.bucket`과 `shape.kernel_bucket`에 각각 구간 이름을 지정한다. 커널이 다르거나 확실하지 않으면 `kernel_bucket`을 생략한다. 두 구간을 명시하고 호환되는 두 크기 이상에서 일관된 피크가 있으면 그 사이 크기의 **시험 순서 참고** 값을 볼 수 있다. 계산 근거와 실행 ID는 **내삽 근거**에서 확인한다. 이 값은 예측 상단이나 시험 허용 근거로 쓰지 않는다.

### 합성 학습 어댑터

[전용 예제](configs/gpu/adapter.py)는 가변 길이 합성 입력으로 실제 손실 분모와 갱신을 검사한다. [프로젝트](configs/gpu/project.example.json)와 [프로필](configs/gpu/profile.example.json)은 사용자가 따로 등록할 때 쓸 예시다. 프로젝트 경로와 독립 환경, 장치 UUID는 예시에 포함하지 않는다. 프로필의 적재·RAM·저장량은 검증 전 추정이다. 기존 진단과 고정 CUDA 학습의 허용 파일은 그대로다.

개발용 재현에는 기존 `configs/training`의 잠긴 CPU 환경을 준비한 뒤 §7의 빈 검사 경로에서 `tests/test_gpu_adapter.py`와 `server/tests/test_gpu_reports.py`를 사용한다. 일반 학습과 달리 사전 시험에는 서버에서 위임한 명세가 필요하다. 시험은 첫 갱신 한 번과 상한 입력 갱신 두 번, 고정 검증과 저장을 수행한다. 본 학습은 같은 초기 가중치에서 열 번 갱신한다. 서버는 연구 코드를 가져오지 않고 봉인된 보고서·단계·모델 파일과 명세를 대조한다.

**격리 CPU 검사에서 실행 파일을 찾지 못할 때** GPU `46d70cd`와 V1 `7c3d33e`의 [저장·재개](tests/test_gpu_checkpoint.py)와 [도중 조절](tests/test_gpu_online.py) 검사에서 `bwrap: execvp /venv/bin/python: No such file or directory`가 나오면 저장소 루트에서 `readlink configs/training/.venv/bin/python`으로 첫 링크를 확인한다. 호스트의 `/usr/bin/python3`과 `/usr/bin/python3.14`가 같은 파일을 가리켜도 [격리 환경](server/airm/isolate.py)은 버전을 명시한 경로만 제공한다. 첫 링크가 `/usr/bin/python3`인 경우 새 검사 사본에서 §1의 CPU 설치 명령에 `--python /usr/bin/python3.14`를 지정해 환경을 만들고 §7의 검사를 다시 실행한다. V1의 후속 변경 `17177e5`는 검사 도구에서 링크 대상을 확인하고 격리 환경 안의 버전 경로를 사용한다. 시스템 링크와 격리 범위는 그대로 둔다.

합성 예제의 일반 학습은 `phase=train`을 선택한다. `phase=probe`는 위임한 시험에서 서버가 지정한다. 다른 연구 코드에서도 같은 버전의 활성 L2·L3 프로필에 등록된 시험용 인자는 추천·원안 재현·일반 등록과 재실행에 쓸 수 없다. 충돌하면 PC에서 프로필과 실제 인자를 대조한다. 이미 시작한 실행은 계속 추적한다.

### 계획을 검토하고 중지하기

PC 관리 기기에서 실험 대기열의 **GPU 학습 프로필**을 열어 이 서버의 계획 기능을 켤 수 있다. 기본은 꺼짐이다. 끄면 모든 프로젝트의 추가 발급과 미사용 시작권이 중지된다. 이미 시작권을 쓴 실행만 추적한다. 이 설정은 모델이나 GPU를 사용할 별도 허가를 대신하지 않는다.

1. **새 묶음**에 GPU 조건 한 건을 작성한다. 비교 기준은 없음 또는 종료된 본 실행을, 의존성은 없음을 고른다. 자동 실행이 필요 없다면 일반 묶음이나 직접 추천 선택을 사용한다.
2. **GPU 설정 검토**에서 실행 방식을 선택한다. **원안 재현**은 등록한 조합 하나를 고정하고 필요한 여유를 기다린다. L1은 연구 프로그램 안의 갱신을 검증할 수 없으므로 완전한 이력이 없으면 최소 여유 VRAM을 직접 지정한다. **자동 선택**은 현재 검증한 합성 어댑터의 코드·환경·프로필이 일치할 때만 지원한다. 임의의 학습 프로그램에 같은 보장이 적용되지는 않는다.
3. **계획 미리보기**에서 독립변수와 허용할 배치·누적 조합, 여유와 한도를 확인한다. 시험 기본값은 0건이다. 검증 이력이 없는 첫 시험은 횟수와 미측정 후보 시험을 각각 허용해야 한다. 예를 들어 3건, 건당 120초, 전체 300초이면 첫 시험 발급부터 대기도 300초에 들어간다. 남은 시간에 들어오지 않는 시험은 시작하지 않는다.
4. **GPU 계획 초안 만들기** 후 PC나 §10의 사설 접속 화면에서 같은 계획을 펼쳐 원안, 변경 전후, 잠금, 기한과 횟수를 다시 확인한다. **GPU 계획 수락**을 눌러야 작업자가 시작할 수 있다. 응답이 끊기면 기존 처리 결과를 조회한다. **추가 실행 중지**는 진행 중인 프로세스에 종료 신호를 보내지 않는다. [원격 앱](docs/REMOTE_BUILD.md#gpu-담당자-변경과-함께-검사할-때)은 자동 실행·추천 선택과 PC 전용 비교 상담을 표시하지 않는다.
5. 시도는 발급할 때 한 번 차감된다. 시도별 별도 실행 ID에서 명령, 자원, 단계 근거와 산출물을 확인한다. 사전 시험은 일반 결과 비교·가설·논문 성능 연결·재실행에서 제외한다. 계획별로 시험과 실패, 본 실행, 준비·대기·정리 시간을 구분한다. 모의 표본은 성능 실측에 쓰지 않는다. 종료된 계획의 원안을 다시 작성해도 이전 수락은 이어지지 않는다.

### CUDA 메모리 부족으로 실패한 경우

기본 재시도는 0건이다. 합성 예제의 자동 선택에서 두 조합 이상을 허용하고 **CUDA 메모리 부족 시 처음부터 1회 재시도**를 직접 고른 뒤 새 미리보기와 수락을 거친다. 해당 기기의 권한과 시간·횟수가 남아 있고, 이전 서비스가 정리되고, 원인이 확인된 경우에만 최소 30초 후 새 장치 표본을 확인한다. 허용한 더 작은 배치로 같은 유효 배치를 유지하며 새 ID로 처음부터 시작한다. 실패와 재시도 양쪽 기록과 비용을 계획에 남긴다.

다른 앱의 점유나 최근 여유 경고만으로 기본 공존 모드의 실행을 끊지 않는다. 호스트 메모리 부족, 킬 신호, 드라이버 문제, 시점이 불확실한 오류나 단순 로그 문구로는 재시도하지 않는다. 사용자가 설정한 자원 제한은 계속 적용된다.

### 합성 예제에서 저장 후 재개하기

[예제 프로필](configs/gpu/profile.example.json)의 `level`을 `L3`, `restart`를 `checkpoint`로 지정해 새 프로필로 등록한다. 합성 예제의 고정 코드와 등록한 환경이 일치해야 한다. 자동 선택에서 **4회 갱신 후 저장하고 한 번 재개**를 선택하면 초안에 추가 한 건과 복사 상한이 나타난다. 기본은 꺼짐이다. 고정 저장과 실행 중 조절 중 하나만 고를 수 있다. 둘 다 끄면 열 번 연속 갱신한다. 원안 재현은 두 옵션을 모두 제외한다.

- 사용자가 수락한 경우 본 실행은 4회 갱신 후 저장하고 코드 75로 종료한다. 계획에서는 **협력 저장 후 종료**로 표시한다. 코드 75만으로 재개하지 않는다.
- 이전 실행이 정리되고 파일과 실행 근거를 다시 확인하면 같은 배치와 시드로 5~10회를 새 ID에서 실행한다. 복원 파일 사본은 최대 144 KiB다. 출력 용량 외에 복사 공간, 추가 RAM 16 MiB와 VRAM 256 MiB를 사전 확인한다. 저장 지점을 읽을 수 없거나 권한·기한이 달라지면 처음부터 자동 재시작하지 않는다.
- **복원 원본**을 열어 원본 ID와 완료 목록 해시를 확인한다. 계획에서 시험·저장 종료·재개 비용을 따로 볼 수 있다. 두 실행을 연결해 확인할 수 있을 때만 첫 갱신을 제외한 합산 처리량을 표시한다. 재개 첫 갱신은 합산 분모와 시간에 포함된다. 실제 CUDA 한 건에서 [복원 첫 갱신의 비용](docs/VALIDATION.md#t23-자동-선택과-복구)을 확인했다.

### 갱신 직후 한 번만 조절하기

- 기본은 실행 사이에서만 조합을 선택한다. TCP 연결이나 브라우저가 끊겨도 감독과 예제 사이의 제어는 로컬 파일로 동작한다. 실제 CUDA는 별도 계측을 요청한 고정 L3 구성에만 열리고 기본은 꺼짐이다.
- 위 토큰 회귀 프로필에서 `level=L3`, `restart=checkpoint`, `cuda_trial=bounded-v1`을 설정한다. 실측과 같은 입력은 **남길 여유 (MiB)** 1536과 별도 **시험용 여유 기준 8,192 MiB 적용**이다. 남길 여유에 8192를 입력하면 이 장치의 배정 가능량이 0이 된다. 자동 선택에서 유효 시간 300초를 다시 확인하고 미측정 후보 시험을 허용한다. 시험 횟수 상한을 허용 쌍 수 이상으로 정하고 계획을 미리 본 뒤 **실제 CUDA 실행 중 조절**을 선택한다. 설정을 바꿀 때마다 다시 미리 보고 조절 동작과 기준을 확인해 수락한다. 유효한 여유 표본이 세 번 연속 부족할 때만 명령을 한 번 보낸다. 단계 누락, 응답 불명, 기한 초과나 유효하지 않은 경계에서는 추가 조절을 막는다.
- 저장·재개 검증에서는 1×16 한 쌍만 허용했다. 시험용 여유 기준은 메모리가 충분해도 조절을 유도하며 시작·중지 한도는 유지한다. 실제 장치에서 이 기준으로 4회차 직후 저장하고 이어서 6회를 갱신했다. [별도 축소 실측](docs/VALIDATION.md#t23-추가-cuda-7건과-갱신-경계)에서는 16×1로 시작해 두 번째 갱신부터 1×16을 적용했다. 메모리 압박은 없었고 관측 피크는 두 쌍 모두 320 MiB였다.
- 모의 시험에는 `cuda_trial`을 뺀 별도 L3 토큰 회귀 프로필을 쓴다. 자동 선택에서 **계획 미리보기**가 모의 장치를 확인한 뒤에만 **모의 실행 중 조절**을 고를 수 있다. 선택을 바꾼 뒤 다시 미리 보고 한도와 후보를 검토한다. 일반적인 4회차 저장과 함께 선택할 수 없다. 여유 기준 미만의 유효 표본이 세 번 이어지면 한 번 요청한다. 별도 자원 제한은 그대로 적용된다.
- **여유 부족 시 배치 축소**는 1~9회 갱신 직후, 같은 계획에서 시험을 통과한 작은 조합이 있을 때만 다음 묶음부터 적용한다. **여유 부족 시 저장 후 한 번 재개**는 4회 갱신 경계에서만 종료하고 같은 조합으로 한 번 재개한다. 뒤늦은 요청은 거절한다. 조절 선택도 계획 수락 전에는 실행을 만들지 않는다.
- **실제 CUDA 도중 조절** 또는 **모의 도중 조절**에서 적용·거절·응답 불명과 갱신 구간별 조합·샘플·토큰 수를 확인한다. 근거가 맞지 않으면 적용을 확정하거나 저장 지점에서 재개하지 않는다. 검사는 [격리한 CPU 프로세스](tests/test_gpu_online.py)와 [모의 장치·감독·대기열](server/tests/test_gpu_online.py)에서 각각 수행한다.

### PC에서 합성 시험 두 건의 조언 검토

처리량 목표로 1×16과 16×1을 시험하고 수집까지 마친 위 L2 토큰 회귀 계획을 펼쳐 **Codex 비교 요약 확인 · 전송 없음**을 누른다. **Codex 시험 비교 · PC 전용**에서 조언 범위를 확인한다. 수락한 계획으로 조언까지 허가되지는 않는다. 미리보기에서 로컬 실행과 익명 근거 A·B, 쌍, 관측 피크와 첫 갱신 이후 유효 토큰/초를 대조한다. 코드를 바꾸거나 계획을 수락하는 기능은 없다.

**전송은 기본으로 꺼져 있다.** PC에서 두 수치를 먼저 비교한다. 일반 Codex 허용과 별도로 이 계획의 전송에 동의해야 한다. [실연동을 검증한 조합](docs/VALIDATION.md#실측을-통과한-조합과-제품의-별도-동의)은 Codex `0.180.0-alpha.5.1`과 `gpt-6.2-sol`이다. 둘 중 하나라도 바뀌면 새 전송이 차단된다. 일반 연구 학습과 [로컬 모의 조언](#합성-프로젝트에서-모의-조언-확인)은 이 조합이 없어도 사용할 수 있다.

다음 조건을 모두 확인하고 PC에서 직접 동의한 경우에만 두 후보의 익명 수치를 보낼 수 있다. 제안으로 새 학습을 시작하거나 코드와 권한을 바꾸지는 않는다.

- 동의 화면을 열려면 프로필이 활성 상태이고 미종결 대화가 없어야 한다. 같은 프로젝트·코드 버전으로 실제 시작하고 슬롯을 반납한 GPU 실행 중 사전 시험을 제외하고 가장 최근에 반납한 실행이 이 계획의 본 학습이어야 한다. 후보 수치가 보여도 이 조건을 충족하지 않으면 전송할 수 없다.
- §9의 같은 주체가 봉인한 사전 시험 5종과 **해당 프로젝트·코드 버전**에 유효한 일반 실연동 허용, 실행 중인 전용 작업자, 등록한 모델과 계정, 추가 결제 없는 요금제, 남은 작업 1건·요청 2건이 필요하다. 조건이 없으면 전송 불가 사유를 확인한다. 임의 계정이나 다른 프로젝트의 동의로 전환하지 않는다.
- **동의 화면 열기 · 전송 없음**에서 계정 확인, 표시한 합성 요약의 전송, 기존 사용량 범위를 따로 확인한다. **동의하고 한 번 요청**을 누르면 동의 화면을 연 시점부터 최대 5분 안에 계정 확인 한 번과 모델 요청 한 번을 허용한다. 모델 본문에 연구 코드·로컬 ID·경로·도구가 들어가지 않는다. 인증과 계정 확인에는 전용 계정 정보가 필요하다. 요청 한도는 접수 때 차감되고 단절돼도 복구하거나 재전송하지 않는다.
- **기록만 다시 조회**로 같은 요청의 상태를 확인한다. 확인된 HTTP 거절은 계정 확인과 모델 요청을 구분해 PC에 표시한다. 계정 확인이 거절되면 모델 요청은 보내지 않는다. 전송 시도 횟수만으로 상대가 요청을 받았다고 판단하지 않는다. 응답의 A·B와 이유를 실제 수치와 대조하며 불명·거절·검증 실패 시 로컬 선택과 학습 기록을 유지한다.
- [격리 사본의 실연동 기록](docs/VALIDATION.md#g6-합성-비교-실연동의-후속-검증)에서 여섯 번째 계획의 답변과 수치가 처음 일치했다. 앞선 다섯 건의 거절·검증 실패 기록은 유지했다. 시험 연결과 동의는 종료됐으며 이 설치에서 사용할 수 없다.
- **실측 버전과 제품 조건** 설치판 검증에는 V1 검사본 `64c1833` 기반의 별도 일회성 연결을 사용했다. 이때 제품 경로의 외부 전송은 차단돼 있었다. V1의 후속 변경 `83d531b`는 `0.180.0-alpha.5.1`과 `gpt-6.2-sol` 한 쌍만 비교 대상으로 등록한다. 같은 조합이어도 해당 프로젝트·코드 버전의 허용과 새 PC 동의가 필요하다. 검증용 연결은 배포하지 않는다. 외부 조언이 없어도 로컬 선택과 학습을 사용할 수 있다.

### 합성 프로젝트에서 모의 조언 확인

1. **GPU 설정 검토**에서 추천 또는 자동 선택을 정하고 **모의 조언 검토**를 켠다. 기본은 꺼짐이다. 원안 재현이나 실제 연구 환경에서는 선택할 수 없다.
2. 추천이나 계획을 미리 보고 **전달할 요약 확인**에서 대상과 내용을 확인한다. 등록 진입점의 위치 후보는 `entry.py`라는 가명으로 표시한다. 이전 관측이 있다면 출처와 품질, 표본 수, 누락, 최대 사용량과 최소 여유를 함께 본다. 코드 본문과 인자 값, 로그는 제외한다.
3. **조언 대화 준비** 후 동의하는 경우에만 **동의하고 모의 조언 1회 요청**을 누른다. 준비 후 300초 안에 요약 16 KiB 이하로 한 번 요청한다. 장치 안에서 모의 응답을 만들며 외부 계정·모델이나 연구 파일에 접근할 권한은 생기지 않는다.
4. 응답이 늦으면 **조언 상태 조회**로 기록을 확인한다. 접수 여부가 불명확할 때는 기존 요청의 **다시 조회**와 **미접수로 종결**을 사용한다. 같은 요청을 자동으로 보내지 않는다. 충돌하거나 요약이 바뀌면 다시 계산한다.
5. 검증된 제안을 남기려면 새 미리보기에서 **검증된 조언을 선택 근거로 기록**을 체크한 뒤 조합이나 계획을 선택한다. 조언을 받지 않거나 제외해도 로컬 추천과 원안 등록은 유지된다. 자동 실행은 별도의 계획 수락이 필요하다.
