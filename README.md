# AIRM · 개인 연구 작업실

Ubuntu PC 한 대에서 작업 요청, 실험, 논문 근거를 함께 관리한다. 한 소유자가 PC 관리 자격과 별도 기기 자격을 사용한다. 브라우저를 닫아도 API와 분리된 작업자가 대기열을 처리한다.

| 지금 쓸 수 있는 범위 | 검증 경계 |
| --- | --- |
| PC에서 프로젝트·코드 등록, 기기 철회, 대화·질문·일회 결정과 변경 검토 | 기본 대화는 격리된 모의 stdio다. 설치판 [오프라인 격리](#9-codex-실연동-준비)는 개발 터미널에서 통과했다. 실제 Codex 기동·로그인·전송은 비활성이다. |
| 단일 슬롯 CPU 실행, 조건별 비교·로그·자원·산출물, 명시적 재실행 | 6건 예제는 모의 손실을 기록한다. 별도 [PyTorch 양식](#8-고정된-합성-학습)에서는 CPU와 RTX 5060 Ti의 CUDA 합성 학습을 실측했다. 신규 GPU 작업은 별도 허용이 필요하다. |
| 논문 판본·인용·코드·실행 결과의 양방향 조회와 보관 이력 | 직접 입력하고 선택한 원문만 대조한다. 외부 동기화·URL 자동 조회 기능은 없다. |
| 반응형 화면, 받은함, PWA 정적 자산과 로컬 재접속 | PC 두 프로필과 로컬 HTTPS에서 검증했다. [사설 소켓과 Apple 발송](#10-사설-접속과-알림)은 각각 기본 꺼짐이며 iPhone에서는 아직 확인하지 않았다. |

설계는 [V1](docs/V1.md), 환경별 판정과 근거는 [검증 기록](docs/VALIDATION.md), 이어서 할 일은 [인수인계](docs/HANDOFF.md)에 있다.

## 1. 준비와 설치

확인한 환경은 Ubuntu 26.04.1 LTS x86_64, Python 3.14.4, Python에 연결된 SQLite 3.46.1, uv 0.14.0, Node 26.15.1, npm 11.21.3이다. GPU 점유는 AIRM 기동, 대화와 독립적인 CPU 작업을 막지 않는다. 실험에는 로그인한 사용자 계정의 systemd 259, cgroup v2, Bubblewrap 0.11.1과 사용 가능한 사용자 네임스페이스가 필요하다. 고정 런타임은 `/usr/bin/python3.14`와 Ubuntu 표준 라이브러리다. Git 이력은 `/usr/bin/git`, 통합 검사는 `/usr/bin/google-chrome`을 사용한다. 이 도구와 OS 설정은 설치 명령이 변경하지 않는다.

저장소 루트에서 서버·웹·학습 환경의 세 잠금 파일로 설치한다. 처음에는 패키지 저장소 접근이 필요하다. CPU 학습 환경은 §7 전체 검사와 §8에서 사용한다. GPU 드라이버를 설치하지 않는다. 웹은 FastAPI가 같은 출처에서 제공한다.

```sh
(cd server && uv sync --locked --python /usr/bin/python3.14)
(cd configs/training && uv sync --locked --no-dev --extra cpu --link-mode copy --python /usr/bin/python3.14)
(cd web && npm ci --no-audit --no-fund && npm run build)
```

## 2. 처음 한 번만 할 설정

아래 예제는 아직 존재하지 않는 새 경로를 요구한다. iPhone을 연결할 계획이 있으면 처음부터 `$AIRM_HOME/mobile.sock`의 전체 경로를 [107바이트 이내](#10-사설-접속과-알림)로 정한다. 기존 예제를 다시 열 때는 3절부터 시작한다. 작업을 시작하기 전에 로컬 디스크의 전용 자료 경로를 정한다. 모든 경로는 플랫폼 저장소 밖에 둔다.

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
2. 다른 프로필에서 모바일 시험 자격으로 로그인한다. 프로젝트를 선택하면 같은 대화·코드·묶음·인용을 찾을 수 있다. 자동 조회로 유휴 기한이 연장되지 않는다. 유휴 30분 또는 로그인 후 12시간이 지나면 재인증한다.
3. **설정 → 작업자**에서 프로세스가 확인되는지 본다. 정지 상태에서도 API는 로그인과 조회를 받는다. 이 표시는 프로세스의 존재만 확인한다. 개별 실험과 감독의 상태는 실행 상세에서 확인한다.
4. 기기를 분실했다면 PC 관리의 **기기 철회**를 쓴다. 어느 기기인지 모르면 **모바일 기기 전체 철회**로 PC 관리자 자격만 유지한다. 해당 자격과 파생 세션·구독, 미전송 결정과 시작권 소진 전 실행이 차단된다. 이미 위임한 동작은 결과를 확인한다. 새 기기는 별도 `device`로 발급한다. VPN 피어 관리는 AIRM 바깥의 별도 작업이다.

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

| 관측 | 조치 |
| --- | --- |
| 연결 단절, 미확정 제출 | 재인증하고 최신 조회를 기다린다. 원장이 미접수이면 해당 조작을 미접수로 종결한 뒤 새로 입력할 수 있다. 자동 재제출은 없다. |
| 등록 확인 필요, 입력 변경 | 원래 경로·일반 파일·브랜치·지침·실행 환경을 확인한다. 입력은 복원 뒤 PC에서 재검사하거나 기존 건을 취소한 뒤 새 코드로 등록한다. |
| 소속을 확인할 수 없는 실행 서비스 또는 조회 실패 | PC 관리와 실험 상세에서 보류 사유를 확인한다. 해당 자료의 작업자가 종료를 확인할 때까지 새 배정은 없다. 미귀속 서비스가 사라지고 조회가 정상화되면 입력·장치를 재검사한다. 다른 경로의 서비스는 중지하지 않는다. |
| 시작·종료 기록 대조 실패 | `evidence_conflict`, `evidence_missing`, `evidence_unavailable`이면 새 배정이 중지된다. PC에서 해당 실행 ID의 원장·서비스 식별자와 `runs/<ID>/`의 시작·종료·감독 기록, 디스크 접근 상태를 확인한다. 근거를 임의로 다시 쓰거나 다른 실행에서 복사하지 않는다. 조회가 복구돼 같은 실행의 기록과 서비스 종료가 모두 일치해야 재검사가 슬롯을 해제한다. |
| 이전 실행 불명 | 감독과 자손의 종료 증거가 확인될 때까지 배정을 중지한다. PC 재검사도 강제 해제하지 않는다. 부팅이 바뀌었다면 현재 장치·남은 목록·부팅 ID와 대기열 버전을 직접 확인한 후 PC에서 재개한다. |
| 프로젝트 보관 | 대화가 닫히고 실행 가능성이 남은 작업이 없어야 한다. 원본·코드·실험과 해제 이력은 보존된다. 다시 등록할 폴더는 PC에서 새 후보로 지정한다. |

기본 저장 위치는 `$XDG_DATA_HOME/airm` 또는 `~/.local/share/airm`이다. `AIRM_HOME`으로 전용 절대 경로를 지정하면 그 아래 `airm.sqlite3`, `work/`, `snapshots/`, `runs/`, `papers/`와 `secrets/`를 사용한다. 디렉터리 권한은 0700이다. 원문·메모·로그·사본은 자동 삭제하지 않는다. 보관본에도 개인 자료가 남으므로 접근을 제한한다.

### 정지 상태에서 백업과 이관

대화·감독을 모두 닫고 사설 소켓·API·작업자를 정지한다. 아래 명령은 저장소 루트에서 실행한다. 백업은 매번 존재하지 않는 별도 절대 경로를 지정한다.

```sh
export AIRM_HOME="$HOME/.local/share/airm-demo/data"
export AIRM_COPY="$HOME/.local/share/airm-demo/backup-01"
(cd server && uv run --locked python -m airm backup "$AIRM_COPY")
(cd server && uv run --locked python -m airm verify-backup "$AIRM_COPY")
```

`read_only`, 스키마와 참조 파일 수, 누락·변경된 판본 수 `unavailable_editions`를 확인한다. 백업은 조회 전용이다. 검증값과 구독 비밀을 비우고 세션과 CUDA 시작 허용을 폐기한다. 백업을 `AIRM_HOME`으로 기동하거나 미결 큐를 재생하지 않는다. 구 스키마를 이관할 때는 별도의 새 위치로 `uv run --locked python -m airm migrate --backup-to "$HOME/.local/share/airm-demo/before-migration"`를 `server`에서 실행한다. 백업 확인 후 원 DB에 트랜잭션으로 적용한다. 실패하면 재기동 전에 원본과 사본의 스키마·참조를 확인한다.

## 6. 프로젝트와 실행 양식

[예제 양식](configs/project.example.json)을 저장소 **밖**으로 복사한다. PC에서 대상 저장소의 지침·작업 폴더와 브랜치, 사용 권한과 재현할 환경을 먼저 확인한다. `allow`는 지침의 의미를 판정하지 않는다. 승인하지 않은 연구 저장소·신뢰하지 않는 코드·계정 파일·비밀 자료를 넣지 않는다. 같은 OS 사용자와 지정 런타임을 신뢰하는 1인용 환경이다.

- `root`는 정규 절대 경로, `cwd`·`files`·`entry`·`data`는 루트 기준 경로다. 프로젝트 중첩과 경로 이탈·링크·숨김 경로를 차단한다. 등록 대상의 `AGENTS.md`를 사본에 포함한다. 소스는 UTF-8 텍스트 파일당 4 MiB, 합계 16 MiB, 데이터는 합계 128 MiB까지다. `simulation`은 모의 작업 허용 여부다.
- [CPU 예제](configs/cpu_example.py)처럼 `entry`를 지정하고 허용할 `parameters` 값을 열거한다. 명령은 `/usr/bin/python3.14 -ISu /code/<entry> --seed <정수>` 뒤에 이름순 인자를 붙인다. 외부 패키지와 임의 명령, 셸 입력을 받지 않는다. 읽기 전용 `/code`, `AIRM_DATA=/data`와 실행별 `AIRM_OUTPUT=/out`을 사용한다. 코드·데이터는 사본으로 고정하지만 호스트 커널·공유 라이브러리·드라이버는 보존하지 않는다.
- `out/metrics.json`은 `schema` 1, 환경의 `AIRM_RUN_ID`와 같은 `run_id`, 원소 한 개의 `observations` 배열을 가진다. 원소에는 `AIRM_EVALUATION`을 JSON으로 읽어 전체 필드를 복사하고 유한한 수치 `value`를 추가한다. `required_outputs`는 출력 폴더 기준이다. 필수 자료나 지표가 부족하면 의존 건만 건너뛴다.
- 일반 프로젝트에서 임의의 GPU 명령은 실행하지 않는다. §8의 고정 양식에만 별도 CUDA 승인을 적용한다. §9와 §10의 외부 연동은 독립적으로 설정한다. 연구 폴더에 인증 파일이나 푸시 키를 두지 않는다.

## 7. 전체 검사

일반 작업자와 다른 사본의 통합 검사가 없는 시간에 실행한다. 설치판을 호출하지 않는 격리 회귀는 §9의 네임스페이스를 만들 수 있는 개발 터미널에서 실행한다. §5에서 남은 감독 서비스도 먼저 확인한다. 이 버전의 `tests/`는 같은 Ubuntu 사용자의 다른 통합 검사 묶음이 끝날 때까지 최대 10분 기다린다. 이 잠금은 검사 전용이다. §8에서 장치 없이 등록하는 `--check-in`도 같은 순서를 기다린다. 실제 GPU 도우미는 검사 중 자동으로 시작하지 않으며 충돌 시 즉시 중단한다. 이전 사본의 검사·일반 작업자와 실행 서비스는 따로 중지 여부를 확인한다. 같은 OS 사용자의 작업자는 자료 경로가 달라도 한 개만 허용한다. `already_running`, `worker exited` 또는 `other AIRM service`가 나오면 원래 작업자가 자기 실행을 수습할 때까지 기다린다. `active/exited`도 다른 사본에서 지우지 않는다. 서비스가 남으면 해당 자료의 소유자가 대기열과 승인 범위를 확인한 뒤 원래 자료 경로에서 §5의 복구 절차를 따른다.

저장소 루트에서 다음을 실행한다. 서버 검사는 격리 사본과 모의 stdio를 사용한다. 통합 검사는 루프백 서버, 임시 사용자 서비스, 실제 짧은 CPU 작업과 새 Chrome 프로필을 사용한다. 실제 계정, GPU 실행, 실기기와 외부 전송은 포함하지 않는다.

```sh
export AIRM_CHECK="$(mktemp -d /tmp/airm.XXXXXXXX)"
(cd web && npx --no-install prettier --check src tests scripts && npm run test && npm run typecheck && npm run build)
(cd server && uv run --locked pytest tests -q --basetemp="$AIRM_CHECK/server" && uv run --locked pyright)
(cd server && uv run --locked ruff check airm tests ../tests ../configs)
(cd server && uv run --locked ruff format --check airm tests ../tests ../configs)
(cd server && uv run --locked pytest -p no:cacheprovider ../tests -qs --basetemp="$AIRM_CHECK/integration")
```

**별도 선택 검사**로 설치판 Codex 0.179.0-alpha.5.1의 안정 JSON 스키마 생성을 허용한 경우에만 다음 블록을 실행한다. 기존 대조 결과와 이번 오프라인 검사 범위는 [검증 기록](docs/VALIDATION.md#설치판-오프라인-격리-수정)에 구분했다. 스키마 생성용 하위 명령만 호출한다. 실서버·계정은 열지 않는다. 다른 설치판으로 바뀌면 같은 검사를 다시 하고 메시지 계약을 검토한다.

```sh
mkdir "$AIRM_CHECK/home"
(cd "$AIRM_CHECK" && env -i PATH="$PATH" HOME="$AIRM_CHECK/home" CODEX_HOME="$AIRM_CHECK/home" codex app-server generate-json-schema --out "$AIRM_CHECK/schema")
(cd server && AIRM_SCHEMA="$AIRM_CHECK/schema" uv run --locked pytest tests/test_protocol.py tests/test_live.py -q --basetemp="$AIRM_CHECK/protocol")
```

각 검사 위치는 방금 만든 시험 경로 아래에 둔다. pytest의 `--basetemp`는 해당 경로를 비우므로 기존 자료 경로를 넣지 않는다. 시험 종료와 서비스 해제를 확인한 뒤 이번에 만든 `AIRM_CHECK`만 정리한다. 비식별 결과는 [검증 기록](docs/VALIDATION.md)에 있다.

기본 통합 검사는 새 Chrome 프로필 전용 인증서와 Python 루프백 프록시로 HTTPS를 확인한다. 같은 검사를 [nginx 예시](configs/private-proxy.example.conf)로도 실행할 수 있다. 다음은 Ubuntu에서 패키지 파일만 풀어 구문 검사 후 임시 루프백 프록시를 기동·종료하는 추가 검사다. §7 첫 블록에서 만든 새 시험 경로를 사용한다. 운영체제의 신뢰 저장소와 서비스 설정은 건드리지 않는다. 실제 푸시 전송 대신 모의 수신자와 서명·암호문을 대조한다.

```sh
mkdir "$AIRM_CHECK/nginx"
(cd "$AIRM_CHECK/nginx" && apt-get download nginx && dpkg-deb -x nginx_*.deb pkg)
(cd server && AIRM_TEST_NGINX="$AIRM_CHECK/nginx/pkg/usr/sbin/nginx" uv run --locked pytest -qs ../tests/test_phone_https.py --basetemp="$AIRM_CHECK/tls")
```

같은 PC에서 [Linux WebKit 추가 검사](docs/VALIDATION.md#linux-webkit-추가-검사)도 실행할 수 있다. 위 nginx 패키지와 새 시험 경로를 사용한다. 별도 네임스페이스의 8443·로컬 인증서·모바일 소켓을 통해 로그인·재인증, 알림 권한과 열기, 두 기기의 결정 일치를 확인한다. 알림과 iPhone 설치는 모의다.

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

위의 `tests.live_gpu` 명령을 인자 없이 실행하면 조회만 한다. `server`에서 `uv run --locked python -m tests.live_gpu --explain`을 쓰면 계산·그래픽 목록에 모두 보이는 수와 계산에만 보이는 수를 분리해 읽는다. 이 옵션은 실행을 예약하거나 점유 판정을 변경하지 않는다. `compute`는 [계산 컨텍스트가 있는 프로세스 수](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html)이고, [GPU 전체 사용률](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)은 최근 표본 구간에 GPU에서 커널이 실행된 시간의 비율이다. 두 값으로 개별 프로그램이 지금 학습 중인지 판단할 수 없다.

| 조회 결과 | AIRM 동작 |
| --- | --- |
| `compute 3 busy`처럼 계산 프로세스가 남아 있음 | 사용률이 0%이거나 메모리가 넉넉해도 해당 GPU는 기다린다. 계산 프로세스가 계속 남으면 이 대기도 계속된다. AIRM은 다른 프로세스를 종료하지 않는다. |
| `compute 0 insufficient_memory` | 여유 VRAM이 부족하다. 조회 명령의 기준은 B4용 512 MiB다. CUDA 학습은 1536 MiB 이상이 필요하다. |
| `absent`, `probe_error`, 대상 확인 실패 | 시작하지 않는다. PC에서 장치와 조회 결과를 다시 확인한다. |
| `compute 0 idle` | B4의 장치 조건을 충족한다. 각 실행은 별도 허용과 입력·환경·슬롯 검사까지 통과해야 시작한다. |

실험 상세에서 보류 사유와 최소 메모리를 확인한다. 일반 대기열의 미예약 GPU 작업은 슬롯을 차지하지 않아 독립 CPU 작업이 진행될 수 있다. 작업자는 배정이 가능한 동안 기본 10초 주기로 보류된 장치를 다시 확인한다. 새 작업의 첫 조회가 늦어지거나 이전 실행이 끝나면 다음 조회까지 간격이 더 짧을 수 있다. CUDA의 시작 허용이 만료되면 같은 묶음의 허용을 다시 확인한다. 아래 두 수동 시험 명령은 점유 중에 실행을 예약하지 않는다.

### CUDA 환경 확인과 실장치 시험

장치가 바쁘거나 사용할 수 없어도 고정 패키지와 화면을 따로 확인할 수 있다. CUDA 환경 설치 후 일반 작업자와 실행 서비스를 정지한 시험 환경에서 다음을 실행한다. 새 위치에 가짜 장치 ID로 두 조건을 등록하고 일반 작업자의 보류 상태와 두 건 취소, 시작 0회를 확인한다. 패키지 가져오기는 장치 파일이 없는 별도 격리 환경에서 한다. 이 검사는 CUDA 실행이 아니다. 검사 종료 뒤 방금 만든 시험 경로만 정리한다.

```sh
export AIRM_DRY="$(mktemp -d /tmp/airm-dry.XXXXXXXX)"
(cd server && uv run --locked python ../tests/manual_cuda.py --check-in "$AIRM_DRY/check")
```

이 PC의 [B4 2건과 CUDA 합성 학습 2건](docs/VALIDATION.md#제한적-공존에서-실제-b4와-cuda)은 승인된 세 데스크톱 프로그램이 계산·그래픽 두 목록에 함께 있는 상태에서 한정 시험으로 통과했다. **해당 네 건의 권한은 소진됐고 일반 대기열에 공존 권한은 없다.** 일회성 자료나 실행 허용은 저장소에 포함되지 않는다. 아래는 새 허용과 유휴 확인 뒤에만 쓰는 일반 절차다. 자동 검사에는 들어가지 않는다. 두 도우미는 매번 새 자료 경로와 새 ID를 만들므로 재실행하면 별도 실행 횟수를 소모한다.

1. 기존 허용 횟수와 미시작 여부를 대조한다. 일반 작업자를 닫고 잔여 서비스 0건, 대상 한 장, 계산 점유 0건, 유휴와 여유 메모리를 확인한다. 불명·점유 상태에서는 멈추고 다른 작업을 종료하지 않는다.
2. `server`에서 `uv run --locked python -m tests.live_gpu --run-two-in /NEW/PRIVATE/B4`를 사용한다. 마지막 인자는 저장소 밖에 존재하지 않는 새 절대 경로로 바꾼다. B4는 비학습 두 건으로 1 MiB 채우기와 16바이트 읽기, 실행별 시작 1회·중첩 0·VRAM 표본·슬롯 해제를 대조한다.
3. B4가 통과하고 별도 합성 학습 허용, 유휴·1536 MiB 이상 여유를 재확인한 경우에만 `uv run --locked python ../tests/manual_cuda.py --run-two-in /NEW/PRIVATE/TRAIN`을 사용한다. 새 격리 프로젝트와 DB에서 Chrome으로 두 조건을 등록해 해당 묶음만 허용한다. CPU 대체 실행은 없다. **이 도우미와 아래 수동 등록을 같은 두 건의 승인으로 중복 실행하지 않는다.**
4. 이후 직접 등록할 때는 별도 승인된 연구 폴더에 같은 두 파일을 두고 [양식](configs/training/project.example.json)의 `root`, `training`을 실제 경로와 `cuda`로 바꾸고 PC가 확인한 `gpu_uuid`를 추가한다. `allow` 후 PC에서 등록·코드 생성·두 조건 등록을 마친다. 일반 작업자에서는 보류된다. PC가 명령·두 실행 ID·대상 장치를 대조한 뒤 기존 작업자를 닫고 `uv run --locked python -m airm worker --cuda-batch <묶음ID>`로 해당 묶음만 지정한다. 승인과 무관한 GPU 프로그램을 등록해 실행할 수 없다.
5. 시작 허용은 현재 부팅에서 10분간 유효하다. 실행당 60초, PyTorch 할당 비율 3%, 프로세스 VRAM 표본 합계 1 GiB 초과 시 중단한다. 드라이버 비용은 별도이고 표본 사이 순간 초과는 막을 수 없다. B4와 CUDA 모두 감독 단절·2초 이상 감시 신호 누락·새 외부 계산 점유 시 해당 실행의 자식만 중단한다. 다음 시작을 막으려면 작업자를 정지하고 아직 시작하지 않은 건을 취소한다. 시작한 건은 감독과 종료 기록을 확인한다. 재기동은 §3의 일반 작업자를 사용한다. 확인되지 않은 실행은 재시작하거나 승인 횟수에서 빼지 않는다.

## 9. Codex 실연동 준비

**실제 App Server는 기본 꺼짐이다.** 현재 동의는 모의 대화와 설치판의 오프라인 설정 출력·도구 격리 검사까지다. 로그인과 외부 전송은 별도 동의가 필요하다. 설치 위치·버전·파일 해시가 바뀌면 재검증한다.

1. §2에서 만든 시험 자료 경로를 사용해 **작업자를 실행할 같은 환경**의 `server`에서 `uv run --locked python -m airm codex-check`를 실행한다. 가짜 인증 표식과 파일, 연결을 감시하는 시험 소켓으로 바깥 격리, `--print-startup-config --strict-config`, 설치판 `codex sandbox`의 지정·기본 프로필을 차례로 확인한다. 성공하면 `offline sandbox OK`가 출력된다. 설치판을 호출하는 이 검사는 별도 오프라인 검사이며 실제 계정·모델 연동 판정은 남는다.
   - [이 PC의 개발 터미널](docs/VALIDATION.md#설치판-오프라인-격리-수정)에서 통과했다. 사용자 권한의 `unshare`·`ip`·`setpriv`와 설치판이 선택한 시스템 Bubblewrap을 쓴다. 별도 네트워크 공간의 루프백만 열고, 자식에게 전달하기 전에 호스트 파일 시스템을 분리하고 모든 capability를 비운다. 기존 실험과 모의 대화의 Bubblewrap 격리는 유지한다.
   - 같은 PC의 별도 `systemd --user`에서는 [첫 UID 매핑이 거부](docs/VALIDATION.md#설치판-오프라인-격리-수정)돼 `codex_namespace_denied`로 차단됐다. 이 오류나 `codex_outer_isolation`, `codex_config_mismatch`, `codex_tool_isolation`이 나오면 §3 일반 작업자를 유지한다. 일반 터미널과 사용자 서비스도 실행 환경마다 AppArmor 프로필이 다를 수 있으므로 실제 작업자를 띄울 위치에서 다시 검사한다. 보안 정책 변경·관리자 권한 실행·격리 해제로 해결하지 않는다. 전용 작업자는 매번 격리와 동의를 다시 검증한다.
2. 시험은 새 격리 폴더에서만 한다. 선택할 유일한 텍스트 파일 `line.txt`는 `first` 한 줄과 마지막 줄바꿈으로 만든다. `root`, `name`, `files: ["line.txt"]`를 지정한 JSON을 `allow`하고 PC에서 등록한다. 지침이 적용되는 다른 연구 폴더를 시험에 쓰지 않는다. **현재 코드 등록** 뒤 프로젝트·코드 버전의 전체 ID를 확인한다.
3. 전송 전 계정과 워크스페이스 이름·UUID, 모델, 프로젝트·버전, 인증·라우팅 정보, 지시·해당 파일·diff·도구 출력, 기존 이용 한도와 종료 시각을 명시해 승인받는다. 별도 승인이 없으면 진행하지 않는다. 별도 관리 로그인은 격리가 통과한 후 PC의 `$AIRM_HOME/secrets/codex-home`(0700) 전용이다. 개인 로그인 파일을 복사하지 않는다. 전용 `auth.json`은 소유자만 읽는 일반 파일이어야 한다. AIRM은 이 파일을 읽기 전용으로 격리 홈에 연결한다. 갱신·재로그인은 서비스 종료 후 PC에서 처리한다.
4. [비활성 예시](configs/codex.example.json)를 `$AIRM_HOME/secrets/codex.json`에 0600으로 둔다. 입력한 `user_id`·`workspace`·`workspace_id`·`model`은 로그인·구성·전송 경로와 맞아야 한다. `expires_at`은 Unix 밀리초, `max_tasks`는 시험당 최대 8건, `max_requests`는 별도 모델 요청 한도다. 실제 합의한 범위를 넘지 않게 지정한다. 설정을 바꾸면 허용 ID가 달라진다. 한도 소진을 이유로 새 동의를 만들지 않는다. `enabled`, `transmit`, `existing_plan_only`가 모두 참이어야 한다. 일반 작업자를 닫고 `uv run --locked python -m airm worker --codex`를 사용한다. 별도 키·추가 결제·모델 대체 경로는 없다.
5. PC의 **작업 → 실제 Codex 대화 열기**에서 사본과 범위를 확인한다. 시험은 대화당 한 작업이다. 고정 지시로 시작해 실행 중 고정 보충 지시를 보내고 작업자가 실제 파일 요청을 받는지 확인한다. 변경 전후 전체와 세대·작업·요청을 확인한 뒤 한 번 허용 또는 거절한다. 요청 없이 바뀐 경우 실패로 남긴다. 허용·거절·중단·만료·송신 직후 단절은 새 대화와 새 사본으로 구분한다. 마지막 경우에만 **단절 시험**을 선택하고 결정한다. 최대 한 번 쓴 후 연결을 닫으며 적용 여부가 불명일 수 있다. 사본을 대조하고 재송신하지 않는다.
6. 각 시험을 닫아 봉인한다. 허용과 거절 중 적어도 한 건은 보충 지시까지 전달되어야 한다. 사용자 중단, 만료, 의도한 송신 직후 단절은 각각 다른 작업으로 확인한다. 작업자 종료나 기기 철회는 이 시험을 대신하지 않는다. 실제 요청·한 줄 효과와 각 실패 경로의 증거를 확인한 뒤에만 별도 연구 범위를 결정한다. 일반 실연동은 별도 승인된 프로젝트·버전, `trial: false`와 같은 주체의 **시험 허용 ID**를 담은 `verified_trial`이 필요하다. 모의 표식이나 스위치만으로 이 조건을 채울 수 없다. 일반 실연동도 사본의 기존 선택 파일에 대한 일회 변경만 허용한다. 명령·네트워크·추가 권한 허용은 지원하지 않는다.
7. 종료할 때 대화를 닫고 작업자를 정지한 뒤 `enabled`와 `transmit`을 끈다. §3의 일반 작업자로 재기동한다. 긴급 철회 시에는 즉시 동의를 끄고 실제 작업자를 정지한다. 이미 시도한 요청을 되돌릴 수 없으므로 종료·봉인·실제 파일 대조가 필요하다. 계정이나 정책이 바뀌면 해당 대화는 잠긴다.

## 10. 사설 접속과 알림

PC에서 기존 관리용 루프백과 별도 Unix 소켓을 함께 쓴다. 프록시가 직접 쓰는 `$AIRM_HOME/mobile.sock`의 절대 경로는 [Linux의 소켓 경로 크기](https://man7.org/linux/man-pages/man7/unix.7.html)에 따라 UTF-8 기준 107바이트 이내여야 한다. 초과하면 `private_socket_path_too_long`으로 기동을 거부한다. 기존 연구 자료는 옮기지 말고 새 시험에 짧은 전용 경로를 쓴다. PC에서는 실제 휴대폰이나 외부 발송 없이 §7의 시험을 진행할 수 있다. **아래 설정 예시는 기본 비활성이다.** 운영 VPN·이름·HTTPS 신뢰·기기 등록, 외부 제공자 발송의 동의는 서로 구분한다.

1. 기존 VPN의 PC 주소와 허용한 피어의 정확한 주소, 신뢰된 인증서와 AIRM 전용 호스트명을 확인한다. [쿠키는 같은 호스트의 포트 사이에 공유될 수 있다](https://datatracker.ietf.org/doc/html/rfc6265#section-8.5). 그 이름을 다른 앱과 공유하지 않는다. 운영 허용 후에만 자료 소유자 계정의 `$AIRM_HOME/secrets/private-proxy/`(0700)에 [전용 nginx 설정](configs/private-nginx.example.conf)은 `nginx.conf`로, [프록시 설정](configs/private-proxy.example.conf)은 `private-proxy.conf`로 둔다. `listen`은 PC의 VPN 전용 주소, `allow`는 허용한 피어 하나로 바꾼다. 인증서·키와 `mobile.sock`의 절대 경로를 지정한다. 관리 포트로 전달하지 않고 공개 리스너·터널·와일드카드 Host를 사용하지 않는다. 시스템 VPN·인증서 신뢰 변경은 별도로 판단한다.
2. [사설 설정](configs/private.example.json)을 `$AIRM_HOME/secrets/private.json`(0600)으로 둔다. 예시는 일반 사용자용 `https://airm.invalid:8443`이다. `origin`에 인증서와 일치하는 소문자 이름과 지정한 포트(1024–65535)를 넣고 경로와 마지막 슬래시는 생략한다. `server_name`에는 호스트명만, `$http_host` 비교값과 `proxy_set_header Host`에는 같은 호스트명과 포트를 넣는다. 기존 443번 프록시는 `origin`과 두 Host에서 `:443`을 모두 생략한다. 한 번에 출처 하나만 허용한다. 사설 접근 범위와 TLS 확인 후에만 `enabled`, `vpn_only_confirmed`, `tls_proxy_confirmed`를 켠다. 이 항목은 운영자의 확인 기록이다. 소켓만으로 VPN 피어를 인증할 수 없으므로 프록시의 수신 주소와 허용 피어를 별도 확인한다.
3. 같은 `AIRM_HOME`으로 세 번째 터미널에서 `cd server` 후 `uv run --locked python -m airm private`를 실행한다. 전용 `mobile.sock`(0600)을 만들며 HTTP 공개 포트를 열지 않는다. 프록시는 이 소켓으로만 전달한다. 별도 터미널에서 같은 `AIRM_HOME`으로 `nginx -p "$AIRM_HOME/secrets/private-proxy/" -e stderr -c nginx.conf -t`를 실행한다. 경로·허용 피어와 전용 수신 주소를 대조한 뒤 같은 명령에서 `-t`만 빼고 실행한다. 사용자용 nginx의 PID와 임시 파일은 [지정한 경로](https://nginx.org/en/docs/switches.html) 안에 둔다. 이 구성은 포그라운드에서 실행되고 해당 터미널에서 `Ctrl+C`로 종료한다. PC 전용 `device` 명령으로 새 기기 자격을 발급한다. 모바일 로그인, 받은함, 결정·결과 조회는 푸시 없이도 쓸 수 있다. 유휴·절대 기한과 홈 화면 앱의 첫 재인증을 확인한다. PC의 `proxy-check`는 `https://airm.invalid` 전용 모의 소켓 명령이다.
4. 발송을 별도로 허용했다면 사설 프로세스를 먼저 정지한다. `uv run --locked python -m airm vapid-init`은 개인키 `secrets/vapid.pem`과 구독 암호화 키 `secrets/subscriptions.key`를 0600으로 한 번만 만들며 기존 파일을 덮어쓰지 않는다. 키는 백업 대상에서 제외된다. 분실·교체 시 PC에서 기존 기기와 구독을 철회하고 새 자격과 키로 다시 구독한다. 원래 키를 덮어쓰거나 비밀값을 웹에서 입력하지 않는다.
5. `allow_apple_push`를 켜고 `vapid_contact`에 제공자와 공유할 실제 `mailto:` 연락처를 설정한다. `uv run --locked python -m airm private --send-push`로 명시적으로 실행해야 발송된다. `.invalid` 시험 출처의 실제 발송은 거부한다. iPhone에서 홈 앱으로 로그인하고 **설정 → 기기 알림** 동의 후 사용자 탭으로 OS 권한을 요청한다. OS가 허용해야 구독한다. 구독 주소·키는 암호화해 저장하고 Apple 허용 목적지에 서명과 암호화한 불투명 참조를 보낸다. 연락처·시각·목적지를 제공자가 볼 수 있다. 잠금 화면 문구는 앱에서 확인하라는 일반 안내다. 서비스 접수와 단말 수신을 구분한다.
6. 기기에서는 **구독 해제**, PC에서는 **기기 철회**를 사용한다. 410 응답은 구독을 폐기하며 자동 재등록하지 않는다. 다시 동의할 때 이전 구독의 해제가 실패하거나 같은 만료 주소가 돌아오면 등록을 중단한다. OS 권한 요청 중 연결이 끊기거나 기기·세션·구독 상태가 바뀌면 설정을 다시 열고 최신 상태를 대조한다. 주소나 포트를 바꾸면 새로 로그인한다. 이전 주소의 구독이 표시되면 서버에서 해제하고 새 주소의 홈 앱에서 명시적으로 다시 구독한다. 변경 전 주소의 구독으로 발송하지 않는다. 발송만 끄려면 사설 프로세스를 정지하고 `allow_apple_push`를 끈 뒤 `private`만 실행한다. 사설 접속도 끄려면 프록시 경로를 닫고 `enabled`를 끄고 프로세스를 종료한다. 실행 중 설정·사용 키 변경이 감지되면 기존 리스너가 차단되므로 의도한 설정을 검토한 다음 재시작한다. 이미 송신한 알림은 회수할 수 없다.
7. 비정상 종료 뒤 `private_socket_exists`가 나오면 같은 자료 경로의 기존 리스너와 소켓 소유자를 확인한다. 종료가 확인된 AIRM 전용 소켓만 관리자가 별도 이름으로 옮긴 뒤 재기동한다. 폴더·소켓 권한을 넓히지 않는다. 네트워크가 끊어지면 화면을 잠그고 복귀 시 최신 상태를 읽는다. 설치된 앱을 오프라인에서 새로 열었다면 연결 복귀 시 자동으로 다시 조회한다. VPN만 복구되어 온라인 전환을 감지하지 못하면 **다시 조회**를 누른다. 자동 전송 큐는 없다. 실제 기기 절차는 [인수인계의 실기기 표](docs/HANDOFF.md)에 있다.

## GPU 자원 최적화 · 전용 사본

일반 연구 양식의 GPU 실행을 열고 **자원 사용량 → 전체 실행 구간**을 확인한다. 실행 프로세스별 VRAM을 같은 표본 안에서 더한 뒤 그 합의 최댓값과 첫 시점을 표시한다. 아래의 최근 500행은 실시간 확인용이다. 장치 여유, 서비스 RAM, 외부 앱 사용량은 실행 VRAM에 더하지 않는다. 표본 사이의 순간 피크는 놓칠 수 있다. 0은 관측된 값이며 빈 목록과 불명인 합계는 결측이다. 기존 실행은 상세를 열 때만 이전 기록에서 계산한다. 설치·검사는 §1·7을 따르고 이전 스키마는 §5의 정지·백업 후 이관 절차를 따른다.

### 실행 전 추천

1. PC에서 일반 연구용 GPU 양식과 코드 버전을 등록하고 **실험 → GPU 학습 프로필**을 펼친다. 기존 템플릿에서 마이크로배치와 누적 횟수가 각각 한 번만 쓰이는 옵션이어야 한다. 예시는 [프로필 계약](docs/GPU_DESIGN.md#41-입력-계약)에 맞춰 수정한다. 정수 선택지는 정수로, 문자열 기본값은 문자열로 전달한다. 등록해도 연구 코드나 실행 환경은 바뀌지 않는다.
2. **새 묶음 → GPU 설정 검토**에서 조건별 독립변수와 허용할 조합, 실행 뒤 남길 여유를 선택한다. **추천 계산**은 코드를 실행하지 않는다. 등록한 입력과 환경을 대조하고 현재 장치 여유를 한 번 조회한다. 프로필이 없거나 인자를 바꾸면 원안만 검토할 수 있다. 자유 실행은 이 절차 없이도 가능하다.
3. 후보의 상태 하한, 미확인 항목과 관측 근거를 읽고 원하는 조합을 고른다. 전체 허용량은 장치 여유에서 남길 여유를 뺀 값과 실행 VRAM 상한 중 작은 값이다. 여유 하한은 시작 요건이다. 예측 상단은 보장이 아니며 실제 배정 시 다시 확인한다.
4. **순서와 명령 확인**에서 적용 전후를 대조한 후 등록한다. 편집하거나 복제한 행에는 이전 동의가 적용되지 않는다. 실행 상세의 **추천 선택 근거**와 비교 등급을 확인한다. 평가가 같아 수치 차이를 계산해도 통제 근거가 부족하면 가설은 미판정이다. 프로필 사용을 중지해도 과거 기록은 남는다.

### 합성 학습 어댑터

[전용 예제](configs/gpu/adapter.py)는 가변 길이 합성 입력으로 실제 손실 분모와 갱신을 검사한다. [프로젝트](configs/gpu/project.example.json)와 [프로필](configs/gpu/profile.example.json)은 사용자가 따로 등록할 때 쓸 예시다. 프로젝트 경로와 독립 환경, 장치 UUID는 예시에 포함하지 않는다. 프로필의 적재·RAM·저장량은 검증 전 추정이다. 기존 진단과 고정 CUDA 학습의 허용 파일은 그대로다.

개발용 재현에는 기존 `configs/training`의 잠긴 CPU 환경을 준비한 뒤 §7의 빈 검사 경로에서 `tests/test_gpu_adapter.py`와 `server/tests/test_gpu_reports.py`를 사용한다. 일반 학습과 달리 사전 시험에는 서버에서 위임한 명세가 필요하다. 시험은 첫 갱신과 상한 입력 갱신 두 번, 고정 검증과 저장을 수행한다. 본 학습은 새로운 초기값에서 열 번 갱신한다. 서버는 연구 코드를 가져오지 않고 봉인된 보고서·단계·모델 파일과 명세를 대조한다.

### 계획을 검토하고 중지하기

PC 관리 기기에서 실험 대기열의 **GPU 학습 프로필**을 열어 이 서버의 계획 기능을 켤 수 있다. 기본은 꺼짐이다. 끄면 모든 프로젝트의 추가 발급과 미사용 시작권이 중지된다. 이미 시작권을 쓴 실행만 추적한다. 이 설정은 모델이나 GPU를 사용할 별도 허가를 대신하지 않는다.

1. **새 묶음**에 GPU 조건 한 건을 작성한다. 비교 기준은 없음 또는 종료된 본 실행을, 의존성은 없음을 고른다. 자동 실행이 필요 없다면 일반 묶음이나 직접 추천 선택을 사용한다.
2. **GPU 설정 검토**에서 실행 방식을 선택한다. **원안 재현**은 등록한 조합 하나를 고정하고 필요한 여유를 기다린다. L1은 연구 프로그램 안의 갱신을 검증할 수 없으므로 완전한 이력이 없으면 최소 여유 VRAM을 직접 지정한다. **자동 선택**은 현재 검증한 합성 어댑터의 코드·환경·프로필이 일치할 때만 지원한다. 임의의 학습 프로그램에 같은 보장이 적용되지는 않는다.
3. **계획 미리보기**에서 독립변수와 허용할 배치·누적 조합, 여유와 한도를 확인한다. 시험 기본값은 0건이다. 검증 이력이 없는 첫 시험은 횟수와 미측정 후보 시험을 각각 허용해야 한다. 예를 들어 3건, 건당 120초, 전체 300초이면 첫 시험 발급부터 대기도 300초에 들어간다. 남은 시간에 들어오지 않는 시험은 시작하지 않는다.
4. **GPU 계획 초안 만들기** 후 PC나 모바일에서 같은 계획을 펼쳐 원안, 변경 전후, 잠금, 기한과 횟수를 다시 확인한다. **GPU 계획 수락**을 눌러야 작업자가 시작할 수 있다. 응답이 끊기면 기존 처리 결과를 조회한다. **추가 실행 중지**는 진행 중인 프로세스에 종료 신호를 보내지 않는다.
5. 시도는 발급할 때 한 번 차감된다. 시도별 별도 실행 ID에서 명령, 자원, 단계 근거와 산출물을 확인한다. 사전 시험은 일반 결과 비교·가설·논문 성능 연결·재실행에서 제외한다. 계획별로 시험과 실패, 본 실행, 준비·대기·정리 시간을 구분한다. 모의 표본은 성능 실측에 쓰지 않는다. 종료된 계획의 원안을 다시 작성해도 이전 수락은 이어지지 않는다.

### CUDA 메모리 부족으로 실패한 경우

기본 재시도는 0건이다. 합성 예제의 자동 선택에서 두 조합 이상을 허용하고 **CUDA 메모리 부족 시 처음부터 1회 재시도**를 직접 고른 뒤 새 미리보기와 수락을 거친다. 해당 기기의 권한과 시간·횟수가 남아 있고, 이전 서비스가 정리되고, 원인이 확인된 경우에만 최소 30초 후 새 장치 표본을 확인한다. 허용한 더 작은 배치로 같은 유효 배치를 유지하며 새 ID로 처음부터 시작한다. 실패와 재시도 양쪽 기록과 비용을 계획에 남긴다.

다른 앱의 점유나 최근 여유 경고만으로 기본 공존 모드의 실행을 끊지 않는다. 호스트 메모리 부족, 킬 신호, 드라이버 문제, 시점이 불확실한 오류나 단순 로그 문구로는 재시도하지 않는다. 사용자가 설정한 자원 제한은 계속 적용된다.
