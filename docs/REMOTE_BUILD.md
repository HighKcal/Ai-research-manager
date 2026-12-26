# 원격 접속 2.0 · 로컬 개발

[범위와 단계](REMOTE_ACCESS.md), [관측 기록](VALIDATION.md#원격-접속-20--n0). Ubuntu x86_64에서 전용 소스 사본과 빈 시험 자료 경로를 사용한다. 이 문서의 검사는 합성 프로젝트와 가상 인증기로 로그인한다. 로컬 검사에서는 외부 계정, 실제 게시, Apple 발송이나 운영 PC 등록을 사용하지 않는다. [일회 외부 시험](#별도-허용된-한-번의-외부-조회-시험)은 별도 절차다.

## PC와 브라우저의 Noise 빌드

[기존 설치](../README.md#1-준비와-설치) 후 실행한다. Rustup과 Cargo의 홈은 전용 작업 트리 밖 시험 폴더로 지정한다. rustup-init 1.29.4의 공식 배포 파일과 같은 버전의 SHA-256을 대조했다. 아래는 그 도구와 Python 개발 헤더, C 링커가 있는 환경에서의 명령이다.

```sh
export PATH="$CARGO_HOME/bin:$PATH"
(cd server/noise && rustup show active-toolchain)
cargo install wasm-bindgen-cli --version 0.2.131 --locked
sh server/noise/build.sh
(cd server/noise && cargo fmt --check && cargo test --locked && cargo clippy --locked --all-targets -- -D warnings)
(cd server/noise && cargo clippy --locked --target wasm32-unknown-unknown --lib -- -D warnings)
(cd server && uv run --locked pytest -p no:cacheprovider ../tests/test_remote_noise.py -q)
```

[도구 버전](../server/noise/rust-toolchain.toml)과 [의존성](../server/noise/Cargo.lock)을 고정했다. [snow](https://docs.rs/snow/0.10.3/snow/)가 NK의 빈 핸드셰이크와 양방향 전송 상태를 관리한다. 브라우저에서 [getrandom의 wasm_js](https://docs.rs/getrandom/latest/getrandom/)를 사용한다. PC용 `_noise.so`와 웹의 `noise/`는 생성물이다. 빌드 직후 프로세스를 새로 띄운다. 라이브러리가 없거나 핀이 맞지 않으면 접속을 중단한다.

표준 상호운용 검사는 Cargo가 검증해 둔 정확한 버전의 원본 crate에서 별도로 실행한다. 전용 Cargo 홈에 해당 버전이 한 개 있어야 한다.

```sh
(cd server/noise && CARGO_TARGET_DIR="$PWD/target/vectors" cargo test --locked \
  --manifest-path "$CARGO_HOME"/registry/src/*/snow-0.10.3/Cargo.toml \
  --features vector-tests --test vectors)
```

## 정적 앱과 단일 중계

위 빌드와 웹 설치 후 [중계 설치](../web/relay/README.md)를 한다. 다음의 루프백 포트는 빌드 형식 검사 예시다. 통합 검사는 두 포트를 따로 배정한다.

```sh
(cd web/relay && npm ci --no-audit --no-fund && npm run typecheck && npm test)
(cd web && npm run build:remote -- https://localhost:41223 wss://127.0.0.1:43120 --local)
(cd server && uv run --locked pytest tests/test_remote_config.py -q)
(cd server && uv run --locked pytest -p no:cacheprovider ../tests/test_remote_link.py -q)
```

정적 앱은 `web/remote-dist/`에만 생성한다. 로컬 프로필의 시험용 인증서는 OS나 일반 브라우저에 설치하지 않는다. 배포 형식은 정확한 web.app·workers.dev 두 출처만 허용한다. 정적 파일과 중계 번들의 해시를 묶어 판본을 만들며, PC와 브라우저는 판본·출처를 대조하고 리디렉션을 따라가지 않는다. 정적 앱의 해시·CSP와 캐시 무결성만으로 배포 계정 자체의 변조까지 막을 수 없다.

[Firebase Hosting의 기본 주소](https://firebase.google.com/docs/hosting)는 프로젝트별로 두 개다. `web.app`과 `firebaseapp.com`에서 같은 공개 파일을 제공한다. QR, 설치, 패스키 RP와 브라우저 중계 연결에는 이 중 지정한 `https://<프로젝트>.web.app`만 사용한다. 다른 주소에서는 PC에서 QR을 다시 읽으라는 안내만 표시한다. 이 안내에서 연결 주소를 넘기거나 리디렉션하지 않는다.

## QR·패스키 검증

PC 빌드와 중계 빌드를 먼저 만든다. Chrome, Native Noise와 WASM은 위 설치를 따른다.

```sh
(cd web && npm run build && npm --prefix relay run build)
(cd server && uv run --locked pytest tests/test_remote_auth.py tests/test_remote_migration.py -q)
(cd server && uv run --locked pytest -p no:cacheprovider ../tests/test_remote_entry.py ../tests/test_remote_pair.py ../tests/test_remote_link.py -q)
```

브라우저 검사에서는 격리 폴더에만 시험용 PC 키와 인증서를 만든다. `serve`와 `remote --rehearsal`은 별도 프로세스다. PC 관리에서 프로젝트 읽기를 선택하고 ‘내 iPhone 연결’을 누른 뒤 QR 이미지를 메모리에서 판독한다. 두 번째 프로필에서 홈 앱 모드를 모의한다. 힌트가 빠지면 QR 사진을 로컬에서만 읽는다. OS를 대신하는 CTAP2 가상 인증기에 사용자 확인과 발견 가능한 자격을 설정했다. 정상 등록 뒤에도 PC에서 두 화면의 숫자를 비교하고 ‘이 iPhone 연결’을 누르기 전에는 로그인할 수 없다. 실제 iPhone의 쿠키 복사나 생체인식은 이 검사로 판정할 수 없다.

## 업무·경합·장애 검사

[전체 회귀](../README.md#7-전체-검사)는 원격 검사도 포함한다. 다음은 원격 경로만 재현하는 명령이다. 루프백 포트와 모의 작업자가 필요하다. 다른 통합 묶음이 같은 사용자로 실행 중이면 §7의 잠금 대기와 중지 조건을 따른다. 로그인 비밀·시험용 개인키·인증서가 있는 임시 경로는 검사 후 해당 회차 소유자가 정리한다.

```sh
export AIRM_CHECK="$(mktemp -d /tmp/airm.XXXXXXXX)"
(cd server && uv run --locked pytest -p no:cacheprovider tests/test_remote*.py -q --basetemp="$AIRM_CHECK/server")
(cd server && uv run --locked pytest -p no:cacheprovider ../tests/test_remote*.py -qs --basetemp="$AIRM_CHECK/browser")
```

모바일 화면에서 QR 판독과 가상 인증기, 두 브라우저의 반대 결정과 원장, 숨김·오프라인 복귀, 최신 알림 재조회, 판본 교체와 중계 중단을 대조한다. 새 자산을 빌드하므로 같은 사본에서 다른 원격 빌드와 동시에 실행하지 않는다. [기존 HTTPS](../tests/test_phone_https.py)와 [Linux WebKit](../tests/manual_webkit.py) 검사는 별도다.

[Ubuntu WebKit과 격리 nginx 준비](VALIDATION.md) 후 `PLAYWRIGHT_BROWSERS_PATH`와 `AIRM_TEST_NGINX`를 해당 시험 실행 파일에 맞춘다. WPE에서 HTTPS와 WSS, 홈 앱의 QR 인계·재스캔과 초대 취소까지 확인한다. Safari와 홈 앱 사이의 공개 힌트 복사는 시험 코드가 모의한다. iPhone과 Chrome의 CTAP2 검사는 각각 따로 수행한다.

```sh
(cd server && AIRM_TEST_WEBKIT=1 uv run --locked pytest -p no:cacheprovider ../tests/test_remote_entry.py ../tests/test_remote_noise.py ../tests/test_remote_link.py ../tests/manual_webkit.py -qs --basetemp="$AIRM_CHECK/webkit")
```

### 로컬 전송량 측정

홈 앱을 열어 둔 채 실제 45초 조회 주기를 한 번 관측하므로 [전송량 검사](../tests/manual_remote_usage.py)는 별도로 실행한다. 위의 `AIRM_CHECK` 아래에서 비어 있는 위치를 사용한다.

```sh
(cd server && uv run --locked pytest -p no:cacheprovider ../tests/manual_remote_usage.py -qs --basetemp="$AIRM_CHECK/usage")
```

처음 QR 등록·로그인, 같은 프로필로 10회 다시 열기, 내용이 바뀌지 않은 받은함 50초를 나눠 본다. `get`은 시험 정적 서버에 도달한 요청 수, `static`은 보낸 정적 파일의 압축 전 바이트 합계다. `pc`와 `mobile`은 WSS 연결 수, `from_pc`와 `from_mobile`은 각 단말에서 방으로 보낸 앱 메시지 수다. `payload`는 두 방향을 합한 메시지 바이트로 TLS와 WebSocket 헤더를 제외한다. 집계값이 0인 항목은 생략할 수 있다. 이 수치는 [사업자가 집계한 실제 사용량](REMOTE_ACCESS.md#21-월-0원을-지키는-방법)과 구분한다.

### GPU 담당자 변경과 함께 검사할 때

[원격 실험 검사](../server/tests/test_remote_plans.py)는 등록한 조건과 범위에 맞는지 확인한다. [통합 검사](../server/tests/manual_remote_gpu.py)에서는 PC 전용 Transformer 학습·사전 시험을 원격에서 요청했을 때 확인 절차가 시작되지 않는지 대조한다. 정상 응답·모델 거절·응답 유실 때마다 원격에 실험·대화 권한이 있는 경우와 읽기만 가능한 경우를 나눠, 상담과 자동 실행이 받은함·프로젝트·상세·처리 내역에 나타나지 않는지 확인한다. 기기별 철회·전체 철회·원격 차단·프로젝트 권한 변경 때 이미 예약한 GPU 실행의 시작권을 확인한다. 백업에서는 원격 인증 정보와 자동 실행 허용이 사라지고 원본에만 남는지 대조한다. GPU·계정·모델은 모의로 동작한다. 통합본을 설치한 뒤 저장소 루트에서 실행한다.

```sh
(cd server && uv run --locked pytest -p no:cacheprovider tests/manual_remote_gpu.py tests/test_remote_plans.py tests/test_gpu_transformer.py -q)
```

## 개인 서비스 준비

[운영자 도우미](../server/airm/remote/operator.py)는 빌드용 사본에서만 쓴다. 개인 사용의 전제는 전용 배포 한 세트, PC 한 대와 홈 앱 하나다. 일반 PC 실행기에 운영자 계정이나 빌드 의존성을 넣지 않는다. 이 저장소에는 공용 접속 서비스가 없다.

### 계정 없이 게시 전 검사

위의 빌드를 끝낸 뒤 비어 있는 전용 위치를 사용한다. `example`은 예시 주소를 대상으로 파일만 만든다. 주소에 접속하지 않는다. 개인 서명키는 보관하지 않는다. 검증용 공개키의 SHA-256은 별도로 대조한다. 같은 폴더에서 읽은 값만으로 발행자를 인증할 수 없다.

```sh
export AIRM_PREVIEW="$(mktemp -d /tmp/airm-preview.XXXXXXXX)/demo"
(cd server && uv run --locked python -m airm.remote.operator example "$AIRM_PREVIEW")
(cd server && uv run --locked python -m airm.remote.operator status)
```

다시 검사할 때는 같은 실행 환경에서 `python -m airm.remote.operator verify "$AIRM_PREVIEW" --trusted-sha256 "$TRUSTED_SHA256"`을 쓴다. `TRUSTED_SHA256`은 처음 확인해 별도로 보관한 공개키 지문이다. `release/public`만 정적 앱이고 `release/worker`는 별도 중계다. 서명, 목록, 설정이나 PC 파일을 정적 앱에 더하지 않는다.

### 외부망을 끊고 전체 배포 절차 검사

[배포 연동 검사](../tests/manual_remote_delivery.py)는 Ubuntu에서 사업자 로그인과 관리 API 응답만 모의한다. 전용 네트워크 공간 안에서 고정 출처 형식의 HTTPS 앱과 WSS 방을 루프백에 연결한다. 외부 통신 경로는 없고 Chrome에서 온라인과 단절을 구분하도록 외부와 연결되지 않은 시험용 인터페이스 하나만 추가한다. 호스트의 인터페이스·라우팅·인증서 저장소와 실제 계정에는 적용하지 않는다.

서버·웹·중계·Noise를 설치하고 빌드한 뒤 일반 사용자로 실행한다. 네트워크 네임스페이스와 `ip`, Chrome이 필요하다. 실제 대기 간격을 검사하므로 두 경우에 총 10분 정도 걸린다.

```sh
(cd server && PYTHONPATH="$PWD" uv run --locked python -B ../tests/manual_remote_delivery.py)
```

- 게시용으로 서명해 업로드한 정적 파일 11개와 Worker를 사용한다. 직전에 계정 두 곳의 요금 확인을 모의하고, 중계 등록 후 결제 상태 조회가 제한되도록 한다.
- 제한이 해제되면 QR 판독부터 가상 패스키·합성 프로젝트 조회·복귀·PC 차단과 회수까지 확인한다. 계속 제한되면 접점을 열지 않고 등록과 배포를 회수해야 한다.
- 운영자 개인키·시험 DB·임시 인증서와 브라우저는 임시 환경에서만 사용한다. 독립 외부 회선의 지연이나 실제 할당량과 요금은 이 검사로 판정할 수 없다.

### 외부 사용을 허용한 운영자의 절차

[격리된 검사](#외부망을-끊고-전체-배포-절차-검사)와 실제 운영 절차를 구분한다. 실제 공개·계정 연결·계속 운영·연구 자료 연결은 각각 허용된 경우에만 진행한다. 일반 사용자에게 관리자 키나 주소를 입력하게 하지 않는다.

1. 운영자가 [Firebase Hosting](https://firebase.google.com/docs/hosting/quickstart)의 결제 미연결 전용 Spark 프로젝트, 다른 Worker가 없는 [Workers Free 계정과 기본 주소](https://developers.cloudflare.com/workers/configuration/routing/workers-dev/)를 준비한다. 카드가 필요하거나 프로젝트·요금·남은 용량·조건을 확인할 수 없으면 중단한다. [무료 예산과 조건](REMOTE_ACCESS.md#21-월-0원을-지키는-방법)을 적용한다.
2. [공식 Google Cloud CLI](https://docs.cloud.google.com/sdk/docs/downloads-versioned-archives)를 검증하고 운영자 셸에서만 `gcloud`를 찾을 수 있게 한다. Wrangler는 중계 잠금 파일로 설치한 버전을 사용한다. 아래 동작은 `server`에서 `uv run --locked python -m airm.remote.operator` 다음에 지정한다. 로그인에는 PC 브라우저가 필요하다. Ubuntu 기본 HTTPS 앱과 임시 환경의 앱이 다르거나 확인할 수 없으면 인증 창을 열기 전에 중단한다. 이 경우 운영자가 PC의 기본 웹 브라우저 설정을 확인한다. [Firebase 라벨](https://firebase.google.com/docs/projects/learn-more)이 있는 활성 프로젝트와 로그인한 전용 Workers 계정을 번호로 고른다. Wrangler 권한 검토 화면의 대상에 기존 서비스나 전체 계정이 포함돼 있으면 시험 계정 하나만 선택한다. 시험을 시작하거나 재개할 때 이번 로그인의 계정 목록이 하나가 아니면 배포를 중단한다. 회수는 기록한 대상에 한해 계속할 수 있다. Hosting 요청에는 선택한 프로젝트의 [할당량](https://docs.cloud.google.com/docs/quotas/set-quota-project)을 지정한다. 사용자의 기본 gcloud 프로젝트는 바꾸지 않는다. 신규 프로젝트에서 [Hosting 기본 사이트](https://firebase.google.com/docs/hosting/api-deploy)가 없으면 처음 준비할 때만 두 계정의 무료 조건을 확인한 뒤 주소 예약 여부를 선택한다. 기존 프로젝트 ID 하나만 사용한다. 예약은 배포와 별개이고, 철회 후에도 프로젝트와 기본 주소는 남는다. 다른 사이트가 있거나 주소가 이미 사용 중이면 중단한다. Hosting의 미공개 초안에 [SDK 초기화 파일](https://firebase.google.com/docs/hosting/reserved-urls) 두 개만 추가돼 있으면 서명한 모든 경로·해시를 대조한 뒤 해당 두 경로만 [초안에서 제거](https://firebase.google.com/docs/reference/hosting/rest/v1beta1/sites.versions/populateFiles)한다. 확정 전후에 업로드 대기가 없고 전체 목록이 서명본과 정확히 일치할 때만 게시한다.
3. 두 계정에서 무료 플랜·결제 미연결·잔여량·이용 조건을 직접 대조한다. [구독 조회](https://developers.cloudflare.com/api/accounts/subscriptions/methods/get/)에 필요한 Billing Read가 없을 수 있다. 이 경우 도우미는 구독 미확인을 표시한다. 대시보드에서 확인하지 못하면 거절한다. API에서 결제나 유료 구독이 확인되면 게시하지 않는다. Cloud Billing의 결제 연결 조회는 최소 30초 간격으로 매번 새로 한다. 호출 제한을 받으면 30·60·90초에 작은 임의 지연을 더해 같은 조회만 최대 3회 더 시도한다. 더 긴 대기 지시가 90초 이내면 이를 지키고, 초과하면 중단한다. 철회는 이 조회를 기다리지 않는다. 미확인 상태에서는 다음 단계로 진행하지 않는다. 고정 RP와 WSS 접점, 공개 파일, 사업자에 보일 정보, PC 등록과 허용 기한을 확인한 뒤 별도로 동의한다.
4. 정적 앱을 게시하면 고정 주소에서 보안 헤더·캐시·형식과 모든 바이트를 확인한 다음 중계에 PC 자격의 검증값을 등록한다. PC를 활성화할 때 다시 확인한다. 게시 후 Hosting 사용량·Workers 요청 및 Durable Objects 사용량을 각각 기록한다. 가입자 정보·키·원문은 남기지 않는다. 로그인 폴더는 실행 중에만 사용한다. Wrangler는 전용 임시 폴더를 사용하며 OS 키링에 저장하지 않는다. 한 계정에서 [Wrangler 로그아웃](https://developers.cloudflare.com/workers/wrangler/commands/general/#logout)을 마쳐도 [연결된 앱](https://developers.cloudflare.com/fundamentals/oauth/authorizing-an-application/) 목록에는 여러 계정이 한 항목으로 남을 수 있다. 전체 권한 해제 전 기존 서비스의 영향 범위를 확인한다. 로그인 취소 후 임시 프로필이 비어 있어도 연결된 앱에서 허용한 내역이 있는지 확인한다. 비정상 종료나 로그아웃 확인 실패 시 두 사업자의 연결된 앱에서 운영자 권한을 회수한다.

| 동작 | 적용 범위 |
| --- | --- |
| `trial` | 개인 자료 경로와 분리한 새 시험 PC를 만든다. 합성 프로젝트 한 개의 읽기만 허용한다. 준비 시작부터 45분, Ctrl+C 또는 PC 긴급 차단 중 먼저 온 때에 회수한다. 한 시간 중 15분은 정리용이다. |
| `trial-resume`, `trial-withdraw` | 비정상 종료 후 같은 시험과 원래 기한을 유지한다. 재개를 확인하면 시험 PC의 이전 관리자 세션은 닫히고 새 로그인 비밀을 한 번 표시한다. 철회를 시작했거나 기한이 지난 경우에는 회수만 가능하다. 기기 접근이 막혀도 외부 배포의 실제 삭제는 별도 확인해야 한다. |
| `install` | 상시 개인 운영에 동의한 경우만 기존 PC의 `AIRM_HOME`을 지정한다. 무료 조건 확인 후 마지막 질문에서 운영자가 회수할 때까지 앱과 중계를 상시 공개할지 확인한다. 발급과 두 접점 검증을 마치면 PC 관리의 **내 iPhone 연결**로 이어진다. |
| `rotate`, `rollback` | 같은 서비스에서 자격과 앱을 교체하거나 서명된 직전 앱으로 돌아간다. WSS 자격은 두 경우 모두 새로 만든다. PC DB는 원복하지 않는다. 긴급 차단을 풀기로 명시적으로 결정했을 때만 `--reactivate`를 사용한다. |
| `status`, `resume`, `withdraw` | 운영자 폴더에 남은 단계 조회, 같은 건의 재개, PC 차단 후 공개 버전·Worker와 전용 자격 회수다. 결과 불명은 완료로 간주하지 않는다. 다른 자원이 확인되면 덮어쓰거나 강제 삭제하지 않는다. |

개인 배포와 시험의 운영자 상태는 각각 `$XDG_STATE_HOME/airm-operator`와 `airm-operator-test`에 둔다. 기본 상위 경로는 `~/.local/state`다. `airm-test-pcs` 아래의 격리된 합성 기록은 남기고 시험 기기와 로그인은 무효화한다. 운영자 기록과 서명키는 일반 설치 파일·백업·연구 저장소·Git에 넣지 않는다.

### 별도 허용된 한 번의 외부 조회 시험

실제 공개 시험을 허용한 경우에만 개발자가 [시험 실행기](../tests/manual_remote_trial.py)를 쓴다. 위 운영자 절차, 일회 로그인과 무료 조건 대조를 그대로 거친다. 공식 Google Cloud CLI가 있는 Ubuntu PC와 기본 Chrome에서 계정 소유자가 운영자 로그인을 승인한다. 비밀번호나 인증 코드를 터미널과 채팅으로 전달하지 않는다. 시험을 위해 구매, 결제 등록, 서비스 플랜 전환을 진행하지 않는다.

빈 전용 상태 폴더를 저장소 밖에 정해 `XDG_STATE_HOME`으로 사용한다. 이전 시도가 있으면 **같은 폴더**에서 상태를 확인해 이전 시험부터 정리한다. 이 실행기는 중계가 등록되기 전에 회수된 준비 실패에 한해서만 같은 대상과 최초 종료 시각 안에서 다시 확인할 수 있다. 계정과 게시를 다시 확인하고 폐기한 로컬 키는 재사용하지 않는다. 중계 등록을 확인한 기록이 있거나 기한을 넘기면 재등록하지 않는다. 상태·발급·회수 시점은 이 경로에 연결된다. 운영자 상태와 설치 중인 시험 PC의 DB를 지우면 회수를 확인할 수 없다. 다음은 저장소 루트에서 사용할 명령이다.

```sh
(cd server && uv run --locked python -m airm.remote.operator status)
```

다른 배포가 없고 대상과 기한을 확인했을 때만 다음 명령을 한 번 실행한다. 개인 단말에서 대화식으로 사용한다. 표준 입력의 일괄 승인, 셸 추적, 트래픽 녹화나 파일 리디렉션을 사용하지 않는다.

```sh
(cd server && PYTHONPATH="$PWD" uv run --locked python -B ../tests/manual_remote_trial.py --trial)
```

- 합성 PC의 로그인 비밀은 화면에 출력하지 않는다. 별도의 Chrome 프로필에서 QR을 판독하고 공개 힌트만 전달한다. 가상 인증기를 써서 기기 등록과 PC 확인, 로그인 후 프로젝트 하나의 조회, 다시 열기, 모의 백그라운드·오프라인 복귀와 PC 긴급 차단을 확인한다. 기존 계정의 연구 프로젝트나 작업자, GPU, 실계정 명령, 푸시는 이 시험에 사용하지 않는다.
- 시간·횟수·바이트만 집계한다. `http_estimate`는 홈 앱이 관측한 Resource Timing 전송량이다. PC와 초대 브라우저의 트래픽, 다른 방문자와 사업자별 청구 단위는 포함하지 않는다. `bytes`는 홈 앱 WSS에서 본 송수신 메시지 크기의 합이다. 브라우저의 모의 단절과 서로 다른 외부 회선 간 전환, 실제 iPhone 결과를 구분한다.
- 정상 완료와 검사 실패 모두 즉시 연결·자격·방·시험 배포 회수를 시도한다. 시험 PC에 발급한 키와 로그인 폐기, 두 사업자에서의 잔여 배포와 사용량을 별도로 확인한다. 회수가 불명확하면 새로 게시하지 않는다. 같은 상태 폴더에서 `status`를 읽고 `trial-withdraw`로 해당 회차의 회수를 완료한다.
- 외부 로그인 없이 미리 점검할 때는 [루프백 통합 검사](../tests/test_remote_install.py)의 `test_trial_browser_uses_only_its_synthetic_project`를 쓴다. PC와 홈 앱의 인증·조회·차단을 확인하며 실제 무료 계정이나 인터넷 회선은 검사하지 않는다.

### 원격 알림 발송은 별도 선택

기본은 꺼짐이다. QR·패스키와 받은함은 알림 없이도 동작한다. 상시 개인 서비스의 운영자와 해당 PC 소유자가 실제 Apple 발송까지 허용할 때만 다음 조건을 사용한다. 시험 서비스와 로컬 리허설은 발송을 허용하지 않는다. 여기서는 외부 전송 없이 모의 구독으로만 검증했다.

1. PC 화면은 유지하고 `airm-pc pause`로 이 회차의 외향 연결을 닫는다. 별도 원격 발송기나 기존 사설 접속이 실행 중이면 함께 실행할 수 없다. 준비된 VAPID·구독 보관 키 한 쌍이 전혀 없는 새 PC에서만 `airm-pc airm vapid-init`으로 한 번 생성한다. 기존 키는 교체하지 않는다.
2. 처음 설치한 운영자 환경과 같은 PC 자료 경로에서 `uv run --locked python -m airm.remote.operator push-allow`를 실행한다. 대상과 노출 정보를 확인한 뒤 운영자가 Apple과 공유할 `mailto:` 연락처를 입력한다. 이 단계에서는 발송을 시작하지 않는다. 앱을 교체하거나 원복하면 발송 허용을 다시 확인한다.
3. 매번 PC에서 `airm-pc airm remote --send-push`를 명시적으로 실행하고, 등록된 iPhone 홈 앱의 **내 기기**에서 구독을 따로 허용한다. 일반 PC 실행과 자동 시작으로는 발송할 수 없다. 알림을 열면 현재 요청만 조회한다.
4. 발송기를 종료하고 같은 운영자 도우미의 `push-revoke`로 원격 허용·구독과 아직 시도하지 않은 예약을 철회한다. 기존 VPN 구독은 유지한다. 기기에서도 알림 권한을 확인한다. 이미 처리된 외부 발송은 되돌릴 수 없다. 이후 `airm-pc retry`로 이 회차의 일반 연결을 재개할 수 있다.

## Ubuntu PC 설치본

### 빌드와 무결성

검증된 통합 소스에서 위의 PC 웹과 Noise를 먼저 빌드한다. 잠금 파일로 `uv sync`를 끝낸 같은 사용자의 캐시에서 개발 의존성을 제외하고 설치 파일을 만든다. 경로와 SHA-256을 대조한 파일만 연다. ZIP 내부 목록은 손상 검사용이고 별도 경로에서 확인한 발행자 검증을 대체하지 못한다.

```sh
export AIRM_PACKAGE="$(mktemp -d /tmp/airm-package.XXXXXXXX)/AIRM-PC.pyz"
(cd server && uv run --locked python -m airm.remote.package "$AIRM_PACKAGE")
sha256sum "$AIRM_PACKAGE"
/usr/bin/python3.14 -IB "$AIRM_PACKAGE" verify
```

### 설치 파일 자체 검사

개발자는 별도로 확인한 SHA-256을 `AIRM_PACKAGE_SHA256`에 넣고 저장소 루트에서 [오프라인 설치 검사](../tests/manual_remote_package.py)를 실행할 수 있다. Ubuntu의 사용자·네트워크 네임스페이스와 `ip`가 필요하다. 이 검사에서만 분리한 루프백의 8741번 포트를 점유한다. 임시 홈의 브라우저 대역이 전달받은 주소에서 실제 로그인과 서비스 상태를 검사하고 종료·제거한 뒤 DB를 대조한다. 호스트의 네트워크나 자동 시작 설정을 건드리지 않는다.

```sh
unshare --user --map-root-user --net -- /bin/sh -eu -c '
  ip link set dev lo up
  exec /usr/bin/python3.14 -IB tests/manual_remote_package.py "$@"
' sh "$AIRM_PACKAGE" "$AIRM_PACKAGE_SHA256"
```

기존 설치본에서 교체와 원복까지 검사하려면 마지막 줄 끝에 `--previous "$AIRM_OLD_PACKAGE" "$AIRM_OLD_SHA256"`을 덧붙인다. 이전 파일과 그 파일의 독립적으로 확인한 SHA-256을 사용한다. 두 설치본을 확인한 뒤 임시 PC에 이전 판본을 설치하고 새 판본, 직전 판본, 새 판본 순서로 전환한다. 각 단계에서 같은 관리자 로그인과 정지된 DB 보존을 확인한다.

설치 파일에는 고정된 합성 학습 양식과 검사용 파일이 들어 있다. 학습용 Python 환경이나 드라이버는 별도로 준비한다. [설치본 검사](../server/tests/test_remote_installer.py)는 잘못된 예제에 `training_form`, 예제는 맞지만 학습 환경이 없을 때 `training_not_installed`가 표시되고 두 경우 모두 실행 권한이 생기지 않는지 확인한다. 자신의 프로젝트에는 [일반 연구 설정](../README.md#자신의-모델과-자료-사용하기)을 사용한다.

### 가상 네트워크 전환과 탭 정지 검사

개발자는 같은 설치 파일의 절대 경로와 별도로 확인한 SHA-256으로 [설치본 복귀 검사](../tests/manual_remote_lifecycle.py)를 실행할 수 있다. 위의 모듈과 로컬 중계, Chrome, `desktop-file-validate`가 필요하다. 사용할 설치본과 검사 코드는 같은 PC 판본으로 맞춘다.

```sh
(cd server && PYTHONPATH="$PWD" uv run --locked python -B ../tests/manual_remote_lifecycle.py "$AIRM_PACKAGE" "$AIRM_PACKAGE_SHA256")
```

임시 사용자 홈에 설치하고 서명된 합성 시험 앱으로 QR·가상 패스키를 등록한다. 외부 경로가 없는 네트워크 네임스페이스 안에서만 가상 인터페이스 두 개를 전환한다. Chrome의 실제 가시성 전환을 관측하려고 Playwright 1.66.1 드라이버의 임시 사본에서 항상 포커스를 유지하는 동작만 끈다. 해당 설정을 한 곳으로 특정하지 못하면 실행을 중단한다. 원래 의존성과 설치본은 변경하지 않는다.

탭을 다른 탭으로 가린 뒤 [Chrome의 동결·재개](https://developer.chrome.com/docs/web-platform/page-lifecycle-api)를 요청한다. PC 긴급 차단 전에는 기존 유효 세션으로 최신 프로젝트를 조회하고, 차단 후에는 복귀 시 연구 화면이 나타나지 않아야 한다. 시험 설치를 제거한 뒤 원본·DB 보존도 확인한다. 중계는 루프백에만 있다. 독립 회선, 기기 절전과 iPhone의 결과는 [실기기 인수](#iphone-실기기-인수)에 따로 기록한다.

### 일반 사용

Ubuntu 26.04 x86_64와 `/usr/bin/python3.14` 환경을 확인했다. 설치에는 Node, Rust, uv, 관리자 권한과 인터넷이 필요하지 않다. 이미 사용하는 PC 자료가 있으면 원본을 바로 지정하지 말고 [정지 상태의 백업·이관](../README.md#정지-상태에서-백업과-이관)을 먼저 검토한다. 설치본은 기존 DB를 자동 이관하지 않는다. 새 PC의 기본 경로는 `~/.local/share/airm`이다. 시험 경로를 선택하면 설치한 PC 실행기는 계속 그 경로를 사용한다.

```sh
/usr/bin/python3.14 -IB "$AIRM_PACKAGE" install --init --open
```

첫 설정에서만 관리자 로그인 비밀이 로컬 터미널에 표시된다. PC에 로그인하고 [프로젝트를 등록](../README.md#3-시작과-재기동)한다. 기존 로컬 기능은 미게시 상태에서도 열리며 **원격 서비스 준비 필요**가 표시된다. 원격 사용을 원하면 운영자가 이 PC에서 [개인 서비스를 준비](#개인-서비스-준비)해야 한다.

1. **PC 관리 → 내 iPhone**에서 프로젝트 읽기를 선택하고 **내 iPhone 연결**을 누른다. 추가 권한은 필요한 경우에만 선택한다.
2. 3분 안에 iPhone 기본 카메라로 QR을 스캔한다. [Safari의 공유 메뉴](https://support.apple.com/ko-kr/guide/iphone/iphea86e5236/ios)에서 **홈 화면에 추가**를 선택한다. **웹 앱으로 열기**가 보이면 켜고 새 아이콘을 연다. 초대가 넘어오지 않았으면 홈 앱 안에서 **QR 다시 읽기**를 선택해 유효한 같은 QR을 읽는다.
3. 두 화면의 여섯 자리가 일치할 때만 **패스키 만들기 → PC에서 이 iPhone 연결 → 홈 앱에서 패스키로 로그인** 순서로 진행한다. 숫자가 다르면 PC에서 초대를 취소한다. 이후 유효한 세션이면 아이콘을 열 때 서버에서 받은함을 다시 읽는다.

### 개인 서비스 개통 후 다시 열기

처음에만 운영자 도우미로 게시한다. PC 관리 화면을 닫아도 실행기가 살아 있으면 연결을 유지한다. PC를 다시 켜거나 로그아웃했다면 앱 메뉴에서 **AIRM PC**를 연다. 데스크톱 로그인 시 자동 실행은 별도의 선택이다. PC가 꺼져 있거나 절전 중이면 iPhone에서 PC를 깨울 수 없다.

- **PC 관리 → 내 iPhone**에서 **PC 연결 준비됨**을 확인한다. 이미 등록한 iPhone에서는 기존 홈 앱을 연다. 등록이 유효하면 로그인할 때마다 QR을 다시 발급할 필요가 없다.
- 세션은 [유휴 30분, 최대 12시간](../server/airm/access.py)이고 [패스키 로그인](../server/airm/remote/auth.py)에 성공하면 [설치 유효 기간](../server/airm/remote/registry.py)이 그 시점부터 90일로 갱신된다. 세션이 만료되면 패스키로 다시 로그인한다. 설치 만료·철회 시에는 PC에서 새로 등록한다.
- PC와 연결 상태는 `~/.local/share/airm-pc/airm-pc status`로 조회한다. 앱을 열어도 작업자나 실제 계정 실행은 자동으로 켜지지 않는다. 장애 대응과 분실 시 차단은 [실행과 종료](#실행과-종료)를 따른다.

### 설치한 PC 업데이트

같은 PC 설치 도우미에서 만든 이전 판본을 교체할 때는 관리자 화면에서 실제 작업 상태를 먼저 확인한다. 다른 작업자가 실행 중이면 종료를 기다린다. 설치 경로와 자료 경로를 그대로 두고 아래 순서를 따른다. 새 파일의 지문은 별도로 확인한다.

```sh
launcher="${XDG_DATA_HOME:-$HOME/.local/share}/airm-pc/airm-pc"
"$launcher" stop
/usr/bin/python3.14 -IB "$AIRM_PACKAGE" verify
/usr/bin/python3.14 -IB "$AIRM_PACKAGE" install
"$launcher" start
```

관리자 로그인을 다시 만들지 않는다. 원복이 필요하면 PC와 작업자가 정지한 상태에서 같은 실행기의 `rollback`으로 직전 판본을 선택한다. DB나 운영자가 게시한 홈 앱은 이 절차로 바뀌지 않는다. 자료 형식이 맞지 않으면 중단하고 [백업과 이관](../README.md#정지-상태에서-백업과-이관)부터 검토한다.

### 실행과 종료

설치 위치는 `$XDG_DATA_HOME/airm-pc`이고 기본 실행기는 `~/.local/share/airm-pc/airm-pc`다. 앱 메뉴에서는 **AIRM PC**를 연다. 실행기의 추가 동작에서 **원격 다시 연결**과 **PC 화면과 연결 종료**를 선택할 수 있다. 아래는 같은 실행기를 터미널에서 사용할 때의 동작이다. PC API는 루프백에만 열리고 원격은 외향 연결이다.

| 명령 인자 | 효과 |
| --- | --- |
| `start`, `status` | PC 관리자 화면을 열거나 상태를 조회한다. 같은 PC 회차가 있으면 재사용한다. 기존 포트가 사용 중이면 빈 루프백 포트를 배정한다. |
| `pause`, `retry` | 이 실행기가 연 원격 연결을 일시 정지하거나 다시 연결한다. 일시 장애로 대기 중이면 다음 연결 확인을 앞당긴다. 정상 연결을 끊거나 업무 요청을 재전송하지 않는다. 한도·판본 오류가 표시되면 원인을 먼저 확인한다. |
| `autostart on`, `autostart off` | 사용자가 명시한 경우에만 다음 데스크톱 로그인 시 백그라운드 기동 항목을 등록하거나 해제한다. 원격 차단을 해제하지 않는다. |
| `stop` | PC 관리자와 이 회차의 외향 연결만 종료한다. 별도 작업자와 이미 위임한 연구는 유지한다. |
| `block`, `remove-link` | 긴급 차단으로 기기·세션·초대를 철회한 뒤 소켓 종료를 기다린다. 이어서 PC 전용 자격을 제거한다. 외부 배포 회수는 운영자 `withdraw`를 사용한다. |
| `airm` 다음에 기존 인자 | 같은 사용자 DB에 대해 [기존 명령](../README.md#3-시작과-재기동)을 명시적으로 실행한다. 작업자·유료 계정·전송·GPU 권한을 자동으로 부여하지 않는다. 별도 학습 환경과 GPU 드라이버는 포함하지 않는다. |
| `rollback` | PC 화면·연결과 작업자가 정지한 상태에서 직전 설치 코드와 DB 호환성을 확인하고 돌아간다. 클라우드 판본과 DB는 바뀌지 않는다. |
| `uninstall` | 원격 자격 정리와 PC 정지 후 실행한다. 관리하는 버전과 실행 메뉴만 제거하고 DB·연구 폴더는 남긴다. 다른 파일이나 변경한 파일이 있으면 중단한다. |

## iPhone 실기기 인수

실제 기기에서 허용한 범위만 확인한다. 기기별 판정은 [이전 사설 접속](VALIDATION.md#iphone-실기기-확인)과 [브라우저 모의 검사](VALIDATION.md#원격-접속-20--n0)에서 분리한다. 구체적인 기기 정보와 운영 기록은 저장소 밖에 보관한다.

| 구간 | 기록할 값과 판정 |
| --- | --- |
| 준비 | iOS 버전, Safari 또는 홈 앱, PC 판본, 배포 판본, 시험 시작과 종료 기한, 계정별 무료 잔여량 |
| 최초 등록 | 기본 카메라 스캔 횟수, 홈 화면 추가와 아이콘 열기, 패스키 생성·로그인 횟수, PC 확인 횟수. 같은 QR을 다시 읽었다면 스캔 2회로 구분한다. |
| 일상 복귀 | 유효한 세션에서 아이콘 탭부터 최신 받은함까지 걸린 시간, 유휴 만료 후 추가 로그인 횟수와 원래 화면 복귀. 동기화된 패스키만 있는 다른 설치의 접근은 0건이어야 한다. |
| 망과 절전 | PC와 iPhone 양쪽에서 VPN을 쓰지 않는 조건으로 집 Wi-Fi·외부 Wi-Fi·셀룰러를 각각 확인한다. PC 절전·복귀, 폰 잠금·해제, 오프라인 화면 가림, 재조회와 자동 쓰기 0건을 구분한다. |
| 별도 승인 범위 | 읽기 전용 시험에서는 수락·거절·실행·실제 푸시를 시도하지 않는다. 각각 허용된 환경에서만 긴 경로·변경 전후·가상 키보드, PC와 반대 결정, 연속 탭, 푸시 수신과 열기를 검사한다. |
| 종료 | PC 차단 시점, 기기·세션·시험용 자격과 방·배포 회수 확인, 최종 사용량. 회수 결과가 불명확하면 해당 단계와 남은 노출을 기록한다. |

**같은 주소를 다시 쓰는 경우** 시험 종료 후 새로 승인한 서비스가 준비돼도 이전 기기 등록과 읽기 권한은 복원되지 않는다. 홈 앱에서 **등록 상태 확인 필요**가 보이면 PC에서 이전 등록이 철회됐는지 먼저 확인한다. 결과를 모르는 조작이 있다면 PC에서 처리 기록을 확인한다. **이 앱의 등록 정보 지우기**를 누르고 확인한 뒤 **QR 다시 읽기**로 PC의 새 초대를 읽는다. 두 화면의 숫자를 대조하고 패스키 생성, PC 확정, 로그인을 다시 거친다. [이 절차는 로컬 Chrome에서 확인했다](VALIDATION.md#n6--시험-회수-뒤-같은-주소에서-새로-등록).

사용한 QR·대조 숫자·푸시 구독·실제 계정 정보·연구 내용은 공개 기록에서 제외한다. 장기 만료 항목을 검증하려고 시험 기한을 임의로 늘리지 않는다.
